#include "table_cells.h"
#include <format>
#include "core/common/log/logger.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <type_traits>

#include "core/common/cuda/cuda_check.h"
#include "table_cells_gpu.h"
#include "table_dump.h"

namespace hp {
namespace {

constexpr int kSide = 640;      // network input, NHWC 1 x 640 x 640 x 3, RGB 0..1
constexpr int kAnchors = 8400;  // output [1, 6, 8400]: cx, cy, w, h, cell, class 1
constexpr int kRows = 6;

// HP_CELLS_PROFILE=1: per-stage wall time, summed over the run, printed at exit (development aid).
struct Prof {
  std::atomic<long long> ns[7] = {};
  std::atomic<int> n{0};
  bool on = std::getenv("HP_CELLS_PROFILE") != nullptr;
  ~Prof() {
    if (!on || !n) return;
    const char *nm[7] = {"crop", "skew", "deskew+rules", "resize", "engine", "decode+nms", "lock wait"};
    std::string per;
    for (int i = 0; i < 7; ++i) per += std::format("{}{} {:.2f}", i ? ", " : "", nm[i], ns[i] / 1e6 / n);
    HP_LOG_INFO("tables", "cell detector profile (ms per table)", "tables", n.load(), "stages", per);
  }
} g_prof;
struct Tick {
  std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
  void lap(int i) {
    const auto now = std::chrono::steady_clock::now();
    if (g_prof.on) g_prof.ns[i] += std::chrono::duration_cast<std::chrono::nanoseconds>(now - t).count();
    t = now;
  }
};

nvinfer1::Dims dims4(int64_t a, int64_t b, int64_t c, int64_t d) {
  nvinfer1::Dims x{};
  x.nbDims = 4;
  x.d[0] = a, x.d[1] = b, x.d[2] = c, x.d[3] = d;
  return x;
}

// cv2::getRotationMatrix2D(centre, angle, 1): forward map of a crop onto its rotated frame.
std::array<float, 6> rotation(float cx, float cy, float deg) {
  const double a = deg * M_PI / 180.0, al = std::cos(a), be = std::sin(a);
  return {static_cast<float>(al), static_cast<float>(be), static_cast<float>((1 - al) * cx - be * cy),
          static_cast<float>(-be), static_cast<float>(al), static_cast<float>(be * cx + (1 - al) * cy)};
}

// Resize of a grey image into `out` (row stride out_stride): box average when shrinking (as cv2
// INTER_AREA, with whole-pixel box edges: separable prefix sums, O(source + output) work), bilinear
// with half-pixel centres when enlarging.
template <typename T>
void resize_grey(const uint8_t *src, int sw, int sh, int dw, int dh, T *out, int out_stride) {
  const double fx = static_cast<double>(sw) / dw, fy = static_cast<double>(sh) / dh;
  if (fx >= 1.0 && fy >= 1.0) {
    std::vector<int> x0(dw), x1(dw), y0(dh), y1(dh);
    for (int j = 0; j < dw; ++j) {
      x0[j] = std::min(sw - 1, static_cast<int>(j * fx));
      x1[j] = std::max(x0[j] + 1, std::min(sw, static_cast<int>((j + 1) * fx)));
    }
    for (int i = 0; i < dh; ++i) {
      y0[i] = std::min(sh - 1, static_cast<int>(i * fy));
      y1[i] = std::max(y0[i] + 1, std::min(sh, static_cast<int>((i + 1) * fy)));
    }
    std::vector<float> tmp(static_cast<size_t>(dw) * sh);  // horizontal pass: per-row prefix sums
    std::vector<uint32_t> pre(static_cast<size_t>(sw) + 1);
    for (int y = 0; y < sh; ++y) {
      const uint8_t *row = src + static_cast<size_t>(y) * sw;
      pre[0] = 0;
      for (int x = 0; x < sw; ++x) pre[x + 1] = pre[x] + row[x];
      float *t = &tmp[static_cast<size_t>(y) * dw];
      for (int j = 0; j < dw; ++j) t[j] = static_cast<float>(pre[x1[j]] - pre[x0[j]]) / (x1[j] - x0[j]);
    }
    std::vector<float> col(static_cast<size_t>(sh) + 1);  // vertical pass: per-column prefix sums
    for (int j = 0; j < dw; ++j) {
      col[0] = 0;
      for (int y = 0; y < sh; ++y) col[y + 1] = col[y] + tmp[static_cast<size_t>(y) * dw + j];
      for (int i = 0; i < dh; ++i) {
        const float v = (col[y1[i]] - col[y0[i]]) / (y1[i] - y0[i]);
        out[static_cast<size_t>(i) * out_stride + j] = static_cast<T>(std::is_same_v<T, uint8_t> ? std::lround(v) : v);
      }
    }
    return;
  }
  for (int y = 0; y < dh; ++y) {  // bilinear, half-pixel centres
    const double sy = std::clamp((y + 0.5) * fy - 0.5, 0.0, sh - 1.0);
    const int y0 = static_cast<int>(sy), y1 = std::min(y0 + 1, sh - 1);
    const double wy = sy - y0;
    for (int x = 0; x < dw; ++x) {
      const double sx = std::clamp((x + 0.5) * fx - 0.5, 0.0, sw - 1.0);
      const int x0 = static_cast<int>(sx), x1 = std::min(x0 + 1, sw - 1);
      const double wx = sx - x0;
      const auto p = [&](int xx, int yy) { return static_cast<double>(src[static_cast<size_t>(yy) * sw + xx]); };
      const double v = (p(x0, y0) * (1 - wx) + p(x1, y0) * wx) * (1 - wy) + (p(x0, y1) * (1 - wx) + p(x1, y1) * wx) * wy;
      out[static_cast<size_t>(y) * out_stride + x] = static_cast<T>(std::is_same_v<T, uint8_t> ? std::lround(v) : v);
    }
  }
}

float iou(const CellBox &a, const CellBox &b) {
  const float ix = std::max(0.f, std::min(a.x1, b.x1) - std::max(a.x0, b.x0));
  const float iy = std::max(0.f, std::min(a.y1, b.y1) - std::max(a.y0, b.y0));
  const float in = ix * iy, u = (a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - in;
  return u > 0 ? in / u : 0.f;
}

// Values sorted ascending into groups whose consecutive members are within tol; group means.
std::vector<float> levels(std::vector<float> v, float tol) {
  std::sort(v.begin(), v.end());
  std::vector<float> out;
  float sum = 0, last = 0;
  int n = 0;
  for (float x : v) {
    if (n && x - last <= tol) {
      sum += x, ++n, last = x;
      continue;
    }
    if (n) out.push_back(sum / n);
    sum = x, n = 1, last = x;
  }
  if (n) out.push_back(sum / n);
  return out;
}

int nearest(const std::vector<float> &lv, float v) {
  int best = 0;
  for (int i = 1; i < static_cast<int>(lv.size()); ++i)
    if (std::fabs(v - lv[i]) < std::fabs(v - lv[best])) best = i;
  return best;
}

float median(std::vector<float> v) {
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  if (v.size() % 2) return v[v.size() / 2];
  const float hi = v[v.size() / 2];
  return 0.5f * (hi + *std::max_element(v.begin(), v.begin() + v.size() / 2));
}

}  // namespace

namespace {

// A crop downscaled to <= 800 px and binarized (adaptive mean, 15 x 15, C = 10: ink where
// pixel < mean - 10); shared by the deskew estimate and the ruling count.
struct Bin {
  int w = 0, h = 0;
  std::vector<uint8_t> ink;
};

Bin binarize(const std::vector<uint8_t> &grey, int w, int h) {
  Bin b;
  const float sc = std::min(1.f, 800.f / std::max(w, h));
  const int dw = std::max(8, static_cast<int>(w * sc)), dh = std::max(8, static_cast<int>(h * sc));
  b.w = dw, b.h = dh;
  std::vector<uint8_t> g(static_cast<size_t>(dw) * dh);
  resize_grey(grey.data(), w, h, dw, dh, g.data(), dw);
  std::vector<int32_t> integ(static_cast<size_t>(dw + 1) * (dh + 1), 0);  // <= 801^2 * 255 fits
  for (int y = 0; y < dh; ++y) {
    int32_t row = 0;
    for (int x = 0; x < dw; ++x) {
      row += g[static_cast<size_t>(y) * dw + x];
      integ[static_cast<size_t>(y + 1) * (dw + 1) + x + 1] = integ[static_cast<size_t>(y) * (dw + 1) + x + 1] + row;
    }
  }
  b.ink.assign(static_cast<size_t>(dw) * dh, 0);
  for (int y = 0; y < dh; ++y) {
    const int y0 = std::max(0, y - 7), y1 = std::min(dh, y + 8);
    const int32_t *a = &integ[static_cast<size_t>(y0) * (dw + 1)], *c = &integ[static_cast<size_t>(y1) * (dw + 1)];
    for (int x = 0; x < dw; ++x) {
      const int x0 = std::max(0, x - 7), x1 = std::min(dw, x + 8), area = (x1 - x0) * (y1 - y0);
      const int32_t s = c[x1] - a[x1] - c[x0] + a[x0];
      // pixel < mean - 10, in integers: pixel * area < s - 10 * area
      b.ink[static_cast<size_t>(y) * dw + x] = static_cast<int32_t>(g[static_cast<size_t>(y) * dw + x]) * area < s - 10 * area;
    }
  }
  return b;
}

// For each angle, project the ink pixels' rotated row; the angle whose row histogram has the largest
// variance (text lines and rules line up with rows) levels the crop.
float skew_from(const Bin &b, float max_deg) {
  const int dw = b.w, dh = b.h;
  std::vector<std::pair<float, float>> ink;
  for (int y = 0; y < dh; ++y)
    for (int x = 0; x < dw; ++x)
      if (b.ink[static_cast<size_t>(y) * dw + x]) ink.emplace_back(static_cast<float>(x), static_cast<float>(y));
  if (ink.size() < 50) return 0.f;
  if (ink.size() > 20000) {  // even subsample: the histogram shape is what matters
    std::vector<std::pair<float, float>> sub;
    const size_t step = ink.size() / 20000 + 1;
    for (size_t i = 0; i < ink.size(); i += step) sub.push_back(ink[i]);
    ink.swap(sub);
  }
  const float cx = dw / 2.f, cy = dh / 2.f;
  std::vector<int> hist(static_cast<size_t>(dh));
  auto score = [&](float a) {
    const std::array<float, 6> m = rotation(cx, cy, a);
    std::fill(hist.begin(), hist.end(), 0);
    for (const auto &[x, y] : ink) {
      const int r = static_cast<int>(std::lround(m[3] * x + m[4] * y + m[5]));
      if (r >= 0 && r < dh) ++hist[static_cast<size_t>(r)];
    }
    double s1 = 0, s2 = 0;
    for (const int v : hist) s1 += v, s2 += static_cast<double>(v) * v;
    return s2 - s1 * s1 / dh;  // dh * variance
  };
  // Coarse (0.5 degree) over the range, then 0.1 degree around the best: same optimum as the full
  // 0.1-degree sweep for the profile's single dominant peak, 2.5x fewer projections.
  float best_a = 0.f;
  double best_v = -1;
  for (float a = -max_deg; a <= max_deg + 1e-4f; a += 0.5f)
    if (const double v = score(a); v > best_v) best_v = v, best_a = a;
  const float c = best_a;
  for (int k = -4; k <= 4; ++k) {
    const float a = std::round((c + 0.1f * k) * 10.f) / 10.f;
    if (k == 0 || std::fabs(a) > max_deg + 1e-4f) continue;
    if (const double v = score(a); v > best_v) best_v = v, best_a = a;
  }
  return best_a;
}

// The longest ink run of each column (row), bridging 1-px gaps; a column whose run covers half the
// height is part of a vertical rule. A rule is a thin group of such columns (a column of dense text
// is wide); only interior rules count: a frame's outer edges (within 5% of the sides) say nothing
// about how the inside is divided.
void rules_from(const Bin &b, int &nv, int &nh, std::vector<float> *vx = nullptr, std::vector<float> *hy = nullptr) {
  const int dw = b.w, dh = b.h;
  auto longest = [&](int n, int len, auto at, std::vector<float> *pos) {
    std::vector<char> rule(static_cast<size_t>(n), 0);
    for (int i = 0; i < n; ++i) {
      int best = 0, run = 0, gap = 0;
      for (int j = 0; j < len; ++j) {
        if (at(i, j)) run += gap + 1, gap = 0;
        else if (run > 0 && ++gap > 1) run = 0, gap = 0;
        best = std::max(best, run);
      }
      rule[static_cast<size_t>(i)] = best >= 0.5f * len;
    }
    const int max_w = std::max(4, static_cast<int>(0.006f * n));
    int count = 0;
    for (int i = 0; i < n;) {
      if (!rule[static_cast<size_t>(i)]) {
        ++i;
        continue;
      }
      int e = i;
      while (e < n && rule[static_cast<size_t>(e)]) ++e;
      const float mid = 0.5f * (i + e);
      if (e - i <= max_w && mid > 0.05f * n && mid < 0.95f * n) {
        ++count;
        if (pos) pos->push_back(mid);
      }
      i = e;
    }
    return count;
  };
  nv = longest(dw, dh, [&](int x, int y) { return b.ink[static_cast<size_t>(y) * dw + x] != 0; }, vx);
  nh = longest(dh, dw, [&](int y, int x) { return b.ink[static_cast<size_t>(y) * dw + x] != 0; }, hy);
}

}  // namespace

float skew_angle(const std::vector<uint8_t> &grey, int w, int h, float max_deg) {
  return skew_from(binarize(grey, w, h), max_deg);
}

void count_rules(const std::vector<uint8_t> &grey, int w, int h, int &nv, int &nh) {
  rules_from(binarize(grey, w, h), nv, nh);
}

bool TableCells::load(const std::string &plan_path, int slots) {
  slots_.clear();
  for (int i = 0; i < std::max(1, slots); ++i) {
    auto s = std::make_unique<Slot>();
    s->engine = std::make_unique<hp::core::engine::TrtEngine>(plan_path);
    if (!s->engine->load()) return false;
    s->d_in.reset(static_cast<size_t>(kSide) * kSide * 3);
    s->d_grey.reset(static_cast<size_t>(kSide) * kSide);
    s->h_grey.reset(static_cast<size_t>(kSide) * kSide);
    s->d_out.reset(static_cast<size_t>(kRows) * kAnchors);
    s->h_out.reset(static_cast<size_t>(kRows) * kAnchors);
    const auto &in = s->engine->input_names();
    const auto &out = s->engine->output_names();
    if (in.size() != 1 || out.size() != 1) return false;
    if (!s->engine->set_input_shape(in[0], dims4(1, kSide, kSide, 3))) return false;
    s->engine->set_tensor_address(in[0], s->d_in.get());
    s->engine->set_tensor_address(out[0], s->d_out.get());
    slots_.push_back(std::move(s));
  }
  return true;
}

CellCrop prepare_crop(const uint8_t *grey, int w, int h, const std::array<float, 4> &region, const CellOptions &opt) {
  CellCrop c;
  const float p = opt.pad * std::max(region[2] - region[0], region[3] - region[1]);
  const int x0 = std::max(0, static_cast<int>(region[0] - p)), y0 = std::max(0, static_cast<int>(region[1] - p));
  const int x1 = std::min(w, static_cast<int>(region[2] + p)), y1 = std::min(h, static_cast<int>(region[3] + p));
  c.ox = static_cast<float>(x0), c.oy = static_cast<float>(y0);
  c.m = {1, 0, 0, 0, 1, 0};
  const int cw = x1 - x0, ch = y1 - y0;
  if (cw < 8 || ch < 8) return c;
  c.w = cw, c.h = ch;
  std::array<float, 6> &m = c.m;
  Tick tk;
  std::vector<uint8_t> &crop = c.px;
  crop.resize(static_cast<size_t>(cw) * ch);
  for (int y = 0; y < ch; ++y) std::memcpy(&crop[static_cast<size_t>(y) * cw], grey + static_cast<size_t>(y + y0) * w + x0, cw);
  tk.lap(0);
  // Deskew: a skewed table's cell edges do not line up with rows and columns.
  Bin bin = binarize(crop, cw, ch);
  const float a = skew_from(bin, opt.max_skew_deg);
  tk.lap(1);
  if (std::fabs(a) >= opt.min_skew_deg) {
    c.skew_deg = a;
    m = rotation(cw / 2.f, ch / 2.f, a);
    const double det = static_cast<double>(m[0]) * m[4] - static_cast<double>(m[1]) * m[3];  // inverse map dst -> src
    const double i00 = m[4] / det, i01 = -m[1] / det, i10 = -m[3] / det, i11 = m[0] / det;
    const double i02 = -(i00 * m[2] + i01 * m[5]), i12 = -(i10 * m[2] + i11 * m[5]);
    std::vector<uint8_t> rot(crop.size(), 255);
    for (int y = 0; y < ch; ++y)
      for (int x = 0; x < cw; ++x) {
        const double sx = i00 * x + i01 * y + i02, sy = i10 * x + i11 * y + i12;
        const int ax = static_cast<int>(std::floor(sx)), ay = static_cast<int>(std::floor(sy));
        if (ax < 0 || ay < 0 || ax + 1 >= cw || ay + 1 >= ch) continue;
        const double fx = sx - ax, fy = sy - ay;
        const auto px = [&](int xx, int yy) { return static_cast<double>(crop[static_cast<size_t>(yy) * cw + xx]); };
        rot[static_cast<size_t>(y) * cw + x] = static_cast<uint8_t>(std::lround(
            (px(ax, ay) * (1 - fx) + px(ax + 1, ay) * fx) * (1 - fy) + (px(ax, ay + 1) * (1 - fx) + px(ax + 1, ay + 1) * fx) * fy));
      }
    crop.swap(rot);
    bin = binarize(crop, cw, ch);  // rules are counted on the levelled crop
  }
  if (tdump::enabled()) {
    rules_from(bin, c.v_rules, c.h_rules, &c.rule_x, &c.rule_y);
    for (float &x : c.rule_x) x *= static_cast<float>(cw) / bin.w;  // binarized (<= 800 px) -> crop px
    for (float &y : c.rule_y) y *= static_cast<float>(ch) / bin.h;
    c.ink = bin.ink, c.ink_w = bin.w, c.ink_h = bin.h;
  } else {
    rules_from(bin, c.v_rules, c.h_rules);
  }
  tk.lap(2);
  return c;
}

std::vector<CellBox> TableCells::detect(const CellCrop &c, const CellOptions &opt, cudaStream_t stream,
                                        std::vector<CellBox> *cand_out) {
  if (c.px.empty()) return {};
  const int cw = c.w, ch = c.h;
  const std::vector<uint8_t> &crop = c.px;
  Tick tk;
  // Letterbox onto white, centred, grey replicated to RGB, / 255.
  const float r = std::min(static_cast<float>(kSide) / cw, static_cast<float>(kSide) / ch);
  const int nw = std::max(1, static_cast<int>(std::lround(cw * r))), nh = std::max(1, static_cast<int>(std::lround(ch * r)));
  const int px = (kSide - nw) / 2, py = (kSide - nh) / 2;
  std::vector<uint8_t> small(static_cast<size_t>(nw) * nh);  // outside the lock: other tables' resizes overlap the engine
  resize_grey(crop.data(), cw, ch, nw, nh, small.data(), nw);
  tk.lap(3);
  // A free execution slot (own context, buffers and stream); wait on one only when all are busy.
  (void)stream;
  Slot *s = nullptr;
  std::unique_lock<std::mutex> lock;
  for (size_t i = 0; i < slots_.size() && !s; ++i) {
    std::unique_lock<std::mutex> l(slots_[i]->mu, std::try_to_lock);
    if (l.owns_lock()) s = slots_[i].get(), lock = std::move(l);
  }
  if (!s) {
    s = slots_[next_.fetch_add(1) % slots_.size()].get();
    lock = std::unique_lock<std::mutex>(s->mu);
  }
  tk.lap(6);
  uint8_t *canvas = s->h_grey.get();
  std::memset(canvas, 255, static_cast<size_t>(kSide) * kSide);
  for (int y = 0; y < nh; ++y) std::memcpy(canvas + static_cast<size_t>(y + py) * kSide + px, &small[static_cast<size_t>(y) * nw], nw);
  CUDA_CHECK(cudaMemcpyAsync(s->d_grey.get(), canvas, static_cast<size_t>(kSide) * kSide, cudaMemcpyHostToDevice, s->stream));
  launch_grey_to_rgb01(s->d_grey.get(), s->d_in.get(), kSide * kSide, s->stream);
  if (!s->engine->execute(s->stream)) throw std::runtime_error("TableCells: execute failed");
  CUDA_CHECK(cudaMemcpyAsync(s->h_out.get(), s->d_out.get(), static_cast<size_t>(kRows) * kAnchors * sizeof(float),
                             cudaMemcpyDeviceToHost, s->stream));
  CUDA_CHECK(cudaStreamSynchronize(s->stream));
  tk.lap(4);
  const float *o = s->h_out.get();
  std::vector<CellBox> cand;
  for (int i = 0; i < kAnchors; ++i) {
    const float s0 = o[4 * kAnchors + i], s1 = o[5 * kAnchors + i];
    if (s0 < opt.score || s0 < s1) continue;
    const float cx = o[i], cy = o[kAnchors + i], bw = o[2 * kAnchors + i], bh = o[3 * kAnchors + i];
    cand.push_back({(cx - bw / 2 - px) / r, (cy - bh / 2 - py) / r, (cx + bw / 2 - px) / r, (cy + bh / 2 - py) / r, s0});
  }
  lock.unlock();
  std::stable_sort(cand.begin(), cand.end(), [](const CellBox &a, const CellBox &b) { return a.score > b.score; });
  if (cand_out) *cand_out = cand;
  std::vector<CellBox> keep;
  std::vector<char> dead(cand.size(), 0);
  for (size_t i = 0; i < cand.size(); ++i) {
    if (dead[i]) continue;
    keep.push_back(cand[i]);
    for (size_t j = i + 1; j < cand.size(); ++j)
      if (!dead[j] && iou(cand[i], cand[j]) >= opt.nms) dead[j] = 1;
  }
  tk.lap(5);
  ++g_prof.n;
  return keep;
}

namespace {

// Drops internal lines that more boxes run across than end at: a column line made by the jittered
// right edges of one wide column's cells, not by a real boundary. Returns whether one was dropped.
// A line is dropped when more than kPrune times as many boxes cross it as end at it. 2: OmniDocBench
// tables TEDS 0.721 -> 0.747 (1: 0.739, 4: 0.739), olmOCR table tests 70.2 -> 70.8 (cells only).
constexpr float kPrune = 2.f;

bool prune_lines(const std::vector<CellBox> &boxes, std::vector<float> &lv, bool rows) {
  const int n = static_cast<int>(lv.size());
  if (n <= 2) return false;
  std::vector<int> support(static_cast<size_t>(n), 0), cross(static_cast<size_t>(n), 0);
  for (const CellBox &b : boxes) {
    const int a = nearest(lv, rows ? b.y0 : b.x0), e = nearest(lv, rows ? b.y1 : b.x1);
    if (e <= a) continue;
    ++support[static_cast<size_t>(a)], ++support[static_cast<size_t>(e)];
    for (int j = a + 1; j < e; ++j) ++cross[static_cast<size_t>(j)];
  }
  std::vector<float> keep{lv.front()};
  for (int j = 1; j + 1 < n; ++j)
    if (cross[static_cast<size_t>(j)] <= kPrune * support[static_cast<size_t>(j)]) keep.push_back(lv[static_cast<size_t>(j)]);
  keep.push_back(lv.back());
  if (static_cast<int>(keep.size()) == n) return false;
  lv.swap(keep);
  return true;
}

}  // namespace

std::vector<int> build_grid(const std::vector<CellBox> &boxes, tn::Grid &g, float &filler, GridGeom *geom) {
  g = tn::Grid{};
  filler = 1.f;
  if (boxes.empty()) return {};
  std::vector<float> hs, ws, ys, xs;
  for (const CellBox &b : boxes) {
    hs.push_back(b.y1 - b.y0), ws.push_back(b.x1 - b.x0);
    ys.push_back(b.y0), ys.push_back(b.y1), xs.push_back(b.x0), xs.push_back(b.x1);
  }
  const float hm = median(hs), wm = median(ws);
  std::vector<float> ly = levels(ys, 0.35f * hm), lx = levels(xs, 0.25f * std::min(wm, 3 * hm));
  for (int it = 0; it < 3; ++it)
    if (!(prune_lines(boxes, lx, false) | prune_lines(boxes, ly, true))) break;
  const int R = static_cast<int>(ly.size()) - 1, C = static_cast<int>(lx.size()) - 1;
  if (R < 1 || C < 1) return {};
  std::vector<int> owner(static_cast<size_t>(R) * C, -1);  // grid cell holding each slot
  std::vector<int> src;
  for (size_t k = 0; k < boxes.size(); ++k) {  // score order (NMS output): stronger boxes claim slots first
    const CellBox &b = boxes[k];
    const int r0 = nearest(ly, b.y0), r1 = nearest(ly, b.y1), c0 = nearest(lx, b.x0), c1 = nearest(lx, b.x1);
    if (r1 <= r0 || c1 <= c0) continue;
    bool free = true;
    for (int r = r0; r < r1 && free; ++r)
      for (int c = c0; c < c1 && free; ++c) free = owner[static_cast<size_t>(r) * C + c] < 0;
    if (!free) continue;
    for (int r = r0; r < r1; ++r)
      for (int c = c0; c < c1; ++c) owner[static_cast<size_t>(r) * C + c] = static_cast<int>(g.cells.size());
    tn::GridCell gc;
    gc.r0 = r0, gc.c0 = c0, gc.r1 = r1 - 1, gc.c1 = c1 - 1;
    g.cells.push_back(std::move(gc));
    src.push_back(static_cast<int>(k));
  }
  // A row holding a single one-row cell and nothing else is a section / heading row across the
  // table (its box often covers only the text).
  if (C > 2)
    for (size_t k = 0; k < g.cells.size(); ++k) {
      tn::GridCell &c = g.cells[k];
      if (c.r0 != c.r1) continue;
      bool alone = true;
      for (int q = 0; q < C && alone; ++q) {
        const int o = owner[static_cast<size_t>(c.r0) * C + q];
        alone = o < 0 || o == static_cast<int>(k);
      }
      if (!alone || (c.c0 == 0 && c.c1 == C - 1)) continue;
      c.c0 = 0, c.c1 = C - 1;
      for (int q = 0; q < C; ++q) owner[static_cast<size_t>(c.r0) * C + q] = static_cast<int>(k);
    }
  std::vector<char> occ(owner.size());
  for (size_t i = 0; i < owner.size(); ++i) occ[i] = owner[i] >= 0;
  if (geom) geom->lx = lx, geom->ly = ly;
  g.n_rows = R, g.n_cols = C;
  const int empty = static_cast<int>(std::count(occ.begin(), occ.end(), 0));
  filler = static_cast<float>(empty) / std::max<size_t>(1, empty + g.cells.size());
  // Header rows: row 0 and the rows its cells span (a multi-level header puts its group labels in
  // row 0 with a rowspan over the level rows below).
  int head = 1;
  for (const tn::GridCell &c : g.cells)
    if (c.r0 == 0) head = std::max(head, c.r1 + 1);
  if (head < R)
    for (int r = 0; r < head; ++r) g.head_rows.push_back(r);
  return src;
}

CellTable cell_table(TableCells &net, const CellCrop &crop, const std::vector<CellText> &texts, float px_per_pt,
                     const CellOptions &opt, cudaStream_t stream) {
  CellTable t;
  const float ox = crop.ox, oy = crop.oy;
  const std::array<float, 6> &m = crop.m;
  const std::vector<CellBox> boxes = net.detect(crop, opt, stream, tdump::enabled() ? &t.cand : nullptr);
  if (tdump::enabled()) t.kept = boxes;
  t.v_rules = crop.v_rules, t.h_rules = crop.h_rules;
  GridGeom &geo = t.geom;
  const std::vector<int> src = build_grid(boxes, t.grid, t.filler, &geo);
  t.detected = static_cast<int>(t.grid.cells.size());
  if (t.grid.cells.empty()) return t;
  // Cell boxes back on the page (inverse of the deskew), in points.
  const double det = static_cast<double>(m[0]) * m[4] - static_cast<double>(m[1]) * m[3];
  const double i00 = m[4] / det, i01 = -m[1] / det, i10 = -m[3] / det, i11 = m[0] / det;
  const double i02 = -(i00 * m[2] + i01 * m[5]), i12 = -(i10 * m[2] + i11 * m[5]);
  float bx0 = 1e30f, by0 = 1e30f, bx1 = -1e30f, by1 = -1e30f;
  for (size_t k = 0; k < src.size(); ++k) {
    const CellBox &b = boxes[static_cast<size_t>(src[k])];
    float lo_x = 1e30f, lo_y = 1e30f, hi_x = -1e30f, hi_y = -1e30f;
    for (const auto &[u, v] : {std::pair{b.x0, b.y0}, {b.x1, b.y0}, {b.x0, b.y1}, {b.x1, b.y1}}) {
      const float sx = static_cast<float>(i00 * u + i01 * v + i02) + ox, sy = static_cast<float>(i10 * u + i11 * v + i12) + oy;
      lo_x = std::min(lo_x, sx), hi_x = std::max(hi_x, sx), lo_y = std::min(lo_y, sy), hi_y = std::max(hi_y, sy);
    }
    t.grid.cells[k].bx = {lo_x / px_per_pt, lo_y / px_per_pt, hi_x / px_per_pt, hi_y / px_per_pt};
    bx0 = std::min(bx0, lo_x), by0 = std::min(by0, lo_y), bx1 = std::max(bx1, hi_x), by1 = std::max(by1, hi_y);
  }
  t.box = {bx0, by0, bx1, by1};
  // Text: each unit goes to the cell holding its centre (in the deskewed crop frame); a cell's
  // units form lines (vertical overlap) read top to bottom, each left to right.
  std::vector<std::vector<const CellText *>> in(t.grid.cells.size());
  const int R = t.grid.n_rows, C = t.grid.n_cols;
  // A unit outside every detected box counts towards `leftover` (the detector missed part of the
  // table: auto mode then prefers LayoutNet) when it lies within half a row / column of the grid. It
  // joins a cell only when that is a full-width section row (its box covers just part of the text);
  // placing such units in other cells or filler slots cost olmOCR table tests 70.2 -> 66.9.
  auto band = [](const std::vector<float> &lv, float p) {
    const int n = static_cast<int>(lv.size()) - 1;
    const float lo = lv.front() - 0.5f * (lv[1] - lv[0]), hi = lv.back() + 0.5f * (lv[n] - lv[n - 1]);
    if (p < lo || p > hi) return -1;
    int i = 0;
    while (i + 1 < n && p >= lv[static_cast<size_t>(i) + 1]) ++i;
    return i;
  };
  int n_in = 0, n_out = 0;
  for (const CellText &tx : texts) {
    const float cx = 0.5f * (tx.x0 + tx.x1) - ox, cy = 0.5f * (tx.y0 + tx.y1) - oy;
    const float u = m[0] * cx + m[1] * cy + m[2], v = m[3] * cx + m[4] * cy + m[5];
    bool placed = false;
    for (size_t k = 0; k < src.size() && !placed; ++k) {
      const CellBox &b = boxes[static_cast<size_t>(src[k])];
      if (u >= b.x0 && u <= b.x1 && v >= b.y0 && v <= b.y1) in[k].push_back(&tx), placed = true;
    }
    if (placed) {
      ++n_in;
      continue;
    }
    const int r = band(geo.ly, v), c = band(geo.lx, u);
    if (r < 0 || c < 0 || r >= R || c >= C) continue;
    ++n_out;  // inside the grid, outside every detected cell
    for (size_t k = 0; k < t.grid.cells.size(); ++k) {
      const tn::GridCell &gc = t.grid.cells[k];
      if (gc.r0 == r && gc.r1 == r && gc.c0 == 0 && gc.c1 == C - 1 && C > 2) {
        in[k].push_back(&tx);
        break;
      }
    }
  }
  for (size_t k = 0; k < in.size(); ++k) {
    auto &v = in[k];
    if (v.empty()) continue;
    std::stable_sort(v.begin(), v.end(), [](const CellText *a, const CellText *b) { return a->y0 < b->y0; });
    std::vector<std::vector<const CellText *>> lines;
    for (const CellText *x : v) {
      if (!lines.empty()) {
        const CellText *ref = lines.back().front();
        const float ov = std::min(ref->y1, x->y1) - std::max(ref->y0, x->y0);
        if (ov > 0.5f * std::min(ref->y1 - ref->y0, x->y1 - x->y0)) {
          lines.back().push_back(x);
          continue;
        }
      }
      lines.push_back({x});
    }
    std::string text;
    for (auto &l : lines) {
      std::stable_sort(l.begin(), l.end(), [](const CellText *a, const CellText *b) { return a->x0 < b->x0; });
      for (const CellText *x : l) text += (text.empty() ? "" : " ") + x->text;
    }
    t.grid.cells[k].text = std::move(text);
  }
  t.leftover = n_in + n_out ? static_cast<float>(n_out) / (n_in + n_out) : 0.f;
  t.ok = true;
  return t;
}

}  // namespace hp
