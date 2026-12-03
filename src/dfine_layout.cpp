#include "dfine_layout.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace hp {

namespace {

using Pt = std::array<float, 2>;

// D-FINE class per PP-DocLayoutV3 class: -1 dropped (inline_formula: D-FINE has no such class), -2 page number
// (header or footer by its place), -3 formula number (joins the display formula beside it, as D-FINE's formula
// boxes hold the number).
constexpr std::array<int, 25> kPPToDfine = {3, 9, 3, 6, 3, 2, 7, 0, 4, 4, 1, -3, 5, 5, 6, -1, -2, 7, 7, 3, 10, 8, 3, 3, 1};

// Outer outline of the largest 8-connected component of a w x h binary grid, as cell-corner vertices (clockwise,
// screen coordinates): every exposed cell side is a directed edge with the component on its right, chained at
// each vertex by the sharpest right turn (which keeps diagonal neighbours in one loop); the longest loop wins.
std::vector<Pt> outline(const std::vector<uint8_t> &g, int w, int h) {
  std::vector<int> lab(static_cast<size_t>(w) * h, -1);
  int best = -1, best_n = 0, nl = 0;
  std::vector<int> st;
  for (int i = 0; i < w * h; ++i) {
    if (!g[static_cast<size_t>(i)] || lab[static_cast<size_t>(i)] >= 0) continue;
    int n = 0;
    st.assign(1, i);
    lab[static_cast<size_t>(i)] = nl;
    while (!st.empty()) {
      const int c = st.back();
      st.pop_back();
      ++n;
      const int cx = c % w, cy = c / w;
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
          const int x = cx + dx, y = cy + dy;
          if (x < 0 || y < 0 || x >= w || y >= h) continue;
          const size_t k = static_cast<size_t>(y) * w + x;
          if (g[k] && lab[k] < 0) lab[k] = nl, st.push_back(static_cast<int>(k));
        }
    }
    if (n > best_n) best_n = n, best = nl;
    ++nl;
  }
  if (best < 0) return {};
  auto in = [&](int x, int y) { return x >= 0 && y >= 0 && x < w && y < h && lab[static_cast<size_t>(y) * w + x] == best; };
  struct Edge {
    int x0, y0, x1, y1;
    bool used = false;
  };
  std::vector<Edge> e;
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      if (!in(x, y)) continue;
      if (!in(x, y - 1)) e.push_back({x, y, x + 1, y});
      if (!in(x + 1, y)) e.push_back({x + 1, y, x + 1, y + 1});
      if (!in(x, y + 1)) e.push_back({x + 1, y + 1, x, y + 1});
      if (!in(x - 1, y)) e.push_back({x, y + 1, x, y});
    }
  std::vector<std::vector<int>> from(static_cast<size_t>(w + 1) * (h + 1));
  for (size_t i = 0; i < e.size(); ++i) from[static_cast<size_t>(e[i].y0) * (w + 1) + e[i].x0].push_back(static_cast<int>(i));
  std::vector<Pt> loop_best;
  for (size_t s0 = 0; s0 < e.size(); ++s0) {
    if (e[s0].used) continue;
    std::vector<Pt> loop;
    int cur = static_cast<int>(s0);
    while (cur >= 0 && !e[static_cast<size_t>(cur)].used) {
      Edge &c = e[static_cast<size_t>(cur)];
      c.used = true;
      loop.push_back({static_cast<float>(c.x0), static_cast<float>(c.y0)});
      const int dx = c.x1 - c.x0, dy = c.y1 - c.y0;
      int next = -1, rank = 9;
      for (int k : from[static_cast<size_t>(c.y1) * (w + 1) + c.x1]) {
        const Edge &n = e[static_cast<size_t>(k)];
        if (n.used) continue;
        const int ex = n.x1 - n.x0, ey = n.y1 - n.y0;
        const int r = (ex == -dy && ey == dx) ? 0 : (ex == dx && ey == dy) ? 1 : 2;  // right, straight, left
        if (r < rank) rank = r, next = k;
      }
      cur = next;
    }
    if (loop.size() > loop_best.size()) loop_best.swap(loop);
  }
  // drop the vertices in the middle of straight runs
  std::vector<Pt> out;
  const size_t n = loop_best.size();
  for (size_t i = 0; i < n; ++i) {
    const Pt &a = loop_best[(i + n - 1) % n], &b = loop_best[i], &c = loop_best[(i + 1) % n];
    if ((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) != 0) out.push_back(b);
  }
  return out;
}

float seg_dist(const Pt &p, const Pt &a, const Pt &b) {
  const float vx = b[0] - a[0], vy = b[1] - a[1], wx = p[0] - a[0], wy = p[1] - a[1];
  const float l2 = vx * vx + vy * vy;
  const float t = l2 > 0 ? std::clamp((wx * vx + wy * vy) / l2, 0.f, 1.f) : 0.f;
  const float dx = wx - t * vx, dy = wy - t * vy;
  return std::sqrt(dx * dx + dy * dy);
}

void dp(const std::vector<Pt> &p, size_t a, size_t b, float eps, std::vector<char> &keep) {
  if (b <= a + 1) return;
  float best = -1;
  size_t k = a;
  for (size_t i = a + 1; i < b; ++i) {
    const float d = seg_dist(p[i], p[a], p[b]);
    if (d > best) best = d, k = i;
  }
  if (best > eps) keep[k] = 1, dp(p, a, k, eps, keep), dp(p, k, b, eps, keep);
}

// Closed Douglas-Peucker (OpenCV approxPolyDP, closed): split at the vertex farthest from the first.
std::vector<Pt> simplify(const std::vector<Pt> &q, float eps) {
  if (q.size() < 4) return q;
  size_t far = 0;
  float fd = -1;
  for (size_t i = 1; i < q.size(); ++i) {
    const float d = std::hypot(q[i][0] - q[0][0], q[i][1] - q[0][1]);
    if (d > fd) fd = d, far = i;
  }
  std::vector<Pt> p(q);
  p.push_back(q[0]);
  std::vector<char> keep(p.size(), 0);
  keep[0] = keep[far] = 1;
  dp(p, 0, far, eps, keep);
  dp(p, far, p.size() - 1, eps, keep);
  std::vector<Pt> out;
  for (size_t i = 0; i + 1 < p.size(); ++i)
    if (keep[i]) out.push_back(p[i]);
  return out;
}

float poly_area(const std::vector<Pt> &p) {
  double a = 0;
  for (size_t i = 0, j = p.size() - 1; i < p.size(); j = i++)
    a += static_cast<double>(p[j][0]) * p[i][1] - static_cast<double>(p[i][0]) * p[j][1];
  return static_cast<float>(std::fabs(a) / 2);
}

}  // namespace

bool LayoutBox::contains(float x, float y) const {
  if (x < x0 || x > x1 || y < y0 || y > y1) return false;
  if (!shaped || poly.size() < 3) return true;
  bool in = false;
  for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
    const Pt &a = poly[i], &b = poly[j];
    if ((a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) in = !in;
  }
  if (in) return true;
  for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++)
    if (seg_dist({x, y}, poly[j], poly[i]) <= tol) return true;
  return false;
}

bool DfineLayout::load_pp(const std::string &plan_path, int size, int version) {
  pp_ = version;
  const int nb = version == 4 ? 10 : 4;  // V4: centre + four corner offsets
  size_ = size;
  engine_ = std::make_unique<hp::core::engine::TrtEngine>(plan_path);
  if (!engine_->load()) return false;
  d_in_ = hp::core::CudaPtr<float>(static_cast<size_t>(3) * size * size);
  d_scores_ = hp::core::CudaPtr<float>(kTopK);
  d_boxes_ = hp::core::CudaPtr<float>(kTopK * nb);
  d_labels_ = hp::core::CudaPtr<int>(kTopK);
  h_scores_ = hp::core::CudaHostPtr<float>(kTopK);
  h_boxes_ = hp::core::CudaHostPtr<float>(kTopK * nb);
  h_labels_ = hp::core::CudaHostPtr<int>(kTopK);
  if (version == 3) {
    d_masks_ = hp::core::CudaPtr<uint8_t>(static_cast<size_t>(kTopK) * kMask * kMask);
    h_masks_ = hp::core::CudaHostPtr<uint8_t>(static_cast<size_t>(kTopK) * kMask * kMask);
  }
  nvinfer1::Dims d{};
  d.nbDims = 4;
  d.d[0] = 1;
  d.d[1] = 3;
  d.d[2] = d.d[3] = size;
  if (!engine_->set_input_shape("images", d)) return false;
  engine_->set_tensor_address("images", d_in_.get());
  engine_->set_tensor_address("scores", d_scores_.get());
  engine_->set_tensor_address("labels", d_labels_.get());
  engine_->set_tensor_address(version == 4 ? "quads" : "boxes", d_boxes_.get());
  if (version == 3) engine_->set_tensor_address("masks", d_masks_.get());
  return true;
}

bool DfineLayout::load(const std::string &plan_path, int size) {
  size_ = size;
  engine_ = std::make_unique<hp::core::engine::TrtEngine>(plan_path);
  if (!engine_->load()) return false;
  d_in_ = hp::core::CudaPtr<float>(static_cast<size_t>(3) * size * size);
  d_scores_ = hp::core::CudaPtr<float>(kTopK);
  d_boxes_ = hp::core::CudaPtr<float>(kTopK * 4);
  d_labels_ = hp::core::CudaPtr<int>(kTopK);
  h_scores_ = hp::core::CudaHostPtr<float>(kTopK);
  h_boxes_ = hp::core::CudaHostPtr<float>(kTopK * 4);
  h_labels_ = hp::core::CudaHostPtr<int>(kTopK);

  nvinfer1::Dims d{};
  d.nbDims = 4;
  d.d[0] = 1;
  d.d[1] = 3;
  d.d[2] = d.d[3] = size;
  if (!engine_->set_input_shape("images", d)) return false;
  engine_->set_tensor_address("images", d_in_.get());
  engine_->set_tensor_address("scores", d_scores_.get());
  engine_->set_tensor_address("labels", d_labels_.get());
  engine_->set_tensor_address("boxes", d_boxes_.get());
  return true;
}

ResizeOut DfineLayout::resize_spec(int page_w, int page_h) {
  page_w_ = page_w;
  page_h_ = page_h;
  if (pp_) return stretch_spec(size_, d_in_.get());
  return dfine_spec(page_w, page_h, size_, d_in_.get(), lb_);
}

void DfineLayout::enqueue(cudaStream_t stream) {
  if (!engine_->execute(stream)) throw std::runtime_error("D-FINE execute failed");
  CUDA_CHECK(cudaMemcpyAsync(h_scores_.get(), d_scores_.get(), kTopK * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_labels_.get(), d_labels_.get(), kTopK * sizeof(int),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_boxes_.get(), d_boxes_.get(), kTopK * (pp_ == 4 ? 10 : 4) * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  if (pp_ == 3)
    CUDA_CHECK(cudaMemcpyAsync(h_masks_.get(), d_masks_.get(), static_cast<size_t>(kTopK) * kMask * kMask,
                               cudaMemcpyDeviceToHost, stream));
}

std::vector<LayoutBox> DfineLayout::collect(float score_thresh) const {
  if (pp_) return collect_v3(score_thresh);
  std::vector<LayoutBox> out;
  const float inv = 1.f / lb_.scale;
  auto cx = [&](float v) { return std::clamp((v - lb_.x0) * inv, 0.f, static_cast<float>(page_w_)); };
  auto cy = [&](float v) { return std::clamp((v - lb_.y0) * inv, 0.f, static_cast<float>(page_h_)); };
  for (int i = 0; i < kTopK; ++i) {
    const float s = h_scores_.get()[i];
    const int c = h_labels_.get()[i];
    if (s < score_thresh || c < 0 || c >= static_cast<int>(kDfineLabels.size())) continue;
    const float *b = h_boxes_.get() + 4 * i;
    LayoutBox lb{c, s, cx(b[0]), cy(b[1]), cx(b[2]), cy(b[3])};
    if (lb.x1 - lb.x0 < 1.f || lb.y1 - lb.y0 < 1.f) continue;
    out.push_back(lb);
  }
  std::ranges::sort(out, {}, [](const LayoutBox &b) { return -b.score; });
  // D-FINE (set prediction, no NMS) now and then returns one object twice: two boxes of the same
  // class at nearly the same place. A second Table box then gets a geometry grid of the same text
  // next to LayoutNet's table (the table is emitted twice). Keep the higher-scoring box of each
  // same-class pair with IoU >= 0.8.
  auto iou = [](const LayoutBox &a, const LayoutBox &b) {
    const float ix = std::min(a.x1, b.x1) - std::max(a.x0, b.x0), iy = std::min(a.y1, b.y1) - std::max(a.y0, b.y0);
    if (ix <= 0 || iy <= 0) return 0.f;
    const float i = ix * iy;
    return i / ((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - i);
  };
  std::vector<LayoutBox> kept;
  kept.reserve(out.size());
  for (const LayoutBox &b : out) {
    bool dup = false;
    for (const LayoutBox &k : kept)
      if (k.cls == b.cls && iou(k, b) >= 0.8f) { dup = true; break; }
    if (!dup) kept.push_back(b);
  }
  return kept;
}

// PP-DocLayoutV3: boxes (cx, cy, w, h of the stretched input, 0..1) back on the page, classes mapped to D-FINE's,
// each region's outline from its mask inside the box (as the reference post-processing crops it).
std::vector<LayoutBox> DfineLayout::collect_v3(float score_thresh) const {
  const float W = static_cast<float>(page_w_), H = static_cast<float>(page_h_);
  const float cw = W / kMask, ch = H / kMask;  // page px per mask cell
  std::vector<LayoutBox> out;
  for (int i = 0; i < kTopK; ++i) {
    const float s = h_scores_.get()[i];
    const int pc = h_labels_.get()[i];
    if (s < score_thresh || pc < 0 || pc >= static_cast<int>(kPPLabels.size())) continue;
    LayoutBox lb;
    lb.score = s, lb.pp_cls = pc;
    std::vector<Pt> quad;
    if (pp_ == 4) {
      // V4: corners = centre + offset - 0.5 (top-left, top-right, bottom-right, bottom-left); the box encloses them.
      const float *b = h_boxes_.get() + 10 * i;
      for (int k = 0; k < 4; ++k)
        quad.push_back({std::clamp((b[0] + b[2 + 2 * k] - 0.5f) * W, 0.f, W), std::clamp((b[1] + b[3 + 2 * k] - 0.5f) * H, 0.f, H)});
      lb.x0 = lb.x1 = quad[0][0], lb.y0 = lb.y1 = quad[0][1];
      for (const Pt &v : quad) lb.x0 = std::min(lb.x0, v[0]), lb.x1 = std::max(lb.x1, v[0]), lb.y0 = std::min(lb.y0, v[1]), lb.y1 = std::max(lb.y1, v[1]);
    } else {
      const float *b = h_boxes_.get() + 4 * i;
      lb.x0 = std::clamp((b[0] - 0.5f * b[2]) * W, 0.f, W), lb.x1 = std::clamp((b[0] + 0.5f * b[2]) * W, 0.f, W);
      lb.y0 = std::clamp((b[1] - 0.5f * b[3]) * H, 0.f, H), lb.y1 = std::clamp((b[1] + 0.5f * b[3]) * H, 0.f, H);
    }
    if (lb.x1 - lb.x0 < 1.f || lb.y1 - lb.y0 < 1.f) continue;
    const int m = kPPToDfine[static_cast<size_t>(pc)];
    if (m == -1) continue;
    lb.cls = m == -2 ? (0.5f * (lb.y0 + lb.y1) < 0.5f * H ? 5 : 4) : m == -3 ? 3 : m;
    const int mx0 = std::clamp(static_cast<int>(std::lround(lb.x0 / cw)), 0, kMask);
    const int mx1 = std::clamp(static_cast<int>(std::lround(lb.x1 / cw)), 0, kMask);
    const int my0 = std::clamp(static_cast<int>(std::lround(lb.y0 / ch)), 0, kMask);
    const int my1 = std::clamp(static_cast<int>(std::lround(lb.y1 / ch)), 0, kMask);
    lb.tol = std::max(cw, ch);
    if (pp_ == 4) {
      // A quad is its outline; it is used (HP_V3_SHAPE != none) when tilted enough to leave out >= 10% of its box.
      static const std::string mode = std::getenv("HP_V3_SHAPE") ? std::getenv("HP_V3_SHAPE") : "poly";
      const float box = (lb.x1 - lb.x0) * (lb.y1 - lb.y0), miss = box - poly_area(quad);
      lb.shaped = mode != "none" && miss >= 0.1f * box && miss >= 6 * cw * ch;
      lb.poly = std::move(quad);
    } else if (mx1 > mx0 && my1 > my0) {
      const int gw = mx1 - mx0, gh = my1 - my0;
      std::vector<uint8_t> g(static_cast<size_t>(gw) * gh);
      const uint8_t *mk = h_masks_.get() + static_cast<size_t>(i) * kMask * kMask;
      for (int y = 0; y < gh; ++y)
        for (int x = 0; x < gw; ++x) g[static_cast<size_t>(y) * gw + x] = mk[static_cast<size_t>(y + my0) * kMask + x + mx0];
      std::vector<Pt> q = outline(g, gw, gh);
      for (Pt &v : q) v = {std::clamp((v[0] + mx0) * cw, lb.x0, lb.x1), std::clamp((v[1] + my0) * ch, lb.y0, lb.y1)};
      float per = 0;
      for (size_t k = 0; k < q.size(); ++k)
        per += std::hypot(q[(k + 1) % q.size()][0] - q[k][0], q[(k + 1) % q.size()][1] - q[k][1]);
      q = simplify(q, 0.004f * per);
      if (q.size() >= 4) {
        // Which outlines containment tests use (HP_V3_SHAPE): poly (default) only a true outline, more than four
        // corners, that leaves out a real part of the box; rect also a mask rectangle smaller than the box (most of
        // those are the mask disagreeing with the box, not a shape: 4,232 of 5,379 on OmniDocBench); none: boxes.
        static const std::string mode = std::getenv("HP_V3_SHAPE") ? std::getenv("HP_V3_SHAPE") : "poly";
        const float box = (lb.x1 - lb.x0) * (lb.y1 - lb.y0), miss = box - poly_area(q);
        const bool cut = miss >= 0.1f * box && miss >= 6 * cw * ch;
        lb.shaped = mode == "rect" ? cut : mode == "poly" ? cut && q.size() > 4 : false;
        lb.poly = std::move(q);
      }
    }
    if (lb.poly.empty()) lb.poly = {{lb.x0, lb.y0}, {lb.x1, lb.y0}, {lb.x1, lb.y1}, {lb.x0, lb.y1}};
    out.push_back(std::move(lb));
  }
  std::ranges::sort(out, {}, [](const LayoutBox &b) { return -b.score; });
  auto iou = [](const LayoutBox &a, const LayoutBox &b) {
    const float ix = std::min(a.x1, b.x1) - std::max(a.x0, b.x0), iy = std::min(a.y1, b.y1) - std::max(a.y0, b.y0);
    if (ix <= 0 || iy <= 0) return 0.f;
    const float i = ix * iy;
    return i / ((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - i);
  };
  std::vector<LayoutBox> kept;
  for (LayoutBox &b : out) {
    bool dup = false;
    for (const LayoutBox &k : kept)
      if (k.cls == b.cls && iou(k, b) >= 0.8f) { dup = true; break; }
    if (!dup) kept.push_back(std::move(b));
  }
  // A formula number joins the display formula beside it (same row, the nearest one), else stays a text region.
  for (LayoutBox &n : kept) {
    if (n.pp_cls != 11) continue;
    LayoutBox *f = nullptr;
    float gap = 1e30f;
    for (LayoutBox &o : kept) {
      if (o.pp_cls != 5) continue;
      const float ov = std::min(o.y1, n.y1) - std::max(o.y0, n.y0);
      if (ov < 0.5f * std::min(o.y1 - o.y0, n.y1 - n.y0)) continue;
      const float d = std::max(o.x0 - n.x1, n.x0 - o.x1);
      if (d < gap && d < 0.3f * W) gap = d, f = &o;
    }
    if (!f) continue;
    f->x0 = std::min(f->x0, n.x0), f->y0 = std::min(f->y0, n.y0), f->x1 = std::max(f->x1, n.x1), f->y1 = std::max(f->y1, n.y1);
    f->poly = {{f->x0, f->y0}, {f->x1, f->y0}, {f->x1, f->y1}, {f->x0, f->y1}}, f->shaped = false;
    n.pp_cls = -11;  // merged into the formula
  }
  std::erase_if(kept, [](const LayoutBox &b) { return b.pp_cls == -11; });
  return kept;
}

}  // namespace hp
