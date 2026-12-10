#include "script_router.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <tuple>

#include <nlohmann/json.hpp>

#include "core/common/cuda/cuda_check.h"
#include "engine_build.h"
#include "script.h"

namespace hp {
namespace {

constexpr float kPadY = 0.2f, kPadX = 0.3f;  // indra rec_preproc.PAD_Y / PAD_X (box heights)
constexpr int kWidthMultiple = 8, kMinBatchWidth = 32;
constexpr float kRouteSure = 0.95f;          // indra pipeline.ROUTE_SURE
constexpr float kMinConf = 0.5f;             // indra pipeline.MIN_CONF: a reading under it is empty
constexpr float kBaseGate = 0.95f;           // hp lines under this confidence are also read by Indra's base
constexpr int kSample = 8;  // reads per recognizer and page before the rest are read only if one is foreign
// A script group / script with this share of a page's line width and at least this many lines is one of the page's
// own; the rest is overruled by the majority. One line is not enough: a sideways axis label read as Hebrew on a
// figure page, whose other lines are tick numbers (no script), passed the share alone.
constexpr double kPageShare = 0.25;
constexpr int kPageLines = 3;
constexpr int kGroupBase = 0, kGroupCjk = 1, kGroupRtl = 2, kGroupWorld = 3;
constexpr const char *kGroupNames[ScriptRouter::kGroups] = {"base", "cjk", "rtl", "world"};

nvinfer1::Dims dims(std::initializer_list<int64_t> v) {
  nvinfer1::Dims d{};
  d.nbDims = static_cast<int32_t>(v.size());
  int i = 0;
  for (int64_t x : v) d.d[i++] = x;
  return d;
}

// numpy.percentile (linear) of a u8 region from its histogram (indra rec_preproc._percentiles).
std::array<float, 3> percentiles(const int *hist) {
  std::array<long, 256> cum{};
  long n = 0;
  for (int i = 0; i < 256; ++i) cum[static_cast<size_t>(i)] = n += hist[i];
  std::array<float, 3> out{};
  const float qs[3] = {0.02f, 0.5f, 0.98f};
  auto search = [&](long v) {  // np.searchsorted(cum, v, side="right")
    return static_cast<float>(std::upper_bound(cum.begin(), cum.end(), v) - cum.begin());
  };
  for (int k = 0; k < 3; ++k) {
    const double x = qs[k] * static_cast<double>(n - 1);
    const long i = static_cast<long>(std::floor(x));
    const double g = x - static_cast<double>(i);
    const float lo = search(i), hi = search(std::min(i + 1, n - 1)), d = hi - lo;
    out[static_cast<size_t>(k)] = g >= 0.5 ? static_cast<float>(hi - d * (1 - g)) : static_cast<float>(lo + d * g);
  }
  return out;
}

// indra rec_preproc.crop_line geometry: the window around a line box and its output width.
RouterCrop crop_of(const std::array<float, 4> &b, int height, int window, float xscale, int dark) {
  const float pad_y = (window * (1 + 2 * kPadY) - 1) / 2;
  const int out_h = height * window;
  const float h = std::max(1.f, b[3] - b[1]);
  const float X0 = b[0] - kPadX * h, X1 = b[2] + kPadX * h, Y0 = b[1] - pad_y * h, Y1 = b[3] + pad_y * h;
  RouterCrop c{};
  c.ix0 = static_cast<int>(std::floor(X0));
  c.iy0 = static_cast<int>(std::floor(Y0));
  c.cw = std::max(1, static_cast<int>(std::ceil(X1)) - c.ix0);
  c.ch = std::max(1, static_cast<int>(std::ceil(Y1)) - c.iy0);
  int w = std::max(kWidthMultiple, std::min(ScriptRouter::kMaxWidth,
                                            static_cast<int>(std::lround(static_cast<double>(c.cw) * out_h / c.ch))));
  if (xscale != 1.f)  // rec_preproc.widen
    w = std::max(kWidthMultiple, std::min(ScriptRouter::kMaxWidth, static_cast<int>(std::lround(w * xscale))));
  c.out_w = w;
  c.dark = dark;
  return c;
}

// Batches of lines in order of crop width: [at, end) of `order`, and whether the batch needs the wide profile
// (a line over kRouterNarrow px); at most router_batch(model, wide) lines each (the plans' profiles).
std::vector<std::tuple<size_t, size_t, bool>> plan_batches(const std::vector<int> &width, std::string_view model,
                                                           std::vector<size_t> &order) {
  order.resize(width.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return width[a] < width[b]; });
  std::vector<std::tuple<size_t, size_t, bool>> out;
  for (size_t at = 0; at < order.size();) {
    size_t end = at;
    bool wide = false;
    while (end < order.size()) {
      const bool w = width[order[end]] > kRouterNarrow;
      if (static_cast<int64_t>(end - at + 1) > router_batch(model, wide || w)) break;
      wide = wide || w;
      ++end;
    }
    out.emplace_back(at, end, wide);
    at = end;
  }
  return out;
}

std::string read_file(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

}  // namespace

bool ScriptRouter::load(const std::string &plan_dir) {
  const nlohmann::json meta = nlohmann::json::parse(read_file(plan_dir + "/indra/vocab.json"));
  height_ = meta.value("rec_height", 32);
  window_ = meta.value("rec_window", 3);
  script_ = std::make_unique<hp::core::engine::TrtEngine>(plan_dir + "/indra_script.plan");
  if (!script_->load()) return false;
  for (int g = 0; g < kGroups; ++g) {
    Rec &r = recs_[static_cast<size_t>(g)];
    r.engine = std::make_unique<hp::core::engine::TrtEngine>(plan_dir + "/indra_rec_" + kGroupNames[g] + ".plan");
    if (!r.engine->load()) return false;
    r.name = std::string("rec_") + kGroupNames[g];
    r.vocab = CtcVocab::from_json(meta.at(kGroupNames[g]).dump());
    r.classes = static_cast<int>(r.vocab.chars.size()) + 1;
    r.height = g == kGroupBase ? height_ * window_ : height_;
    r.xscale = g == kGroupRtl ? meta.value("xscale_rtl", 1.5f) : 1.f;
  }
  // Per-batch buffers (at most kMaxBatch lines); the ink maps and logits grow with use.
  crops_.reset(kMaxBatch), h_crops_.reset(kMaxBatch);
  widths_.reset(kMaxBatch), h_widths_.reset(kMaxBatch), lens_.reset(kMaxBatch), h_lens_.reset(kMaxBatch);
  hist_.reset(static_cast<size_t>(kMaxBatch) * 256), h_hist_.reset(static_cast<size_t>(kMaxBatch) * 256);
  hist_boxes_.reset(kMaxBatch), h_hist_boxes_.reset(kMaxBatch);
  h_out_.reset(static_cast<size_t>(kMaxBatch) * kGroups);
  return true;
}

int ScriptRouter::make_batch(const hp::core::GpuImage &page, const std::vector<std::array<float, 4>> &boxes,
                             const std::vector<int> &idx, const std::vector<int> &dark, int height, int window,
                             float xscale, cudaStream_t s) {
  const int n = static_cast<int>(idx.size());
  int wmax = kMinBatchWidth;
  for (int k = 0; k < n; ++k) {
    const size_t j = static_cast<size_t>(idx[static_cast<size_t>(k)]);
    h_crops_.get()[k] = crop_of(boxes[j], height, window, xscale, dark[j]);
    h_widths_.get()[k] = h_crops_.get()[k].out_w;
    wmax = std::max(wmax, h_crops_.get()[k].out_w);
  }
  wmax = (wmax + kWidthMultiple - 1) / kWidthMultiple * kWidthMultiple;
  const int out_h = height * window;
  const size_t need = static_cast<size_t>(n) * out_h * wmax;
  if (in_cap_ < need) in_.reset(in_cap_ = need);
  CUDA_CHECK(cudaMemcpyAsync(crops_.get(), h_crops_.get(), sizeof(RouterCrop) * n, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(widths_.get(), h_widths_.get(), sizeof(int64_t) * n, cudaMemcpyHostToDevice, s));
  launch_line_crops(static_cast<const uint8_t *>(page.data), page.step, page.cols, page.rows, crops_.get(), n, out_h,
                    wmax, in_.get(), s);
  return wmax;
}

std::vector<std::pair<std::string, float>> ScriptRouter::read(Rec &rec, const hp::core::GpuImage &page,
                                                              const std::vector<std::array<float, 4>> &boxes,
                                                              const std::vector<int> &idx, const std::vector<int> &dark,
                                                              int window, cudaStream_t s) {
  std::vector<std::pair<std::string, float>> out(idx.size(), {std::string(), 0.f});
  if (idx.empty()) return out;
  std::vector<int> width(idx.size());
  for (size_t k = 0; k < idx.size(); ++k)
    width[k] = crop_of(boxes[static_cast<size_t>(idx[k])], height_, window, rec.xscale, 0).out_w;
  std::vector<size_t> order;
  for (const auto &[at, end, wide] : plan_batches(width, rec.name, order)) {
    std::vector<int> sel;
    for (size_t k = at; k < end; ++k) sel.push_back(idx[order[k]]);
    const int B = static_cast<int>(sel.size());
    const int wb = make_batch(page, boxes, sel, dark, height_, window, rec.xscale, s);
    auto &e = *rec.engine;
    e.select_profile(wide ? 1 : 0, s);
    if (!e.set_input_shape("x", dims({B, 1, rec.height, wb})) || !e.set_input_shape("widths", dims({B})))
      throw std::runtime_error("script router: bad input shape");
    const nvinfer1::Dims ld = e.tensor_shape("logits");
    const int T = static_cast<int>(ld.d[1]);
    const size_t steps = static_cast<size_t>(B) * T;
    if (out_cap_ < steps * rec.classes) out_.reset(out_cap_ = steps * rec.classes);
    if (steps_cap_ < steps) {
      steps_cap_ = steps;
      ids_.reset(steps), argmax_.reset(steps), pmax_.reset(steps), h_argmax_.reset(steps), h_pmax_.reset(steps);
    }
    e.set_tensor_address("x", in_.get());
    e.set_tensor_address("widths", widths_.get());
    e.set_tensor_address("ids", ids_.get());
    e.set_tensor_address("lengths", lens_.get());
    e.set_tensor_address("logits", out_.get());
    if (!e.execute(s)) throw std::runtime_error("script router: recognizer failed");
    launch_step_peaks(out_.get(), static_cast<int>(steps), rec.classes, argmax_.get(), pmax_.get(), s);
    CUDA_CHECK(cudaMemcpyAsync(h_argmax_.get(), argmax_.get(), sizeof(int) * steps, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(h_pmax_.get(), pmax_.get(), sizeof(float) * steps, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(h_lens_.get(), lens_.get(), sizeof(int64_t) * B, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    for (int k = 0; k < B; ++k) {
      const int n = static_cast<int>(std::min<int64_t>(h_lens_.get()[k], T));
      const int *seq = h_argmax_.get() + static_cast<size_t>(k) * T;
      const float *pm = h_pmax_.get() + static_cast<size_t>(k) * T;
      std::vector<int> ids;
      double sum = 0;
      for (int t = 0; t < n; ++t)
        if (seq[t] != 0 && (t == 0 || seq[t] != seq[t - 1])) ids.push_back(seq[t]), sum += pm[t];
      const float conf = ids.empty() ? 0.f : static_cast<float>(sum / ids.size());
      std::string text = conf >= kMinConf ? rec.vocab.decode(ids) : std::string();
      out[order[at + static_cast<size_t>(k)]] = {std::move(text), conf};
    }
  }
  return out;
}

void ScriptRouter::warmup(const hp::core::GpuImage &page, const std::vector<hp::core::Box> &boxes, cudaStream_t s) {
  std::vector<std::pair<std::string, float>> texts(boxes.size(), {std::string(), 0.f});
  (void)route(page, boxes, texts, s);  // the classifier and the base recognizer (hp confidence 0)
  std::vector<std::array<float, 4>> bb;
  for (const auto &b : boxes) {
    const auto a = hp::core::aabb(b);
    bb.push_back({static_cast<float>(a[0]), static_cast<float>(a[1]), static_cast<float>(a[2]), static_cast<float>(a[3])});
  }
  std::vector<int> idx(boxes.size()), dark(boxes.size(), 0);
  std::iota(idx.begin(), idx.end(), 0);
  for (int g = 1; g < kGroups; ++g) (void)read(recs_[static_cast<size_t>(g)], page, bb, idx, dark, 1, s);
}

ScriptRouteStats ScriptRouter::route(const hp::core::GpuImage &page, const std::vector<hp::core::Box> &boxes,
                                     std::vector<std::pair<std::string, float>> &texts, cudaStream_t s) {
  ScriptRouteStats st;
  const size_t n = boxes.size();
  if (n == 0) return st;
  std::vector<std::array<float, 4>> bb(n);
  for (size_t i = 0; i < n; ++i) {
    const auto a = hp::core::aabb(boxes[i]);
    bb[i] = {static_cast<float>(a[0]), static_cast<float>(a[1]), static_cast<float>(a[2]), static_cast<float>(a[3])};
  }
  // A page whose confident Latin readings (hp confidence >= kBaseGate) hold more than 80% of its line width can
  // keep no replacement: the script vote below needs kPageShare (25%) of the final script width for a foreign
  // script, and at most the other 20% < 25% of the Latin width could turn foreign. Those lines are not read again
  // (the base gate), so the whole route (histograms, classifier, Indra reads) is skipped. Latin only: Han / kana
  // readings are hp's own scripts but the cjk recognizer can still replace them with Hangul.
  {
    double all = 0, latin = 0;
    for (size_t i = 0; i < n; ++i) {
      const double w = bb[i][2] - bb[i][0];
      all += w;
      if (texts[i].second >= kBaseGate && main_script(texts[i].first) == "LATIN") latin += w;
    }
    if (latin > 0.8 * all) return st;
  }
  // Light-on-dark lines (indra rec_preproc.is_dark_line), from the grey histogram of each box.
  std::vector<int> dark(n, 0);
  for (size_t at = 0; at < n; at += kMaxBatch) {
    const int B = static_cast<int>(std::min<size_t>(kMaxBatch, n - at));
    for (int k = 0; k < B; ++k) {
      const auto &b = bb[at + static_cast<size_t>(k)];
      const int x0 = std::clamp(static_cast<int>(b[0]), 0, page.cols - 1), y0 = std::clamp(static_cast<int>(b[1]), 0, page.rows - 1);
      const int x1 = std::clamp(static_cast<int>(b[2]), x0, page.cols - 1), y1 = std::clamp(static_cast<int>(b[3]), y0, page.rows - 1);
      h_hist_boxes_.get()[k] = make_int4(x0, y0, x1, y1);
    }
    CUDA_CHECK(cudaMemcpyAsync(hist_boxes_.get(), h_hist_boxes_.get(), sizeof(int4) * B, cudaMemcpyHostToDevice, s));
    launch_line_hist(static_cast<const uint8_t *>(page.data), page.step, page.cols, page.rows, hist_boxes_.get(), B,
                     hist_.get(), s);
    CUDA_CHECK(cudaMemcpyAsync(h_hist_.get(), hist_.get(), sizeof(int) * 256 * B, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    for (int k = 0; k < B; ++k) {
      const auto [lo, med, hi] = percentiles(h_hist_.get() + static_cast<size_t>(k) * 256);
      dark[at + static_cast<size_t>(k)] = hi - med > 2 * (med - lo) + 8 ? 1 : 0;
    }
  }
  // Groups (script.onnx).
  std::vector<int> group(n, kGroupBase);
  std::vector<bool> sure(n, true);
  std::vector<int> width(n);
  for (size_t i = 0; i < n; ++i) width[i] = crop_of(bb[i], height_, 1, 1.f, 0).out_w;
  std::vector<size_t> order;
  for (const auto &[at, end, wide] : plan_batches(width, "script", order)) {
    std::vector<int> sel;
    for (size_t k = at; k < end; ++k) sel.push_back(static_cast<int>(order[k]));
    const int B = static_cast<int>(sel.size());
    const int wb = make_batch(page, bb, sel, dark, height_, 1, 1.f, s);
    script_->select_profile(wide ? 1 : 0, s);
    if (!script_->set_input_shape("x", dims({B, 1, height_, wb})) || !script_->set_input_shape("widths", dims({B})))
      throw std::runtime_error("script router: bad script input shape");
    if (out_cap_ < static_cast<size_t>(kMaxBatch) * kGroups) out_.reset(out_cap_ = static_cast<size_t>(kMaxBatch) * kGroups);
    script_->set_tensor_address("x", in_.get());
    script_->set_tensor_address("widths", widths_.get());
    script_->set_tensor_address("p", out_.get());
    if (!script_->execute(s)) throw std::runtime_error("script router: script.onnx failed");
    CUDA_CHECK(cudaMemcpyAsync(h_out_.get(), out_.get(), sizeof(float) * B * kGroups, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    for (int k = 0; k < B; ++k) {
      const float *p = h_out_.get() + static_cast<size_t>(k) * kGroups;
      const int g = static_cast<int>(std::max_element(p, p + kGroups) - p);
      group[static_cast<size_t>(sel[static_cast<size_t>(k)])] = g;
      sure[static_cast<size_t>(sel[static_cast<size_t>(k)])] = p[g] > kRouteSure;
    }
  }
  st.lines = static_cast<int>(n);
  // Page vote: the page's group is the one holding most of its line width, and every line takes it. A per-line
  // group put smudged table cells and sideways axis labels of an English scan through the Hebrew / CJK
  // recognizers ("NI כאטאפ3 וא סואא3"); a page is in one script, and the odd line the classifier calls
  // otherwise is far more often a misread than a quotation.
  // A group holding at least kPageShare of the width is a page script too (a bilingual page: Kannada next to
  // Marathi); smaller ones are overruled (pure majority turned a Kannada + Devanagari report's Marathi into junk).
  {
    std::array<double, kGroups> mass{};
    std::array<int, kGroups> count{};
    double total = 0;
    for (size_t i = 0; i < n; ++i) {
      const auto g = static_cast<size_t>(group[i]);
      mass[g] += bb[i][2] - bb[i][0], total += bb[i][2] - bb[i][0], ++count[g];
    }
    const int page_group = static_cast<int>(std::max_element(mass.begin(), mass.end()) - mass.begin());
    for (size_t i = 0; i < n; ++i) {
      const auto g = static_cast<size_t>(group[i]);
      if (mass[g] < kPageShare * total || count[g] < kPageLines) group[i] = page_group;
    }
  }
  // (CJK misreads in Latin lines - "19号2" - are read again without CJK before the router: ocr_stage.cpp.)
  // Readings: Indra's base for base lines hp is unsure of (or the classifier is), the group recognizers for
  // cjk / rtl / world lines; a line read twice keeps the more confident reading (the first on a tie).
  std::vector<std::vector<int>> sel(kGroups);
  for (size_t i = 0; i < n; ++i) {
    const int g = group[i];
    if ((g == kGroupBase || !sure[i]) && (texts[i].second < kBaseGate || !sure[i]))
      sel[kGroupBase].push_back(static_cast<int>(i));
    if (g != kGroupBase) sel[static_cast<size_t>(g)].push_back(static_cast<int>(i));
  }
  std::vector<std::pair<std::string, float>> best(n, {std::string(), -1.f});
  // A recognizer only matters for lines in a script hp's dictionary lacks, and a page in such a script has many of
  // its lines. So each recognizer first reads its kSample widest candidates, and the rest only when one of those
  // reads in a foreign script: a Latin scan, where hp is unsure of most lines (and the classifier of some), costs
  // at most kSample reads per recognizer instead of one per line.
  auto read_into = [&](int g, const std::vector<int> &idx) {
    (g == kGroupBase ? st.base_reads : st.group_reads) += static_cast<int>(idx.size());
    auto reads = read(recs_[static_cast<size_t>(g)], page, bb, idx, dark, g == kGroupBase ? window_ : 1, s);
    bool foreign = false;
    for (size_t k = 0; k < idx.size(); ++k) {
      foreign = foreign || foreign_script(has_rtl(reads[k].first) ? rtl_flip(reads[k].first) : reads[k].first);
      auto &b = best[static_cast<size_t>(idx[k])];
      if (reads[k].second > b.second) b = std::move(reads[k]);
    }
    return foreign;
  };
  for (int g = 0; g < kGroups; ++g) {
    auto &idx = sel[static_cast<size_t>(g)];
    if (idx.empty()) continue;
    if (static_cast<int>(idx.size()) <= kSample) {
      read_into(g, idx);
      continue;
    }
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
      const auto &A = bb[static_cast<size_t>(a)], &B = bb[static_cast<size_t>(b)];
      return A[2] - A[0] > B[2] - B[0];
    });
    if (read_into(g, std::vector<int>(idx.begin(), idx.begin() + kSample)))
      read_into(g, std::vector<int>(idx.begin() + kSample, idx.end()));
  }
  std::vector<std::pair<std::string, float>> was(n);
  std::vector<char> replaced(n, 0);
  for (size_t i = 0; i < n; ++i) {
    std::string &t = best[i].first;
    if (t.empty()) continue;
    if (has_rtl(t)) t = rtl_flip(t);  // the recognizers write right-to-left text in visual order
    if (t == texts[i].first) continue;
    if (!foreign_script(t)) continue;
    was[i] = std::move(texts[i]);
    texts[i] = {std::move(t), best[i].second};
    replaced[i] = 1;
  }
  // Script vote over the page's final lines (by width): a replacement in another script than the page's goes
  // back to hp's reading. The base group holds Latin, Greek, Cyrillic and Indic, so the group vote alone lets a
  // Cyrillic misread of a smudged line stand on an English page.
  std::map<std::string, std::pair<double, int>> mass;  // script -> (width, lines)
  double total = 0;
  for (size_t i = 0; i < n; ++i) {
    const std::string s = main_script(texts[i].first);
    if (s.empty() || s == "COMMON") continue;
    auto &m = mass[s];
    m.first += bb[i][2] - bb[i][0], ++m.second, total += bb[i][2] - bb[i][0];
  }
  for (size_t i = 0; i < n; ++i) {
    if (!replaced[i]) continue;
    const std::string s = main_script(texts[i].first);
    const auto it = mass.find(s);
    if (it != mass.end() && (it->second.first < kPageShare * total || it->second.second < kPageLines)) {
      texts[i] = std::move(was[i]);
      continue;
    }
    ++st.replaced;
  }
  return st;
}

}  // namespace hp
