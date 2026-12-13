#include "ocr_stage.h"
#include <format>
#include "core/common/log/logger.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "core/common/cuda/cuda_check.h"
#include "script.h"
#include "script_text.h"

namespace hp {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// liteparse drops OCR lines at or below this confidence.
constexpr float kMinRecConfidence = 0.1f;

// Text-layer-guided reads (unusable glyphs re-read from pixels at their own
// box) on a page whose usable text layer holds real text and no CJK exclude the
// CJK classes (script.h): such a glyph sits inside Latin text, and a CJK read of
// it is a misread math glyph, fraction bar or bracket. Detected text (images,
// OCR regions, scans) always keeps the full dictionary, so CJK in a figure of
// an English page is still read.
constexpr int kMinCharsForScript = 100;
// OCR lines with at most this many CJK characters on a mostly non-CJK page are read again without CJK (finish_ocr).
constexpr int kMaxStrayCjk = 3;
// --rec-model nano: lines nano reads with a confidence under this are read by PP-OCR tiny too (finish_ocr).
constexpr float kNanoUnsure = 0.9f;

bool non_cjk_page(const PageText &pt) {
  int chars = 0;
  for (const TextItem &it : pt.items) {
    if (it.unusable || it.dropped) continue;
    for (size_t i = 0; i < it.text.size();) {
      const char32_t c = next_codepoint(it.text, i);
      if (is_cjk(c)) return false;
      if (c > U' ') ++chars;
    }
  }
  return chars >= kMinCharsForScript;
}
// Page px of context kept around each OCR region when packing.
constexpr int kRegionMargin = 12;
// Pack only if the canvas is < 60% of the full-page det input. Heuristic, not
// tuned: above it, the saving in det pixels is small next to the extra crop
// launch and the risk of splitting text at region edges.
constexpr double kMaxPackedShare = 0.6;

bool center_in_regions(const Route &rt, const RectF &b) {
  const float cx = 0.5f * (b.x0 + b.x1), cy = 0.5f * (b.y0 + b.y1);
  for (const auto &r : rt.regions)
    if (cx >= r.x0 - 2 && cx <= r.x1 + 2 && cy >= r.y0 - 2 && cy <= r.y1 + 2) return true;
  return false;
}

// Pack a partial page's OCR regions for region-only det. False when a full-page
// det is cheaper (regions cover most of the page) or the canvas would not fit.
bool plan_region_det(const Route &rt, const PageGeometry &g, const TextDet &det, RegionPack &pack) {
  if (rt.kind != kPartial || rt.regions.empty()) return false;
  const float k = g.px_per_pt(), s = det.page_scale(g.w, g.h);
  std::vector<PackedRegion> rects;
  for (const auto &r : rt.regions) {
    const int x0 = std::max(0, static_cast<int>(r.x0 * k) - kRegionMargin);
    const int y0 = std::max(0, static_cast<int>(r.y0 * k) - kRegionMargin);
    const int x1 = std::min(g.w, static_cast<int>(r.x1 * k) + kRegionMargin + 1);
    const int y1 = std::min(g.h, static_cast<int>(r.y1 * k) + kRegionMargin + 1);
    if (x1 - x0 >= 4 && y1 - y0 >= 4) rects.push_back({x0, y0, x1 - x0, y1 - y0, 0, 0, 0, 0});
  }
  if (rects.empty()) return false;
  const int full_w = std::max(32, static_cast<int>(g.w * s + 0.5f));
  const int full_h = std::max(32, static_cast<int>(g.h * s + 0.5f));
  pack.pack(rects, s, std::min(det.max_side(), full_w));
  return pack.canvas_w <= det.max_side() && pack.canvas_h <= det.max_side() &&
         static_cast<double>(pack.canvas_w) * pack.canvas_h < kMaxPackedShare * full_w * full_h;
}

// Det on the packed canvas: write the canvas and queue det (no wait).
void launch_region_det(ModelSet &m, LayoutLane &lane, const RegionPack &pack, const PageGeometry &g) {
  TextDet &det = m.det();
  const cudaStream_t s = m.ocr_stream();
  float *in = det.canvas_input(pack.canvas_w, pack.canvas_h);
  CUDA_CHECK(cudaMemsetAsync(in, 0, sizeof(float) * 3 * pack.canvas_w * pack.canvas_h, s));
  CropBatch &crops = m.det_crops();
  crops.clear();
  int pw = 0, ph = 0;
  for (const auto &r : pack.regions)
    crops.add_det_region(r.x, r.y, r.w, r.h, static_cast<float>(r.pw) / r.w, in, pack.canvas_w, pack.canvas_h, r.ox,
                         r.oy, pw, ph);
  crops.launch(lane.page.get(), static_cast<size_t>(g.w) * 3, g.w, g.h, s);
  det.enqueue(s);
}

// Canvas boxes of a region det mapped back to page px.
std::vector<hp::core::Box> region_boxes_to_page(const std::vector<hp::core::Box> &canvas_boxes, const RegionPack &pack,
                                                const PageGeometry &g) {
  std::vector<hp::core::Box> boxes;
  for (const auto &q : canvas_boxes) {
    float cx = 0, cy = 0;
    for (int k = 0; k < 4; ++k) {
      cx += q[k][0] * 0.25f;
      cy += q[k][1] * 0.25f;
    }
    const PackedRegion *r = nullptr;
    if (!pack.to_page(cx, cy, r)) continue;  // in the gap between packed regions
    const float sx = static_cast<float>(r->w) / r->pw, sy = static_cast<float>(r->h) / r->ph;
    hp::core::Box b;
    for (int k = 0; k < 4; ++k)
      b[k] = {std::clamp(static_cast<int>(std::lround(r->x + (q[k][0] - r->ox) * sx)), 0, g.w - 1),
              std::clamp(static_cast<int>(std::lround(r->y + (q[k][1] - r->oy) * sy)), 0, g.h - 1)};
    boxes.push_back(b);
  }
  return boxes;
}

}  // namespace

OcrPlan plan_ocr(ModelSet &models, const Route &rt, const PageGeometry &g, bool ocr_enabled) {
  OcrPlan p;
  p.ocr = ocr_enabled && models.has_ocr() && rt.kind != kNative;
  p.need_det = p.ocr && (rt.kind == kFullOcr || !rt.regions.empty());
  p.region_det = p.need_det && plan_region_det(rt, g, models.det(), p.pack);
  return p;
}

void launch_det(ModelSet &m, LayoutLane &lane, OcrJob &job) {
  const auto t = Clock::now();
  job.page = lane.page.get();
  CUDA_CHECK(cudaStreamWaitEvent(m.ocr_stream(), lane.resized));
  if (job.plan.region_det) {
    launch_region_det(m, lane, job.plan.pack, job.g);
    job.out.canvas_px = static_cast<double>(job.plan.pack.canvas_w) * job.plan.pack.canvas_h;
  } else if (job.plan.need_det) {
    m.det().enqueue(m.ocr_stream());
  }
  job.out.det_ms += ms_since(t);
}

void launch_rec(ModelSet &m, OcrJob &job, const PageText &pt, const Route &rt) {
  const auto t_det = Clock::now();
  const PageGeometry &g = job.g;
  std::vector<hp::core::Box> boxes;
  if (job.plan.region_det) boxes = region_boxes_to_page(m.det().collect(), job.plan.pack, g);
  else if (job.plan.need_det) boxes = m.det().collect();
  // Small print (ModelConfig::fine_tier): most of a fully detected page's lines are small. The page is detected
  // again by the larger detector, on the same input, and all its lines go to the larger recognizer.
  const float px = g.px_per_pt();
  if (job.plan.need_det && !job.plan.region_det && (m.has_fine_rec() || m.has_fine_det()) && boxes.size() >= 20) {
    size_t small = 0;
    for (const auto &b : boxes) {
      const auto bb = hp::core::aabb(b);
      small += bb[2] - bb[0] > bb[3] - bb[1] && static_cast<float>(bb[3] - bb[1]) <= m.fine_pt() * px;
    }
    if (small * 10 >= boxes.size() * 6) {
      job.out.small_print = true;
      if (m.has_fine_det()) {
        m.fine_det().take_input(m.det(), m.ocr_stream());
        boxes = m.fine_det().run(m.ocr_stream());
      }
    }
  }
  job.out.det_boxes = static_cast<int>(boxes.size());
  // Box order is left as det emits it. That order is run-dependent: the core
  // CCL/JFA postprocess compacts with atomics, and boxes also jitter by 1-2 px.
  // So two parses of mix100.pdf differ on about half the pages, with run-to-run
  // word F1 0.998-0.999 and identical layout. Sorting boxes (top, left) cut the
  // differing pages from 54 to 24 but lowered Textract word F1 on the 751 IDL
  // scans from 0.8944 to 0.8925 (merge/batching order), so it is not done.

  std::vector<hp::core::Box> &keep = job.keep;
  keep.clear();
  for (const auto &b : boxes) {
    const auto bb = hp::core::aabb(b);
    const RectF r{bb[0] / px, bb[1] / px, bb[2] / px, bb[3] / px};
    if (rt.kind == kPartial && !center_in_regions(rt, r)) continue;
    if (rt.keep_native && overlaps_native(pt, r)) continue;
    keep.push_back(b);
  }
  job.n_detected = keep.size();
  // Text-layer-guided rec: unusable native items, read from pixels at their own
  // box. Padding is vertical only; horizontal neighbours are native text.
  for (const auto &r : rt.rec_boxes) {
    const int pad = std::max(1, static_cast<int>(std::lround(0.15f * r.h() * px)));
    const int x0 = std::clamp(static_cast<int>(std::floor(r.x0 * px)), 0, g.w - 1);
    const int y0 = std::clamp(static_cast<int>(r.y0 * px) - pad, 0, g.h - 1);
    const int x1 = std::clamp(static_cast<int>(std::ceil(r.x1 * px)), 0, g.w - 1);
    const int y1 = std::clamp(static_cast<int>(r.y1 * px) + pad, 0, g.h - 1);
    if (x1 - x0 >= 3 && y1 - y0 >= 3) keep.push_back(hp::core::Box{{{{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}}});
  }
  job.out.direct_rec_boxes = static_cast<int>(rt.rec_boxes.size());
  job.out.rec_boxes = static_cast<int>(keep.size());
  job.out.det_ms += ms_since(t_det);

  const auto t_rec = Clock::now();
  const hp::core::GpuImage img{const_cast<uint8_t *>(job.page), static_cast<size_t>(g.w) * 3, g.h, g.w};
  // Detected lines and text-layer-guided reads are batched apart (the guided ones
  // without the CJK classes on a non-CJK page), in one enqueue.
  // The detected lines of a small-print page go to the small-print recognizer, when there is one.
  job.main_idx.clear(), job.fine_idx.clear();
  for (size_t i = 0; i < keep.size(); ++i)
    (m.has_fine_rec() && job.out.small_print && i < job.n_detected ? job.fine_idx : job.main_idx).push_back(i);
  std::vector<hp::core::Box> detected, guided, fine;
  for (const size_t i : job.main_idx) (i < job.n_detected ? detected : guided).push_back(keep[i]);
  for (const size_t i : job.fine_idx) fine.push_back(keep[i]);
  std::vector<RecGroup> groups;
  if (!guided.empty() && non_cjk_page(pt)) {
    if (!detected.empty()) groups.push_back({&detected, false});
    groups.push_back({&guided, true});
  } else {
    detected.insert(detected.end(), guided.begin(), guided.end());
    groups.push_back({&detected, false});
  }
  m.rec().enqueue(img, groups, m.ocr_stream());
  if (!fine.empty()) {
    const RecGroup g{&fine, false};
    m.fine_rec().enqueue(img, std::span<const RecGroup>(&g, 1), m.ocr_stream());
  }
  job.out.rec_ms += ms_since(t_rec);
}

namespace {
// The page's recognised CJK characters and other letters / digits (the page votes in finish_ocr).
void count_letters(const std::vector<std::pair<std::string, float>> &texts, int &cjk, int &other) {
  for (const auto &t : texts)
    for (size_t k = 0; k < t.first.size();) {
      const char32_t c = next_codepoint(t.first, k);
      if (is_cjk(c)) ++cjk;
      else if ((c >= U'0' && c <= U'9') || (c >= U'A' && c <= U'Z') || (c >= U'a' && c <= U'z') || c >= 0xC0) ++other;
    }
}
}  // namespace

OcrPageResult finish_ocr(ModelSet &m, OcrJob &job) {
  const auto t_rec = Clock::now();
  std::vector<std::pair<std::string, float>> texts(job.keep.size());
  TextRecognizer::Positions pos(job.keep.size());
  {
    auto t = m.rec().collect();
    auto p = m.rec().take_positions();
    for (size_t k = 0; k < job.main_idx.size() && k < t.size(); ++k) {
      texts[job.main_idx[k]] = std::move(t[k]);
      if (k < p.size()) pos[job.main_idx[k]] = std::move(p[k]);
    }
    if (!job.fine_idx.empty()) {
      t = m.fine_rec().collect();
      p = m.fine_rec().take_positions();
      for (size_t k = 0; k < job.fine_idx.size() && k < t.size(); ++k) {
        texts[job.fine_idx[k]] = std::move(t[k]);
        if (k < p.size()) pos[job.fine_idx[k]] = std::move(p[k]);
      }
    }
  }
  OcrPageResult out = std::move(job.out);
  // OCRia-nano reads Latin only (--rec-model nano): the lines it is unsure of are read by PP-OCRv6 tiny too, and
  // PP's reading replaces nano's where its letters are in another script (Han, kana, Hangul, Cyrillic, ...). A Latin
  // line keeps nano's reading: nano reads Latin better (IDL word F1 0.915 vs 0.892), even where it is unsure.
  // A page whose letters are then mostly CJK is a CJK page: PP reads all its lines and every line keeps PP's reading,
  // as without nano (nano's few CJK characters and the lines it read confidently made Chinese pages worse:
  // OmniDocBench simplified Chinese text edit 0.183 -> 0.257 with the line rule alone).
  if (m.has_pp_rec()) {
    const hp::core::GpuImage img{const_cast<uint8_t *>(job.page), static_cast<size_t>(job.g.w) * 3, job.g.h, job.g.w};
    std::vector<std::pair<std::string, float>> ppt(texts.size());
    TextRecognizer::Positions ppp(texts.size());
    std::vector<char> pp_read(texts.size(), 0);
    auto read_pp = [&](const std::vector<size_t> &idx) {
      std::vector<hp::core::Box> boxes;
      for (const size_t i : idx) boxes.push_back(job.keep[i]);
      auto t = m.pp_rec().run(img, boxes, m.ocr_stream(), /*no_cjk=*/false);
      auto p = m.pp_rec().take_positions();
      for (size_t k = 0; k < idx.size() && k < t.size(); ++k) {
        ppt[idx[k]] = std::move(t[k]);
        if (k < p.size()) ppp[idx[k]] = std::move(p[k]);
        pp_read[idx[k]] = 1;
      }
      out.pp_reads += static_cast<int>(idx.size());
    };
    std::vector<size_t> sel;
    for (size_t i = 0; i < texts.size(); ++i)
      if (texts[i].second < kNanoUnsure) sel.push_back(i);
    if (!sel.empty()) read_pp(sel);
    for (const size_t i : sel) {
      const std::string s = main_script(ppt[i].first);
      if (s == "LATIN" || s == "COMMON") continue;
      texts[i] = ppt[i], pos[i] = ppp[i];
      ++out.pp_lines;
    }
    int cjk = 0, other = 0;
    count_letters(texts, cjk, other);
    if (cjk > other) {
      std::vector<size_t> rest;
      for (size_t i = 0; i < texts.size(); ++i)
        if (!pp_read[i]) rest.push_back(i);
      if (!rest.empty()) read_pp(rest);
      for (size_t i = 0; i < texts.size(); ++i) texts[i] = std::move(ppt[i]), pos[i] = std::move(ppp[i]);
      ++out.pp_pages;
    }
  }
  // Page vote (script.h): when most of the page's recognised letters are not CJK, a line with a few CJK characters
  // holds misread glyphs - PP-OCRv6's dictionary is 86% CJK, so a '=' reads as 二, '+' as 十, a smudged '.' as 号
  // ("19号2" in a table of an English scan). Such lines (at most kMaxStrayCjk CJK characters; a real CJK passage
  // on the page is longer) are read again without the CJK classes, as text-layer pages already are.
  {
    int cjk = 0, other = 0;
    count_letters(texts, cjk, other);
    if (other > cjk) {
      const hp::core::GpuImage img{const_cast<uint8_t *>(job.page), static_cast<size_t>(job.g.w) * 3, job.g.h, job.g.w};
      for (const bool fine : {false, true}) {
        if (fine && !m.has_fine_rec()) continue;
        std::vector<size_t> sel;
        std::vector<hp::core::Box> boxes;
        for (const size_t i : fine ? job.fine_idx : job.main_idx) {
          int n = 0;
          for (size_t k = 0; k < texts[i].first.size();) n += is_cjk(next_codepoint(texts[i].first, k));
          if (n >= 1 && n <= kMaxStrayCjk) sel.push_back(i), boxes.push_back(job.keep[i]);
        }
        if (boxes.empty()) continue;
        TextRecognizer &rec = fine ? m.fine_rec() : m.rec();
        auto t = rec.run(img, boxes, m.ocr_stream(), /*no_cjk=*/true);
        auto p = rec.take_positions();
        for (size_t k = 0; k < sel.size() && k < t.size(); ++k) {
          texts[sel[k]] = std::move(t[k]);
          if (k < p.size()) pos[sel[k]] = std::move(p[k]);
        }
        out.stray_cjk_lines += static_cast<int>(sel.size());
      }
    }
  }
  out.rec_ms += ms_since(t_rec);
  // Lines in scripts hp's recognizer does not read are read again by Indra's (script_router.h).
  std::vector<std::string> before;  // lines the router read again lose their positions
  if (m.has_router() && !job.keep.empty() && pos.size() == texts.size())
    for (const auto &t : texts) before.push_back(t.first);
  if (m.has_router() && !job.keep.empty()) {
    const auto t_route = Clock::now();
    const hp::core::GpuImage img{const_cast<uint8_t *>(job.page), static_cast<size_t>(job.g.w) * 3, job.g.h, job.g.w};
    const ScriptRouteStats st = m.router().route(img, job.keep, texts, m.ocr_stream());
    out.script_lines = st.lines;
    out.script_reads = st.base_reads + st.group_reads;
    out.script_replaced = st.replaced;
    out.script_ms = ms_since(t_route);
    out.rec_ms += out.script_ms;
  }

  const std::vector<hp::core::Box> &keep = job.keep;
  // Spaces the recogniser missed and word styles, from the pixels (ocr_style.h), on upright detected lines.
  std::vector<std::vector<StyleRun>> styles(keep.size());
  static const bool ocr_style = [] {
    const char *v = std::getenv("HP_OCR_STYLE");
    return !v || v[0] != '0';
  }();
  if (ocr_style && pos.size() == texts.size()) {
    std::vector<OcrStyleLine> sl;
    std::vector<size_t> at;
    for (size_t i = 0; i < job.n_detected && i < keep.size(); ++i) {
      if (texts[i].second <= kMinRecConfidence || pos[i].empty()) continue;
      if (!before.empty() && before[i] != texts[i].first) continue;
      const auto &q = keep[i];
      const auto bb = hp::core::aabb(q);
      const int h = bb[3] - bb[1];
      if (std::abs(q[0][1] - q[1][1]) > h / 5 || std::abs(q[3][1] - q[2][1]) > h / 5) continue;  // skewed
      sl.push_back({texts[i].first, std::move(pos[i]), {bb[0], bb[1], bb[2], bb[3]}, {}});
      at.push_back(i);
    }
    const hp::core::GpuImage img{const_cast<uint8_t *>(job.page), static_cast<size_t>(job.g.w) * 3, job.g.h, job.g.w};
    style_ocr_lines(m.ink(), img, sl, m.ocr_stream());
    for (size_t k = 0; k < sl.size(); ++k) {
      texts[at[k]].first = std::move(sl[k].text);
      styles[at[k]] = std::move(sl[k].styles);
    }
  }
  static const bool debug = std::getenv("HP_DEBUG_REC") != nullptr;  // dump text-layer-guided reads
  for (size_t i = 0; i < keep.size(); ++i) {
    const auto bb = hp::core::aabb(keep[i]);
    const bool direct = i >= job.n_detected;
    if (debug && direct)
      HP_LOG_DEBUG("ocr", "text-layer-guided read", "box", std::format("{},{} {}x{}", bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1]),
                   "conf", texts[i].second, "text", texts[i].first);
    if (texts[i].second <= kMinRecConfidence || texts[i].first.empty()) continue;
    out.lines.push_back({texts[i].first, static_cast<float>(bb[0]), static_cast<float>(bb[1]), static_cast<float>(bb[2]),
                         static_cast<float>(bb[3]), texts[i].second, true, direct, std::move(styles[i])});
  }
  return out;
}

}  // namespace hp
