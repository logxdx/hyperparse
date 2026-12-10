#include "model_set.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "engine_build.h"
#include "multi_resize.h"
#include "core/common/cuda/cuda_check.h"

namespace hp {
namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
// Device memory in use (MiB), after the device is idle.
double used_mib() {
  (void)cudaDeviceSynchronize();
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
  return static_cast<double>(total_b - free_b) / (1 << 20);
}
}  // namespace

uint8_t *LayoutLane::page_buffer(size_t bytes) {
  if (bytes > page_cap) {
    page.reset(bytes);
    page_cap = bytes;
  }
  return page.get();
}

void LayoutLane::rotate_page(int w, int h, int degrees_cw) {
  const size_t bytes = static_cast<size_t>(w) * h * 3;
  if (rot_cap < bytes) {
    rot.reset(bytes);
    rot_cap = bytes;
  }
  launch_rotate_upright_bgr(page.get(), w, h, degrees_cw, rot.get(), stream);
  std::swap(page, rot);
  std::swap(page_cap, rot_cap);
}

ModelSet::ModelSet(const ModelConfig &cfg) : cfg_(cfg) {
  const std::string &d = cfg_.dir;

  // Two private D-FINE engines, one per lane. Sharing one
  // engine across execution contexts corrupts output under concurrency
  // (engine_loader.h), and the plans are batch-1 because a batch-8 plan ran out
  // of memory on this 6 GB card with two lanes.
  const std::string dfine = d + "/" + kLayoutPlan;
  double m = used_mib();
  auto mark = [&](double &field) {
    const double now = used_mib();
    field = now - m;
    m = now;
  };
  auto t = Clock::now();
  // The V4 pipeline: PP-DocLayoutV4 in place of D-FINE, and its reading order in place of OrderNet's.
  const bool v4 = cfg_.layout == "v4";
  if (v4) cfg_.ordernet = false;
  const std::string v4_plan = d + "/" + kLayoutV4Plan;
  for (auto &lane : lanes_) {
    lane = std::make_unique<LayoutLane>();
    lane->v4 = v4;
    if (v4) {
      if (!lane->layout_v4.load(v4_plan, kLayoutV4Size)) throw std::runtime_error("PP-DocLayoutV4 load failed: " + v4_plan);
    } else if (!lane->layout.load(dfine, kLayoutSize)) {
      throw std::runtime_error("D-FINE load failed: " + dfine);
    }
  }
  load_times_.layout_ms = ms_since(t);
  mark(load_times_.layout_mib);
  if (cfg_.ocr) {
    t = Clock::now();
    det_ = std::make_unique<TextDet>();
    if (!det_->load(d + "/" + det_plan(cfg_.det_tier), cfg_.det_max_side))
      throw std::runtime_error("det load failed: " + d + "/" + det_plan(cfg_.det_tier));
    load_times_.det_ms = ms_since(t);
    mark(load_times_.det_mib);
    t = Clock::now();
    if (cfg_.rec_tier == kNanoRec && cfg_.rec == RecMode::kWidthBucket)
      throw std::runtime_error("--rec-model nano runs with --rec budget only");
    rec_ = load_text_recognizer(
        cfg_.rec, d + "/" + (cfg_.rec == RecMode::kWidthBucket ? rec_probs_plan(cfg_.rec_tier) : rec_logits_plan(cfg_.rec_tier)),
        d + "/" + rec_keys(cfg_.rec_tier), ocr_stream_);
    if (!cfg_.fine_tier.empty() && cfg_.fine_tier != cfg_.det_tier) {
      fine_det_ = std::make_unique<TextDet>();
      if (!fine_det_->load(d + "/" + det_plan(cfg_.fine_tier), cfg_.det_max_side))
        throw std::runtime_error("det load failed: " + d + "/" + det_plan(cfg_.fine_tier));
    }
    if (!cfg_.fine_tier.empty() && cfg_.fine_tier != cfg_.rec_tier && cfg_.rec_tier != kNanoRec)
      fine_rec_ = load_text_recognizer(RecMode::kColumnBudget, d + "/" + rec_small_print_plan(cfg_.fine_tier),
                                       d + "/" + rec_keys(cfg_.fine_tier), ocr_stream_, kSmallPrintBatch,
                                       kSmallPrintWidth);
    // OCRia-nano reads Latin only: PP-OCRv6 tiny (the small-print plan, a small arena) reads the lines it is unsure
    // of, for CJK and the other scripts in PP's dictionary.
    if (cfg_.rec_tier == kNanoRec)
      pp_rec_ = load_text_recognizer(RecMode::kColumnBudget, d + "/" + rec_small_print_plan("tiny"), d + "/" + rec_keys("tiny"),
                                     ocr_stream_, kSmallPrintBatch, kSmallPrintWidth);
    load_times_.rec_ms = ms_since(t);
    mark(load_times_.rec_mib);
    // Page orientation: optional (doc_ori.plan exists only when the models dir carries doc_ori.onnx).
    if (cfg_.orient && std::ifstream(d + "/doc_ori.plan").good()) {
      orient_ = std::make_unique<DocOrient>();
      if (!orient_->load(d + "/doc_ori.plan")) throw std::runtime_error("orientation load failed: " + d);
      mark(load_times_.orient_mib);
    }
    // Script router: optional (its plans exist only when the models dir carries indra/).
    if (cfg_.scripts && std::ifstream(d + "/indra_script.plan").good() && std::ifstream(d + "/" + kRouterVocab).good()) {
      router_ = std::make_unique<ScriptRouter>();
      if (!router_->load(d)) throw std::runtime_error("script router load failed: " + d);
      mark(load_times_.router_mib);
    }
  }
  if (cfg_.formula) {
    t = Clock::now();
    formula_ = std::make_unique<FormulaRecognizer>();
    if (!formula_->load(d + "/formula")) throw std::runtime_error("formula load failed: " + d + "/formula");
    if (const char *dump = std::getenv("HP_DUMP_FORMULA")) formula_->dump_dir = dump;  // debug: encoder inputs + tokens
    load_times_.formula_ms = ms_since(t);
    mark(load_times_.formula_mib);
  }
  if (cfg_.tables) {
    t = Clock::now();
    tablenet_ = std::make_unique<tn::TableNet>();
    const std::string plan = d + "/" + kTablePlan;
    if (!tablenet_->load(plan)) throw std::runtime_error("LayoutNet load failed: " + plan);
    // Table-cell detector: optional (its plan exists only when the models dir carries
    // table_cells_fp16.onnx; snapshots from before it was added do not).
    if (cfg_.table_cells && std::ifstream(d + "/" + kCellsPlan).good()) {
      cells_ = std::make_unique<TableCells>();
      if (!cells_->load(d + "/" + kCellsPlan)) throw std::runtime_error("table-cell detector load failed: " + d);
    }
    load_times_.tables_ms = ms_since(t);
    mark(load_times_.tables_mib);
  }
  if (cfg_.ordernet) {
    t = Clock::now();
    ordernet_ = std::make_unique<on::OrderNet>();
    const std::string plan = d + "/" + kOrderPlan;
    if (!ordernet_->load(plan)) throw std::runtime_error("OrderNet load failed: " + plan);
    load_times_.order_ms = ms_since(t);
    mark(load_times_.order_mib);
  }
}

ModelSet::~ModelSet() {
  // Destructors must not throw: drain queued work, ignore errors (the device may
  // already be in a failed state if we are unwinding from one).
  (void)cudaDeviceSynchronize();
  (void)cudaGetLastError();
}

void ModelSet::synchronize() {
  for (auto &lane : lanes_) lane->stream.sync();
  CUDA_CHECK(cudaStreamSynchronize(ocr_stream_));
  CUDA_CHECK(cudaStreamSynchronize(formula_stream_));
  CUDA_CHECK(cudaStreamSynchronize(table_stream_));
  CUDA_CHECK(cudaStreamSynchronize(order_stream_));
}

// Warm-up runs one synthetic page down every GPU path a real page can take, on
// every lane:
//   upload -> multi_resize (layout + det inputs) -> D-FINE;
//   full-page det -> CCL/JFA postprocess -> rec on the boxes found, plus a spread
//   of extra line widths, so the column-budget packer runs multi-batch shapes;
//   region-packed det through CropBatch (the partial-page path);
//   formula crops through encoder, cross-KV prep and decode, at both step batch sizes.
// The page is white with dark word-like bars, so det finds boxes and rec and
// formula see ink. Outputs are discarded. Measured effect: see engine.h.
void ModelSet::warmup() {
  const double m0 = used_mib();
  constexpr int W = 1275, H = 1650;  // US Letter at 150 DPI, the default OCR render
  std::vector<uint8_t> px(static_cast<size_t>(W) * H * 3, 255);
  auto ink = [&](int x0, int y0, int x1, int y1) {
    for (int y = y0; y < y1; ++y) std::fill(px.begin() + (static_cast<size_t>(y) * W + x0) * 3,
                                            px.begin() + (static_cast<size_t>(y) * W + x1) * 3, 30);
  };
  for (int row = 0; row < 40; ++row)  // 40 "lines" of 3-9 "words"
    for (int x = 120, k = 0; k < 3 + row % 7 && x < W - 200; ++k) {
      const int w = 40 + (row * 37 + k * 53) % 140;
      ink(x, 140 + row * 34, x + w, 140 + row * 34 + 14);
      x += w + 18;
    }
  const size_t bytes = px.size();

  for (auto &lane_ptr : lanes_) {
    LayoutLane &L = *lane_ptr;
    uint8_t *page = L.page_buffer(bytes);
    CUDA_CHECK(cudaMemcpyAsync(page, px.data(), bytes, cudaMemcpyHostToDevice, L.stream));
    ResizeTable table;
    table.add(L.layout_spec(W, H));
    if (det_) table.add(det_->resize_spec(W, H));
    launch_multi_resize(page, static_cast<size_t>(W) * 3, W, H, table, L.stream);
    CUDA_CHECK(cudaEventRecord(L.resized, L.stream));
    L.layout_enqueue(L.stream);

    if (det_) {
      CUDA_CHECK(cudaStreamWaitEvent(ocr_stream_, L.resized));
      std::vector<hp::core::Box> boxes = det_->run(ocr_stream_);
      for (int i = 0; i < 24; ++i) {  // widths 60..1150 px, all on the page
        const int x0 = 20, y0 = 60 + i * 60, x1 = x0 + 60 + i * 47, y1 = y0 + 30;
        boxes.push_back(hp::core::Box{{{{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}}});
      }
      const hp::core::GpuImage img{page, static_cast<size_t>(W) * 3, H, W};
      (void)rec_->run(img, boxes, ocr_stream_, false);
      if (fine_rec_) (void)fine_rec_->run(img, boxes, ocr_stream_, false);
      if (pp_rec_) (void)pp_rec_->run(img, boxes, ocr_stream_, false);
      if (fine_det_) {
        fine_det_->take_input(*det_, ocr_stream_);
        (void)fine_det_->run(ocr_stream_);
      }

      // Region-packed det (partial pages): two regions on one small canvas.
      const int cw = 640, ch = 320;
      float *canvas = det_->canvas_input(cw, ch);
      CUDA_CHECK(cudaMemsetAsync(canvas, 0, sizeof(float) * 3 * cw * ch, ocr_stream_));
      det_crops_.clear();
      int pw = 0, ph = 0;
      const float s = det_->page_scale(W, H);
      det_crops_.add_det_region(100, 130, 600, 200, s, canvas, cw, ch, 0, 0, pw, ph);
      det_crops_.add_det_region(100, 500, 600, 150, s, canvas, cw, ch, 0, ph + 8, pw, ph);
      det_crops_.launch(page, static_cast<size_t>(W) * 3, W, H, ocr_stream_);
      (void)det_->run(ocr_stream_);
    }
    L.stream.sync();
    (void)L.layout_collect();
  }

  if (formula_) {
    const int x0 = 120, y0 = 130, w = 560, h = 120;  // three rows of "words"
    const FormulaCrop crop{px.data() + (static_cast<size_t>(y0) * W + x0) * 3, static_cast<size_t>(W) * 3, w, h};
    (void)formula_->run({crop, crop}, formula_stream_);  // the batch-8 step
    (void)formula_->run({crop}, formula_stream_);        // the batch-1 step of a lone crop
  }
  if (tablenet_) {
    // A 4 x 4 grid of numbers: one forward pass at a small N (kernel loading, context setup).
    std::vector<tn::Unit> units;
    for (int r = 0; r < 4; ++r)
      for (int c = 0; c < 4; ++c)
        units.push_back(tn::ocr_unit(std::to_string(r * 4 + c), 100. + 80 * c, 100. + 20 * r, 140. + 80 * c, 112. + 20 * r));
    const std::vector<float> feats = tn::unit_features(units, 612, 792, nullptr);
    const std::vector<float> pairf(units.size() * units.size() * 2, 0.f);
    tn::PageImage im;
    im.w = 792;
    im.h = 1024;
    im.px.assign(static_cast<size_t>(im.w) * im.h, 255);
    im.k = 1024.f / 792.f;
    const int side = tablenet_->side();
    (void)tablenet_->forward(feats, pairf, static_cast<int>(units.size()),
                             tn::image_input(tn::to_side(im, side), units, side), table_stream_);
  }
  if (orient_) {
    hp::core::CudaPtr<uint8_t> blank(static_cast<size_t>(300) * 400 * 3);
    CUDA_CHECK(cudaMemsetAsync(blank.get(), 255, static_cast<size_t>(300) * 400 * 3, ocr_stream_));
    (void)orient_->classify(blank.get(), 300, 400, ocr_stream_);
  }
  if (router_) {
    // Every engine and profile once: a narrow and a wide line on a blank page, each read by every recognizer.
    const int W = 2200, H = 200;
    hp::core::CudaPtr<uint8_t> blank(static_cast<size_t>(W) * H * 3);
    CUDA_CHECK(cudaMemsetAsync(blank.get(), 255, static_cast<size_t>(W) * H * 3, ocr_stream_));
    const hp::core::GpuImage img{blank.get(), static_cast<size_t>(W) * 3, H, W};
    std::vector<hp::core::Box> boxes = {hp::core::Box{{{{100, 50}, {400, 50}, {400, 80}, {100, 80}}}},
                                        hp::core::Box{{{{10, 100}, {2190, 100}, {2190, 120}, {10, 120}}}}};
    router_->warmup(img, boxes, ocr_stream_);
  }
  if (ordernet_) {
    // Two columns of four lines: one forward pass at a small N (runs on the assembly thread's stream).
    std::vector<on::Line> lines;
    for (int c = 0; c < 2; ++c)
      for (int r = 0; r < 4; ++r)
        lines.push_back({{100.f + 500 * c, 100.f + 30 * r, 500.f + 500 * c, 120.f + 30 * r}, "Some words on a line."});
    (void)ordernet_->forward(on::line_features(lines, 1275, 1650), static_cast<int>(lines.size()), order_stream_);
  }
  synchronize();
  load_times_.warmup_mib = used_mib() - m0;
}

}  // namespace hp
