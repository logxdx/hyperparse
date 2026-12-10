#pragma once
// Every GPU resource the pipeline uses, owned by one object: TensorRT engines and
// contexts, their device buffers, streams and events. Loading the models means
// constructing a ModelSet, and unloading means destroying it. Nothing GPU-side
// lives anywhere else, so an unload cannot leak a buffer that some other module
// still holds. (The CUDA context itself stays; see Engine::unload.)
//
// Layout runs on two lanes, each with its own D-FINE context and stream, so
// page i+1's upload, resize and layout overlap page i's OCR on the shared OCR
// stream. Formula decoding gets its own stream on the formula thread.

#include <array>
#include <memory>
#include <string>

#include "crop_batch.h"
#include "cuda_raii.h"
#include "dfine_layout.h"
#include "layout_v4.h"
#include "formula.h"
#include "model_store.h"
#include "orient.h"
#include "ocr_style.h"
#include "script_router.h"
#include "table_cells.h"
#include "text_det.h"
#include "text_recognizer.h"
#include "ordernet/net.h"
#include "tablenet/tablenet.h"
#include "core/common/cuda/cuda_ptr.h"

namespace hp {

// D-FINE canvas. 960: 14.1 ms/page, class acc 0.917 (100 OmniDocBench pages);
// 800 was 9.3 ms/page but class acc 0.901, so only 960 is shipped.
inline constexpr int kLayoutSize = 960;

struct ModelConfig {
  std::string dir;               // holds the *.plan files, keys_<tier>.txt, formula/
  // PP-OCR det long side, at most 1600 (the det plan). 1600: about the native size of a page
  // rendered at 150 DPI (US Letter 1650 px), so small print is not shrunk before detection.
  int det_max_side = 1600;
  // PP-OCRv6 tiers for text detection and recognition: tiny | small | medium (engine_build.h).
  std::string det_tier = "tiny";
  std::string rec_tier = "tiny";
  // Small print: a page whose detected lines are mostly (>= 60% of >= 20) at most fine_pt high (points) is
  // detected again and read by a larger tier ("" = none; det / rec each only when it differs from their tier).
  // Small print is where the small tiers lose most (olmOCR long_tiny_text, small tier: 80.3 -> 84.8 with the
  // medium detector and recognizer); other pages are left alone, so it costs little on ordinary documents.
  // Off by default (user decision 2026-12-10: throughput first; IDL 751 scans word F1 0.8916 with medium vs 0.8635 without, 18 vs
  // 44 pages/s); --small-text-model medium turns it on. --gpu-memory auto leaves it out unless 1 GiB stays spare.
  std::string fine_tier;
  // --small-text-det: the detector tier of the small-print pass, "" = fine_tier, "none" = no second detection (the
  // default detector's lines go to the fine_tier recognizer). IDL 751 scans (word F1, pages/s): pass off 0.8634 / 44;
  // small rec only 0.8832 / 35; small det + rec 0.8862 / 32; medium rec only 0.8883 / 21; medium det + rec 0.8916 / 18.
  std::string fine_det;
  float fine_pt = 10.5f;
  bool ocr = true;               // load det + rec; without them, pages without a text layer get layout only
  bool formula = true;           // load PP-FormulaNet-S
  bool tables = true;            // load LayoutNet (table structure in Table layout regions)
  bool ordernet = true;          // load OrderNet (reading order and block structure)
  bool orient = true;            // load the page-orientation model when the models dir has it (orient.h)
  bool table_cells = true;       // load the table-cell detector when the models dir has it (table_cells.h)
  bool scripts = true;           // load the script router when the models dir has it (script_router.h)
  RecMode rec = RecMode::kColumnBudget;
  // Layout engine and pipeline: dfine (D-FINE regions, OrderNet reading order) | v4 (PP-DocLayoutV4: its 25 classes
  // and its own reading order; OrderNet is not loaded).
  std::string layout = "dfine";
};

// The small-print pass's detector tier ("" = no second detection; ModelConfig::fine_det).
inline std::string fine_det_tier(const ModelConfig &cfg) {
  if (cfg.fine_tier.empty() || cfg.fine_det == "none") return "";
  return cfg.fine_det.empty() ? cfg.fine_tier : cfg.fine_det;
}

// What prepare_models() must download and build for `cfg`.
inline ModelNeeds model_needs(const ModelConfig &cfg) {
  return {cfg.ocr,         cfg.formula,          cfg.tables,
          cfg.ordernet && cfg.layout != "v4",
          cfg.rec == RecMode::kWidthBucket,      cfg.det_tier, cfg.rec_tier,
          cfg.fine_tier, fine_det_tier(cfg), cfg.layout};
}

// Wall time per component while constructing a ModelSet: plan read +
// TensorRT deserialize + context creation + buffer allocation (and, for
// kWidthBucket rec, CUDA graph capture).
struct ModelLoadTimes {
  double layout_ms = 0;   // both D-FINE lanes
  double det_ms = 0;
  double rec_ms = 0;
  double formula_ms = 0;  // encoder + prep + decode step
  double tables_ms = 0;   // LayoutNet
  double order_ms = 0;    // OrderNet
  // Device memory each component took when it loaded (MiB; cudaMemGetInfo deltas, so
  // another process allocating at the same time skews them). Buffers that grow on
  // first use (page buffers, formula KV) show up in warmup_mib instead.
  double layout_mib = 0, det_mib = 0, rec_mib = 0, orient_mib = 0, router_mib = 0, formula_mib = 0, tables_mib = 0, order_mib = 0;
  double warmup_mib = 0;
};

// One layout lane: a D-FINE context, the page buffer it reads, and its stream.
struct LayoutLane {
  DfineLayout layout;   // D-FINE (ModelConfig::layout "dfine")
  LayoutV4 layout_v4;   // PP-DocLayoutV4 ("v4")
  bool v4 = false;
  ResizeOut layout_spec(int w, int h) { return v4 ? layout_v4.resize_spec(w, h) : layout.resize_spec(w, h); }
  void layout_enqueue(cudaStream_t s) { v4 ? layout_v4.enqueue(s) : layout.enqueue(s); }
  [[nodiscard]] std::vector<LayoutBox> layout_collect() const { return v4 ? layout_v4.collect() : layout.collect(); }
  hp::core::CudaPtr<uint8_t> page;  // current page, u8 BGR
  size_t page_cap = 0;
  CudaStream stream = CudaStream::high_priority();  // see ModelSet::ocr_stream_
  CudaEvent resized;  // multi_resize done: the OCR stream may read the det input

  hp::core::CudaPtr<uint8_t> rot;  // a turned page is rotated into this, then swapped with `page`
  size_t rot_cap = 0;

  // Grow the page buffer to hold `bytes` (never shrinks while loaded).
  uint8_t *page_buffer(size_t bytes);
  // Rotate the current page (w x h) upright by `degrees_cw` on `stream`, through `rot`.
  void rotate_page(int w, int h, int degrees_cw);
};

class ModelSet {
 public:
  static constexpr int kLanes = 2;

  // Loads every engine `cfg` asks for. Throws std::runtime_error naming the file
  // that failed; a partially built set is released before the throw.
  explicit ModelSet(const ModelConfig &cfg);
  // Synchronizes all streams, then frees everything.
  ~ModelSet();
  ModelSet(const ModelSet &) = delete;
  ModelSet &operator=(const ModelSet &) = delete;

  // Runs every engine and code path once on a synthetic page (see model_set.cpp).
  // It pays first-use costs before real traffic: lazy CUDA module loading, TRT
  // per-context setup, and buffer growth.
  void warmup();
  void synchronize();

  [[nodiscard]] const ModelConfig &config() const { return cfg_; }
  [[nodiscard]] const ModelLoadTimes &load_times() const { return load_times_; }
  [[nodiscard]] LayoutLane &lane(int i) { return *lanes_[i]; }
  [[nodiscard]] bool has_ocr() const { return det_ != nullptr; }
  [[nodiscard]] bool has_formula() const { return formula_ != nullptr; }
  [[nodiscard]] bool has_tables() const { return tablenet_ != nullptr; }
  [[nodiscard]] tn::TableNet &tablenet() { return *tablenet_; }
  [[nodiscard]] cudaStream_t table_stream() const { return table_stream_; }
  // OrderNet's own stream: its sync never waits for LayoutNet work queued by another assembly thread.
  [[nodiscard]] cudaStream_t order_stream() const { return order_stream_; }
  [[nodiscard]] bool has_ordernet() const { return ordernet_ != nullptr; }
  [[nodiscard]] on::OrderNet &ordernet() { return *ordernet_; }
  [[nodiscard]] bool has_cells() const { return cells_ != nullptr; }
  [[nodiscard]] TableCells &cells() { return *cells_; }
  [[nodiscard]] bool has_orient() const { return orient_ != nullptr; }
  [[nodiscard]] DocOrient &orient() { return *orient_; }
  [[nodiscard]] bool has_router() const { return router_ != nullptr; }
  [[nodiscard]] ScriptRouter &router() { return *router_; }
  [[nodiscard]] TextDet &det() { return *det_; }
  [[nodiscard]] InkProbe &ink() { return ink_; }
  [[nodiscard]] CropBatch &det_crops() { return det_crops_; }
  [[nodiscard]] TextRecognizer &rec() { return *rec_; }
  [[nodiscard]] bool has_fine_rec() const { return fine_rec_ != nullptr; }
  [[nodiscard]] bool has_fine_det() const { return fine_det_ != nullptr; }
  [[nodiscard]] TextDet &fine_det() { return *fine_det_; }
  [[nodiscard]] TextRecognizer &fine_rec() { return *fine_rec_; }
  // --rec-model nano: PP-OCRv6 tiny (its small-print plan) for the lines nano is unsure of (ocr_stage.cpp).
  [[nodiscard]] bool has_pp_rec() const { return pp_rec_ != nullptr; }
  [[nodiscard]] TextRecognizer &pp_rec() { return *pp_rec_; }
  [[nodiscard]] float fine_pt() const { return cfg_.fine_pt; }
  [[nodiscard]] FormulaRecognizer &formula() { return *formula_; }
  [[nodiscard]] cudaStream_t ocr_stream() const { return ocr_stream_; }
  [[nodiscard]] cudaStream_t formula_stream() const { return formula_stream_; }

 private:
  ModelConfig cfg_;
  ModelLoadTimes load_times_;
  // Streams first: members are destroyed in reverse order, so the streams outlive
  // every engine and buffer that may still have work queued on them.
  // The page path (layout lanes, OCR) runs at high priority, formulas, LayoutNet
  // and OrderNet at the default: a formula cohort is long (many decode steps) and
  // would otherwise slow every page in the pipeline behind it.
  CudaStream ocr_stream_ = CudaStream::high_priority();
  CudaStream formula_stream_, table_stream_, order_stream_;
  std::array<std::unique_ptr<LayoutLane>, kLanes> lanes_;
  std::unique_ptr<TextDet> det_;
  CropBatch det_crops_;
  std::unique_ptr<TextRecognizer> rec_;
  std::unique_ptr<TextRecognizer> fine_rec_;  // small print (ModelConfig::fine_tier)
  std::unique_ptr<TextRecognizer> pp_rec_;    // --rec-model nano: PP-OCR tiny for scripts nano lacks
  std::unique_ptr<TextDet> fine_det_;
  std::unique_ptr<FormulaRecognizer> formula_;
  std::unique_ptr<tn::TableNet> tablenet_;
  std::unique_ptr<TableCells> cells_;
  std::unique_ptr<on::OrderNet> ordernet_;
  std::unique_ptr<DocOrient> orient_;
  std::unique_ptr<ScriptRouter> router_;
  InkProbe ink_;  // OCR'd word spaces and styles (ocr_style.h)
};

}  // namespace hp
