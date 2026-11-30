#pragma once
// Table structure from a table-cell detector (YOLOv8, 640 x 640, class 0 = cell; from a phone OCR
// stack) next to LayoutNet: each D-FINE Table region is cropped from the grey render, deskewed,
// letterboxed onto white, and its cells are detected; cell edges cluster into row and column lines
// (lines more cells cross than end at are dropped), which give each cell its row/column span; the
// page's words (text layer or OCR) fill the cells by centre.
//
// The detector reads ruled tables much better than LayoutNet and borderless ones worse, so auto mode
// (TableModel::kAuto) takes its table only for a region with interior vertical rules whose grid it
// covered (filler and leftover text under CellOptions' limits), LayoutNet's elsewhere, and its table
// again where LayoutNet returns none. Bench (ocr-compare/nano-report/ailab/RESULTS.md), auto vs
// LayoutNet: OmniDocBench 597 tables TEDS 0.726 vs 0.643; 270 synthetic tables clean / text layer /
// scan 0.846 / 0.831 / 0.596 vs 0.830 / 0.817 / 0.583; olmOCR-bench tables 76.4 vs 75.4;
// OmniParseBench 76.0 vs 76.0 (tables_derived 76.9 vs 76.8). The detector alone (kCells): OmniDocBench
// 0.755 but OmniParseBench 68.4 (academic, borderless tables).
//
// The model file is not distributed with hp: it is loaded from the local models directory
// (local_models_dir(), table_cells_fp16.onnx) when present; without it every table is LayoutNet's.
#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "core/common/cuda/cuda_ptr.h"
#include "core/engine/trt/trt_engine.h"
#include "tablenet/decode.h"

namespace hp {

struct CellOptions {
  float score = 0.45f;            // class-0 score threshold
  float nms = 0.3f;               // IoU above which a weaker box is dropped
  float pad = 0.02f;              // crop margin, share of the region's longer side
  float max_skew_deg = 3.0f;      // deskew search range
  float min_skew_deg = 0.2f;      // smaller angles are left alone
  // Auto mode: LayoutNet's table for a region whose cell grid is more than this share filler, or
  // whose text lies more than this share outside the detected cells (> 1: never), or that has fewer
  // interior vertical rules than min_v_rules. Picked on 597 OmniDocBench tables, checked on 270
  // synthetic tables x clean/scan/text-layer, olmOCR-bench and OmniParseBench (RESULTS.md,
  // ocr-compare/nano-report/ailab).
  float fallback_filler = 0.15f;
  float fallback_leftover = 0.10f;
  int min_v_rules = 1;
};

struct CellBox {
  float x0, y0, x1, y1, score;
};

// A text unit in page pixels (the render the grey page comes from).
struct CellText {
  float x0, y0, x1, y1;
  std::string text;
};

struct CellTable {
  tn::Grid grid;             // cells' bx in page points
  std::array<float, 4> box;  // crop box, page pixels
  int detected = 0;          // cells placed from detections
  float filler = 0.f;        // share of the grid's cells that are empty filler (no detection)
  float leftover = 0.f;      // share of the table's text units outside every detected cell
  int v_rules = 0, h_rules = 0;  // interior ruling lines (count_rules)
  bool ok = false;
};

class TableCells {
 public:
  bool load(const std::string &plan_path);
  // Detected cells of one page region (pixels), in the deskewed crop's frame; `m` maps crop
  // coordinates to that frame (2 x 3), `ox, oy` is the crop's origin on the page. Thread-safe.
  // rules (optional, 2 ints): interior vertical and horizontal ruling lines of the deskewed crop.
  std::vector<CellBox> detect(const uint8_t *grey, int w, int h, const std::array<float, 4> &region,
                              const CellOptions &opt, cudaStream_t stream, float &ox, float &oy, std::array<float, 6> &m,
                              int *rules = nullptr);

 private:
  std::unique_ptr<hp::core::engine::TrtEngine> engine_;
  hp::core::CudaPtr<float> d_in_, d_out_;
  hp::core::CudaPtr<uint8_t> d_grey_;        // letterboxed grey canvas, expanded to d_in_ on the GPU
  hp::core::CudaHostPtr<uint8_t> h_grey_;    // pinned canvas
  hp::core::CudaHostPtr<float> h_out_;
  std::mutex mu_;
};

// The table of one Table region: detection, grid and cell text. px_per_pt converts page pixels to
// points for the cells' boxes.
CellTable cell_table(TableCells &net, const uint8_t *grey, int w, int h, const std::array<float, 4> &region,
                     const std::vector<CellText> &texts, float px_per_pt, const CellOptions &opt, cudaStream_t stream);

// --- exposed for tests ---
// Skew angle (degrees, cv2 getRotationMatrix2D convention: the rotation that levels the crop) by
// projection-profile variance over +-max_deg (0.5 degree steps, then 0.1 around the best).
float skew_angle(const std::vector<uint8_t> &grey, int w, int h, float max_deg);
// Interior vertical / horizontal ruling lines of a grey crop: thin ink runs covering >= 50% of its
// height / width, away from its outer 5% (a frame does not divide the inside).
void count_rules(const std::vector<uint8_t> &grey, int w, int h, int &nv, int &nh);
// Row/column line positions of a built grid (crop frame): lx[c] .. lx[c+1] is column c.
struct GridGeom {
  std::vector<float> lx, ly;
};
// Row/column grid from cell boxes (edge clustering, then lines more boxes cross than end at are
// dropped); fills grid cells' r0..r1 / c0..c1 (inclusive), returns the index of the box each grid
// cell came from. A row holding one one-row cell only spans the table (section row).
std::vector<int> build_grid(const std::vector<CellBox> &boxes, tn::Grid &g, float &filler, GridGeom *geom = nullptr);

}  // namespace hp
