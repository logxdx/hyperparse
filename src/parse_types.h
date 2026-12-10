#pragma once
// Public request/result types of the engine API (engine.h).

#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "assemble.h"
#include "crops.h"
#include "dfine_layout.h"
#include "extract.h"
#include "text_layer.h"

namespace hp {

enum class OcrMode {
  kAuto,  // route per page/region: keep a usable text layer, OCR the rest
  kAll,   // OCR every page (ignore the text layer)
  kNone,  // never OCR: text layer + layout only
};

// Table structure model for D-FINE Table regions (with tables on).
//   kAuto: the table-cell detector when the engine loaded it (table_cells.h) for regions with interior
//          vertical rules it covered well, LayoutNet for the others; LayoutNet alone without it.
//   kCells: the cell detector only.  kLayoutNet: LayoutNet only.
enum class TableModel { kAuto, kCells, kLayoutNet };

// Per-document options; models are chosen per engine (ModelConfig).
struct ParseOptions {
  int ocr_dpi = 150;  // render DPI for pages that need OCR (capped at a 2200 px long side)
  OcrMode ocr = OcrMode::kAuto;
  bool formulas = true;  // recognise display formulas (if the engine loaded the model)
  // Table structure from LayoutNet in D-FINE Table regions (if the engine loaded it); otherwise,
  // or where the model finds no table, cells come from span geometry (table_grid.h).
  bool tables = true;
  TableModel table_model = TableModel::kAuto;
  // With tables, text-only pages render at least this DPI: LayoutNet's ruling lines and image
  // branch were trained on 150 DPI renders (text-only pages otherwise render just large enough
  // for the 960 px layout canvas, ~80 DPI for A4). 0 keeps the small render.
  int tables_dpi = 150;
  // Reading order and Markdown blocks from OrderNet (if the engine loaded it); otherwise XY-cut over
  // the layout regions and hp's region renderer.
  bool ordernet = true;
  // Layout regions saved as images (extract.h: parse_extract("images,tables,formulas") etc.); 0 = none.
  // Text-only pages then render at least at tables_dpi, as with tables.
  ExtractMask extract = 0;
  // Prefix of the Markdown image links (e.g. "doc_images/"): the link target is prefix + file name.
  std::string extract_link_prefix;
  // Reject documents with more pages than this (PageLimitError) before any page
  // is rendered. 0 = no limit.
  int max_pages = 0;
  // Called once with the page count after the PDF is opened and before any page
  // is rendered, on the thread that called Engine::parse. Throwing aborts the
  // parse (the exception is rethrown from Engine::parse).
  std::function<void(int pages)> on_start;
};

// Engine::parse errors about the document itself (both are invalid_argument,
// like the option errors, so callers that only care about "bad input" can catch
// that).
struct InvalidPdfError : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};
struct PageLimitError : std::invalid_argument {
  PageLimitError(int pages_, int limit_)
      : std::invalid_argument("PDF has " + std::to_string(pages_) + " pages; the limit is " + std::to_string(limit_)),
        pages(pages_),
        limit(limit_) {}
  int pages, limit;
};

// One extracted layout region (ParseOptions::extract): its crop of the page as rendered, upright.
struct ExtractedImage {
  int layout_index = -1;          // into PageResult::layout
  Role role = Role::kPicture;     // the region's role (layout_class.h)
  float x0 = 0, y0 = 0, x1 = 0, y1 = 0;  // the crop in page px (the layout box plus a margin, page_pipeline.cpp)
  int w = 0, h = 0;               // image size
  std::string name;               // file name, "p<page>-<kind>-<n>.png" (1-based)
  std::string png;                // the PNG bytes
};

struct PageResult {
  int page = 0;  // 0-based
  bool ok = false;
  std::string error;  // set when !ok: render failure, worker crash or page timeout

  int width = 0, height = 0;  // rendered page px; every coordinate below is in these
  int rotation = 0;           // degrees the content was turned clockwise as displayed: scans by the
                              // orientation model (orient.h), text-layer pages by their text direction
                              // (upright_turn); parsed upright, coordinates mapped back to the
                              // page as displayed
  float dpi = 0;
  int route = kNative;        // RouteKind
  unsigned route_reasons = 0; // Reason bits; reasons_str() for text
  std::vector<RectF> ocr_regions;  // partial pages: regions sent to det (page px)

  std::vector<LayoutBox> layout;     // D-FINE boxes, score >= 0.5
  std::vector<PageLine> lines;       // native + OCR lines after merging
  std::vector<PageFormula> formulas; // LaTeX per display-formula layout box
  std::vector<int> reading_order;    // indices into `lines`
  std::vector<PageTable> tables;    // grids found in Table layout regions
  std::vector<ExtractedImage> images;  // ParseOptions::extract
  std::vector<ElementLinks> element_links;  // captions / notes of tables and figures (crops.h)
  std::vector<std::string> box_text;        // per layout box: its lines' text, top to bottom
  std::vector<int> element_order;           // per layout box: its place in the reading order (0 = first)
  std::string markdown;

  int det_boxes = 0, rec_boxes = 0;
  bool region_det = false;  // partial page: det ran on packed regions only
  struct {
    double text = 0, render = 0, gpu = 0;  // ms: text layer + routing, raster, GPU stages
  } ms;
};

// Called once per page as pages complete: in completion order (not page order),
// never concurrently for one document, from one of the engine's assembly
// threads. Those serve every document in flight, so a slow sink holds up a thread
// the other documents share. An exception thrown by the sink aborts this parse
// only and is rethrown from Engine::parse.
using PageSink = std::function<void(PageResult &&)>;

struct ParseStats {
  int pages = 0, failed = 0;
  int routes[3] = {0, 0, 0};  // native, partial, full OCR
  double wall_ms = 0;          // whole parse, including any model load
  double load_ms = 0;          // > 0 when this parse had to (re)load the models

  int lines = 0, det_boxes = 0, rec_boxes = 0, direct_rec_boxes = 0;
  int script_lines = 0, script_reads = 0, script_replaced = 0;  // script router (script_router.h)
  int stray_cjk_lines = 0;  // OCR lines read again without CJK on mostly non-CJK pages (ocr_stage.cpp)
  int pp_reads = 0, pp_lines = 0, pp_pages = 0;  // --rec-model nano: lines read by PP-OCR, replaced; CJK pages (ocr_stage.cpp)
  int small_print_pages = 0;  // pages read with the small-print tier (ModelConfig::fine_tier)
  int region_det_pages = 0;
  double region_det_canvas_px = 0;

  // Sums over pages (divide by pages or OCR pages for means).
  double text_ms = 0, render_ms = 0;          // in the page workers
  double layout_wait_ms = 0;                   // GPU thread waiting on a lane
  double ocr_ms = 0, det_ms = 0, rec_ms = 0;   // GPU thread time in the OCR phases (launch + wait), OCR pages only
  double script_ms = 0;                        // GPU thread time in the script router (part of rec_ms)
  double assemble_ms = 0;

  int formulas = 0, formula_batches = 0, formula_steps = 0;
  double formula_ms = 0;

  int table_pages = 0, model_tables = 0;  // pages with Table regions the table models ran on, tables they returned
  int cell_tables = 0;                    // of those, tables from the cell detector (table_cells.h)
  double table_ms = 0;                    // LayoutNet on the assembly threads (features, net, decode)
  int order_pages = 0;                     // pages ordered by OrderNet (the rest: XY-cut)
  double order_ms = 0;                     // OrderNet on the assembly threads (features, net, decode, Markdown)

  // Where the wall time goes (which stage bounds throughput).
  double render_wait_ms = 0;   // GPU thread blocked waiting for a rendered page from the workers
  double assembly_busy_ms = 0; // assembly threads working, summed (LayoutNet, assembly, sink)
  double formula_busy_ms = 0;  // formula thread working (decode runs)
  double drain_ms = 0;         // after the GPU thread's last page, until assembly is done
};

}  // namespace hp
