#pragma once
// Page assembly: layout boxes + text lines (native and OCR) + formula LaTeX ->
// reading order + Markdown, via the XY-cut reading order (core/layout) and
// Markdown renderer. hp adds what D-FINE's 12-class layout lacks for papers:
// native word items merged into lines, doc_title promotion (largest Title on the
// first page) and formula_number boxes synthesised from "(n)" lines beside
// display formulas (core/markdown folds those into \tag{n}).

#include <cstdint>
#include <string>
#include <vector>

#include "layout_class.h"  // LayoutBox (no CUDA / TensorRT: the CPU build compiles this file too)
#include "tablenet/decode.h"

namespace hp::on {
class OrderNet;
}

namespace hp {

// A byte range of a line's text set in one inline style (StyleBit set, text_layer.h).
struct StyleRun {
  uint32_t b, e;
  uint16_t style;
};

struct PageLine {
  std::string text;
  float x0, y0, x1, y1;  // page px
  float conf = 1.f;
  bool ocr = false;
  bool inline_ocr = false;  // read from pixels at a text-layer box: belongs inside a native line
  std::vector<StyleRun> styles = {};  // native text only; the Markdown renders them (style_md.h)
};

struct PageFormula {
  int layout_index;  // index into the layout vector passed to assemble_page
  std::string latex;
  float score = 1.f;
};

struct PageTable {
  int layout_index;      // index into the layout vector passed to assemble_page
  std::string markdown;  // pipe table (table_grid.h), when no model table
  std::string html;      // LayoutNet's table(s) in this region (colspan / rowspan, <th> header rows)
};

// A table LayoutNet found on the page: its box (page px) and grid (page points, as decoded).
// assemble_page writes it as HTML after the clean-up (table_fix.h), with the header band printed
// just above it in its Table region.
struct ModelTable {
  float x0, y0, x1, y1;
  tn::Grid grid;
  float px_per_pt = 1.f;
};

struct AssembledPage {
  std::string markdown;
  std::vector<PageTable> tables;
  std::vector<int> order;  // reading order over `lines` (after line merging)
  std::vector<PageLine> lines;
  bool ordered_by_model = false;  // OrderNet decided order and blocks
};

// Merge word/phrase items (extraction order) into visual lines. inline_ocr items are
// first slotted in after their left neighbour on the same line.
// `layout` (optional): two detected OCR lines merge only when their centres fall in the same layout
// region (the smallest box holding each), so lines of neighbouring columns stay apart.
std::vector<PageLine> merge_into_lines(const std::vector<PageLine> &items, const std::vector<LayoutBox> *layout = nullptr);

// V4 inline formulas (HP_V4_INLINE): which of `layout`'s regions the formula model must read for assemble_page to
// use its LaTeX. Display formulas always; inline formulas with HP_V4_INLINE=all always, with 0 never, and in the
// default mode (ocr) only when one of the page's OCR'd lines (merge_into_lines(items, &layout), as assembly merges
// them) passes splice_inline_formulas' geometric test, so skipping the others changes no Markdown.
std::vector<char> formula_reads(const std::vector<LayoutBox> &layout, const std::vector<PageLine> &items);

// `items` are the spans before merge_into_lines (table cells come from them);
// `lines` are the merged lines.
// `model_tables`: LayoutNet's tables; each goes to the Table region it overlaps most (at least
// half of the smaller box). A Table region without one falls back to table_grid.
// An extracted region (ParseOptions::extract) linked in the Markdown as ![kind](target): an image
// class where it stands in the reading order (the lines inside it leave the prose), a table right
// before its parsed table.
struct ImageLink {
  int layout_index = -1;
  std::string target;  // link target: prefix + file name
  std::string kind;    // alt text: "picture", "chemical-structure", "stamp"
};

AssembledPage assemble_page(int page_index, int w, int h, const std::vector<LayoutBox> &layout,
                            const std::vector<PageLine> &items, std::vector<PageLine> lines,
                            const std::vector<PageFormula> &formulas,
                            const std::vector<ModelTable> &model_tables = {},
                            on::OrderNet *ordernet = nullptr, void *stream = nullptr,
                            const std::vector<ImageLink> &images = {}, bool v4 = false);
// v4 (the V4 pipeline, --layout-model v4): PP-DocLayoutV4's regions in its own reading order, rendered by the core
// region renderer (no OrderNet): lines in no region form small text regions placed after their nearest region; a
// short bold / tall / all-caps text region is a heading; inline formulas' LaTeX replaces the words they cover.

}  // namespace hp
