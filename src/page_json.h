#pragma once
// JSON form of engine results, shared by hyperparse (JSON lines) and hyperparse_server
// (responses and stream events), so the two can't drift apart.

#include <nlohmann/json.hpp>

#include "parse_types.h"

namespace hp {

// One page: geometry, route, layout, lines, formulas, reading order, timings, extracted images.
// `with_markdown` adds the page's Markdown as "markdown"; `image_data` each extracted image's PNG
// as "png_base64" (the server: no files). Failed pages (!p.ok) give {"page", "error"} only.
nlohmann::json page_to_json(const PageResult &p, bool with_markdown, bool image_data = false);

// The page's element manifest ("elements" in page_to_json): one entry per layout region, in reading order -
// {id (its index in "layout"), kind (heading, text, table, figure, formula, caption, footnote, code, page_header,
// page_footer, stamp, chemical_structure), cls (D-FINE class), score, bbox (page px), text (its lines),
// table_html / table_markdown, latex, crop {file, bbox} when extracted, captions / notes (ids) of a table or
// figure, caption_of / note_of (ids: panels can share a caption) of a caption or note}.
nlohmann::json elements_json(const PageResult &p);

// Document totals: pages, failures, routes and the timing sums.
nlohmann::json stats_to_json(const ParseStats &s);

const char *route_name(int route_kind);  // "native" | "partial" | "full_ocr"

}  // namespace hp
