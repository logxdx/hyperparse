#include "page_json.h"

#include <algorithm>
#include <string_view>

namespace hp {

const char *route_name(int k) { return k == kNative ? "native" : k == kPartial ? "partial" : "full_ocr"; }

namespace {

const char *element_kind(int cls) {
  const std::string_view c = cls >= 0 && cls < static_cast<int>(kDfineLabels.size()) ? kDfineLabels[cls] : "";
  if (c == "Picture") return "figure";
  if (c == "Table") return "table";
  if (c == "Formula") return "formula";
  if (c == "Caption") return "caption";
  if (c == "Footnote") return "footnote";
  if (c == "Title") return "heading";
  if (c == "Code Block") return "code";
  if (c == "Page-header") return "page_header";
  if (c == "Page-footer") return "page_footer";
  if (c == "Stamp") return "stamp";
  if (c == "Chemical Structure") return "chemical_structure";
  return "text";
}

}  // namespace

// The page's elements (layout regions) in reading order: what each is, where, its text / table / LaTeX, its crop,
// and the caption / notes of a table or figure (both ways).
nlohmann::json elements_json(const PageResult &p) {
  const size_t n = p.layout.size();
  std::vector<int> idx(n);
  for (size_t k = 0; k < n; ++k) idx[k] = static_cast<int>(k);
  if (p.element_order.size() == n)
    std::ranges::stable_sort(idx, [&](int a, int b) { return p.element_order[a] < p.element_order[b]; });
  // caption / note -> the tables / figures it belongs to (panels of one figure can share a caption)
  std::vector<std::vector<int>> caption_of(n), note_of(n);
  std::vector<const ElementLinks *> links(n, nullptr);
  for (const ElementLinks &el : p.element_links) {
    if (el.element < 0 || el.element >= static_cast<int>(n)) continue;
    links[el.element] = &el;
    for (int c : el.captions) if (c >= 0 && c < static_cast<int>(n)) caption_of[c].push_back(el.element);
    for (int c : el.notes) if (c >= 0 && c < static_cast<int>(n)) note_of[c].push_back(el.element);
  }
  nlohmann::json out = nlohmann::json::array();
  for (int k : idx) {
    const LayoutBox &b = p.layout[k];
    nlohmann::json e = {{"id", k}, {"kind", element_kind(b.cls)}, {"cls", kDfineLabels[b.cls]}, {"score", b.score},
                        {"bbox", {b.x0, b.y0, b.x1, b.y1}}};
    if (b.pp_cls >= 0) e["pp"] = kPPLabels[b.pp_cls];
    if (b.shaped) e["poly"] = b.poly;
    if (k < static_cast<int>(p.box_text.size()) && !p.box_text[k].empty()) e["text"] = p.box_text[k];
    for (const auto &t : p.tables)
      if (t.layout_index == k) {
        if (!t.html.empty()) e["table_html"] = t.html;
        else if (!t.markdown.empty()) e["table_markdown"] = t.markdown;
      }
    for (const auto &f : p.formulas)
      if (f.layout_index == k && !f.latex.empty()) e["latex"] = f.latex;
    for (const ExtractedImage &im : p.images)
      if (im.layout_index == k) e["crop"] = {{"file", im.name}, {"bbox", {im.x0, im.y0, im.x1, im.y1}}};
    if (links[k]) {
      if (!links[k]->captions.empty()) e["captions"] = links[k]->captions;
      if (!links[k]->notes.empty()) e["notes"] = links[k]->notes;
    }
    if (!caption_of[k].empty()) e["caption_of"] = caption_of[k];
    if (!note_of[k].empty()) e["note_of"] = note_of[k];
    out.push_back(std::move(e));
  }
  return out;
}

nlohmann::json page_to_json(const PageResult &p, bool with_markdown, bool image_data) {
  if (!p.ok) return {{"page", p.page}, {"error", p.error}};
  nlohmann::json lay = nlohmann::json::array();
  for (const auto &b : p.layout) {
    nlohmann::json j = {{"cls", kDfineLabels[b.cls]}, {"pp", b.pp_cls >= 0 ? kPPLabels[b.pp_cls] : kDfineToPP[b.cls]},
                        {"score", b.score}, {"bbox", {b.x0, b.y0, b.x1, b.y1}}};
    if (!b.poly.empty()) j["poly"] = b.poly, j["shaped"] = b.shaped;  // PP-DocLayoutV3's region outline
    lay.push_back(std::move(j));
  }
  nlohmann::json lines = nlohmann::json::array();
  for (const auto &l : p.lines)
    lines.push_back({{"bbox", {l.x0, l.y0, l.x1, l.y1}}, {"text", l.text}, {"src", l.ocr ? "ocr" : "pdf"}});
  nlohmann::json regions = nlohmann::json::array();
  for (const auto &g : p.ocr_regions) regions.push_back({g.x0, g.y0, g.x1, g.y1});
  nlohmann::json formulas = nlohmann::json::array();
  for (const auto &f : p.formulas) formulas.push_back({{"layout", f.layout_index}, {"latex", f.latex}});
  nlohmann::json j = {{"page", p.page},
                      {"w", p.width},
                      {"h", p.height},
                      {"dpi", p.dpi},
                      {"rotation", p.rotation},
                      {"route", route_name(p.route)},
                      {"reasons", reasons_str(p.route_reasons)},
                      {"ocr_regions", regions},
                      {"det_boxes", p.det_boxes},
                      {"region_det", p.region_det},
                      {"rec_boxes", p.rec_boxes},
                      {"layout", lay},
                      {"lines", lines},
                      {"formulas", formulas},
                      {"order", p.reading_order},
                      {"ms", {{"text", p.ms.text}, {"render", p.ms.render}, {"gpu", p.ms.gpu}}}};
  nlohmann::json tables = nlohmann::json::array();
  for (const auto &t : p.tables) {
    nlohmann::json tj = {{"layout", t.layout_index}};
    if (!t.html.empty()) tj["html"] = t.html;
    else tj["markdown"] = t.markdown;
    tables.push_back(std::move(tj));
  }
  j["tables"] = tables;
  if (!p.images.empty()) {
    nlohmann::json images = nlohmann::json::array();
    for (const ExtractedImage &im : p.images) {
      nlohmann::json ij = {{"layout", im.layout_index}, {"cls", kDfineLabels[im.cls]}, {"kind", extract_kind(im.cls)},
                           {"bbox", {im.x0, im.y0, im.x1, im.y1}}, {"w", im.w}, {"h", im.h}, {"file", im.name}};
      if (image_data) ij["png_base64"] = base64(im.png);
      images.push_back(std::move(ij));
    }
    j["images"] = std::move(images);
  }
  j["elements"] = elements_json(p);
  if (with_markdown) j["markdown"] = p.markdown;
  return j;
}

nlohmann::json stats_to_json(const ParseStats &s) {
  return {{"pages", s.pages},
          {"failed", s.failed},
          {"routes", {{"native", s.routes[kNative]}, {"partial", s.routes[kPartial]}, {"full_ocr", s.routes[kFullOcr]}}},
          {"wall_ms", s.wall_ms},
          {"load_ms", s.load_ms},
          {"lines", s.lines},
          {"formulas", s.formulas},
          {"ms_sum",
           {{"text", s.text_ms},
            {"render", s.render_ms},
            {"layout_wait", s.layout_wait_ms},
            {"ocr", s.ocr_ms},
            {"assemble", s.assemble_ms},
            {"formula", s.formula_ms}}}};
}

}  // namespace hp
