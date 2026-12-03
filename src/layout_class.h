#pragma once
// Layout regions from either layout engine (ModelConfig::layout): D-FINE (OXR stage2_b2, 12 classes; dfine_layout.h)
// or PP-DocLayoutV4 (25 classes, quads and reading order; layout_v4.h). A region keeps its engine's own class (`cls`
// for D-FINE, `pp_cls` for V4); what it means downstream is its Role, which every consumer (formulas, tables, crops,
// captions, furniture, Markdown) asks instead of a class name. D-FINE's classes map to the roles they always had, so
// the D-FINE pipeline is unchanged; V4's 25 classes keep their identity and each maps to the role it stands for.

#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

namespace hp {

inline constexpr std::array<std::string_view, 12> kDfineLabels = {
    "Caption", "Footnote", "Formula", "Text", "Page-footer", "Page-header",
    "Picture", "Title", "Table", "Code Block", "Stamp", "Chemical Structure"};

// Nearest PP-DocLayout label (the class vocabulary of core/layout), per D-FINE class.
inline constexpr std::array<std::string_view, 12> kDfineToPP = {
    "figure_title", "footnote", "display_formula", "text", "footer", "header",
    "image", "paragraph_title", "table", "algorithm", "seal", "image"};

// PP-DocLayoutV4's classes (inference.yml label_list order; also the core's vocabulary).
inline constexpr std::array<std::string_view, 25> kPPLabels = {
    "abstract", "algorithm", "aside_text", "chart", "content", "display_formula", "doc_title", "figure_title",
    "footer", "footer_image", "footnote", "formula_number", "header", "header_image", "image", "inline_formula",
    "number", "paragraph_title", "reference", "reference_content", "seal", "table", "text", "vertical_text",
    "vision_footnote"};

// What a region is to the stages after layout.
enum class Role : uint8_t {
  kText,           // running text: the text flow (OCR / text layer)
  kAbstract,       // running text (V4 abstract)
  kDocTitle,       // the document title: "# "
  kTitle,          // a section heading: "## "
  kReference,      // the references heading (V4 reference): "## "
  kRefEntry,       // a reference entry (V4 reference_content): running text
  kCaption,        // a figure / table caption: linked to its element, a float in the flow
  kFootnote,       // a page footnote: a float
  kNote,           // a note under a figure / table (V4 vision_footnote): linked to its element as a note
  kFormula,        // a display formula: PP-FormulaNet -> $$ $$
  kInlineFormula,  // an inline formula (V4): PP-FormulaNet -> $ $ inside its line
  kFormulaNumber,  // an equation number (V4): joins its display formula
  kTable,          // a table: cell detector / LayoutNet / geometric grid
  kPicture,        // an image: crop + link
  kChart,          // a chart (V4): crop + link
  kChem,           // a chemical structure (D-FINE): crop + link
  kStamp,          // a stamp / seal: crop when extracted, else furniture
  kPageHeader,     // page furniture at the top (header, header image, page number)
  kPageFooter,     // page furniture at the bottom (footer, footer image, page number)
  kCode,           // code / algorithm: fenced block
};
inline constexpr int kRoles = static_cast<int>(Role::kCode) + 1;
// Role names (extracted file kinds, JSON "role").
inline constexpr std::array<std::string_view, kRoles> kRoleNames = {
    "text", "abstract", "doc_title", "title", "reference", "reference_entry", "caption", "footnote", "note", "formula",
    "inline_formula", "formula_number", "table", "picture", "chart", "chemical_structure", "stamp", "page_header",
    "page_footer", "code"};

struct LayoutBox {
  int cls = 0;  // D-FINE class id (kDfineLabels); -1 for a V4 region
  float score = 0.f;
  float x0 = 0, y0 = 0, x1 = 0, y1 = 0;  // page pixels
  int pp_cls = -1;           // V4 class id (kPPLabels); -1 for a D-FINE region
  Role role = Role::kText;   // what the region is downstream
  int order = -1;            // V4 reading order rank (0 = first); -1: none (D-FINE)
  // V4: the region's quad (page px, top-left, top-right, bottom-right, bottom-left). `shaped`: tilted enough to leave
  // out >= 10% of the box, so containment tests use it (within `tol` px).
  std::vector<std::array<float, 2>> poly;
  bool shaped = false;
  float tol = 0.f;
  // A point inside the region: its box, and its quad when shaped.
  [[nodiscard]] bool contains(float x, float y) const;
};

// The role of a D-FINE class (the behaviour the D-FINE pipeline always had).
Role dfine_role(int cls);
// The role of a V4 class; a page number (number) is header or footer furniture by its place on the page.
Role pp_role(int pp_cls, float cy, float page_h);
// The engine's own label of a region (a D-FINE name or a V4 name).
std::string_view label_of(const LayoutBox &b);
// The region's class in the core's (PP-DocLayout) vocabulary: V4's own, or D-FINE's nearest.
std::string_view core_label(const LayoutBox &b);
inline std::string_view role_name(Role r) { return kRoleNames[static_cast<size_t>(r)]; }

// Role groups.
inline bool is_image_role(Role r) { return r == Role::kPicture || r == Role::kChart || r == Role::kChem || r == Role::kStamp; }
inline bool is_furniture(Role r) { return r == Role::kPageHeader || r == Role::kPageFooter; }

}  // namespace hp
