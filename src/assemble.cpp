#include "assemble.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <regex>

#include "core/layout/layout_types.h"
#include "core/markdown/markdown_export.h"
#include "style_md.h"
#include "text_layer.h"  // kStyleMath
#include "table_fix.h"
#include "table_grid.h"
#include "tablenet/text.h"
#ifndef HP_CPU_ONLY
#include "ordernet/page.h"  // OrderNet (TensorRT): not in the CPU build, which always takes the XY-cut path
#endif
#include "core/pipeline/pipeline_result.h"
#include "core/pipeline/reading_order_util.h"

namespace hp {
namespace {

int pp_class_id(std::string_view name) {
  const auto &L = hp::core::layout::kLayoutLabels;
  for (size_t i = 0; i < L.size(); ++i)
    if (L[i] == name) return static_cast<int>(i);
  return 22;  // text
}

hp::core::Box quad(float x0, float y0, float x1, float y1) {
  const int a = (int)std::lround(x0), b = (int)std::lround(y0), c = (int)std::lround(x1), d = (int)std::lround(y1);
  return hp::core::Box{{{{a, b}, {c, b}, {c, d}, {a, d}}}};
}

bool center_in(const PageLine &l, const LayoutBox &b) { return b.contains(0.5f * (l.x0 + l.x1), 0.5f * (l.y0 + l.y1)); }

// Lower-cased words (runs of ASCII alphanumerics and non-ASCII bytes); with html, text inside <...> is skipped. As
// ordernet/page.cpp's words_of.
std::vector<std::string> words_of(const std::string &s, bool html) {
  std::vector<std::string> out;
  std::string cur;
  bool tag = false;
  for (const char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    if (html && c == '<') tag = true;
    if (!tag && (std::isalnum(c) || c >= 0x80)) {
      cur += static_cast<char>(std::tolower(c));
      continue;
    }
    if (html && c == '>') tag = false;
    if (!cur.empty()) out.push_back(std::move(cur)), cur.clear();
  }
  if (!cur.empty()) out.push_back(std::move(cur));
  return out;
}

// How many of `line`'s words `table` holds in the line's order (longest common subsequence; ordernet/page.cpp).
size_t in_order_hits(const std::vector<std::string> &line, const std::vector<std::string> &table) {
  std::vector<size_t> prev(line.size() + 1, 0), cur(line.size() + 1, 0);
  for (const std::string &t : table) {
    for (size_t j = 1; j <= line.size(); ++j) cur[j] = line[j - 1] == t ? prev[j - 1] + 1 : std::max(prev[j], cur[j - 1]);
    std::swap(prev, cur);
  }
  return prev[line.size()];
}

// UTF-8 byte offset of every codepoint (and the end).
std::vector<size_t> cp_offsets(const std::string &s) {
  std::vector<size_t> o;
  for (size_t i = 0; i < s.size(); ++i)
    if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) o.push_back(i);
  o.push_back(s.size());
  return o;
}

// V4 inline formulas: each formula's LaTeX replaces the words it covers in the line it sits on (vertical overlap >=
// half the smaller height, at least 30% of the box across the line). The covered characters are estimated from the
// box's place along the line, widened to whole words (trailing . , ; : stay outside); ranges are taken on the
// original text and applied right to left. Style runs inside a replaced range go, later ones shift.
// HP_V4_INLINE: ocr (default) only into OCR'd lines (a text layer already holds the math as text), all, 0 (off).
const std::string &inline_mode() {
  static const std::string mode = std::getenv("HP_V4_INLINE") ? std::getenv("HP_V4_INLINE") : "ocr";
  return mode;
}

// The splice's geometric test: formula box `fb` sits on line `ln`.
bool on_line(const PageLine &ln, const LayoutBox &fb) {
  if (ln.x1 - ln.x0 <= 1.f) return false;
  const float ov = std::min(ln.y1, fb.y1) - std::max(ln.y0, fb.y0);
  if (ov < 0.5f * std::min(ln.y1 - ln.y0, fb.y1 - fb.y0)) return false;
  const float ox = std::min(ln.x1, fb.x1) - std::max(ln.x0, fb.x0);
  return ox >= 0.3f * (fb.x1 - fb.x0);
}

void splice_inline_formulas(std::vector<PageLine> &lines, const std::vector<LayoutBox> &layout,
                            const std::vector<PageFormula> &formulas) {
  struct Cut { size_t a, b; std::string latex; };
  std::vector<std::vector<Cut>> cuts(lines.size());
  const std::string &mode = inline_mode();
  if (mode == "0") return;
  for (const PageFormula &f : formulas) {
    if (f.layout_index < 0 || f.layout_index >= static_cast<int>(layout.size())) continue;
    const LayoutBox &fb = layout[static_cast<size_t>(f.layout_index)];
    if (fb.role != Role::kInlineFormula) continue;
    std::string latex = f.latex;
    std::erase(latex, '$');
    while (!latex.empty() && std::isspace(static_cast<unsigned char>(latex.back()))) latex.pop_back();
    while (!latex.empty() && std::isspace(static_cast<unsigned char>(latex.front()))) latex.erase(latex.begin());
    if (latex.empty() || latex.back() == '\\') continue;  // a broken read keeps the line's own text
    if (std::count(latex.begin(), latex.end(), '{') != std::count(latex.begin(), latex.end(), '}')) continue;
    for (size_t li = 0; li < lines.size(); ++li) {
      const PageLine &ln = lines[li];
      if (mode == "ocr" && !ln.ocr) continue;
      if (!on_line(ln, fb)) continue;
      const float lw = ln.x1 - ln.x0;
      const std::vector<size_t> off = cp_offsets(ln.text);
      const size_t n = off.size() - 1;
      if (!n) continue;
      auto at = [&](size_t k) { return ln.text[off[k]]; };
      size_t a = static_cast<size_t>(std::clamp(std::floor((std::max(fb.x0, ln.x0) - ln.x0) / lw * n), 0.f, static_cast<float>(n)));
      size_t b = static_cast<size_t>(std::clamp(std::ceil((std::min(fb.x1, ln.x1) - ln.x0) / lw * n), static_cast<float>(a), static_cast<float>(n)));
      while (a > 0 && at(a - 1) != ' ') --a;
      while (b < n && at(b) != ' ') ++b;
      while (b > a && (at(b - 1) == '.' || at(b - 1) == ',' || at(b - 1) == ';' || at(b - 1) == ':')) --b;
      while (a < b && at(a) == ' ') ++a;
      // Only text that does not read as prose: no word of four or more letters ("x", "l/d = 1.15", "θmax" yes;
      // "second of the" no). The formula model misreads small crops, and a wrong LaTeX string must never replace
      // correct words.
      bool prose = false;
      int run = 0;
      for (size_t k = a; k < b && !prose; ++k) {
        const unsigned char c = static_cast<unsigned char>(at(k));
        run = std::isalpha(c) ? run + 1 : 0;
        prose = run >= 4;
      }
      if (b > a && !prose) cuts[li].push_back({off[a], off[b], latex});
      break;
    }
  }
  for (size_t li = 0; li < lines.size(); ++li) {
    auto &cs = cuts[li];
    if (cs.empty()) continue;
    std::ranges::sort(cs, {}, &Cut::a);
    std::vector<Cut> kept;  // overlapping ranges: the first
    for (Cut &c : cs)
      if (kept.empty() || c.a >= kept.back().b) kept.push_back(std::move(c));
    PageLine &ln = lines[li];
    for (auto it = kept.rbegin(); it != kept.rend(); ++it) {
      const std::string rep = "$" + it->latex + "$";
      const long delta = static_cast<long>(rep.size()) - static_cast<long>(it->b - it->a);
      ln.text.replace(it->a, it->b - it->a, rep);
      std::vector<StyleRun> st;
      for (StyleRun r : ln.styles) {
        if (r.e <= it->a) st.push_back(r);
        else if (r.b >= it->b) r.b = static_cast<uint32_t>(r.b + delta), r.e = static_cast<uint32_t>(r.e + delta), st.push_back(r);
      }
      // The formula is a math run: its $ delimiters are not escaped as currency (style_md.h).
      st.push_back({static_cast<uint32_t>(it->a), static_cast<uint32_t>(it->a + rep.size()), kStyleMath});
      ln.styles = std::move(st);
    }
  }
}

}  // namespace

std::vector<PageLine> merge_into_lines(const std::vector<PageLine> &in, const std::vector<LayoutBox> *layout) {
  // Slot inline OCR pieces into the native sequence.
  std::vector<PageLine> items;
  std::vector<const PageLine *> inl;
  for (const auto &it : in) (it.inline_ocr ? (void)inl.push_back(&it) : items.push_back(it));
  auto vov = [](const PageLine &a, const PageLine &b) {
    const float h = std::min(a.y1 - a.y0, b.y1 - b.y0);
    return h > 0 && std::min(a.y1, b.y1) - std::max(a.y0, b.y0) >= 0.5f * h;
  };
  for (const PageLine *p : inl) {
    const float h = p->y1 - p->y0;
    int best = -1;
    for (int j = 0; j < (int)items.size(); ++j)
      if (!items[j].ocr && vov(items[j], *p) && items[j].x1 <= p->x0 + 0.5f * h &&
          (best < 0 || items[j].x1 > items[best].x1))
        best = j;
    if (best < 0) {  // nothing to the left: before the nearest native item to the right
      for (int j = 0; j < (int)items.size(); ++j)
        if (!items[j].ocr && vov(items[j], *p) && items[j].x0 >= p->x1 - 0.5f * h &&
            (best < 0 || items[j].x0 < items[best].x0))
          best = j;
      if (best >= 0) { items.insert(items.begin() + best, *p); continue; }
      items.push_back(*p);
      continue;
    }
    items.insert(items.begin() + best + 1, *p);
  }
  // Line numbers in the gutter between two columns (patents: 5, 10, 15 ... down the middle): numbers that
  // are multiples of 5, outside tables, with text beside them on their row, stacked in one column of the page
  // and rising down it. Left in, each lands inside a sentence of the column next to it ("claim 1, 55 wherein").
  {
    struct Num {
      size_t i;
      int v;
      float cx, cy;
    };
    std::vector<Num> nums;
    for (size_t i = 0; i < items.size(); ++i) {
      const PageLine &p = items[i];
      std::string_view t = p.text;
      while (!t.empty() && t.front() == ' ') t.remove_prefix(1);
      while (!t.empty() && t.back() == ' ') t.remove_suffix(1);
      if (t.empty() || t.size() > 3 || !std::all_of(t.begin(), t.end(), [](char c) { return c >= '0' && c <= '9'; }))
        continue;
      const int v = std::stoi(std::string(t));
      const float h = p.y1 - p.y0;
      if (v == 0 || v % 5 || p.x1 - p.x0 > 2.5f * h) continue;
      const float cx = 0.5f * (p.x0 + p.x1), cy = 0.5f * (p.y0 + p.y1);
      bool in_table = false;
      if (layout)
        for (const LayoutBox &b : *layout)
          in_table |= b.role == Role::kTable && cx >= b.x0 && cx <= b.x1 && cy >= b.y0 && cy <= b.y1;
      bool beside = false;
      for (const PageLine &q : items)
        beside |= &q != &p && std::min(p.y1, q.y1) - std::max(p.y0, q.y0) >= 0.5f * h && (q.x1 <= p.x0 || q.x0 >= p.x1);
      if (beside && !in_table) nums.push_back({i, v, cx, cy});
    }
    std::vector<char> drop(items.size(), 0);
    for (const Num &a : nums) {
      std::vector<const Num *> col;
      const float h = items[a.i].y1 - items[a.i].y0;
      for (const Num &b : nums)
        if (std::abs(b.cx - a.cx) <= 1.5f * h) col.push_back(&b);
      if (col.size() < 3) continue;
      std::ranges::sort(col, {}, &Num::cy);
      bool rising = true;
      for (size_t k = 1; k < col.size(); ++k) rising &= col[k]->v > col[k - 1]->v;
      if (rising) drop[a.i] = 1;
    }
    if (std::ranges::find(drop, 1) != drop.end()) {
      std::vector<PageLine> kept;
      for (size_t i = 0; i < items.size(); ++i)
        if (!drop[i]) kept.push_back(std::move(items[i]));
      items = std::move(kept);
    }
  }
  // Detected OCR lines, top to bottom and left to right: det emits them in a run-dependent order,
  // and the merge below joins neighbours in sequence (the same page came out differently from run
  // to run).
  {
    auto first = std::find_if(items.begin(), items.end(), [](const PageLine &p) { return p.ocr && !p.inline_ocr; });
    if (std::all_of(first, items.end(), [](const PageLine &p) { return p.ocr && !p.inline_ocr; })) {
      std::vector<float> hs;
      for (auto i = first; i != items.end(); ++i) hs.push_back(i->y1 - i->y0);
      if (!hs.empty()) {
        std::nth_element(hs.begin(), hs.begin() + hs.size() / 2, hs.end());
        const float band = std::max(1.f, 0.5f * hs[hs.size() / 2]);
        std::stable_sort(first, items.end(), [&](const PageLine &a, const PageLine &b) {
          const int ra = static_cast<int>(0.5f * (a.y0 + a.y1) / band), rb = static_cast<int>(0.5f * (b.y0 + b.y1) / band);
          return ra != rb ? ra < rb : a.x0 < b.x0;
        });
      }
    }
  }
  // Smallest layout region holding a point (-1: none).
  auto region_of = [&](float cx, float cy) {
    int best = -1;
    float area = 1e30f;
    if (!layout) return best;
    for (size_t k = 0; k < layout->size(); ++k) {
      const LayoutBox &b = (*layout)[k];
      if (!b.contains(cx, cy)) continue;
      const float a = (b.x1 - b.x0) * (b.y1 - b.y0);
      if (a < area) area = a, best = static_cast<int>(k);
    }
    return best;
  };
  std::vector<PageLine> out;
  int out_region = -1;  // region of out.back()'s last merged OCR piece
  for (const auto &it : items) {
    const bool det_line = it.ocr && !it.inline_ocr;
    const int it_region = det_line ? region_of(0.5f * (it.x0 + it.x1), 0.5f * (it.y0 + it.y1)) : -1;
    if (!out.empty()) {
      PageLine &l = out.back();
      // Two detected lines merge only inside one layout region: next to each other in sorted order,
      // lines of neighbouring columns sit within the 2.5-height gap (BHL CER 0.091 -> 0.050,
      // olmOCR-bench 65.1 -> 65.9).
      if (det_line && l.ocr && !l.inline_ocr && it_region != out_region) {
        out.push_back(it);
        out_region = it_region;
        continue;
      }
      const float h = std::min(l.y1 - l.y0, it.y1 - it.y0);
      const float ov = std::min(l.y1, it.y1) - std::max(l.y0, it.y0);
      const float gap = it.x0 - l.x1;
      const bool same_kind = (l.ocr && !l.inline_ocr) == (it.ocr && !it.inline_ocr);
      if (same_kind && h > 0 && ov >= 0.5f * h && gap > -0.5f * h && gap < 2.5f * h) {
        // A one-letter drop cap starts the word beside it ("T" + "out est dit" -> "Tout est dit").
        auto one_letter = [](const std::string &t) {
          if (t.empty()) return false;
          const unsigned char c = static_cast<unsigned char>(t[0]);
          const size_t n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
          return t.size() == n && (c >= 0x80 || std::isalpha(c));
        };
        const bool cap = one_letter(l.text) && l.y1 - l.y0 > 2.5f * (it.y1 - it.y0);
        // Two math items set tight ("$\mathbf{a}\in$" + "$_{\mathbb{A}}$", pieces of a big operator) keep a space:
        // "$a$$b$" reads as display math in Markdown.
        const bool math_pair = !l.text.empty() && l.text.back() == '$' && !it.text.empty() && it.text[0] == '$';
        if ((gap > 0.12f * h && !cap) || math_pair) l.text += ' ';
        const auto off = static_cast<uint32_t>(l.text.size());
        l.text += it.text;
        for (const StyleRun &r : it.styles) l.styles.push_back({r.b + off, r.e + off, r.style});
        // A drop cap (over 2.5x the height of the text beside it) widens the line but does not make it tall:
        // a line as tall as the cap sorts below the paragraph lines the cap spans.
        const float hl = l.y1 - l.y0, hi = it.y1 - it.y0;
        if (hl > 2.5f * hi) l.y0 = it.y0, l.y1 = it.y1;
        else if (hi <= 2.5f * hl) l.y0 = std::min(l.y0, it.y0), l.y1 = std::max(l.y1, it.y1);
        l.x0 = std::min(l.x0, it.x0);
        l.x1 = std::max(l.x1, it.x1);
        l.conf = std::min(l.conf, it.conf);
        continue;
      }
    }
    out.push_back(it);
    out_region = it_region;
  }
  return out;
}

std::vector<char> formula_reads(const std::vector<LayoutBox> &layout, const std::vector<PageLine> &items) {
  std::vector<char> want(layout.size(), 0);
  const std::string &mode = inline_mode();
  bool any_inline = false;
  for (size_t i = 0; i < layout.size(); ++i) {
    want[i] = layout[i].role == Role::kFormula || (layout[i].role == Role::kInlineFormula && mode != "0" && mode != "ocr");
    any_inline = any_inline || (layout[i].role == Role::kInlineFormula && mode == "ocr");
  }
  if (!any_inline || std::none_of(items.begin(), items.end(), [](const PageLine &l) { return l.ocr; })) return want;
  const std::vector<PageLine> lines = merge_into_lines(items, &layout);
  for (size_t i = 0; i < layout.size(); ++i)
    if (layout[i].role == Role::kInlineFormula)
      want[i] = std::any_of(lines.begin(), lines.end(), [&](const PageLine &ln) { return ln.ocr && on_line(ln, layout[i]); });
  return want;
}

AssembledPage assemble_page(int page_index, int w, int h, const std::vector<LayoutBox> &layout_in,
                            const std::vector<PageLine> &items, std::vector<PageLine> lines,
                            const std::vector<PageFormula> &formulas, const std::vector<ModelTable> &model_tables,
                            on::OrderNet *ordernet, void *stream, const std::vector<ImageLink> &images, bool v4) {
  AssembledPage page;
  if (v4) splice_inline_formulas(lines, layout_in, formulas);
  // ── layout in the PP vocabulary ── (key: the V4 reading order; inline formulas live inside their lines)
  struct L { LayoutBox b; int cls; int src; double key = 0; int level = 0; };
  std::vector<L> lay;
  for (size_t i = 0; i < layout_in.size(); ++i) {
    if (v4 && layout_in[i].role == Role::kInlineFormula) continue;
    // Furniture by role (V4's margin vertical text included) is the core's header / footer: left out of the text.
    const int cls = v4 && is_furniture(layout_in[i].role)
                        ? pp_class_id(layout_in[i].role == Role::kPageHeader ? "header" : "footer")
                        : pp_class_id(core_label(layout_in[i]));
    lay.push_back({layout_in[i], cls, static_cast<int>(i), static_cast<double>(layout_in[i].order)});
  }

  // doc_title: on the first page, the Title whose lines are tallest (and clearly
  // taller than other titles) in the top half of the page; not when the layout names one itself (V4).
  const bool has_doc_title = std::any_of(layout_in.begin(), layout_in.end(), [](const LayoutBox &b) { return b.role == Role::kDocTitle; });
  if (page_index == 0 && !has_doc_title) {
    int best = -1;
    float best_h = 0, second_h = 0;
    for (size_t i = 0; i < lay.size(); ++i) {
      if (lay[i].cls != pp_class_id("paragraph_title") || lay[i].b.y0 > 0.5f * h) continue;
      float lh = 0;
      int n = 0;
      for (const auto &ln : lines)
        if (center_in(ln, lay[i].b)) { lh += ln.y1 - ln.y0; ++n; }
      if (!n) continue;
      lh /= n;
      if (lh > best_h) { second_h = best_h; best_h = lh; best = (int)i; }
      else second_h = std::max(second_h, lh);
    }
    if (best >= 0 && best_h > 1.15f * second_h) lay[best].cls = pp_class_id("doc_title");
  }

  // formula_number: an "(n)" line at the right edge of a display formula band.
  static const std::regex kNum(R"(^\s*\(\s*[0-9]+[a-z]?(\.[0-9]+)?\s*\)\s*$)");
  const int formula_cls = pp_class_id("display_formula");
  for (const auto &ln : lines) {
    if (!std::regex_match(ln.text, kNum)) continue;
    const float cy = 0.5f * (ln.y0 + ln.y1);
    for (const auto &f : lay)
      // Only numbers OUTSIDE the formula box: inside it the formula model reads "(n)" itself.
      if (f.cls == formula_cls && cy >= f.b.y0 && cy <= f.b.y1 && ln.x0 >= f.b.x1 - 2.f) {
        lay.push_back({LayoutBox{0, 1.f, ln.x0, ln.y0, ln.x1, ln.y1}, pp_class_id("formula_number"), -1, f.key + 0.25});
        break;
      }
  }

  if (v4) {
    // Lines in no region: consecutive ones (stacked, overlapping across, under 0.8 line heights apart) form a text
    // region placed right after the region nearest to it.
    std::vector<int> orph;
    for (size_t i = 0; i < lines.size(); ++i) {
      const float cx = 0.5f * (lines[i].x0 + lines[i].x1), cy = 0.5f * (lines[i].y0 + lines[i].y1);
      if (std::none_of(lay.begin(), lay.end(), [&](const L &r) { return r.b.contains(cx, cy); })) orph.push_back(static_cast<int>(i));
    }
    std::stable_sort(orph.begin(), orph.end(), [&](int a, int b) { return lines[a].y0 < lines[b].y0; });
    std::vector<std::array<float, 4>> groups;
    for (int i : orph) {
      const PageLine &l = lines[static_cast<size_t>(i)];
      const float lh = l.y1 - l.y0;
      bool joined = false;
      for (auto &g : groups)
        if (l.y0 - g[3] < 0.8f * lh && l.y0 >= g[1] && std::min(l.x1, g[2]) - std::max(l.x0, g[0]) > 0) {
          g = {std::min(g[0], l.x0), g[1], std::max(g[2], l.x1), std::max(g[3], l.y1)};
          joined = true;
          break;
        }
      if (!joined) groups.push_back({l.x0, l.y0, l.x1, l.y1});
    }
    const size_t n_real = lay.size();
    for (const auto &g : groups) {
      LayoutBox gb{-1, 1.f, g[0], g[1], g[2], g[3]};
      gb.pp_cls = 22, gb.role = Role::kText;  // text
      double key = 1e6 + g[1];
      float best = 1e30f;
      for (size_t k = 0; k < n_real; ++k) {
        const LayoutBox &r = lay[k].b;
        const float dx = std::max({0.f, r.x0 - g[2], g[0] - r.x1}), dy = std::max({0.f, r.y0 - g[3], g[1] - r.y1});
        const float d = dx * dx + dy * dy;
        if (d < best) best = d, key = lay[k].key + 0.5 + 1e-6 * g[1];
      }
      lay.push_back({gb, pp_class_id("text"), -1, key});
    }
    // Headings: a text region of one or two lines that does not end a sentence and stands out as a heading does
    // (wholly bold, letters clearly taller than the page's body text, or one ALL-CAPS line), as OrderNet's page
    // assembly decides it for its text blocks.
    auto members = [&](const LayoutBox &b) {
      std::vector<int> m;
      for (size_t i = 0; i < lines.size(); ++i)
        if (b.contains(0.5f * (lines[i].x0 + lines[i].x1), 0.5f * (lines[i].y0 + lines[i].y1))) m.push_back(static_cast<int>(i));
      std::stable_sort(m.begin(), m.end(), [&](int a, int b) { return lines[a].y0 < lines[b].y0; });
      return m;
    };
    std::vector<float> hs;
    for (const L &r : lay)
      if (r.b.role == Role::kText)
        for (int i : members(r.b)) hs.push_back(lines[static_cast<size_t>(i)].y1 - lines[static_cast<size_t>(i)].y0);
    float body = 0;
    if (hs.size() >= 8) {
      std::nth_element(hs.begin(), hs.begin() + static_cast<long>(hs.size() / 2), hs.end());
      body = hs[hs.size() / 2];
    }
    std::vector<size_t> by_key(lay.size());
    std::iota(by_key.begin(), by_key.end(), size_t{0});
    std::stable_sort(by_key.begin(), by_key.end(), [&](size_t a, size_t b) { return lay[a].key < lay[b].key; });
    const int title_cls = pp_class_id("paragraph_title");
    for (size_t q = 0; q < by_key.size(); ++q) {
      L &r = lay[by_key[q]];
      if (r.b.role != Role::kText || label_of(r.b) != "text") continue;  // not vertical / aside text, not a TOC
      const std::vector<int> m = members(r.b);
      if (m.empty() || m.size() > 2) continue;
      std::string text;
      for (int i : m) text += lines[static_cast<size_t>(i)].text + " ";
      std::string_view t(text);
      while (!t.empty() && t.back() == ' ') t.remove_suffix(1);
      if (t.empty()) continue;
      static const std::u32string kEnds = U".!?:;\u3002\uff01\uff1f\uff1a\uff1b\uff0e\"\u201d)]";
      const std::u32string last32 = tn::utf32(std::string(t));
      if (!last32.empty() && kEnds.find(last32.back()) != std::u32string::npos) continue;
      int words = 0, letters = 0, upper = 0, lower = 0;
      bool in_word = false;
      for (const char ch : t) {
        const bool sp = ch == ' ';
        if (!sp && !in_word) ++words;
        in_word = !sp;
        letters += (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || static_cast<unsigned char>(ch) >= 0x80;
        upper += ch >= 'A' && ch <= 'Z', lower += ch >= 'a' && ch <= 'z';
      }
      if (words > 12 || letters < 3 || t.front() == '-' || t.front() == '*' || t.front() == '|') continue;
      if (q + 1 < by_key.size()) {  // not a paragraph's first line: the next region starts in lower case
        const std::vector<int> nm = members(lay[by_key[q + 1]].b);
        if (!nm.empty()) {
          const std::string &nx = lines[static_cast<size_t>(nm.front())].text;
          const size_t f = nx.find_first_not_of(' ');
          if (f != std::string::npos && nx[f] >= 'a' && nx[f] <= 'z') continue;
        }
      }
      {
        std::string last(t.substr(t.find_last_of(' ') == std::string_view::npos ? 0 : t.find_last_of(' ') + 1));
        for (char &ch : last) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        static constexpr std::string_view kJoin[] = {"a", "an", "the", "and", "or", "of", "in", "on", "to", "for",
                                                     "with", "by", "at", "from", "as", "is", "are", "was", "that"};
        if (std::ranges::find(kJoin, std::string_view(last)) != std::end(kJoin)) continue;
      }
      bool bold = true, tall = body > 0;
      for (int i : m) {
        const PageLine &l = lines[static_cast<size_t>(i)];
        std::string s = styled_markdown(l);
        std::string_view v(s);
        while (!v.empty() && v.front() == ' ') v.remove_prefix(1);
        while (!v.empty() && v.back() == ' ') v.remove_suffix(1);
        bold &= v.size() > 4 && v.substr(0, 2) == "**" && v.substr(v.size() - 2) == "**" &&
                v.find("**", 2) == v.size() - 2 - (v.substr(v.size() - 3) == "***" ? 1 : 0);
        tall &= l.y1 - l.y0 >= 1.35f * body;
      }
      const bool caps = upper >= 4 && lower == 0 && m.size() == 1;
      if (bold || tall || caps) r.cls = title_cls;
    }
    // Heading depth, as OrderNet's page assembly sets it: section headings in tiers of size (median line height,
    // within 12%), largest first, from "##" (the layout's doc title is the "#"); a numbered heading takes its depth
    // from the numbering ("2" ##, "2.1" ###, "2.1.3" ####).
    const int ref_cls = pp_class_id("reference");
    auto numbering_depth = [&](const std::string &t) {
      size_t i = t.find_first_not_of(' ');
      if (i == std::string::npos || !std::isdigit(static_cast<unsigned char>(t[i]))) return 0;
      int depth = 0;
      while (i < t.size() && std::isdigit(static_cast<unsigned char>(t[i]))) {
        size_t j = i;
        while (j < t.size() && std::isdigit(static_cast<unsigned char>(t[j]))) ++j;
        if (j - i > 2) return 0;  // a year or a figure, not a section number
        ++depth;
        if (j < t.size() && t[j] == '.' && j + 1 < t.size() && std::isdigit(static_cast<unsigned char>(t[j + 1]))) i = j + 1;
        else {
          i = j;
          break;
        }
      }
      if (i < t.size() && (t[i] == '.' || t[i] == ')')) ++i;
      return i < t.size() && t[i] == ' ' && depth <= 4 ? depth : 0;
    };
    std::vector<std::pair<float, size_t>> heads;
    for (size_t k = 0; k < lay.size(); ++k) {
      if (lay[k].cls != title_cls && lay[k].cls != ref_cls) continue;
      std::vector<float> lh;
      for (int i : members(lay[k].b)) lh.push_back(lines[static_cast<size_t>(i)].y1 - lines[static_cast<size_t>(i)].y0);
      if (lh.empty()) continue;
      std::nth_element(lh.begin(), lh.begin() + static_cast<long>(lh.size() / 2), lh.end());
      heads.push_back({lh[lh.size() / 2], k});
    }
    std::sort(heads.begin(), heads.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    float tier_h = 0;
    int tier = -1;
    for (const auto &[hh, k] : heads) {
      if (tier < 0 || hh < 0.88f * tier_h) ++tier, tier_h = hh;
      lay[k].level = std::min(2 + tier, 4);
      const std::vector<int> m = members(lay[k].b);
      if (!m.empty())
        if (const int d = numbering_depth(lines[static_cast<size_t>(m.front())].text)) lay[k].level = std::min(1 + d, 5);
    }
  }

  // Smallest region first: a line's layout_id is the FIRST region containing its centre.
  std::stable_sort(lay.begin(), lay.end(), [](const L &a, const L &b) {
    return (a.b.x1 - a.b.x0) * (a.b.y1 - a.b.y0) < (b.b.x1 - b.b.x0) * (b.b.y1 - b.b.y0);
  });

  hp::core::pipeline::OcrPipelineResult res;
  res.image_width = w;
  res.image_height = h;
  std::vector<int> src_to_new(layout_in.size(), -1), new_to_src;
  for (size_t i = 0; i < lay.size(); ++i) {
    hp::core::layout::LayoutBox b;
    b.class_id = lay[i].cls;
    b.score = lay[i].b.score;
    b.box = quad(lay[i].b.x0, lay[i].b.y0, lay[i].b.x1, lay[i].b.y1);
    if (lay[i].b.shaped) b.poly = lay[i].b.poly, b.poly_tol = lay[i].b.tol;  // PP-DocLayoutV3 outline
    res.layout.push_back(b);
    if (lay[i].src >= 0) src_to_new[lay[i].src] = static_cast<int>(i);
    new_to_src.push_back(lay[i].src);
  }
  for (const auto &ln : lines) {
    hp::core::OCRResultItem it;
    it.text = styled_markdown(ln);  // the region renderer's text: styled Markdown (style_md.h)
    it.confidence = ln.conf;
    it.box = quad(ln.x0, ln.y0, ln.x1, ln.y1);
    it.source = ln.ocr ? "" : "pdf";
    res.results.push_back(std::move(it));
  }
  for (const auto &f : formulas) {
    if (f.layout_index < 0 || f.layout_index >= (int)src_to_new.size() || src_to_new[f.layout_index] < 0) continue;
    hp::core::router::FormulaResult r;
    r.layout_id = src_to_new[f.layout_index];
    r.latex = f.latex;
    r.score = f.score;
    r.box = res.layout[r.layout_id].box;
    res.formulas.push_back(std::move(r));
  }
  // Tables. LayoutNet's tables go to the Table region each overlaps most (at least half of the
  // smaller box; D-FINE decides where tables are, the model their structure), in reading order
  // when a region holds several. Other Table regions get a grid from their spans (table_grid.h).
  std::vector<std::vector<const ModelTable *>> by_region(layout_in.size());
  for (const ModelTable &mt : model_tables) {
    int best = -1;
    float best_ov = 0;
    for (size_t i = 0; i < layout_in.size(); ++i) {
      if (layout_in[i].role != Role::kTable || src_to_new[i] < 0) continue;
      const LayoutBox &b = layout_in[i];
      const float ix = std::min(mt.x1, b.x1) - std::max(mt.x0, b.x0), iy = std::min(mt.y1, b.y1) - std::max(mt.y0, b.y0);
      if (ix <= 0 || iy <= 0) continue;
      const float small = std::min((mt.x1 - mt.x0) * (mt.y1 - mt.y0), (b.x1 - b.x0) * (b.y1 - b.y0));
      const float ov = ix * iy / std::max(small, 1.f);
      if (ov > best_ov) best_ov = ov, best = static_cast<int>(i);
    }
    if (best >= 0 && best_ov >= 0.5f) by_region[best].push_back(&mt);
  }
  for (size_t i = 0; i < layout_in.size(); ++i) {
    if (layout_in[i].role != Role::kTable || src_to_new[i] < 0) continue;
    hp::core::router::TableResult t;
    t.layout_id = src_to_new[i];
    t.box = res.layout[t.layout_id].box;
    PageTable pt{static_cast<int>(i), {}, {}};
    if (!by_region[i].empty()) {
      auto &v = by_region[i];
      std::stable_sort(v.begin(), v.end(), [](const ModelTable *a, const ModelTable *b) { return a->y0 < b->y0; });
      // The region's spans (page points) for each table's header band (table_fix.h): a header row
      // LayoutNet left out of the table but D-FINE put in the region joins the table instead of
      // being lost. Spans inside a model table's box are that table's.
      const float k = v[0]->px_per_pt;
      std::vector<tfix::BandSpan> spans;
      std::vector<char> taken;
      for (const auto &it : items) {
        if (!center_in(it, layout_in[i])) continue;
        spans.push_back({it.text, it.x0 / k, it.y0 / k, (it.x1 - it.x0) / k, (it.y1 - it.y0) / k});
        const float cx = 0.5f * (it.x0 + it.x1), cy = 0.5f * (it.y0 + it.y1);
        taken.push_back(std::any_of(model_tables.begin(), model_tables.end(), [&](const ModelTable &m) {
          return m.x0 - k <= cx && cx <= m.x1 + k && m.y0 - k <= cy && cy <= m.y1 + k;
        }));
      }
      for (const ModelTable *mt : v)
        pt.html += (pt.html.empty() ? "" : "\n") + tfix::model_table_html(mt->grid, spans, taken);
      t.html = pt.html;
    } else {
      std::vector<PageLine> spans;
      for (const auto &it : items)
        if (center_in(it, layout_in[i])) spans.push_back(it);
      pt.markdown = table_markdown(std::move(spans));
      if (pt.markdown.empty()) continue;
      t.markdown = pt.markdown;
    }
    res.tables.push_back(std::move(t));
    page.tables.push_back(std::move(pt));
  }
  // OrderNet: reading order and blocks over the page's lines (ordernet/page.h). Without it, or on a
  // page it cannot take (under 2 or over 2048 lines), XY-cut over the regions and the region renderer.
#ifndef HP_CPU_ONLY
  if (ordernet) {
    std::vector<std::pair<int, std::string>> image_md, table_md;
    for (const ImageLink &l : images)
      (l.kind == "table" ? table_md : image_md).push_back({l.layout_index, "![" + l.kind + "](" + l.target + ")"});
    on::PageOrder po = on::order_page(*ordernet, static_cast<cudaStream_t>(stream), w, h, layout_in, lines, formulas,
                                      page.tables, image_md, table_md);
    if (po.ok) {
      page.markdown = std::move(po.markdown);
      page.order = std::move(po.order);
      page.lines = std::move(lines);
      page.ordered_by_model = true;
      return page;
    }
  }
#else
  (void)ordernet;
  (void)stream;
#endif
  hp::core::markdown::MarkdownOptions mo;
  if (v4) {
    // V4's reading order: regions by their key (its order heads; a stray line group after its nearest region), each
    // region's lines top to bottom (rows of half a median line height), then left to right.
    hp::core::assign_layout_ids(res.results, res.layout, /*synthesise_when_empty=*/true);
    std::vector<double> key(res.layout.size(), 1e9);
    for (size_t i = 0; i < lay.size() && i < key.size(); ++i) key[i] = lay[i].key;
    // A table region's lines its parsed table does not hold (under half of their words in the table, in the line's
    // order: a plan sheet or form the layout called one big table) stay text, as OrderNet's page assembly keeps
    // them: grouped into text regions right before the table (the region's upper half) or right after it.
    for (const auto &t : res.tables) {
      const int ti = t.layout_id;
      if (ti < 0 || static_cast<size_t>(ti) >= lay.size()) continue;
      const std::vector<std::string> in_table = words_of(t.html.empty() ? t.markdown : t.html, /*html=*/true);
      const float mid = 0.5f * (lay[static_cast<size_t>(ti)].b.y0 + lay[static_cast<size_t>(ti)].b.y1);
      std::vector<int> left;
      for (size_t ri = 0; ri < res.results.size(); ++ri) {
        if (res.results[ri].layout_id != ti) continue;
        const std::vector<std::string> w = words_of(lines[ri].text, false);
        if (!w.empty() && in_order_hits(w, in_table) * 2 < w.size()) left.push_back(static_cast<int>(ri));
      }
      std::stable_sort(left.begin(), left.end(), [&](int a, int b) { return lines[a].y0 < lines[b].y0; });
      int cur = -1;
      float cur_y1 = 0;
      for (int ri : left) {
        const PageLine &l = lines[static_cast<size_t>(ri)];
        const bool above = 0.5f * (l.y0 + l.y1) < mid;
        if (cur < 0 || l.y0 - cur_y1 > 0.8f * (l.y1 - l.y0) || (key[static_cast<size_t>(cur)] < key[static_cast<size_t>(ti)]) != above) {
          hp::core::layout::LayoutBox nb;
          nb.class_id = pp_class_id("text");
          nb.score = 1.f;
          nb.box = quad(l.x0, l.y0, l.x1, l.y1);
          res.layout.push_back(nb);
          new_to_src.push_back(-1);
          key.push_back(key[static_cast<size_t>(ti)] + (above ? -0.25 : 0.25) + 1e-6 * l.y0);
          cur = static_cast<int>(res.layout.size()) - 1;
        }
        res.results[static_cast<size_t>(ri)].layout_id = cur;
        cur_y1 = l.y1;
      }
    }
    std::vector<float> hs;
    for (const auto &ln : lines) hs.push_back(ln.y1 - ln.y0);
    float band = 1.f;
    if (!hs.empty()) {
      std::nth_element(hs.begin(), hs.begin() + static_cast<long>(hs.size() / 2), hs.end());
      band = std::max(1.f, 0.5f * hs[hs.size() / 2]);
    }
    std::vector<int> ord(res.results.size());
    std::iota(ord.begin(), ord.end(), 0);
    auto rk = [&](int ri) {
      const int li = res.results[static_cast<size_t>(ri)].layout_id;
      return li >= 0 && static_cast<size_t>(li) < key.size() ? key[static_cast<size_t>(li)] : 1e9;
    };
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
      const double ka = rk(a), kb = rk(b);
      if (ka != kb) return ka < kb;
      const PageLine &la = lines[static_cast<size_t>(a)], &lb = lines[static_cast<size_t>(b)];
      const int ra = static_cast<int>(0.5f * (la.y0 + la.y1) / band), rb = static_cast<int>(0.5f * (lb.y0 + lb.y1) / band);
      return ra != rb ? ra < rb : la.x0 < lb.x0;
    });
    res.reading_order = std::move(ord);
    mo.heading_level.assign(res.layout.size(), 0);
    for (size_t i = 0; i < lay.size() && i < res.layout.size(); ++i) mo.heading_level[i] = lay[i].level;
    mo.region_key = std::move(key);
    mo.caption_as_heading = false;
    mo.inject_labels = false;
    mo.image_text_when_unlinked = true;
    mo.display_math_one_line = true;
    mo.safe_formula_fallback = false;
    mo.bullet_lists = true;
    mo.dehyphenate = true;
    mo.plain_headings = true;
    mo.class_forms = true;
    mo.ignore_labels.erase("seal");  // a seal is an image: linked when extracted, else its text stays (image_text_when_unlinked)
    mo.min_text_codepoints = 1;      // a one-character region (a label, a digit) is text too, as on the D-FINE path
    page.ordered_by_model = true;
  } else {
    hp::core::pipeline::maybe_assign_reading_order(true, res.results, res.layout, res.reading_order);
  }
  mo.toc_rows = true;  // contents pages: one line per entry (both layout pipelines)
  // Image regions: a link to the extracted file, or nothing (no file was written).
  for (const ImageLink &l : images)
    if (l.kind == "stamp") mo.ignore_labels.erase("seal");  // a seal is furniture unless extracted
  page.markdown = hp::core::markdown::render_markdown(res, mo, nullptr, [&](const hp::core::markdown::MarkdownAsset &a) {
    const int src = a.layout_index >= 0 && a.layout_index < static_cast<int>(new_to_src.size()) ? new_to_src[a.layout_index] : -1;
    for (const ImageLink &l : images)
      if (l.layout_index == src) {
        a.alt = l.kind;
        return l.target;
      }
    return std::string();
  });
  merge_adjacent_emphasis(page.markdown);
  page.order = res.reading_order;
  page.lines = std::move(lines);
  return page;
}

}  // namespace hp
