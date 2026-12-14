#include "core/table/html_reconstruct.h"
#include "core/markdown/markdown_export.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "markdown_internal.h"
#include "core/common/geometry/box.h"
#include "core/common/types.h"
#include "core/layout/layout_types.h"
#include "core/router/router_types.h"

namespace hp::core::markdown {
namespace {

using mddetail::column_major_order;
using mddetail::inline_code;
using mddetail::kColMinBodyBlocks;
using mddetail::latex_is_mode_collapsed;
using mddetail::latex_is_render_safe;
using mddetail::trim;

// ── small string utils ──────────────────────────────────────────────────

[[nodiscard]] std::string to_lower_ascii(std::string_view s) {
  std::string o(s);
  for (char &c : o)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return o;
}

// Count Unicode codepoints (UTF-8 lead bytes) so the orphan-length gate is
// script-agnostic — a single CJK glyph counts as one, not three.
[[nodiscard]] int codepoint_count(std::string_view s) {
  int n = 0;
  for (unsigned char c : s)
    if ((c & 0xC0) != 0x80) ++n; // not a continuation byte
  return n;
}

// Join the visible text of an ordered set of OCR lines with single spaces,
// collapsing internal whitespace runs so a wrapped paragraph reads as one line.
[[nodiscard]] std::string join_lines(const std::vector<std::string> &lines) {
  std::string out;
  for (const auto &raw : lines) {
    std::string t = trim(raw);
    if (t.empty()) continue;
    if (!out.empty()) out += ' ';
    out += t;
  }
  return out;
}

// ── table HTML hygiene ───────────────────────────────────────────────────
//
// Recognizers emit `<html><body><table …>…</table></body></html>`. The
// document wrapper is invalid inside Markdown and makes most viewers show raw
// text or drop the table. Keep ONLY the bare `<table>…</table>` (colspan /
// rowspan preserved). Returns "" when there is no table to embed.
[[nodiscard]] std::string strip_table_wrapper(const std::string &html) {
  const std::string lo = to_lower_ascii(html);
  const size_t a = lo.find("<table");
  const size_t b = lo.rfind("</table>");
  if (a == std::string::npos || b == std::string::npos || b < a) return {};
  // Single choke point for every backend's table HTML entering the Markdown
  // document — sanitize here so no <script>/on*= can survive into rendered
  // output regardless of which recognizer produced it (defense in depth;
  // SLANeXt already escapes cell text, the VLM passthrough is also sanitized
  // at source). Bare `<table>…</table>`, colspan/rowspan kept.
  const std::string inner =
      trim(std::string_view(html).substr(a, (b + 8) - a)); // 8 = "</table>"
  return hp::core::table::sanitize_table_html(inner);
}

// Strip surrounding parens/whitespace from a detected formula number so
// \tag{N} renders "(N)" rather than "((N))".
[[nodiscard]] std::string clean_tag(std::string s) {
  s = trim(s);
  if (s.size() >= 2 && s.front() == '(' && s.back() == ')')
    s = trim(s.substr(1, s.size() - 2));
  return s;
}

// Class-id constants (pinned by the static_asserts in layout_types.h).
constexpr int kClassDisplayFormula = 5;
constexpr int kClassFormulaNumber  = 11;
constexpr int kClassInlineFormula  = 15;

[[nodiscard]] bool is_image_label(std::string_view l) {
  return l == "image" || l == "chart" || l == "header_image" ||
         l == "footer_image" || l == "seal";
}

// Text-bearing classes the orphan-length gate applies to (titles / formulas /
// tables / images are exempt — handled by their own branches).
[[nodiscard]] bool length_gated(std::string_view l) {
  return l == "text" || l == "content" || l == "abstract" ||
         l == "aside_text" || l == "footnote" || l == "vision_footnote" ||
         l == "vertical_text" || l == "reference" || l == "reference_content" ||
         l == "number" || l == "SupplementaryRegion";
}

// Escape the characters that terminate a Markdown image-link caption or
// destination — an OCR'd ']' or ')' in a figure caption must not truncate
// the link and leak the rest as raw text.
std::string escape_md_link_text(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    // A newline would terminate the ![...] link; captions are single-line by
    // construction but OCR text is untrusted, so fold to spaces.
    if (c == '\n' || c == '\r') {
      if (!out.empty() && out.back() != ' ') out.push_back(' ');
      continue;
    }
    if (c == '[' || c == ']' || c == '(' || c == ')' || c == '\\')
      out.push_back('\\');
    out.push_back(c);
  }
  return out;
}

} // namespace

const std::unordered_set<std::string> &default_ignore_labels() {
  static const std::unordered_set<std::string> kIgnore = {
      "header", "header_image", "footer", "footer_image", "number", "seal"};
  return kIgnore;
}

bool is_page_number(std::string_view w) {
  auto one = [](std::string_view p) {
    if (p.empty() || p.size() > 7) return false;
    if (std::all_of(p.begin(), p.end(), [](char c) { return c >= '0' && c <= '9'; })) return p.size() <= 4;
    return std::all_of(p.begin(), p.end(), [](char c) { return std::strchr("ivxlcdm", c) != nullptr; }) ||
           std::all_of(p.begin(), p.end(), [](char c) { return std::strchr("IVXLCDM", c) != nullptr; });
  };
  if (w.empty() || w.size() > 16) return false;
  // a range or a list: "5-9", "5–9", "10,11"
  size_t from = 0;
  for (size_t i = 0; i <= w.size(); ++i) {
    const bool sep = i == w.size() || w[i] == '-' || w[i] == ',' ||
                     (i + 2 < w.size() && w.substr(i, 3) == "–");
    if (!sep) continue;
    if (!one(w.substr(from, i - from))) return false;
    if (i < w.size() && w[i] != '-' && w[i] != ',') i += 2;  // the en dash is three bytes
    from = i + 1;
  }
  return true;
}

std::string toc_markdown(const std::vector<TocRun> &runs, bool detect, bool need_leaders) {
  struct Row { float y0, y1; std::vector<size_t> items; };
  std::vector<size_t> by_y(runs.size());
  for (size_t i = 0; i < runs.size(); ++i) by_y[i] = i;
  std::stable_sort(by_y.begin(), by_y.end(),
                   [&](size_t a, size_t b) { return runs[a].y0 + runs[a].y1 < runs[b].y0 + runs[b].y1; });
  std::vector<Row> rows;
  for (size_t i : by_y) {
    const TocRun &r = runs[i];
    if (!rows.empty()) {
      Row &q = rows.back();
      const float ov = std::min(r.y1, q.y1) - std::max(r.y0, q.y0);
      if (ov >= 0.5f * std::min(r.y1 - r.y0, q.y1 - q.y0)) {
        q.items.push_back(i);
        q.y0 = std::min(q.y0, r.y0), q.y1 = std::max(q.y1, r.y1);
        continue;
      }
    }
    rows.push_back({r.y0, r.y1, {i}});
  }
  struct Item {
    std::string text;
    bool leader;
  };
  std::vector<Item> raw;
  for (Row &row : rows) {
    std::sort(row.items.begin(), row.items.end(), [&](size_t a, size_t b) { return runs[a].x0 < runs[b].x0; });
    std::string item;
    for (size_t i : row.items) {
      std::string s = trim(runs[i].text);
      {  // a page number set in the row's bold or italic ("**1**") is a plain number
        size_t k = 0;
        while (k < s.size() / 2 && s[k] == '*' && s[s.size() - 1 - k] == '*') ++k;
        if (k && is_page_number(std::string_view(s).substr(k, s.size() - 2 * k))) s = s.substr(k, s.size() - 2 * k);
      }
      if (!s.empty()) item += (item.empty() ? "" : " ") + s;
    }
    std::string o;  // leader dots: a run of 4+ dots (spaces between allowed) -> " … "
    bool leader = false;
    for (size_t i = 0; i < item.size();) {
      size_t j = i, dots = 0;
      while (j < item.size() && (item[j] == '.' || item[j] == ' ')) dots += item[j++] == '.';
      if (dots >= 4 || (dots >= 2 && is_page_number(trim(item.substr(j))))) {
        while (!o.empty() && o.back() == ' ') o.pop_back();
        o += " \u2026 ";
        i = j;
        leader = true;
      } else {
        o.append(item, i, std::max(j, i + 1) - i);
        i = std::max(j, i + 1);
      }
    }
    o = trim(o);
    if (!o.empty()) raw.push_back({std::move(o), leader});
  }
  // An entry wrapped onto a second row: a row without a page number at its end continues on the next one unless
  // that row starts a new entry (a section number "7.5", a part numeral "II", or a marked "*7.5").
  auto last_word = [](const std::string &s) {
    const size_t sp = s.find_last_of(' ');
    return sp == std::string::npos ? std::string_view() : std::string_view(s).substr(sp + 1);
  };
  auto starts_entry = [](const std::string &s) {
    std::string_view w(s);
    w = w.substr(0, w.find(' '));
    while (!w.empty() && w.front() == '*') w.remove_prefix(1);
    if (w.empty()) return false;
    if (std::all_of(w.begin(), w.end(), [](char ch) { return (ch >= '0' && ch <= '9') || ch == '.'; }))
      return w.front() != '.';
    return std::all_of(w.begin(), w.end(), [](char ch) { return std::strchr("IVXLC", ch) != nullptr; });
  };
  std::vector<std::string> items;
  int numbered = 0, leaders = 0;
  bool open = false;  // the last item has no page number yet
  for (Item &it : raw) {
    if (open && !starts_entry(it.text)) {
      items.back() += " " + it.text;
    } else {
      items.push_back(std::move(it.text));
    }
    leaders += it.leader;
    open = !is_page_number(last_word(items.back()));
  }
  for (const std::string &it : items) numbered += is_page_number(last_word(it));
  const int n = static_cast<int>(items.size());
  if (detect && (n < (need_leaders ? 3 : 2) || (need_leaders && leaders == 0) || numbered * 10 < n * 6)) return {};
  std::string q;
  for (const std::string &it : items) q += (q.empty() ? "- " : "\n- ") + it;
  return q;
}

std::string render_markdown(const pipeline::OcrPipelineResult &res,
                            const MarkdownOptions &opts,
                            std::vector<MarkdownAsset> *assets_out,
                            const ImageSrcResolver &resolver) {
  const auto &layout = res.layout;
  const auto &results = res.results;
  const size_t nL = layout.size();
  const size_t nR = results.size();

  if (nL == 0) {
    // No layout: emit text lines in their native order as one paragraph each.
    std::vector<std::string> parts;
    for (const auto &it : results) {
      std::string t = trim(it.text);
      if (codepoint_count(t) >= opts.min_text_codepoints) parts.push_back(t);
    }
    std::string md;
    for (size_t i = 0; i < parts.size(); ++i) {
      if (i) md += "\n\n";
      md += parts[i];
    }
    return md.empty() ? md : md + "\n";
  }

  // Axis-aligned rect per layout cell.
  std::vector<std::array<int, 4>> lr(nL);
  for (size_t i = 0; i < nL; ++i) lr[i] = hp::core::aabb(layout[i].box);

  auto li_of = [&](const OCRResultItem &it) -> int {
    if (it.layout_id >= 0 && static_cast<size_t>(it.layout_id) < nL)
      return it.layout_id;
    for (size_t j = 0; j < nL; ++j)
      if (hp::core::centroid_in_aabb(it.box, lr[j]))
        return static_cast<int>(j);
    return -1;
  };

  // Rank every result: reading_order first (text XY-cut), then any leftover by
  // geometry, so each result has a total order even if reading_order is partial.
  std::vector<int> rank(nR, -1);
  int next_rank = 0;
  for (int ri : res.reading_order)
    if (ri >= 0 && static_cast<size_t>(ri) < nR && rank[ri] < 0)
      rank[ri] = next_rank++;
  std::vector<int> leftover;
  for (size_t ri = 0; ri < nR; ++ri)
    if (rank[ri] < 0) leftover.push_back(static_cast<int>(ri));
  std::sort(leftover.begin(), leftover.end(), [&](int a, int b) {
    auto ra = hp::core::aabb(results[a].box), rb = hp::core::aabb(results[b].box);
    return ra[1] != rb[1] ? ra[1] < rb[1] : ra[0] < rb[0];
  });
  for (int ri : leftover) rank[ri] = next_rank++;

  // Group results by region (members carry result indices, kept in rank order).
  std::vector<std::vector<int>> members(nL);
  for (size_t ri = 0; ri < nR; ++ri) {
    int li = li_of(results[ri]);
    if (li >= 0) members[li].push_back(static_cast<int>(ri));
  }
  for (auto &m : members)
    std::sort(m.begin(), m.end(), [&](int a, int b) { return rank[a] < rank[b]; });

  // Per-region structure payloads, keyed by layout index (== their layout_id).
  std::unordered_map<int, const router::TableResult *> table_by_li;
  std::unordered_map<int, const router::FormulaResult *> formula_by_li;
  for (const auto &t : res.tables)
    if (t.layout_id >= 0 && static_cast<size_t>(t.layout_id) < nL)
      table_by_li[t.layout_id] = &t;
  for (const auto &f : res.formulas)
    if (f.layout_id >= 0 && static_cast<size_t>(f.layout_id) < nL)
      formula_by_li[f.layout_id] = &f;

  // Fold formula_number regions into the nearest display_formula on the same
  // vertical band; consumed numbers are not emitted as stray paragraphs.
  std::vector<char> consumed(nL, 0);
  std::unordered_map<int, std::string> tag_of; // display-formula li -> tag text
  if (opts.fold_formula_numbers) {
    for (size_t ni = 0; ni < nL; ++ni) {
      if (layout[ni].class_id != kClassFormulaNumber) continue;
      const int ncy = (lr[ni][1] + lr[ni][3]) / 2;
      int best = -1, best_dx = INT_MAX;
      for (size_t di = 0; di < nL; ++di) {
        if (layout[di].class_id != kClassDisplayFormula) continue;
        if (ncy < lr[di][1] || ncy > lr[di][3]) continue; // band overlap
        const int dx = std::abs(lr[ni][0] - lr[di][2]);    // number right of formula
        if (dx < best_dx) { best_dx = dx; best = static_cast<int>(di); }
      }
      if (best < 0) continue;
      std::string num;
      for (int ri : members[ni]) num += (num.empty() ? "" : " ") + trim(results[ri].text);
      num = clean_tag(num);
      if (!num.empty()) { tag_of[best] = num; consumed[ni] = 1; }
    }
  }

  // Center of a region, for placing structure-only cells (no OCR line) inline.
  auto center_rank = [&](size_t li) -> double {
    if (!members[li].empty()) return rank[members[li].front()];
    if (nR == 0) return 1e9 + lr[li][1]; // pure-geometric page
    const double cx = (lr[li][0] + lr[li][2]) * 0.5;
    const double cy = (lr[li][1] + lr[li][3]) * 0.5;
    int best = -1; double best_d = 1e30;
    for (size_t ri = 0; ri < nR; ++ri) {
      auto rb = hp::core::aabb(results[ri].box);
      const double rx = (rb[0] + rb[2]) * 0.5, ry = (rb[1] + rb[3]) * 0.5;
      const double d = (rx - cx) * (rx - cx) + (ry - cy) * (ry - cy);
      if (d < best_d) { best_d = d; best = static_cast<int>(ri); }
    }
    return best >= 0 ? rank[best] + 0.5 : 1e9 + lr[li][1];
  };

  // Emit order: class-priority bucket (header/body/footer), then inline rank.
  std::vector<int> order(nL);
  for (size_t i = 0; i < nL; ++i) order[i] = static_cast<int>(i);
  std::vector<double> key(nL);
  for (size_t i = 0; i < nL; ++i) key[i] = center_rank(i);
  const bool keyed = opts.region_key.size() == nL;
  if (keyed)
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      if (opts.region_key[a] != opts.region_key[b]) return opts.region_key[a] < opts.region_key[b];
      if (lr[a][1] != lr[b][1]) return lr[a][1] < lr[b][1];
      return lr[a][0] < lr[b][0];
    });
  else
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    const int ba = layout::reading_priority_bucket(layout[a].class_id);
    const int bb = layout::reading_priority_bucket(layout[b].class_id);
    if (ba != bb) return ba < bb;
    if (key[a] != key[b]) return key[a] < key[b];
    if (lr[a][1] != lr[b][1]) return lr[a][1] < lr[b][1];
    return lr[a][0] < lr[b][0];
  });

  // Column-aware re-ordering of the BODY bucket (Markdown view only). `order`
  // is bucket-major (TOP, then BODY, then BOTTOM are each contiguous), so the
  // body cells form one contiguous run we can reorder in place without
  // disturbing header/footer placement. A clean multi-column page is emitted
  // column-major; anything ambiguous keeps the reading_order sequence.
  if (opts.column_aware_order && !keyed) {
    size_t blo = 0;
    while (blo < order.size() &&
           layout::reading_priority_bucket(layout[order[blo]].class_id) != 1)
      ++blo;
    size_t bhi = blo;
    while (bhi < order.size() &&
           layout::reading_priority_bucket(layout[order[bhi]].class_id) == 1)
      ++bhi;
    if (bhi - blo >= static_cast<size_t>(kColMinBodyBlocks)) {
      std::vector<std::array<int, 4>> rects;
      rects.reserve(bhi - blo);
      for (size_t i = blo; i < bhi; ++i) rects.push_back(lr[order[i]]);
      if (auto perm = column_major_order(rects)) {
        std::vector<int> reordered;
        reordered.reserve(perm->size());
        for (int p : *perm) reordered.push_back(order[blo + p]);
        std::copy(reordered.begin(), reordered.end(), order.begin() + blo);
      }
    }
  }

  // Lines joined with spaces; with opts.dehyphenate a line-end hyphen after a letter, before a lower-case start, joins
  // the word ("exam-" + "ple"), keeping the hyphen when the page prints that word hyphenated inside a line
  // ("length-diameter"), as OrderNet's page assembly does.
  std::unordered_set<std::string> hyphenated;
  if (opts.dehyphenate)
    for (const auto &it : results) {
      const std::string &s = it.text;
      size_t i = 0;
      while (i < s.size()) {
        while (i < s.size() && s[i] == ' ') ++i;
        size_t j = i;
        while (j < s.size() && s[j] != ' ') ++j;
        const std::string w = s.substr(i, j - i);
        const size_t h = w.find('-');
        if (h != std::string::npos && h > 0 && h + 1 < w.size()) hyphenated.insert(w);
        i = j;
      }
    }
  auto join = [&](const std::vector<std::string> &ls) {
    if (!opts.dehyphenate) return join_lines(ls);
    std::string out;
    for (const auto &raw : ls) {
      std::string t = trim(raw);
      if (t.empty()) continue;
      if (!out.empty()) {
        const unsigned char nx = static_cast<unsigned char>(t[0]);
        const bool hy = out.size() >= 2 && out.back() == '-' && std::isalpha(static_cast<unsigned char>(out[out.size() - 2]));
        if (hy && std::islower(nx)) {
          const size_t ws = out.find_last_of(' ');
          const std::string head = out.substr(ws == std::string::npos ? 0 : ws + 1);  // "length-"
          const std::string tail = t.substr(0, t.find(' '));                       // "diameter"
          if (!hyphenated.count(head + tail)) out.pop_back();
        } else {
          out += ' ';
        }
      }
      out += t;
    }
    return out;
  };
  auto gather = [&](int li) -> std::string {
    std::vector<std::string> lines;
    for (int ri : members[li]) lines.push_back(results[ri].text);
    return join(lines);
  };
  // With opts.bullet_lists: a region whose lines start list items ("•", "-", "1.", "a)") as one "- " / numbered item
  // per item, each item's lines joined; "" when no line starts an item.
  auto as_list = [&](int li) -> std::string {
    if (!opts.bullet_lists) return {};
    auto starts_item = [](const std::string &raw, std::string &rest, bool &numbered) {
      const std::string t = trim(raw);
      static const char *kBullets[] = {"\u2022", "\u25cf", "\u25aa", "\u25e6", "\u2023", "\u2219", "\u00b7",
                                       "\u25cb", "\u25a0", "\u25a1", "\u27a2", "\u25ba", "\u2013", "-", "*"};
      for (const char *b : kBullets) {
        const size_t n = std::strlen(b);
        if (t.size() > n + 1 && t.compare(0, n, b) == 0 && t[n] == ' ') { rest = trim(t.substr(n)); numbered = false; return true; }
      }
      size_t i = 0;
      while (i < t.size() && i < 3 && std::isdigit(static_cast<unsigned char>(t[i]))) ++i;
      if (i > 0 && i + 1 < t.size() && (t[i] == '.' || t[i] == ')') && t[i + 1] == ' ') { rest = t; numbered = true; return true; }
      if (t.size() > 3 && std::islower(static_cast<unsigned char>(t[0])) && t[1] == ')' && t[2] == ' ') { rest = t; numbered = true; return true; }
      return false;
    };
    std::vector<std::pair<bool, std::vector<std::string>>> items;  // (numbered, lines)
    bool any = false;
    for (int ri : members[li]) {
      std::string rest;
      bool numbered = false;
      if (starts_item(results[ri].text, rest, numbered)) {
        items.push_back({numbered, {rest}});
        any = true;
      } else if (!items.empty()) {
        items.back().second.push_back(results[ri].text);
      } else {
        items.push_back({false, {results[ri].text}});  // text before the first item: a lead-in paragraph line
        items.back().first = true;  // emitted as is
      }
    }
    if (!any) return {};
    std::string out;
    for (const auto &[numbered, ls] : items) {
      if (!out.empty()) out += "\n";
      out += (numbered ? "" : "- ") + join(ls);
    }
    return out;
  };

  auto toc_list = [&](int li, bool detect) -> std::string {
    std::vector<TocRun> runs;
    for (int ri : members[li]) {
      const auto r = hp::core::aabb(results[ri].box);
      runs.push_back({static_cast<float>(r[0]), static_cast<float>(r[1]), static_cast<float>(r[2]),
                      static_cast<float>(r[3]), results[ri].text});
    }
    return toc_markdown(runs, detect);
  };

  std::vector<std::string> parts;
  bool refs_open = false;

  for (int li : order) {
    if (consumed[li]) continue;
    const auto &cell = layout[li];
    const std::string label(layout::label_name(cell.class_id));
    if (opts.ignore_labels.count(label)) continue;

    const int cls = cell.class_id;

    // Structure-first dispatch (these own their payload, not gathered text).
    if (label == "table") {
      // An image of the table from the caller (hp: --extract tables) goes before it.
      if (resolver) {
        MarkdownAsset a;
        a.layout_index = li;
        a.kind = label;
        a.box = cell.box;
        if (const std::string src = resolver(a); !src.empty()) parts.push_back("![table](" + src + ")");
      }
      // Recognized HTML when the table backend ran; otherwise (backend off, e.g.
      // geometric PDF mode) fall back to the region's raw text so the table's
      // content is not silently dropped — it just lacks grid structure.
      if (auto it = table_by_li.find(li); it != table_by_li.end()) {
        std::string html = strip_table_wrapper(it->second->html);
        if (!html.empty()) { parts.push_back(std::move(html)); continue; }
        if (!it->second->markdown.empty()) { parts.push_back(it->second->markdown); continue; }
      }
      std::string txt = gather(li);
      if (!txt.empty()) parts.push_back(std::move(txt));
      continue;
    }
    if (cls == kClassDisplayFormula) {
      // Only content from the formula recognizer is LaTeX. When no recognized
      // result exists (formula backend off, e.g. geometric PDF mode, or the
      // region failed to recognize), gather(li) returns the region's raw
      // OCR / PDF-text-layer characters — NOT LaTeX. Wrapping those in $$ makes
      // KaTeX/MathJax render broken math, so emit them as a plain paragraph.
      if (auto f = formula_by_li.find(li); f != formula_by_li.end()) {
        std::string latex = trim(f->second->latex);
        if (latex.empty()) latex = gather(li);  // recognizer ran but empty: keep old fallback
        if (latex.empty()) continue;
        if (opts.drop_collapsed_formulas && !opts.display_math_one_line && latex_is_mode_collapsed(latex)) {
          if (!opts.collapsed_formula_note.empty())
            parts.push_back(opts.collapsed_formula_note);
          continue;
        }
        if (auto t = tag_of.find(li); t != tag_of.end())
          latex += " \\tag{" + t->second + "}";
        if (opts.display_math_one_line) {
          parts.push_back("$$" + latex + "$$");
          continue;
        }
        if (!opts.safe_formula_fallback || latex_is_render_safe(latex))
          parts.push_back("$$\n" + latex + "\n$$");
        else
          parts.push_back("```latex\n" + latex + "\n```");
      } else {
        std::string txt = gather(li);
        if (!txt.empty()) parts.push_back(std::move(txt));
      }
      continue;
    }
    if (cls == kClassInlineFormula) {
      if (auto f = formula_by_li.find(li); f != formula_by_li.end()) {
        std::string latex = trim(f->second->latex);
        if (latex.empty()) latex = gather(li);
        if (latex.empty()) continue;
        if (opts.drop_collapsed_formulas && latex_is_mode_collapsed(latex)) {
          if (!opts.collapsed_formula_note.empty())
            parts.push_back(opts.collapsed_formula_note);
          continue;
        }
        if (!opts.safe_formula_fallback || latex_is_render_safe(latex))
          parts.push_back("$" + latex + "$");
        else
          parts.push_back(inline_code(latex));
      } else {
        // Unrecognized inline formula: emit its text inline as plain prose
        // rather than as broken $…$ math.
        std::string txt = gather(li);
        if (!txt.empty()) parts.push_back(std::move(txt));
      }
      continue;
    }
    if (cls == kClassFormulaNumber) {
      // A formula_number is either folded into its display formula above (and
      // skipped via `consumed`) or orphaned because no display formula matched
      // / its host was dropped as garbage. Never emit a bare "(n)" paragraph —
      // standalone equation numbers are out-of-order reading-order noise.
      continue;
    }
    if (is_image_label(label)) {
      const int bid = cell.id >= 0 ? cell.id : li;
      MarkdownAsset a;
      a.layout_index = li;
      a.block_id = bid;
      a.kind = label;
      a.box = cell.box;
      a.rel_path = (opts.assets_dir.empty() ? std::string{}
                                            : opts.assets_dir + "/") +
                   "block" + std::to_string(bid) + ".png";
      const std::string src = resolver ? resolver(a) : a.rel_path;
      if (src.empty()) {  // the caller has no image for it (hp: not extracted)
        if (opts.image_text_when_unlinked)
          if (std::string txt = gather(li); !txt.empty()) parts.push_back(std::move(txt));
        continue;
      }
      const std::string caption = a.alt.empty() ? gather(li) : a.alt;
      parts.push_back("![" + escape_md_link_text(caption) + "](" + src + ")");
      if (assets_out) assets_out->push_back(std::move(a));
      continue;
    }

    // Text-bearing regions.
    std::string text = gather(li);
    if (text.empty()) continue;
    if (length_gated(label) && codepoint_count(text) < opts.min_text_codepoints)
      continue;

    // A heading is plain text when opts.plain_headings: the '#' marks it; inline emphasis / code / underline
    // markup from the line styles would only clutter it.
    auto plain = [&](std::string t) {
      if (!opts.plain_headings) return t;
      for (const char *m : {"<u>", "</u>", "<sup>", "</sup>", "<sub>", "</sub>", "**", "`", "~~"})
        for (size_t p = t.find(m); p != std::string::npos; p = t.find(m)) t.erase(p, std::strlen(m));
      return trim(t);
    };
    if (label == "doc_title") {
      parts.push_back("# " + plain(text));
    } else if (label == "paragraph_title" || (!opts.inject_labels && label == "reference")) {
      const int lv = li < static_cast<int>(opts.heading_level.size()) && opts.heading_level[li] >= 2
                         ? std::min(opts.heading_level[li], 6) : 2;
      parts.push_back(std::string(static_cast<size_t>(lv), '#') + " " + plain(text));
    } else if (opts.class_forms && label == "aside_text") {
      std::string q;
      for (int ri : members[li]) {
        const std::string t = trim(results[ri].text);
        if (!t.empty()) q += (q.empty() ? "> " : "\n> ") + t;
      }
      parts.push_back(q.empty() ? "> " + text : q);
    } else if (opts.class_forms && label == "content") {
      const std::string q = toc_list(li, false);
      parts.push_back(q.empty() ? text : q);
    } else if (opts.class_forms && label == "reference_content") {
      parts.push_back("- " + text);
    } else if (label == "figure_title" && opts.caption_as_heading) {
      parts.push_back("### " + text);
    } else if (!opts.inject_labels && (label == "abstract" || label == "reference_content")) {
      parts.push_back(text);
    } else if (label == "abstract") {
      parts.push_back("**Abstract** " + text);
    } else if (label == "algorithm") {
      parts.push_back("```\n" + text + "\n```");
    } else if (label == "reference" || label == "reference_content") {
      if (!refs_open) { parts.push_back("### References"); refs_open = true; }
      parts.push_back("- " + text);
    } else {
      // text, vertical_text, content, aside_text, footnote, vision_footnote,
      // SupplementaryRegion, and any unknown label → plain paragraph (or list items), or a table of contents
      // when the lines look like one (opts.toc_rows; the layout model has no contents class).
      if (opts.toc_rows && (label == "text" || label == "content")) {
        if (std::string toc = toc_list(li, true); !toc.empty()) {
          parts.push_back(std::move(toc));
          continue;
        }
      }
      std::string list = as_list(li);
      parts.push_back(list.empty() ? text : std::move(list));
    }
  }

  std::string md;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i) md += "\n\n";
    md += parts[i];
  }
  return md.empty() ? md : md + "\n";
}

} // namespace hp::core::markdown
