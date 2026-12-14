// OrderNet post-processing: a port of indra_ocr's order_post.py (line features, reading-order
// decoding) and layout_post.py (blocks -> Markdown). See order.h.
//
// The reference is numpy code; where its arithmetic decides the output, it is reproduced:
// float32 where numpy computes in float32 (NEP 50: a Python float operand does not widen a
// float32 array), numpy's pairwise summation for float32 sums over a contiguous axis
// (sequential sums over a strided axis and in cumsum), np.median (mean of the two middle
// values, in the array's dtype), argmax returning the first maximum. numpy's default argsort
// is unstable (introsort / SIMD sort); std::stable_sort is used, so the two agree except on
// equal keys. This file is built with -ffp-contract=off: no FMA contraction.

#include "ordernet/order.h"
#include "core/markdown/markdown_export.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cwctype>
#include <cstddef>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <string_view>

#include "ordernet/text.h"

namespace hp::on {
namespace {

// page.cpp's region lines: a placeholder ("TBLHOLD0X", "TLNKHOLD0X", "IMGHOLD0X") that the region's table or
// image replaces, or a display formula ("$...$"). Never a heading: its height is the region's, and the
// placeholder is all capitals (a promoted one printed a bare "#" before the table).
bool is_region_line(std::string_view t) {
  while (!t.empty() && t.back() == ' ') t.remove_suffix(1);
  if (t.size() >= 2 && t.front() == '$' && t.back() == '$') return true;
  const size_t h = t.find("HOLD");
  if (h == std::string_view::npos || h == 0 || h + 5 >= t.size() ||t.back() != 'X') return false;
  for (size_t i = 0; i < h; ++i)
    if (t[i] < 'A' || t[i] > 'Z') return false;
  for (size_t i = h + 4; i + 1 < t.size(); ++i)
    if (t[i] < '0' || t[i] > '9') return false;
  return true;
}

using Box = std::array<float, 4>;
constexpr double kInf = std::numeric_limits<double>::infinity();

// numpy's pairwise summation (float32 add.reduce over a contiguous run): blocks of up to 128
// summed with 8 accumulators, larger runs split in two at a multiple of 8.
float pairwise_sum(const float *a, ptrdiff_t n) {
  if (n < 8) {
    float res = -0.0f;
    for (ptrdiff_t i = 0; i < n; ++i) res += a[i];
    return res;
  }
  if (n <= 128) {
    float r[8];
    for (int j = 0; j < 8; ++j) r[j] = a[j];
    ptrdiff_t i = 8;
    for (; i < n - (n % 8); i += 8)
      for (int j = 0; j < 8; ++j) r[j] += a[i + j];
    float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  ptrdiff_t n2 = n / 2;
  n2 -= n2 % 8;
  return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

// np.sum / np.mean of a 1-D float32 array.
float np_sum(const std::vector<float> &v) { return 0.0f + pairwise_sum(v.data(), static_cast<ptrdiff_t>(v.size())); }
float np_mean(const std::vector<float> &v) { return np_sum(v) / static_cast<float>(v.size()); }

// np.median of a float32 array (float32 result: the middle value, or the float32 mean of the
// two middle values). v is taken by value and reordered.
float median_f32(std::vector<float> v) {
  const size_t n = v.size(), m = n / 2;
  std::nth_element(v.begin(), v.begin() + m, v.end());
  if (n % 2) return v[m];
  const float lo = *std::max_element(v.begin(), v.begin() + m);
  return (lo + v[m]) / 2.0f;
}

// np.median of float64 values.
double median_f64(std::vector<double> v) {
  const size_t n = v.size(), m = n / 2;
  std::nth_element(v.begin(), v.begin() + m, v.end());
  if (n % 2) return v[m];
  const double lo = *std::max_element(v.begin(), v.begin() + m);
  return (lo + v[m]) / 2.0;
}

// np.argmax: index of the first maximum.
template <class T>
int argmax(const T *v, int n) {
  int best = 0;
  for (int i = 1; i < n; ++i)
    if (v[i] > v[best]) best = i;
  return best;
}

// np.argsort, but stable (see the note at the top).
template <class T>
std::vector<int> argsort(const std::vector<T> &v) {
  std::vector<int> o(v.size());
  std::iota(o.begin(), o.end(), 0);
  std::stable_sort(o.begin(), o.end(), [&](int i, int j) { return v[i] < v[j]; });
  return o;
}

// Python round() of a float: half to even (the default rounding mode).
double py_round(double v) { return std::nearbyint(v); }

// Block class of a set of lines: argmax of the column sums of their class logits
// (cls_logits[blk].sum(0).argmax(); a sum over axis 0 adds the rows in order).
int block_class(const Heads &h, const std::vector<int> &blk) {
  std::array<float, kClasses> s{};
  for (int i : blk)
    for (int c = 0; c < kClasses; ++c) s[c] += h.cls[static_cast<size_t>(i) * kClasses + c];
  return argmax(s.data(), kClasses);
}

constexpr int kSection = 1, kHeader = 2, kFooter = 3, kList = 4, kTable = 5, kToc = 8, kForm = 9;

bool is_grid(int c) { return c == kTable || c == kForm || c == kToc; }  // GRID_LABELS

std::vector<Box> boxes_of(const std::vector<Line> &lines, const std::vector<int> &idx) {
  std::vector<Box> b;
  b.reserve(idx.size());
  for (int i : idx) b.push_back(lines[i].box);
  return b;
}

// ---------------------------------------------------------------------------
// order_post: XY-cut
// ---------------------------------------------------------------------------

struct Cut {
  float gap = 0.0f;
  int k = -1;
  std::vector<int> o;
};

// The widest whitespace gap along one axis (1: between rows, 0: between columns): lines
// sorted by their low edge, gap = next low edge - furthest high edge so far.
Cut best_cut(const std::vector<Box> &b, int axis) {
  const int lo_i = axis == 1 ? 1 : 0, hi_i = axis == 1 ? 3 : 2;
  std::vector<float> lo(b.size());
  for (size_t i = 0; i < b.size(); ++i) lo[i] = b[i][lo_i];
  Cut c;
  c.o = argsort(lo);
  float end = b[c.o[0]][hi_i];
  for (size_t k = 1; k < c.o.size(); ++k) {
    const float gap = lo[c.o[k]] - end;
    if (gap > c.gap) {
      c.gap = gap;
      c.k = static_cast<int>(k);
    }
    end = std::max(end, b[c.o[k]][hi_i]);
  }
  return c;
}

void xycut_rec(const std::vector<Box> &boxes, const std::vector<int> &ids, std::vector<int> &out) {
  if (ids.size() <= 1) {
    out.insert(out.end(), ids.begin(), ids.end());
    return;
  }
  std::vector<Box> b(ids.size());
  for (size_t i = 0; i < ids.size(); ++i) b[i] = boxes[ids[i]];
  Cut cy = best_cut(b, 1), cx = best_cut(b, 0);
  if (cy.k < 0 && cx.k < 0) {
    for (int i : order_top_down(b)) out.push_back(ids[i]);
    return;
  }
  const Cut &c = cy.gap >= cx.gap ? cy : cx;
  std::vector<int> first, second;
  for (int k = 0; k < static_cast<int>(c.o.size()); ++k) (k < c.k ? first : second).push_back(ids[c.o[k]]);
  xycut_rec(boxes, first, out);
  xycut_rec(boxes, second, out);
}

}  // namespace

// ---------------------------------------------------------------------------
// order_post: average-linkage clustering
// ---------------------------------------------------------------------------

// Not in order.h: tests/ordernet_parity_test declares it to rebuild the blocks.
namespace detail {
std::vector<std::vector<int>> cluster(const std::vector<float> &logits, int n);
}

// Average-linkage clustering of pairwise "same group" logits [n, n]: merge the two groups with
// the highest mean logit between them while that mean is positive (probability above one
// half). Unlike connected components, one wrong pair cannot join two groups that the other
// pairs keep apart.
//
// A merge changes only the merged group's row and column of the mean matrix, and each row
// keeps its best partner, so a page of n lines costs about n^2 instead of n^3. Groups come
// out by their smallest member, members sorted.
std::vector<std::vector<int>> detail::cluster(const std::vector<float> &logits, int n) {
  if (n == 0) return {};
  const size_t N = static_cast<size_t>(n);
  std::vector<double> S(N * N), M(N * N);
  for (size_t i = 0; i < N * N; ++i) S[i] = logits[i];
  for (size_t i = 0; i < N; ++i) S[i * N + i] = 0.0;
  M = S;  // mean logit between groups; -inf on the diagonal and dead groups
  for (size_t i = 0; i < N; ++i) M[i * N + i] = -kInf;
  std::vector<double> size(N, 1.0), best_v(N), row(N);
  std::vector<char> alive(N, 1);
  std::vector<int> best(N);
  std::vector<std::vector<int>> members(N);
  for (int i = 0; i < n; ++i) {
    members[i] = {i};
    best[i] = argmax(&M[i * N], n);
    best_v[i] = M[i * N + best[i]];
  }
  for (int it = 0; it < n - 1; ++it) {
    int a = argmax(best_v.data(), n);
    int b = best[a];
    if (best_v[a] <= 0) break;
    if (a > b) std::swap(a, b);
    double *Sa = &S[a * N];
    const double *Sb = &S[b * N];
    for (size_t j = 0; j < N; ++j) Sa[j] += Sb[j];
    for (size_t j = 0; j < N; ++j) S[j * N + a] += S[j * N + b];
    Sa[a] = 0.0;
    size[a] += size[b];
    alive[b] = 0;
    members[a].insert(members[a].end(), members[b].begin(), members[b].end());
    for (size_t j = 0; j < N; ++j) row[j] = alive[j] ? Sa[j] / (size[a] * size[j]) : -kInf;
    row[a] = -kInf;
    for (size_t j = 0; j < N; ++j) {
      M[a * N + j] = M[j * N + a] = row[j];
      M[b * N + j] = M[j * N + b] = -kInf;
    }
    best_v[b] = -kInf;
    best[a] = argmax(row.data(), n);
    best_v[a] = row[best[a]];
    // other rows: (j, a) changed and (j, b) is gone
    for (int j = 0; j < n; ++j) {
      if (j == a || !alive[j] || (best[j] != a && best[j] != b)) continue;
      best[j] = argmax(&M[j * N], n);
      best_v[j] = M[j * N + best[j]];
    }
    for (int j = 0; j < n; ++j) {
      if (j != a && alive[j] && row[j] > best_v[j]) {
        best[j] = a;
        best_v[j] = row[j];
      }
    }
  }
  std::vector<std::vector<int>> out;
  for (int i = 0; i < n; ++i) {
    if (!alive[i]) continue;
    std::sort(members[i].begin(), members[i].end());
    out.push_back(std::move(members[i]));
  }
  return out;
}

namespace {

// ---------------------------------------------------------------------------
// layout_post: text joining and tables
// ---------------------------------------------------------------------------

constexpr std::u32string_view kBullets = U"•-–▪◦*·→";

// Han, kana, CJK punctuation and fullwidth forms: written without spaces (Korean Hangul is
// not: Korean separates words with spaces).
bool cjk(char32_t o) {
  return (0x3000 <= o && o <= 0x30FF) || (0x3400 <= o && o <= 0x9FFF) || (0xF900 <= o && o <= 0xFAFF) ||
         (0xFF00 <= o && o <= 0xFFEF) || (0x20000 <= o && o <= 0x2FA1F);
}

// Join the lines of one paragraph. 'tumori-' + 'genesis' -> 'tumorigenesis'; a line break
// between two CJK characters takes no space.
char32_t lc(char32_t c) { return static_cast<char32_t>(std::towlower(static_cast<wint_t>(c))); }

// Hyphenated words that the page has in the middle of a line ("guide-lines", lower case): a line-end hyphen
// that makes one of them is the word's own hyphen and stays. Set by page_markdown for its page.
thread_local const std::set<std::u32string> *t_hyphenated = nullptr;

// The last whitespace-separated token of s (lower case).
std::u32string last_token(const std::u32string &s) {
  size_t b = s.size();
  while (b > 0 && !py::isspace(s[b - 1])) --b;
  std::u32string t = s.substr(b);
  for (char32_t &c : t) c = lc(c);
  return t;
}

bool url_token(const std::u32string &t) {
  return t.find(U"://") != std::u32string::npos || t.rfind(U"www.", 0) == 0 || t.rfind(U"(http", 0) == 0;
}

std::string join_lines(const std::vector<std::u32string> &texts) {
  std::u32string out;
  for (const auto &raw : texts) {
    const std::u32string_view t = py::strip(raw);
    if (t.empty()) continue;
    if (out.size() > 1 && out.back() == U'-' && py::isalpha(out[out.size() - 2]) && py::isalpha(t[0]) &&
        py::islower(t[0])) {
      // Keep the hyphen of a URL broken at its hyphen, and of a word the page hyphenates mid-line.
      const std::u32string tok = last_token(out);
      bool keep = url_token(tok);
      if (!keep && t_hyphenated) {
        size_t e = 0;
        while (e < t.size() && py::isalpha(t[e])) ++e;
        std::u32string w = tok;
        while (!w.empty() && !py::isalpha(w.front())) w.erase(w.begin());
        for (size_t i = 0; i < e; ++i) w += lc(t[i]);
        keep = t_hyphenated->count(w) > 0;
      }
      if (!keep) out.pop_back();
      out += t;
    } else if (!out.empty() && out.back() == U'/' && url_token(last_token(out))) {
      out += t;  // a URL broken after a slash
    } else if (!out.empty() && cjk(out.back()) && cjk(t[0])) {
      out += t;
    } else {
      if (!out.empty()) out += U' ';
      out += t;
    }
  }
  return py::utf8(out);
}

// _WHOLE_MATH = ^\$[^$]+\$$ on a stripped line: a line that is one formula.
bool whole_math(std::u32string_view s) {
  return s.size() >= 3 && s.front() == U'$' && s.back() == U'$' &&
         s.substr(1, s.size() - 2).find(U'$') == std::u32string_view::npos;
}

// _ITEM = ^\s*([•\-–▪◦*·→]|\(?\d{1,3}[.)]|\(?[a-zA-Z][.)])(\s|$): a list marker, followed by
// text or alone on its line (the detector often cuts a bullet off as a line of its own; the
// next line then joins its item). \s and \d are Python's Unicode classes.
bool item_start(std::u32string_view t) {
  const size_t n = t.size();
  auto tail = [&](size_t q) { return q == n || (q < n && py::isspace(t[q])); };
  auto closer = [&](size_t q) { return q < n && (t[q] == U'.' || t[q] == U')'); };
  size_t p = 0;
  while (p < n && py::isspace(t[p])) ++p;
  if (p == n) return false;
  if (py::contains(kBullets, t[p]) && tail(p + 1)) return true;
  const size_t q = p + (t[p] == U'(' ? 1 : 0);
  size_t run = 0;
  while (q + run < n && run < 4 && py::isdecimal(t[q + run])) ++run;
  if (run >= 1 && run <= 3 && closer(q + run) && tail(q + run + 1)) return true;
  const bool ascii_letter = q < n && ((t[q] >= U'a' && t[q] <= U'z') || (t[q] >= U'A' && t[q] <= U'Z'));
  return ascii_letter && closer(q + 1) && tail(q + 2);
}

// np.searchsorted(edges, x, side="right") with numpy 2.x's branchless binary search. The
// edges are not always sorted (overlapping column bands), and then the probe sequence decides
// the answer; checked against numpy on random unsorted arrays.
int searchsorted_right(const std::vector<double> &edges, double x) {
  size_t base = 0, n = edges.size();
  if (n == 0) return 0;
  while (n > 1) {
    const size_t half = n / 2;
    if (edges[base + half] <= x) base += half;
    n -= half;
  }
  return static_cast<int>(base + (edges[base] <= x ? 1 : 0));
}

using Rows = std::vector<std::vector<int>>;

// Group cell lines into rows by vertical centre, top to bottom, left to right.
Rows rows_of(const std::vector<Box> &boxes) {
  const size_t n = boxes.size();
  std::vector<float> cy(n), hs(n);
  for (size_t i = 0; i < n; ++i) {
    cy[i] = (boxes[i][1] + boxes[i][3]) / 2.0f;
    hs[i] = boxes[i][3] - boxes[i][1];
  }
  const float half_h = static_cast<float>(0.5 * static_cast<double>(median_f32(hs)));
  Rows rows;
  std::vector<float> cur;  // cy of the last row's lines
  for (int i : argsort(cy)) {
    if (!rows.empty() && std::fabs(cy[i] - np_mean(cur)) < half_h) {
      rows.back().push_back(i);
      cur.push_back(cy[i]);
    } else {
      rows.push_back({i});
      cur.assign(1, cy[i]);
    }
  }
  for (auto &r : rows)
    std::stable_sort(r.begin(), r.end(), [&](int a, int b) { return boxes[a][0] < boxes[b][0]; });
  return rows;
}

// Join the line rows of wrapped cells into one table row.
//
// Inside a wrapped cell the gap to the next line is the font's line gap; a new table row adds
// cell padding. A row joins the row above when its gap is under half the table's median row
// gap and under 0.6 line heights, and it has fewer lines than the row above (a continuation
// fills only the wrapped columns).
Rows merge_wrapped(const Rows &rows, const std::vector<Box> &boxes) {
  if (rows.size() < 3) return rows;
  std::vector<float> hs(boxes.size());
  for (size_t i = 0; i < boxes.size(); ++i) hs[i] = boxes[i][3] - boxes[i][1];
  const double h = median_f32(hs);
  std::vector<double> gaps;
  for (size_t r = 0; r + 1 < rows.size(); ++r) {
    float top = boxes[rows[r + 1][0]][1], bottom = boxes[rows[r][0]][3];
    for (int k : rows[r + 1]) top = std::min(top, boxes[k][1]);
    for (int k : rows[r]) bottom = std::max(bottom, boxes[k][3]);
    gaps.push_back(top - bottom);
  }
  const double med = median_f64(gaps);
  Rows out = {rows[0]};
  for (size_t r = 1; r < rows.size(); ++r) {
    const double g = gaps[r - 1];
    // A continuation fills only the wrapped columns: fewer lines than the row above.
    if (g < 0.5 * med && g < 0.6 * h && rows[r].size() < rows[r - 1].size())
      out.back().insert(out.back().end(), rows[r].begin(), rows[r].end());
    else
      out.push_back(rows[r]);
  }
  return out;
}

// An HTML table from cell lines (one text line per cell, as born-digital PDFs give).
//
// A first row that is one line across most of the table is a title: it goes before the table
// as text. The first remaining row is the header (<th>).
std::string table_html(const std::vector<Box> &boxes, const std::vector<std::string> &texts) {
  Rows rows = rows_of(boxes);
  float xmax = boxes[0][2], xmin = boxes[0][0];
  for (const Box &b : boxes) {
    xmax = std::max(xmax, b[2]);
    xmin = std::min(xmin, b[0]);
  }
  const float span_x = xmax - xmin;
  size_t width = 0;
  for (const auto &r : rows) width = std::max(width, r.size());
  if (rows.size() > 2 && rows[0].size() == 1 && width > 1) {
    const Box &t = boxes[rows[0][0]];
    if (t[2] - t[0] > 0.6f * span_x) {
      std::vector<Box> kb;
      std::vector<std::string> kt;
      for (size_t k = 0; k < texts.size(); ++k) {
        if (static_cast<int>(k) == rows[0][0]) continue;
        kb.push_back(boxes[k]);
        kt.push_back(texts[k]);
      }
      return texts[rows[0][0]] + "\n\n" + table_html(kb, kt);
    }
  }
  Rows full;
  for (const auto &r : rows)
    if (r.size() == width) full.push_back(r);
  rows = merge_wrapped(rows, boxes);
  // Column bands from the rows with the most cells: those rows rarely span.
  const int W = static_cast<int>(width);
  std::vector<std::array<float, 2>> bands(W);
  for (int c = 0; c < W; ++c) {
    std::vector<float> x0s, x1s;
    for (const auto &r : full) {
      x0s.push_back(boxes[r[c]][0]);
      x1s.push_back(boxes[r[c]][2]);
    }
    bands[c] = {median_f32(x0s), median_f32(x1s)};
  }
  // Widen each band to the midpoints between neighbours, so every x falls in one band.
  std::vector<double> edges = {-kInf};
  for (int c = 0; c + 1 < W; ++c) edges.push_back((bands[c][1] + bands[c + 1][0]) / 2.0f);
  edges.push_back(kInf);

  std::string out = "<table>";
  for (size_t ri = 0; ri < rows.size(); ++ri) {
    const char *tag = ri == 0 && rows.size() > 1 ? "th" : "td";
    std::map<int, std::pair<int, std::string>> cells;  // first band -> (span, text)
    std::vector<int> r = rows[ri];
    std::stable_sort(r.begin(), r.end(), [&](int a, int b) {
      return boxes[a][1] != boxes[b][1] ? boxes[a][1] < boxes[b][1] : boxes[a][0] < boxes[b][0];
    });
    for (int k : r) {
      const float x0 = boxes[k][0], x1 = boxes[k][2];
      const int first = searchsorted_right(edges, x0) - 1;
      const int last = searchsorted_right(edges, x1) - 1;
      // A cell spans every band it covers by more than half of the band.
      std::vector<int> span;
      for (int c = std::max(first, 0); c <= std::min(last, W - 1); ++c)
        if (std::min(x1, bands[c][1]) - std::max(x0, bands[c][0]) > 0.5f * (bands[c][1] - bands[c][0]))
          span.push_back(c);
      if (span.empty()) span.push_back(std::min(std::max(first, 0), W - 1));
      const int n_span = static_cast<int>(span.size());
      auto it = cells.find(span[0]);
      if (it == cells.end())
        cells[span[0]] = {n_span, texts[k]};
      else
        it->second = {std::max(it->second.first, n_span), it->second.second + " " + texts[k]};
    }
    out += "\n<tr>";
    for (int c = 0; c < W;) {
      auto it = cells.find(c);
      if (it != cells.end()) {
        const int n = it->second.first;
        out += "<";
        out += tag;
        if (n > 1) out += " colspan=\"" + std::to_string(n) + "\"";
        out += ">" + py::html_escape(it->second.second) + "</" + tag + ">";
        c += n;
      } else {
        out += "<" + std::string(tag) + "></" + tag + ">";
        c += 1;
      }
    }
    out += "</tr>";
  }
  out += "\n</table>";
  return out;
}

// _block_part: one block's markdown appended to parts (nothing for dropped furniture).
// A text block's lines joined where the page wrapped them, broken where the author did:
//  - a new paragraph or item, from indentation against the left edge most of the block's lines share (in the
//    line's column): a line there followed by one indented 1.5+ characters (a first-line indent), or one standing
//    out 3+ characters to the left (a hanging indent: references, numbered questions);
//  - a list of lines (contents without page numbers, an address, verse, names with titles): a block of 4+ lines
//    that all end with more than a fifth of the column to spare (prose fills its lines, whatever one line does).
// The lines between breaks join as before (hyphens, URLs, CJK). Pieces of one line each (a list of lines) are
// kept as Markdown line breaks, longer pieces become paragraphs. On 230 OmniDocBench pages of ten kinds (half
// to choose the thresholds, half to check them) this finds half the paragraph breaks inside a block at 0.9
// precision; the room at a single line's end does not tell (typesetters break paragraphs as a whole, and narrow
// columns end lines early). `col_right[k]`: the right edge of the text column line blk[k] sits in
// (page_markdown), or -inf: a block can run on from one column into the next, and a short list's own widest
// line is no measure of its column.
std::string join_wrapped(const std::vector<int> &blk, const std::vector<Line> &lines,
                         const std::vector<std::u32string> &texts, const std::vector<float> *col_right) {
  const size_t n = blk.size();
  if (n < 2) return join_lines(texts);
  // per line k >= 1, about the break before it: a candidate (a new row after a line not ending in a hyphen),
  // an indentation break, a line before it ending well short of its column
  std::vector<uint8_t> cand(n, 0), brk(n, 0), short_end(n, 0);
  std::vector<float> x0s;
  for (size_t k = 1; k < n; ++k) {
    const Line &a = lines[blk[k - 1]], &b = lines[blk[k]];
    const std::u32string s = py::utf32(b.text), prev = py::utf32(a.text);
    const std::u32string_view t = py::strip(s), p = py::strip(prev);
    const bool next_row = b.box[1] >= a.box[1] + 0.5f * (a.box[3] - a.box[1]);
    if (!next_row || t.empty() || p.empty() || p.back() == U'-') continue;
    cand[k] = 1;
    // the column: this block's lines that share line a's horizontal span, and the page's column edge
    float right = col_right ? (*col_right)[k - 1] : -1e30f, left = a.box[0];
    x0s.clear();
    for (int i : blk)
      if (std::min(lines[i].box[2], a.box[2]) > std::max(lines[i].box[0], a.box[0])) {
        right = std::max(right, lines[i].box[2]), left = std::min(left, lines[i].box[0]);
        x0s.push_back(lines[i].box[0]);
      }
    size_t word = 0;
    while (word < t.size() && !py::isspace(t[word])) ++word;
    int wide = 0, wword = 0;  // lengths in Latin-letter widths (a CJK character is about two)
    for (char32_t c : t) wide += py::is_wide(c) ? 2 : 1;
    for (size_t i = 0; i < word; ++i) wword += py::is_wide(t[i]) ? 2 : 1;
    const float per_char = std::max((b.box[2] - b.box[0]) / static_cast<float>(std::max(wide, 1)), 1e-3f);
    // the usual left edge: the densest one-character window of the column's line starts
    std::sort(x0s.begin(), x0s.end());
    float edge = a.box[0];
    for (size_t i = 0, j = 0, best = 0; i < x0s.size(); ++i) {
      while (x0s[i] - x0s[j] > per_char) ++j;
      if (i - j + 1 > best) best = i - j + 1, edge = x0s[j];
    }
    const float ind_a = (a.box[0] - edge) / per_char, ind_b = (b.box[0] - edge) / per_char;
    brk[k] = x0s.size() >= 3 && std::abs(ind_a) < 1.0f && (ind_b >= 1.5f || ind_b <= -3.0f);
    const float room = (right - a.box[2]) / per_char - static_cast<float>(wword + 1);  // spare after the next word
    short_end[k] = room > std::max(3.0f, 0.2f * (right - left) / per_char);
  }
  size_t n_cand = 0, n_short = 0;
  for (size_t k = 1; k < n; ++k) n_cand += cand[k], n_short += cand[k] && short_end[k];
  if (n_cand >= 3 && n_short == n_cand)
    for (size_t k = 1; k < n; ++k) brk[k] |= cand[k];
  std::vector<std::vector<std::u32string>> pieces{{texts[0]}};
  for (size_t k = 1; k < n; ++k) {
    if (brk[k])
      pieces.push_back({texts[k]});
    else
      pieces.back().push_back(texts[k]);
  }
  if (pieces.size() == 1) return join_lines(texts);
  const bool line_list = std::all_of(pieces.begin(), pieces.end(), [](const auto &q) { return q.size() == 1; });
  std::string out;
  for (const auto &q : pieces) {
    const std::string s = join_lines(q);
    if (s.empty()) continue;
    if (!out.empty()) out += line_list ? "  \n" : "\n\n";  // "  \n": a Markdown line break
    out += s;
  }
  return out;
}

void block_part(std::vector<std::string> &parts, const std::vector<int> &blk, const std::vector<Line> &lines,
                int cls, bool keep_furniture, const std::vector<std::string> *md, int level = 2,
                const std::vector<float> *col_right = nullptr) {
  if ((cls == kHeader || cls == kFooter) && !keep_furniture) return;
  // Styled Markdown per line when given (style_md.h); section headings keep plain text (a
  // uniformly bold heading line is not re-emphasised), and table cells always do.
  std::vector<std::u32string> texts;
  texts.reserve(blk.size());
  for (int i : blk) texts.push_back(py::utf32(md && cls != kSection ? (*md)[i] : lines[i].text));
  if (std::all_of(texts.begin(), texts.end(), [](const auto &t) { return whole_math(py::strip(t)); })) {
    // display equations
    std::u32string s;
    for (size_t k = 0; k < texts.size(); ++k) {
      const std::u32string_view t = py::strip(texts[k]);
      if (k) s += U'\n';
      s += U"$$";
      s += t.substr(1, t.size() - 2);
      s += U"$$";
    }
    parts.push_back(py::utf8(s));
    return;
  }
  if (cls == kSection) {
    parts.push_back(std::string(static_cast<size_t>(std::clamp(level, 1, 6)), '#') + " " + join_lines(texts));
  } else if (cls == kTable && blk.size() > 1) {
    std::vector<std::string> ct;
    for (int i : blk) ct.push_back(lines[i].text);
    parts.push_back(table_html(boxes_of(lines, blk), ct));
  } else if (cls == kList && !std::any_of(texts.begin(), texts.end(), [](const auto &t) { return item_start(t); })) {
    parts.push_back(join_wrapped(blk, lines, texts, col_right));  // a list without markers: its lines are its items
  } else if (cls == kList) {
    std::vector<std::vector<std::u32string>> items;
    for (const auto &t : texts) {
      if (items.empty() || item_start(t))
        items.push_back({t});
      else
        items.back().push_back(t);
    }
    std::string s;
    for (size_t k = 0; k < items.size(); ++k) {
      if (k) s += '\n';
      s += join_lines(items[k]);
    }
    parts.push_back(std::move(s));
  } else {
    parts.push_back(join_wrapped(blk, lines, texts, col_right));
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// order_post
// ---------------------------------------------------------------------------

// [N, 4] boxes (x0, y0, x1, y1) -> [N, kFeats] float32 features: 10 geometric (box / page size,
// centre, width, log height over the median line height, log aspect, median height / page
// height), 6 from the stripped text (log display length, digit share, list marker, trailing
// hyphen, sentence end, initial capital).
std::vector<float> line_features(const std::vector<Line> &lines, float W, float H) {
  const size_t n = lines.size();
  std::vector<float> f(n * kFeats, 0.0f);
  if (n == 0) return f;
  std::vector<float> w(n), h(n);
  for (size_t i = 0; i < n; ++i) {
    const Box &b = lines[i].box;
    w[i] = std::max(b[2] - b[0], 1e-3f);
    h[i] = std::max(b[3] - b[1], 1e-3f);
  }
  const float med_h = median_f32(h);
  // numpy: a float32 array op a Python float stays float32 (2 * W is exact in float32), except
  // the last column, np.full(n, med_h / H * 20.0), which is float64 until the final cast.
  const float W2 = 2.0f * W, H2 = 2.0f * H;
  const float scale = static_cast<float>(static_cast<double>(med_h) / static_cast<double>(H) * 20.0);
  for (size_t i = 0; i < n; ++i) {
    const Box &b = lines[i].box;
    float *g = &f[i * kFeats];
    g[0] = b[0] / W;
    g[1] = b[1] / H;
    g[2] = b[2] / W;
    g[3] = b[3] / H;
    g[4] = (b[0] + b[2]) / W2;
    g[5] = (b[1] + b[3]) / H2;
    g[6] = w[i] / W;
    // numpy's float32 log (SIMD) and logf differ by a few ulp at most
    g[7] = std::log(h[i] / med_h);
    g[8] = std::log(w[i] / h[i]) / 4.0f;
    g[9] = scale;
  }
  constexpr std::u32string_view kSentenceEnd = U".!?:;。！？：；．";
  for (size_t i = 0; i < n; ++i) {
    const std::u32string s = py::utf32(lines[i].text);
    const std::u32string_view t = py::strip(s);
    if (t.empty()) continue;
    float *x = &f[i * kFeats + 10];
    int wide = 0, digits = 0;
    for (char32_t c : t) {
      wide += py::is_wide(c) ? 2 : 1;
      digits += py::isdigit(c) ? 1 : 0;
    }
    // length in Latin-letter widths: a CJK character is about two wide, so a full CJK line
    // does not read as a short table cell
    x[0] = static_cast<float>(std::log1p(static_cast<double>(wide)) / 5.0);
    x[1] = static_cast<float>(static_cast<double>(digits) / static_cast<double>(t.size()));
    x[2] = py::contains(kBullets, t[0]) || (py::isdigit(py::rstrip(t.substr(0, 3), U".)")) && t.size() > 3);
    x[3] = t.back() == U'-';
    x[4] = py::contains(kSentenceEnd, t.back());
    x[5] = py::isupper(t[0]);
  }
  return f;
}

// Order from a pairwise logit matrix [n, n] (a[i, j] > 0: i before j).
//
// Start from the row-sum ranking, then local search with insertion moves: take each line out
// and put it back at the position that most increases the summed log-probability of the
// pairwise relations. Unlike adjacent swaps, an insertion can move a line far (e.g. a short
// last line of a column that the ranking put after the next column). O(n) per move.
std::vector<int> decode_order(const std::vector<float> &a, int n, int sweeps) {
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  if (n <= 1) return order;
  const size_t N = static_cast<size_t>(n);
  // lp = -np.logaddexp(0, -a) = log P(i before j), float32 as npy_logaddexpf computes it
  constexpr float kLn2 = 0.693147180559945309417232121458176568f;
  std::vector<float> lp(N * N);
  for (size_t i = 0; i < N * N; ++i) {
    const float x = 0.0f, y = -a[i];
    float r;
    if (x == y) {
      r = x + kLn2;
    } else {
      const float t = x - y;
      if (t > 0)
        r = x + std::log1p(std::exp(-t));
      else if (t <= 0)
        r = y + std::log1p(std::exp(t));
      else
        r = t;  // NaN
    }
    lp[i] = -r;
  }
  // np.argsort(-lp.sum(1) + lp.sum(0)): row sums pairwise, column sums row after row
  std::vector<float> col(N, 0.0f), score(N);
  for (size_t i = 0; i < N; ++i)
    for (size_t j = 0; j < N; ++j) col[j] += lp[i * N + j];
  for (size_t i = 0; i < N; ++i) score[i] = -(0.0f + pairwise_sum(&lp[i * N], n)) + col[i];
  order = argsort(score);

  std::vector<int> rest(N - 1);
  std::vector<float> cb(N), ca(N);
  std::vector<double> gains(N);
  for (int s = 0; s < sweeps; ++s) {
    bool improved = false;
    const std::vector<int> snapshot = order;
    for (int x : snapshot) {
      int cur = 0;
      for (int k = 0, m = 0; k < n; ++k) {
        if (order[k] == x)
          cur = k;
        else
          rest[m++] = order[k];
      }
      // gains[k]: x inserted at k is after rest[:k] (cumsum of lp[rest, x]) and before
      // rest[k:] (reverse cumsum of lp[x, rest]); float32 cumsums, added in float64.
      cb[0] = 0.0f;
      for (int k = 0; k < n - 1; ++k) cb[k + 1] = cb[k] + lp[static_cast<size_t>(rest[k]) * N + x];
      ca[n - 1] = 0.0f;
      float acc = 0.0f;
      for (int k = n - 2; k >= 0; --k) {
        acc += lp[static_cast<size_t>(x) * N + rest[k]];
        ca[k] = acc;
      }
      for (int k = 0; k < n; ++k) gains[k] = static_cast<double>(cb[k]) + static_cast<double>(ca[k]);
      const int k = argmax(gains.data(), n);
      if (gains[k] > gains[cur] + 1e-6) {
        std::copy(rest.begin(), rest.begin() + k, order.begin());
        order[k] = x;
        std::copy(rest.begin() + k, rest.end(), order.begin() + k + 1);
        improved = true;
      }
    }
    if (!improved) break;
  }
  return order;
}

// Rows top to bottom (centres within half a line height share a row), left to right.
std::vector<int> order_top_down(const std::vector<std::array<float, 4>> &boxes) {
  const size_t n = boxes.size();
  if (n == 0) return {};
  std::vector<float> hs(n);
  for (size_t i = 0; i < n; ++i) hs[i] = boxes[i][3] - boxes[i][1];
  const float unit = std::max(median_f32(hs) * 0.5f, 1e-3f);
  std::vector<double> row(n);
  for (size_t i = 0; i < n; ++i) row[i] = py_round((boxes[i][1] + boxes[i][3]) / 2.0f / unit);
  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
    return row[a] != row[b] ? row[a] < row[b] : boxes[a][0] < boxes[b][0];
  });
  return idx;
}

// Recursive XY-cut: split at the widest whitespace gap on either axis. A horizontal cut
// (between rows) puts the upper part first; a vertical cut (between columns) puts the left
// part first. Without a gap, fall back to top-down order.
std::vector<int> order_xycut(const std::vector<std::array<float, 4>> &boxes) {
  std::vector<int> ids(boxes.size()), out;
  std::iota(ids.begin(), ids.end(), 0);
  out.reserve(ids.size());
  xycut_rec(boxes, ids, out);
  return out;
}

BlockPlan plan_blocks(const Heads &h) {
  BlockPlan p;
  const int n = h.n;
  if (n <= 1) {
    if (n == 1) p.blocks = {{0}}, p.seq = {0};
    return p;
  }
  const size_t N = static_cast<size_t>(n);
  p.blocks = detail::cluster(h.same, n);
  const auto &blocks = p.blocks;
  // Mean order logit between blocks p < q, antisymmetric: G a G^T with G the block-membership
  // matrix scaled by 1 / block size. (numpy runs it through BLAS; the sums here go in index
  // order, which can differ from BLAS in the last bits of a float64.)
  const int m = static_cast<int>(blocks.size());
  std::vector<double> T(static_cast<size_t>(m) * N, 0.0);  // G a
  for (int k = 0; k < m; ++k) {
    const double g = 1.0 / static_cast<double>(blocks[k].size());
    double *t = &T[k * N];
    for (int i : blocks[k])
      for (size_t j = 0; j < N; ++j) t[j] += g * static_cast<double>(h.a[i * N + j]);
  }
  std::vector<float> ab(static_cast<size_t>(m) * m, 0.0f);
  for (int q1 = 0; q1 < m; ++q1) {
    for (int q2 = q1 + 1; q2 < m; ++q2) {
      const double g = 1.0 / static_cast<double>(blocks[q2].size());
      double v = 0.0;
      for (int j : blocks[q2]) v += T[q1 * N + j] * g;
      ab[q1 * m + q2] = static_cast<float>(v);
      ab[q2 * m + q1] = static_cast<float>(-v);
    }
  }
  p.seq = decode_order(ab, m);
  return p;
}

std::vector<int> order_lines(const Heads &h, const std::vector<Line> &lines, const BlockPlan &p) {
  if (h.n <= 1) {
    std::vector<int> o(std::max(h.n, 0));
    std::iota(o.begin(), o.end(), 0);
    return o;
  }
  std::vector<int> out;
  out.reserve(static_cast<size_t>(h.n));
  for (int k : p.seq) {
    const auto &b = p.blocks[k];
    const auto bx = boxes_of(lines, b);
    const auto local = !h.cls.empty() && is_grid(block_class(h, b)) ? order_top_down(bx) : order_xycut(bx);
    for (int i : local) out.push_back(b[i]);
  }
  return out;
}

// Reading order with the layout heads: blocks first, then lines inside blocks.
//
// Blocks come from average-linkage clustering of the same-block logits (independent of the
// order). Inside a block, lines go by XY-cut, or row by row in a table / form /
// table-of-contents block. Blocks go by the mean pairwise order logit between them.
std::vector<int> decode_blocks_order(const Heads &h, const std::vector<Line> &lines) {
  return order_lines(h, lines, plan_blocks(h));
}

// ---------------------------------------------------------------------------
// layout_post
// ---------------------------------------------------------------------------

// Runs of the reading order with a positive same-block logit between neighbours.
std::vector<std::vector<int>> split_blocks(const std::vector<int> &order, const Heads &h) {
  std::vector<std::vector<int>> blocks;
  const size_t N = static_cast<size_t>(h.n);
  for (int i : order) {
    if (!blocks.empty() && h.same[blocks.back().back() * N + i] > 0)
      blocks.back().push_back(i);
    else
      blocks.push_back({i});
  }
  return blocks;
}

// Markdown for one page: blocks split from the reading order and rendered by class.
//   Section-Header        "## " + joined text
//   Text, Caption, ...    one paragraph; a word split by a hyphen at a line end is joined
//   List-Group            one line per item (a new item starts at a bullet or number)
//   Table                 an HTML table assembled from the cell lines (rows by vertical
//                         centre, columns anchored on the fullest rows)
//   Page-Header / Footer  left out unless keep_furniture
// A block whose lines are all one formula ($...$) becomes display math, one $$...$$ per line.
std::string page_markdown(const std::vector<Line> &lines, const std::vector<int> &order, const Heads &h,
                          bool keep_furniture, const std::vector<std::string> *md,
                          const std::vector<uint8_t> *floats) {
  // Hyphenated words inside the page's lines (not at a line end), for join_lines.
  std::set<std::u32string> hyphenated;
  for (const Line &l : lines) {
    const std::u32string s = py::utf32(l.text);
    size_t i = 0;
    while (i < s.size()) {
      while (i < s.size() && py::isspace(s[i])) ++i;
      size_t j = i;
      while (j < s.size() && !py::isspace(s[j])) ++j;
      if (j < s.size()) {  // not the line's last token
        std::u32string w;
        for (size_t k = i; k < j; ++k)
          if (py::isalpha(s[k]) || s[k] == U'-') w += lc(s[k]);
        if (w.size() >= 5 && w.find(U'-') != std::u32string::npos && w.front() != U'-' && w.back() != U'-') hyphenated.insert(w);
      }
      i = j;
    }
  }
  t_hyphenated = &hyphenated;
  struct Reset {
    ~Reset() { t_hyphenated = nullptr; }
  } reset;
  // Blocks and their classes, then three repairs on neighbours in reading order:
  //  - a heading wrapped onto a second line that came out as a second Section-Header block (similar height,
  //    no more than a small line gap, overlapping horizontally) joins the first: one "## " heading;
  //  - a Section-Header block that continues a text line which does not end a sentence, with no paragraph gap
  //    before it, is part of that paragraph, not a heading in the middle of a sentence;
  //  - a text block whose first lines are wholly bold and whose rest is not (a run-in title over its body) is
  //    split after the bold lines, so the title is its own paragraph.
  auto height = [&](int i) { return std::max(lines[i].box[3] - lines[i].box[1], 1e-3f); };
  auto x_overlap = [&](int a, int b) {
    return std::min(lines[a].box[2], lines[b].box[2]) - std::max(lines[a].box[0], lines[b].box[0]) > 0;
  };
  auto ends_sentence = [&](int i) {
    const std::u32string s = py::utf32(lines[i].text);
    const std::u32string_view t = py::strip(s);
    return !t.empty() && std::u32string_view(U".!?:;。！？：；．\"\u201d)]").find(t.back()) != std::u32string_view::npos;
  };
  auto wholly_bold = [&](int i) {
    if (!md) return false;
    std::string_view s = (*md)[static_cast<size_t>(i)];
    while (!s.empty() && s.front() == ' ') s.remove_prefix(1);
    while (!s.empty() && s.back() == ' ') s.remove_suffix(1);
    return s.size() > 4 && s.substr(0, 2) == "**" && s.substr(s.size() - 2) == "**" &&
           s.find("**", 2) == s.size() - 2 - (s.substr(s.size() - 3) == "***" ? 1 : 0);
  };
  std::vector<std::vector<int>> blocks;
  std::vector<int> cls;
  // A block mixing body and float lines (the order model grouped a footnote with the paragraph above it) is
  // split where the lines change kind.
  std::vector<std::vector<int>> raw_blocks;
  for (auto &blk : split_blocks(order, h)) {
    if (!floats) {
      raw_blocks.push_back(std::move(blk));
      continue;
    }
    std::vector<int> cur;
    for (int i : blk) {
      if (!cur.empty() && (*floats)[static_cast<size_t>(i)] != (*floats)[static_cast<size_t>(cur.back())])
        raw_blocks.push_back(std::move(cur)), cur.clear();
      cur.push_back(i);
    }
    if (!cur.empty()) raw_blocks.push_back(std::move(cur));
  }
  for (auto &blk : raw_blocks) {
    const int c = block_class(h, blk);
    if (!blocks.empty()) {
      const int a = blocks.back().back(), b = blk.front();
      const float hmin = std::min(height(a), height(b)), hmax = std::max(height(a), height(b));
      const float gap = lines[b].box[1] - lines[a].box[3];
      const bool near = gap > -0.5f * hmin && gap < 0.6f * hmin && x_overlap(a, b);
      const int ca = cls.back();
      if (c == kSection && ca == kSection && near && hmax < 1.3f * hmin) {
        blocks.back().insert(blocks.back().end(), blk.begin(), blk.end());
        continue;
      }
      if (c == kSection && ca == 0 && near && gap < 0.4f * hmin && !ends_sentence(a)) {
        blocks.back().insert(blocks.back().end(), blk.begin(), blk.end());
        continue;
      }
    }
    if (c == 0 && md && blk.size() >= 2 && wholly_bold(blk.front())) {
      size_t k = 0;
      while (k < blk.size() && wholly_bold(blk[k])) ++k;
      if (k < blk.size()) {
        blocks.emplace_back(blk.begin(), blk.begin() + static_cast<long>(k)), cls.push_back(0);
        blocks.emplace_back(blk.begin() + static_cast<long>(k), blk.end()), cls.push_back(0);
        continue;
      }
    }
    blocks.push_back(std::move(blk)), cls.push_back(c);
  }
  // Float blocks: most of their lines are footnotes or captions (D-FINE regions).
  // Footnotes the layout model missed: a block in the bottom third of the text whose
  // first line starts with a note mark (a superscript digit, a dagger; '*' in smaller type).
  float text_y0 = 1e30f, text_y1 = -1e30f;
  std::vector<float> line_h;
  for (const Line &l : lines) {
    text_y0 = std::min(text_y0, l.box[1]), text_y1 = std::max(text_y1, l.box[3]);
    line_h.push_back(l.box[3] - l.box[1]);
  }
  float body_h = 0;
  if (!line_h.empty()) {
    std::nth_element(line_h.begin(), line_h.begin() + line_h.size() / 2, line_h.end());
    body_h = line_h[line_h.size() / 2];
  }
  auto marked_note = [&](const std::vector<int> &blk) {
    const Line &f = lines[blk.front()];
    if (f.box[1] < text_y1 - (text_y1 - text_y0) / 3) return false;
    const std::u32string t = py::utf32(f.text);
    const std::u32string_view v = py::strip(t);
    if (v.empty()) return false;
    // A superscript digit or a dagger is a note mark wherever it is; '*' only in type smaller than the body
    // (it is also a bullet). OCR'd lines' heights do not tell the type size apart well enough for the marks.
    static constexpr std::u32string_view kMarks = U"\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u2070\u2020\u2021";
    if (kMarks.find(v.front()) != std::u32string_view::npos) return true;
    return v.front() == U'*' && f.box[3] - f.box[1] <= 0.92f * body_h;
  };
  auto float_kind = [&](const std::vector<int> &blk) -> int {
    if (!floats) return kFlow;
    if (marked_note(blk)) return kFootnote;
    int fn = 0, cap = 0;
    for (int i : blk) fn += (*floats)[static_cast<size_t>(i)] == kFootnote, cap += (*floats)[static_cast<size_t>(i)] == kCaption;
    const int n = static_cast<int>(blk.size());
    return fn * 2 > n ? kFootnote : cap * 2 > n ? kCaption : kFlow;
  };
  // A paragraph broken by a column (or page band) break with something else read in between: a text block that
  // does not end a sentence, and a text block within the next three that starts in lower case at the top of the
  // next column, with only short
  // blocks (captions, pull quotes, furniture: at most 3 lines) between them. The continuation joins the paragraph;
  // what was between follows it (olmOCR: "...technical, *LEFT: Curious little minds...* military health ...").
  for (size_t k = 0; k < blocks.size(); ++k) {
    if (cls[k] != 0 || ends_sentence(blocks[k].back())) continue;
    for (size_t j = k + 1; j < blocks.size() && j <= k + 3; ++j) {
      const std::string &t = lines[blocks[j].front()].text;
      const size_t f = t.find_first_not_of(' ');
      // ...and only across a column break: the continuation starts in a column to the right of the paragraph's
      // last line and higher up the page (the top of the next column).
      const auto &lk = lines[blocks[k].back()].box, &lj = lines[blocks[j].front()].box;
      const bool next_column = lj[0] >= lk[2] - 0.05f * (lk[2] - lk[0]) && lj[1] < lk[1];
      if (cls[j] == 0 && j > k + 1 && next_column && f != std::string::npos && t[f] >= 'a' && t[f] <= 'z') {
        blocks[k].insert(blocks[k].end(), blocks[j].begin(), blocks[j].end());
        blocks.erase(blocks.begin() + static_cast<long>(j)), cls.erase(cls.begin() + static_cast<long>(j));
        break;
      }
      if (blocks[j].size() > 3 && float_kind(blocks[j]) == kFlow) break;
    }
  }
  // A short text block of one or two lines that does not end a sentence and stands out as a heading does (wholly
  // bold, or its letters clearly taller than the page's body text) is a heading the models left as text.
  {
    std::vector<float> hs;
    for (size_t k = 0; k < blocks.size(); ++k)
      if (cls[k] == 0)
        for (int i : blocks[k]) hs.push_back(height(i));
    float body = 0;
    if (hs.size() >= 8) {
      std::nth_element(hs.begin(), hs.begin() + hs.size() / 2, hs.end());
      body = hs[hs.size() / 2];
    }
    for (size_t k = 0; k < blocks.size(); ++k) {
      const auto &blk = blocks[k];
      if (cls[k] != 0 || blk.size() > 2 || ends_sentence(blk.back())) continue;
      std::string text;
      for (int i : blk) text += lines[i].text + " ";
      if (blk.size() == 1 && is_region_line(lines[blk[0]].text)) continue;  // a table / image / formula stands there
      int words = 0, letters = 0;
      bool in_word = false;
      for (const char ch : text) {
        const bool sp = ch == ' ';
        if (!sp && !in_word) ++words;
        in_word = !sp;
        letters += (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || static_cast<unsigned char>(ch) >= 0x80;
      }
      if (words > 12 || letters < 3 || text.front() == '-' || text.front() == '*' || text.front() == '|') continue;
      // Not the first line of a paragraph: the next block starts in lower case, or this one ends on a function word.
      if (k + 1 < blocks.size()) {
        const std::string &nx = lines[blocks[k + 1].front()].text;
        const size_t f = nx.find_first_not_of(' ');
        if (f != std::string::npos && nx[f] >= 'a' && nx[f] <= 'z') continue;
      }
      {
        std::string_view t(text);
        while (!t.empty() && t.back() == ' ') t.remove_suffix(1);
        std::string last(t.substr(t.find_last_of(' ') == std::string_view::npos ? 0 : t.find_last_of(' ') + 1));
        for (char &ch : last) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        static constexpr std::string_view kJoin[] = {"a", "an", "the", "and", "or", "of", "in", "on", "to", "for",
                                                     "with", "by", "at", "from", "as", "is", "are", "was", "that"};
        if (std::ranges::find(kJoin, std::string_view(last)) != std::end(kJoin)) continue;
      }
      bool bold = md != nullptr, tall = body > 0;
      for (int i : blk) bold &= wholly_bold(i), tall &= height(i) >= 1.35f * body;
      // ALL CAPS: every cased letter upper case, at least 4 of them (a heading convention; "FIND US").
      int upper = 0, lower = 0;
      for (const char ch : text) upper += ch >= 'A' && ch <= 'Z', lower += ch >= 'a' && ch <= 'z';
      const bool caps = upper >= 4 && lower == 0 && blk.size() == 1;
      if (bold || tall || caps) cls[k] = kSection;
    }
  }
  size_t first_note = std::string::npos;
  // Footnotes go to the end of the page, in their order: wherever the order model put them (the foot of a
  // column), they would sit between a paragraph and its continuation.
  if (floats) {
    std::vector<std::vector<int>> body, notes;
    std::vector<int> body_cls, notes_cls;
    for (size_t k = 0; k < blocks.size(); ++k) {
      const bool note = float_kind(blocks[k]) == kFootnote;
      (note ? notes : body).push_back(std::move(blocks[k]));
      (note ? notes_cls : body_cls).push_back(cls[k]);
    }
    first_note = notes.empty() ? std::string::npos : body.size();
    body.insert(body.end(), std::make_move_iterator(notes.begin()), std::make_move_iterator(notes.end()));
    body_cls.insert(body_cls.end(), notes_cls.begin(), notes_cls.end());
    blocks = std::move(body), cls = std::move(body_cls);
  }
  std::vector<std::string> parts;
  // Heading levels. Tiers of heading size (median line height, within 12%), largest first; the largest tier is
  // the title ("#") only when it stands out (>= 1.25x the next tier) with at most two headings, otherwise the
  // tiers start at "##". Numbered headings take their level from the numbering ("2." ##, "2.1" ###, ...).
  std::vector<int> level(blocks.size(), 2);
  {
    auto block_h = [&](const std::vector<int> &blk) {
      std::vector<float> hs;
      for (int i : blk) hs.push_back(height(i));
      std::nth_element(hs.begin(), hs.begin() + hs.size() / 2, hs.end());
      return hs[hs.size() / 2];
    };
    auto numbering_depth = [&](const std::vector<int> &blk) {
      const std::string &t = lines[blk.front()].text;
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
    for (size_t k = 0; k < blocks.size(); ++k)
      if (cls[k] == kSection) heads.push_back({block_h(blocks[k]), k});
    std::sort(heads.begin(), heads.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    std::vector<std::vector<size_t>> tiers;
    float tier_h = 0;
    for (const auto &[hh, k] : heads) {
      if (tiers.empty() || hh < 0.88f * tier_h) tiers.emplace_back(), tier_h = hh;
      tiers.back().push_back(k);
    }
    int base = 2;
    if (tiers.size() >= 2 && tiers[0].size() <= 2) {
      const float h0 = block_h(blocks[tiers[0].front()]), h1 = block_h(blocks[tiers[1].front()]);
      if (h0 >= 1.25f * h1) base = 1;
    }
    for (size_t t = 0; t < tiers.size(); ++t)
      for (size_t k : tiers[t]) level[k] = std::min(base + static_cast<int>(t), 4);
    for (size_t k = 0; k < blocks.size(); ++k)
      if (cls[k] == kSection)
        if (const int d = numbering_depth(blocks[k])) level[k] = std::min(1 + d, 5);
  }
  // Tables of contents (OrderNet's contents class, or blocks that read like one: the layout model has none, and
  // numbered entries "9.9 ..." often come out as list blocks): one line per entry instead of one paragraph. On such a
  // page, a page number that stands alone (often taken for page furniture) joins the contents row or heading it is
  // level with.
  auto add_runs = [&](std::vector<hp::core::markdown::TocRun> &runs, const std::vector<int> &blk) {
    for (int i : blk)
      runs.push_back({lines[i].box[0], lines[i].box[1], lines[i].box[2], lines[i].box[3],
                      md ? (*md)[static_cast<size_t>(i)] : lines[i].text});
  };
  std::vector<uint8_t> toc(blocks.size(), 0), absorbed(blocks.size(), 0);
  std::vector<std::vector<int>> extra(blocks.size());
  for (size_t k = 0; k < blocks.size(); ++k) {
    if (cls[k] == kToc) {
      toc[k] = 1;
      continue;
    }
    if (cls[k] == kSection || cls[k] == kHeader || cls[k] == kFooter || cls[k] == kTable || blocks[k].size() < 3) continue;
    std::vector<hp::core::markdown::TocRun> runs;
    add_runs(runs, blocks[k]);
    toc[k] = !hp::core::markdown::toc_markdown(runs, true).empty();
  }
  if (std::find(toc.begin(), toc.end(), 1) != toc.end()) {
    auto stripped = [&](int i) {
      std::string_view s = lines[i].text;
      while (!s.empty() && s.front() == ' ') s.remove_prefix(1);
      while (!s.empty() && s.back() == ' ') s.remove_suffix(1);
      return s;
    };
    // More contents on the same page: blocks of entries without leaders (bold chapter rows the order model split
    // off from their sections).
    for (size_t k = 0; k < blocks.size(); ++k) {
      if (toc[k] || cls[k] == kSection || cls[k] == kHeader || cls[k] == kFooter || cls[k] == kTable ||
          blocks[k].size() < 2)
        continue;
      std::vector<hp::core::markdown::TocRun> runs;
      add_runs(runs, blocks[k]);
      toc[k] = !hp::core::markdown::toc_markdown(runs, true, false).empty();
    }
    auto level_with = [&](int i, int p) {  // line p stands to the right of line i, on the same row
      const float ov = std::min(lines[i].box[3], lines[p].box[3]) - std::max(lines[i].box[1], lines[p].box[1]);
      return lines[i].box[2] <= lines[p].box[0] && ov >= 0.5f * std::min(height(i), height(p));
    };
    // A heading's page number that the order model put in a contents block (alone on its row there).
    for (size_t k = 0; k < blocks.size(); ++k) {
      if (cls[k] != kSection) continue;
      for (size_t j = 0; j < blocks.size(); ++j) {
        if (!toc[j]) continue;
        auto &blk = blocks[j];
        for (size_t q = 0; q < blk.size(); ++q) {
          const int p = blk[q];
          if (!hp::core::markdown::is_page_number(stripped(p))) continue;
          if (!std::any_of(blocks[k].begin(), blocks[k].end(), [&](int i) { return level_with(i, p); })) continue;
          const bool alone = std::none_of(blk.begin(), blk.end(), [&](int i) {
            const float ov = std::min(lines[i].box[3], lines[p].box[3]) - std::max(lines[i].box[1], lines[p].box[1]);
            return i != p && ov >= 0.5f * std::min(height(i), height(p));
          });
          if (!alone) continue;
          extra[k].push_back(p);
          blk.erase(blk.begin() + static_cast<long>(q));
          break;
        }
      }
    }
    for (size_t j = 0; j < blocks.size(); ++j) {
      if (toc[j] || cls[j] == kSection || blocks[j].size() != 1) continue;
      const int p = blocks[j][0];
      if (!hp::core::markdown::is_page_number(stripped(p))) continue;
      for (size_t k = 0; k < blocks.size() && !absorbed[j]; ++k) {
        if (k == j || !(toc[k] || cls[k] == kSection)) continue;
        for (int i : blocks[k]) {
          const float ov = std::min(lines[i].box[3], lines[p].box[3]) - std::max(lines[i].box[1], lines[p].box[1]);
          if (lines[i].box[2] <= lines[p].box[0] && ov >= 0.5f * std::min(height(i), height(p))) {
            extra[k].push_back(p);
            absorbed[j] = 1;
            break;
          }
        }
      }
    }
    // A heading on a contents page that ends in a page number is a (bold) contents entry, not a heading of the
    // document: "3 Finite Markov Decision Processes 47". The page's title ("Contents") stays a heading.
    for (size_t k = 0; k < blocks.size(); ++k) {
      if (cls[k] != kSection || toc[k]) continue;
      std::vector<hp::core::markdown::TocRun> runs;
      add_runs(runs, blocks[k]);
      add_runs(runs, extra[k]);
      std::string row = hp::core::markdown::toc_markdown(runs, false);
      while (!row.empty() && (row.back() == '*' || row.back() == ' ')) row.pop_back();
      const size_t sp = row.find_last_of(' ');
      if (row.find('\n') == std::string::npos && sp != std::string::npos &&
          hp::core::markdown::is_page_number(std::string_view(row).substr(sp + 1)))
        toc[k] = 1;
    }
  }
  // The right edge of the text column each line sits in, for telling the author's line breaks from wrapping
  // (join_wrapped): where the wrapped lines of paragraphs (blocks of 3+ lines, last lines left out) that share the
  // line's horizontal span end, the edge most of them share (a full-width abstract over a column is outvoted);
  // never past text beside the line (the next column). Lines with no such paragraphs: -inf (own block only).
  std::vector<std::pair<float, float>> wrapped_spans;  // (x0, x1)
  for (size_t k = 0; k < blocks.size(); ++k)
    if ((cls[k] == 0 || cls[k] == kList) && blocks[k].size() >= 3)
      for (size_t q = 0; q + 1 < blocks[k].size(); ++q)
        wrapped_spans.push_back({lines[blocks[k][q]].box[0], lines[blocks[k][q]].box[2]});
  auto column_rights = [&](size_t k) {
    std::vector<float> out(blocks[k].size(), -1e30f);
    std::vector<float> ends;
    for (size_t q = 0; q < blocks[k].size(); ++q) {
      const Box &a = lines[blocks[k][q]].box;
      const float tol = 2.0f * height(blocks[k][q]);
      ends.clear();
      for (const auto &[x0, x1] : wrapped_spans)
        if (std::min(x1, a[2]) - std::max(x0, a[0]) >= 0.5f * (a[2] - a[0])) ends.push_back(x1);
      if (ends.empty()) continue;
      std::sort(ends.begin(), ends.end());
      size_t best_n = 0, j = 0;
      float best = -1e30f;
      for (size_t i = 0; i < ends.size(); ++i) {  // the window of `tol` holding the most line ends
        while (ends[i] - ends[j] > tol) ++j;
        if (i - j + 1 >= best_n) best_n = i - j + 1, best = ends[i];
      }
      float bound = 1e30f;
      for (const Line &l : lines)
        if (l.box[0] > a[2] && std::min(a[3], l.box[3]) - std::max(a[1], l.box[1]) > 0) bound = std::min(bound, l.box[0]);
      out[q] = std::min(best, bound - 0.5f * height(blocks[k][q]));
    }
    return out;
  };
  for (size_t k = 0; k < blocks.size(); ++k) {
    if (k == first_note) parts.push_back("<!-- footnotes -->");  // doc_assembly.h: the page's body ends here
    if (absorbed[k]) continue;
    if (toc[k]) {
      // This contents block and the ones right after it (one entry wraps across OrderNet's block break), with the
      // page numbers that stood alone.
      std::vector<hp::core::markdown::TocRun> runs;
      size_t j = k;
      for (; j < blocks.size() && (toc[j] || absorbed[j]) && j != first_note; ++j)
        if (toc[j]) {
          add_runs(runs, blocks[j]);
          add_runs(runs, extra[j]);
        }
      parts.push_back(hp::core::markdown::toc_markdown(runs, false));
      k = j - 1;
      continue;
    }
    if (!extra[k].empty()) {  // a heading on a contents page with its page number
      std::vector<int> blk = blocks[k];
      blk.insert(blk.end(), extra[k].begin(), extra[k].end());
      block_part(parts, blk, lines, cls[k], keep_furniture, md, level[k]);
      continue;
    }
    if ((cls[k] == 0 || cls[k] == kList) && blocks[k].size() >= 2) {
      const std::vector<float> cr = column_rights(k);
      block_part(parts, blocks[k], lines, cls[k], keep_furniture, md, level[k], &cr);
    } else {
      block_part(parts, blocks[k], lines, cls[k], keep_furniture, md, level[k]);
    }
  }
  std::string out;
  for (const auto &p : parts) {
    if (p.empty()) continue;
    if (!out.empty()) out += "\n\n";
    out += p;
  }
  return out;
}

}  // namespace hp::on
