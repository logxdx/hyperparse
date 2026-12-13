// Host side of ocr_style.h: spaces the recogniser missed, word boxes, the word measures and (from them) styles.
#include "ocr_style.h"
#include <format>
#include "core/common/log/logger.h"

#include "text_layer.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

namespace hp {
namespace {

bool word_char(std::string_view s) {
  if (s.empty()) return false;
  const unsigned char c = static_cast<unsigned char>(s[0]);
  if (c < 0x80) return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
  return c < 0xE0;  // Latin, Greek, Cyrillic letters (U+0080..U+07FF); not CJK and other unspaced scripts
}

bool spaced_script(const std::string &t) {
  for (const char ch : t)
    if (static_cast<unsigned char>(ch) >= 0xE0) return false;
  return true;
}

float median(std::vector<float> v) {
  if (v.empty()) return 0;
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  return v[v.size() / 2];
}

// Blank column runs inside the line's ink (ink on both sides): start, length.
std::vector<std::pair<int, int>> blank_runs(const uint8_t *c, int n) {
  std::vector<std::pair<int, int>> r;
  int first = 0, last = n - 1;
  while (first < n && c[first] == 0) ++first;
  while (last >= 0 && c[last] == 0) --last;
  for (int u = first; u <= last;) {
    if (c[u]) {
      ++u;
      continue;
    }
    int v = u;
    while (v <= last && c[v] == 0) ++v;
    r.emplace_back(u, v - u);
    u = v;
  }
  return r;
}

// The longest run with its middle in [a, b] (columns); its index or -1.
int longest_in(const std::vector<std::pair<int, int>> &runs, float a, float b) {
  int best = -1;
  for (size_t i = 0; i < runs.size(); ++i) {
    const float mid = runs[i].first + 0.5f * runs[i].second;
    if (mid >= a && mid <= b && (best < 0 || runs[i].second > runs[best].second)) best = static_cast<int>(i);
  }
  return best;
}

void json_str(FILE *f, std::string_view s) {
  std::fputc('"', f);
  for (const char ch : s) {
    if (ch == '"' || ch == '\\') std::fputc('\\', f), std::fputc(ch, f);
    else if (static_cast<unsigned char>(ch) < 0x20) std::fprintf(f, "\\u%04x", ch);
    else std::fputc(ch, f);
  }
  std::fputc('"', f);
}

float env_f(const char *name, float def) {
  const char *v = std::getenv(name);
  return v ? std::strtof(v, nullptr) : def;
}

}  // namespace

void style_ocr_lines(InkProbe &probe, const hp::core::GpuImage &page, std::vector<OcrStyleLine> &lines,
                     cudaStream_t stream) {
  static const float space_k = env_f("HP_SPACE_K", 0.75f);
  static const bool style_on = env_f("HP_OCR_WORD_STYLE", 1.f) > 0;
  static FILE *dump = [] {
    const char *p = std::getenv("HP_DEBUG_STYLE");
    return p ? std::fopen(p, "a") : nullptr;
  }();
  std::vector<OcrStyleLine *> use;
  std::vector<WordBox> boxes;
  for (auto &l : lines)
    if (l.pos.size() >= 2 && spaced_script(l.text) && l.box.x1 - l.box.x0 > l.box.y1 - l.box.y0)
      use.push_back(&l), boxes.push_back(l.box);
  if (use.empty()) return;
  std::vector<int> off;
  const std::vector<uint8_t> cols = probe.columns(page, boxes, off, stream);

  std::vector<WordBox> words;
  struct WordRef {
    OcrStyleLine *line;
    uint32_t b, e;
  };
  std::vector<WordRef> refs;
  for (size_t k = 0; k < use.size(); ++k) {
    OcrStyleLine &l = *use[k];
    const uint8_t *c = cols.data() + off[k];
    const int n = off[k + 1] - off[k];
    const float h = static_cast<float>(l.box.y1 - l.box.y0);
    const auto runs = blank_runs(c, n);
    auto piece = [&](size_t j) {
      const uint32_t e = j + 1 < l.pos.size() ? l.pos[j + 1].byte : static_cast<uint32_t>(l.text.size());
      return std::string_view(l.text).substr(l.pos[j].byte, e - l.pos[j].byte);
    };
    auto px = [&](size_t j) { return l.pos[j].x * static_cast<float>(n); };
    auto run_between = [&](size_t a, size_t b) {
      const int i = longest_in(runs, px(a), px(b));
      return i < 0 ? 0 : runs[i].second;
    };
    // Gaps the model spaced, and gaps between letters it did not.
    std::vector<float> spaced, letters;
    for (size_t j = 1; j < l.pos.size(); ++j) {
      if (piece(j) == " " && j + 1 < l.pos.size() && piece(j - 1) != " ")
        spaced.push_back(static_cast<float>(run_between(j - 1, j + 1)));
      else if (word_char(piece(j - 1)) && word_char(piece(j)))
        letters.push_back(static_cast<float>(run_between(j - 1, j)));
    }
    static const bool dbg = std::getenv("HP_DEBUG_SPACE") != nullptr;
    if (dbg) {
      std::string pos, rs;
      for (size_t j = 0; j < l.pos.size(); ++j) pos += std::format(" {}@{:.0f}", piece(j), px(j));
      for (const auto &r : runs) rs += std::format(" {}+{}", r.first, r.second);
      HP_LOG_DEBUG("ocr", "space trace", "h", static_cast<int>(h), "n", n, "text", l.text, "pos", pos, "runs", rs,
                   "median_space", median(spaced), "median_letter", median(letters));
    }
    // 1. Missed spaces. The CTC step of a character is only near it (half a letter off is common), so a gap is
    // not matched to the two letters around it but counted: every space-wide blank run takes the nearest space the
    // model emitted, and a run left with none gets one, between the two letters nearest to its middle.
    if (space_k > 0 && spaced.size() >= 2 && letters.size() >= 4) {
      const float ms = median(spaced), ml = median(letters);
      const float thr = std::max({space_k * ms, ml + 3.f, 0.15f * h});
      if (ms >= thr) {
        std::vector<int> big;
        for (size_t i = 0; i < runs.size(); ++i)
          if (static_cast<float>(runs[i].second) >= thr) big.push_back(static_cast<int>(i));
        std::vector<size_t> sp;
        for (size_t j = 0; j < l.pos.size(); ++j)
          if (piece(j) == " ") sp.push_back(j);
        auto mid = [&](int i) { return runs[i].first + 0.5f * runs[i].second; };
        struct Pair {
          float d;
          size_t r, s;
        };
        std::vector<Pair> pairs;
        for (size_t r = 0; r < big.size(); ++r)
          for (size_t k = 0; k < sp.size(); ++k)
            if (const float d = std::abs(mid(big[r]) - px(sp[k])); d <= 0.8f * h) pairs.push_back({d, r, k});
        std::ranges::sort(pairs, {}, &Pair::d);
        std::vector<char> run_used(big.size(), 0), sp_used(sp.size(), 0);
        std::vector<float> shift;  // where the model puts a space against the gap's middle (CTC steps run early)
        for (const Pair &q : pairs)
          if (!run_used[q.r] && !sp_used[q.s]) {
            run_used[q.r] = sp_used[q.s] = 1;
            shift.push_back(px(sp[q.s]) - mid(big[q.r]));
          }
        const float off = median(shift);
        std::vector<char> insert(l.pos.size(), 0);
        for (size_t r = 0; r < big.size(); ++r) {
          if (run_used[r]) continue;
          // The nearest pair of neighbours of any kind: a gap before a full stop or colon is not between words.
          size_t best = 0;
          float bd = 0.5f * h;
          for (size_t j = 1; j < l.pos.size(); ++j) {
            const float d = std::abs(mid(big[r]) + off - 0.5f * (px(j - 1) + px(j)));
            if (d < bd) bd = d, best = j;
          }
          if (!best || !word_char(piece(best - 1)) || !word_char(piece(best))) continue;
          // Not inside a number, and no one-letter piece: a wide gap after an initial or before a final letter
          // is more often a broken or misplaced letter than a missed space.
          auto digit = [&](size_t j) { return piece(j).size() == 1 && piece(j)[0] >= '0' && piece(j)[0] <= '9'; };
          if (digit(best - 1) && digit(best)) continue;
          auto letter_run = [&](size_t j, int dir) {
            int k = 0;
            for (long i = static_cast<long>(j); i >= 0 && i < static_cast<long>(l.pos.size()) && word_char(piece(i)) && !insert[i];
                 i += dir)
              ++k;
            return k;
          };
          if (letter_run(best - 1, -1) < 2 || letter_run(best, +1) < 2) continue;
          insert[best] = 1;
        }
        std::string t;
        std::vector<CharX> pos;
        for (size_t j = 0; j < l.pos.size(); ++j) {
          if (insert[j]) {
            pos.push_back({static_cast<uint32_t>(t.size()), 0.5f * (l.pos[j - 1].x + l.pos[j].x)});
            t += ' ';
          }
          pos.push_back({static_cast<uint32_t>(t.size()), l.pos[j].x});
          t += piece(j);
        }
        l.text = std::move(t);
        l.pos = std::move(pos);
      }
    }
    // 2. Word boxes: each word between the widest blank runs that separate it from its neighbours.
    size_t j = 0;
    while (j < l.pos.size()) {
      while (j < l.pos.size() && piece(j) == " ") ++j;
      if (j == l.pos.size()) break;
      size_t e = j;
      while (e + 1 < l.pos.size() && piece(e + 1) != " ") ++e;
      // The gap to a neighbouring word is looked for between the two words' nearest letters (not the space's own
      // step, which may sit on either side of the gap's middle), so both words see the same gap.
      size_t pj = j, ne = e + 1;
      while (pj > 0 && piece(pj - 1) == " ") --pj;
      while (ne < l.pos.size() && piece(ne) == " ") ++ne;
      const float lo = pj ? px(pj - 1) : 0.f, hi = ne < l.pos.size() ? px(ne) : static_cast<float>(n);
      const int a = j ? longest_in(runs, lo, px(j)) : -1, b = ne < l.pos.size() ? longest_in(runs, px(e), hi) : -1;
      int x0 = a >= 0 ? runs[a].first + runs[a].second : static_cast<int>(lo);
      int x1 = b >= 0 ? runs[b].first : static_cast<int>(hi);
      if (!j) while (x0 < n && c[x0] == 0) ++x0;
      if (e + 1 == l.pos.size()) while (x1 > x0 && c[x1 - 1] == 0) --x1;
      if (x1 - x0 >= 2) {
        words.push_back({l.box.x0 + x0, l.box.y0, l.box.x0 + x1, l.box.y1});
        const uint32_t end = e + 1 < l.pos.size() ? l.pos[e + 1].byte : static_cast<uint32_t>(l.text.size());
        refs.push_back({&l, l.pos[j].byte, end});
      }
      j = e + 1;
    }
  }
  // 2b. Line numbers in the gutter between two columns (patents: 5, 10, 15 ... down the middle) that det read as
  // part of a line next to them ("60 consisting of", "elastomer is 65"): a multiple of 5 as a line's first or last
  // word, a wide gap from the rest of the line (or alone on its line), stacked with at least two others and rising
  // down the page.
  {
    struct Num {
      size_t r;
      int v;
      float cx, cy;
    };
    std::vector<Num> nums;
    for (size_t r = 0; r < refs.size(); ++r) {
      const std::string_view t = std::string_view(refs[r].line->text).substr(refs[r].b, refs[r].e - refs[r].b);
      if (t.empty() || t.size() > 3 || !std::all_of(t.begin(), t.end(), [](char c) { return c >= '0' && c <= '9'; }))
        continue;
      const int v = std::stoi(std::string(t));
      if (v == 0 || v % 5) continue;
      const float h = static_cast<float>(words[r].y1 - words[r].y0);
      const bool starts = r == 0 || refs[r - 1].line != refs[r].line;
      const bool ends = r + 1 == refs.size() || refs[r + 1].line != refs[r].line;
      const bool first = starts && !ends && words[r + 1].x0 - words[r].x1 >= 0.5f * h;
      const bool last = ends && !starts && words[r].x0 - words[r - 1].x1 >= 0.5f * h;
      if (first || last || (starts && ends))  // a number alone on its line too (it goes with its stack)
        nums.push_back({r, v, 0.5f * (words[r].x0 + words[r].x1), 0.5f * (words[r].y0 + words[r].y1)});
    }
    std::vector<char> drop(refs.size(), 0);
    for (const Num &a : nums) {
      const float h = static_cast<float>(words[a.r].y1 - words[a.r].y0);
      std::vector<const Num *> col;
      for (const Num &b : nums)
        if (std::abs(b.cx - a.cx) <= 1.5f * h) col.push_back(&b);
      if (col.size() < 3) continue;
      std::ranges::sort(col, {}, &Num::cy);
      bool rising = true;
      for (size_t k = 1; k < col.size(); ++k) rising &= col[k]->v > col[k - 1]->v;
      if (rising) drop[a.r] = 1;
    }
    if (std::ranges::find(drop, 1) != drop.end()) {
      std::vector<WordBox> kw;
      std::vector<WordRef> kr;
      for (size_t r = 0; r < refs.size(); ++r) {
        if (!drop[r]) {
          kw.push_back(words[r]), kr.push_back(refs[r]);
          continue;
        }
        OcrStyleLine &l = *refs[r].line;
        uint32_t b = refs[r].b, e = refs[r].e;
        if (r == 0 || refs[r - 1].line != refs[r].line) {  // first word: it and the spaces after it
          while (e < l.text.size() && l.text[e] == ' ') ++e;
          for (size_t q = r + 1; q < refs.size() && refs[q].line == refs[r].line; ++q) refs[q].b -= e - b, refs[q].e -= e - b;
        } else {  // last word: the spaces before it and it
          while (b > 0 && l.text[b - 1] == ' ') --b;
        }
        l.text.erase(b, e - b);
        l.pos.clear();
      }
      words = std::move(kw);
      refs = std::move(kr);
    }
  }
  const std::vector<WordInk> ink = probe.measure(page, words, stream);
  if (dump) {
    for (size_t i = 0; i < refs.size(); ++i) {
      const OcrStyleLine &l = *refs[i].line;
      std::fprintf(dump, "{\"w\":");
      json_str(dump, std::string_view(l.text).substr(refs[i].b, refs[i].e - refs[i].b));
      std::fprintf(dump, ",\"line\":");
      json_str(dump, l.text);
      std::fprintf(dump, ",\"lx\":%d,\"ly\":%d,\"h\":%d,\"x0\":%d,\"x1\":%d,\"stem\":%.3f,\"lean\":%.4f,\"rule\":%.3f,"
                         "\"ink\":%.4f,\"con\":%.0f}\n",
                   l.box.x0, l.box.y0, l.box.y1 - l.box.y0, words[i].x0, words[i].x1, ink[i].stem, ink[i].lean,
                   ink[i].rule, ink[i].ink, ink[i].contrast);
    }
    std::fflush(dump);
  }
  // 3. Styles. Thresholds from 50k words of 180 OCR'd ParseBench-1 docs against their style rules (plain words:
  // in no style rule; some of them are styled, so the plain rates below are upper bounds):
  //   underline  rule >= 0.95, ink < 0.45           63% of underlined words, 2.9% of plain (forms, tables)
  //   italic     lean >= 0.15                       45% of italic words, 3.5% of plain
  //              line median lean >= 0.12           (a whole italic line)
  //   bold       stem >= 1.35 x the page's median   25% of bold words, 3% of plain
  //              at the same height (+-15%)
  //              line median >= 1.25 x              (a whole bold line: headings)
  // Words under 3 characters only take a style from styled words on both sides (one letter's crossbar fills a
  // row; a short word leans as it likes).
  if (!style_on) return;
  const size_t nw = refs.size();
  std::vector<float> rel(nw, 0);
  for (size_t i = 0; i < nw; ++i) {
    std::vector<float> same;
    const float h = static_cast<float>(words[i].y1 - words[i].y0);
    for (size_t k = 0; k < nw; ++k)
      if (ink[k].contrast > 0 && refs[k].e - refs[k].b >= 3 &&
          std::abs(static_cast<float>(words[k].y1 - words[k].y0) - h) <= 0.15f * h)
        same.push_back(ink[k].stem);
    if (same.size() >= 10) rel[i] = ink[i].stem / std::max(median(same), 1e-3f);
  }
  // A page whose words mostly lean (a slanted drawing font, a page set in italic) has italic for its body text:
  // that is its typeface, not emphasis (Omni plan sheets came out with italic markers through their notes).
  size_t long_words = 0, leaning = 0;
  for (size_t k = 0; k < nw; ++k)
    if (refs[k].e - refs[k].b >= 3 && ink[k].contrast > 0) ++long_words, leaning += ink[k].lean >= 0.15f;
  const bool italic_body = long_words >= 20 && leaning > 0.35 * static_cast<double>(long_words);
  size_t i = 0;
  while (i < nw) {
    size_t e = i;
    while (e < nw && refs[e].line == refs[i].line) ++e;  // words [i, e) of one line
    std::vector<float> lr, ll;
    for (size_t k = i; k < e; ++k)
      if (refs[k].e - refs[k].b >= 3) lr.push_back(rel[k]), ll.push_back(ink[k].lean);
    const bool line_bold = lr.size() >= 1 && median(lr) >= 1.25f && *std::min_element(lr.begin(), lr.end()) > 0;
    const bool line_italic = !italic_body && ll.size() >= 2 && median(ll) >= 0.12f;
    std::vector<uint16_t> st(e - i, 0);
    for (size_t k = i; k < e; ++k) {
      if (refs[k].e - refs[k].b < 3 || ink[k].contrast <= 0) continue;
      uint16_t s = 0;
      if (ink[k].rule >= 0.95f && ink[k].ink < 0.45f) s |= kStyleUnderline;
      if (line_italic || (!italic_body && ink[k].lean >= 0.15f)) s |= kStyleItalic;
      if (line_bold || rel[k] >= 1.35f) s |= kStyleBold;
      st[k - i] = s;
    }
    for (size_t k = i + 1; k + 1 < e; ++k)
      if (refs[k].e - refs[k].b < 3) st[k - i] = st[k - i - 1] & st[k - i + 1];
    // One run per stretch of words with the same style, spaces between them included.
    OcrStyleLine &l = *refs[i].line;
    for (size_t k = i; k < e;) {
      size_t m = k;
      while (m + 1 < e && st[m + 1 - i] == st[k - i]) ++m;
      if (st[k - i]) l.styles.push_back({refs[k].b, refs[m].e, st[k - i]});
      k = m + 1;
    }
    i = e;
  }
}

}  // namespace hp
