#include "style_md.h"

#include <algorithm>
#include <string_view>
#include <utility>

#include "text_layer.h"

namespace hp {
namespace {

bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\n'; }

std::string_view trim(std::string_view s) {
  while (!s.empty() && is_ws(s.front())) s.remove_prefix(1);
  while (!s.empty() && is_ws(s.back())) s.remove_suffix(1);
  return s;
}

std::string apply_style(std::string inner, uint16_t s) {
  if (s & kStyleMono) {
    size_t longest = 0, run = 0;
    for (char c : inner) longest = std::max(longest, run = c == '`' ? run + 1 : 0);
    if (longest == 0) {
      inner = "`" + inner + "`";
    } else {
      const std::string fence(longest + 1, '`');
      inner = fence + " " + inner + " " + fence;
    }
  } else if (!(s & (kStyleSup | kStyleSub))) {  // a script gets its tag alone
    const bool b = s & kStyleBold, i = s & kStyleItalic;
    if (b && i) inner = "***" + inner + "***";
    else if (b) inner = "**" + inner + "**";
    else if (i) inner = "*" + inner + "*";
  }
  if (s & kStyleSup) inner = "<sup>" + inner + "</sup>";
  else if (s & kStyleSub) inner = "<sub>" + inner + "</sub>";
  if (s & kStyleUnderline) inner = "<u>" + inner + "</u>";
  if (s & kStyleMark) inner = "<mark>" + inner + "</mark>";
  if (s & kStyleStrike) inner = "~~" + inner + "~~";
  return inner;
}

struct Piece {
  size_t b, e;    // byte range in the line's text, trimmed
  uint16_t style;  // StyleBit set; 0 = plain (also for math: never wrapped)
  bool math = false;
};

// A literal dollar sign in text ("costs $2.00") is "\$": Markdown math renderers pair any two "$" into a
// formula. An already escaped one stays as it is.
std::string escape_dollars(std::string_view s) {
  std::string o;
  o.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '$' && (i == 0 || s[i - 1] != '\\')) o += '\\';
    o += s[i];
  }
  return o;
}

}  // namespace

std::string styled_markdown(const PageLine &line) {
  const std::string &t = line.text;
  if (line.styles.empty()) return escape_dollars(t);
  std::vector<StyleRun> runs = line.styles;
  std::sort(runs.begin(), runs.end(), [](const StyleRun &a, const StyleRun &b) { return a.b < b.b; });
  // The line as pieces: styled runs and the plain text between them, each trimmed, empties dropped.
  std::vector<Piece> pieces;
  auto add = [&](size_t b, size_t e, uint16_t s) {
    b = std::min(b, t.size()), e = std::min(e, t.size());
    while (b < e && is_ws(t[b])) ++b;
    while (e > b && is_ws(t[e - 1])) --e;
    if (b < e) pieces.push_back({b, e, static_cast<uint16_t>((s & kStyleMath) ? 0 : s), (s & kStyleMath) != 0});
  };
  size_t pos = 0;
  for (const StyleRun &r : runs) {
    if (r.b < pos) continue;  // overlapping run (should not happen): keep the first
    if (r.b > pos) add(pos, r.b, 0);
    add(r.b, r.e, r.style);
    pos = r.e;
  }
  if (pos < t.size()) add(pos, t.size(), 0);
  if (pieces.empty()) return escape_dollars(t);
  // Pieces i..j-1 as one text, the page's spacing between them kept; "$" escaped outside math and code.
  auto body_of = [&](size_t i, size_t j) {
    std::string s;
    for (size_t k = i; k < j; ++k) {
      if (k > i) s.append(t, pieces[k - 1].e, pieces[k].b - pieces[k - 1].e);
      const std::string_view p(t.data() + pieces[k].b, pieces[k].e - pieces[k].b);
      s += pieces[k].math || (pieces[k].style & kStyleMono) ? std::string(p) : escape_dollars(p);
    }
    return s;
  };
  const bool uniform = std::all_of(pieces.begin(), pieces.end(), [&](const Piece &p) { return p.style == pieces[0].style; });
  if (uniform) {
    if (!pieces[0].style) {
      // Keep the line's own leading / trailing space, as before.
      const size_t lead = pieces.front().b, tail = pieces.back().e;
      return t.substr(0, lead) + body_of(0, pieces.size()) + t.substr(tail);
    }
    return apply_style(body_of(0, pieces.size()), pieces[0].style);
  }
  std::string out;
  for (size_t i = 0; i < pieces.size();) {
    size_t j = i + 1;
    while (j < pieces.size() && pieces[j].style == pieces[i].style) ++j;
    const std::string body = body_of(i, j);
    // a space only where the page has one: a style that changes inside a word ("Taha" + raised
    // "1", "**Note**" + ":") abuts its neighbour
    if (!out.empty() && i > 0 && pieces[i].b > pieces[i - 1].e) out += ' ';
    out += pieces[i].style ? apply_style(body, pieces[i].style) : body;
    i = j;
  }
  return out;
}

void merge_adjacent_emphasis(std::string &md) {
  // Bold-italic abutting bold ("***n*****-step**", "**7*****n***"): the italic alone changes inside one bold run.
  for (size_t p = md.find("*****"); p != std::string::npos; p = md.find("*****", p + 1))
    if ((p == 0 || md[p - 1] != '*') && (p + 5 >= md.size() || md[p + 5] != '*')) md.replace(p, 5, "*");
  // A word hyphenated across the line break inside one style ("expira-** **tion"): the line
  // join saw "**" at the line end and kept the hyphen; join the word as plain text would be.
  static constexpr std::string_view kHyphenJoins[] = {"-~~ ~~", "-</u> <u>", "-*** ***", "-** **", "-* *"};
  auto is_alpha = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); };
  for (std::string_view from : kHyphenJoins)
    for (size_t p = md.find(from); p != std::string::npos; p = md.find(from, p)) {
      const size_t after = p + from.size();
      if (p > 0 && is_alpha(md[p - 1]) && after < md.size() && md[after] >= 'a' && md[after] <= 'z')
        md.erase(p, from.size());
      else
        p += from.size();
    }
  // A word hyphenated across the line break where a style ends at the hyphen ("d'Am-** boise") or starts
  // after it ("me- *mahami"): the word is joined and taken whole into the style ("d'Amboise**", "*memahami").
  static constexpr std::string_view kMarks[][2] = {{"***", "***"}, {"**", "**"}, {"*", "*"}, {"~~", "~~"},
                                                   {"<u>", "</u>"}, {"<mark>", "</mark>"}};
  auto is_lower = [](char c) { return c >= 'a' && c <= 'z'; };
  for (const auto &mk : kMarks) {
    const std::string close = std::string("-") + std::string(mk[1]) + " ";
    for (size_t p = md.find(close); p != std::string::npos; p = md.find(close, p + 1)) {
      const size_t w0 = p + close.size();
      if (p == 0 || !is_alpha(md[p - 1]) || w0 >= md.size() || !is_lower(md[w0])) continue;
      if (mk[1] == std::string_view("*") && md[p + 2] == '*') continue;  // "-** " is the bold case
      size_t w1 = w0;
      while (w1 < md.size() && is_alpha(md[w1])) ++w1;
      md.replace(p, w1 - p, md.substr(w0, w1 - w0) + std::string(mk[1]));
    }
    const std::string open = std::string("- ") + std::string(mk[0]);
    for (size_t p = md.find(open); p != std::string::npos; p = md.find(open, p + 1)) {
      const size_t a = p + open.size();
      if (p == 0 || !is_alpha(md[p - 1]) || a >= md.size() || !is_lower(md[a])) continue;
      if (mk[0] == std::string_view("*") && md[a - 1] == '*' && p + 3 < md.size() && md[p + 3] == '*') continue;
      size_t s = p;
      while (s > 0 && is_alpha(md[s - 1])) --s;
      md.replace(s, a - s, std::string(mk[0]) + md.substr(s, p - s));
    }
  }
  static constexpr std::pair<std::string_view, std::string_view> kJoins[] = {
      {"~~ ~~", " "}, {"</u> <u>", " "}, {"</u><u>", ""}, {"</mark> <mark>", " "}, {"</mark><mark>", ""},
      {"*** ***", " "}, {"** **", " "}, {"` `", " "}};
  for (const auto &[from, to] : kJoins)
    for (size_t p = md.find(from); p != std::string::npos; p = md.find(from, p + to.size()))
      md.replace(p, from.size(), to);
  // Italic "*a* *b*" (one asterisk each side, between two words): the "** **" joins above ran first.
  for (size_t p = md.find("* *"); p != std::string::npos; p = md.find("* *", p + 1)) {
    const bool open_ok = p > 0 && md[p - 1] != '*' && !is_ws(md[p - 1]);
    const bool close_ok = p + 3 < md.size() && md[p + 3] != '*' && !is_ws(md[p + 3]);
    if (open_ok && close_ok) md.replace(p, 3, " ");
  }
}

}  // namespace hp
