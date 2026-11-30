#include "script_text.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include <nlohmann/json.hpp>

namespace hp {

std::u32string utf8_to_u32(const std::string &s) {
  std::u32string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    const auto c = static_cast<unsigned char>(s[i]);
    char32_t cp = 0;
    int n = 0;
    if (c < 0x80) cp = c, n = 1;
    else if ((c >> 5) == 0x6) cp = c & 0x1F, n = 2;
    else if ((c >> 4) == 0xE) cp = c & 0x0F, n = 3;
    else if ((c >> 3) == 0x1E) cp = c & 0x07, n = 4;
    else { ++i; continue; }  // stray continuation byte
    if (i + static_cast<size_t>(n) > s.size()) break;
    for (int k = 1; k < n; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + static_cast<size_t>(k)]) & 0x3F);
    out.push_back(cp);
    i += static_cast<size_t>(n);
  }
  return out;
}

std::string u32_to_utf8(const std::u32string &s) {
  std::string out;
  out.reserve(s.size() * 2);
  for (char32_t cp : s) {
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }
  return out;
}

namespace {

struct Range {
  char32_t lo, hi;
  const char *script;
};

// Letter blocks by script (the first word of their Unicode character names). Latin counts letters only;
// the other blocks count whole, minus the digit ranges below.
constexpr Range kScripts[] = {
    {U'A', U'Z', "LATIN"}, {U'a', U'z', "LATIN"}, {0x00AA, 0x00AA, "LATIN"}, {0x00BA, 0x00BA, "LATIN"},
    {0x00C0, 0x00D6, "LATIN"}, {0x00D8, 0x00F6, "LATIN"}, {0x00F8, 0x02AF, "LATIN"}, {0x1D00, 0x1D7F, "LATIN"},
    {0x1E00, 0x1EFF, "LATIN"}, {0x2C60, 0x2C7F, "LATIN"}, {0xA720, 0xA7FF, "LATIN"}, {0xFF21, 0xFF3A, "LATIN"},
    {0xFF41, 0xFF5A, "LATIN"},
    {0x0370, 0x03FF, "GREEK"}, {0x1F00, 0x1FFF, "GREEK"},
    {0x0400, 0x052F, "CYRILLIC"}, {0x1C80, 0x1C8F, "CYRILLIC"}, {0x2DE0, 0x2DFF, "CYRILLIC"}, {0xA640, 0xA69F, "CYRILLIC"},
    {0x0530, 0x058F, "ARMENIAN"},
    {0x0590, 0x05FF, "HEBREW"}, {0xFB1D, 0xFB4F, "HEBREW"},
    {0x0600, 0x06FF, "ARABIC"}, {0x0750, 0x077F, "ARABIC"}, {0x08A0, 0x08FF, "ARABIC"}, {0xFB50, 0xFDFF, "ARABIC"},
    {0xFE70, 0xFEFF, "ARABIC"},
    {0x0700, 0x074F, "SYRIAC"}, {0x0780, 0x07BF, "THAANA"}, {0x07C0, 0x07FF, "NKO"},
    {0x0900, 0x097F, "DEVANAGARI"}, {0x0980, 0x09FF, "BENGALI"}, {0x0A00, 0x0A7F, "GURMUKHI"},
    {0x0A80, 0x0AFF, "GUJARATI"}, {0x0B00, 0x0B7F, "ORIYA"}, {0x0B80, 0x0BFF, "TAMIL"}, {0x0C00, 0x0C7F, "TELUGU"},
    {0x0C80, 0x0CFF, "KANNADA"}, {0x0D00, 0x0D7F, "MALAYALAM"}, {0x0D80, 0x0DFF, "SINHALA"},
    {0x0E00, 0x0E7F, "THAI"}, {0x0E80, 0x0EFF, "LAO"}, {0x0F00, 0x0FFF, "TIBETAN"}, {0x1000, 0x109F, "MYANMAR"},
    {0x10A0, 0x10FF, "GEORGIAN"}, {0x2D00, 0x2D2F, "GEORGIAN"},
    {0x1100, 0x11FF, "HANGUL"}, {0x3130, 0x318F, "HANGUL"}, {0xAC00, 0xD7AF, "HANGUL"},
    {0x1200, 0x139F, "ETHIOPIC"}, {0x2D80, 0x2DDF, "ETHIOPIC"}, {0x13A0, 0x13FF, "CHEROKEE"},
    {0x1400, 0x167F, "CANADIAN"}, {0x1780, 0x17FF, "KHMER"}, {0x1800, 0x18AF, "MONGOLIAN"},
    {0x3040, 0x309F, "HIRAGANA"}, {0x30A0, 0x30FF, "KATAKANA"}, {0x31F0, 0x31FF, "KATAKANA"}, {0xFF66, 0xFF9F, "KATAKANA"},
    {0x3100, 0x312F, "BOPOMOFO"}, {0x3400, 0x4DBF, "CJK"}, {0x4E00, 0x9FFF, "CJK"}, {0xF900, 0xFAFF, "CJK"},
    {0x20000, 0x2FFFF, "CJK"}, {0xA000, 0xA4CF, "YI"},
};
// Digits inside the script blocks (not letters).
constexpr std::pair<char32_t, char32_t> kDigits[] = {
    {0x0660, 0x0669}, {0x06F0, 0x06F9}, {0x0966, 0x096F}, {0x09E6, 0x09EF}, {0x0A66, 0x0A6F}, {0x0AE6, 0x0AEF},
    {0x0B66, 0x0B6F}, {0x0BE6, 0x0BEF}, {0x0C66, 0x0C6F}, {0x0CE6, 0x0CEF}, {0x0D66, 0x0D6F}, {0x0DE6, 0x0DEF},
    {0x0E50, 0x0E59}, {0x0ED0, 0x0ED9}, {0x0F20, 0x0F29}, {0x1040, 0x1049}, {0x1369, 0x137C}, {0x17E0, 0x17E9},
    {0x1810, 0x1819}};

const char *script_of(char32_t cp) {
  for (const auto &[lo, hi] : kDigits)
    if (cp >= lo && cp <= hi) return nullptr;
  for (const Range &r : kScripts)
    if (cp >= r.lo && cp <= r.hi) return r.script;
  return nullptr;
}

bool is_letter(char32_t cp) { return script_of(cp) != nullptr; }

// Bidi classes, as far as flip needs them: R (R or AL), L (L, EN, AN: read left to right) or N.
bool rtl_char(char32_t cp) {
  if ((cp >= 0x0660 && cp <= 0x0669) || (cp >= 0x06F0 && cp <= 0x06F9) || cp == 0x066B || cp == 0x066C) return false;
  return (cp >= 0x0590 && cp <= 0x08FF) || (cp >= 0xFB1D && cp <= 0xFDFF) || (cp >= 0xFE70 && cp <= 0xFEFF) ||
         (cp >= 0x10800 && cp <= 0x10FFF) || (cp >= 0x1E800 && cp <= 0x1EFFF);
}
bool strong_l(char32_t cp) { return script_of(cp) != nullptr && !rtl_char(cp); }
bool ltr_char(char32_t cp) {  // L, EN, AN
  return strong_l(cp) || (cp >= U'0' && cp <= U'9') || (cp >= 0x0660 && cp <= 0x0669) || (cp >= 0x06F0 && cp <= 0x06F9) ||
         cp == 0x066B || cp == 0x066C || cp == 0x00B2 || cp == 0x00B3 || cp == 0x00B9 || (cp >= 0xFF10 && cp <= 0xFF19);
}
// Combining marks (Mn, Me) that attach to the cluster before them.
bool combining(char32_t cp) {
  constexpr std::pair<char32_t, char32_t> kMarks[] = {
      {0x0300, 0x036F}, {0x0483, 0x0489}, {0x0591, 0x05BD}, {0x05BF, 0x05BF}, {0x05C1, 0x05C2}, {0x05C4, 0x05C5},
      {0x05C7, 0x05C7}, {0x0610, 0x061A}, {0x064B, 0x065F}, {0x0670, 0x0670}, {0x06D6, 0x06DC}, {0x06DF, 0x06E4},
      {0x06E7, 0x06E8}, {0x06EA, 0x06ED}, {0x0711, 0x0711}, {0x0730, 0x074A}, {0x07A6, 0x07B0}, {0x07EB, 0x07F3},
      {0x08D3, 0x08E1}, {0x08E3, 0x08FF}, {0x1AB0, 0x1AFF}, {0x1DC0, 0x1DFF}, {0x20D0, 0x20FF}, {0xFB1E, 0xFB1E},
      {0xFE20, 0xFE2F}};
  for (const auto &[lo, hi] : kMarks)
    if (cp >= lo && cp <= hi) return true;
  return false;
}

char32_t mirror(char32_t c) {
  static const std::u32string a = U"()[]{}<>«»‹›", b = U")(][}{><»«›‹";
  const size_t i = a.find(c);
  return i == std::u32string::npos ? c : b[i];
}

// [start, end) spans from a `strong` cluster to the last `strong` cluster before a `stop` cluster.
std::vector<std::pair<size_t, size_t>> runs(const std::vector<char> &kinds, char strong, char stop) {
  std::vector<std::pair<size_t, size_t>> spans;
  long start = -1, last = -1;
  for (size_t i = 0; i <= kinds.size(); ++i) {
    const char k = i < kinds.size() ? kinds[i] : '#';
    if (k == strong) {
      if (start < 0) start = static_cast<long>(i);
      last = static_cast<long>(i);
    } else if (k == stop || k == '#') {
      if (start >= 0) spans.emplace_back(static_cast<size_t>(start), static_cast<size_t>(last + 1));
      start = last = -1;
    }
  }
  return spans;
}

}  // namespace

CtcVocab CtcVocab::from_json(const std::string &text) {
  const nlohmann::json j = nlohmann::json::parse(text);
  if (j.value("blank", 0) != 0) throw std::runtime_error("only blank=0 vocabularies are supported");
  CtcVocab v;
  for (const auto &c : j.at("chars")) v.chars.push_back(c.get<std::string>());
  for (const std::string &c : v.chars) {
    if (utf8_to_u32(c).size() > 1) v.commands = true;
    if (c == "ᄀ") v.jamo = true;
  }
  return v;
}

std::string CtcVocab::decode(const std::vector<int> &ids) const {
  std::vector<const std::string *> toks;
  toks.reserve(ids.size());
  for (int i : ids)
    if (i > 0 && static_cast<size_t>(i) <= chars.size()) toks.push_back(&chars[static_cast<size_t>(i) - 1]);
  std::string out;
  for (size_t k = 0; k < toks.size(); ++k) {
    const std::string &t = *toks[k];
    out += t;
    if (!commands || t.size() <= 2 || t[0] != '\\') continue;
    // "\alpha" + "x" must not read back as "\alphax"
    const bool cmd = std::all_of(t.begin() + 1, t.end(), [](char c) { return std::isalpha(static_cast<unsigned char>(c)); });
    if (cmd && k + 1 < toks.size()) {
      const std::u32string nx = utf8_to_u32(*toks[k + 1]);
      if (!nx.empty() && is_letter(nx[0])) out += ' ';
    }
  }
  return jamo ? u32_to_utf8(compose_hangul(utf8_to_u32(out))) : out;
}

std::u32string compose_hangul(const std::u32string &s) {
  constexpr char32_t kL = 0x1100, kV = 0x1161, kT = 0x11A7, kS = 0xAC00;
  constexpr int kLn = 19, kVn = 21, kTn = 28;
  std::u32string out;
  for (size_t i = 0; i < s.size(); ++i) {
    const char32_t c = s[i];
    if (c >= kL && c < kL + kLn && i + 1 < s.size() && s[i + 1] >= kV && s[i + 1] < kV + kVn) {
      char32_t syl = kS + static_cast<char32_t>(((c - kL) * kVn + (s[i + 1] - kV)) * kTn);
      i += 1;
      if (i + 1 < s.size() && s[i + 1] > kT && s[i + 1] < kT + kTn) syl += s[++i] - kT;
      out.push_back(syl);
    } else if (c >= kS && c < kS + 11172 && (c - kS) % kTn == 0 && i + 1 < s.size() && s[i + 1] > kT &&
               s[i + 1] < kT + kTn) {
      out.push_back(c + (s[++i] - kT));  // LV syllable + trailing jamo
    } else {
      out.push_back(c);
    }
  }
  return out;
}

bool has_rtl(const std::string &text) {
  for (char32_t c : utf8_to_u32(text))
    if (rtl_char(c)) return true;
  return false;
}

std::string rtl_flip(const std::string &text) {
  const std::u32string u = utf8_to_u32(text);
  if (std::none_of(u.begin(), u.end(), rtl_char)) return text;
  std::vector<std::u32string> cls;
  for (char32_t c : u) {
    if (!cls.empty() && combining(c)) cls.back().push_back(c);
    else cls.emplace_back(1, c);
  }
  std::vector<char> kinds;
  int nr = 0, nl = 0;
  for (const auto &c : cls) kinds.push_back(rtl_char(c[0]) ? 'R' : ltr_char(c[0]) ? 'L' : 'N');
  for (char32_t c : u) nr += rtl_char(c), nl += strong_l(c);
  auto mirrored = [](std::u32string c) { c[0] = mirror(c[0]); return c; };
  std::u32string out;
  if (nr > nl) {  // right-to-left base: LTR runs kept whole, every other cluster alone, units reversed
    std::vector<std::u32string> units;
    size_t i = 0;
    auto spans = runs(kinds, 'L', 'R');
    spans.emplace_back(cls.size(), cls.size());
    for (const auto &[a, b] : spans) {
      for (size_t j = i; j < a; ++j) units.push_back(mirrored(cls[j]));
      if (a < b) {
        std::u32string run;
        for (size_t j = a; j < b; ++j) run += cls[j];
        units.push_back(run);
      }
      i = b;
    }
    for (auto it = units.rbegin(); it != units.rend(); ++it) out += *it;
  } else {  // left-to-right base: each RTL run reversed in place
    std::vector<std::u32string> o = cls;
    for (const auto &[a, b] : runs(kinds, 'R', 'L'))
      for (size_t j = a; j < b; ++j) o[j] = mirrored(cls[b - 1 - (j - a)]);
    for (const auto &c : o) out += c;
  }
  return u32_to_utf8(out);
}

std::string main_script(const std::string &text) {
  std::vector<std::pair<std::string, int>> n;  // in order of first appearance
  for (char32_t c : utf8_to_u32(text)) {
    const char *s = script_of(c);
    if (!s) continue;
    auto it = std::find_if(n.begin(), n.end(), [&](const auto &e) { return e.first == s; });
    if (it == n.end()) n.emplace_back(s, 1);
    else ++it->second;
  }
  std::string best = "COMMON";
  int top = 0;
  for (const auto &[s, k] : n)  // ties: the script seen first wins (Counter.most_common)
    if (k > top) top = k, best = s;
  return best;
}

bool foreign_script(const std::string &text) {
  const std::string s = main_script(text);
  if (s == "LATIN" || s == "CJK" || s == "HIRAGANA" || s == "KATAKANA" || s == "COMMON") return false;
  // A lone letter is not a reading: a checkbox, a bullet or a digit read as one Hebrew or Cyrillic letter (□ as ם,
  // 0 as П) would replace hp's symbol.
  int n = 0;
  for (char32_t c : utf8_to_u32(text))
    if (const char *sc = script_of(c); sc && s == sc) ++n;
  return n >= 2;
}

}  // namespace hp
