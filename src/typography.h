#pragma once
// Typographic punctuation folded to ASCII, as LiteParse does at extraction (extract.rs normalize_punct), so that
// output matches plain transcriptions: curly single quotes -> ', curly double quotes -> ", the dash family (hyphen,
// non-breaking hyphen, figure / en / em dash, horizontal bar) -> -, and the ellipsis -> "...". Unlike LiteParse,
// the minus sign and the primes stay: they are math (PB-1's LaTeX rules went 4 -> 1 of 123 with them folded). olmOCR-bench's answers are plain ASCII: hp's curly apostrophes alone failed ~30 of its
// multi_column tests. HP_KEEP_TYPOGRAPHY=1 keeps the characters as the document has them.
#include <cstdlib>
#include <string>

namespace hp {

inline bool keep_typography() {
  static const bool keep = [] {
    const char *v = std::getenv("HP_KEEP_TYPOGRAPHY");
    return v && v[0] == '1';
  }();
  return keep;
}

// The ASCII form of c, or 0 when c is kept as it is. The ellipsis has no one-character form (see fold_typography).
inline char ascii_punct(char32_t c) {
  switch (c) {
    case 0x2018: case 0x2019: case 0x201A: return '\'';
    case 0x201C: case 0x201D: case 0x201E: return '"';
    case 0x2010: case 0x2011: case 0x2012: case 0x2013: case 0x2014: case 0x2015: return '-';
    default: return 0;
  }
}

// Folds a UTF-8 string in place (OCR'd text).
inline void fold_typography(std::string &s) {
  if (keep_typography()) return;
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c == 0xE2 && i + 2 < s.size()) {  // U+2000..U+2FFF: three bytes, E2 xx xx
      const char32_t u = 0x2000 + ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) +
                         (static_cast<unsigned char>(s[i + 2]) & 0x3F);
      if (u == 0x2026) {
        out += "...";
        i += 3;
        continue;
      }
      if (const char a = ascii_punct(u)) {
        out += a;
        i += 3;
        continue;
      }
    }
    out += s[i++];
  }
  s = std::move(out);
}

}  // namespace hp
