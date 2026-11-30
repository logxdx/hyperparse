#pragma once
// Text side of the script router (script_router.h): CTC readings of Indra OCR's recognizers decoded to
// UTF-8, right-to-left readings put in logical order, and the script a reading is written in.
// Ports of indra_ocr 1.2 (vocab.py Vocab.decode, rtl.py flip) and of the router's replacement rule.

#include <cstdint>
#include <string>
#include <vector>

namespace hp {

std::u32string utf8_to_u32(const std::string &s);
std::string u32_to_utf8(const std::u32string &s);

// One recognizer's character set (blank = class 0, chars[i] is class i + 1).
struct CtcVocab {
  std::vector<std::string> chars;
  bool commands = false;  // some tokens are LaTeX commands ("\alpha"): a space goes between one and a letter
  bool jamo = false;      // Hangul is read as jamo and composed back into syllables

  // Parses {"blank": 0, "chars": [...]} (indra meta.json vocab_* values).
  static CtcVocab from_json(const std::string &json);
  // The text of the kept class ids (blank and repeats already removed).
  [[nodiscard]] std::string decode(const std::vector<int> &ids) const;
};

// Hangul jamo (U+1100..U+11FF leading / vowel / trailing) composed into syllables (the NFC step of
// Vocab.decode for a jamo vocabulary); everything else unchanged.
std::u32string compose_hangul(const std::u32string &s);

// Indra's rtl.flip: visual order to logical order (and back). Text with no right-to-left letter is
// returned unchanged. Brackets are mirrored inside right-to-left runs.
std::string rtl_flip(const std::string &text);
bool has_rtl(const std::string &text);

// Main script of a reading: the script of most of its letters ("LATIN", "CJK", "HIRAGANA",
// "KATAKANA", "HANGUL", "ARABIC", "CYRILLIC", ...; the first word of the letters' Unicode names, as
// the router's Python study counted them), "COMMON" when it has no letter.
std::string main_script(const std::string &text);
// The router's rule: a reading replaces hp's own when its main script is one hp's recognizer does not
// read (not Latin, Han, kana, or digits and punctuation only), with at least two letters of it.
bool foreign_script(const std::string &text);

}  // namespace hp
