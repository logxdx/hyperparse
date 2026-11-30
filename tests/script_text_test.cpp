// script_text.h against indra_ocr 1.2's own Python (rtl.flip, Vocab.decode) and the router's script rule:
// the expected values below were produced by that Python (indra12 env) for these inputs.
#include <cstdio>
#include <string>

#include <nlohmann/json.hpp>

#include "script_text.h"

namespace {
const char *kVectors = R"json({"flip": [["مرحبا بالعالم", "ملاعلاب ابحرم", true], ["سعر 125 دولار (تقريبا)", "(ابيرقت) رالود 125 رعس", true], ["שלום עולם 2024", "2024 םלוע םולש", true], ["Hello שלום world", "Hello םולש world", true], ["abc (عربي) def", "abc (يبرع) def", true], ["١٢٣ عربي", "يبرع ١٢٣", true], ["פסקה: «ציטוט» כאן", "ןאכ «טוטיצ» :הקספ", true], ["ـهـذا", "اذـهـ", true], ["مَرْحَبًا", "ابًحَرْمَ", true], ["PDF ملف 3.5 MB", "PDF فلم 3.5 MB", true], ["", "", false], ["plain text only", "plain text only", false]], "script": [["Привет мир", "CYRILLIC"], ["สวัสดีครับ", "THAI"], ["Hello world", "LATIN"], ["123 456", "COMMON"], ["日本語のテキスト", "KATAKANA"], ["한국어", "HANGUL"], ["Ελληνικά test", "GREEK"], ["ab αβγ", "GREEK"], ["აბგ", "GEORGIAN"], ["ሰላም", "ETHIOPIC"], ["নমস্কার", "BENGALI"], ["இந்தியா", "TAMIL"], ["ABab", "LATIN"], ["ab12БВ", "LATIN"], ["x", "LATIN"], ["...", "COMMON"], ["ΑΒab", "GREEK"]], "jamo": [["가", "가"], ["각", "각"], ["한글", "한글"], ["a가b", "a가b"], ["각", "각"]], "latex": [[[3, 4], "\\alpha x"], [[3, 5, 4], "\\alpha x"], [[3, 7], "\\alpha1"], [[1, 3, 1], "a\\alpha a"], [[6, 1], "\\{a"], [[3], "\\alpha"]]})json";
int failures = 0;
void check(bool ok, const std::string &what, const std::string &got, const std::string &want) {
  if (ok) return;
  ++failures;
  std::fprintf(stderr, "FAIL %s: got '%s' want '%s'\n", what.c_str(), got.c_str(), want.c_str());
}
}  // namespace

int main() {
  const nlohmann::json v = nlohmann::json::parse(kVectors);
  for (const auto &t : v["flip"]) {
    const std::string in = t[0], want = t[1];
    const std::string got = hp::rtl_flip(in);
    check(got == want, "rtl_flip(" + in + ")", got, want);
    check(hp::has_rtl(in) == t[2].get<bool>(), "has_rtl(" + in + ")", hp::has_rtl(in) ? "true" : "false", t[2].dump());
  }
  for (const auto &t : v["script"]) {
    const std::string in = t[0], want = t[1];
    const std::string got = hp::main_script(in);
    check(got == want, "main_script(" + in + ")", got, want);
  }
  for (const auto &t : v["jamo"]) {
    const std::string in = t[0], want = t[1];
    const std::string got = hp::u32_to_utf8(hp::compose_hangul(hp::utf8_to_u32(in)));
    check(got == want, "compose_hangul", got, want);
  }
  hp::CtcVocab vocab = hp::CtcVocab::from_json(R"({"blank": 0, "chars": ["a", "b", "\\alpha", "x", " ", "\\{", "1"]})");
  for (const auto &t : v["latex"]) {
    const std::vector<int> ids = t[0].get<std::vector<int>>();
    const std::string want = t[1], got = vocab.decode(ids);
    check(got == want, "decode " + t[0].dump(), got, want);
  }
  // the router's rule
  check(hp::foreign_script("Привет") && hp::foreign_script("สวัสดี") && !hp::foreign_script("Hello") &&
            !hp::foreign_script("日本語") && !hp::foreign_script("12.5 %") && !hp::foreign_script("ם") &&
            !hp::foreign_script("П 1") && hp::foreign_script("12 ПР"),
        "foreign_script", "", "");
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "ok", failures);
  return failures ? 1 : 0;
}
