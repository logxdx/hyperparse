// style_md.h: styled runs to Markdown, and the joins of emphasis across words and hyphenated line breaks.
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "style_md.h"
#include "text_layer.h"

namespace {
int failures = 0;
void check(const std::string &what, const std::string &got, const std::string &want) {
  if (got == want) return;
  ++failures;
  std::fprintf(stderr, "FAIL %s: got '%s' want '%s'\n", what.c_str(), got.c_str(), want.c_str());
}
std::string merged(std::string s) {
  hp::merge_adjacent_emphasis(s);
  return s;
}
}  // namespace

int main() {
  const std::vector<std::pair<std::string, std::string>> joins = {
      // one style across words and across a hyphenated line break
      {"**a** **b**", "**a b**"},
      {"*one* *two*", "*one two*"},
      {"<u>a</u> <u>b</u>", "<u>a b</u>"},
      {"<mark>a</mark> <mark>b</mark>", "<mark>a b</mark>"},
      {"**expira-** **tion**", "**expiration**"},
      // a style that ends at the hyphen, or starts after it: the joined word goes into the style
      {"**see d'Am-** boise, Jacques", "**see d'Amboise**, Jacques"},
      {"tidak me- *mahami konsep*", "tidak *memahami konsep*"},
      {"under <u>sec-</u> tion 3", "under <u>section</u> 3"},
      {"a well- **known** fact", "a **wellknown** fact"},
      // left alone: a hyphen before a capital, a list item, a dash with spaces
      {"**North-** America", "**North-** America"},
      {"- *item*", "- *item*"},
      {"word - *aside*", "word - *aside*"},
  };
  for (const auto &[in, want] : joins) check("merge(" + in + ")", merged(in), want);

  hp::PageLine l{"plain bold italic", 0, 0, 1, 1};
  l.styles = {{6, 10, hp::kStyleBold}, {11, 17, hp::kStyleItalic}};
  check("styled_markdown", hp::styled_markdown(l), "plain **bold** *italic*");
  l.styles = {{0, 17, hp::kStyleUnderline | hp::kStyleBold}};
  check("styled_markdown underline+bold", hp::styled_markdown(l), "<u>**plain bold italic**</u>");

  // A literal dollar is escaped ("\$") everywhere but in math runs and code.
  hp::PageLine d{"costs $2.00 today", 0, 0, 1, 1};
  check("dollar, no styles", hp::styled_markdown(d), "costs \\$2.00 today");
  d.text = "is $x=1$ at $5";
  d.styles = {{3, 8, hp::kStyleMath}};
  check("dollar beside math", hp::styled_markdown(d), "is $x=1$ at \\$5");
  d.text = "run echo $HOME now";
  d.styles = {{4, 14, hp::kStyleMono}};
  check("dollar in code", hp::styled_markdown(d), "run `echo $HOME` now");
  d.text = "already \\$3 and $4";
  d.styles = {};
  check("dollar already escaped", hp::styled_markdown(d), "already \\$3 and \\$4");
  d.text = "Total $x$ paid $3";
  d.styles = {{0, 5, hp::kStyleBold}, {6, 9, hp::kStyleMath}};
  check("dollar with bold and math", hp::styled_markdown(d), "**Total** $x$ paid \\$3");

  if (failures) std::fprintf(stderr, "%d failure(s)\n", failures);
  else std::printf("style_md_test: ok\n");
  return failures ? 1 : 0;
}
