#include "doc_assembly.h"

#include <cctype>
#include <cstdlib>
#include <map>
#include <set>
#include <string_view>

namespace hp {
namespace {

constexpr std::string_view kNotes = "<!-- footnotes -->";

struct Page {
  std::vector<std::string> body, notes;  // blocks before / after the footnote marker
};

std::string_view trim(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
  return s;
}

std::vector<std::string> split_blocks(std::string_view s) {
  std::vector<std::string> out;
  size_t p = 0;
  while (p <= s.size()) {
    size_t q = s.find("\n\n", p);
    if (q == std::string_view::npos) q = s.size();
    const std::string_view b = trim(s.substr(p, q - p));
    if (!b.empty()) out.emplace_back(b);
    p = q + 2;
  }
  return out;
}

Page parse(const std::string &md) {
  Page pg;
  const size_t at = md.find(kNotes);
  pg.body = split_blocks(std::string_view(md).substr(0, at));
  if (at != std::string::npos) pg.notes = split_blocks(std::string_view(md).substr(at + kNotes.size()));
  return pg;
}

std::string render(const Page &pg) {
  std::string s;
  for (const std::string &b : pg.body) s += (s.empty() ? "" : "\n\n") + b;
  if (!pg.notes.empty()) {
    s += (s.empty() ? std::string() : std::string("\n\n")) + std::string(kNotes);
    for (const std::string &b : pg.notes) s += "\n\n" + b;
  }
  return s;
}

// Lower case, digits as '#', Markdown marks and tags dropped, spaces collapsed.
std::string key(std::string_view b) {
  std::string k;
  bool tag = false, space = false;
  for (const char ch : b) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (c == '<') tag = true;
    if (tag) {
      if (c == '>') tag = false;
      continue;
    }
    if (c == '*' || c == '_' || c == '#' || c == '`' || c == '|' || c == '>') continue;
    if (std::isspace(c)) {
      space = !k.empty();
      continue;
    }
    if (space) k += ' ', space = false;
    if (std::isdigit(c)) {
      if (k.empty() || k.back() != '#') k += '#';
    } else {
      k += static_cast<char>(std::tolower(c));
    }
  }
  return k;
}

bool structural(std::string_view b) {
  return b.starts_with("#") || b.starts_with("|") || b.starts_with("<table") || b.starts_with("!") ||
         b.starts_with("$$") || b.starts_with("<!--");
}

// An element, never furniture: an image / table crop link, a table, a display formula. With digits masked, the
// links of figure-only pages ("![picture](p40-picture-1.png)") all read alike and were dropped as a running header
// (28 of 37 figures of a 62-page report lost from the Markdown).
bool element_block(std::string_view b) {
  b = trim(b);
  return b.starts_with("![") || b.starts_with("<table") || b.starts_with("$$") || b.starts_with("|");
}

bool ends_sentence(std::string_view b) {
  b = trim(b);
  while (!b.empty() && (b.back() == '*' || b.back() == '_' || b.back() == '>' )) {
    if (b.back() == '>') {  // a closing tag
      const size_t lt = b.rfind('<');
      if (lt == std::string_view::npos) break;
      b = trim(b.substr(0, lt));
      continue;
    }
    b.remove_suffix(1);
  }
  if (b.empty()) return true;
  static constexpr std::string_view kEnd = ".!?:;\")]";
  return kEnd.find(b.back()) != std::string_view::npos || static_cast<unsigned char>(b.back()) >= 0x80;
}

bool starts_lower(std::string_view b) {
  b = trim(b);
  while (!b.empty() && (b.front() == '*' || b.front() == '_')) b.remove_prefix(1);
  return !b.empty() && b.front() >= 'a' && b.front() <= 'z';
}

}  // namespace

DocAssemblyStats assemble_document(std::vector<std::string> &pages) {
  DocAssemblyStats st;
  if (std::getenv("HP_NO_DOC_ASSEMBLY")) return st;
  std::vector<Page> pg;
  for (const std::string &m : pages) pg.push_back(parse(m));
  const int n = static_cast<int>(pg.size());

  // 1. Repeated furniture.
  if (n >= 3) {
    std::map<std::string, int> count;
    auto edges = [](const Page &p) {
      std::vector<size_t> ix;
      const size_t m = p.body.size();
      for (size_t i = 0; i < m; ++i)
        if (i < 2 || i + 2 >= m) ix.push_back(i);
      return ix;
    };
    for (const Page &p : pg) {
      std::set<std::string> seen;
      for (size_t i : edges(p))
        if (p.body[i].size() <= 120 && !element_block(p.body[i])) seen.insert(key(p.body[i]));
      for (const std::string &k : seen)
        if (k.size() >= 3) ++count[k];
    }
    for (Page &p : pg) {
      std::vector<char> drop(p.body.size(), 0);
      for (size_t i : edges(p)) {
        if (p.body[i].size() > 120 || element_block(p.body[i])) continue;
        const auto it = count.find(key(p.body[i]));
        if (it != count.end() && it->second >= 3 && it->second * 10 >= n * 4) drop[i] = 1;
      }
      std::vector<std::string> kept;
      for (size_t i = 0; i < p.body.size(); ++i)
        drop[i] ? (void)++st.furniture_blocks : kept.push_back(std::move(p.body[i]));
      p.body = std::move(kept);
    }
  }

  // 2. Paragraphs broken by a page break.
  for (int i = 0; i + 1 < n; ++i) {
    Page &a = pg[i], &b = pg[i + 1];
    if (a.body.empty() || b.body.empty()) continue;
    std::string &last = a.body.back();
    const std::string &next = b.body.front();
    if (structural(last) || structural(next) || ends_sentence(last) || !starts_lower(next)) continue;
    const bool hyphen = last.size() > 1 && last.back() == '-' && std::isalpha(static_cast<unsigned char>(last[last.size() - 2]));
    if (hyphen) last.pop_back();
    else last += ' ';
    last += next;
    b.body.erase(b.body.begin());
    ++st.joined_paragraphs;
  }
  for (int i = 0; i < n; ++i)
    if (!pages[i].empty() || !pg[i].body.empty()) pages[i] = render(pg[i]);
  return st;
}

}  // namespace hp
