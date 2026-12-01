#pragma once
// Document-level assembly over the pages' Markdown, after every page is done (pages are assembled one at a time and
// cannot see each other):
//   1. Running headers and footers by repetition: a short block (<= 120 characters) among the first or last two
//      body blocks of a page whose normalised text (lower case, digits as '#') recurs there on >= 3 pages and on
//      >= 40% of the document's pages is page furniture the layout model let through: it is left out.
//   2. Paragraphs across page breaks: when a page's last body block does not end a sentence and the next page's
//      first block starts in lower case, the continuation joins the paragraph on the earlier page.
// Body blocks end at a page's "<!-- footnotes -->" marker (order.cpp puts footnotes after it).
#include <string>
#include <vector>

namespace hp {

struct DocAssemblyStats {
  int furniture_blocks = 0;  // blocks left out as repeated furniture
  int joined_paragraphs = 0; // paragraphs joined across a page break
};

// `pages`: each page's Markdown, in page order (failed pages: empty). Changed in place.
DocAssemblyStats assemble_document(std::vector<std::string> &pages);

}  // namespace hp
