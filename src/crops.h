#pragma once
// Crops and captions of a page's elements (tables, figures, formulas): what a reader (a person, a VLM) gets as the
// image of an element, and which caption / notes belong to it.
//
// margin_box: the layout box plus a margin, each side stopping short of the next layout box beside it. D-FINE's
// boxes are often a little tight; a plain margin fixes that but slices neighbouring text into the crop.
// OmniDocBench (1651 pages), crops holding >= 97% of the element / crops cutting into another element:
//   exact box          tables 97.1% / 1.7%    figures 91.6% / 2.7%
//   1% plain margin           100% / 23%             99.4% / 17%
//   1% stopping margin       99.7% / 4.3%            99.4% / 4.2%
//
// link_captions: a table's / figure's caption is the nearest box above, below or beside it (within 8% of the page
// height) that is a Caption box or starts like a caption of its kind ("Table 3", "Fig. 2", "图表 5", "续表");
// short boxes in front of it ("(a)", axis labels) are stepped over; Caption boxes right next to it join it (a
// number and a title in two boxes). A table's notes are the Footnote boxes, or Text boxes reading like notes
// ("Note:", "Source:", "*", "a ", "注："), right below it (after a caption below). OmniDocBench, against its
// caption relations (precision counting the captions it leaves unrelated):
//   table captions  precision 92%, recall 80%     figure captions  precision 73%, recall 58%
//   table notes     precision 76%, recall 63%
// Unnumbered captions D-FINE labels Text are not found (taking short lines next to the element: recall +8,
// precision -15 to -21 points); a plain wider margin is no substitute (5%: 88% / 56% of captions in the crop,
// 46% / 64% of crops cutting into other text).

#include <array>
#include <string>
#include <string_view>
#include <vector>

#include "dfine_layout.h"

namespace hp {

using Box4 = std::array<float, 4>;  // x0, y0, x1, y1 (page px)

// Box `i` of `boxes` grown by up to `margin` px per side, each side stopping before the nearest layout box it
// would run into (boxes mostly inside box i - its own text, a sub-figure - do not stop it); clamped to the page.
Box4 margin_box(const std::vector<LayoutBox> &boxes, size_t i, float margin, int page_w, int page_h);

// An image box (Picture, Chemical Structure, Stamp) lying >= 80% inside a larger image box: a panel of a figure
// D-FINE also found whole. It gets no crop, link or caption of its own; the whole figure has them.
bool nested_image(const std::vector<LayoutBox> &boxes, size_t i);

// Caption-like start of a text: 1 a table's ("Table 2", "Tab. 3", "表 4", "续表"), 2 a figure's ("Figure 1",
// "Fig. 2", "图 3", "Chart 4"), 3 either ("Exhibit 5", "图表 6"), 0 none.
int caption_kind(std::string_view text);
// Starts like a table note: "Note", "Source", "Abbreviations", "*", "†", "a ", "(a)", "注", "资料来源", ...
bool note_like(std::string_view text);

struct ElementLinks {
  int element = -1;            // layout index of the table / figure
  std::vector<int> captions;   // layout indices, the caption box first
  std::vector<int> notes;      // layout indices, top to bottom
};

// The caption and notes of table / figure box `i`. `box_text`: each layout box's text (its lines, top to bottom).
ElementLinks link_captions(const std::vector<LayoutBox> &boxes, size_t i, const std::vector<std::string> &box_text,
                           int page_w, int page_h);

// Where link_captions may look for box i's caption / notes (geometry only, before the text is known): the crop
// copied from the page must hold them, and is trimmed once they are known.
Box4 caption_search_box(const std::vector<LayoutBox> &boxes, size_t i, int page_w, int page_h);

}  // namespace hp
