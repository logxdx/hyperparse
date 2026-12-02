#pragma once
// Crop boxes for extracted regions (--extract, extract=): what a reader (a person, a VLM) gets as the image of a
// table / figure / formula.
//
// margin_box: the layout box plus a margin, each side stopping short of the next layout box beside it. D-FINE's
// boxes are often a little tight; a plain margin fixes that but slices neighbouring text into the crop.
// OmniDocBench (1651 pages), crops holding >= 97% of the element / crops cutting into another element:
//   exact box          tables 97.1% / 1.7%    figures 91.6% / 2.7%
//   1% plain margin           100% / 23%             99.4% / 17%
//   1% stopping margin       99.7% / 4.3%            99.4% / 4.2%

#include <array>
#include <vector>

#include "dfine_layout.h"

namespace hp {

using Box4 = std::array<float, 4>;  // x0, y0, x1, y1 (page px)

// Box `i` of `boxes` grown by up to `margin` px per side, each side stopping before the nearest layout box it
// would run into (boxes mostly inside box i - its own text, a sub-figure - do not stop it); clamped to the page.
Box4 margin_box(const std::vector<LayoutBox> &boxes, size_t i, float margin, int page_w, int page_h);

}  // namespace hp
