#include "crops.h"

#include <algorithm>

namespace hp {
namespace {

float area(float x0, float y0, float x1, float y1) { return std::max(0.f, x1 - x0) * std::max(0.f, y1 - y0); }
float inter(const LayoutBox &a, const LayoutBox &b) {
  return area(std::max(a.x0, b.x0), std::max(a.y0, b.y0), std::min(a.x1, b.x1), std::min(a.y1, b.y1));
}

}  // namespace

Box4 margin_box(const std::vector<LayoutBox> &boxes, size_t i, float margin, int page_w, int page_h) {
  const LayoutBox &e = boxes[i];
  float l = e.x0 - margin, t = e.y0 - margin, r = e.x1 + margin, b = e.y1 + margin;
  const float ea = area(e.x0, e.y0, e.x1, e.y1);
  for (size_t k = 0; k < boxes.size(); ++k) {
    if (k == i) continue;
    const LayoutBox &o = boxes[k];
    const float oa = area(o.x0, o.y0, o.x1, o.y1), in = inter(e, o);
    if (in > 0.5f * oa || in > 0.5f * (ea + oa - in)) continue;  // inside the element, or the element itself again
    const bool hov = std::min(o.x1, e.x1) > std::max(o.x0, e.x0), vov = std::min(o.y1, e.y1) > std::max(o.y0, e.y0);
    if (hov && o.y1 <= e.y0 + 0.5f) t = std::max(t, std::min(o.y1 + 1.f, e.y0));
    if (hov && o.y0 >= e.y1 - 0.5f) b = std::min(b, std::max(o.y0 - 1.f, e.y1));
    if (vov && o.x1 <= e.x0 + 0.5f) l = std::max(l, std::min(o.x1 + 1.f, e.x0));
    if (vov && o.x0 >= e.x1 - 0.5f) r = std::min(r, std::max(o.x0 - 1.f, e.x1));
  }
  return {std::clamp(l, 0.f, static_cast<float>(page_w)), std::clamp(t, 0.f, static_cast<float>(page_h)),
          std::clamp(r, 0.f, static_cast<float>(page_w)), std::clamp(b, 0.f, static_cast<float>(page_h))};
}

}  // namespace hp
