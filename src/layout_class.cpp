#include "layout_class.h"

#include <algorithm>
#include <cmath>

namespace hp {

Role dfine_role(int cls) {
  static constexpr std::array<Role, 12> k = {Role::kCaption, Role::kFootnote,   Role::kFormula, Role::kText,
                                             Role::kPageFooter, Role::kPageHeader, Role::kPicture, Role::kTitle,
                                             Role::kTable,   Role::kCode,       Role::kStamp,   Role::kChem};
  return cls >= 0 && cls < 12 ? k[static_cast<size_t>(cls)] : Role::kText;
}

Role pp_role(int pp_cls, float cy, float page_h) {
  static constexpr std::array<Role, 25> k = {
      Role::kAbstract,   Role::kCode,       Role::kText,          Role::kChart,       Role::kText,
      Role::kFormula,    Role::kDocTitle,   Role::kCaption,       Role::kPageFooter,  Role::kPageFooter,
      Role::kFootnote,   Role::kFormulaNumber, Role::kPageHeader, Role::kPageHeader,  Role::kPicture,
      Role::kInlineFormula, Role::kPageFooter, Role::kTitle,      Role::kReference,   Role::kRefEntry,
      Role::kStamp,      Role::kTable,      Role::kText,          Role::kText,        Role::kNote};
  if (pp_cls < 0 || pp_cls >= 25) return Role::kText;
  if (kPPLabels[static_cast<size_t>(pp_cls)] == "number") return cy < 0.5f * page_h ? Role::kPageHeader : Role::kPageFooter;
  return k[static_cast<size_t>(pp_cls)];
}

std::string_view label_of(const LayoutBox &b) {
  if (b.pp_cls >= 0 && b.pp_cls < 25) return kPPLabels[static_cast<size_t>(b.pp_cls)];
  return b.cls >= 0 && b.cls < 12 ? kDfineLabels[static_cast<size_t>(b.cls)] : std::string_view{};
}

std::string_view core_label(const LayoutBox &b) {
  if (b.pp_cls >= 0 && b.pp_cls < 25) return kPPLabels[static_cast<size_t>(b.pp_cls)];
  return b.cls >= 0 && b.cls < 12 ? kDfineToPP[static_cast<size_t>(b.cls)] : std::string_view("text");
}

namespace {
float seg_dist(float px, float py, const std::array<float, 2> &a, const std::array<float, 2> &b) {
  const float vx = b[0] - a[0], vy = b[1] - a[1], wx = px - a[0], wy = py - a[1];
  const float l2 = vx * vx + vy * vy;
  const float t = l2 > 0 ? std::clamp((wx * vx + wy * vy) / l2, 0.f, 1.f) : 0.f;
  const float dx = wx - t * vx, dy = wy - t * vy;
  return std::sqrt(dx * dx + dy * dy);
}
}  // namespace

bool LayoutBox::contains(float x, float y) const {
  if (x < x0 || x > x1 || y < y0 || y > y1) return false;
  if (!shaped || poly.size() < 3) return true;
  bool in = false;
  for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
    const auto &a = poly[i], &b = poly[j];
    if ((a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) in = !in;
  }
  if (in) return true;
  for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++)
    if (seg_dist(x, y, poly[j], poly[i]) <= tol) return true;
  return false;
}

}  // namespace hp
