#include "crops.h"

#include <algorithm>
#include <cctype>
#include <tuple>

namespace hp {
namespace {

float area(float x0, float y0, float x1, float y1) { return std::max(0.f, x1 - x0) * std::max(0.f, y1 - y0); }
float inter(const LayoutBox &a, const LayoutBox &b) {
  return area(std::max(a.x0, b.x0), std::max(a.y0, b.y0), std::min(a.x1, b.x1), std::min(a.y1, b.y1));
}
std::string_view cls_of(const LayoutBox &b) {
  return b.cls >= 0 && b.cls < static_cast<int>(kDfineLabels.size()) ? kDfineLabels[b.cls] : std::string_view{};
}
bool is_table(const LayoutBox &b) { return cls_of(b) == "Table"; }
// Boxes that are never a caption or a note.
bool never_caption(const LayoutBox &b) {
  const std::string_view c = cls_of(b);
  return c == "Table" || c == "Picture" || c == "Chemical Structure" || c == "Stamp" || c == "Formula" ||
         c == "Page-header" || c == "Page-footer";
}

std::string_view skip_ws(std::string_view t) {
  while (!t.empty() && (t.front() == ' ' || t.front() == '\t')) t.remove_prefix(1);
  return t;
}
bool starts_with_ci(std::string_view t, std::string_view w) {
  if (t.size() < w.size()) return false;
  for (size_t i = 0; i < w.size(); ++i)
    if (std::tolower(static_cast<unsigned char>(t[i])) != w[i]) return false;
  return true;
}
// After a caption word: spaces, then a number-ish start (digit, roman / capital letter, Chinese numeral) or the end.
bool number_follows(std::string_view t) {
  t = skip_ws(t);
  if (t.empty()) return true;
  const unsigned char c = static_cast<unsigned char>(t.front());
  if (std::isdigit(c) || (c >= 'A' && c <= 'Z') || c == 'i' || c == 'v' || c == 'x' || c == 'l') return true;
  for (std::string_view n : {"一", "二", "三", "四", "五", "六", "七", "八", "九", "十"})
    if (t.starts_with(n)) return true;
  return false;
}

size_t u8_len(std::string_view s) {  // code points
  size_t n = 0;
  for (const char c : s) n += (static_cast<unsigned char>(c) & 0xC0) != 0x80;
  return n;
}

// A gap for a box that is not on that side.
constexpr float kFar = 1e9f;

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

bool nested_image(const std::vector<LayoutBox> &boxes, size_t i) {
  const LayoutBox &e = boxes[i];
  auto img = [](const LayoutBox &b) {
    const std::string_view c = cls_of(b);
    return c == "Picture" || c == "Chemical Structure" || c == "Stamp";
  };
  if (!img(e)) return false;
  const float ea = area(e.x0, e.y0, e.x1, e.y1);
  for (size_t k = 0; k < boxes.size(); ++k) {
    const LayoutBox &o = boxes[k];
    if (k == i || !img(o)) continue;
    const float oa = area(o.x0, o.y0, o.x1, o.y1);
    if (oa > ea && inter(e, o) >= 0.8f * ea) return true;
  }
  return false;
}

int caption_kind(std::string_view text) {
  std::string_view t = skip_ws(text);
  while (!t.empty() && t.front() == '*') t = skip_ws(t.substr(1));
  for (std::string_view w : {"(续表", "（续表", "续表", "續表", "(續表", "（續表"})
    if (t.starts_with(w)) return 1;
  struct Word {
    std::string_view w;
    int kind;
  };
  // Longer words first ("图表" before "图", "tab." before "tab").
  static constexpr Word kWords[] = {
      {"exhibit", 3}, {"图表", 3},     {"圖表", 3},    {"illustration", 2}, {"figure", 2}, {"diagram", 2},
      {"scheme", 2},  {"chart", 2},    {"graph", 2},   {"plate", 2},        {"photo", 2},  {"fig.", 2},
      {"fig", 2},     {"map", 2},      {"附图", 2},    {"图", 2},           {"圖", 2},     {"table", 1},
      {"tab.", 1},    {"tbl.", 1},     {"tbl", 1},     {"附表", 1},         {"表", 1}};
  for (const Word &w : kWords) {
    const bool ascii = static_cast<unsigned char>(w.w.front()) < 0x80;
    if (!(ascii ? starts_with_ci(t, w.w) : t.starts_with(w.w))) continue;
    std::string_view rest = t.substr(w.w.size());
    if (w.kind == 1 && starts_with_ci(t, "table") && rest.find("(cont") != std::string_view::npos) return 1;
    return number_follows(rest) ? w.kind : 0;
  }
  return 0;
}

bool note_like(std::string_view text) {
  const std::string_view t = skip_ws(text);
  if (t.empty()) return false;
  for (std::string_view w : {"notes", "note", "sources", "source", "data source", "abbreviations", "abbreviation"})
    if (starts_with_ci(t, w)) {
      const std::string_view rest = t.substr(w.size());
      return rest.empty() || !std::isalpha(static_cast<unsigned char>(rest.front()));
    }
  for (std::string_view w : {"*", "†", "‡", "§", "¶", "#", "¹", "²", "³", "⁴", "⁵", "注", "资料来源", "数据来源", "来源"})
    if (t.starts_with(w)) return true;
  const char c = t.front();
  if (c >= 'a' && c <= 'h' && t.size() > 1 && (t[1] == ' ' || t[1] == ')' || t[1] == '.')) return true;
  if (c == '(' && t.size() > 2 && t[2] == ')' && ((t[1] >= 'a' && t[1] <= 'h') || (t[1] >= '1' && t[1] <= '9')))
    return true;
  return false;
}

ElementLinks link_captions(const std::vector<LayoutBox> &boxes, size_t i, const std::vector<std::string> &box_text,
                           int page_w, int page_h) {
  ElementLinks out;
  out.element = static_cast<int>(i);
  const LayoutBox &e = boxes[i];
  const float W = static_cast<float>(page_w), H = static_cast<float>(page_h);
  const int own = is_table(e) ? 1 : 2, other = own == 1 ? 2 : 1;
  auto hov = [&](const LayoutBox &o) {
    return std::min(o.x1, e.x1) - std::max(o.x0, e.x0) > 0.3f * std::min(o.x1 - o.x0, e.x1 - e.x0);
  };
  auto vov = [&](const LayoutBox &o) {
    return std::min(o.y1, e.y1) - std::max(o.y0, e.y0) > 0.5f * std::min(o.y1 - o.y0, e.y1 - e.y0);
  };
  auto text = [&](int k) -> const std::string & {
    static const std::string none;
    return k < static_cast<int>(box_text.size()) ? box_text[k] : none;
  };
  // Boxes above / below (overlapping horizontally) and beside (overlapping vertically), nearest first.
  std::vector<std::pair<float, int>> above, below, beside;
  for (size_t k = 0; k < boxes.size(); ++k) {
    const LayoutBox &o = boxes[k];
    if (k == i || never_caption(o)) continue;
    if (hov(o)) {
      if (o.y1 <= e.y0 + 0.02f * H && o.y0 < e.y0) above.push_back({e.y0 - o.y1, static_cast<int>(k)});
      else if (o.y0 >= e.y1 - 0.02f * H && o.y1 > e.y1) below.push_back({o.y0 - e.y1, static_cast<int>(k)});
    } else if (vov(o)) {
      const float g = o.x0 >= e.x1 - 2 ? o.x0 - e.x1 : (o.x1 <= e.x0 + 2 ? e.x0 - o.x1 : kFar);
      if (g < 0.05f * W) beside.push_back({g, static_cast<int>(k)});
    }
  }
  std::ranges::sort(above);
  std::ranges::sort(below);
  std::ranges::sort(beside);
  // 2: starts like a caption of the element's kind; 1: a Caption box naming no other kind; 0: not a caption.
  auto score = [&](int k) {
    const int ck = caption_kind(text(k));
    if (ck == own || ck == 3) return 2;
    if (ck == other) return 0;
    return cls_of(boxes[k]) == "Caption" ? 1 : 0;
  };
  // The nearest box on a side, stepping over short boxes in front of it ("(a)", axis labels): up to 4.
  auto first = [&](const std::vector<std::pair<float, int>> &side) {
    std::vector<std::pair<float, int>> v;
    for (const auto &p : side) {
      v.push_back(p);
      if (u8_len(text(p.second)) > 25 || score(p.second) == 2 || v.size() >= 4) break;
    }
    return v;
  };
  std::tuple<int, int, float> best{0, 0, 0.f};
  int cap = -1;
  for (int s = 0; s < 3; ++s) {
    const auto &side = s == 0 ? above : s == 1 ? below : beside;
    for (const auto &[gap, k] : first(side)) {
      if (gap > 0.08f * H) break;
      int sc = score(k);
      if (s == 2 && cls_of(boxes[k]) != "Caption" && sc < 2) sc = 0;  // beside: a Caption box or a numbered caption
      const int pref = s == 2 ? 0 : ((own == 1) == (s == 0) ? 2 : 1);  // tables: caption above; figures: below
      const std::tuple<int, int, float> key{sc, pref, -gap};
      if (sc && (cap < 0 || key > best)) best = key, cap = k;
    }
  }
  if (cap >= 0) {
    out.captions.push_back(cap);
    // Caption boxes right beside / under it are the rest of the caption ("表 8-6" and its title).
    const LayoutBox &cb = boxes[cap];
    const bool up = cb.y1 <= e.y0 + 0.02f * H;
    for (size_t k = 0; k < boxes.size(); ++k) {
      const LayoutBox &o = boxes[k];
      if (static_cast<int>(k) == cap || k == i || cls_of(o) != "Caption" || (o.y1 <= e.y0 + 0.02f * H) != up) continue;
      const bool v = std::min(o.y1, cb.y1) - std::max(o.y0, cb.y0) > 0.5f * std::min(o.y1 - o.y0, cb.y1 - cb.y0);
      const float hgap = std::max(o.x0 - cb.x1, cb.x0 - o.x1), vgap = std::max(o.y0 - cb.y1, cb.y0 - o.y1);
      if ((v && hgap < 0.05f * W) || (hov(o) && vgap >= 0 && vgap < 0.015f * H)) out.captions.push_back(static_cast<int>(k));
    }
  }
  if (own == 1) {  // a table's notes: right below it (and below a caption under it), one after another
    float start = e.y1;
    for (int c : out.captions)
      if (boxes[c].y0 >= e.y1 - 0.02f * H) start = std::max(start, boxes[c].y1);
    std::vector<std::pair<float, int>> v;
    for (const auto &[g, k] : below)
      if (std::ranges::find(out.captions, k) == out.captions.end()) v.push_back({boxes[k].y0, k});
    std::ranges::sort(v);
    float last = start;
    for (const auto &[y0, k] : v) {
      if (y0 < start - 2) continue;
      if (y0 - last > 0.04f * H) break;
      const std::string_view c = cls_of(boxes[k]);
      if (!(c == "Footnote" || (c == "Text" && note_like(text(k))))) break;
      out.notes.push_back(k);
      last = boxes[k].y1;
      if (out.notes.size() >= 4) break;
    }
  }
  return out;
}

Box4 caption_search_box(const std::vector<LayoutBox> &boxes, size_t i, int page_w, int page_h) {
  const LayoutBox &e = boxes[i];
  const float W = static_cast<float>(page_w), H = static_cast<float>(page_h);
  Box4 s = margin_box(boxes, i, std::max(4.f, 0.01f * W), page_w, page_h);
  auto add = [&](const LayoutBox &o) {
    s = {std::min(s[0], o.x0 - 4), std::min(s[1], o.y0 - 4), std::max(s[2], o.x1 + 4), std::max(s[3], o.y1 + 4)};
  };
  for (size_t k = 0; k < boxes.size(); ++k) {
    const LayoutBox &o = boxes[k];
    if (k == i || never_caption(o)) continue;
    const bool h = std::min(o.x1, e.x1) - std::max(o.x0, e.x0) > 0.3f * std::min(o.x1 - o.x0, e.x1 - e.x0);
    const bool v = std::min(o.y1, e.y1) - std::max(o.y0, e.y0) > 0.5f * std::min(o.y1 - o.y0, e.y1 - e.y0);
    const float up = e.y0 - o.y1, down = o.y0 - e.y1;
    const float side = o.x0 >= e.x1 - 2 ? o.x0 - e.x1 : (o.x1 <= e.x0 + 2 ? e.x0 - o.x1 : kFar);
    const bool near = (h && ((up >= -0.02f * H && up <= 0.10f * H) || (down >= -0.02f * H && down <= (is_table(e) ? 0.20f : 0.10f) * H))) ||
                      (v && side < 0.05f * W);
    if (near) add(o);
  }
  return {std::clamp(s[0], 0.f, W), std::clamp(s[1], 0.f, H), std::clamp(s[2], 0.f, W), std::clamp(s[3], 0.f, H)};
}

}  // namespace hp
