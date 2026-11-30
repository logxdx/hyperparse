// Unit tests for the table-cell grid builder and the deskew estimate (src/table_cells.{h,cpp}).
// No GPU or model needed. Exit 1 on failure.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "table_cells.h"

using namespace hp;

namespace {

int failures = 0;

void check(bool ok, const std::string &what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }
}

// A 3-row table: header row with a colspan over the two value columns, a row-group label spanning
// rows 1-2, and one missing (undetected) cell that must come back as an empty filler cell.
void test_grid_spans() {
  std::vector<CellBox> b = {
      {0, 0, 100, 20, .9f},     // r0 c0  "Name"
      {100, 0, 300, 20, .9f},   // r0 c1-2 header group
      {0, 20, 100, 60, .9f},    // r1-2 c0 row group
      {100, 20, 200, 40, .9f},  // r1 c1
      {200, 20, 300, 40, .9f},  // r1 c2
      {100, 40, 200, 60, .9f},  // r2 c1   (r2 c2 not detected)
  };
  tn::Grid g;
  float filler = 0;
  const std::vector<int> src = build_grid(b, g, filler);
  check(g.n_rows == 3 && g.n_cols == 3, "grid 3x3, got " + std::to_string(g.n_rows) + "x" + std::to_string(g.n_cols));
  check(src.size() == 6, "all six boxes placed");
  bool group = false, head = false;
  for (const tn::GridCell &c : g.cells) {
    if (c.r0 == 1 && c.r1 == 2 && c.c0 == 0 && c.c1 == 0) group = true;
    if (c.r0 == 0 && c.c0 == 1 && c.c1 == 2) head = true;
  }
  check(group, "row-group cell spans rows 1-2");
  check(head, "header group spans columns 1-2");
  check(std::fabs(filler - 1.f / 7.f) < 1e-4f, "one filler cell out of seven, got " + std::to_string(filler));
  check(g.head_rows == std::vector<int>{0}, "header = row 0");
  const std::string html = g.to_html();
  check(html.find("colspan=\"2\"") != std::string::npos && html.find("rowspan=\"2\"") != std::string::npos,
        "html carries the spans: " + html);
}

// Overlapping duplicates: the stronger box (earlier in NMS order) keeps the slot.
void test_grid_conflict() {
  std::vector<CellBox> b = {{0, 0, 50, 20, .9f}, {50, 0, 100, 20, .9f}, {0, 0, 100, 20, .5f}};
  tn::Grid g;
  float filler = 0;
  const std::vector<int> src = build_grid(b, g, filler);
  check(src.size() == 2 && g.n_cols == 2, "spanning duplicate dropped");
}

// Horizontal text lines rotated by a known angle: the estimate undoes it (cv2 angle convention).
void test_skew() {
  const int w = 900, h = 600;
  for (const float deg : {-1.5f, -0.7f, 0.f, 1.2f}) {
    std::vector<uint8_t> img(static_cast<size_t>(w) * h, 255);
    // This map is cv2::getRotationMatrix2D(centre, deg) applied to the lines; the rotation that
    // undoes it (what skew_angle returns, the angle detect() rotates the crop by) is -deg.
    const double a = -deg * M_PI / 180.0;
    for (int line = 0; line < 14; ++line)
      for (int x = 60; x < 840; ++x)
        for (int t = 0; t < 4; ++t) {
          if ((x / 7) % 5 == 4) continue;  // word gaps
          const double y0 = 50 + line * 36 + t, cx = w / 2.0, cy = h / 2.0;
          const double xr = cx + (x - cx) * std::cos(a) - (y0 - cy) * std::sin(a);
          const double yr = cy + (x - cx) * std::sin(a) + (y0 - cy) * std::cos(a);
          const int xi = static_cast<int>(std::lround(xr)), yi = static_cast<int>(std::lround(yr));
          if (xi >= 0 && xi < w && yi >= 0 && yi < h) img[static_cast<size_t>(yi) * w + xi] = 0;
        }
    const float est = skew_angle(img, w, h, 3.f);
    check(std::fabs(est + deg) <= 0.25f, "skew " + std::to_string(deg) + " estimated " + std::to_string(est));
  }
}

// Ruling detection: a dense borderless table of numbers (glyph columns stacked tightly) has no
// vertical rules; the same text inside a full grid has its interior rules counted (frame excluded).
void test_rules() {
  const int w = 800, h = 600;
  auto table = [&](bool grid) {
    std::vector<uint8_t> img(static_cast<size_t>(w) * h, 255);
    for (int r = 0; r < 40; ++r)        // 40 rows, 14 px pitch, 10 px glyphs
      for (int c = 0; c < 5; ++c)       // 5 number columns
        for (int y = 20 + r * 14; y < 30 + r * 14; ++y)
          for (int x = 100 + c * 130; x < 160 + c * 130; ++x)
            if ((x / 3) % 2 == 0) img[static_cast<size_t>(y) * w + x] = 0;
    if (grid) {
      for (int c = 0; c <= 5; ++c)
        for (int y = 10; y < h - 10; ++y)
          for (int t = 0; t < 2; ++t) img[static_cast<size_t>(y) * w + 85 + c * 130 + t] = 0;
      for (int r = 0; r <= 40; r += 4)
        for (int x = 85; x < 737; ++x) img[static_cast<size_t>(16 + r * 14) * w + x] = 0;
    }
    return img;
  };
  int nv = 0, nh = 0;
  count_rules(table(false), w, h, nv, nh);
  check(nv == 0, "borderless table: no vertical rules, got " + std::to_string(nv));
  count_rules(table(true), w, h, nv, nh);
  check(nv >= 3, "ruled grid: interior vertical rules counted, got " + std::to_string(nv));
  check(nh >= 3, "ruled grid: horizontal rules counted, got " + std::to_string(nh));
}

}  // namespace

int main() {
  test_rules();
  test_grid_spans();
  test_grid_conflict();
  test_skew();
  if (failures) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("table_cells_test: ok\n");
  return 0;
}
