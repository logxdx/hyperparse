#include "tablenet/page.h"

#include <chrono>
#include <cmath>
#include <limits>
#include <optional>

#include "table_dump.h"
#include "tablenet/text.h"

namespace hp::tn {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// The rotated reading direction (1..3) carrying at least 60% of a text-layer page's characters.
std::optional<int> main_rotation(const PageInput &in) {
  if (in.ocr) return std::nullopt;
  size_t by_q[4] = {0, 0, 0, 0}, total = 0;
  for (const Unit &u : in.units) {
    size_t c = 0;
    for (char32_t ch : utf32(u.text)) c += !is_whitespace(ch);
    by_q[u.q & 3] += c;
    total += c;
  }
  for (int q = 1; q < 4; ++q)
    if (total > 0 && by_q[q] * 10 >= total * 6) return q;
  return std::nullopt;
}

// Ruling lines in reading direction q's frame (a quarter turn swaps horizontal and vertical).
Rules rotate_rules(const Rules &r, int q, double w, double h) {
  Rules out;
  std::vector<std::array<double, 4>> segs;
  for (const auto &s : r.h) segs.push_back({s[1], s[0], s[2], s[0]});
  for (const auto &s : r.v) segs.push_back({s[0], s[1], s[0], s[2]});
  for (const auto &sg : segs) {
    const auto b = to_frame(sg, q, w, h);
    const auto b0 = static_cast<float>(b[0]), b1 = static_cast<float>(b[1]), b2 = static_cast<float>(b[2]),
               b3 = static_cast<float>(b[3]);
    if (std::abs(b3 - b1) <= std::abs(b2 - b0)) out.h.push_back({(b1 + b3) / 2.f, std::min(b0, b2), std::max(b0, b2)});
    else out.v.push_back({(b0 + b2) / 2.f, std::min(b1, b3), std::max(b1, b3)});
  }
  return out;
}

// The image-branch page turned into reading direction q's frame.
PageImage rotate_image(const PageImage &im, int q) {
  const int w = im.w, h = im.h;
  PageImage out;
  out.w = q % 2 == 1 ? h : w;
  out.h = q % 2 == 1 ? w : h;
  out.k = im.k;
  out.px.assign(static_cast<size_t>(out.w) * out.h, 255);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      int nx, ny;
      if (q == 1) nx = h - 1 - y, ny = x;
      else if (q == 2) nx = w - 1 - x, ny = h - 1 - y;
      else nx = y, ny = w - 1 - x;
      out.px[static_cast<size_t>(ny) * out.w + nx] = im.px[static_cast<size_t>(y) * w + x];
    }
  return out;
}

std::vector<Table> run_framed(TableNet &net, const std::vector<Unit> &units, double w, double h, const Rules &rules,
                              const PageImage &img, cudaStream_t stream, PageStats *stats) {
  const size_t n = units.size();
  size_t chars = 0;
  for (const Unit &u : units) chars += char_count(u.text);
  if (n < 2 || n > kMaxUnits || chars < 20) return {};
  auto t = Clock::now();
  const std::vector<float> feats = unit_features(units, w, h, &rules);
  std::vector<std::array<float, 4>> ubox;
  ubox.reserve(n);
  for (const Unit &u : units)
    ubox.push_back({static_cast<float>(u.pbox[0]), static_cast<float>(u.pbox[1]), static_cast<float>(u.pbox[2]),
                    static_cast<float>(u.pbox[3])});  // as features.cpp f32box
  // The model's canvas: the (turned) 1024 page image area-resampled to the plan's side (v1.5: 768), as liteparse.
  const PageImage sized = to_side(img, net.side());
  const ImgInput ii = image_boxes(sized, units, net.side());
  if (stats) stats->features_ms += ms_since(t), stats->units += static_cast<int>(n);
  t = Clock::now();
  // Pair rule features and the image canvas are built on the GPU (TableNet::forward).
  Logits l = net.forward(feats, static_cast<int>(n), ubox, rules, sized, ii, stream);
  if (stats) stats->net_ms += ms_since(t);
  t = Clock::now();
  std::vector<bool> minor(n);
  for (size_t i = 0; i < n; ++i) minor[i] = units[i].minor;
  mask_minor(l, minor);
  std::vector<DUnit> du;
  du.reserve(n);
  for (const Unit &u : units) du.push_back({u.bx, u.text, u.h});
  std::vector<Table> out;
  nlohmann::json dump;  // HP_TABLE_DUMP: units, their probabilities and links, decoded tables
  const bool dumping = tdump::enabled();
  auto sig = [](float x) { return 1.f / (1.f + std::exp(-x)); };
  if (dumping) {
    dump["page_w"] = w, dump["page_h"] = h;
    for (size_t i = 0; i < n; ++i)
      dump["units"].push_back({{"pbox", units[i].pbox}, {"text", units[i].text}, {"minor", static_cast<bool>(minor[i])},
                               {"in_table", sig(l.node_at(static_cast<int>(i), 0))},
                               {"header", sig(l.node_at(static_cast<int>(i), 1))}});
    // Links between likely table units (in_table >= 0.5): same table / row / column / cell over 0.5.
    static constexpr const char *kHead[] = {"same_table", "same_row", "same_col", "same_cell"};
    std::vector<int> tab;
    for (size_t i = 0; i < n; ++i)
      if (sig(l.node_at(static_cast<int>(i), 0)) >= 0.5f) tab.push_back(static_cast<int>(i));
    for (int k = 0; k < std::min(l.n_pair, 4); ++k) {
      nlohmann::json edges = nlohmann::json::array();
      for (size_t a = 0; a < tab.size(); ++a)
        for (size_t b = a + 1; b < tab.size(); ++b) {
          const float p = sig(l.pair_at(k, tab[a], tab[b]));
          if (p > 0.5f) edges.push_back({tab[a], tab[b], std::round(p * 1000.f) / 1000.f});
        }
      dump[kHead[k]] = std::move(edges);
    }
  }
  for (std::vector<int> g : decode_tables(du, l)) {
    std::erase_if(g, [&](int i) { return minor[i]; });
    if (g.size() < 2) continue;
    Grid grid = decode_grid(du, g, l);
    // one column is a list, not a table; tables of contents, charts and multi-column prose read
    // as grids are no tables either
    const char *drop = grid.n_cols < 2 ? "one column" : grid.is_toc() ? "table of contents" : grid.is_chart() ? "chart"
                       : grid.is_prose() ? "prose" : nullptr;
    if (dumping) {
      nlohmann::json cells = nlohmann::json::array();
      for (const GridCell &c : grid.cells)
        cells.push_back({{"r0", c.r0}, {"c0", c.c0}, {"r1", c.r1}, {"c1", c.c1}, {"text", c.text}, {"bx", c.bx}});
      dump["tables"].push_back({{"units", g}, {"n_rows", grid.n_rows}, {"n_cols", grid.n_cols},
                                {"head_rows", grid.head_rows}, {"cells", cells}, {"dropped", drop ? drop : ""}});
    }
    if (drop) continue;
    constexpr double inf = std::numeric_limits<double>::infinity();
    std::array<double, 4> b{inf, inf, -inf, -inf};
    for (int i : g) {
      const auto &p = units[i].pbox;
      b = {std::min(b[0], p[0]), std::min(b[1], p[1]), std::max(b[2], p[2]), std::max(b[3], p[3])};
    }
    out.push_back({b, std::move(g), std::move(grid)});
  }
  if (dumping) tdump::write_json("p" + std::to_string(tdump::page() + 1) + "_layoutnet.json", dump);
  if (stats) stats->decode_ms += ms_since(t);
  return out;
}

}  // namespace

std::vector<Table> run_page(TableNet &net, const PageInput &in, cudaStream_t stream, PageStats *stats) {
  if (in.units.size() < 2 || in.units.size() > kMaxUnits || in.grey.empty()) return {};
  const Rules rules = detect_rules(in.grey, in.px_w, in.px_h, in.px_per_pt);
  const PageImage img = page_image(in.grey, in.px_w, in.px_h, in.px_per_pt);
  const std::optional<int> rq = main_rotation(in);
  if (!rq) return run_framed(net, in.units, in.w, in.h, rules, img, stream, stats);
  // A page whose text mostly runs in one rotated direction is turned upright first; every box
  // comes back to the page afterwards.
  const int q = *rq;
  std::vector<Unit> upright = in.units;
  for (Unit &u : upright) u.pbox = to_frame(u.pbox, q, in.w, in.h);
  const double fw = q % 2 == 1 ? in.h : in.w, fh = q % 2 == 1 ? in.w : in.h;
  std::vector<Table> tables =
      run_framed(net, upright, fw, fh, rotate_rules(rules, q, in.w, in.h), rotate_image(img, q), stream, stats);
  for (Table &t : tables) {
    t.bbox = from_frame(t.bbox, q, in.w, in.h);
    for (GridCell &c : t.grid.cells) c.bx = from_frame(c.bx, q, in.w, in.h);
  }
  return tables;
}

}  // namespace hp::tn
