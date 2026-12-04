// first_page_bench <pdf> [page...]: CPU cost of a render worker's pages, in order, in one fresh process
// (PDFium init, document load, text layer + routing, render at 150 DPI). Shows the first-use costs a fresh worker
// pays. No GPU.
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "pdf_render.h"
#include "text_layer.h"
#include "core/pdf/pdf_text_layer.h"

using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

int main(int argc, char **argv) {
  if (argc < 2) return 2;
  std::ifstream f(argv[1], std::ios::binary);
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), {});
  auto t = Clock::now();
  hp::core::pdf::ensure_pdfium_initialized();
  std::printf("init %.1f ms\n", ms(t));
  if (std::getenv("WARM")) {
    t = Clock::now();
    hp::warm_pdfium_fonts();
    std::printf("warm %.1f ms\n", ms(t));
  }
  t = Clock::now();
  hp::PdfRaster r(bytes.data(), bytes.size());
  std::printf("load %.1f ms, %d pages\n", ms(t), r.page_count());
  std::vector<int> pages;
  for (int i = 2; i < argc; ++i) pages.push_back(std::stoi(argv[i]));
  if (pages.empty()) pages = {0, 1, 0};
  std::vector<uint8_t> px;
  for (int p : pages) {
    t = Clock::now();
    hp::PageText pt = hp::extract_page_text(r.doc(), p);
    const double te = ms(t);
    t = Clock::now();
    hp::Route rt = hp::route_page(pt);
    const double tr = ms(t);
    int w = 0, h = 0;
    r.page_size_px(p, 150.f, w, h);
    px.resize(static_cast<size_t>(w) * h * 3);
    t = Clock::now();
    r.render_bgr(p, px.data(), w, h);
    const double tren = ms(t);
    uint64_t hsh = 1469598103934665603ull;  // FNV-1a of the pixels and the text layer
    for (uint8_t c : px) hsh = (hsh ^ c) * 1099511628211ull;
    for (const auto &it : pt.items) for (char c : it.text) hsh = (hsh ^ static_cast<uint8_t>(c)) * 1099511628211ull;
    std::printf("page %d: text %.1f ms, route %.1f ms (kind %d), render %.1f ms, hash %016llx\n", p, te, tr, rt.kind, tren,
                static_cast<unsigned long long>(hsh));
  }
}
