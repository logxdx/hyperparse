// hyperparse_cpu: the CPU build (cmake -DHP_CPU_ONLY=ON). No CUDA, no TensorRT, no models: born-digital PDFs
// from their text layer only. Per page: the text layer (text_layer.h: native words, styles, TeX / OpenType math
// as LaTeX, tex_math.h), its items merged into lines and assembled by the same assemble_page as the GPU build,
// with no layout regions and no OrderNet (XY-cut reading order); then the document pass (doc_assembly.h).
// What the GPU build reads from pixels is left out and marked: pages without a usable text layer (scans,
// garbled fonts) and the parts of a page that need OCR (images with text, garbled items) - an HTML comment
// says so in the Markdown. No layout model means no tables, figures or display-formula LaTeX from crops.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <fpdfview.h>

#include "assemble.h"
#include "doc_assembly.h"
#include "text_layer.h"
#include "core/common/log/logger.h"

namespace {

constexpr const char *kUsage =
    "hyperparse_cpu: born-digital PDF -> Markdown from the text layer only (CPU build: no GPU, no models)\n"
    "\n"
    "usage: hyperparse_cpu [--md FILE] [--pages A-B] [--log-level L] in.pdf\n"
    "\n"
    "  --md FILE     Markdown of the whole document (default, or FILE -: standard output)\n"
    "  --pages A-B   only pages A..B (1-based, inclusive; A alone for one page)\n"
    "\n"
    "%s"
    "\n"
    "Text, inline styles, headings by size, lists and math (TeX and OpenType math fonts -> LaTeX) come from the\n"
    "PDF's text layer. Pages or regions that need OCR (scans, text in images, broken fonts) are not read: the\n"
    "Markdown marks them with an HTML comment. The GPU build (hyperparse) reads those and adds layout-based\n"
    "tables, figures and display-formula LaTeX.\n";

struct Args {
  std::string in, md;
  int first = 1, last = 1 << 30;
};

Args parse_args(int argc, char **argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(k + " needs a value");
      return argv[++i];
    };
    if (k == "-h" || k == "--help") {
      std::printf(kUsage, hp::core::log::kUsage);
      std::exit(0);
    } else if (k == "--md") {
      a.md = next();
    } else if (k == "--pages") {
      const std::string v = next();
      const size_t dash = v.find('-');
      a.first = std::stoi(v.substr(0, dash));
      a.last = dash == std::string::npos ? a.first : std::stoi(v.substr(dash + 1));
      if (a.first < 1 || a.last < a.first) throw std::runtime_error("--pages A-B with 1 <= A <= B");
    } else if (k == "--quiet" || k == "-q") {
      hp::core::log::set_level(hp::core::log::Level::Warning);
    } else if (k == "--verbose" || k == "-v") {
      hp::core::log::set_level(hp::core::log::Level::Debug);
    } else if (k == "--log-level") {
      hp::core::log::set_level_flag(next());
    } else if (k == "--log-format") {
      hp::core::log::set_format_flag(next());
    } else if (!k.empty() && k[0] == '-') {
      throw std::runtime_error("unknown option " + k + " (--help)");
    } else if (a.in.empty()) {
      a.in = k;
    } else {
      throw std::runtime_error("one input PDF only");
    }
  }
  if (a.in.empty()) {
    std::fputs(kUsage, stderr);
    std::exit(2);
  }
  return a;
}

// A loaded document; reloaded from the bytes when a page must be turned upright (turn_page edits the document).
struct Doc {
  std::vector<char> bytes;
  FPDF_DOCUMENT doc = nullptr;
  std::map<int, int> turns;  // page -> quarter turns applied
  void load() {
    if (doc) FPDF_CloseDocument(doc);
    doc = FPDF_LoadMemDocument(bytes.data(), static_cast<int>(bytes.size()), nullptr);
    if (!doc) throw std::runtime_error("not a PDF, or encrypted");
    for (const auto &[pg, cw] : turns) hp::turn_page(doc, pg, cw);
  }
  ~Doc() {
    if (doc) FPDF_CloseDocument(doc);
  }
};

}  // namespace

int main(int argc, char **argv) try {
  const Args a = parse_args(argc, argv);
  Doc d;
  {
    std::ifstream f(a.in, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + a.in);
    d.bytes.assign(std::istreambuf_iterator<char>(f), {});
  }
  FPDF_LIBRARY_CONFIG cfg{};
  cfg.version = 2;
  FPDF_InitLibraryWithConfig(&cfg);
  d.load();
  const int n = FPDF_GetPageCount(d.doc);
  const int first = std::min(a.first, n), last = std::min(a.last, n);
  std::vector<std::string> pages;
  int native = 0, partial = 0, skipped = 0;
  for (int p = first - 1; p <= last - 1; ++p) {
    hp::PageText pt = hp::extract_page_text(d.doc, p);
    // A page whose text runs sideways (a landscape table on a portrait page): read it turned upright.
    if (const int turn = hp::upright_turn(pt)) {
      d.turns[p] = turn;
      d.load();
      pt = hp::extract_page_text(d.doc, p);
    }
    hp::PageText raw = pt;  // before route_page marks the items an OCR'd page replaces
    const hp::Route rt = hp::route_page(pt);
    std::string note;
    if (rt.kind == hp::kFullOcr) {
      // The GPU build OCRs these pages whole. Two of its reasons leave a text layer worth reading here: little
      // text (images may hold more) and a scan's hidden OCR layer (the scanner's reading, not hp's).
      const bool readable = !(rt.reasons & ~(hp::kSparseText | hp::kInvisibleLayer)) &&
                            std::any_of(raw.items.begin(), raw.items.end(), [](const hp::TextItem &it) { return !it.unusable; });
      if (!readable) {
        ++skipped;
        pages.push_back("<!-- needs OCR (" + hp::reasons_str(rt.reasons) + "): not read by the CPU build -->");
        continue;
      }
      ++partial;
      for (hp::TextItem &it : raw.items) it.dropped = it.unusable;
      pt = std::move(raw);
      note = (rt.reasons & hp::kInvisibleLayer)
                 ? "<!-- scanned page: text from the PDF's hidden OCR layer, not read again by the CPU build -->\n\n"
                 : "<!-- little text: images on this page may hold more, not read by the CPU build -->\n\n";
    } else if (rt.kind == hp::kPartial) {
      ++partial;
      note = "<!-- parts need OCR (" + hp::reasons_str(rt.reasons) + "): not read by the CPU build -->\n\n";
    } else {
      ++native;
    }
    // Page px as the GPU build lays a text-only page out: at most 150 DPI, the long side at most 960 px.
    const float long_pt = std::max(std::max(pt.w_pt, pt.h_pt), 1.f);
    const float k = std::min(150.f, 960.f * 72.f / long_pt) / 72.f;
    std::vector<hp::PageLine> items;
    for (const hp::TextItem &it : pt.items) {
      if (it.dropped) continue;
      items.push_back({it.text, it.box.x0 * k, it.box.y0 * k, it.box.x1 * k, it.box.y1 * k, 1.f, false});
      if (it.style) items.back().styles.push_back({0, static_cast<uint32_t>(it.text.size()), it.style});
    }
    std::vector<hp::PageLine> lines = hp::merge_into_lines(items);
    const int w = static_cast<int>(pt.w_pt * k + 0.5f), h = static_cast<int>(pt.h_pt * k + 0.5f);
    // The V4 path: with no regions, every line is "in no region", and consecutive lines (stacked, overlapping
    // across, under 0.8 line heights apart) form text regions; short bold / tall text regions are headings.
    hp::AssembledPage page = hp::assemble_page(p, w, h, {}, items, std::move(lines), {}, {}, nullptr, nullptr, {}, true);
    pages.push_back(note + page.markdown);
  }
  const hp::DocAssemblyStats ds = hp::assemble_document(pages);
  std::string out;
  for (size_t i = 0; i < pages.size(); ++i)
    out += "<!-- page " + std::to_string(first + static_cast<int>(i)) + " -->\n\n" + pages[i] + "\n\n";
  if (a.md.empty() || a.md == "-") {
    std::fwrite(out.data(), 1, out.size(), stdout);
  } else {
    std::ofstream md(a.md, std::ios::binary);
    md << out;
    if (!md) throw std::runtime_error("cannot write " + a.md);
  }
  HP_LOG_INFO("parse", std::format("{} pages", pages.size()), "file", a.in, "text_layer", native, "partly",
                partial, "need_ocr_skipped", skipped, "furniture_blocks_left_out", ds.furniture_blocks,
                "paragraphs_joined_across_pages", ds.joined_paragraphs);
  FPDF_CloseDocument(d.doc);
  d.doc = nullptr;
  FPDF_DestroyLibrary();
  return 0;
} catch (const std::exception &e) {
  HP_LOG_ERROR("cli", e.what());
  return 1;
}
