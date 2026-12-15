// hyperparse: command-line client of hp::Engine. Options: kUsage below.
//
// Models: --models DIR (or env HP_MODELS), else the Hugging Face cache plus
// engines built on first use (model_store.h); --prepare-models only does that.
//
// The models load on demand during the parse (the first pages pay the load), which is about 0.5 s
// faster per run than warming up first; --warmup loads and warms them before the timed parse, so the
// reported pages/s is steady-state throughput.

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "doc_assembly.h"
#include "engine_build.h"
#include "engine.h"
#include "model_store.h"
#include "page_json.h"
#include "core/common/log/logger.h"

namespace {

namespace fs = std::filesystem;

constexpr const char *kUsage =
    "usage: hyperparse <in.pdf> [options]\n"
    "       hyperparse --prepare-models [--models DIR] [--layout-model M] [--ocr-model M] [--no-formula]\n"
    "                  [--no-tables] [--no-ordernet] [--no-scripts] [--ocr none]\n"
    "\n"
    "Parses a PDF on the GPU into layout regions, text lines, tables, formulas (LaTeX) and\n"
    "Markdown. With neither --md nor --json the Markdown goes to standard output; progress and a\n"
    "summary always go to stderr (--log-level).\n"
    "\n"
    "Output (FILE - is standard output):\n"
    "  --md FILE              Markdown of the whole document (default: standard output)\n"
    "  --json FILE            one JSON object per page (layout, lines, formulas, tables, order);\n"
    "                         --json - alone prints the JSON instead of the Markdown\n"
    "  --extract LIST         save layout regions as PNG, comma-separated: images (pictures,\n"
    "                         charts, chemical structures, stamps; with v4 also header and\n"
    "                         footer logos), tables, formulas, all, or class names (code-block,\n"
    "                         title, seal, ...). Images are linked in the Markdown where they\n"
    "                         stand, tables just before their table\n"
    "  --extract-dir DIR      where the PNGs go (default: <md or json or pdf name>_images/; the\n"
    "                         pdf name in the current folder when the Markdown goes to stdout)\n"
    "\n"
    "Layout pipeline:\n"
    "  --layout-model M       dfine (default): D-FINE layout (12 classes), OrderNet reading\n"
    "                         order and paragraphs\n"
    "                         v4: PP-DocLayoutV4 layout (25 classes) and its own reading order;\n"
    "                         Markdown with heading levels, lists, contents rows, asides and\n"
    "                         inline formulas in OCR'd text. OrderNet is not loaded\n"
    "  --no-ordernet          dfine: reading order by XY-cut instead of OrderNet (v4: no effect)\n"
    "\n"
    "Text and OCR:\n"
    "  --ocr auto|all|none    auto: keep a usable text layer, OCR the rest (default)\n"
    "                         all: OCR every page; none: text layer + layout only\n"
    "  --dpi N                render DPI for pages that need OCR (150)\n"
    "  --det-model M          PP-OCRv6 text detector: tiny (default) | small | medium\n"
    "  --rec-model M          text recognizer: tiny (default) | small | medium (PP-OCRv6) |\n"
    "                         nano (OCRia-nano-1 Latin, INT8; non-Latin lines: PP-OCR tiny)\n"
    "  --ocr-model M          both of the above\n"
    "  --det-side N           text-detection input, longest side in pixels (1600, max 1600)\n"
    "  --small-text-model M   det + rec tier for pages of small print (most lines at most\n"
    "                         --small-text-pt high): none | tiny | small | medium (none)\n"
    "  --small-text-det M     detector tier of the small-print pass: none (re-read the default\n"
    "                         detector's lines) | tiny | small | medium (the --small-text-model tier)\n"
    "  --small-text-pt N      small-print line height, points (10.5)\n"
    "  --rec budget|bucket    text-recognition batching (budget)\n"
    "  --no-scripts           OCR lines in scripts PP-OCRv6 does not read (Cyrillic, Arabic,\n"
    "                         Hebrew, Indic, Thai, Hangul, ...) keep its reading instead of\n"
    "                         Indra OCR's (the script router)\n"
    "\n"
    "Tables and formulas:\n"
    "  --table-model M        auto (default): the table-cell detector for ruled tables,\n"
    "                         LayoutNet for the others; cells: the cell detector only;\n"
    "                         layoutnet: LayoutNet only\n"
    "  --no-tables            no table models (LayoutNet, cell detector): cells from the text\n"
    "                         geometry\n"
    "  --tables-dpi N         text-only pages with tables render at N DPI for LayoutNet (150)\n"
    "  --no-formula           skip formula recognition (the model is not loaded)\n"
    "\n"
    "Engine:\n"
    "  --workers N            page-rendering worker processes (0 = auto)\n"
    "  --assembly-threads N   threads assembling pages: tables, reading order, Markdown (3)\n"
    "  --gpu-memory M         auto (default): when the GPU's free memory is short at load,\n"
    "                         leave out the small-print tier, then the formula model, then\n"
    "                         the table models; full: load everything\n"
    "  --warmup               load and warm up the models before the timed parse, so the\n"
    "                         pages/s is steady-state throughput (default: they load during\n"
    "                         the parse, about 0.5 s faster per run; --no-warmup is that)\n"
    "\n"
    "Models:\n"
    "  --models DIR           TensorRT plans + dictionaries, or the ONNX to build them from.\n"
    "                         Default: logxdx/hyperparse-models from the Hugging Face cache\n"
    "                         (only the files its manifest lists, downloaded if missing), with\n"
    "                         engines built on first use into ~/.cache/hyperparse\n"
    "  --prepare-models       download/build the models these options need (one layout model:\n"
    "                         run it again with --layout-model v4 for the other), print their\n"
    "                         folder, exit\n"
    "\n"
    "Environment:\n"
    "  HP_MODELS              as --models\n"
    "  HP_CACHE_DIR           engine cache (default ~/.cache/hyperparse)\n"
    "  HP_MODEL_REVISION      revision of the models repo (main)\n"
    "  HF_HUB_CACHE, HF_TOKEN Hugging Face cache and token; HF_HUB_OFFLINE=1: never download\n"
    "  HP_V4_INLINE           v4 inline formulas: ocr (default; OCR'd lines only, a text layer\n"
    "                         already has the math as text), all, 0 (off)\n"
    "\n"
    "%s"
    "\n"
    "  -h, --help             show this help\n";

// An output path that names a file: not empty (no output) and not "-" (standard output).
bool is_file(const std::string &path) { return !path.empty() && path != "-"; }

int to_int(const std::string &flag, const std::string &v) {
  char *end = nullptr;
  const long x = std::strtol(v.c_str(), &end, 10);
  if (v.empty() || *end != '\0' || x < 0 || x > 1'000'000) throw std::runtime_error(flag + ": expected a number >= 0, got '" + v + "'");
  return static_cast<int>(x);
}

struct Args {
  std::string pdf, json, md, extract_dir;
  hp::EngineConfig engine;
  hp::ParseOptions parse;
  bool warmup = false;
  bool prepare_only = false;
};

Args parse_args(int argc, char **argv) {
  Args a;
  const char *env_models = std::getenv("HP_MODELS");  // as hyperparse_server; --models wins; empty = HF cache
  if (env_models) a.engine.models.dir = env_models;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
      return argv[++i];
    };
    if (k == "-h" || k == "--help") {
      std::printf(kUsage, hp::core::log::kUsage);
      std::exit(0);
    } else if (k == "--log-level") hp::core::log::set_level_flag(next());
    else if (k == "--log-format") hp::core::log::set_format_flag(next());
    else if (k == "-v" || k == "--verbose") hp::core::log::set_level(hp::core::log::Level::Debug);
    else if (k == "-q" || k == "--quiet") hp::core::log::set_level(hp::core::log::Level::Warning);
    else if (k == "--json" || k == "--out") a.json = next();  // --out: the old name
    else if (k == "--md") a.md = next();
    else if (k == "--dpi") a.parse.ocr_dpi = to_int(k, next());
    else if (k == "--det-side") a.engine.models.det_max_side = to_int(k, next());
    else if (k == "--workers") a.engine.workers = to_int(k, next());
    else if (k == "--assembly-threads") a.engine.assembly_threads = std::max(1, to_int(k, next()));
    else if (k == "--gpu-memory") a.engine.gpu_memory = hp::parse_gpu_memory_mode(next());
    else if (k == "--models") a.engine.models.dir = next();
    else if (k == "--no-formula") a.engine.models.formula = a.parse.formulas = false;
    else if (k == "--no-tables") a.engine.models.tables = a.parse.tables = false;
    else if (k == "--no-ordernet") a.engine.models.ordernet = a.parse.ordernet = false;
    else if (k == "--layout-model") {
      const std::string v = next();
      if (v != "dfine" && v != "v4") throw std::runtime_error("--layout-model dfine|v4");
      a.engine.models.layout = v;
      if (v == "v4") a.engine.models.ordernet = a.parse.ordernet = false;  // V4 orders the page itself
    }
    else if (k == "--no-scripts") a.engine.models.scripts = false;
    else if (k == "--tables-dpi") a.parse.tables_dpi = to_int(k, next());
    else if (k == "--table-model") {
      const std::string v = next();
      if (v == "auto") a.parse.table_model = hp::TableModel::kAuto;
      else if (v == "cells") a.parse.table_model = hp::TableModel::kCells;
      else if (v == "layoutnet") a.parse.table_model = hp::TableModel::kLayoutNet;
      else throw std::runtime_error("--table-model auto|cells|layoutnet");
    }
    else if (k == "--extract") a.parse.extract = hp::parse_extract(next());
    else if (k == "--extract-dir") a.extract_dir = next();
    else if (k == "--warmup") a.warmup = true;
    else if (k == "--no-warmup") a.warmup = false;
    else if (k == "--prepare-models") a.prepare_only = true;
    else if (k == "--ocr-model" || k == "--det-model" || k == "--rec-model") {
      const std::string v = next();
      if (k == "--rec-model" ? !hp::rec_tier_ok(v) : !hp::det_tier_ok(v))
        throw std::runtime_error(k + (k == "--rec-model" ? " tiny|small|medium|nano" : " tiny|small|medium"));
      if (k != "--rec-model") a.engine.models.det_tier = v;
      if (k != "--det-model") a.engine.models.rec_tier = v;
    }
    else if (k == "--small-text-model") {
      const std::string v = next();
      if (v != "none" && v != "tiny" && v != "small" && v != "medium") throw std::runtime_error(k + " none|tiny|small|medium");
      a.engine.models.fine_tier = v == "none" ? "" : v;
    }
    else if (k == "--small-text-det") {
      const std::string v = next();
      if (v != "none" && v != "tiny" && v != "small" && v != "medium") throw std::runtime_error(k + " none|tiny|small|medium");
      a.engine.models.fine_det = v;
    }
    else if (k == "--small-text-pt") a.engine.models.fine_pt = std::stof(next());
    else if (k == "--rec") {
      const std::string v = next();
      if (v != "budget" && v != "bucket") throw std::runtime_error("--rec budget|bucket");
      a.engine.models.rec = v == "bucket" ? hp::RecMode::kWidthBucket : hp::RecMode::kColumnBudget;
    } else if (k == "--ocr") {
      const std::string v = next();
      if (v == "auto") a.parse.ocr = hp::OcrMode::kAuto;
      else if (v == "all") a.parse.ocr = hp::OcrMode::kAll;
      else if (v == "none") a.parse.ocr = hp::OcrMode::kNone;
      else throw std::runtime_error("--ocr auto|all|none");
    } else if (k.size() > 1 && k[0] == '-') throw std::runtime_error("unknown option " + k + " (see hyperparse --help)");
    else if (a.pdf.empty()) a.pdf = k;
    else throw std::runtime_error("more than one input PDF: " + a.pdf + ", " + k + " (see hyperparse --help)");
  }
  if (a.pdf.empty() && !a.prepare_only)
    throw std::runtime_error("no input PDF (see hyperparse --help)");
  if (a.md.empty() && a.json.empty()) a.md = "-";  // no output named: Markdown to standard output
  if (a.md == "-" && a.json == "-") throw std::runtime_error("--md - and --json - both name standard output; give one a file");
  a.engine.models.ocr = a.parse.ocr != hp::OcrMode::kNone;  // don't load det/rec that cannot run
  return a;
}

void print_stats(const hp::ParseStats &s, int assembly_threads, const char *order_model) {
  const int n = std::max(1, s.pages - s.failed);
  const int ocr_pages = s.routes[hp::kPartial] + s.routes[hp::kFullOcr];
  auto per_ocr = [&](double v) { return ocr_pages ? v / ocr_pages : 0.0; };
  const double parse_ms = s.wall_ms - s.load_ms;
  HP_LOG_INFO("stats", std::format("{} pages in {:.0f} ms = {:.1f} pages/s", s.pages, parse_ms,
                                   s.pages * 1000.0 / std::max(parse_ms, 1e-3)),
              "failed", s.failed, "model_load_ms", s.load_ms, "native", s.routes[0], "partial", s.routes[1], "full_ocr",
              s.routes[2], "tables", s.model_tables + s.cell_tables, "formulas", s.formulas);
  if (!hp::core::log::enabled(hp::core::log::Level::Debug)) return;
  char buf[4096];
  std::snprintf(buf, sizeof buf,
               "%d pages in %.0f ms = %.1f pages/s  (%d failed)%s\n"
               "  routes: %d native, %d partial, %d full OCR | %d lines; OCR recognised %d of %d detected boxes\n"
               "  per page (in workers): text layer + routing %.1f ms, render %.1f ms\n"
               "  GPU thread: OCR %.1f ms per OCR page (det+filter %.1f, rec %.1f), host wait on layout %.1f ms/page, "
               "assembly %.2f ms/page\n"
               "  region-only det on %d partial pages (mean canvas %.2f MP); %d text-layer boxes recognised without det\n"
               "  formulas: %d recognised in %d batches, %.1f ms each on the formula thread (%d decode step launches)\n"
               "  tables: %d pages with Table regions, %d tables (%d from the cell detector), %.1f ms per page on the assembly threads\n"
               "  reading order: %s on %d pages, %.1f ms per page on the assembly threads (with Markdown)\n"
               "  scripts: %d OCR lines classified, %d read by Indra OCR, %d replaced, %d stray-CJK lines read again; %.1f ms per OCR page; small print: %d pages; nano: %d lines read by PP-OCR, %d replaced, %d CJK pages read by PP-OCR\n"
               "  bound: GPU thread waited %.0f ms for renders (%.0f%% of wall); formula thread busy %.0f ms (%.0f%%); "
               "%d assembly threads busy %.0f ms (%.0f%% of their time); drain after the GPU thread %.0f ms\n",
               s.pages, parse_ms, s.pages * 1000.0 / std::max(parse_ms, 1e-3), s.failed,
               s.load_ms > 0 ? (" + " + std::to_string(static_cast<int>(s.load_ms)) + " ms model load").c_str() : "",
               s.routes[0], s.routes[1], s.routes[2], s.lines, s.rec_boxes, s.det_boxes, s.text_ms / n, s.render_ms / n,
               per_ocr(s.ocr_ms), per_ocr(s.det_ms), per_ocr(s.rec_ms), s.layout_wait_ms / n, s.assemble_ms / n,
               s.region_det_pages, s.region_det_pages ? s.region_det_canvas_px / s.region_det_pages / 1e6 : 0.0,
               s.direct_rec_boxes, s.formulas, s.formula_batches, s.formulas ? s.formula_ms / s.formulas : 0.0,
               s.formula_steps, s.table_pages, s.model_tables, s.cell_tables, s.table_pages ? s.table_ms / s.table_pages : 0.0,
               order_model, s.order_pages, s.order_pages ? s.order_ms / s.order_pages : 0.0, s.script_lines, s.script_reads,
               s.script_replaced, s.stray_cjk_lines, per_ocr(s.script_ms), s.small_print_pages, s.pp_reads, s.pp_lines, s.pp_pages, s.render_wait_ms,
               100 * s.render_wait_ms / std::max(parse_ms, 1e-3), s.formula_busy_ms,
               100 * s.formula_busy_ms / std::max(parse_ms, 1e-3), assembly_threads, s.assembly_busy_ms,
               100 * s.assembly_busy_ms / std::max(parse_ms * assembly_threads, 1e-3), s.drain_ms);
  // One debug line per breakdown row (the first row repeats the summary above).
  std::string_view rest(buf);
  rest.remove_prefix(std::min(rest.size(), rest.find('\n') + 1));
  while (!rest.empty()) {
    const size_t nl = rest.find('\n');
    std::string_view row = rest.substr(0, nl);
    while (!row.empty() && row.front() == ' ') row.remove_prefix(1);
    if (!row.empty()) HP_LOG_DEBUG("stats", row);
    rest.remove_prefix(nl == std::string_view::npos ? rest.size() : nl + 1);
  }
}

}  // namespace

int main(int argc, char **argv) try {
  std::setlocale(LC_CTYPE, "C.UTF-8");
  Args a = parse_args(argc, argv);
  a.engine.models.dir = hp::prepare_models(a.engine.models.dir, hp::model_needs(a.engine.models));
  if (a.prepare_only) {
    std::printf("%s\n", a.engine.models.dir.c_str());
    return 0;
  }
  std::ifstream f(a.pdf, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + a.pdf);
  const std::vector<uint8_t> pdf((std::istreambuf_iterator<char>(f)), {});

  hp::Engine engine(a.engine);  // forks the page workers first
  auto model_info = [&] {
    const auto life = engine.lifecycle();
    if (a.warmup) HP_LOG_DEBUG("engine", "warm-up", "ms", life.last_warmup_ms);
    const hp::GpuMemoryPlan &g = life.memory;
    std::string left;
    for (const std::string &x : g.left_out) left += (left.empty() ? "" : ",") + x;
    HP_LOG_DEBUG("engine", "GPU", "name", g.gpu, "sm", g.sm, "free_mib", g.free_mib, "total_mib", g.total_mib,
                 "models", g.profile, "left_out", left.empty() ? std::string("none") : left, "page_workers",
                 engine.config().workers);
    const hp::ModelLoadTimes &m = life.last_load;
    HP_LOG_DEBUG("engine", "GPU memory per model (MiB)", "layout", m.layout_mib, "det", m.det_mib, "rec", m.rec_mib,
                 "orient", m.orient_mib, "formula", m.formula_mib, "tables", m.tables_mib, "order", m.order_mib,
                 "warmup", m.warmup_mib);
  };
  if (a.warmup) {
    engine.warmup();
    model_info();
  }

  // Extracted regions: PNG files in one folder; the Markdown links them relative to the .md file.
  fs::path ext_dir;
  int n_images = 0;
  if (a.parse.extract) {
    if (!a.extract_dir.empty()) ext_dir = a.extract_dir;
    else {
      const fs::path base = is_file(a.md) ? fs::path(a.md) : is_file(a.json) ? fs::path(a.json) : fs::path(a.pdf).filename();
      ext_dir = base.parent_path() / (base.stem().string() + "_images");
    }
    fs::create_directories(ext_dir);
    const fs::path md_dir = fs::absolute(is_file(a.md) ? fs::path(a.md).parent_path() : fs::path("."));
    a.parse.extract_link_prefix = fs::absolute(ext_dir).lexically_normal().lexically_relative(md_dir.lexically_normal()).generic_string() + "/";
  }
  std::ofstream out_file;
  std::ostream *out = nullptr;  // JSON lines: a file, standard output or none
  if (a.json == "-") out = &std::cout;
  else if (!a.json.empty()) {
    out_file.open(a.json);
    if (!out_file) throw std::runtime_error("cannot write " + a.json);
    out = &out_file;
  }
  std::vector<std::string> md_pages;
  const hp::ParseStats stats = engine.parse(pdf, a.parse, [&](hp::PageResult &&p) {
    if (!p.ok) {
      HP_LOG_ERROR("parse", "page failed", "page", p.page + 1, "error", p.error);
      return;
    }
    if (!a.md.empty()) {
      if (md_pages.size() <= static_cast<size_t>(p.page)) md_pages.resize(p.page + 1);
      md_pages[p.page] = std::move(p.markdown);
    }
    for (const hp::ExtractedImage &im : p.images) {
      std::ofstream f(ext_dir / im.name, std::ios::binary);
      f.write(im.png.data(), static_cast<std::streamsize>(im.png.size()));
      if (!f) throw std::runtime_error("cannot write " + (ext_dir / im.name).string());
      ++n_images;
    }
    if (out) *out << hp::page_to_json(p, false).dump() << '\n' << std::flush;  // a page at a time down a pipe
  });
  if (!a.warmup) model_info();
  if (a.parse.extract) HP_LOG_INFO("parse", "regions extracted", "images", n_images, "dir", ext_dir.string());
  if (out && !*out) throw std::runtime_error("cannot write " + a.json);
  if (!a.md.empty()) {
    std::ofstream md_file;
    if (a.md != "-") md_file.open(a.md);
    std::ostream &md = a.md == "-" ? std::cout : md_file;
    if (!md) throw std::runtime_error("cannot write " + a.md);
    md_pages.resize(static_cast<size_t>(std::max(stats.pages, 0)));
    const hp::DocAssemblyStats ds = hp::assemble_document(md_pages);
    HP_LOG_DEBUG("parse", "document assembled", "furniture_blocks_left_out", ds.furniture_blocks,
                 "paragraphs_joined_across_pages", ds.joined_paragraphs);
    for (int p = 0; p < stats.pages; ++p)
      md << "<!-- page " << p + 1 << " -->\n\n" << (p < static_cast<int>(md_pages.size()) ? md_pages[p] : "") << "\n\n";
    md.flush();
    if (!md) throw std::runtime_error("cannot write " + a.md);
  }
  print_stats(stats, engine.config().assembly_threads,
              engine.config().models.layout == "v4" ? "PP-DocLayoutV4" : "OrderNet");
  return 0;
} catch (const std::exception &e) {
  HP_LOG_ERROR("cli", e.what());
  return 1;
}
