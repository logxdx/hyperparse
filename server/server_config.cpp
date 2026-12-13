#include "server_config.h"

#include "api_docs.h"
#include "engine_build.h"
#include "core/common/log/logger.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace hp::server {
namespace {

constexpr const char *kUsage =
    "usage: hyperparse_server [options]   (every --flag-name also reads env HP_FLAG_NAME)\n"
    "Parsing options per request are query parameters (ocr, dpi, formulas, tables, table_model,\n"
    "order, markdown, format, extract): see GET /docs.\n"
    "\n"
    "HTTP:\n"
    "  --host ADDR            listen address (0.0.0.0)\n"
    "  --port N               listen port (8080)\n"
    "  --io-threads N         Drogon I/O threads (4)\n"
    "  --max-queue N          requests waiting for the engine before 503 (16)\n"
    "  --queue-timeout-ms N   answer 504 if a request waited longer (0 = off)\n"
    "  --max-body-mb N        largest accepted upload (100)\n"
    "  --max-pages N          largest accepted PDF in pages (2000; 0 = off)\n"
    "  --shutdown-grace N     seconds to finish running work on SIGTERM/SIGINT (30)\n"
    "\n"
    "Model lifecycle:\n"
    "  --no-warmup            don't load + warm up the models before listening (the first\n"
    "                         request loads them, about 2 s)\n"
    "  --idle-unload N        unload the models after N idle seconds (0 = never); the next\n"
    "                         request loads them again\n"
    "\n"
    "Layout pipeline:\n"
    "  --layout-model M       dfine (default): D-FINE layout (12 classes), OrderNet reading\n"
    "                         order and paragraphs\n"
    "                         v4: PP-DocLayoutV4 layout (25 classes) and its own reading order;\n"
    "                         Markdown with heading levels, lists, contents rows, asides and\n"
    "                         inline formulas in OCR'd text. OrderNet is not loaded\n"
    "  --no-ordernet          dfine: don't load OrderNet (reading order by XY-cut; v4: no effect)\n"
    "\n"
    "Text and OCR:\n"
    "  --no-ocr               don't load det/rec (text layer + layout only)\n"
    "  --det-model M          PP-OCRv6 text detector: tiny (default) | small | medium\n"
    "  --rec-model M          text recognizer: tiny (default) | small | medium (PP-OCRv6) |\n"
    "                         nano (OCRia-nano-1 Latin, INT8; non-Latin lines: PP-OCR tiny)\n"
    "  --ocr-model M          both of the above (POST /models/config switches them while running)\n"
    "  --det-side N           text-detection input, longest side in pixels (1600, max 1600)\n"
    "  --small-text-model M   det + rec tier for pages of small print (most lines at most\n"
    "                         --small-text-pt high): none | tiny | small | medium (none)\n"
    "  --small-text-det M     detector tier of the small-print pass: none (re-read the default\n"
    "                         detector's lines) | tiny | small | medium (the --small-text-model tier)\n"
    "  --small-text-pt N      small-print line height, points (10.5)\n"
    "  --rec budget|bucket    recognizer batching (budget)\n"
    "  --no-scripts           don't load the script router (Indra OCR's recognizers for\n"
    "                         scripts PP-OCRv6 does not read)\n"
    "\n"
    "Tables and formulas:\n"
    "  --table-model M        default table model (a request's table_model= overrides it):\n"
    "                         auto (the table-cell detector for ruled tables, LayoutNet for\n"
    "                         the others), cells, layoutnet\n"
    "  --no-tables            don't load the table models (LayoutNet, cell detector): cells\n"
    "                         from the text geometry\n"
    "  --no-formula           don't load the formula model\n"
    "\n"
    "Engine:\n"
    "  --workers N            page-rendering worker processes (0 = auto)\n"
    "  --concurrent-docs N    documents parsed at once, sharing the GPU pipeline (8)\n"
    "  --assembly-threads N   threads assembling pages: tables, reading order, Markdown (3)\n"
    "  --gpu-memory M         auto (default): when the GPU's free memory is short at load,\n"
    "                         leave out the small-print tier, then the formula model, then\n"
    "                         the table models; full: load everything\n"
    "\n"
    "Models:\n"
    "  --models DIR           TensorRT plans + dictionaries, or the ONNX to build them from\n"
    "                         (default: Hugging Face cache + engines in ~/.cache/hyperparse;\n"
    "                         HP_CACHE_DIR, HP_MODEL_REVISION, HF_HUB_OFFLINE as for hyperparse)\n"
    "  --prepare-only         download/build the models these options need, print their\n"
    "                         folder, exit\n"
    "\n"
    "  -h, --help             show this help\n";

int to_int(const std::string &k, const std::string &v) {
  char *end = nullptr;
  const long x = std::strtol(v.c_str(), &end, 10);
  if (v.empty() || *end != '\0' || x < 0 || x > 1'000'000'000) throw std::runtime_error(k + ": expected a number >= 0");
  return static_cast<int>(x);
}

// "--max-queue" -> "HP_MAX_QUEUE"
std::string env_name(const std::string &flag) {
  std::string e = "HP_";
  for (char c : flag.substr(2)) e += c == '-' ? '_' : static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return e;
}

const std::vector<std::string> kValueFlags = {
    "--host",       "--port",     "--io-threads", "--max-queue", "--queue-timeout-ms", "--max-body-mb", "--max-pages",
    "--shutdown-grace", "--idle-unload", "--models", "--workers",  "--det-side",         "--rec",
    "--concurrent-docs", "--assembly-threads", "--gpu-memory", "--ocr-model", "--det-model", "--rec-model",
    "--small-text-model", "--small-text-det", "--small-text-pt", "--table-model", "--layout-model",
    "--log-level", "--log-format"};
const std::vector<std::string> kSwitches = {"--prepare-only", "--no-warmup", "--no-ocr", "--no-formula", "--no-tables", "--no-ordernet", "--no-scripts"};

}  // namespace

ServerConfig parse_server_config(int argc, char **argv) {
  // Environment first, then argv, so flags override.
  std::vector<std::string> args;
  for (const auto &f : kValueFlags)
    if (const char *v = std::getenv(env_name(f).c_str())) args.insert(args.end(), {f, v});
  for (const auto &f : kSwitches)
    if (const char *v = std::getenv(env_name(f).c_str()); v && std::string(v) != "0") args.push_back(f);
  for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);

  ServerConfig c;
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string &k = args[i];
    if (k == "-h" || k == "--help") {
      std::fputs((kUsage + std::string("\n") + hp::core::log::kUsage + endpoints_help()).c_str(), stdout);
      std::exit(0);
    }
    auto next = [&]() -> std::string {
      if (i + 1 >= args.size()) throw std::runtime_error("missing value for " + k + "\n" + kUsage);
      return args[++i];
    };
    if (k == "--log-level") hp::core::log::set_level_flag(next());
    else if (k == "--log-format") hp::core::log::set_format_flag(next());
    else if (k == "-v" || k == "--verbose") hp::core::log::set_level(hp::core::log::Level::Debug);
    else if (k == "-q" || k == "--quiet") hp::core::log::set_level(hp::core::log::Level::Warning);
    else if (k == "--host") c.host = next();
    else if (k == "--port") c.port = to_int(k, next());
    else if (k == "--io-threads") c.io_threads = std::max(1, to_int(k, next()));
    else if (k == "--max-queue") c.max_queue = to_int(k, next());
    else if (k == "--queue-timeout-ms") c.queue_timeout = std::chrono::milliseconds(to_int(k, next()));
    else if (k == "--max-body-mb") c.max_body_mb = std::max(1, to_int(k, next()));
    else if (k == "--max-pages") c.max_pages = to_int(k, next());
    else if (k == "--shutdown-grace") c.shutdown_grace_s = to_int(k, next());
    else if (k == "--idle-unload") c.engine.idle_unload = std::chrono::seconds(to_int(k, next()));
    else if (k == "--no-warmup") c.warmup = false;
    else if (k == "--models") c.engine.models.dir = next();
    else if (k == "--workers") c.engine.workers = to_int(k, next());
    else if (k == "--concurrent-docs") c.engine.concurrent_documents = std::max(1, to_int(k, next()));
    else if (k == "--assembly-threads") c.engine.assembly_threads = std::max(1, to_int(k, next()));
    else if (k == "--gpu-memory") c.engine.gpu_memory = parse_gpu_memory_mode(next());
    else if (k == "--det-side") c.engine.models.det_max_side = to_int(k, next());
    else if (k == "--no-ocr") c.engine.models.ocr = false;
    else if (k == "--no-formula") c.engine.models.formula = false;
    else if (k == "--no-tables") c.engine.models.tables = false;
    else if (k == "--no-ordernet") c.engine.models.ordernet = false;
    else if (k == "--layout-model") {
      const std::string v = next();
      if (v != "dfine" && v != "v4") throw std::runtime_error("--layout-model dfine|v4");
      c.engine.models.layout = v;
      if (v == "v4") c.engine.models.ordernet = false;  // V4 orders the page itself
    }
    else if (k == "--no-scripts") c.engine.models.scripts = false;
    else if (k == "--table-model") {
      const std::string v = next();
      if (v == "auto") c.table_model = hp::TableModel::kAuto;
      else if (v == "cells") c.table_model = hp::TableModel::kCells;
      else if (v == "layoutnet") c.table_model = hp::TableModel::kLayoutNet;
      else throw std::runtime_error("--table-model auto|cells|layoutnet");
    }
    else if (k == "--ocr-model" || k == "--det-model" || k == "--rec-model") {
      const std::string v = next();
      if (k == "--rec-model" ? !hp::rec_tier_ok(v) : !hp::det_tier_ok(v))
        throw std::runtime_error(k + (k == "--rec-model" ? " tiny|small|medium|nano" : " tiny|small|medium"));
      if (k != "--rec-model") c.engine.models.det_tier = v;
      if (k != "--det-model") c.engine.models.rec_tier = v;
    }
    else if (k == "--small-text-model") {
      const std::string v = next();
      if (v != "none" && v != "tiny" && v != "small" && v != "medium") throw std::runtime_error(k + " none|tiny|small|medium");
      c.engine.models.fine_tier = v == "none" ? "" : v;
    }
    else if (k == "--small-text-det") {
      const std::string v = next();
      if (v != "none" && v != "tiny" && v != "small" && v != "medium") throw std::runtime_error(k + " none|tiny|small|medium");
      c.engine.models.fine_det = v;
    }
    else if (k == "--small-text-pt") c.engine.models.fine_pt = std::stof(next());
    else if (k == "--prepare-only") c.prepare_only = true;
    else if (k == "--rec") {
      const std::string v = next();
      if (v != "budget" && v != "bucket") throw std::runtime_error("--rec budget|bucket");
      c.engine.models.rec = v == "bucket" ? RecMode::kWidthBucket : RecMode::kColumnBudget;
    } else {
      throw std::runtime_error("unknown option " + k + " (see hyperparse_server --help)");
    }
  }
  c.max_body_mem_mb = std::min(c.max_body_mem_mb, c.max_body_mb);
  c.models_arg = c.engine.models.dir;
  return c;
}

}  // namespace hp::server
