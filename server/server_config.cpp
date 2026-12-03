#include "server_config.h"

#include "api_docs.h"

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
    "  --host ADDR            listen address (0.0.0.0)\n"
    "  --port N               listen port (8080)\n"
    "  --io-threads N         Drogon I/O threads (4)\n"
    "  --max-queue N          requests waiting for the engine before 503 (16)\n"
    "  --queue-timeout-ms N   answer 504 if a request waited longer (0 = off)\n"
    "  --max-body-mb N        largest accepted upload (100)\n"
    "  --max-pages N          largest accepted PDF in pages (2000; 0 = off)\n"
    "  --shutdown-grace N     seconds to finish running work on SIGTERM/SIGINT (30)\n"
    "  --idle-unload N        unload the models after N idle seconds (0 = never)\n"
    "  --no-warmup            don't load + warm up the models before listening\n"
    "  --models DIR           plans + dicts, or ONNX to build them from (default: HF cache + engine cache)\n"
    "  --workers N            page-worker processes (0 = auto)\n"
    "  --concurrent-docs N    documents parsed at once, sharing the GPU pipeline (8)\n"
    "  --assembly-threads N   threads assembling pages: LayoutNet, OrderNet, Markdown (3)\n"
    "  --gpu-memory M         auto: leave out the formula model, then LayoutNet, when the\n"
    "                         GPU's free memory is short at load (default); full: load all\n"
    "  --det-side N           text-det max side (1600, max 1600)\n"
    "  --rec budget|bucket    recognizer batching (budget)\n"
    "  --det-model M          PP-OCRv6 text detector: tiny (default) | small | medium\n"
    "  --rec-model M          PP-OCRv6 text recognizer: tiny (default) | small | medium\n"
    "  --ocr-model M          both of the above\n"
    "  --small-text-model M   det + rec tier for pages of small print (most lines at most --small-text-pt\n"
    "                         high): none | tiny | small | medium (medium)\n"
    "  --small-text-pt N      small-print line height, points (10.5)\n"
    "  --no-ocr               don't load det/rec (text layer + layout only)\n"
    "  --no-formula           don't load the formula model\n"
    "  --no-tables            don't load LayoutNet (table cells from text geometry instead)\n"
    "  --layout-model M       dfine (default): D-FINE layout, OrderNet reading order;\n"
    "                         v4: PP-DocLayoutV4 (25 classes, its own reading order; no OrderNet)\n"
    "  --no-ordernet          don't load OrderNet (reading order by XY-cut instead)\n"
    "  --no-scripts           don't load the script router (Indra OCR's recognizers for\n"
    "                         scripts PP-OCRv6 does not read)\n"
    "  --tables-precision P   LayoutNet engine: fp16 (default) | int8\n"
    "  --table-model M        default table model per request (table_model=): auto (the\n"
    "                         table-cell detector for ruled tables, LayoutNet for the\n"
    "                         others), cells, layoutnet\n"
    "  --order-precision P    OrderNet engine: fp16 (default) | int8\n";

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
    "--small-text-model", "--small-text-pt", "--table-model", "--layout-model"};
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
      std::fputs((kUsage + endpoints_help()).c_str(), stdout);
      std::exit(0);
    }
    auto next = [&]() -> std::string {
      if (i + 1 >= args.size()) throw std::runtime_error("missing value for " + k + "\n" + kUsage);
      return args[++i];
    };
    if (k == "--host") c.host = next();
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
    else if (k == "--tables-precision" || k == "--order-precision") {
      const std::string v = next();
      if (v != "fp16" && v != "int8") throw std::runtime_error(k + " fp16|int8");
      (k == "--tables-precision" ? c.engine.models.tables_precision : c.engine.models.order_precision) = v;
    }
    else if (k == "--ocr-model" || k == "--det-model" || k == "--rec-model") {
      const std::string v = next();
      if (v != "tiny" && v != "small" && v != "medium") throw std::runtime_error(k + " tiny|small|medium");
      if (k != "--rec-model") c.engine.models.det_tier = v;
      if (k != "--det-model") c.engine.models.rec_tier = v;
    }
    else if (k == "--small-text-model") {
      const std::string v = next();
      if (v != "none" && v != "tiny" && v != "small" && v != "medium") throw std::runtime_error(k + " none|tiny|small|medium");
      c.engine.models.fine_tier = v == "none" ? "" : v;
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
