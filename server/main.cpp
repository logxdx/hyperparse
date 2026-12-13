// hyperparse_server: hp::Engine over HTTP (Drogon). API: routes.h; flags: server_config.cpp.
//
//   hyperparse_server [--port 8080] [--idle-unload 300] [--max-queue 16] [--models DIR] ...
//   curl --data-binary @doc.pdf -H 'Content-Type: application/pdf' localhost:8080/parse

#include <clocale>
#include <cstdio>
#include <exception>
#include <format>
#include <string>

#include "bootstrap.h"
#include "model_set.h"
#include "model_store.h"
#include "routes.h"
#include "core/common/log/logger.h"

int main(int argc, char **argv) try {
  std::setlocale(LC_CTYPE, "C.UTF-8");
  hp::server::ServerConfig cfg = hp::server::parse_server_config(argc, argv);
  hp::core::log::enable_history(5000);  // GET /logs and the web UI's Logs view
  // Before the Engine: downloads/builds missing models in a child process.
  cfg.engine.models.dir = hp::prepare_models(cfg.engine.models.dir, hp::model_needs(cfg.engine.models));
  if (cfg.prepare_only) {
    std::printf("%s\n", cfg.engine.models.dir.c_str());
    return 0;
  }

  // First: the Engine forks its page-worker supervisor, which must happen
  // before any other thread exists (render_pool.h).
  hp::Engine engine(cfg.engine);
  if (cfg.warmup) {
    engine.warmup();  // fail fast on missing/broken models; first request at steady state
    const auto life = engine.lifecycle();
    HP_LOG_INFO("server", "models loaded", "load_ms", life.last_load_ms, "warmup_ms", life.last_warmup_ms);
  }
  hp::server::tune_glibc_arenas();

  hp::server::JobQueue jobs(static_cast<size_t>(cfg.max_queue), cfg.queue_timeout, engine.config().concurrent_documents);
  hp::server::ServerContext ctx{engine, jobs, cfg};
  hp::server::register_admin_routes(ctx);
  hp::server::register_parse_routes(ctx);
  hp::server::register_model_routes(ctx);
  hp::server::register_ui_routes(ctx);
  hp::server::register_log_routes(ctx);

  HP_LOG_INFO("server", "listening", "url", std::format("http://{}:{}/ui", cfg.host == "0.0.0.0" ? "localhost" : cfg.host, cfg.port), "host", std::string_view(cfg.host), "port", cfg.port, "page_workers",
                engine.config().workers, "concurrent_docs", engine.config().concurrent_documents, "max_queue", cfg.max_queue, "idle_unload_s",
                static_cast<int>(cfg.engine.idle_unload.count() / 1000));
  hp::server::run_http_server(ctx);

  // Drogon has stopped. Queued jobs still in the queue see `draining` and
  // answer at once; then the queue thread joins and the Engine unloads.
  ctx.draining = true;
  ctx.cancel = true;
  return 0;
} catch (const std::exception &e) {
  HP_LOG_CRITICAL("server", "cannot start", "error", e.what());
  return 1;
}
