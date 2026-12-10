// /models: engine lifecycle over HTTP (API in routes.h).
//
// load/warmup/unload go through the job queue, so they run between documents
// in arrival order and never block a Drogon I/O thread (a load takes 0.6-1.8 s,
// an unload ~130 ms; engine.h). Status reads and the idle-timeout change only
// touch the engine's state mutex and are answered inline.

#include <memory>
#include <stdexcept>
#include <vector>
#include <thread>
#include <unistd.h>
#include <sys/wait.h>
#include <spawn.h>

#include <drogon/HttpAppFramework.h>

#include "engine_build.h"
#include "metrics.h"
#include "request.h"
#include "routes.h"

namespace hp::server {
namespace {

nlohmann::json status_json(const ServerContext &ctx) {
  const Engine &e = ctx.engine;
  const LifecycleStats l = e.lifecycle();
  const ModelConfig m = e.models();
  // The device now, and what the last load fitted into it (gpu_memory.h). The Engine
  // forked its page workers at construction, so touching CUDA here is safe.
  const GpuInfo g = query_gpu();
  const GpuMemoryPlan &p = l.memory;
  const ModelLoadTimes &t = l.last_load;
  nlohmann::json gpu = {{"name", g.name},
                        {"sm", g.sm},
                        {"total_mib", g.total_mib},
                        {"free_mib", g.free_mib},
                        {"used_mib", g.total_mib - g.free_mib},
                        {"mode", e.config().gpu_memory == GpuMemoryMode::kAuto ? "auto" : "full"}};
  if (l.loads > 0) {
    gpu["profile"] = p.profile;
    gpu["left_out"] = p.left_out;
    gpu["free_mib_at_load"] = p.free_mib;
    gpu["models_mib"] = {{"layout", t.layout_mib}, {"det", t.det_mib},       {"rec", t.rec_mib},
                         {"orient", t.orient_mib}, {"formula", t.formula_mib}, {"tables", t.tables_mib},
                         {"order", t.order_mib},   {"warmup", t.warmup_mib}};
  }
  nlohmann::json sw;
  {
    auto &ms = const_cast<ServerContext &>(ctx).model_switch;
    std::lock_guard l2(ms.mu);
    sw = {{"state", ms.state}, {"det_model", ms.det}, {"rec_model", ms.rec}, {"message", ms.message}};
  }
  return {
      {"loaded", e.loaded()},
      {"model_switch", sw},
      {"gpu", gpu},
      {"idle_unload_s", e.idle_unload().count() / 1000.0},
      {"config",
       {{"dir", m.dir},
        {"layout_size", kLayoutSize},
        {"det_max_side", m.det_max_side},
        {"det_model", m.det_tier},
        {"rec_model", m.rec_tier},
        {"ocr", m.ocr},
        {"formula", m.formula},
        {"rec", m.rec == RecMode::kWidthBucket ? "bucket" : "budget"},
        {"page_workers", e.config().workers}}},
      {"lifecycle",
       {{"loads", l.loads},
        {"unloads", l.unloads},
        {"idle_unloads", l.idle_unloads},
        {"last_load_ms", l.last_load_ms},
        {"last_load",
         {{"layout_ms", l.last_load.layout_ms},
          {"det_ms", l.last_load.det_ms},
          {"rec_ms", l.last_load.rec_ms},
          {"formula_ms", l.last_load.formula_ms},
          {"pin_ms", l.last_pin_ms}}},
        {"last_warmup_ms", l.last_warmup_ms},
        {"last_unload_ms", l.last_unload_ms},
        {"last_unload", {{"models_ms", l.last_unload_models_ms}, {"unpin_ms", l.last_unload_unpin_ms}}}}},
      {"queue",
       {{"waiting", ctx.jobs.waiting()},
        {"running", ctx.jobs.running()},
        {"max_waiting", ctx.jobs.max_waiting()},
        {"max_running", ctx.jobs.max_running()}}}};
}

// Queue `op` on the engine; answer with the status after it ran.
void queued_op(ServerContext &ctx, Callback &&callback, void (Engine::*op)(), const char *route) {
  if (ctx.draining.load())
    return callback(error_response({drogon::k503ServiceUnavailable, "SHUTTING_DOWN", "server is shutting down"}));
  auto cb = std::make_shared<Callback>(std::move(callback));
  try {
    ctx.jobs.submit([&ctx, cb, op, route](const JobStart &js) {
      try {
        if (ctx.draining.load()) throw ShuttingDown();
        if (js.expired)
          return (*cb)(error_response({drogon::k504GatewayTimeout, "QUEUE_TIMEOUT", "waited too long for the engine"}));
        (ctx.engine.*op)();
        (*cb)(json_response(status_json(ctx)));
      } catch (...) {
        (*cb)(error_response(classify(std::current_exception(), route)));
      }
    }, /*exclusive=*/true);
  } catch (const hp::core::PoolExhaustedError &) {
    Metrics::instance().record_rejected();
    (*cb)(error_response(queue_full(ctx)));
  }
}


// Runs `hyperparse_server --prepare-only ...` (this binary, a fresh process: model preparation
// builds TensorRT engines, which a fork of this CUDA-using, threaded process must not do) and
// returns the models folder it prints. Throws with the child's exit status on failure.
std::string prepare_in_child(const ServerContext &ctx, const ModelConfig &m) {
  std::vector<std::string> args = {"hyperparse_server", "--prepare-only", "--det-model", m.det_tier, "--rec-model",
                                   m.rec_tier, "--small-text-model", m.fine_tier.empty() ? "none" : m.fine_tier,
                                   "--small-text-det", fine_det_tier(m).empty() ? "none" : fine_det_tier(m), "--rec", m.rec == RecMode::kWidthBucket ? "bucket" : "budget"};
  if (!m.formula) args.push_back("--no-formula");
  if (!m.tables) args.push_back("--no-tables");
  if (!m.ordernet) args.push_back("--no-ordernet");
  if (m.layout != "dfine") args.insert(args.end(), {"--layout-model", m.layout});
  if (!ctx.cfg.models_arg.empty()) args.insert(args.end(), {"--models", ctx.cfg.models_arg});
  std::vector<char *> argv;
  for (std::string &a : args) argv.push_back(a.data());
  argv.push_back(nullptr);
  int out[2];
  if (::pipe(out) != 0) throw std::runtime_error("pipe failed");
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_adddup2(&fa, out[1], 1);
  posix_spawn_file_actions_addclosefrom_np(&fa, 3);  // not the server's sockets
  pid_t pid = 0;
  const int rc = posix_spawn(&pid, "/proc/self/exe", &fa, nullptr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&fa);
  ::close(out[1]);
  if (rc != 0) {
    ::close(out[0]);
    throw std::runtime_error("could not start the model preparation (posix_spawn " + std::to_string(rc) + ")");
  }
  std::string text;
  char buf[4096];
  for (ssize_t r; (r = ::read(out[0], buf, sizeof buf)) > 0;) text.append(buf, static_cast<size_t>(r));
  ::close(out[0]);
  int status = 0;
  ::waitpid(pid, &status, 0);
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
    throw std::runtime_error("model preparation failed (see the server log)");
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
  const size_t nl = text.rfind('\n');
  return nl == std::string::npos ? text : text.substr(nl + 1);
}

void set_switch(ServerContext &ctx, const std::string &state, const std::string &message) {
  std::lock_guard l(ctx.model_switch.mu);
  ctx.model_switch.state = state;
  ctx.model_switch.message = message;
}

// POST /models/config?det=tiny|small|medium&rec=...: prepare (download, build engines) in a child,
// then swap the models in between documents. Answers at once; GET /models shows the progress.
void handle_model_config(ServerContext &ctx, const drogon::HttpRequestPtr &req, Callback &&cb) {
  ModelConfig m = ctx.engine.models();
  auto tier = [&](const char *key, std::string &dst) {
    const std::string v = req->getParameter(key);
    if (v.empty()) return true;
    if (std::string_view(key) == "rec" ? !rec_tier_ok(v) : !det_tier_ok(v)) return false;
    dst = v;
    return true;
  };
  if (!tier("det", m.det_tier) || !tier("rec", m.rec_tier))
    return cb(error_response({drogon::k400BadRequest, "INVALID_PARAMETER", "det must be tiny, small or medium; rec tiny, small, medium or nano"}));
  if (!m.ocr) return cb(error_response({drogon::k400BadRequest, "OCR_OFF", "the server runs without OCR (--no-ocr)"}));
  if (ctx.draining.load())
    return cb(error_response({drogon::k503ServiceUnavailable, "SHUTTING_DOWN", "server is shutting down"}));
  {
    std::lock_guard l(ctx.model_switch.mu);
    auto &ms = ctx.model_switch;
    if (ms.state == "preparing" || ms.state == "loading")
      return cb(error_response({drogon::k409Conflict, "SWITCH_RUNNING", "a model switch is already running"}));
    ms.state = "preparing";
    ms.det = m.det_tier;
    ms.rec = m.rec_tier;
    ms.message = "downloading and building the engines (several minutes the first time)";
  }
  std::thread([&ctx, m]() mutable {
    try {
      m.dir = prepare_in_child(ctx, m);
      set_switch(ctx, "loading", "loading the new models (waits for running documents)");
      ctx.jobs.submit([&ctx, m](const JobStart &) {
        try {
          ctx.engine.reconfigure(m);
          set_switch(ctx, "done", "");
        } catch (const std::exception &e) {
          set_switch(ctx, "failed", e.what());
        }
      }, /*exclusive=*/true);
    } catch (const std::exception &e) {
      set_switch(ctx, "failed", e.what());
    }
  }).detach();
  cb(json_response(status_json(ctx)));
}

}  // namespace

void register_model_routes(ServerContext &ctx) {
  auto &app = drogon::app();
  app.registerHandler(
      "/models",
      [&ctx](const drogon::HttpRequestPtr &, Callback &&cb) { cb(json_response(status_json(ctx))); },
      {drogon::Get});
  app.registerHandler(
      "/models/load",
      [&ctx](const drogon::HttpRequestPtr &, Callback &&cb) {
        queued_op(ctx, std::move(cb), &Engine::load, "/models/load");
      },
      {drogon::Post});
  app.registerHandler(
      "/models/warmup",
      [&ctx](const drogon::HttpRequestPtr &, Callback &&cb) {
        queued_op(ctx, std::move(cb), &Engine::warmup, "/models/warmup");
      },
      {drogon::Post});
  app.registerHandler(
      "/models/unload",
      [&ctx](const drogon::HttpRequestPtr &, Callback &&cb) {
        queued_op(ctx, std::move(cb), &Engine::unload, "/models/unload");
      },
      {drogon::Post});
  app.registerHandler(
      "/models/config",
      [&ctx](const drogon::HttpRequestPtr &req, Callback &&cb) { handle_model_config(ctx, req, std::move(cb)); },
      {drogon::Post});
  app.registerHandler(
      "/models/idle_unload",
      [&ctx](const drogon::HttpRequestPtr &req, Callback &&cb) {
        const std::string &v = req->getParameter("seconds");
        char *end = nullptr;
        const double s = std::strtod(v.c_str(), &end);
        if (v.empty() || *end != '\0' || !(s >= 0) || s > 365 * 86400.0)
          return cb(error_response({drogon::k400BadRequest, "INVALID_PARAMETER", "seconds must be a number >= 0"}));
        ctx.engine.set_idle_unload(std::chrono::milliseconds(static_cast<long long>(s * 1000)));
        cb(json_response(status_json(ctx)));
      },
      {drogon::Put});
}

}  // namespace hp::server
