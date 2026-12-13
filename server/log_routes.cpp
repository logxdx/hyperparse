// The server's recent log lines (core/common/log/logger.h keeps the last 5000 in memory) for the web UI's
// Logs view and for scripts:
//   GET  /logs?after=SEQ&level=L&limit=N   lines after SEQ at level L or above, oldest first (N <= 2000)
//   PUT  /logs/level?level=L               change the log level while running (stderr and history)
//   POST /logs/clear                       forget the kept lines
// Lines from the page-worker processes go to stderr only.

#include <charconv>
#include <string>

#include <drogon/HttpAppFramework.h>
#include <nlohmann/json.hpp>

#include "request.h"
#include "routes.h"
#include "core/common/log/logger.h"

namespace hp::server {
namespace {

namespace lg = hp::core::log;

nlohmann::json counts_json() {
  const auto c = lg::history().counts();
  return {{"debug", c[0]}, {"info", c[1]}, {"warning", c[2]}, {"error", c[3]}, {"critical", c[4]}};
}

uint64_t to_u64(const std::string &s, uint64_t fallback) {
  uint64_t v = 0;
  const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
  return ec == std::errc{} && p == s.data() + s.size() ? v : fallback;
}

}  // namespace

void register_log_routes(ServerContext &) {
  auto &app = drogon::app();
  app.registerHandler(
      "/logs",
      [](const drogon::HttpRequestPtr &req, Callback &&cb) {
        lg::Level min = lg::Level::Debug;
        if (const std::string l = req->getParameter("level"); !l.empty() && !lg::parse_level(l, min))
          return cb(error_response({drogon::k400BadRequest, "BAD_LEVEL", "level: debug|info|warning|error|critical"}));
        const uint64_t after = to_u64(req->getParameter("after"), 0);
        const size_t limit = std::min<uint64_t>(to_u64(req->getParameter("limit"), 500), 2000);
        nlohmann::json lines = nlohmann::json::array();
        for (const lg::Record &r : lg::history().since(after, min, limit)) {
          nlohmann::json fields = nlohmann::json::parse(r.fields, nullptr, false);
          lines.push_back({{"seq", r.seq},
                           {"ts_ms", r.ts_ms},
                           {"level", lg::level_name(r.level)},
                           {"component", r.component},
                           {"msg", r.msg},
                           {"fields", fields.is_discarded() ? nlohmann::json::object() : fields}});
        }
        cb(json_response({{"lines", lines},
                          {"last_seq", lg::history().last_seq()},
                          {"level", lg::level_name(lg::level())},
                          {"counts", counts_json()}}));
      },
      {drogon::Get});
  app.registerHandler(
      "/logs/level",
      [](const drogon::HttpRequestPtr &req, Callback &&cb) {
        lg::Level l;
        if (!lg::parse_level(req->getParameter("level"), l))
          return cb(error_response({drogon::k400BadRequest, "BAD_LEVEL", "level: debug|info|warning|error|critical|off"}));
        lg::set_level(l);
        HP_LOG_INFO("server", "log level changed", "level", lg::level_name(l));
        cb(json_response({{"level", lg::level_name(l)}}));
      },
      {drogon::Put});
  app.registerHandler(
      "/logs/clear",
      [](const drogon::HttpRequestPtr &, Callback &&cb) {
        lg::history().clear();
        cb(json_response({{"cleared", true}, {"last_seq", lg::history().last_seq()}}));
      },
      {drogon::Post});
}

}  // namespace hp::server
