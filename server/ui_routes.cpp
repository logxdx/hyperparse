// GET /ui: the web UI, one self-contained page (server/ui/dist/index.html, embedded at
// build time). It talks to the same public API: POST /parse/stream, GET /models.

#include <drogon/HttpAppFramework.h>

#include "request.h"
#include "routes.h"
#include "ui_html.h"

namespace hp::server {

drogon::HttpResponsePtr ui_page_response() {
  auto resp = drogon::HttpResponse::newHttpResponse();
  resp->setBody(std::string(kUiHtml, sizeof(kUiHtml) - 1));
  resp->setContentTypeString("text/html; charset=utf-8");
  resp->addHeader("Cache-Control", "no-cache");
  return resp;
}

bool wants_html(const drogon::HttpRequestPtr &req) {
  return req->getHeader("accept").find("text/html") != std::string::npos;
}

void register_ui_routes(ServerContext &) {
  drogon::app().registerHandler(
      "/ui", [](const drogon::HttpRequestPtr &, Callback &&cb) { cb(ui_page_response()); }, {drogon::Get});
}

}  // namespace hp::server
