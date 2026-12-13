#pragma once
// hyperparse_server HTTP API. Every route answers errors as
// {"error": {"code": "...", "message": "..."}}.
//
// Parsing (queued; see job_queue.h)
//   POST /parse          PDF in (raw body, multipart "file"/"pdf", or JSON
//                        {"pdf": "<base64>"}). JSON out: {"pages": [...], "stats": {...}},
//                        pages in page order; ?format=markdown returns the
//                        document as text/markdown instead.
//   POST /parse/stream   Same input; application/x-ndjson out, one event per line,
//                        pages as they complete (out of order):
//                          {"event":"meta","pages":N,"queue_ms":..}
//                          {"event":"page", <page>} | {"event":"page_error","page":i,"error":..}
//                          {"event":"end","pages":N,"failed":k,"stats":{..}}
//                          {"event":"error","code":..,"message":..}   (after the 200)
//   Query (both): ocr=auto|all|none, dpi=36..600 (OCR render DPI), formulas=0|1, tables=0|1
//   (LayoutNet table structure), order=0|1 (OrderNet reading order; 0 = XY-cut),
//   markdown=0|1 (per-page "markdown" field, default 1); /parse also format=json|markdown.
//
// Models
//   GET  /models                       loaded?, config, load/unload counts + timings, queue
//   POST /models/load|warmup|unload    queued behind running/waiting parses; answer = GET /models
//   PUT  /models/idle_unload?seconds=N idle-unload timeout (0 = never); immediate
//   POST /models/config?det=T&rec=T    other PP-OCRv6 tiers (tiny | small | medium): prepared in a
//                                      child process, then swapped in between documents; GET
//                                      /models shows "model_switch" (preparing, loading, done, failed)
//
// Admin
//   GET /health                 200 JSON: status, models_loaded, queue, uptime_s
//   GET /health/live            200 "ok" while the process serves HTTP
//   GET /health/ready           200 unless shutting down. Models load on demand, so
//                               an unloaded engine is still ready.
//   GET /metrics                Prometheus text (metrics.h)
//   GET /, /docs                endpoint index (JSON) and full API docs (text): api_docs.h.
//                               A browser (Accept: text/html) asking for / gets the web UI.
//   anything else               404 NOT_FOUND
//
// Logs (the most recent 5000 lines of this process)
//   GET  /logs?after=SEQ&level=L&limit=N  {"lines":[{seq,ts_ms,level,component,msg,fields}],"last_seq",
//                                         "level","counts"}; poll with after=last_seq for new lines
//   PUT  /logs/level?level=L              debug|info|warning|error|critical|off, while running
//   POST /logs/clear                      forget the kept lines
//
// Web UI
//   GET /ui                     upload a PDF, watch its pages stream in, read the
//                               Markdown / JSON (server/ui/dist/index.html, embedded)

#include <drogon/HttpRequest.h>
#include <drogon/HttpResponse.h>

#include "context.h"

namespace hp::server {

void register_parse_routes(ServerContext &ctx);
void register_model_routes(ServerContext &ctx);
// Health, metrics, and the request-id / timing / metrics middleware.
void register_admin_routes(ServerContext &ctx);
void register_ui_routes(ServerContext &ctx);
// GET /logs, PUT /logs/level, POST /logs/clear (log_routes.cpp).
void register_log_routes(ServerContext &ctx);

// The web UI page, and whether a request is a browser asking for HTML.
drogon::HttpResponsePtr ui_page_response();
bool wants_html(const drogon::HttpRequestPtr &req);

}  // namespace hp::server
