#pragma once
// hp's logger: one line per event on standard error, five levels, a component tag, key=value fields.
//
//   HP_LOG_INFO("models", "engine ready", "plan", name, "seconds", s);
//   -> 2026-12-14 14:03:22.481 INFO     models  engine ready  plan=tablenet15_fp16.plan seconds=12.300
//
// Levels (lowest first): debug (diagnostics, TensorRT's notes, per-item traces), info (what a run did),
// warning (something was off but the run continues), error (an operation failed), critical (the process
// cannot go on). Lines below the configured level are dropped before their arguments are evaluated.
//
// Configuration: --log-level / --log-format on every hp program, else env HP_LOG_LEVEL
// (debug|info|warning|error|critical|off; default info) and HP_LOG_FORMAT (text|json; default text).
// Text lines are coloured when standard error is a terminal (NO_COLOR=1 turns that off). JSON lines:
// {"ts":"<UTC ISO>","level":"warning","component":"trt","msg":"...",<fields>}.
//
// hyperparse_server also keeps the most recent lines in memory (enable_history) for GET /logs.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <unistd.h>

namespace hp::core::log {

enum class Level : int { Debug = 0, Info = 1, Warning = 2, Error = 3, Critical = 4, Off = 5 };
enum class Format : int { Text = 0, Json = 1 };

inline const char *level_name(Level l) {
  switch (l) {
    case Level::Debug: return "debug";
    case Level::Info: return "info";
    case Level::Warning: return "warning";
    case Level::Error: return "error";
    case Level::Critical: return "critical";
    case Level::Off: return "off";
  }
  return "info";
}

// "debug" | "info" | "warning" (or "warn") | "error" | "critical" | "off", any case. False if unknown.
inline bool parse_level(std::string_view s, Level &out) {
  std::string v(s);
  for (char &c : v) c = static_cast<char>(c >= 'A' && c <= 'Z' ? c + 32 : c);
  if (v == "debug") out = Level::Debug;
  else if (v == "info") out = Level::Info;
  else if (v == "warning" || v == "warn") out = Level::Warning;
  else if (v == "error") out = Level::Error;
  else if (v == "critical") out = Level::Critical;
  else if (v == "off" || v == "none") out = Level::Off;
  else return false;
  return true;
}

inline bool parse_format(std::string_view s, Format &out) {
  if (s == "text") out = Format::Text;
  else if (s == "json") out = Format::Json;
  else return false;
  return true;
}

// ── Configuration (env at first use; set_* from command-line flags) ────────────────────────────

struct State {
  std::atomic<int> level{static_cast<int>(Level::Info)};
  std::atomic<int> format{static_cast<int>(Format::Text)};
  std::atomic<bool> color{false};
  State() {
    Level l;
    if (const char *s = std::getenv("HP_LOG_LEVEL"); s && parse_level(s, l))  // pre-commit-allow-getenv (logger bootstrap)
      level = static_cast<int>(l);
    Format f;
    if (const char *s = std::getenv("HP_LOG_FORMAT"); s && parse_format(s, f))  // pre-commit-allow-getenv (logger bootstrap)
      format = static_cast<int>(f);
    const char *no_color = std::getenv("NO_COLOR");  // pre-commit-allow-getenv (logger bootstrap)
    color = ::isatty(STDERR_FILENO) && !(no_color && *no_color);
  }
};

inline State &state() {
  static State s;
  return s;
}

inline Level level() { return static_cast<Level>(state().level.load(std::memory_order_relaxed)); }
inline Format format() { return static_cast<Format>(state().format.load(std::memory_order_relaxed)); }
inline void set_level(Level l) { state().level.store(static_cast<int>(l), std::memory_order_relaxed); }
inline void set_format(Format f) { state().format.store(static_cast<int>(f), std::memory_order_relaxed); }
inline bool enabled(Level l) { return l != Level::Off && static_cast<int>(l) >= state().level.load(std::memory_order_relaxed); }

// Command-line flags, shared by hyperparse, hyperparse_cpu and hyperparse_server.
inline void set_level_flag(std::string_view v) {
  Level l;
  if (!parse_level(v, l))
    throw std::runtime_error("--log-level: expected debug|info|warning|error|critical|off, got '" + std::string(v) + "'");
  set_level(l);
}
inline void set_format_flag(std::string_view v) {
  Format f;
  if (!parse_format(v, f)) throw std::runtime_error("--log-format: expected text|json, got '" + std::string(v) + "'");
  set_format(f);
}
inline constexpr const char *kUsage =
    "Logging (standard error):\n"
    "  --log-level L          debug | info (default) | warning | error | critical | off\n"
    "                         (env HP_LOG_LEVEL); debug adds stage timings and TensorRT's notes\n"
    "  -v, --verbose          --log-level debug\n"
    "  -q, --quiet            --log-level warning: only problems\n"
    "  --log-format F         text (default; coloured on a terminal, NO_COLOR=1 turns that off)\n"
    "                         | json (one object per line; env HP_LOG_FORMAT)\n";

// ── In-memory history (hyperparse_server's GET /logs)───────────────────────────────────────────

struct Record {
  uint64_t seq = 0;
  int64_t ts_ms = 0;  // Unix time, milliseconds
  Level level = Level::Info;
  std::string component, msg;
  std::string fields;  // a JSON object: {"key":value,...}
};

class History {
 public:
  void enable(size_t capacity) {
    std::lock_guard<std::mutex> lk(mu_);
    cap_ = capacity;
    while (buf_.size() > cap_) buf_.pop_front();
  }
  bool on() const { return cap_.load(std::memory_order_relaxed) > 0; }
  void push(Record r) {
    std::lock_guard<std::mutex> lk(mu_);
    if (cap_ == 0) return;
    r.seq = next_++;
    ++counts_[static_cast<int>(r.level)];
    buf_.push_back(std::move(r));
    while (buf_.size() > cap_) buf_.pop_front();
  }
  // Records after `after` (a seq), at `min` or above, the newest `limit` of them, oldest first.
  std::vector<Record> since(uint64_t after, Level min, size_t limit) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<Record> out;
    for (auto it = buf_.rbegin(); it != buf_.rend() && out.size() < limit; ++it) {
      if (it->seq <= after) break;
      if (static_cast<int>(it->level) >= static_cast<int>(min)) out.push_back(*it);
    }
    return {out.rbegin(), out.rend()};
  }
  uint64_t last_seq() const {
    std::lock_guard<std::mutex> lk(mu_);
    return next_ - 1;
  }
  // Lines logged per level since the start (debug .. critical).
  std::vector<uint64_t> counts() const {
    std::lock_guard<std::mutex> lk(mu_);
    return {counts_, counts_ + 5};
  }
  void clear() {
    std::lock_guard<std::mutex> lk(mu_);
    buf_.clear();
  }

 private:
  mutable std::mutex mu_;
  std::deque<Record> buf_;
  std::atomic<size_t> cap_{0};
  uint64_t next_ = 1;
  uint64_t counts_[5] = {};
};

inline History &history() {
  static History h;
  return h;
}
inline void enable_history(size_t capacity) { history().enable(capacity); }

// ── Formatting helpers (every write is truncation-safe) ─────────────────────────────────────────

namespace detail {

// Advance the write cursor by a formatter's return value, clamped to what can actually have been written.
// snprintf reports the would-be length on truncation; advancing by that would walk past the buffer.
inline void advance(char *&p, size_t &rem, int n) {
  if (n < 0 || rem == 0) return;
  size_t adv = static_cast<size_t>(n);
  if (adv >= rem) adv = rem - 1;
  p += adv;
  rem -= adv;
}

inline void put(char *&p, size_t &rem, std::string_view s) {
  const size_t n = rem > 1 ? std::min(s.size(), rem - 1) : 0;
  std::memcpy(p, s.data(), n);
  p += n;
  rem -= n;
  *p = '\0';
}

inline void put_json_string(char *&p, size_t &rem, std::string_view s) {
  put(p, rem, "\"");
  for (char c : s) {
    if (rem < 4) break;
    switch (c) {
      case '"': put(p, rem, "\\\""); break;
      case '\\': put(p, rem, "\\\\"); break;
      case '\n': put(p, rem, "\\n"); break;
      case '\r': put(p, rem, "\\r"); break;
      case '\t': put(p, rem, "\\t"); break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) advance(p, rem, std::snprintf(p, rem, "\\u%04x", c));
        else put(p, rem, std::string_view(&c, 1));
    }
  }
  put(p, rem, "\"");
}

// A text-format value: bare unless it is empty or has a space, quote or '=' in it.
inline void put_text_string(char *&p, size_t &rem, std::string_view s) {
  if (!s.empty() && s.find_first_of(" \"=\t\n") == std::string_view::npos) put(p, rem, s);
  else put_json_string(p, rem, s);
}

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-truncation"
template <typename T>
void put_number(char *&p, size_t &rem, T v) {
  if constexpr (std::is_same_v<T, bool>) put(p, rem, v ? "true" : "false");
  else if constexpr (std::is_floating_point_v<T>) {
    // Rounded to what is readable: 2277, 12.3, 0.123.
    const double d = static_cast<double>(v), a = d < 0 ? -d : d;
    advance(p, rem, std::snprintf(p, rem, a >= 100 ? "%.0f" : a >= 10 ? "%.1f" : "%.3g", d));
  }
  else if constexpr (std::is_signed_v<T>) advance(p, rem, std::snprintf(p, rem, "%lld", static_cast<long long>(v)));
  else advance(p, rem, std::snprintf(p, rem, "%llu", static_cast<unsigned long long>(v)));
}
#pragma GCC diagnostic pop

template <typename V>
void put_value(char *&p, size_t &rem, const V &v, bool json) {
  using T = std::decay_t<V>;
  if constexpr (std::is_arithmetic_v<T>) put_number(p, rem, v);
  else if (json) put_json_string(p, rem, std::string_view(v));
  else put_text_string(p, rem, std::string_view(v));
}

inline void put_kvs(char *&, size_t &, bool, bool) {}

template <typename V, typename... Rest>
void put_kvs(char *&p, size_t &rem, bool json, bool first, std::string_view key, const V &val, const Rest &...rest) {
  if (json) {
    if (!first) put(p, rem, ",");
    put_json_string(p, rem, key);
    put(p, rem, ":");
  } else {
    put(p, rem, " ");
    put(p, rem, key);
    put(p, rem, "=");
  }
  put_value(p, rem, val, json);
  put_kvs(p, rem, json, false, rest...);
}

inline int64_t now_ms() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch())
      .count();
}

inline void put_time(char *&p, size_t &rem, int64_t ms, bool utc_iso) {
  const std::time_t secs = static_cast<std::time_t>(ms / 1000);
  std::tm tm{};
  if (utc_iso) gmtime_r(&secs, &tm);
  else localtime_r(&secs, &tm);
  advance(p, rem, std::snprintf(p, rem, utc_iso ? "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ" : "%04d-%02d-%02d %02d:%02d:%02d.%03d",
                                tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec,
                                static_cast<int>(ms % 1000)));
}

inline std::mutex &write_mutex() {
  static std::mutex m;
  return m;
}

}  // namespace detail

// ── The log call ────────────────────────────────────────────────────────────────────────────────

template <typename... KVs>
void log_msg(Level lvl, std::string_view component, std::string_view msg, const KVs &...kvs) {
  static_assert(sizeof...(KVs) % 2 == 0, "log fields come in key, value pairs");
  if (!enabled(lvl)) return;
  const int64_t ms = detail::now_ms();
  const bool json = format() == Format::Json;

  thread_local char fields[3072];  // the fields as a JSON object (JSON lines and the history)
  char *fp = fields;
  size_t frem = sizeof(fields);
  detail::put(fp, frem, "{");
  detail::put_kvs(fp, frem, true, true, kvs...);
  detail::put(fp, frem, "}");

  thread_local char line[4096];
  char *p = line;
  size_t rem = sizeof(line) - 2;  // room for '\n' + NUL
  if (json) {
    detail::put(p, rem, "{\"ts\":\"");
    detail::put_time(p, rem, ms, true);
    detail::put(p, rem, "\",\"level\":\"");
    detail::put(p, rem, level_name(lvl));
    detail::put(p, rem, "\",\"component\":");
    detail::put_json_string(p, rem, component);
    detail::put(p, rem, ",\"msg\":");
    detail::put_json_string(p, rem, msg);
    if (fp - fields > 2) {  // non-empty: splice the object's members in
      detail::put(p, rem, ",");
      detail::put(p, rem, std::string_view(fields + 1, static_cast<size_t>(fp - fields - 2)));
    }
    detail::put(p, rem, "}");
  } else {
    static constexpr const char *kName[] = {"DEBUG   ", "INFO    ", "WARNING ", "ERROR   ", "CRITICAL"};
    static constexpr const char *kColor[] = {"\033[2m", "\033[32m", "\033[33m", "\033[31m", "\033[1;37;41m"};
    const bool color = state().color.load(std::memory_order_relaxed);
    const int li = static_cast<int>(lvl);
    if (color) detail::put(p, rem, "\033[2m");
    detail::put_time(p, rem, ms, false);
    detail::put(p, rem, color ? "\033[0m " : " ");
    if (color) detail::put(p, rem, kColor[li]);
    detail::put(p, rem, kName[li]);
    if (color) detail::put(p, rem, "\033[0m\033[36m");
    detail::advance(p, rem, std::snprintf(p, rem, " %-7.*s ", static_cast<int>(component.size()), component.data()));
    if (color) detail::put(p, rem, lvl == Level::Debug ? "\033[0m\033[2m" : "\033[0m");
    detail::put(p, rem, msg);
    if (sizeof...(KVs) > 0) {
      if (color) detail::put(p, rem, "\033[0m\033[2m");
      detail::put(p, rem, " ");
      detail::put_kvs(p, rem, false, true, kvs...);
    }
    if (color) detail::put(p, rem, "\033[0m");
  }
  *p++ = '\n';
  *p = '\0';
  {
    std::lock_guard<std::mutex> lk(detail::write_mutex());
    std::fwrite(line, 1, static_cast<size_t>(p - line), stderr);
  }
  if (history().on())
    history().push({0, ms, lvl, std::string(component), std::string(msg), std::string(fields, static_cast<size_t>(fp - fields))});
}

// ── Per-call-site rate limiting ─────────────────────────────────────────────────────────────────
// A hot error path (say 1000 requests/s) must not flood the log: each *_RL call site logs at most N lines per
// window and then one "suppressed N lines" line. HP_LOG_RATELIMIT: "0" off, "N" lines per 1 s, "N:W_MS".

struct RateLimitConfig {
  int max_logs_per_window;
  long window_ms;
};

inline const RateLimitConfig &ratelimit_config() {
  static const RateLimitConfig cfg = [] {
    RateLimitConfig c{10, 1000};
    if (const char *s = std::getenv("HP_LOG_RATELIMIT")) {  // pre-commit-allow-getenv (logger bootstrap)
      char *end = nullptr;
      const long n = std::strtol(s, &end, 10);
      if (end != s) {
        c.max_logs_per_window = static_cast<int>(n);
        if (end && *end == ':') {
          char *end2 = nullptr;
          const long w = std::strtol(end + 1, &end2, 10);
          if (end2 != end + 1 && w > 0) c.window_ms = w;
        }
      }
    }
    return c;
  }();
  return cfg;
}

struct RateLimitSlot {
  std::atomic<long long> window_start_ms{0};
  std::atomic<int> count{0};
  std::atomic<int> suppressed{0};
};

// 1: log this call; 0: suppress it. suppressed_to_emit > 0: lines dropped in the window that just ended.
inline int ratelimit_check(RateLimitSlot &slot, int &suppressed_to_emit) {
  suppressed_to_emit = 0;
  const auto &cfg = ratelimit_config();
  if (cfg.max_logs_per_window <= 0) return 1;
  const long long now_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
  long long ws = slot.window_start_ms.load(std::memory_order_relaxed);
  if ((ws == 0 || now_ms - ws >= cfg.window_ms) &&
      slot.window_start_ms.compare_exchange_strong(ws, now_ms, std::memory_order_acq_rel)) {
    suppressed_to_emit = slot.suppressed.exchange(0, std::memory_order_acq_rel);
    slot.count.store(1, std::memory_order_release);
    return 1;
  }
  if (slot.count.fetch_add(1, std::memory_order_acq_rel) < cfg.max_logs_per_window) return 1;
  slot.suppressed.fetch_add(1, std::memory_order_relaxed);
  return 0;
}

}  // namespace hp::core::log

// ── Macros: HP_LOG_<LEVEL>(component, message, key, value, ...) ─────────────────────────────────
// Prefixed HP_ so they don't collide with Drogon/trantor's LOG_* macros. Arguments are not evaluated when the
// level is off, so a message may be built with std::format at no cost on a quiet run.

#define HP_LOG_AT(level, component, msg, ...)                                                    \
  do {                                                                                           \
    if (::hp::core::log::enabled(level)) ::hp::core::log::log_msg(level, component, msg, ##__VA_ARGS__); \
  } while (0)

#define HP_LOG_DEBUG(component, msg, ...) HP_LOG_AT(::hp::core::log::Level::Debug, component, msg, ##__VA_ARGS__)
#define HP_LOG_INFO(component, msg, ...) HP_LOG_AT(::hp::core::log::Level::Info, component, msg, ##__VA_ARGS__)
#define HP_LOG_WARN(component, msg, ...) HP_LOG_AT(::hp::core::log::Level::Warning, component, msg, ##__VA_ARGS__)
#define HP_LOG_ERROR(component, msg, ...) HP_LOG_AT(::hp::core::log::Level::Error, component, msg, ##__VA_ARGS__)
#define HP_LOG_CRITICAL(component, msg, ...) HP_LOG_AT(::hp::core::log::Level::Critical, component, msg, ##__VA_ARGS__)

#define HP_LOG_STRINGIZE_INNER(x) #x
#define HP_LOG_STRINGIZE(x) HP_LOG_STRINGIZE_INNER(x)

#define HP_LOG_RATELIMITED(level, component, msg, ...)                                                 \
  do {                                                                                                 \
    if (!::hp::core::log::enabled(level)) break;                                                       \
    static ::hp::core::log::RateLimitSlot _hp_rl_slot;                                                 \
    int _hp_rl_drained = 0;                                                                            \
    const int _hp_rl_pass = ::hp::core::log::ratelimit_check(_hp_rl_slot, _hp_rl_drained);             \
    if (_hp_rl_drained > 0)                                                                            \
      ::hp::core::log::log_msg(level, component, "suppressed repeated lines", "site",                  \
                               ::std::string_view(__FILE__ ":" HP_LOG_STRINGIZE(__LINE__)), "count", _hp_rl_drained); \
    if (_hp_rl_pass) ::hp::core::log::log_msg(level, component, msg, ##__VA_ARGS__);                   \
  } while (0)

#define HP_LOG_DEBUG_RL(component, msg, ...) HP_LOG_RATELIMITED(::hp::core::log::Level::Debug, component, msg, ##__VA_ARGS__)
#define HP_LOG_INFO_RL(component, msg, ...) HP_LOG_RATELIMITED(::hp::core::log::Level::Info, component, msg, ##__VA_ARGS__)
#define HP_LOG_WARN_RL(component, msg, ...) HP_LOG_RATELIMITED(::hp::core::log::Level::Warning, component, msg, ##__VA_ARGS__)
#define HP_LOG_ERROR_RL(component, msg, ...) HP_LOG_RATELIMITED(::hp::core::log::Level::Error, component, msg, ##__VA_ARGS__)
