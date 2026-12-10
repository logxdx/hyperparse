// gputrace: a CUPTI activity tracer to LD_PRELOAD into hyperparse (no Nsight needed).
//
//   g++ -O2 -shared -fPIC -o libgputrace.so tools/gputrace/gputrace.cpp \
//       -I/opt/cuda/include -L/opt/cuda/targets/x86_64-linux/lib -lcupti
//   LD_PRELOAD=./libgputrace.so GPUTRACE_OUT=trace.txt hyperparse doc.pdf
//
// On exit it writes: wall span of GPU activity, the time the GPU was busy (union of all kernel,
// memcpy and memset intervals) and idle, per-stream busy time, and kernels grouped by name (count,
// total, mean), largest first. GPUTRACE_TOP (default 40) limits the kernel list. Only the process
// that uses CUDA records anything (hyperparse's page workers fork before CUDA and never touch it).

#include <cupti.h>

#include <algorithm>
#include <atomic>
#include <unistd.h>
#include <chrono>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cxxabi.h>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

struct Agg {
  uint64_t count = 0, ns = 0;
};

// Heap-allocated and never destroyed: CUPTI can deliver its last buffers during process teardown,
// after this library's static objects would be gone.
struct State {
  std::mutex mu;
  std::unordered_map<std::string, Agg> kernels;  // by demangled name
  std::map<uint32_t, uint64_t> stream_busy;      // stream id -> summed ns
  Agg memcpy_h2d, memcpy_d2h, memcpy_other, memsets;
  std::vector<std::pair<uint64_t, uint64_t>> spans;  // every activity interval
  bool reported = false;
};
State &st = *new State;
auto &mu = st.mu;
auto &kernels = st.kernels;
auto &stream_busy = st.stream_busy;
auto &memcpy_h2d = st.memcpy_h2d, &memcpy_d2h = st.memcpy_d2h, &memcpy_other = st.memcpy_other, &memsets = st.memsets;
auto &spans = st.spans;
std::atomic<bool> enabled{false};
pid_t owner = 0;  // the process that loaded the tracer (forked workers must not report)

std::string demangle(const char *n) {
  if (!n) return "?";
  int st = 0;
  char *d = abi::__cxa_demangle(n, nullptr, nullptr, &st);
  std::string s = st == 0 && d ? d : n;
  std::free(d);
  // Drop template arguments and parameters: group kernels by their base name. "(anonymous namespace)::" is not a
  // parameter list: remove it first, or every kernel in an anonymous namespace groups as its enclosing namespace.
  for (size_t a; (a = s.find("(anonymous namespace)::")) != std::string::npos;) s.erase(a, 23);
  const size_t p = s.find('(');
  if (p != std::string::npos) s.resize(p);
  return s.size() > 140 ? s.substr(0, 140) : s;
}

void CUPTIAPI buffer_requested(uint8_t **buffer, size_t *size, size_t *max_records) {
  *size = 8 << 20;
  *buffer = static_cast<uint8_t *>(std::aligned_alloc(8, *size));
  *max_records = 0;
}

void CUPTIAPI buffer_completed(CUcontext, uint32_t, uint8_t *buffer, size_t, size_t valid) {
  CUpti_Activity *r = nullptr;
  std::lock_guard l(mu);
  if (st.reported) {  // a late buffer at teardown: the report is written
    std::free(buffer);
    return;
  }
  while (cuptiActivityGetNextRecord(buffer, valid, &r) == CUPTI_SUCCESS) {
    switch (r->kind) {
      case CUPTI_ACTIVITY_KIND_KERNEL:
      case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
        auto *k = reinterpret_cast<CUpti_ActivityKernel13 *>(r);
        Agg &a = kernels[demangle(k->name)];
        ++a.count;
        a.ns += k->end - k->start;
        stream_busy[k->streamId] += k->end - k->start;
        spans.emplace_back(uint64_t{k->start}, uint64_t{k->end});
        break;
      }
      case CUPTI_ACTIVITY_KIND_MEMCPY: {
        auto *m = reinterpret_cast<CUpti_ActivityMemcpy7 *>(r);
        Agg &a = m->copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_HTOD   ? memcpy_h2d
                 : m->copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_DTOH ? memcpy_d2h
                                                                  : memcpy_other;
        ++a.count;
        a.ns += m->end - m->start;
        stream_busy[m->streamId] += m->end - m->start;
        spans.emplace_back(uint64_t{m->start}, uint64_t{m->end});
        break;
      }
      case CUPTI_ACTIVITY_KIND_MEMSET: {
        auto *m = reinterpret_cast<CUpti_ActivityMemset5 *>(r);
        ++memsets.count;
        memsets.ns += m->end - m->start;
        stream_busy[m->streamId] += m->end - m->start;
        spans.emplace_back(uint64_t{m->start}, uint64_t{m->end});
        break;
      }
      default:
        break;
    }
  }
  std::free(buffer);
}

void report() {
  if (getpid() != owner || !enabled.exchange(false)) return;
  cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
  std::lock_guard l(mu);
  st.reported = true;
  if (spans.empty()) return;
  const char *path = std::getenv("GPUTRACE_OUT");
  FILE *f = path ? std::fopen(path, "w") : stderr;
  if (!f) f = stderr;
  std::sort(spans.begin(), spans.end());
  uint64_t busy = 0, cur_s = spans[0].first, cur_e = spans[0].second, lo = spans[0].first, hi = 0;
  for (const auto &[s, e] : spans) {
    hi = std::max(hi, e);
    if (s > cur_e) {
      busy += cur_e - cur_s;
      cur_s = s;
      cur_e = e;
    } else {
      cur_e = std::max(cur_e, e);
    }
  }
  busy += cur_e - cur_s;
  const double span_ms = (hi - lo) / 1e6, busy_ms = busy / 1e6;
  std::fprintf(f, "gputrace: GPU activity span %.1f ms, busy %.1f ms (%.1f%%), idle %.1f ms\n", span_ms, busy_ms,
               100.0 * busy_ms / std::max(span_ms, 1e-9), span_ms - busy_ms);
  std::fprintf(f, "memcpy H2D %lu x %.1f ms, D2H %lu x %.1f ms, other %lu x %.1f ms; memset %lu x %.1f ms\n",
               memcpy_h2d.count, memcpy_h2d.ns / 1e6, memcpy_d2h.count, memcpy_d2h.ns / 1e6, memcpy_other.count,
               memcpy_other.ns / 1e6, memsets.count, memsets.ns / 1e6);
  std::fprintf(f, "streams (summed activity, overlapping kernels counted each):\n");
  for (const auto &[id, ns] : stream_busy) std::fprintf(f, "  stream %-6u %10.1f ms\n", id, ns / 1e6);
  std::vector<std::pair<std::string, Agg>> v(kernels.begin(), kernels.end());
  std::sort(v.begin(), v.end(), [](const auto &a, const auto &b) { return a.second.ns > b.second.ns; });
  uint64_t total = 0;
  for (const auto &kv : v) total += kv.second.ns;
  const int top = std::getenv("GPUTRACE_TOP") ? std::atoi(std::getenv("GPUTRACE_TOP")) : 40;
  std::fprintf(f, "kernels: %zu names, %.1f ms total\n%10s %8s %10s %6s  name\n", v.size(), total / 1e6, "ms", "count",
               "us/call", "%");
  for (int i = 0; i < (int)v.size() && i < top; ++i)
    std::fprintf(f, "%10.2f %8lu %10.2f %6.2f  %s\n", v[i].second.ns / 1e6, v[i].second.count,
                 v[i].second.ns / 1e3 / std::max<uint64_t>(v[i].second.count, 1), 100.0 * v[i].second.ns / total,
                 v[i].first.c_str());
  if (f != stderr) std::fclose(f);
}

__attribute__((constructor)) void start() {
  if (std::getenv("GPUTRACE_OFF")) return;
  if (cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed) != CUPTI_SUCCESS) return;
  cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
  cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY);
  cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET);
  enabled = true;
  owner = getpid();
  std::atexit(report);
}

}  // namespace
