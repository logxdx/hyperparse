#include "core/engine/trt/engine_loader.h"
#include "core/common/log/logger.h"

#include <fstream>
#include <mutex>
#include <vector>

#include "core/engine/trt/trt_logger.h"

namespace hp::core::engine {

namespace {

// The logger must outlive the IRuntime AND every engine deserialized from it
// (TensorRT requirement). An intentionally-leaked singleton guarantees that
// regardless of static-destruction order — a member of the static CacheState
// could be destroyed while an engine (holding the runtime alive via its deleter)
// still exists, leaving the live runtime with a dangling logger (use-after-free).
nvinfer1::ILogger &cache_logger() {
  static TrtLogger *logger = new TrtLogger();
  return *logger;
}

// The IRuntime is constructed on first use and shared via each engine's deleter,
// so it is guaranteed to outlive every engine deserialized from it regardless of
// static-destruction order (TensorRT requires the runtime to outlive its engines).
struct CacheState {
  std::mutex mu;
  std::shared_ptr<nvinfer1::IRuntime> runtime;
};

CacheState &state() {
  static CacheState s;
  return s;
}

std::vector<char> read_file(const std::string &path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f.good())
    return {};
  const std::streampos pos = f.tellg();
  if (pos < 0)
    return {};
  std::vector<char> buf(static_cast<std::size_t>(pos));
  f.seekg(0, std::ios::beg);
  f.read(buf.data(), pos);
  return buf;
}

} // namespace

// Engines are ALWAYS private: every caller deserializes its own ICudaEngine.
//
// Sharing one engine across the pool's execution contexts is the "supported"
// TensorRT pattern, but in practice N contexts enqueuing concurrently on one
// MULTI-PROFILE engine corrupt output under load — rec (small/large profiles)
// decodes text boxes to blank while single-profile det is unaffected (the exact
// "det finds the boxes, rec blank" failure). One execution context per engine is
// the structurally-safe shape and matches the pre-cache design; the VRAM saved
// by sharing is irrelevant on a GPU-compute-bound stack. There is no concurrency-
// safe way to share that keeps the throughput, so sharing is not offered.
std::shared_ptr<nvinfer1::ICudaEngine>
load_engine(const std::string &trt_path) {
  // Read the engine blob OUTSIDE the cache lock — only runtime creation +
  // deserialize need serialization, so concurrent cold starts don't queue on
  // each other's disk I/O.
  const std::vector<char> blob = read_file(trt_path);
  if (blob.empty()) {
    HP_LOG_ERROR("trt", "cannot read engine file", "plan", trt_path);
    return nullptr;
  }

  CacheState &s = state();
  std::lock_guard<std::mutex> lock(s.mu);

  if (!s.runtime) {
    s.runtime.reset(nvinfer1::createInferRuntime(cache_logger()));
    if (!s.runtime) {
      HP_LOG_ERROR("trt", "cannot create the TensorRT runtime", "plan", trt_path);
      return nullptr;
    }
  }

  nvinfer1::ICudaEngine *raw =
      s.runtime->deserializeCudaEngine(blob.data(), blob.size());
  if (!raw) {
    HP_LOG_ERROR("trt", "cannot deserialize engine (built by another TensorRT version or GPU?)", "plan", trt_path);
    return nullptr;
  }

  // Capture the shared runtime in the deleter so it outlives this engine no
  // matter the static-destruction order.
  return std::shared_ptr<nvinfer1::ICudaEngine>(
      raw, [rt = s.runtime](nvinfer1::ICudaEngine *p) { delete p; });
}

} // namespace hp::core::engine
