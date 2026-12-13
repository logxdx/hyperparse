#pragma once
// TensorRT's messages into hp's log (component "trt"): internal errors -> critical, errors -> error,
// warnings -> warning (debug while building engines: the builder's warnings are not actionable),
// info -> debug. Verbose messages (thousands per engine build) only with HP_TRT_VERBOSE=1, at debug.

#include <cstdlib>

#include <NvInfer.h>

#include "core/common/log/logger.h"

namespace hp::core::engine {

class TrtLogger : public nvinfer1::ILogger {
 public:
  explicit TrtLogger(bool builder = false) : builder_(builder) {}

  void log(Severity severity, const char *msg) noexcept override {
    using hp::core::log::Level;
    Level l = Level::Debug;
    switch (severity) {
      case Severity::kINTERNAL_ERROR: l = Level::Critical; break;
      case Severity::kERROR: l = Level::Error; break;
      case Severity::kWARNING: l = builder_ ? Level::Debug : Level::Warning; break;
      case Severity::kINFO: l = Level::Debug; break;
      case Severity::kVERBOSE:
        if (!verbose()) return;
        l = Level::Debug;
        break;
    }
    HP_LOG_AT(l, "trt", msg);
  }

 private:
  static bool verbose() {
    static const bool on = [] {
      const char *v = std::getenv("HP_TRT_VERBOSE");  // pre-commit-allow-getenv (logger bootstrap)
      return v && *v && *v != '0';
    }();
    return on;
  }
  bool builder_;
};

}  // namespace hp::core::engine
