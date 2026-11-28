#pragma once
// Fitting the models to the GPU's free memory, so hyperparse runs on smaller cards
// (and next to other GPU programs) instead of failing in the middle of a load.
//
// Before a load, the engine reads the device's free memory and compares it with
// what the requested models need (the per-model footprints measured below). In
// auto mode, models that only some documents use are left out until the rest
// fits: first the formula model, then LayoutNet tables. Parses still work without
// them: formulas stay as their layout boxes, tables fall back to the text-geometry
// grid. If even the core set (layout, OCR, reading order) does not fit, the load
// fails with a message that says how much memory is needed and how much is free.
//
// Measured device memory per model (MiB, RTX 4050 Laptop, TensorRT 11.5; the
// "GPU memory" line of `hyperparse`): see kModelMiB in gpu_memory.cpp.

#include <cstddef>
#include <string>
#include <vector>

#include "model_set.h"

namespace hp {

enum class GpuMemoryMode {
  kAuto,  // leave out optional models until the rest fits the free memory
  kFull,  // load everything that was asked for, whatever the free memory
};

struct GpuInfo {
  bool ok = false;
  std::string name;
  int sm = 0;               // compute capability, e.g. 89
  double total_mib = 0, free_mib = 0;
};

// The current device; ok == false without a usable CUDA GPU. Creates the CUDA
// context of the calling process if there is none yet.
[[nodiscard]] GpuInfo query_gpu();

struct GpuMemoryPlan {
  std::string profile = "full";        // "full", or "lean" when a model was left out
  std::vector<std::string> left_out;   // "formula", "tables"
  double need_mib = 0;                 // estimated device memory of what is loaded
  double free_mib = 0, total_mib = 0;  // at planning time
  std::string gpu;                     // device name
  int sm = 0;
};

// Estimated device memory (MiB) of a model configuration, including the CUDA
// context and the page buffers.
[[nodiscard]] double estimate_mib(const ModelConfig &cfg);

// Decides which models to load. kAuto turns off `cfg.formula`, then `cfg.tables`,
// while the estimate exceeds the free memory, and throws std::runtime_error (with
// the numbers) if the rest still does not fit. kFull changes nothing and never
// throws; the load itself fails if memory runs out. Throws without a CUDA GPU.
[[nodiscard]] GpuMemoryPlan plan_gpu_memory(ModelConfig &cfg, GpuMemoryMode mode);

// "auto" | "full" -> mode; throws std::invalid_argument otherwise.
[[nodiscard]] GpuMemoryMode parse_gpu_memory_mode(const std::string &s);

}  // namespace hp
