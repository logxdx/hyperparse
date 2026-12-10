#include "gpu_memory.h"

#include <cstdio>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

namespace hp {
namespace {

// Device memory per model (MiB), measured with the `hyperparse` "GPU memory" line on
// an RTX 4050 Laptop (TensorRT 11.5, default settings). Engines sized by their
// largest input, so these hold for any page; other GPUs differ by a few percent.
struct ModelMiB {
  double base = 380;     // CUDA context, page buffers, warm-up growth, headroom for peaks
  double layout = 454;   // two D-FINE lanes
  double orient = 36;
  double formula = 610;  // PP-FormulaNet-S encoder, prep, decoder step + FP16 KV buffers
  double tables = 280;   // LayoutNet
  double order = 62;     // OrderNet
};
constexpr ModelMiB kModelMiB{};

// PP-OCRv6 det (batch-1 plan up to 1600 x 1600) and rec (one profile up to 32 x 4000) per tier,
// FP16 plans.
double det_mib(const std::string &tier) { return tier == "medium" ? 534 : tier == "small" ? 312 : 196; }
double rec_mib(const std::string &tier) { return tier == "medium" ? 1230 : tier == "small" ? 1042 : 338; }
// The small-print recognizer plan (profile up to kSmallPrintBatch x kSmallPrintWidth): measured below.
double rec_sp_mib(const std::string &tier) { return tier == "medium" ? 400 : tier == "small" ? 300 : 120; }

}  // namespace

GpuInfo query_gpu() {
  GpuInfo g;
  int dev = 0;
  cudaDeviceProp p{};
  if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return g;
  }
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
    (void)cudaGetLastError();
    return g;
  }
  g.ok = true;
  g.name = p.name;
  g.sm = p.major * 10 + p.minor;
  g.total_mib = static_cast<double>(total_b) / (1 << 20);
  g.free_mib = static_cast<double>(free_b) / (1 << 20);
  return g;
}

double estimate_mib(const ModelConfig &c) {
  const ModelMiB &m = kModelMiB;
  double mib = m.base + m.layout;
  if (c.ocr) mib += det_mib(c.det_tier) + rec_mib(c.rec_tier) +
                    (!c.fine_tier.empty() && c.fine_tier != c.rec_tier ? rec_sp_mib(c.fine_tier) : 0) +
                    (!fine_det_tier(c).empty() && fine_det_tier(c) != c.det_tier ? det_mib(fine_det_tier(c)) : 0) +
                    (c.orient ? m.orient : 0);
  if (c.formula) mib += m.formula;
  if (c.tables) mib += m.tables;
  if (c.ordernet) mib += m.order;
  return mib;
}

GpuMemoryPlan plan_gpu_memory(ModelConfig &cfg, GpuMemoryMode mode) {
  GpuMemoryPlan plan;
  const GpuInfo g = query_gpu();
  if (!g.ok) throw std::runtime_error("no usable CUDA GPU (hyperparse needs an NVIDIA GPU, Turing or newer)");
  plan.gpu = g.name;
  plan.sm = g.sm;
  plan.free_mib = g.free_mib;
  plan.total_mib = g.total_mib;

  if (mode == GpuMemoryMode::kAuto) {
    // The small-print tier goes first: it only reads pages of small print, which the base tier also reads. It
    // stays only with 1 GiB to spare: with the full-size medium recognizer (1.2 GiB) it fit the estimate on a 6 GB
    // laptop GPU and the server then ran out of memory under OmniParseBench's load; with the small-print plan
    // (+0.75 GiB with its detector) it loads there and OmniParseBench runs clean.
    if (estimate_mib(cfg) + 1024 > g.free_mib && !cfg.fine_tier.empty()) {
      cfg.fine_tier.clear();
      plan.left_out.emplace_back("small-print OCR");
    }
    // Optional models, largest first: each one only matters for some documents.
    struct Optional {
      bool ModelConfig::*on;
      const char *name;
    };
    for (const Optional o : {Optional{&ModelConfig::formula, "formula"}, Optional{&ModelConfig::tables, "tables"}}) {
      if (estimate_mib(cfg) <= g.free_mib) break;
      if (!(cfg.*o.on)) continue;
      cfg.*o.on = false;
      plan.left_out.emplace_back(o.name);
    }
    if (!plan.left_out.empty()) plan.profile = "lean";
    plan.need_mib = estimate_mib(cfg);
    if (plan.need_mib > g.free_mib) {
      char msg[512];
      std::snprintf(msg, sizeof msg,
                    "not enough free GPU memory: hyperparse needs about %.0f MiB for layout, OCR and reading order, "
                    "and %s has %.0f of %.0f MiB free. Close other programs that use the GPU, or turn off models "
                    "(--no-ocr, --no-ordernet), or force a load with --gpu-memory full.",
                    plan.need_mib, g.name.c_str(), g.free_mib, g.total_mib);
      throw std::runtime_error(msg);
    }
  } else {
    plan.need_mib = estimate_mib(cfg);
  }
  return plan;
}

GpuMemoryMode parse_gpu_memory_mode(const std::string &s) {
  if (s == "auto") return GpuMemoryMode::kAuto;
  if (s == "full") return GpuMemoryMode::kFull;
  throw std::invalid_argument("--gpu-memory auto|full");
}

}  // namespace hp
