#pragma once
// Builds hp's TensorRT engines from the ONNX models with the TensorRT that hp
// links, so a plan always matches the runtime that loads it. Profiles mirror
// the rec graph sizes in core/recognition (PaddleRec bakes one CUDA graph per
// fixed rec profile).

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace hp {

struct InputRange {
  std::string name;
  std::vector<int64_t> min, opt, max;
};
using Profile = std::vector<InputRange>;

enum class ModelGroup { kLayout, kOcr, kFormula, kTables, kOrder };

struct PlanSpec {
  std::string onnx;  // relative to the ONNX dir
  std::string plan;  // relative to the plan dir
  ModelGroup group;
  std::vector<Profile> profiles;
  double workspace_gb = 2.0;
  std::string ocr_tier = {};  // PP-OCRv6 tier of a det / rec plan ("tiny", "small", "medium"); "" = not tiered
  bool ocr_rec = false;       // a recognizer plan (follows the rec tier), else a detector plan
  bool small_print = false;   // the small-print recognizer plan (follows ModelConfig::fine_tier only)
  std::string variant = {};  // which of several alternative plans this is (rec logits | probs, layout dfine | v4); "" = the only one
  // Built and loaded only when its ONNX is in the models dir (a model the HF repo may not carry yet).
  bool optional = false;
  // Never expected in the models repo (an experiment's model): built only from a models dir (--models) that holds it.
  bool local_only = false;
  // Shape-vector scatters rewritten as slices + concat, so that every shape is known on the host
  // and enqueueV3 neither waits for the GPU nor breaks CUDA graph capture (engine_build.cpp).
  bool host_shapes = false;
  // Build with the input of the network's last Softmax as the output (rec: hp's argmax kernel
  // reads the logits and computes the softmax maximum itself, so the engine skips the softmax
  // over every class and the FP32 probability tensor).
  bool logits_output = false;
  // Layers whose name contains one of these run in FP16 only: the FP16<->FP32 casts between them
  // are dropped and the FP32 constants their element-wise ops read become FP16 (strip_casts in
  // engine_build.cpp). For a mixed-precision ONNX whose autocast left BatchNorm and affine ops in
  // FP32 between FP16 convs.
  std::vector<std::string> fp16_scopes = {};
  // Inputs and outputs whose axis `len_axis` the ONNX fixes but the plan takes at any length up
  // to it (padded / cut inside the graph): engine_build.cpp.
  std::vector<std::string> len_inputs = {}, len_outputs = {};
  int len_axis = 0;
  // Inputs and outputs taken / given in FP16 instead of the ONNX's FP32 (half_io in
  // engine_build.cpp): an input whose only use is a cast to FP16, an output that is a cast of an
  // FP16 tensor (same values, half the bytes, no cast kernels), or else an FP32 output cast down.
  std::vector<std::string> half_io = {};
  // Identity layers bypassed before the build (bypass_identities in engine_build.cpp): they stop TensorRT fusing an
  // activation into the conv before it.
  bool drop_identity = false;
};

// PP-OCRv6 text detection + recognition come in three tiers (tiny 0.4M + 1.1M parameters, small
// 2.5M + 5.3M, medium ~15M + 19M), chosen separately for the detector and the recognizer (ModelConfig::det_tier / rec_tier,
// --det-model / --rec-model, --ocr-model for both). ONNX in the
// model repo: det_<t>_fp16.onnx, rec_<t>_fp16.onnx (ModelOpt autocast FP16 with FP32 I/O: TensorRT
// 11 networks are strongly typed, so an FP32 ONNX would build an FP32 engine, 1.4-2x slower; the
// FP32 sources of tiny and medium are in the repo's fp32/, not downloaded); dictionary keys_<t>.txt (medium shares small's 18,708 characters, tiny has
// its own 6,904). Plans: det_<t>_fp16.plan; rec_<t>_logits_fp16.plan for the default column-budget
// recogniser, rec_<t>_fp16.plan (softmax, fixed CUDA-graph profiles) for --rec bucket.
inline const std::vector<std::string> &ocr_tiers() {
  static const std::vector<std::string> t = {"tiny", "small", "medium"};
  return t;
}
inline std::string det_onnx(const std::string &t) { return "det_" + t + "_fp16.onnx"; }
inline std::string rec_onnx(const std::string &t) { return "rec_" + t + "_fp16.onnx"; }
inline std::string det_plan(const std::string &t) { return "det_" + t + "_fp16.plan"; }
// OCRia-nano-1's Latin recognizer (--rec-model nano; rec_batcher.h): published only as a QDQ INT8 ONNX and built as
// shipped (explicit INT8). One grey channel at height 48, widths up to kNanoRecMaxW, CTC step 4 columns, outputs
// ids + conf; its own character set (JSON list, class i + 1 = chars[i], 0 = blank). Recognizer only: detection
// keeps its PP-OCRv6 tier.
inline constexpr const char *kNanoRec = "nano";
inline constexpr const char *kNanoRecOnnx = "nano/rec_latin.onnx";
inline constexpr const char *kNanoRecPlan = "rec_nano_int8.plan";
inline constexpr const char *kNanoRecCharset = "nano/rec_latin.charset.json";
inline constexpr int kNanoRecMaxW = 1920;
inline bool det_tier_ok(const std::string &t) { return t == "tiny" || t == "small" || t == "medium"; }
inline bool rec_tier_ok(const std::string &t) { return det_tier_ok(t) || t == kNanoRec; }
inline std::string rec_logits_plan(const std::string &t) {
  return t == kNanoRec ? kNanoRecPlan : "rec_" + t + "_logits_fp16.plan";
}
inline std::string rec_probs_plan(const std::string &t) { return "rec_" + t + "_fp16.plan"; }
// The small-print recognizer (ModelConfig::fine_tier): the logits plan with a smaller profile, up to
// kSmallPrintBatch x kSmallPrintWidth, so its activation arena is an eighth of the default plan's.
inline constexpr int kSmallPrintBatch = 8, kSmallPrintWidth = 2048;
inline std::string rec_small_print_plan(const std::string &t) { return "rec_" + t + "_logits_sp_fp16.plan"; }
inline std::string rec_keys(const std::string &t) {
  return t == kNanoRec ? kNanoRecCharset : t == "tiny" ? "keys_tiny.txt" : "keys_small.txt";
}
// D-FINE layout, built with an all-FP16 backbone (PlanSpec::fp16_scopes).
inline constexpr const char *kLayoutPlan = "dfine_960_fp16bb.plan";
// PP-DocLayoutV4, the V4 pipeline's layout engine (layout_v4.h; ModelConfig::layout == "v4"): 800 x 800 stretched
// input. Downloaded and built only when chosen.
inline constexpr const char *kLayoutV4Onnx = "layout_v4_800.onnx";
inline constexpr const char *kLayoutV4Plan = "layout_v4_800.plan";
inline constexpr int kLayoutV4Size = 800;

// LayoutNet (OCRia-nano-1's tablenet) and OrderNet (Indra OCR's order), FP16 (made from the FP32 sources
// tablenet15.onnx (private repo) / order.onnx, tools/quant). LayoutNet is v1.5.0 (tools/quant/tablenet15_prep.py).
inline constexpr const char *kTableOnnx = "tablenet15_fp16.onnx";
inline constexpr const char *kTablePlan = "tablenet15_fp16.plan";
inline constexpr const char *kOrderOnnx = "order_fp16.onnx";
inline constexpr const char *kOrderPlan = "order_fp16.plan";
// Table-cell detector (table_cells.h), FP16; optional (models repo snapshots from before it was added).
inline constexpr const char *kCellsOnnx = "table_cells_fp16.onnx";
inline constexpr const char *kCellsPlan = "table_cells_fp16.plan";
// Script router (script_router.h) plan profiles: profile 0 takes lines up to kRouterNarrow px wide, profile 1
// up to kRouterWide (the crop width cap); router_batch() lines at most. A recognizer's activation arena follows
// its largest shape, so the batches are small (CJK, 11,750 classes, smaller still): ~240 MiB for all five.
inline constexpr int64_t kRouterNarrow = 1024, kRouterWide = 4096;
inline constexpr int64_t router_batch(std::string_view model, bool wide) {
  if (model == "script") return wide ? 8 : 64;
  if (model == "rec_cjk") return wide ? 2 : 8;
  return wide ? 4 : 16;
}
inline constexpr const char *kRouterVocab = "indra/vocab.json";

// Every engine hp loads, in build order.
const std::vector<PlanSpec> &plan_specs();

// Non-plan files the models dir must also hold, per group.
struct ModelAsset {
  std::string path;
  ModelGroup group;
  std::string ocr_tier = {};  // only for this PP-OCRv6 recognizer tier ("" = always)
  bool optional = false;      // copied when the models dir has it, never required (an optional model's file)
};
const std::vector<ModelAsset> &model_assets();

// Builds onnx_dir/spec.onnx into plan_dir/spec.plan (written to a temp file and
// renamed, so a crash never leaves a truncated plan). Throws std::runtime_error.
void build_plan(const PlanSpec &spec, const std::string &onnx_dir, const std::string &plan_dir);

// Version of the loaded libnvinfer, e.g. "11.5.0".
std::string trt_version();

}  // namespace hp
