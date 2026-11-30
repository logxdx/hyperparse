#pragma once
// Script router: OCR lines in scripts PP-OCRv6 does not read (Cyrillic, Arabic, Hebrew, Indic, Thai, Hangul,
// Armenian, Georgian, Ethiopic, ...) are read again by Indra OCR 1.2's recognizers.
//
// After hp's recognizer has read a page's lines (ocr_stage.cpp finish_ocr):
//   1. every line is cropped from the page on the GPU as an Indra ink map (32 px high; 0 paper, 1 ink);
//   2. script.onnx sorts the lines into groups: base (Latin, Greek, Cyrillic, Devanagari, Bengali), cjk, rtl
//      (Arabic, Hebrew, ...) and world (the other scripts), and says whether it is sure (p > 0.95);
//   3. Indra's recognizer for the group reads cjk / rtl / world lines; its base recognizer (96 px tall window)
//      reads base lines when hp's confidence is under 0.95 or the classifier is unsure, and a line read
//      twice keeps the more confident reading (Indra's own rule);
//   4. a reading replaces hp's when its script is one hp does not read (script_text.h foreign_script):
//      Latin, Han, kana and digit/punctuation lines keep hp's reading. Right-to-left readings come out in
//      visual order and are put in logical order.
// Indra's n-gram LM is not used (+0.001 word F1 in the Indra bench, and it decodes on the CPU).
//
// Models (models repo indra/, optional): script.onnx, rec_base.onnx (Indra's rec.onnx), rec_world.onnx,
// rec_rtl.onnx, rec_cjk.onnx, vocab.json ({"base"|"world"|"rtl"|"cjk": vocab, "groups": [...],
// "rec_height", "rec_window", "xscale_rtl"}), from datalab-to/indra-ocr a04fa100.

#include <array>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "core/common/cuda/cuda_ptr.h"
#include "core/common/geometry/box.h"
#include "core/decode/gpu_image.h"
#include "core/engine/trt/trt_engine.h"
#include "script_router_gpu.h"
#include "script_text.h"

namespace hp {

struct ScriptRouteStats {
  int lines = 0;         // lines classified
  int group_reads = 0;   // lines read by a cjk / rtl / world recognizer
  int base_reads = 0;    // lines read by Indra's base recognizer
  int replaced = 0;      // readings that replaced hp's
};

class ScriptRouter {
 public:
  static constexpr int kGroups = 4;  // base, cjk, rtl, world (script.onnx class order)
  static constexpr int kMaxBatch = 64;
  static constexpr int kMaxWidth = 4096;  // crop width cap (the plans' profile maximum)

  // plan_dir holds indra_script.plan, indra_rec_{base,world,rtl,cjk}.plan and indra/vocab.json.
  [[nodiscard]] bool load(const std::string &plan_dir);
  // Re-reads `boxes` (page px, on `page`, u8 BGR on the GPU) whose texts[i] = hp's (text, confidence);
  // replaces texts in place. Runs on `stream` and waits for it.
  ScriptRouteStats route(const hp::core::GpuImage &page, const std::vector<hp::core::Box> &boxes,
                         std::vector<std::pair<std::string, float>> &texts, cudaStream_t stream);
  // Runs the classifier and every recognizer on `boxes` once (first-use costs, buffer growth).
  void warmup(const hp::core::GpuImage &page, const std::vector<hp::core::Box> &boxes, cudaStream_t stream);

 private:
  struct Rec {
    std::string name;  // plan name, rec_<group> (engine_build.h router_batch)
    std::unique_ptr<hp::core::engine::TrtEngine> engine;
    CtcVocab vocab;
    int height = 32;
    float xscale = 1.f;
    int classes = 0;
  };
  // Crops the lines `idx` at `height` (window: Indra rec_window, 1 = plain) into in_, returns the batch width.
  int make_batch(const hp::core::GpuImage &page, const std::vector<std::array<float, 4>> &boxes,
                 const std::vector<int> &idx, const std::vector<int> &dark, int height, int window, float xscale,
                 cudaStream_t s);
  // Reads lines `idx` with `rec`; (text, conf) per line (Indra: empty under 0.5).
  std::vector<std::pair<std::string, float>> read(Rec &rec, const hp::core::GpuImage &page,
                                                  const std::vector<std::array<float, 4>> &boxes,
                                                  const std::vector<int> &idx, const std::vector<int> &dark,
                                                  int window, cudaStream_t s);

  std::unique_ptr<hp::core::engine::TrtEngine> script_;
  std::array<Rec, kGroups> recs_;  // base, cjk, rtl, world
  int height_ = 32, window_ = 3;
  hp::core::CudaPtr<float> in_;             // [B, 1, H, W] ink maps
  hp::core::CudaPtr<int64_t> widths_, ids_, lens_;
  hp::core::CudaPtr<float> out_;            // script probabilities / rec logits
  hp::core::CudaPtr<float> pmax_;           // [B, T] peak probability per step
  hp::core::CudaPtr<int> argmax_;           // [B, T]
  hp::core::CudaPtr<RouterCrop> crops_;
  hp::core::CudaPtr<int> hist_;             // [B, 256] grey histograms of the line boxes
  hp::core::CudaPtr<int4> hist_boxes_;
  hp::core::CudaHostPtr<RouterCrop> h_crops_;
  hp::core::CudaHostPtr<int64_t> h_widths_, h_lens_;
  hp::core::CudaHostPtr<int> h_hist_, h_argmax_;
  hp::core::CudaHostPtr<float> h_out_, h_pmax_;
  hp::core::CudaHostPtr<int4> h_hist_boxes_;
  size_t in_cap_ = 0, out_cap_ = 0, steps_cap_ = 0;
};

}  // namespace hp
