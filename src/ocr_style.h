#pragma once
// Style of OCR'd words from their pixels: OCR'd pages have no text layer, so bold, italic and underline can only
// come from the ink. Each word's box (from the recogniser's character positions, text_recognizer.h) is measured on
// the page image in one kernel launch per page:
//   stem    mean length of horizontal ink runs (stem thickness), px; bold words have thicker stems than their line
//           and page at the same height;
//   lean    how much sharper the column profile gets when the word is sheared upright (+) against sheared the
//           other way (-), over the unsheared profile; italic words lean right, so (+) gains and (-) loses;
//   rule    the fullest row in a band around the word's bottom edge, as a fraction of its width; an underline
//           fills a row from end to end, letters never do.
// The rows that rule fills are left out of stem and lean.

#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "assemble.h"
#include "core/common/cuda/cuda_ptr.h"
#include "core/decode/gpu_image.h"
#include "text_recognizer.h"

namespace hp {

struct WordBox {
  int x0, y0, x1, y1;  // page px, [x0, x1) x [y0, y1): the word's part of its line box
};

struct WordInk {
  float stem = 0;   // px
  float lean = 0;   // (S+ - S-) / S0, column profile sharpness
  float rule = 0;   // 0..1
  float ink = 0;    // ink pixels / box area (rule rows excluded)
  float contrast = 0;  // max - min grey; 0 when the box is blank
};

class InkProbe {
 public:
  // Measures every box (same order); waits on `stream`.
  [[nodiscard]] std::vector<WordInk> measure(const hp::core::GpuImage &page, const std::vector<WordBox> &boxes,
                                             cudaStream_t stream);
  // Ink pixels (saturating at 255) in each column of each line box's middle rows (the top and bottom eighth left
  // out, where neighbouring lines reach in), lines concatenated: line k's columns are [off[k], off[k + 1]).
  // Waits on `stream`.
  [[nodiscard]] std::vector<uint8_t> columns(const hp::core::GpuImage &page, const std::vector<WordBox> &lines,
                                             std::vector<int> &off, cudaStream_t stream);

 private:
  hp::core::CudaPtr<int4> d_boxes_;
  hp::core::CudaPtr<float> d_out_;
  hp::core::CudaHostPtr<float> h_out_;
  size_t cap_ = 0;
  hp::core::CudaPtr<int4> d_lines_;
  hp::core::CudaPtr<int> d_off_;
  hp::core::CudaPtr<uint8_t> d_cols_;
  hp::core::CudaHostPtr<uint8_t> h_cols_;
  size_t lines_cap_ = 0, cols_cap_ = 0;
};

// One OCR'd line: its text and character positions (text_recognizer.h), its box (page px, axis-aligned).
struct OcrStyleLine {
  std::string text;
  std::vector<CharX> pos;
  WordBox box;
  std::vector<StyleRun> styles;  // out
};

// For lines of spaced scripts with positions: inserts the spaces between words the recogniser left out (a gap
// between two letters as wide as the line's spaced gaps; small text loses them), and sets word styles.
void style_ocr_lines(InkProbe &probe, const hp::core::GpuImage &page, std::vector<OcrStyleLine> &lines,
                     cudaStream_t stream);

}  // namespace hp
