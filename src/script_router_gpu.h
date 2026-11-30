#pragma once
// Kernels of the script router (script_router.cu).
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace hp {

// One line's crop: source window [ix0, ix0 + cw) x [iy0, iy0 + ch) in page px (white outside the page,
// black on a dark line), resized to out_w x the batch height.
struct RouterCrop {
  int ix0, iy0, cw, ch;
  int out_w;
  int dark;  // light text on a dark ground: the ink map is not inverted
};

// Grey (u8) histogram [256] of each box (x0, y0, x1, y1 inclusive, inside the page) of a u8 BGR page.
void launch_line_hist(const uint8_t *page, size_t step, int W, int H, const int4 *boxes, int n, int *hist,
                      cudaStream_t s);
// Ink maps [n, 1, out_h, out_wmax] (0 paper, 1 ink; zero right of each line's out_w).
void launch_line_crops(const uint8_t *page, size_t step, int W, int H, const RouterCrop *crops, int n, int out_h,
                       int out_wmax, float *out, cudaStream_t s);
// Per step of [steps, classes] logits: the argmax and the best class's softmax probability.
void launch_step_peaks(const float *logits, int steps, int classes, int *argmax, float *pmax, cudaStream_t s);

}  // namespace hp
