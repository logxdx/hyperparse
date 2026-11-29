#pragma once
// LayoutNet inputs built on the GPU, straight into the network's input buffers (features.cu).

#include <cstdint>

#include <cuda_runtime.h>

namespace hp::tn {

// pair_rule_features on the GPU: boxes [n][4] (x0, y0, x1, y1, points: f32box of each unit's
// pbox), rules_h [nh][3] (y, x0, x1), rules_v [nv][3] (x, y0, y1), all device pointers; writes
// out [n][n][2]. No rules: a memset.
void launch_pair_rule_features(const float *boxes, int n, const float *rules_h, int nh, const float *rules_v, int nv,
                               float *out, cudaStream_t stream);

// image_input's canvas on the GPU: px [h][w] u8 (device) -> canvas [side][side] float, ink in
// [0, 1] (white = 0), zero outside the page.
void launch_canvas(const uint8_t *px, int w, int h, int side, float *canvas, cudaStream_t stream);

}  // namespace hp::tn
