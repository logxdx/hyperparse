#include "table_cells_gpu.h"

namespace hp {
namespace {

// 640 x 640 u8 grey canvas -> NHWC float RGB in [0, 1] (the grey value in all three channels).
__global__ void grey_to_rgb01(const uint8_t *__restrict__ g, float *__restrict__ out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = g[i] * (1.0f / 255.0f);
  out[3 * i] = v, out[3 * i + 1] = v, out[3 * i + 2] = v;
}

}  // namespace

void launch_grey_to_rgb01(const uint8_t *grey_dev, float *out_dev, int n, cudaStream_t stream) {
  grey_to_rgb01<<<(n + 255) / 256, 256, 0, stream>>>(grey_dev, out_dev, n);
}

}  // namespace hp
