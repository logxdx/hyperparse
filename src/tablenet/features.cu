// LayoutNet inputs built on the GPU (features.h): the pair rule features and the image canvas.
// Same values as pair_rule_features / image_input bit for bit (counts / 3 and (255 - v) / 255 with
// round-to-nearest division, though the project builds CUDA with --use_fast_math).

#include "tablenet/features_gpu.h"

#include <algorithm>

namespace hp::tn {
namespace {

__global__ void pair_rule_kernel(const float4 *__restrict__ box, int n, const float3 *__restrict__ rh, int nh,
                                 const float3 *__restrict__ rv, int nv, float *__restrict__ out) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
  if (j >= n) return;
  const float4 bi = box[i], bj = box[j];  // x0, y0, x1, y1 (points)
  float h = 0.f, v = 0.f;
  if (nh) {
    const float ci = (bi.y + bi.w) * 0.5f, cj = (bj.y + bj.w) * 0.5f;
    const float lo = fminf(ci, cj), hi = fmaxf(ci, cj);
    int c = 0;
    for (int r = 0; r < nh; ++r) {
      const float3 q = rh[r];  // y, x0, x1: under both units' x-ranges, between their centres
      c += q.x > lo && q.x < hi && q.y <= bi.z && q.z >= bi.x && q.y <= bj.z && q.z >= bj.x;
    }
    h = __fdiv_rn(fminf(static_cast<float>(c), 3.f), 3.f);
  }
  if (nv) {
    const float ci = (bi.x + bi.z) * 0.5f, cj = (bj.x + bj.z) * 0.5f;
    const float lo = fminf(ci, cj), hi = fmaxf(ci, cj);
    int c = 0;
    for (int r = 0; r < nv; ++r) {
      const float3 q = rv[r];  // x, y0, y1: beside both units' y-ranges, between their centres
      c += q.x > lo && q.x < hi && q.y <= bi.w && q.z >= bi.y && q.y <= bj.w && q.z >= bj.y;
    }
    v = __fdiv_rn(fminf(static_cast<float>(c), 3.f), 3.f);
  }
  float *o = out + (static_cast<size_t>(i) * n + j) * 2;
  o[0] = h;
  o[1] = v;
}

__global__ void canvas_kernel(const uint8_t *__restrict__ px, int w, int h, int side, float *__restrict__ canvas) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
  if (x >= side) return;
  canvas[static_cast<size_t>(y) * side + x] =
      x < w && y < h ? __fdiv_rn(255.f - static_cast<float>(px[static_cast<size_t>(y) * w + x]), 255.f) : 0.f;
}

}  // namespace

void launch_pair_rule_features(const float *boxes, int n, const float *rules_h, int nh, const float *rules_v, int nv,
                               float *out, cudaStream_t stream) {
  if (nh == 0 && nv == 0) {
    cudaMemsetAsync(out, 0, static_cast<size_t>(n) * n * 2 * sizeof(float), stream);
    return;
  }
  const dim3 block(128), grid((n + 127) / 128, n);
  pair_rule_kernel<<<grid, block, 0, stream>>>(reinterpret_cast<const float4 *>(boxes), n,
                                               reinterpret_cast<const float3 *>(rules_h), nh,
                                               reinterpret_cast<const float3 *>(rules_v), nv, out);
}

void launch_canvas(const uint8_t *px, int w, int h, int side, float *canvas, cudaStream_t stream) {
  const dim3 block(256), grid((side + 255) / 256, side);
  canvas_kernel<<<grid, block, 0, stream>>>(px, std::min(w, side), std::min(h, side), side, canvas);
}

}  // namespace hp::tn
