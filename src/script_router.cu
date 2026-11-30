// GPU side of the script router (script_router.h): line grey histograms, Indra ink-map crops, and the peak
// probability + argmax of each recognizer step.
#include "script_router_gpu.h"

#include <cstdint>

namespace hp {
namespace {

// OpenCV's BGR -> grey (fixed point, 14 bits, rounded).
__device__ __forceinline__ int grey_at(const uint8_t *page, size_t step, int x, int y) {
  const uint8_t *p = page + static_cast<size_t>(y) * step + static_cast<size_t>(x) * 3;
  return (p[0] * 1868 + p[1] * 9617 + p[2] * 4899 + 8192) >> 14;
}

__global__ void hist_kernel(const uint8_t *page, size_t step, int W, int H, const int4 *boxes, int *hist) {
  __shared__ int h[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) h[i] = 0;
  __syncthreads();
  const int4 b = boxes[blockIdx.x];  // x0, y0, x1, y1 inclusive, clamped to the page
  const int bw = b.z - b.x + 1, n = bw * (b.w - b.y + 1);
  for (int i = threadIdx.x; i < n; i += blockDim.x) atomicAdd(&h[grey_at(page, step, b.x + i % bw, b.y + i / bw)], 1);
  __syncthreads();
  for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[blockIdx.x * 256 + i] = h[i];
}

// Grey value of the crop window pixel (u, v); outside the page: paper (white, or black on a dark line).
__device__ __forceinline__ float src_px(const uint8_t *page, size_t step, int W, int H, const RouterCrop &c, int u, int v) {
  const int x = c.ix0 + u, y = c.iy0 + v;
  if (x < 0 || y < 0 || x >= W || y >= H) return c.dark ? 0.f : 255.f;
  return static_cast<float>(grey_at(page, step, x, y));
}

// One output pixel of an ink map: OpenCV INTER_AREA when the window shrinks along that axis (pixel-area
// average), INTER_LINEAR (half-pixel centres) when it grows; rounded to u8 as cv2.resize does on a u8 crop.
__global__ void crop_kernel(const uint8_t *page, size_t step, int W, int H, const RouterCrop *crops, int out_h,
                            int out_wmax, float *out) {
  const int b = blockIdx.y;
  const RouterCrop c = crops[b];
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= out_h * out_wmax) return;
  const int ox = idx % out_wmax, oy = idx / out_wmax;
  float *dst = out + (static_cast<size_t>(b) * out_h + oy) * out_wmax + ox;
  if (ox >= c.out_w) { *dst = 0.f; return; }
  const float sx = static_cast<float>(c.cw) / c.out_w, sy = static_cast<float>(c.ch) / out_h;
  // Taps per axis: the source pixels and weights of output position o (at most 64 on a shrinking axis).
  int ux[64], uy[64];
  float wxs[64], wys[64];
  auto taps = [](int o, float s, int n, int *idx, float *w) {
    int k = 0;
    if (s > 1.f) {  // area
      const float f0 = o * s, f1 = f0 + s;
      for (int u = static_cast<int>(f0); u < f1 && u < n && k < 64; ++u, ++k)
        idx[k] = u, w[k] = (fminf(f1, u + 1.f) - fmaxf(f0, static_cast<float>(u))) / s;
    } else {  // linear, half-pixel centres, edge clamped
      const float f = (o + 0.5f) * s - 0.5f;
      const int u0 = static_cast<int>(floorf(f));
      const float a = f - u0;
      idx[0] = min(max(u0, 0), n - 1), w[0] = 1.f - a;
      idx[1] = min(max(u0 + 1, 0), n - 1), w[1] = a;
      k = 2;
    }
    return k;
  };
  const int nx = taps(ox, sx, c.cw, ux, wxs), ny = taps(oy, sy, c.ch, uy, wys);
  float val = 0.f;
  for (int j = 0; j < ny; ++j) {
    float row = 0.f;
    for (int i = 0; i < nx; ++i) row += wxs[i] * src_px(page, step, W, H, c, ux[i], uy[j]);
    val += wys[j] * row;
  }
  const float u8 = fminf(255.f, fmaxf(0.f, rintf(val)));
  *dst = c.dark ? u8 / 255.f : 1.f - u8 / 255.f;
}

// Per step: argmax and the probability of the best class, 1 / sum(exp(l - max)) (indra ctc.peak_prob).
__global__ void peak_kernel(const float *logits, int steps, int classes, int *argmax, float *pmax) {
  const int row = blockIdx.x;  // b * T + t
  if (row >= steps) return;
  const float *l = logits + static_cast<size_t>(row) * classes;
  __shared__ float smax[256];
  __shared__ int sarg[256];
  float m = -1e30f;
  int a = 0;
  for (int i = threadIdx.x; i < classes; i += blockDim.x)
    if (l[i] > m) m = l[i], a = i;
  smax[threadIdx.x] = m;
  sarg[threadIdx.x] = a;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      const float o = smax[threadIdx.x + s];
      const int oa = sarg[threadIdx.x + s];
      if (o > smax[threadIdx.x] || (o == smax[threadIdx.x] && oa < sarg[threadIdx.x])) smax[threadIdx.x] = o, sarg[threadIdx.x] = oa;
    }
    __syncthreads();
  }
  const float mx = smax[0];
  __syncthreads();
  float sum = 0.f;
  for (int i = threadIdx.x; i < classes; i += blockDim.x) sum += __expf(l[i] - mx);
  smax[threadIdx.x] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) smax[threadIdx.x] += smax[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    argmax[row] = sarg[0];
    pmax[row] = 1.f / smax[0];
  }
}

}  // namespace

void launch_line_hist(const uint8_t *page, size_t step, int W, int H, const int4 *boxes, int n, int *hist,
                      cudaStream_t s) {
  if (n > 0) hist_kernel<<<n, 256, 0, s>>>(page, step, W, H, boxes, hist);
}

void launch_line_crops(const uint8_t *page, size_t step, int W, int H, const RouterCrop *crops, int n, int out_h,
                       int out_wmax, float *out, cudaStream_t s) {
  if (n <= 0) return;
  const dim3 grid((out_h * out_wmax + 255) / 256, n);
  crop_kernel<<<grid, 256, 0, s>>>(page, step, W, H, crops, out_h, out_wmax, out);
}

void launch_step_peaks(const float *logits, int steps, int classes, int *argmax, float *pmax, cudaStream_t s) {
  if (steps > 0) peak_kernel<<<steps, 256, 0, s>>>(logits, steps, classes, argmax, pmax);
}

}  // namespace hp
