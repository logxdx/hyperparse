// Word ink measures for OCR'd text styles (ocr_style.h): one block per word box.
#include "ocr_style.h"

#include <algorithm>
#include <cstdint>

#include "core/common/cuda/cuda_check.h"

namespace hp {
namespace {

constexpr int kRows = 384;   // box + band rows measured (taller boxes are cut at the bottom of this)
constexpr int kCols = 1536;  // sheared column bins
constexpr int kOut = 5;
constexpr float kShear = 0.25f;  // ~14 degrees, a typical italic slant

__device__ __forceinline__ int grey_at(const uint8_t *page, size_t step, int x, int y) {
  const uint8_t *p = page + static_cast<size_t>(y) * step + static_cast<size_t>(x) * 3;
  return (p[0] * 1868 + p[1] * 9617 + p[2] * 4899 + 8192) >> 14;
}

__device__ float block_sum(float v, float *red) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float s = 0;
  if (threadIdx.x == 0)
    for (int i = 0; i < (int)(blockDim.x >> 5); ++i) s += red[i];
  __syncthreads();
  return s;  // thread 0 only
}

__global__ void ink_kernel(const uint8_t *page, size_t step, int W, int H, const int4 *boxes, float *out) {
  __shared__ int lo, hi;
  __shared__ int row[kRows];
  __shared__ int col[3][kCols];
  __shared__ float red[32];
  const int4 b = boxes[blockIdx.x];
  const int x0 = max(b.x, 0), x1 = min(b.z, W), y0 = max(b.y, 0), y1 = min(b.w, H);
  const int h = b.w - b.y;
  // The underline band reaches a quarter line below the box (det boxes are often tight at the baseline).
  const int yb0 = max(y0, y1 - (int)(0.3f * h)), yb1 = min(H, min(y1 + (int)(0.25f * h) + 1, y0 + kRows));
  const int bw = x1 - x0;
  float *o = out + static_cast<size_t>(blockIdx.x) * kOut;
  if (bw < 2 || y1 - y0 < 4) {
    if (threadIdx.x == 0)
      for (int k = 0; k < kOut; ++k) o[k] = 0;
    return;
  }
  if (threadIdx.x == 0) lo = 255, hi = 0;
  for (int i = threadIdx.x; i < kRows; i += blockDim.x) row[i] = 0;
  for (int i = threadIdx.x; i < 3 * kCols; i += blockDim.x) col[i / kCols][i % kCols] = 0;
  __syncthreads();
  const int rows = yb1 - y0;
  for (int i = threadIdx.x; i < bw * rows; i += blockDim.x) {
    const int g = grey_at(page, step, x0 + i % bw, y0 + i / bw);
    atomicMin(&lo, g), atomicMax(&hi, g);
  }
  __syncthreads();
  const int thr = (lo + hi) / 2;
  auto ink = [&](int x, int y) { return grey_at(page, step, x, y) < thr; };
  for (int i = threadIdx.x; i < bw * rows; i += blockDim.x)
    if (ink(x0 + i % bw, y0 + i / bw)) atomicAdd(&row[i / bw], 1);
  __syncthreads();
  // Rule rows: filled over 60% of the width. The fullest row in the band is the underline measure.
  float rule = 0;
  for (int r = yb0 - y0; r < rows; ++r) rule = fmaxf(rule, (float)row[r] / (float)bw);
  const int core = min(y1, y0 + kRows) - y0;
  const float yc = 0.5f * (float)(core - 1);
  const int pad = (int)(kShear * 0.5f * (float)core) + 2;
  float n_ink = 0, n_run = 0;
  for (int i = threadIdx.x; i < bw * core; i += blockDim.x) {
    const int u = i % bw, v = i / bw;
    if (row[v] > 0.6f * bw) continue;
    if (!ink(x0 + u, y0 + v)) continue;
    n_ink += 1;
    if (u == 0 || !ink(x0 + u - 1, y0 + v)) n_run += 1;
    const float sh = kShear * ((float)v - yc);  // top rows (v < yc) move left: a right lean stood upright
    const int c0 = min(u + pad, kCols - 1);
    const int cp = min(max(u + pad + __float2int_rn(sh), 0), kCols - 1);
    const int cm = min(max(u + pad - __float2int_rn(sh), 0), kCols - 1);
    atomicAdd(&col[0][c0], 1), atomicAdd(&col[1][cp], 1), atomicAdd(&col[2][cm], 1);
  }
  __syncthreads();
  float s0 = 0, sp = 0, sm = 0;
  for (int i = threadIdx.x; i < kCols; i += blockDim.x) {
    s0 += (float)col[0][i] * col[0][i], sp += (float)col[1][i] * col[1][i], sm += (float)col[2][i] * col[2][i];
  }
  n_ink = block_sum(n_ink, red);
  n_run = block_sum(n_run, red);
  s0 = block_sum(s0, red);
  sp = block_sum(sp, red);
  sm = block_sum(sm, red);
  if (threadIdx.x == 0) {
    o[0] = n_run > 0 ? n_ink / n_run : 0;
    o[1] = s0 > 0 ? (sp - sm) / s0 : 0;
    o[2] = rule;
    o[3] = n_ink / (float)(bw * core);
    o[4] = (float)(hi - lo);
  }
}

__global__ void columns_kernel(const uint8_t *page, size_t step, int W, int H, const int4 *lines, const int *off,
                               uint8_t *out) {
  __shared__ int lo, hi;
  const int4 b = lines[blockIdx.x];
  const int x0 = max(b.x, 0), y0 = max(b.y, 0), y1 = min(b.w, H);
  const int n = off[blockIdx.x + 1] - off[blockIdx.x];
  const int bw = min(n, W - x0);
  uint8_t *o = out + off[blockIdx.x];
  if (threadIdx.x == 0) lo = 255, hi = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < bw * max(y1 - y0, 0); i += blockDim.x) {
    const int g = grey_at(page, step, x0 + i % bw, y0 + i / bw);
    atomicMin(&lo, g), atomicMax(&hi, g);
  }
  __syncthreads();
  // Any pixel clearly darker than the paper is ink here: thin strokes of small scanned letters are much lighter
  // than the darkest ink, and a column of them must not read as a gap between words.
  const int thr = hi - (hi - lo) * 3 / 10, cut = (y1 - y0) / 8;
  const bool blank = hi - lo < 48;
  for (int u = threadIdx.x; u < n; u += blockDim.x) {
    int c = 0;
    if (!blank && u < bw)
      for (int y = y0 + cut; y < y1 - cut; ++y) c += grey_at(page, step, x0 + u, y) < thr;
    o[u] = static_cast<uint8_t>(min(c, 255));
  }
}

}  // namespace

std::vector<uint8_t> InkProbe::columns(const hp::core::GpuImage &page, const std::vector<WordBox> &lines,
                                       std::vector<int> &off, cudaStream_t s) {
  off.assign(lines.size() + 1, 0);
  for (size_t i = 0; i < lines.size(); ++i) off[i + 1] = off[i] + std::max(lines[i].x1 - lines[i].x0, 0);
  const size_t total = static_cast<size_t>(off.back());
  if (lines.empty() || total == 0) return std::vector<uint8_t>(total, 0);
  if (lines.size() + 1 > lines_cap_) {
    lines_cap_ = std::max<size_t>(lines.size() + 1, 1024);
    d_lines_.reset(lines_cap_);
    d_off_.reset(lines_cap_);
  }
  if (total > cols_cap_) {
    cols_cap_ = std::max<size_t>(total, 1 << 20);
    d_cols_.reset(cols_cap_);
    h_cols_.reset(cols_cap_);
  }
  std::vector<int4> bx(lines.size());
  for (size_t i = 0; i < lines.size(); ++i) bx[i] = {lines[i].x0, lines[i].y0, lines[i].x1, lines[i].y1};
  CUDA_CHECK(cudaMemcpyAsync(d_lines_.get(), bx.data(), bx.size() * sizeof(int4), cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(d_off_.get(), off.data(), off.size() * sizeof(int), cudaMemcpyHostToDevice, s));
  columns_kernel<<<static_cast<unsigned>(lines.size()), 256, 0, s>>>(static_cast<const uint8_t *>(page.data), page.step,
                                                                     page.cols, page.rows, d_lines_.get(), d_off_.get(),
                                                                     d_cols_.get());
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpyAsync(h_cols_.get(), d_cols_.get(), total, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  return std::vector<uint8_t>(h_cols_.get(), h_cols_.get() + total);
}

std::vector<WordInk> InkProbe::measure(const hp::core::GpuImage &page, const std::vector<WordBox> &boxes,
                                       cudaStream_t s) {
  std::vector<WordInk> res(boxes.size());
  if (boxes.empty()) return res;
  if (boxes.size() > cap_) {
    cap_ = std::max<size_t>(boxes.size(), 1024);
    d_boxes_.reset(cap_);
    d_out_.reset(cap_ * kOut);
    h_out_.reset(cap_ * kOut);
  }
  std::vector<int4> bx(boxes.size());
  for (size_t i = 0; i < boxes.size(); ++i) bx[i] = {boxes[i].x0, boxes[i].y0, boxes[i].x1, boxes[i].y1};
  CUDA_CHECK(cudaMemcpyAsync(d_boxes_.get(), bx.data(), bx.size() * sizeof(int4), cudaMemcpyHostToDevice, s));
  ink_kernel<<<static_cast<unsigned>(boxes.size()), 256, 0, s>>>(static_cast<const uint8_t *>(page.data), page.step,
                                                                 page.cols, page.rows, d_boxes_.get(), d_out_.get());
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpyAsync(h_out_.get(), d_out_.get(), boxes.size() * kOut * sizeof(float), cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  for (size_t i = 0; i < boxes.size(); ++i) {
    const float *p = h_out_.get() + i * kOut;
    res[i] = {p[0], p[1], p[2], p[3], p[4]};
  }
  return res;
}

}  // namespace hp
