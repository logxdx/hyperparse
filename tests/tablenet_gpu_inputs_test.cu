// LayoutNet inputs built on the GPU (tablenet/features_gpu.h) against the CPU builders
// (pair_rule_features, image_input) on random units, rules and page images: must be bit-identical.
// Also times both. Needs a GPU.

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#include "tablenet/features.h"
#include "tablenet/features_gpu.h"

using namespace hp::tn;

int main() {
  std::mt19937 rng(11);
  int failures = 0;
  cudaStream_t s;
  cudaStreamCreate(&s);
  for (const auto [n, nh, nv] : std::vector<std::array<int, 3>>{{2, 0, 0}, {40, 3, 2}, {300, 25, 12}, {1200, 60, 40}}) {
    std::uniform_real_distribution<double> X(0, 600), W(5, 120), Y(0, 800), H(4, 14);
    std::vector<Unit> units(n);
    std::vector<std::array<float, 4>> boxes(n);
    for (int i = 0; i < n; ++i) {
      const double x = X(rng), y = Y(rng);
      units[i].pbox = {x, y, x + W(rng), y + H(rng)};
      for (int k = 0; k < 4; ++k) boxes[i][k] = static_cast<float>(units[i].pbox[k]);
    }
    Rules r;
    for (int k = 0; k < nh; ++k) {
      const float x0 = static_cast<float>(X(rng));
      r.h.push_back({static_cast<float>(Y(rng)), x0, x0 + static_cast<float>(W(rng) * 3)});
    }
    for (int k = 0; k < nv; ++k) {
      const float y0 = static_cast<float>(Y(rng));
      r.v.push_back({static_cast<float>(X(rng)), y0, y0 + static_cast<float>(H(rng) * 20)});
    }
    auto t0 = std::chrono::steady_clock::now();
    const std::vector<float> cpu = pair_rule_features(units, r);
    const double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    float *db, *drh, *drv, *dout;
    cudaMalloc(&db, sizeof(float) * 4 * n);
    cudaMalloc(&drh, sizeof(float) * 3 * std::max(nh, 1));
    cudaMalloc(&drv, sizeof(float) * 3 * std::max(nv, 1));
    cudaMalloc(&dout, sizeof(float) * 2 * n * n);
    cudaMemcpy(db, boxes.data(), sizeof(float) * 4 * n, cudaMemcpyHostToDevice);
    if (nh) cudaMemcpy(drh, r.h.data(), sizeof(float) * 3 * nh, cudaMemcpyHostToDevice);
    if (nv) cudaMemcpy(drv, r.v.data(), sizeof(float) * 3 * nv, cudaMemcpyHostToDevice);
    launch_pair_rule_features(db, n, drh, nh, drv, nv, dout, s);  // warm
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, s);
    launch_pair_rule_features(db, n, drh, nh, drv, nv, dout, s);
    cudaEventRecord(b, s);
    cudaEventSynchronize(b);
    float gpu_ms = 0;
    cudaEventElapsedTime(&gpu_ms, a, b);
    std::vector<float> gpu(cpu.size());
    cudaMemcpy(gpu.data(), dout, sizeof(float) * gpu.size(), cudaMemcpyDeviceToHost);
    const bool same = std::memcmp(cpu.data(), gpu.data(), sizeof(float) * cpu.size()) == 0;
    failures += !same;
    std::printf("pair_rule_features n=%d rules %d+%d: %s  cpu %.3f ms  gpu %.3f ms\n", n, nh, nv,
                same ? "identical" : "DIFFERENT", cpu_ms, gpu_ms);
    cudaFree(db), cudaFree(drh), cudaFree(drv), cudaFree(dout);
  }
  // canvas
  for (const auto [w, h] : std::vector<std::array<int, 2>>{{792, 1024}, {1024, 662}, {300, 200}}) {
    PageImage im;
    im.w = w, im.h = h, im.k = 1.f;
    im.px.resize(static_cast<size_t>(w) * h);
    for (auto &p : im.px) p = static_cast<uint8_t>(rng() & 255);
    const std::vector<Unit> none;
    const std::vector<float> cpu = image_input(im, none).canvas;
    uint8_t *dpx;
    float *dc;
    cudaMalloc(&dpx, im.px.size());
    cudaMalloc(&dc, sizeof(float) * kImgSide * kImgSide);
    cudaMemcpy(dpx, im.px.data(), im.px.size(), cudaMemcpyHostToDevice);
    launch_canvas(dpx, w, h, kImgSide, dc, s);
    std::vector<float> gpu(cpu.size());
    cudaMemcpy(gpu.data(), dc, sizeof(float) * gpu.size(), cudaMemcpyDeviceToHost);
    const bool same = std::memcmp(cpu.data(), gpu.data(), sizeof(float) * cpu.size()) == 0;
    failures += !same;
    std::printf("canvas %dx%d: %s\n", w, h, same ? "identical" : "DIFFERENT");
    cudaFree(dpx), cudaFree(dc);
  }
  std::printf("tablenet_gpu_inputs_test: %s\n", failures ? "FAILED" : "ok");
  return failures ? 1 : 0;
}
