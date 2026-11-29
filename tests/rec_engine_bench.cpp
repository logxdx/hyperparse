// Text-recognizer engine latency per batch shape, for comparing rec plans on identical inputs:
//
//   rec_engine_bench <plan> [iterations]
//


#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>

#include <cuda_runtime.h>

#include "core/engine/trt/trt_engine.h"

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: rec_engine_bench <plan> [iterations]\n");
    return 2;
  }
  const int iters = argc > 2 ? std::atoi(argv[2]) : 200;
  hp::core::engine::TrtEngine e(argv[1]);
  if (!e.load()) return 1;
  cudaStream_t s;
  cudaStreamCreate(&s);
  float *in = nullptr;
  void *out = nullptr;
  cudaMalloc(&in, sizeof(float) * 3 * 48 * 8192);
  cudaMalloc(&out, sizeof(uint16_t) * (8192 / 8 + 64) * 18710);
  cudaMemset(in, 0, sizeof(float) * 3 * 48 * 8192);
  const int shapes[][2] = {{32, 256}, {25, 320}, {19, 416}, {16, 512}, {12, 640}, {9, 832}, {8, 1024}, {5, 1376},
                           {4, 2048}, {2, 4000}, {8, 320}, {4, 640}, {1, 256}, {1, 1024}};
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  std::printf("%s (%d profile%s)\n%8s %6s %10s %12s\n", argv[1], e.num_profiles(), e.num_profiles() > 1 ? "s" : "", "batch", "width",
              "ms/call", "us/column");
  double total = 0;
  for (const auto &sh : shapes) {
    nvinfer1::Dims d{};
    d.nbDims = 4;
    d.d[0] = sh[0];
    d.d[1] = 3;
    d.d[2] = 48;
    d.d[3] = sh[1];
    e.bind_io(in, out);
    for (int i = 0; i < 20; ++i)
      if (!e.infer_dynamic(d, s)) return std::fprintf(stderr, "infer failed at %dx%d\n", sh[0], sh[1]), 1;
    cudaEventRecord(a, s);
    for (int i = 0; i < iters; ++i) (void)e.infer_dynamic(d, s);
    cudaEventRecord(b, s);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    const double per = ms / iters;
    total += per;
    std::printf("%8d %6d %10.3f %12.3f\n", sh[0], sh[1], per, 1000.0 * per / (sh[0] * sh[1]));
  }
  std::printf("sum of the %zu shapes: %.3f ms\n", sizeof shapes / sizeof shapes[0], total);
  return 0;
}
