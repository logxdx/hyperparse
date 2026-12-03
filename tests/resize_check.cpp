// V4 input check: resize_check <in.bgr> <w> <h> <out.f32> runs launch_multi_resize with v4_spec (800 x 800, bicubic,
// RGB, /255) on a packed u8 BGR image and writes the CHW float32 tensor, for comparison with a reference resize.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

#include <cuda_runtime.h>

#include "multi_resize.h"

int main(int argc, char **argv) {
  if (argc != 5) {
    std::fprintf(stderr, "usage: resize_check <in.bgr> <w> <h> <out.f32>\n");
    return 2;
  }
  const int w = std::atoi(argv[2]), h = std::atoi(argv[3]);
  std::vector<uint8_t> px(static_cast<size_t>(w) * h * 3);
  std::ifstream(argv[1], std::ios::binary).read(reinterpret_cast<char *>(px.data()), static_cast<std::streamsize>(px.size()));
  uint8_t *d_src = nullptr;
  float *d_dst = nullptr;
  constexpr int S = 800;
  cudaMalloc(&d_src, px.size());
  cudaMalloc(&d_dst, sizeof(float) * 3 * S * S);
  cudaMemcpy(d_src, px.data(), px.size(), cudaMemcpyHostToDevice);
  hp::ResizeTable t;
  t.add(hp::v4_spec(S, d_dst));
  hp::launch_multi_resize(d_src, static_cast<size_t>(w) * 3, w, h, t, nullptr);
  std::vector<float> out(3 * S * S);
  cudaMemcpy(out.data(), d_dst, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
  std::ofstream(argv[4], std::ios::binary).write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
  cudaFree(d_src);
  cudaFree(d_dst);
  return 0;
}
