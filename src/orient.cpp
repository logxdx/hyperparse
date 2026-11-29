#include "orient.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "multi_resize.h"
#include "core/common/cuda/cuda_check.h"

namespace hp {
namespace {

constexpr int kSide = 224;
constexpr int kLabels[4] = {0, 90, 180, 270};

nvinfer1::Dims dims4(int64_t a, int64_t b, int64_t c, int64_t d) {
  nvinfer1::Dims x{};
  x.nbDims = 4;
  x.d[0] = a, x.d[1] = b, x.d[2] = c, x.d[3] = d;
  return x;
}

}  // namespace

bool DocOrient::load(const std::string &plan_path) {
  engine_ = std::make_unique<hp::core::engine::TrtEngine>(plan_path);
  if (!engine_->load()) return false;
  d_in_.reset(3 * kSide * kSide);
  d_out_.reset(4);
  h_out_.reset(4);
  if (!engine_->set_input_shape("x", dims4(1, 3, kSide, kSide))) return false;
  engine_->set_tensor_address("x", d_in_.get());
  engine_->set_tensor_address("fetch_name_0", d_out_.get());
  return true;
}

OrientResult DocOrient::classify(const uint8_t *page_dev, int w, int h, cudaStream_t stream) {
  // Short side to 256 (cv2 INTER_LINEAR, half-pixel centres), centred 224 x 224, RGB, ImageNet
  // mean / std: doc_ori_spec. It was a CPU loop over the host page before the upload (with the GPU
  // thread waiting on it); float coordinates instead of double, decisions unchanged on the
  // rotation benchmarks.
  ResizeTable t;
  t.add(doc_ori_spec(w, h, d_in_.get()));
  launch_multi_resize(page_dev, static_cast<size_t>(w) * 3, w, h, t, stream);
  if (!engine_->execute(stream)) throw std::runtime_error("DocOrient: execute failed");
  CUDA_CHECK(cudaMemcpyAsync(h_out_.get(), d_out_.get(), 4 * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const float *p = h_out_.get();
  const int k = static_cast<int>(std::max_element(p, p + 4) - p);
  return {kLabels[k], p[k]};
}

void rotate_upright_bgr(uint8_t *bgr, int &w, int &h, int degrees_cw) {
  if (degrees_cw != 90 && degrees_cw != 180 && degrees_cw != 270) return;
  const int W0 = w, H0 = h;
  const int W1 = degrees_cw == 180 ? W0 : H0, H1 = degrees_cw == 180 ? H0 : W0;
  std::vector<uint8_t> out(static_cast<size_t>(W0) * H0 * 3);
  for (int y = 0; y < H1; ++y)
    for (int x = 0; x < W1; ++x) {
      int sx, sy;  // source pixel in the original image
      if (degrees_cw == 90) sx = W0 - 1 - y, sy = x;            // turn back counter-clockwise
      else if (degrees_cw == 270) sx = y, sy = H0 - 1 - x;      // turn back clockwise
      else sx = W0 - 1 - x, sy = H0 - 1 - y;
      std::memcpy(&out[(static_cast<size_t>(y) * W1 + x) * 3], bgr + (static_cast<size_t>(sy) * W0 + sx) * 3, 3);
    }
  std::memcpy(bgr, out.data(), out.size());
  w = W1, h = H1;
}

void box_to_original(float &x0, float &y0, float &x1, float &y1, int degrees_cw, float w0, float h0) {
  const float a0 = x0, b0 = y0, a1 = x1, b1 = y1;
  if (degrees_cw == 90) x0 = w0 - b1, x1 = w0 - b0, y0 = a0, y1 = a1;
  else if (degrees_cw == 270) x0 = b0, x1 = b1, y0 = h0 - a1, y1 = h0 - a0;
  else if (degrees_cw == 180) x0 = w0 - a1, x1 = w0 - a0, y0 = h0 - b1, y1 = h0 - b0;
}

}  // namespace hp
