#pragma once
// LayoutNet (OCRia-nano-1 tablenet.onnx: 6-layer transformer over text units + CNN image branch,
// 4.27M params) on TensorRT, FP16 or INT8 (tablenet_<p>.plan). Inputs feats [1,N,68], mask [1,N] bool, pairf [1,N,N,2],
// image [1,1,1024,1024], boxes [1,N,4], valid [1,2]; outputs node [1,N,2], pair [1,5,N,N],
// cls [1,N,13]. N is dynamic, 2..kMaxUnits (one optimization profile).

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "core/common/cuda/cuda_ptr.h"
#include "core/engine/trt/trt_engine.h"
#include "tablenet/decode.h"
#include "tablenet/features.h"

namespace hp::tn {

class TableNet {
 public:
  bool load(const std::string &plan_path);
  // One page; thread-safe (calls are serialized); blocks until the logits are on the host.
  Logits forward(const std::vector<float> &feats, const std::vector<float> &pairf, int n, const ImgInput &img,
                 cudaStream_t stream);
  // The same with the pair rule features and the image canvas built on the GPU (features_gpu.h)
  // from the units' boxes, the page's rules and its 1024-side image (`img`: boxes and valid only,
  // image_boxes): no N x N x 2 and no 4 MB float upload per table page, identical values.
  Logits forward(const std::vector<float> &feats, int n, const std::vector<std::array<float, 4>> &unit_boxes,
                 const Rules &rules, const PageImage &im, const ImgInput &img, cudaStream_t stream);

 private:
  void reserve(int n);
  Logits run(int n, const ImgInput &img, cudaStream_t stream);  // execute + logits to the host

  std::mutex mu_;
  std::unique_ptr<hp::core::engine::TrtEngine> engine_;
  int cap_ = 0;  // units the per-N buffers hold
  int n_pair_ = 5, n_cls_ = 13;
  hp::core::CudaPtr<float> d_feats_, d_pairf_, d_image_, d_boxes_, d_valid_, d_node_, d_pair_, d_cls_;
  hp::core::CudaPtr<uint8_t> d_mask_;
  hp::core::CudaPtr<float> d_ubox_, d_rules_;  // forward with a PageImage: unit boxes, rules h then v
  hp::core::CudaPtr<uint8_t> d_px_;            // ... and the page image (u8, kImgSide^2 at most)
  size_t rules_cap_ = 0;
};

}  // namespace hp::tn
