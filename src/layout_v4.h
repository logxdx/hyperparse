#pragma once
// PP-DocLayoutV4 on TensorRT (ModelConfig::layout == "v4"): the layout engine of the V4 pipeline. One plan
// (layout_v4_800.plan, FP16 inside, exported from the Transformers model): images [1,3,800,800] (the page stretched by
// cv2-style bicubic, RGB, /255; multi_resize v4_spec) -> scores [1,300], labels [1,300] (each query's best class),
// quads [1,300,10] (centre + four corner offsets + 0.5, of the stretched input, 0..1), relative and successor order
// logits [1,300,300].
//
// collect(): the queries scoring >= 0.5, each with its own class (kPPLabels, all 25 kept), Role, quad and reading
// order rank. The rank comes from the model's order heads decoded as the reference post-processing does
// (decode_order). A formula number joins the display formula beside it (the formula model then reads it, as with
// D-FINE's formula boxes); two regions of one class at nearly the same place keep the higher-scoring one.

#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "core/common/cuda/cuda_ptr.h"
#include "core/engine/trt/trt_engine.h"
#include "layout_class.h"
#include "multi_resize.h"

namespace hp {

class LayoutV4 {
 public:
  static constexpr int kQueries = 300;
  bool load(const std::string &plan_path, int size);
  [[nodiscard]] int size() const { return size_; }
  ResizeOut resize_spec(int page_w, int page_h);
  void enqueue(cudaStream_t stream);
  [[nodiscard]] std::vector<LayoutBox> collect(float score_thresh = 0.5f) const;

 private:
  int size_ = 800;
  int page_w_ = 0, page_h_ = 0;
  std::unique_ptr<hp::core::engine::TrtEngine> engine_;
  hp::core::CudaPtr<float> d_in_, d_scores_, d_quads_, d_rel_, d_succ_;
  hp::core::CudaPtr<int> d_labels_;
  hp::core::CudaHostPtr<float> h_scores_, h_quads_, h_rel_, h_succ_;
  hp::core::CudaHostPtr<int> h_labels_;
};

// The reading order of n regions from the order heads' logits (row-major n x n, restricted to the kept queries in
// query order), as Transformers' PPDocLayoutV4ImageProcessor._decode_reading_order: successor logits > 0 form a
// "directly precedes" graph; the weakest edge of every cycle goes until it is a DAG; its (undirected) components are
// sorted topologically, ties broken by the summed relative-order sigmoid towards the other candidates; components are
// laid out by their mean relative-order vote. Returns each region's 0-based rank.
std::vector<int> decode_order(const std::vector<float> &relative, const std::vector<float> &successor, int n);

// V4 boxes pictures and charts piece by piece (an infographic's icons, a figure's panels): those lying together, with
// the small labels around them, are added as one figure region (picture / chart) so that it is cropped whole; the
// pieces inside it are panels (crops.h nested_image), not cropped or linked on their own.
void group_figures(std::vector<LayoutBox> &boxes, float page_w, float page_h);

}  // namespace hp
