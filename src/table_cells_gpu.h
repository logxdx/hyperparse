#pragma once
// GPU side of table_cells.h: the letterboxed grey canvas becomes the network's NHWC RGB input on
// the device (one u8 plane uploaded instead of three float planes).
#include <cstdint>

#include <cuda_runtime.h>

namespace hp {

void launch_grey_to_rgb01(const uint8_t *grey_dev, float *out_dev, int n, cudaStream_t stream);

}  // namespace hp
