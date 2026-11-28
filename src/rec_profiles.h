#pragma once
// Optimization profiles of the column-budget text recognizer (rec_batcher.h).
//
// TensorRT sizes an execution context's device memory for the largest input of any
// profile. One profile up to 32 lines x 4000 px is 128k columns and took 1,042 MiB
// on the RTX 4050, though the batcher never runs more than ~8k columns at once. So
// the plan carries one profile per width band, each capped at max_b x max_w <= 8192
// columns, and the batcher packs each batch to fit the band of its widest line.

#include <array>

namespace hp {

struct RecProfile {
  int max_w;  // widest line (px, after resizing to height 48), a multiple of 32
  int max_b;  // lines per batch: min(32, 8192 / max_w)
};

inline constexpr std::array<RecProfile, 10> kRecProfiles = {{
    {256, 32}, {320, 25}, {416, 19}, {512, 16}, {640, 12}, {832, 9}, {1024, 8}, {1376, 5}, {2048, 4}, {4000, 2},
}};

// Index of the narrowest profile that takes a line `w` px wide (w <= 4000).
[[nodiscard]] constexpr int rec_profile_for(int w) {
  for (int i = 0; i < static_cast<int>(kRecProfiles.size()); ++i)
    if (w <= kRecProfiles[i].max_w) return i;
  return static_cast<int>(kRecProfiles.size()) - 1;
}

static_assert(kRecProfiles.back().max_w == 4000, "the last profile must take the widest line (kMaxW)");

}  // namespace hp
