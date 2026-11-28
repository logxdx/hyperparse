// The rec profile table (src/rec_profiles.h) against the batcher's limits: every
// profile stays under the column budget, widths ascend, and any line width the
// batcher can produce (48..4000, multiples of 32) has a profile that takes it.
// Also replays RecBatcher's packing rule on random widths and checks each batch
// fits its profile. No GPU needed.

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

#include "rec_profiles.h"

using namespace hp;

static int failures = 0;
#define CHECK(c)                                                    \
  do {                                                              \
    if (!(c)) {                                                     \
      std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
      ++failures;                                                   \
    }                                                               \
  } while (0)

int main() {
  for (size_t i = 0; i < kRecProfiles.size(); ++i) {
    const RecProfile &p = kRecProfiles[i];
    CHECK(p.max_b >= 1 && p.max_b <= 32);
    CHECK(p.max_b * p.max_w <= 8192);
    CHECK(p.max_w % 32 == 0);
    if (i) CHECK(p.max_w > kRecProfiles[i - 1].max_w && p.max_b <= kRecProfiles[i - 1].max_b);
  }
  for (int w = 48; w <= 4000; w += 32) {
    const RecProfile &p = kRecProfiles[rec_profile_for(w)];
    CHECK(w <= p.max_w);
    if (rec_profile_for(w) > 0) CHECK(w > kRecProfiles[rec_profile_for(w) - 1].max_w);  // the narrowest
  }

  // RecBatcher::enqueue's packing on sorted widths.
  std::mt19937 rng(7);
  std::uniform_int_distribution<int> width(48, 4000);
  for (int trial = 0; trial < 200; ++trial) {
    std::vector<int> w(1 + trial * 3);
    for (int &x : w) x = std::max(48, (std::min(width(rng), 4000) + 31) / 32 * 32);
    std::ranges::sort(w);
    size_t lines = 0;
    for (size_t beg = 0; beg < w.size();) {
      size_t end = beg;
      int W = 0, prof = 0;
      while (end < w.size()) {
        const int nw = std::max(W, w[end]);
        const int np = rec_profile_for(nw);
        if (end > beg && static_cast<int>(end - beg + 1) > kRecProfiles[np].max_b) break;
        W = nw;
        prof = np;
        ++end;
      }
      CHECK(end > beg);
      CHECK(static_cast<int>(end - beg) <= kRecProfiles[prof].max_b);
      CHECK(W <= kRecProfiles[prof].max_w);
      CHECK(static_cast<int>(end - beg) * W <= 8192);
      lines += end - beg;
      beg = end;
    }
    CHECK(lines == w.size());
  }
  if (failures) {
    std::fprintf(stderr, "rec_profiles_test: %d failures\n", failures);
    return 1;
  }
  std::puts("rec_profiles_test: ok");
  return 0;
}
