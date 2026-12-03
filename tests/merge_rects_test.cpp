// merge_rects (text_layer.cpp): the pass-based merge gives exactly the rects, in the same order, as the
// original rescan-after-every-merge loop. Random sets (scattered, clustered, chains that only merge through
// grown rects, duplicates, touching edges), compared bit for bit.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct RectF {
  float x0, y0, x1, y1;
};

std::vector<RectF> merge_old(std::vector<RectF> rs, float gap) {
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t i = 0; i < rs.size() && !changed; ++i)
      for (size_t j = i + 1; j < rs.size(); ++j) {
        const RectF &p = rs[i], &q = rs[j];
        if (p.x0 - gap <= q.x1 && q.x0 - gap <= p.x1 && p.y0 - gap <= q.y1 && q.y0 - gap <= p.y1) {
          rs[i] = {std::min(p.x0, q.x0), std::min(p.y0, q.y0), std::max(p.x1, q.x1), std::max(p.y1, q.y1)};
          rs.erase(rs.begin() + (long)j);
          changed = true;
          break;
        }
      }
  }
  return rs;
}

std::vector<RectF> merge_new(std::vector<RectF> rs, float gap) {
  std::vector<char> alive(rs.size(), 1);
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t i = 0; i < rs.size(); ++i) {
      if (!alive[i]) continue;
      for (size_t j = i + 1; j < rs.size(); ++j) {
        if (!alive[j]) continue;
        const RectF &p = rs[i], &q = rs[j];
        if (p.x0 - gap <= q.x1 && q.x0 - gap <= p.x1 && p.y0 - gap <= q.y1 && q.y0 - gap <= p.y1) {
          rs[i] = {std::min(p.x0, q.x0), std::min(p.y0, q.y0), std::max(p.x1, q.x1), std::max(p.y1, q.y1)};
          alive[j] = 0;
          changed = true;
        }
      }
    }
  }
  size_t k = 0;
  for (size_t i = 0; i < rs.size(); ++i)
    if (alive[i]) rs[k++] = rs[i];
  rs.resize(k);
  return rs;
}

int main() {
  std::mt19937 rng(12345);
  int cases = 0, bad = 0;
  for (int t = 0; t < 20000; ++t) {
    const int n = 1 + (int)(rng() % (t < 19900 ? 60 : 1500));
    const int mode = t % 4;
    const float gap = (t % 3 == 0) ? 0.5f : (t % 3 == 1 ? 3.0f : 0.0f);
    std::uniform_real_distribution<float> U(0, 600), S(0.5f, mode == 1 ? 3 : 40);
    std::vector<RectF> rs;
    for (int i = 0; i < n; ++i) {
      float x, y;
      if (mode == 2) {  // chains: rects along a diagonal, touching only after growth
        x = (float)(i % 50) * 7.9f + U(rng) * 0.01f;
        y = (float)(i / 50) * 13.f + (float)(i % 7);
      } else if (mode == 3) {  // grid-snapped, duplicates and exactly touching edges
        x = (float)(rng() % 40) * 10.f;
        y = (float)(rng() % 40) * 10.f;
      } else {
        x = U(rng);
        y = U(rng);
      }
      const float w = mode == 3 ? 10.f : S(rng), h = mode == 3 ? 10.f : S(rng);
      rs.push_back({x, y, x + w, y + h});
    }
    const auto a = merge_old(rs, gap), b = merge_new(rs, gap);
    ++cases;
    if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(RectF)) != 0) {
      if (++bad < 5) std::printf("MISMATCH case %d n=%d mode=%d: %zu vs %zu rects\n", t, n, mode, a.size(), b.size());
    }
  }
  std::printf("%d cases, %d mismatches\n", cases, bad);
  // Timing on a CAD-like set.
  std::vector<RectF> big;
  std::uniform_real_distribution<float> U(0, 2000), S(1, 8);
  for (int i = 0; i < 4000; ++i) {
    const float x = U(rng), y = U(rng);
    big.push_back({x, y, x + S(rng), y + S(rng)});
  }
  using C = std::chrono::steady_clock;
  auto t0 = C::now();
  const auto o = merge_old(big, 3.f);
  auto t1 = C::now();
  const auto nw = merge_new(big, 3.f);
  auto t2 = C::now();
  std::printf("4000 rects: old %.1f ms, new %.1f ms, %zu/%zu rects, identical %d\n",
              std::chrono::duration<double, std::milli>(t1 - t0).count(),
              std::chrono::duration<double, std::milli>(t2 - t1).count(), o.size(), nw.size(),
              o.size() == nw.size() && std::memcmp(o.data(), nw.data(), o.size() * sizeof(RectF)) == 0);
  return bad != 0;
}
