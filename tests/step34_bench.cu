// Per-item timings of the CPU -> GPU moves (old path against new, each in isolation; needs a GPU):
//   #1  page orientation input: CPU 224 px resize + upload  vs  GPU resize of the uploaded page
//   #2  turning a page: CPU rotate                          vs  GPU rotate kernel
//   #4  formula crops of a turned page: host copies of the CPU-turned page  vs  device -> host copies
//   #9  LayoutNet pair rule features: CPU build + upload    vs  GPU kernel
//   #12 LayoutNet image canvas: CPU float canvas + upload   vs  upload of the u8 page + GPU kernel
//   #13 LayoutNet outputs to the host: 5 pair channels      vs  4 (pageable), and 4 pinned
//   #17 OrderNet latency while LayoutNet runs: one shared stream  vs  its own stream
//   #18 OrderNet decode per page: decode_blocks_order twice vs  plan_blocks once + order_lines twice
// usage: step34_bench <engine dir with tablenet_fp16.plan, order_fp16.plan> <ordernet dump dir>...

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include "multi_resize.h"
#include "ordernet/net.h"
#include "ordernet/order.h"
#include "orient.h"
#include "tablenet/features.h"
#include "tablenet/features_gpu.h"
#include "tablenet/tablenet.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

// Median of `reps` timings of f() (ms).
template <class F>
double med(int reps, F f) {
  std::vector<double> t;
  for (int i = 0; i < reps; ++i) t.push_back(f());
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

// The orientation preprocessing before the move (orient.cpp at 2215f47).
void old_orient_input(const uint8_t *bgr, int w, int h, std::vector<float> &out) {
  constexpr int kSide = 224, kShort = 256;
  constexpr float kMean[3] = {0.485f, 0.456f, 0.406f}, kStd[3] = {0.229f, 0.224f, 0.225f};
  const double s = static_cast<double>(kShort) / std::min(w, h);
  const int rw = std::max(1, static_cast<int>(std::lround(w * s))), rh = std::max(1, static_cast<int>(std::lround(h * s)));
  const int ox = std::max(0, (rw - kSide) / 2), oy = std::max(0, (rh - kSide) / 2);
  const double fx = static_cast<double>(w) / rw, fy = static_cast<double>(h) / rh;
  const size_t plane = static_cast<size_t>(kSide) * kSide;
  out.assign(3 * plane, 0.f);
  for (int y = 0; y < std::min(kSide, rh); ++y) {
    const double sy = std::clamp((y + oy + 0.5) * fy - 0.5, 0.0, static_cast<double>(h - 1));
    const int y0 = static_cast<int>(sy), y1 = std::min(y0 + 1, h - 1);
    const float wy = static_cast<float>(sy - y0);
    for (int x = 0; x < std::min(kSide, rw); ++x) {
      const double sx = std::clamp((x + ox + 0.5) * fx - 0.5, 0.0, static_cast<double>(w - 1));
      const int x0 = static_cast<int>(sx), x1 = std::min(x0 + 1, w - 1);
      const float wx = static_cast<float>(sx - x0);
      const uint8_t *p00 = bgr + (static_cast<size_t>(y0) * w + x0) * 3, *p01 = bgr + (static_cast<size_t>(y0) * w + x1) * 3;
      const uint8_t *p10 = bgr + (static_cast<size_t>(y1) * w + x0) * 3, *p11 = bgr + (static_cast<size_t>(y1) * w + x1) * 3;
      for (int c = 0; c < 3; ++c) {
        const int k = 2 - c;
        const float v = (1 - wy) * ((1 - wx) * p00[k] + wx * p01[k]) + wy * ((1 - wx) * p10[k] + wx * p11[k]);
        out[c * plane + static_cast<size_t>(y) * kSide + x] = (v / 255.f - kMean[c]) / kStd[c];
      }
    }
  }
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <engine dir> <ordernet dump dir>...\n", argv[0]);
    return 2;
  }
  const std::string eng = argv[1];
  std::mt19937 rng(7);
  cudaStream_t s;
  cudaStreamCreate(&s);
  const int W = 1275, H = 1650;  // US Letter at 150 DPI
  const size_t page_bytes = static_cast<size_t>(W) * H * 3;
  uint8_t *h_page;
  cudaMallocHost(&h_page, page_bytes);  // the page slot ring is pinned shared memory
  for (size_t i = 0; i < page_bytes; ++i) h_page[i] = static_cast<uint8_t>(rng() & 255);
  uint8_t *d_page, *d_rot;
  cudaMalloc(&d_page, page_bytes);
  cudaMalloc(&d_rot, page_bytes);
  cudaMemcpy(d_page, h_page, page_bytes, cudaMemcpyHostToDevice);

  // #1
  {
    std::vector<float> in;
    float *d_in;
    cudaMalloc(&d_in, sizeof(float) * 3 * 224 * 224);
    const double old_ms = med(15, [&] {
      const auto t = Clock::now();
      old_orient_input(h_page, W, H, in);
      cudaMemcpyAsync(d_in, in.data(), in.size() * sizeof(float), cudaMemcpyHostToDevice, s);
      cudaStreamSynchronize(s);
      return ms(t, Clock::now());
    });
    const double new_ms = med(15, [&] {
      const auto t = Clock::now();
      hp::ResizeTable tb;
      tb.add(hp::doc_ori_spec(W, H, d_in));
      hp::launch_multi_resize(d_page, static_cast<size_t>(W) * 3, W, H, tb, s);
      cudaStreamSynchronize(s);
      return ms(t, Clock::now());
    });
    std::printf("#1  orientation input, %dx%d page:  old %.3f ms  new %.3f ms  (GPU thread time per scanned page)\n", W, H,
                old_ms, new_ms);
    cudaFree(d_in);
  }
  // #2 and #4: a page turned 90 degrees with 4 display formulas of 700 x 120 px
  {
    struct Crop { int x0, y0, w, h; };
    const std::vector<Crop> crops = {{200, 200, 700, 120}, {250, 450, 700, 120}, {180, 700, 700, 120}, {300, 950, 700, 120}};
    std::vector<uint8_t> page(h_page, h_page + page_bytes);
    const double old_rot = med(9, [&] {
      std::memcpy(page.data(), h_page, page_bytes);
      int w = W, h = H;
      const auto t = Clock::now();
      hp::rotate_upright_bgr(page.data(), w, h, 90);
      return ms(t, Clock::now());
    });
    const double new_rot = med(15, [&] {
      const auto t = Clock::now();
      hp::launch_rotate_upright_bgr(d_page, W, H, 90, d_rot, s);
      cudaStreamSynchronize(s);
      return ms(t, Clock::now());
    });
    const int Wr = H, Hr = W;  // turned page
    const double old_crops = med(15, [&] {
      const auto t = Clock::now();
      for (const Crop &c : crops) {
        const size_t row = static_cast<size_t>(c.w) * 3;
        std::vector<uint8_t> px(row * c.h);
        for (int y = c.y0; y < c.y0 + c.h; ++y)
          std::memcpy(px.data() + (y - c.y0) * row, page.data() + (static_cast<size_t>(y) * Wr + c.x0) * 3, row);
      }
      return ms(t, Clock::now());
    });
    const double new_crops = med(15, [&] {
      const auto t = Clock::now();
      for (const Crop &c : crops) {
        const size_t row = static_cast<size_t>(c.w) * 3;
        std::vector<uint8_t> px(row * c.h);
        cudaMemcpy2D(px.data(), row, d_rot + (static_cast<size_t>(c.y0) * Wr + c.x0) * 3, static_cast<size_t>(Wr) * 3, row,
                     c.h, cudaMemcpyDeviceToHost);
      }
      return ms(t, Clock::now());
    });
    (void)Hr;
    std::printf("#2  turning a %dx%d page:        old %.3f ms  new %.3f ms  (GPU thread time per turned page)\n", W, H, old_rot,
                new_rot);
    std::printf("#4  4 formula crops, turned page: old %.3f ms  new %.3f ms  (host copies vs device->host)\n", old_crops,
                new_crops);
    std::printf("    #2 + #4 per turned page with 4 formulas: old %.3f ms  new %.3f ms\n", old_rot + old_crops, new_rot + new_crops);
  }
  // #9 and #12: old = CPU build + upload, new = GPU kernel (pair) / u8 upload + kernel (canvas)
  for (const int n : {64, 256, 1200}) {
    std::uniform_real_distribution<double> X(0, 600), Wd(5, 120), Y(0, 800), Hd(4, 14);
    std::vector<hp::tn::Unit> units(n);
    std::vector<std::array<float, 4>> boxes(n);
    for (int i = 0; i < n; ++i) {
      const double x = X(rng), y = Y(rng);
      units[i].pbox = {x, y, x + Wd(rng), y + Hd(rng)};
      for (int k = 0; k < 4; ++k) boxes[i][k] = static_cast<float>(units[i].pbox[k]);
    }
    hp::tn::Rules r;
    for (int k = 0; k < 20; ++k) {
      const float x0 = static_cast<float>(X(rng));
      r.h.push_back({static_cast<float>(Y(rng)), x0, x0 + 300.f});
      const float y0 = static_cast<float>(Y(rng));
      r.v.push_back({static_cast<float>(X(rng)), y0, y0 + 200.f});
    }
    float *dpair, *db, *drules;
    cudaMalloc(&dpair, sizeof(float) * 2 * n * n);
    cudaMalloc(&db, sizeof(float) * 4 * n);
    cudaMalloc(&drules, sizeof(float) * 3 * 40);
    const double old9 = med(5, [&] {
      const auto t = Clock::now();
      const std::vector<float> p = hp::tn::pair_rule_features(units, r);
      cudaMemcpyAsync(dpair, p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice, s);
      cudaStreamSynchronize(s);
      return ms(t, Clock::now());
    });
    const double new9 = med(15, [&] {
      const auto t = Clock::now();
      cudaMemcpyAsync(db, boxes.data(), sizeof(float) * 4 * n, cudaMemcpyHostToDevice, s);
      cudaMemcpyAsync(drules, r.h.data(), sizeof(float) * 3 * 20, cudaMemcpyHostToDevice, s);
      cudaMemcpyAsync(drules + 60, r.v.data(), sizeof(float) * 3 * 20, cudaMemcpyHostToDevice, s);
      hp::tn::launch_pair_rule_features(db, n, drules, 20, drules + 60, 20, dpair, s);
      cudaStreamSynchronize(s);
      return ms(t, Clock::now());
    });
    std::printf("#9  pair rule features n=%4d:    old %.3f ms  new %.3f ms  (assembly thread time per table page)\n", n, old9,
                new9);
    cudaFree(dpair), cudaFree(db), cudaFree(drules);
  }
  {
    hp::tn::PageImage im;
    im.w = 792, im.h = 1024, im.k = 1.f;
    im.px.resize(static_cast<size_t>(im.w) * im.h);
    for (auto &p : im.px) p = static_cast<uint8_t>(rng() & 255);
    const std::vector<hp::tn::Unit> none;
    float *dc;
    uint8_t *dpx;
    cudaMalloc(&dc, sizeof(float) * hp::tn::kImgSide * hp::tn::kImgSide);
    cudaMalloc(&dpx, im.px.size());
    const double old12 = med(9, [&] {
      const auto t = Clock::now();
      const hp::tn::ImgInput in = hp::tn::image_input(im, none);
      cudaMemcpyAsync(dc, in.canvas.data(), in.canvas.size() * sizeof(float), cudaMemcpyHostToDevice, s);
      cudaStreamSynchronize(s);
      return ms(t, Clock::now());
    });
    const double new12 = med(15, [&] {
      const auto t = Clock::now();
      cudaMemcpyAsync(dpx, im.px.data(), im.px.size(), cudaMemcpyHostToDevice, s);
      hp::tn::launch_canvas(dpx, im.w, im.h, hp::tn::kImgSide, dc, s);
      cudaStreamSynchronize(s);
      return ms(t, Clock::now());
    });
    std::printf("#12 image canvas 792x1024:       old %.3f ms  new %.3f ms  (assembly thread time per table page)\n", old12, new12);
    cudaFree(dc), cudaFree(dpx);
  }
  // #13: LayoutNet output copies (node n x 13 floats ~ small; pair channels x n x n; cls)
  for (const int n : {256, 1200}) {
    const size_t pair1 = static_cast<size_t>(n) * n;
    float *d;
    cudaMalloc(&d, sizeof(float) * 5 * pair1);
    std::vector<float> host(5 * pair1);
    float *pin;
    cudaMallocHost(&pin, sizeof(float) * 5 * pair1);
    auto copy = [&](float *dst, int ch) {
      return med(15, [&] {
        const auto t = Clock::now();
        cudaMemcpyAsync(dst, d, sizeof(float) * ch * pair1, cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        return ms(t, Clock::now());
      });
    };
    const double c5 = copy(host.data(), 5), c4 = copy(host.data(), 4), p4 = copy(pin, 4);
    std::printf("#13 pair scores n=%4d to host:   5 ch pageable %.3f ms  4 ch pageable %.3f ms (shipped)  4 ch pinned %.3f ms\n", n,
                c5, c4, p4);
    cudaFree(d), cudaFreeHost(pin);
  }
  // #17: OrderNet calls (n = 256 lines) while another thread runs LayoutNet (n = 256 units)
  {
    hp::tn::TableNet tnet;
    hp::on::OrderNet onet;
    if (!tnet.load(eng + "/tablenet_fp16.plan") || !onet.load(eng + "/order_fp16.plan")) {
      std::fprintf(stderr, "cannot load the LayoutNet / OrderNet plans from %s\n", eng.c_str());
      return 1;
    }
    const int n = 256;
    std::uniform_real_distribution<float> U(0, 1);
    std::vector<float> tf(static_cast<size_t>(n) * hp::tn::kFeatDim), pf(static_cast<size_t>(n) * n * 2),
        of(static_cast<size_t>(n) * hp::on::kFeats);
    for (auto &v : tf) v = U(rng);
    for (auto &v : pf) v = 0;
    for (auto &v : of) v = U(rng);
    hp::tn::ImgInput img;
    img.canvas.assign(static_cast<size_t>(hp::tn::kImgSide) * hp::tn::kImgSide, 0.f);
    img.boxes.assign(n, {0.1f, 0.1f, 0.2f, 0.12f});
    img.valid[0] = img.valid[1] = 1.f;
    cudaStream_t s2;
    cudaStreamCreate(&s2);
    for (int i = 0; i < 3; ++i) (void)tnet.forward(tf, pf, n, img, s), (void)onet.forward(of, n, s);  // warm
    auto run = [&](cudaStream_t order_stream) {
      std::atomic<bool> stop{false};
      std::thread table([&] {
        while (!stop) (void)tnet.forward(tf, pf, n, img, s);
      });
      std::vector<double> lat;
      const auto t0 = Clock::now();
      while (ms(t0, Clock::now()) < 2000) {
        const auto t = Clock::now();
        (void)onet.forward(of, n, order_stream);
        lat.push_back(ms(t, Clock::now()));
      }
      stop = true;
      table.join();
      std::sort(lat.begin(), lat.end());
      return std::array<double, 2>{lat[lat.size() / 2], lat[lat.size() * 95 / 100]};
    };
    const auto shared = run(s), own = run(s2);
    std::printf("#17 OrderNet n=256 during LayoutNet: shared stream p50 %.3f / p95 %.3f ms   own stream p50 %.3f / p95 %.3f ms\n",
                shared[0], shared[1], own[0], own[1]);
    cudaStreamDestroy(s2);
  }
  // #18: OrderNet decode from the reference dumps
  {
    double t_old = 0, t_new = 0;
    int pages = 0, same = 0;
    for (int ai = 2; ai < argc; ++ai)
      for (const auto &e : fs::directory_iterator(argv[ai])) {
        if (e.path().extension() != ".json") continue;
        std::ifstream f(e.path());
        const nlohmann::json j = nlohmann::json::parse(f);
        if (!j.contains("a")) continue;
        std::vector<hp::on::Line> lines;
        for (size_t i = 0; i < j["boxes"].size(); ++i) {
          hp::on::Line l;
          for (int k = 0; k < 4; ++k) l.box[k] = j["boxes"][i][k].get<float>();
          l.text = j["texts"][i].get<std::string>();
          lines.push_back(std::move(l));
        }
        hp::on::Heads h;
        h.n = static_cast<int>(lines.size());
        h.a = j["a"].get<std::vector<float>>();
        h.cls = j["cls"].get<std::vector<float>>();
        h.same = j["same"].get<std::vector<float>>();
        auto t = Clock::now();
        const auto o1 = hp::on::decode_blocks_order(h, lines);
        const auto o2 = hp::on::decode_blocks_order(h, lines);
        t_old += ms(t, Clock::now());
        t = Clock::now();
        const hp::on::BlockPlan p = hp::on::plan_blocks(h);
        const auto n1 = hp::on::order_lines(h, lines, p);
        const auto n2 = hp::on::order_lines(h, lines, p);
        t_new += ms(t, Clock::now());
        ++pages;
        same += o1 == n1 && o2 == n2;
      }
    std::printf("#18 OrderNet decode, %d pages:    old %.3f ms/page  new %.3f ms/page  (orders identical on %d/%d)\n", pages,
                t_old / std::max(pages, 1), t_new / std::max(pages, 1), same, pages);
  }
  return 0;
}
