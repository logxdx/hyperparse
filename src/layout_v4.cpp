#include "layout_v4.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <stdexcept>

#include "core/common/cuda/cuda_check.h"

namespace hp {

namespace {

struct Edge {
  int i, j;
  float w;
  bool alive = true;
};

// Strongly connected component label of every node (Tarjan), over the alive edges.
std::vector<int> scc(int n, const std::vector<Edge> &e) {
  std::vector<std::vector<int>> adj(static_cast<size_t>(n));
  for (const Edge &x : e)
    if (x.alive) adj[static_cast<size_t>(x.i)].push_back(x.j);
  std::vector<int> idx(static_cast<size_t>(n), -1), low(static_cast<size_t>(n), 0), comp(static_cast<size_t>(n), -1);
  std::vector<char> on(static_cast<size_t>(n), 0);
  std::vector<int> st;
  int counter = 0, nc = 0;
  std::function<void(int)> dfs = [&](int v) {
    idx[static_cast<size_t>(v)] = low[static_cast<size_t>(v)] = counter++;
    st.push_back(v), on[static_cast<size_t>(v)] = 1;
    for (int w : adj[static_cast<size_t>(v)]) {
      if (idx[static_cast<size_t>(w)] < 0) dfs(w), low[static_cast<size_t>(v)] = std::min(low[static_cast<size_t>(v)], low[static_cast<size_t>(w)]);
      else if (on[static_cast<size_t>(w)]) low[static_cast<size_t>(v)] = std::min(low[static_cast<size_t>(v)], idx[static_cast<size_t>(w)]);
    }
    if (low[static_cast<size_t>(v)] == idx[static_cast<size_t>(v)]) {
      int w;
      do {
        w = st.back(), st.pop_back(), on[static_cast<size_t>(w)] = 0, comp[static_cast<size_t>(w)] = nc;
      } while (w != v);
      ++nc;
    }
  };
  for (int v = 0; v < n; ++v)
    if (idx[static_cast<size_t>(v)] < 0) dfs(v);
  return comp;
}

}  // namespace

std::vector<int> decode_order(const std::vector<float> &relative, const std::vector<float> &successor, int n) {
  std::vector<int> ranks(static_cast<size_t>(n), 0);
  if (n <= 1) return ranks;
  auto R = [&](int i, int j) { return relative[static_cast<size_t>(i) * n + j]; };
  auto S = [&](int i, int j) { return successor[static_cast<size_t>(i) * n + j]; };
  // "Directly precedes" edges, in the reference's insertion order (row-major).
  std::vector<Edge> e;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (i != j && S(i, j) > 0) e.push_back({i, j, S(i, j)});
  // Drop the weakest edge of every cyclic component until the graph is a DAG.
  for (;;) {
    const std::vector<int> c = scc(n, e);
    std::vector<int> weakest(static_cast<size_t>(n), -1);  // by component label
    bool any = false;
    for (size_t k = 0; k < e.size(); ++k) {
      const Edge &x = e[k];
      if (!x.alive || c[static_cast<size_t>(x.i)] != c[static_cast<size_t>(x.j)]) continue;
      int &wk = weakest[static_cast<size_t>(c[static_cast<size_t>(x.i)])];
      if (wk < 0 || x.w < e[static_cast<size_t>(wk)].w) wk = static_cast<int>(k);  // ties: the first edge
      any = true;
    }
    if (!any) break;
    for (int k : weakest)
      if (k >= 0) e[static_cast<size_t>(k)].alive = false;
  }
  // Undirected components, labelled from node 0 up (scipy's order), each a sorted node list.
  std::vector<int> parent(static_cast<size_t>(n));
  std::iota(parent.begin(), parent.end(), 0);
  std::function<int(int)> find = [&](int v) { return parent[static_cast<size_t>(v)] == v ? v : parent[static_cast<size_t>(v)] = find(parent[static_cast<size_t>(v)]); };
  for (const Edge &x : e)
    if (x.alive) parent[static_cast<size_t>(find(x.i))] = find(x.j);
  std::vector<std::vector<int>> comps;
  std::vector<int> comp_of(static_cast<size_t>(n), -1);
  for (int v = 0; v < n; ++v) {
    const int r = find(v);
    if (comp_of[static_cast<size_t>(r)] < 0) comp_of[static_cast<size_t>(r)] = static_cast<int>(comps.size()), comps.emplace_back();
    comps[static_cast<size_t>(comp_of[static_cast<size_t>(r)])].push_back(v);
  }
  // Relative-order probabilities (diagonal 0) and each node's vote (column sum: how much it is read after others).
  std::vector<float> P(static_cast<size_t>(n) * n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      const float x = R(i, j), a = std::exp(-std::fabs(x));
      P[static_cast<size_t>(i) * n + j] = i == j ? 0.f : (x >= 0 ? 1.f / (1.f + a) : a / (1.f + a));
    }
  std::vector<float> votes(static_cast<size_t>(n), 0.f);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) votes[static_cast<size_t>(j)] += P[static_cast<size_t>(i) * n + j];
  // Each component sorted topologically; ties broken by the summed probability of preceding the other candidates.
  std::vector<std::vector<int>> orders;
  for (const std::vector<int> &nodes : comps) {
    if (nodes.size() == 1) {
      orders.push_back(nodes);
      continue;
    }
    const int m = static_cast<int>(nodes.size());
    std::vector<int> local(static_cast<size_t>(n), -1);
    for (int k = 0; k < m; ++k) local[static_cast<size_t>(nodes[static_cast<size_t>(k)])] = k;
    std::vector<int> indeg(static_cast<size_t>(m), 0);
    std::vector<std::vector<int>> g(static_cast<size_t>(m));
    for (const Edge &x : e) {
      if (!x.alive) continue;
      const int a = local[static_cast<size_t>(x.i)], b = local[static_cast<size_t>(x.j)];
      if (a < 0 || b < 0) continue;
      g[static_cast<size_t>(a)].push_back(b), ++indeg[static_cast<size_t>(b)];
    }
    std::vector<int> cand, ord;
    for (int k = 0; k < m; ++k)
      if (!indeg[static_cast<size_t>(k)]) cand.push_back(k);
    while (!cand.empty()) {
      int best = cand[0];
      if (cand.size() > 1) {
        float best_score = -1.f;
        best = -1;
        for (int c : cand) {
          float s = 0.f;
          for (int o : cand)
            if (o != c) s += P[static_cast<size_t>(nodes[static_cast<size_t>(c)]) * n + nodes[static_cast<size_t>(o)]];
          if (s > best_score || (s == best_score && (best < 0 || c < best))) best_score = s, best = c;
        }
      }
      cand.erase(std::find(cand.begin(), cand.end(), best));
      ord.push_back(best);
      for (int nb : g[static_cast<size_t>(best)])
        if (--indeg[static_cast<size_t>(nb)] == 0) cand.push_back(nb);
    }
    if (static_cast<int>(ord.size()) < m)  // a cycle left nodes stranded: they follow in index order
      for (int k = 0; k < m; ++k)
        if (std::find(ord.begin(), ord.end(), k) == ord.end()) ord.push_back(k);
    std::vector<int> o;
    for (int k : ord) o.push_back(nodes[static_cast<size_t>(k)]);
    orders.push_back(std::move(o));
  }
  // Components by their mean vote: the earliest-read component first.
  std::vector<float> mean(orders.size());
  for (size_t k = 0; k < orders.size(); ++k) {
    float s = 0.f;
    for (int v : orders[k]) s += votes[static_cast<size_t>(v)];
    mean[k] = s / static_cast<float>(orders[k].size());
  }
  std::vector<size_t> by(orders.size());
  std::iota(by.begin(), by.end(), size_t{0});
  std::stable_sort(by.begin(), by.end(), [&](size_t a, size_t b) { return mean[a] < mean[b]; });
  int r = 0;
  for (size_t k : by)
    for (int v : orders[k]) ranks[static_cast<size_t>(v)] = r++;
  return ranks;
}

bool LayoutV4::load(const std::string &plan_path, int size) {
  size_ = size;
  engine_ = std::make_unique<hp::core::engine::TrtEngine>(plan_path);
  if (!engine_->load()) return false;
  constexpr size_t Q = kQueries;
  d_in_ = hp::core::CudaPtr<float>(static_cast<size_t>(3) * size * size);
  d_scores_ = hp::core::CudaPtr<float>(Q);
  d_labels_ = hp::core::CudaPtr<int>(Q);
  d_quads_ = hp::core::CudaPtr<float>(Q * 10);
  d_rel_ = hp::core::CudaPtr<float>(Q * Q);
  d_succ_ = hp::core::CudaPtr<float>(Q * Q);
  h_scores_ = hp::core::CudaHostPtr<float>(Q);
  h_labels_ = hp::core::CudaHostPtr<int>(Q);
  h_quads_ = hp::core::CudaHostPtr<float>(Q * 10);
  h_rel_ = hp::core::CudaHostPtr<float>(Q * Q);
  h_succ_ = hp::core::CudaHostPtr<float>(Q * Q);
  nvinfer1::Dims d{};
  d.nbDims = 4;
  d.d[0] = 1, d.d[1] = 3, d.d[2] = d.d[3] = size;
  if (!engine_->set_input_shape("images", d)) return false;
  engine_->set_tensor_address("images", d_in_.get());
  engine_->set_tensor_address("scores", d_scores_.get());
  engine_->set_tensor_address("labels", d_labels_.get());
  engine_->set_tensor_address("quads", d_quads_.get());
  engine_->set_tensor_address("rel_order", d_rel_.get());
  engine_->set_tensor_address("succ_order", d_succ_.get());
  return true;
}

ResizeOut LayoutV4::resize_spec(int page_w, int page_h) {
  page_w_ = page_w, page_h_ = page_h;
  return v4_spec(size_, d_in_.get());
}

void LayoutV4::enqueue(cudaStream_t stream) {
  if (!engine_->execute(stream)) throw std::runtime_error("PP-DocLayoutV4 execute failed");
  constexpr size_t Q = kQueries;
  CUDA_CHECK(cudaMemcpyAsync(h_scores_.get(), d_scores_.get(), Q * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_labels_.get(), d_labels_.get(), Q * sizeof(int), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_quads_.get(), d_quads_.get(), Q * 10 * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_rel_.get(), d_rel_.get(), Q * Q * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_succ_.get(), d_succ_.get(), Q * Q * sizeof(float), cudaMemcpyDeviceToHost, stream));
}

std::vector<LayoutBox> LayoutV4::collect(float score_thresh) const {
  const float W = static_cast<float>(page_w_), H = static_cast<float>(page_h_);
  const float cw = W / 200.f, ch = H / 200.f;  // the shaped test's grain (as the V3 mask cell)
  // Kept queries in query order (the reference keeps torch.unique's sorted queries for the order heads).
  std::vector<int> keep;
  for (int q = 0; q < kQueries; ++q) {
    const int c = h_labels_.get()[q];
    if (h_scores_.get()[q] >= score_thresh && c >= 0 && c < static_cast<int>(kPPLabels.size())) keep.push_back(q);
  }
  const int n = static_cast<int>(keep.size());
  std::vector<float> rel(static_cast<size_t>(n) * n), succ(static_cast<size_t>(n) * n);
  for (int a = 0; a < n; ++a)
    for (int b = 0; b < n; ++b) {
      const size_t src = static_cast<size_t>(keep[static_cast<size_t>(a)]) * kQueries + keep[static_cast<size_t>(b)];
      rel[static_cast<size_t>(a) * n + b] = h_rel_.get()[src], succ[static_cast<size_t>(a) * n + b] = h_succ_.get()[src];
    }
  const std::vector<int> rank = decode_order(rel, succ, n);
  std::vector<LayoutBox> out;
  for (int a = 0; a < n; ++a) {
    const int q = keep[static_cast<size_t>(a)];
    const float *b = h_quads_.get() + 10 * q;
    LayoutBox lb;
    lb.cls = -1, lb.pp_cls = h_labels_.get()[q], lb.score = h_scores_.get()[q], lb.order = rank[static_cast<size_t>(a)];
    for (int k = 0; k < 4; ++k)
      lb.poly.push_back({std::clamp((b[0] + b[2 + 2 * k] - 0.5f) * W, 0.f, W), std::clamp((b[1] + b[3 + 2 * k] - 0.5f) * H, 0.f, H)});
    lb.x0 = lb.x1 = lb.poly[0][0], lb.y0 = lb.y1 = lb.poly[0][1];
    for (const auto &v : lb.poly) lb.x0 = std::min(lb.x0, v[0]), lb.x1 = std::max(lb.x1, v[0]), lb.y0 = std::min(lb.y0, v[1]), lb.y1 = std::max(lb.y1, v[1]);
    if (lb.x1 - lb.x0 < 1.f || lb.y1 - lb.y0 < 1.f) continue;
    // Tilted enough to leave out >= 10% of its box: containment and crops follow the quad.
    double area = 0;
    for (size_t i = 0, j = 3; i < 4; j = i++) area += static_cast<double>(lb.poly[j][0]) * lb.poly[i][1] - static_cast<double>(lb.poly[i][0]) * lb.poly[j][1];
    const float box = (lb.x1 - lb.x0) * (lb.y1 - lb.y0), miss = box - static_cast<float>(std::fabs(area) / 2);
    lb.shaped = miss >= 0.1f * box && miss >= 6 * cw * ch;
    lb.tol = std::max(cw, ch);
    lb.role = pp_role(lb.pp_cls, 0.5f * (lb.y0 + lb.y1), H);
    out.push_back(std::move(lb));
  }
  // Two regions of one class at nearly the same place (IoU >= 0.8): the higher-scoring one.
  std::vector<size_t> by(out.size());
  std::iota(by.begin(), by.end(), size_t{0});
  std::stable_sort(by.begin(), by.end(), [&](size_t a, size_t b) { return out[a].score > out[b].score; });
  auto iou = [](const LayoutBox &a, const LayoutBox &b) {
    const float ix = std::min(a.x1, b.x1) - std::max(a.x0, b.x0), iy = std::min(a.y1, b.y1) - std::max(a.y0, b.y0);
    if (ix <= 0 || iy <= 0) return 0.f;
    const float i = ix * iy;
    return i / ((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - i);
  };
  std::vector<char> drop(out.size(), 0);
  for (size_t x = 0; x < by.size(); ++x)
    for (size_t y = 0; y < x && !drop[by[x]]; ++y)
      if (!drop[by[y]] && out[by[x]].pp_cls == out[by[y]].pp_cls && iou(out[by[x]], out[by[y]]) >= 0.8f) drop[by[x]] = 1;
  // A formula number joins the display formula beside it (same row, the nearest one): the formula model reads it.
  for (size_t i = 0; i < out.size(); ++i) {
    if (drop[i] || out[i].role != Role::kFormulaNumber) continue;
    LayoutBox &nb = out[i];
    int f = -1;
    float gap = 1e30f;
    for (size_t j = 0; j < out.size(); ++j) {
      const LayoutBox &o = out[j];
      if (drop[j] || o.role != Role::kFormula) continue;
      if (std::min(o.y1, nb.y1) - std::max(o.y0, nb.y0) < 0.5f * std::min(o.y1 - o.y0, nb.y1 - nb.y0)) continue;
      const float d = std::max(o.x0 - nb.x1, nb.x0 - o.x1);
      if (d < gap && d < 0.3f * W) gap = d, f = static_cast<int>(j);
    }
    if (f < 0) continue;
    LayoutBox &fb = out[static_cast<size_t>(f)];
    fb.x0 = std::min(fb.x0, nb.x0), fb.y0 = std::min(fb.y0, nb.y0), fb.x1 = std::max(fb.x1, nb.x1), fb.y1 = std::max(fb.y1, nb.y1);
    fb.poly = {{fb.x0, fb.y0}, {fb.x1, fb.y0}, {fb.x1, fb.y1}, {fb.x0, fb.y1}}, fb.shaped = false;
    drop[i] = 1;
  }
  std::vector<LayoutBox> res;
  for (size_t i = 0; i < out.size(); ++i)
    if (!drop[i]) res.push_back(std::move(out[i]));
  std::stable_sort(res.begin(), res.end(), [](const LayoutBox &a, const LayoutBox &b) { return a.order < b.order; });
  return res;
}

}  // namespace hp
