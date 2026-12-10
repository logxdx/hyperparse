#include "rec_batcher.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <unordered_map>
#include <string>
#include <cmath>
#include <array>
#include <numeric>
#include <stdexcept>

#include "core/common/geometry/perspective.h"
#include "core/kernels/kernels.h"
#include "core/recognition/ctc_decode.h"
#include "core/recognition/rec_geometry.h"
#include "engine_build.h"
#include <fstream>
#include <sstream>
#include <nlohmann/json.hpp>
#include "script.h"
#include "typography.h"

namespace hp {

namespace {

// A decoded character with its position along the line in CTC steps (stride_ input columns each).
struct Emit {
  float at;
  const std::string *text;
  float score;
};

// Joins the emitted characters; records each one's byte offset and position along the line (0..1).
std::pair<std::string, float> join_emits(const std::vector<Emit> &e, float steps, std::vector<CharX> &pos) {
  // A line otherwise in Latin letters reads "一" (U+4E00, one stroke) only where the print has a dash.
  static const std::string kYi = "\xE4\xB8\x80", kDash = "-";
  int latin = 0, cjk = 0;
  for (const Emit &x : e) {
    const unsigned char c = static_cast<unsigned char>((*x.text)[0]);
    latin += c < 0x80 && std::isalpha(c);
    cjk += c >= 0xE3 && *x.text != kYi;
  }
  const bool dash_yi = cjk == 0 && (latin >= 3 || e.size() == 1);  // or a box holding only the dash
  std::string text;
  float score = 0;
  pos.clear();
  for (const Emit &x : e) {
    pos.push_back({static_cast<uint32_t>(text.size()), steps > 0 ? std::clamp(x.at / steps, 0.f, 1.f) : 0.f});
    text += dash_yi && *x.text == kYi ? kDash : *x.text;
    score += x.score;
  }
  return {std::move(text), e.empty() ? 0.f : score / static_cast<float>(e.size())};
}

}  // namespace

bool RecBatcher::load(const std::string &plan, const std::string &dict) {
  engine_ = std::make_unique<hp::core::engine::TrtEngine>(plan);
  if (!engine_->load()) return false;
  const auto &outs = engine_->output_names();
  ids_out_ = std::ranges::find(outs, "ids") != outs.end() && std::ranges::find(outs, "conf") != outs.end();
  if (ids_out_) {  // OCRia-nano: ids + conf, one grey channel, its character set
    const nvinfer1::DataType it = engine_->tensor_type("ids");
    if (it != nvinfer1::DataType::kINT64 && it != nvinfer1::DataType::kINT32)
      throw std::runtime_error(plan + ": ids must be int32 or int64");
    if (engine_->tensor_type("conf") != nvinfer1::DataType::kFLOAT) throw std::runtime_error(plan + ": conf must be FP32");
    ids64_ = it == nvinfer1::DataType::kINT64;
    in_name_ = engine_->input_names().at(0);
    in_ch_ = 1;
    wmul_ = 128;
    max_w_ = std::min(max_w_, kNanoRecMaxW);
    nvinfer1::Dims d{};
    d.nbDims = 4;
    d.d[0] = 1, d.d[1] = 1, d.d[2] = kH, d.d[3] = 512;
    if (!engine_->set_input_shape(in_name_, d)) throw std::runtime_error(plan + ": input is not [N, 1, 48, W]");
    const nvinfer1::Dims od = engine_->tensor_shape("ids");
    if (od.nbDims != 2 || od.d[1] <= 0 || 512 % od.d[1]) throw std::runtime_error(plan + ": unexpected ids shape");
    stride_ = static_cast<int>(512 / od.d[1]);
    std::ifstream f(dict);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    const nlohmann::json j = nlohmann::json::parse(ss.str());
    const nlohmann::json &chars = j.is_object() ? j.at("chars") : j;
    labels_.push_back("blank");
    for (const auto &c : chars) labels_.push_back(c.get<std::string>());
    for (std::string &l : labels_) fold_typography(l);
    classes_ = static_cast<int>(labels_.size());
    return true;
  }
  if (engine_->output_type() != nvinfer1::DataType::kHALF)
    throw std::runtime_error(plan + ": the recogniser's logits must be FP16; rebuild the plan (delete it)");
  nvinfer1::Dims d{};
  d.nbDims = 4;
  d.d[0] = 1;
  d.d[1] = 3;
  d.d[2] = kH;
  d.d[3] = 320;
  int seq = 0;
  engine_->probe_output_dims(d, seq, classes_);
  labels_.push_back("blank");
  if (!hp::core::recognition::load_label_dict(dict, labels_)) return false;
  for (std::string &l : labels_) fold_typography(l);  // typography.h: curly quotes, dashes, ellipsis to ASCII
  if ((int)labels_.size() != classes_) throw std::runtime_error("rec dict/model class mismatch: " + std::to_string(labels_.size() - 2) + " dictionary entries (+ blank, space) vs " + std::to_string(classes_) + " model classes in " + plan + " (output rank " + std::to_string(engine_->get_output_dims().nbDims) + ")");
  const std::vector<uint8_t> mask = non_cjk_class_mask(labels_);
  d_non_cjk_ = hp::core::CudaPtr<uint8_t>(mask.size());
  CUDA_CHECK(cudaMemcpy(d_non_cjk_.get(), mask.data(), mask.size(), cudaMemcpyHostToDevice));
  // Largest single batch: the column budget, or one line at max width.
  const size_t max_cols = std::max(kColumnBudget, max_w_);
  d_out_ = hp::core::CudaPtr<uint16_t>(max_cols / 8 * (size_t)classes_);  // FP16 logits
  return true;
}

TextRecognizer::Texts RecBatcher::run(const hp::core::GpuImage &img, const std::vector<hp::core::Box> &boxes,
                                      cudaStream_t s, bool no_cjk) {
  const RecGroup g{&boxes, no_cjk};
  enqueue(img, {&g, 1}, s);
  return collect();
}

namespace {

// A line wider than max_w_ (after scaling to height kH) is recognised in pieces of at most
// kPieceW columns that overlap by kPieceOverlap (about two glyph heights), and stitched by
// position (collect). Squeezing it to max_w_ instead blurs small print on wide pages.
constexpr int kPieceW = 1984, kPieceOverlap = 96;

hp::core::Box lerp_quad(const std::array<std::array<float, 2>, 4> &q, float a, float b) {
  auto at = [](const std::array<float, 2> &p, const std::array<float, 2> &r, float t) {
    return std::array<int, 2>{static_cast<int>(std::lround(p[0] + (r[0] - p[0]) * t)),
                              static_cast<int>(std::lround(p[1] + (r[1] - p[1]) * t))};
  };
  hp::core::Box o{};
  o.pts = {at(q[0], q[1], a), at(q[0], q[1], b), at(q[3], q[2], b), at(q[3], q[2], a)};
  return o;
}

}  // namespace

void RecBatcher::enqueue(const hp::core::GpuImage &img, std::span<const RecGroup> groups, cudaStream_t s) {
  bs_.clear();
  piece_.clear();
  n_out_ = 0;
  size_t in_total = 0, rows_total = 0;
  std::vector<hp::core::Box> slot_box;  // packed piece -> the box it reads
  // Each group is packed on its own: pieces sorted by exact width, then packed into the
  // profile of their width band. piece_ maps a packed piece to its output line.
  for (const RecGroup &grp : groups) {
    const std::vector<hp::core::Box> &boxes = *grp.boxes;
    struct Item {
      hp::core::Box box;
      Piece piece;
      int w;
    };
    std::vector<Item> items;
    items.reserve(boxes.size());
    for (int i = 0; i < (int)boxes.size(); ++i) {
      const auto ct = hp::core::compute_crop_transform(boxes[i], kH, 1 << 20);  // natural width
      const int wn = std::max(ct.crop_width, hp::core::recognition::kMinRecWidth);
      if (wn <= max_w_) {
        items.push_back({boxes[i], {n_out_ + i, 0, 1, 0.f, 1.f, wn}, pad_width(wn)});
        continue;
      }
      // The quad in reading order (compute_crop_transform reads a vertical box from its
      // bottom-left corner), so each piece is a plain left-to-right quad.
      const hp::core::Box &bx = boxes[i];
      const int o[4] = {ct.vertical ? 3 : 0, ct.vertical ? 0 : 1, ct.vertical ? 1 : 2, ct.vertical ? 2 : 3};
      std::array<std::array<float, 2>, 4> q;
      for (int k = 0; k < 4; ++k) q[k] = {(float)bx[o[k]][0], (float)bx[o[k]][1]};
      const int piece_w = std::min(kPieceW, max_w_);
      const int n = (wn - kPieceOverlap + piece_w - kPieceOverlap - 1) / (piece_w - kPieceOverlap);
      const float len = (float)(wn + (n - 1) * kPieceOverlap) / n;  // piece width, columns
      const float step = (len - kPieceOverlap) / wn, span = len / wn;
      for (int k = 0; k < n; ++k) {
        const float a = k * step, b = k + 1 == n ? 1.f : std::min(1.f, a + span);
        const hp::core::Box pb = lerp_quad(q, a, b);
        const int pw = std::max(hp::core::compute_crop_transform(pb, kH, max_w_).crop_width, 48);
        items.push_back({pb, {n_out_ + i, k, n, a, b, pw}, pad_width(pw)});
      }
    }
    const int n = (int)items.size();
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::ranges::stable_sort(order, {}, [&](int i) { return items[i].w; });
    const int slot0 = (int)piece_.size();
    for (int i = 0; i < n; ++i) {
      piece_.push_back(items[order[i]].piece);
      slot_box.push_back(items[order[i]].box);
    }
    // Pieces ascend in width: pack them under the column budget (<= max_batch_ lines,
    // lines x widest <= kColumnBudget; a single piece may be up to max_w_ wide).
    for (int beg = 0; beg < n;) {
      int end = beg, W = 0;
      while (end < n && end - beg < max_batch_) {
        const int nw = std::max(W, items[order[end]].w);
        if (end > beg && (end - beg + 1) * nw > kColumnBudget) break;
        W = nw;
        ++end;
      }
      bs_.push_back({slot0 + beg, slot0 + end, W, in_total, rows_total, W / stride_, grp.no_cjk});
      in_total += (size_t)(end - beg) * in_ch_ * kH * W;
      rows_total += (size_t)(end - beg) * (W / stride_);
      beg = end;
    }
    n_out_ += (int)boxes.size();
  }
  if (n_out_ == 0) return;
  if (in_total > in_cap_) { d_in_.reset(in_total); in_cap_ = in_total; }
  if (rows_total > rows_cap_) {
    d_idx_.reset(rows_total); d_score_.reset(rows_total);
    h_idx_.reset(rows_total); h_score_.reset(rows_total);
    if (ids64_) { d_ids64_.reset(rows_total); h_ids64_.reset(rows_total); }
    rows_cap_ = rows_total;
  }
  // One launch: every piece of every batch, straight into its batch's input tensor.
  crops_.clear();
  for (const auto &b : bs_)
    for (int j = b.beg; j < b.end; ++j)
      crops_.add_rec_line(slot_box[j], d_in_.get() + b.in_off + (size_t)(j - b.beg) * in_ch_ * kH * b.W, b.W, kH,
                          in_ch_ == 1);
  crops_.launch(static_cast<const uint8_t *>(img.data), img.step, img.cols, img.rows, s);

  for (auto &b : bs_) {
    const int cnt = b.end - b.beg;
    nvinfer1::Dims d{};
    d.nbDims = 4;
    d.d[0] = cnt;
    d.d[1] = in_ch_;
    d.d[2] = kH;
    d.d[3] = b.W;
    if (ids_out_) {  // ids + conf straight into this batch's rows
      engine_->set_tensor_address(in_name_, d_in_.get() + b.in_off);
      engine_->set_tensor_address("ids", ids64_ ? static_cast<void *>(d_ids64_.get() + b.row_off)
                                                : static_cast<void *>(d_idx_.get() + b.row_off));
      engine_->set_tensor_address("conf", d_score_.get() + b.row_off);
      if (!engine_->set_input_shape(in_name_, d) || !engine_->execute(s)) throw std::runtime_error("rec execute failed");
      const nvinfer1::Dims od = engine_->tensor_shape("ids");
      b.T = static_cast<int>(od.d[1]);
      if (b.T != b.W / stride_) throw std::runtime_error("rec: unexpected sequence length");
      continue;
    }
    engine_->bind_io(d_in_.get() + b.in_off, d_out_.get());
    if (!engine_->infer_dynamic(d, s)) throw std::runtime_error("rec execute failed");
    b.T = engine_->get_output_dims().d[1];
    if (b.T > b.W / 8) throw std::runtime_error("rec: unexpected sequence length");
    hp::core::kernels::cuda_argmax_logits(d_out_.get(), d_idx_.get() + b.row_off, d_score_.get() + b.row_off,
                                          cnt * b.T, classes_, s, b.no_cjk ? d_non_cjk_.get() : nullptr);
  }
  // Rows are laid out per batch at stride W/stride_ per line; copy the whole region once.
  if (ids64_)
    CUDA_CHECK(cudaMemcpyAsync(h_ids64_.get(), d_ids64_.get(), rows_total * sizeof(int64_t), cudaMemcpyDeviceToHost, s));
  else
    CUDA_CHECK(cudaMemcpyAsync(h_idx_.get(), d_idx_.get(), rows_total * sizeof(int), cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaMemcpyAsync(h_score_.get(), d_score_.get(), rows_total * sizeof(float), cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaEventRecord(done_, s));
}

TextRecognizer::Texts RecBatcher::collect() {
  Texts out(n_out_);
  pos_.assign(n_out_, {});
  if (n_out_ == 0) return out;
  CUDA_CHECK(cudaEventSynchronize(done_));
  if (ids64_) {  // class ids fit int (the character set is small)
    size_t rows = 0;
    for (const auto &b : bs_) rows = std::max(rows, b.row_off + (size_t)(b.end - b.beg) * b.T);
    for (size_t r = 0; r < rows; ++r) h_idx_.get()[r] = static_cast<int>(h_ids64_.get()[r]);
  }
  // Pieces of split lines: each decoded character with its position along the whole line
  // (0..1), from its CTC time step (stride_ input columns per step) within its piece.
  struct Glyph {
    float at;
    int piece;
    std::string text;
    float score;
  };
  std::unordered_map<int, std::vector<Glyph>> split;
  for (const auto &b : bs_)
    for (int j = b.beg; j < b.end; ++j) {
      const int *idx = h_idx_.get() + b.row_off + (size_t)(j - b.beg) * b.T;
      const float *sc = h_score_.get() + b.row_off + (size_t)(j - b.beg) * b.T;
      const Piece &p = piece_[j];
      // OCRia-nano: only the steps of the line's own width (the rest read the white padding), as liteparse.
      const int T = ids_out_ ? std::clamp(p.width / stride_, 1, b.T) : b.T;
      const float st = static_cast<float>(stride_);
      if (p.count == 1) {
        std::vector<Emit> e;
        for (int t = 0, last = -1; t < T; last = idx[t], ++t)
          if (idx[t] != last && idx[t] != 0 && idx[t] < (int)labels_.size())
            e.push_back({t + 0.5f, &labels_[idx[t]], sc[t]});
        out[p.out] = join_emits(e, p.width / st, pos_[p.out]);
        continue;
      }
      std::vector<Glyph> &g = split[p.out];
      for (int t = 0, last = -1; t < T; last = idx[t], ++t)
        if (idx[t] != last && idx[t] != 0 && idx[t] < (int)labels_.size()) {
          const float u = std::min(1.f, (t + 0.5f) * st / p.width);
          g.push_back({p.a + u * (p.b - p.a), p.index, labels_[idx[t]], sc[t]});
        }
    }
  // Stitch: piece k keeps its characters between the middles of its overlaps with its
  // neighbours, so a character in an overlap is taken once, from the piece that sees it
  // further from its edge.
  std::unordered_map<int, std::vector<std::pair<float, float>>> spans;
  std::unordered_map<int, float> line_cols;  // the whole line's width in columns, from any of its pieces
  for (const Piece &p : piece_)
    if (p.count > 1) {
      auto &v = spans[p.out];
      v.resize(p.count);
      v[p.index] = {p.a, p.b};
      if (p.b > p.a) line_cols[p.out] = p.width / (p.b - p.a);
    }
  for (auto &[line, glyphs] : split) {
    const auto &v = spans[line];
    std::ranges::stable_sort(glyphs, {}, &Glyph::at);
    // Positions along the line (0..1) in steps of the whole line's width.
    const float steps = line_cols[line] / static_cast<float>(stride_);
    std::vector<Emit> e;
    for (const Glyph &g : glyphs) {
      const float lo = g.piece == 0 ? -1.f : 0.5f * (v[g.piece - 1].second + v[g.piece].first);
      const float hi = g.piece + 1 == (int)v.size() ? 2.f : 0.5f * (v[g.piece].second + v[g.piece + 1].first);
      if (g.at < lo || g.at >= hi) continue;
      e.push_back({g.at * steps, &g.text, g.score});
    }
    out[line] = join_emits(e, steps, pos_[line]);
  }
  split_lines_run += (int)split.size();
  batches_run += (int)bs_.size();
  lines_run += n_out_;
  n_out_ = 0;
  return out;
}

}  // namespace hp
