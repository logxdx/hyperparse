#include "engine_build.h"

#include <NvInfer.h>
#include <NvOnnxParser.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <cstdio>
#include <iterator>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <unistd.h>

#include <cstring>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "text_det.h"

namespace hp {
namespace fs = std::filesystem;

namespace {

class BuildLogger : public nvinfer1::ILogger {
  void log(Severity severity, const char *msg) noexcept override {
    if (severity <= Severity::kERROR) std::fprintf(stderr, "[TRT] %s\n", msg);
  }
};

uint16_t to_half_bits(float f) {  // round to nearest even, as __float2half
  const __half h = __float2half_rn(f);
  uint16_t b;
  std::memcpy(&b, &h, sizeof b);
  return b;
}

bool in_scopes(const nvinfer1::ILayer *l, const std::vector<std::string> &scopes) {
  const std::string_view n = l->getName();
  for (const std::string &s : scopes)
    if (n.find(s) != std::string_view::npos) return true;
  return false;
}

bool is_float(nvinfer1::DataType t) { return t == nvinfer1::DataType::kFLOAT || t == nvinfer1::DataType::kHALF; }

// Runs the layers of `scopes` in FP16 only (PlanSpec::fp16_scopes). Every float->float cast
// whose input comes from a layer in scope is bypassed (its consumers read the cast's input; the
// builder drops the dead cast), and each FP32 constant read by an element-wise layer in scope,
// possibly through broadcast shuffles, is replaced by its FP16 rounding. `store` keeps the FP16
// weights alive until the build is done. Returns the number of casts bypassed.
int strip_casts(nvinfer1::INetworkDefinition &net, const std::vector<std::string> &scopes,
                std::vector<std::vector<uint16_t>> &store) {
  using nvinfer1::ILayer;
  using nvinfer1::LayerType;
  std::unordered_map<const nvinfer1::ITensor *, ILayer *> producer;
  std::unordered_map<const nvinfer1::ITensor *, std::vector<std::pair<ILayer *, int>>> consumers;
  for (int i = 0; i < net.getNbLayers(); ++i) {
    ILayer *l = net.getLayer(i);
    for (int k = 0; k < l->getNbOutputs(); ++k) producer[l->getOutput(k)] = l;
    for (int k = 0; k < l->getNbInputs(); ++k)
      if (l->getInput(k)) consumers[l->getInput(k)].push_back({l, k});
  }
  std::unordered_set<const nvinfer1::ITensor *> outputs;
  for (int i = 0; i < net.getNbOutputs(); ++i) outputs.insert(net.getOutput(i));

  int bypassed = 0;
  for (int i = 0; i < net.getNbLayers(); ++i) {
    ILayer *l = net.getLayer(i);
    if (l->getType() != LayerType::kCAST || !in_scopes(l, scopes)) continue;
    nvinfer1::ITensor *in = l->getInput(0), *out = l->getOutput(0);
    auto *cast = static_cast<nvinfer1::ICastLayer *>(l);
    const auto p = producer.find(in);
    if (!is_float(cast->getToType()) || !is_float(in->getType()) || p == producer.end() ||
        !in_scopes(p->second, scopes) || outputs.contains(out))
      continue;
    for (auto [c, k] : consumers[out]) {
      c->setInput(k, *in);
      consumers[in].push_back({c, k});
    }
    consumers[out].clear();
    ++bypassed;
  }

  std::unordered_set<ILayer *> converted;
  for (int i = 0; i < net.getNbLayers(); ++i) {
    ILayer *l = net.getLayer(i);
    if (l->getType() != LayerType::kELEMENTWISE || !in_scopes(l, scopes)) continue;
    for (int k = 0; k < l->getNbInputs(); ++k) {
      ILayer *src = nullptr;
      for (auto it = producer.find(l->getInput(k)); it != producer.end(); it = producer.find(it->second->getInput(0))) {
        if (it->second->getType() == LayerType::kCONSTANT) {
          src = it->second;
          break;
        }
        if (it->second->getType() != LayerType::kSHUFFLE) break;
      }
      if (!src || converted.contains(src)) continue;
      auto *c = static_cast<nvinfer1::IConstantLayer *>(src);
      const nvinfer1::Weights w = c->getWeights();
      if (w.type != nvinfer1::DataType::kFLOAT) continue;
      std::vector<uint16_t> &h = store.emplace_back(static_cast<size_t>(w.count));
      const float *f = static_cast<const float *>(w.values);
      for (int64_t j = 0; j < w.count; ++j) h[j] = to_half_bits(f[j]);
      c->setWeights({nvinfer1::DataType::kHALF, h.data(), w.count});
      converted.insert(src);
    }
  }
  return bypassed;
}

// PlanSpec::drop_identity: every Identity layer with the same type in and out is bypassed (its consumers read its
// input; the builder drops the dead layer). The PP-OCR ONNX exports carry one after nearly every conv's bias add
// (147 in det small, 134 in rec small, 142 in rec medium; 106 in the formula encoder, before its concats). TensorRT
// does not fuse across them: the activation after each conv ran as its own linear-format kernel, with a format
// conversion back to channel-last for the next conv - 30-33% of det / rec GPU time in permutation and reformat
// kernels. Bypassed: det small 12.3 -> 7.4 ms per 1600 x 1248 page, rec small 4.96 -> 3.62 ms per 32 x 256 batch.
// Numerics: the fused activations round once instead of twice, so outputs differ from the unfused plan about as much
// as two builds of the same plan do (perf-audit/KERNELS.md).
int bypass_identities(nvinfer1::INetworkDefinition &net) {
  std::unordered_map<const nvinfer1::ITensor *, std::vector<std::pair<nvinfer1::ILayer *, int>>> consumers;
  for (int i = 0; i < net.getNbLayers(); ++i) {
    nvinfer1::ILayer *l = net.getLayer(i);
    for (int k = 0; k < l->getNbInputs(); ++k)
      if (l->getInput(k)) consumers[l->getInput(k)].push_back({l, k});
  }
  std::unordered_set<const nvinfer1::ITensor *> outputs;
  for (int i = 0; i < net.getNbOutputs(); ++i) outputs.insert(net.getOutput(i));
  int n = 0;
  for (int i = 0; i < net.getNbLayers(); ++i) {
    nvinfer1::ILayer *l = net.getLayer(i);
    if (l->getType() != nvinfer1::LayerType::kIDENTITY || l->getNbInputs() != 1) continue;
    nvinfer1::ITensor *in = l->getInput(0), *out = l->getOutput(0);
    if (!in || in->getType() != out->getType() || outputs.contains(out)) continue;
    for (auto [c, k] : consumers[out]) {
      c->setInput(k, *in);
      consumers[in].push_back({c, k});
    }
    consumers[out].clear();
    ++n;
  }
  return n;
}

nvinfer1::Dims to_dims(const std::vector<int64_t> &v) {
  nvinfer1::Dims d{};
  d.nbDims = static_cast<int32_t>(v.size());
  for (size_t i = 0; i < v.size(); ++i) d.d[i] = v[i];
  return d;
}

InputRange fixed(const std::string &name, std::vector<int64_t> shape) { return {name, shape, shape, shape}; }

// torch's export of expand() sets one entry of a shape vector with ScatterElements(shape, [k],
// [v]). TensorRT has no shape-tensor scatter, so it treats the expand as data-dependent: each
// enqueueV3 computes the vector on the GPU, copies it back and synchronizes (the formula step:
// 4 of them per step, every step waiting for the GPU, and behind other streams' kernels when the
// GPU is shared). The same vector as shape[:k] ++ v ++ shape[k+1:] stays on the host. Only
// index arithmetic changes: the formula step's tokens are the same (arxiv100: 321/321).
void fold_shape_scatters(nvinfer1::INetworkDefinition &net) {
  for (int l = 0; l < net.getNbLayers(); ++l) {
    nvinfer1::ILayer *layer = net.getLayer(l);
    if (layer->getType() != nvinfer1::LayerType::kSCATTER) continue;
    auto *sc = static_cast<nvinfer1::IScatterLayer *>(layer);
    nvinfer1::ITensor *data = sc->getInput(0), *idx = sc->getInput(1), *upd = sc->getInput(2), *out = sc->getOutput(0);
    if (sc->getMode() != nvinfer1::ScatterMode::kELEMENT || !out->isShapeTensor() || data->getDimensions().nbDims != 1 ||
        idx->getDimensions().nbDims != 1 || idx->getDimensions().d[0] != 1 || upd->getDimensions().nbDims != 1)
      continue;
    const int64_t n = data->getDimensions().d[0];
    int64_t k = -1;
    for (int c = 0; c < net.getNbLayers(); ++c) {
      nvinfer1::ILayer *cl = net.getLayer(c);
      if (cl->getType() != nvinfer1::LayerType::kCONSTANT || cl->getOutput(0) != idx) continue;
      const nvinfer1::Weights w = static_cast<nvinfer1::IConstantLayer *>(cl)->getWeights();
      if (w.count == 1 && w.type == nvinfer1::DataType::kINT64) k = *static_cast<const int64_t *>(w.values);
      if (w.count == 1 && w.type == nvinfer1::DataType::kINT32) k = *static_cast<const int32_t *>(w.values);
    }
    if (k < 0) k += n;
    if (n <= 0 || k < 0 || k >= n) continue;
    std::vector<nvinfer1::ITensor *> parts;
    auto dims1 = [](int64_t v) { nvinfer1::Dims d{}; d.nbDims = 1; d.d[0] = v; return d; };
    if (k > 0) parts.push_back(net.addSlice(*data, dims1(0), dims1(k), dims1(1))->getOutput(0));
    parts.push_back(upd);
    if (k + 1 < n) parts.push_back(net.addSlice(*data, dims1(k + 1), dims1(n - k - 1), dims1(1))->getOutput(0));
    nvinfer1::IConcatenationLayer *cat = net.addConcatenation(parts.data(), static_cast<int32_t>(parts.size()));
    cat->setAxis(0);
    nvinfer1::ITensor *repl = cat->getOutput(0);
    for (int u = 0; u < net.getNbLayers(); ++u) {
      nvinfer1::ILayer *user = net.getLayer(u);
      if (user == cat) continue;
      for (int i = 0; i < user->getNbInputs(); ++i)
        if (user->getInput(i) == out) user->setInput(i, *repl);
    }
  }
}

// The ONNX fixes axis `axis` of the named inputs and outputs (the formula step's 1056 KV slots).
// The plan takes them at any length up to that: inputs are zero-padded to the full length inside
// the graph and outputs cut back to the inputs' length. Every other layer keeps the ONNX shapes,
// so TensorRT keeps its kernels (attention reduces over the same 1056 slots: same tokens), while
// the copies at the graph boundary scale with the length passed in. (Attending over only the
// slots passed is faster still, but changes the softmax / PV reduction order: 3 to 10 of the 321
// arxiv100 formulas flip, for any length below 1056 tried, 1024 included.)
void pad_length_axis(nvinfer1::INetworkDefinition &net, const std::vector<std::string> &ins,
                     const std::vector<std::string> &outs, int axis, const std::string &plan) {
  static const int64_t kZero[nvinfer1::Dims::MAX_DIMS] = {}, kOne[nvinfer1::Dims::MAX_DIMS] = {1, 1, 1, 1, 1, 1, 1, 1};
  static std::deque<int64_t> full_store;  // constant weights must outlive the build
  auto dims1 = [](int64_t v) { nvinfer1::Dims d{}; d.nbDims = 1; d.d[0] = v; return d; };
  auto all = [](int n, const int64_t *v) { nvinfer1::Dims d{}; d.nbDims = n; for (int j = 0; j < n; ++j) d.d[j] = v[j]; return d; };
  nvinfer1::ITensor *ref_shape = nullptr;
  int n = 0;
  for (const std::string &name : ins) {
    nvinfer1::ITensor *t = nullptr;
    for (int i = 0; i < net.getNbInputs(); ++i)
      if (name == net.getInput(i)->getName()) t = net.getInput(i);
    if (!t) throw std::runtime_error(plan + ": no input " + name);
    nvinfer1::Dims d = t->getDimensions();
    n = d.nbDims;
    if (axis >= n || d.d[axis] <= 0) throw std::runtime_error(plan + ": " + name + " has no fixed length axis");
    full_store.push_back(d.d[axis]);
    d.d[axis] = -1;
    t->setDimensions(d);
    nvinfer1::IShapeLayer *shape_layer = net.addShape(*t);
    nvinfer1::ITensor *shape = shape_layer->getOutput(0);
    if (!ref_shape) ref_shape = shape;
    std::vector<nvinfer1::ITensor *> parts;  // shape with the axis set back to the full length
    if (axis > 0) parts.push_back(net.addSlice(*shape, dims1(0), dims1(axis), dims1(1))->getOutput(0));
    parts.push_back(net.addConstant(dims1(1), nvinfer1::Weights{nvinfer1::DataType::kINT64, &full_store.back(), 1})->getOutput(0));
    if (axis + 1 < n) parts.push_back(net.addSlice(*shape, dims1(axis + 1), dims1(n - axis - 1), dims1(1))->getOutput(0));
    nvinfer1::IConcatenationLayer *size = net.addConcatenation(parts.data(), static_cast<int32_t>(parts.size()));
    size->setAxis(0);
    nvinfer1::ISliceLayer *pad = net.addSlice(*t, all(n, kZero), all(n, kOne), all(n, kOne));
    pad->setInput(2, *size->getOutput(0));
    pad->setMode(nvinfer1::SampleMode::kFILL);  // fill value 0
    for (int l = 0; l < net.getNbLayers(); ++l) {
      nvinfer1::ILayer *user = net.getLayer(l);
      if (user == pad || user == shape_layer) continue;
      for (int i = 0; i < user->getNbInputs(); ++i)
        if (user->getInput(i) == t) user->setInput(i, *pad->getOutput(0));
    }
  }
  for (const std::string &name : outs) {
    nvinfer1::ITensor *o = nullptr;
    for (int i = 0; i < net.getNbOutputs(); ++i)
      if (name == net.getOutput(i)->getName()) o = net.getOutput(i);
    if (!o || !ref_shape || o->getDimensions().nbDims != n) throw std::runtime_error(plan + ": no output " + name);
    nvinfer1::ISliceLayer *cut = net.addSlice(*o, all(n, kZero), all(n, kOne), all(n, kOne));
    cut->setInput(2, *ref_shape);
    net.unmarkOutput(*o);
    o->setName((name + "_full").c_str());
    cut->getOutput(0)->setName(name.c_str());
    net.markOutput(*cut->getOutput(0));
  }
}

// PlanSpec::half_io, inputs: graph inputs of the ONNX (serialized ModelProto, edited in place)
// that are FP32 and whose every use is a Cast to FP16 are declared FP16 instead, so the casts
// become no-ops and the values are the same. (TensorRT 11.5 cannot swap a network input for
// another: INetworkDefinition::removeTensor keeps it in the graph and the build fails.) Only
// one-byte varints change (elem_type 1 -> 10), so no length prefix moves. Returns the inputs made
// FP16.
std::vector<std::string> half_inputs_onnx(std::string &model, const std::vector<std::string> &names) {
  struct Field {
    uint32_t num, wt;
    size_t beg, end;  // payload: [beg, end) for length-delimited, the varint's bytes otherwise
    uint64_t v;
  };
  auto fields = [&](size_t beg, size_t end) {
    std::vector<Field> out;
    auto varint = [&](size_t &i, uint64_t &v) {
      v = 0;
      for (int sh = 0; i < end && sh < 64; sh += 7) {
        const uint8_t c = static_cast<uint8_t>(model[i++]);
        v |= static_cast<uint64_t>(c & 0x7f) << sh;
        if (!(c & 0x80)) return true;
      }
      return false;
    };
    for (size_t i = beg; i < end;) {
      uint64_t tag = 0, v = 0;
      if (!varint(i, tag)) throw std::runtime_error("ONNX: bad protobuf");
      Field f{static_cast<uint32_t>(tag >> 3), static_cast<uint32_t>(tag & 7), i, i, 0};
      if (f.wt == 0) {
        if (!varint(i, v)) throw std::runtime_error("ONNX: bad protobuf");
        f.end = i, f.v = v;
      } else if (f.wt == 2) {
        if (!varint(i, v) || i + v > end) throw std::runtime_error("ONNX: bad protobuf");
        f.beg = i, f.end = i + v, i += v;
      } else if (f.wt == 1 || f.wt == 5) {
        i += f.wt == 1 ? 8 : 4;
        f.end = i;
      } else {
        throw std::runtime_error("ONNX: unsupported protobuf wire type");
      }
      out.push_back(f);
    }
    return out;
  };
  auto str = [&](const Field &f) { return model.substr(f.beg, f.end - f.beg); };
  auto find = [&](const std::vector<Field> &fs, uint32_t num) -> const Field * {
    for (const Field &f : fs)
      if (f.num == num) return &f;
    return nullptr;
  };
  const std::vector<Field> top = fields(0, model.size());
  const Field *graph = find(top, 7);  // ModelProto.graph
  if (!graph) throw std::runtime_error("ONNX: no graph");
  const std::vector<Field> g = fields(graph->beg, graph->end);
  // Inputs used by anything but a Cast to FP16 (NodeProto: input 1, op_type 4, attribute 5;
  // AttributeProto: name 1, i 3; TensorProto FLOAT16 = 10).
  std::vector<std::string> other_use;
  for (const Field &n : g) {
    if (n.num != 1 || n.wt != 2) continue;
    const std::vector<Field> nf = fields(n.beg, n.end);
    const Field *op = find(nf, 4);
    bool to_half = false;
    if (op && str(*op) == "Cast")
      for (const Field &at : nf)
        if (at.num == 5 && at.wt == 2) {
          const std::vector<Field> af = fields(at.beg, at.end);
          const Field *an = find(af, 1), *ai = find(af, 3);
          if (an && ai && str(*an) == "to" && ai->v == 10) to_half = true;
        }
    if (!to_half)
      for (const Field &in : nf)
        if (in.num == 1 && in.wt == 2) other_use.push_back(str(in));
  }
  std::vector<std::string> done;
  for (const Field &vi : g) {  // GraphProto.input (11): ValueInfoProto name 1, type 2
    if (vi.num != 11 || vi.wt != 2) continue;
    const std::vector<Field> vf = fields(vi.beg, vi.end);
    const Field *name = find(vf, 1), *type = find(vf, 2);
    if (!name || !type) continue;
    const std::string nm = str(*name);
    if (std::find(names.begin(), names.end(), nm) == names.end() ||
        std::find(other_use.begin(), other_use.end(), nm) != other_use.end())
      continue;
    const std::vector<Field> tf = fields(type->beg, type->end);
    const Field *tt = find(tf, 1);  // TypeProto.tensor_type
    if (!tt) continue;
    const std::vector<Field> ef = fields(tt->beg, tt->end);
    const Field *et = find(ef, 1);  // elem_type
    if (!et || et->wt != 0 || et->v != 1 || et->end - et->beg != 1) continue;  // FP32, one byte
    model[et->beg] = 10;
    done.push_back(nm);
  }
  return done;
}

// PlanSpec::half_io, outputs: an FP32 output made by a cast from FP16 is replaced by that FP16
// tensor (same values); any other FP32 output is cast down (as its FP16 consumer would). Inputs
// must be FP16 by now (half_inputs_onnx).
void half_io(nvinfer1::INetworkDefinition &net, const std::vector<std::string> &names, const std::string &plan) {
  auto producer = [&](nvinfer1::ITensor *t) -> nvinfer1::ILayer * {
    for (int l = 0; l < net.getNbLayers(); ++l)
      for (int o = 0; o < net.getLayer(l)->getNbOutputs(); ++o)
        if (net.getLayer(l)->getOutput(o) == t) return net.getLayer(l);
    return nullptr;
  };
  for (const std::string &name : names) {
    nvinfer1::ITensor *in = nullptr, *out = nullptr;
    for (int i = 0; i < net.getNbInputs(); ++i)
      if (name == net.getInput(i)->getName()) in = net.getInput(i);
    for (int i = 0; i < net.getNbOutputs(); ++i)
      if (name == net.getOutput(i)->getName()) out = net.getOutput(i);
    if (in) {
      if (in->getType() != nvinfer1::DataType::kHALF)
        throw std::runtime_error(plan + ": input " + name + " is not only cast to FP16, cannot take it in FP16");
    } else if (out) {
      if (out->getType() == nvinfer1::DataType::kHALF) continue;
      nvinfer1::ILayer *p = producer(out);
      nvinfer1::ITensor *h = p && p->getType() == nvinfer1::LayerType::kCAST && p->getInput(0)->getType() == nvinfer1::DataType::kHALF
                                 ? p->getInput(0)
                                 : net.addCast(*out, nvinfer1::DataType::kHALF)->getOutput(0);
      net.unmarkOutput(*out);
      out->setName((name + "_fp32").c_str());
      h->setName(name.c_str());
      net.markOutput(*h);
    } else {
      throw std::runtime_error(plan + ": no input or output " + name);
    }
  }
}

std::vector<PlanSpec> make_specs() {
  std::vector<PlanSpec> s;
  for (const std::string &t : ocr_tiers()) {
    // PP-OCR det: batch 1 (text_det.cpp only runs one page or packed canvas at a time), dynamic up to
    // 1600 (--det-side, default 1600: a US Letter page rendered at 150 DPI is 1650 px tall).
    PlanSpec det{det_onnx(t), det_plan(t), ModelGroup::kOcr,
                 {{{"x", {1, 3, 32, 32}, {1, 3, 1600, 1248}, {1, 3, TextDet::kPlanMaxSide, TextDet::kPlanMaxSide}}}}};
    det.ocr_tier = t;
    det.drop_identity = true;
    s.push_back(det);
    // Column-budget rec (rec_batcher.h): logits output, one dynamic profile up to 32 x 4000. (Width
    // bands, one profile each, cut its memory from ~1 GiB to ~150 MiB for small, but cost 1-3% of
    // throughput even with the same batches, so one profile it is.)
    PlanSpec rec{rec_onnx(t), rec_logits_plan(t), ModelGroup::kOcr, {{{"x", {1, 3, 48, 48}, {32, 3, 48, 320}, {32, 3, 48, 4000}}}}};
    rec.ocr_tier = t;
    rec.ocr_rec = true;
    rec.drop_identity = true;
    rec.variant = "logits";
    rec.logits_output = true;
    s.push_back(rec);
    PlanSpec sp = rec;
    sp.plan = rec_small_print_plan(t);
    sp.small_print = true;
    sp.profiles = {{{"x", {1, 3, 48, 48}, {kSmallPrintBatch, 3, 48, 320}, {kSmallPrintBatch, 3, 48, kSmallPrintWidth}}}};
    s.push_back(sp);
    // Width-bucket rec (--rec bucket): softmax output, profile 0 dynamic, then one fixed profile per
    // graph shape below, in order.
    rec.plan = rec_probs_plan(t);
    rec.variant = "probs";
    rec.logits_output = false;
    rec.profiles = {{{"x", {1, 3, 48, 48}, {32, 3, 48, 320}, {32, 3, 48, 4000}}}};
    const int64_t graphs[][2] = {{8, 320}, {16, 320}, {24, 320}, {32, 320}, {8, 480}, {16, 480},
                                 {24, 480}, {32, 480}, {8, 800}, {16, 800}, {8, 1600}, {8, 4000}};
    for (const auto &g : graphs) rec.profiles.push_back({fixed("x", {g[0], 3, 48, g[1]})});
    s.push_back(rec);
  }
  // OCRia-nano rec (--rec-model nano): the shipped QDQ INT8 ONNX, one profile up to 32 x 1920 (the column budget
  // packs at most 8192 columns per batch, as for PP-OCR).
  {
    PlanSpec rec{kNanoRecOnnx, kNanoRecPlan, ModelGroup::kOcr,
                 {{{"x", {1, 1, 48, 128}, {16, 1, 48, 512}, {32, 1, 48, kNanoRecMaxW}}}}};
    rec.ocr_tier = kNanoRec;
    rec.ocr_rec = true;
    rec.variant = "logits";
    s.push_back(rec);
  }
  // D-FINE layout: batch 1 (fastest here, smallest arena), fixed 960 letterbox.
  //
  // Its ONNX keeps every backbone BatchNorm / learnable-affine op in FP32 between FP16 convs:
  // 120 casts, which also block conv+BN fusion. Built with the backbone wholly FP16: 12.0 -> 7.7
  // ms per page on the RTX 4050 (see the commit for the layout agreement and benchmarks).
  PlanSpec dfine{"dfine_960_fp16.onnx", "dfine_960_fp16bb.plan", ModelGroup::kLayout,
                 {{fixed("images", {1, 3, 960, 960})}}};
  dfine.fp16_scopes = {"/model/backbone/"};
  dfine.variant = "dfine";  // the layout engine (ModelNeeds::layout); not part of the plan key
  s.push_back(dfine);
  // PP-DocLayoutV4 (--layout-model v4): fetched and built only when chosen (ModelNeeds::layout).
  PlanSpec v4{kLayoutV4Onnx, kLayoutV4Plan, ModelGroup::kLayout, {{fixed("images", {1, 3, 800, 800})}}};
  v4.variant = "v4";
  s.push_back(v4);
  // PP-FormulaNet-S: FP32 encoder + prep, FP16 decoder step (see src/formula.cu), batch <= 8. The
  // step takes its self-attention KV at 64..1056 slots (the slots in use, see pad_length_axis).
  const int64_t B = 8;
  PlanSpec enc{"formula/encoder.onnx", "formula/encoder.plan", ModelGroup::kFormula,
               {{{"x", {1, 1, 384, 384}, {1, 1, 384, 384}, {B, 1, 384, 384}}}}, 3.0};
  enc.drop_identity = true;
  s.push_back(std::move(enc));
  // Cross- and self-attention KV and the logits cross the graph boundaries in FP16: the step casts
  // its FP32 inputs to FP16 first and its outputs come from FP16, so the values are the same, at
  // half the bytes per step and without the cast kernels (half_io).
  PlanSpec prep{"formula/prep.onnx", "formula/prep.plan", ModelGroup::kFormula,
                {{{"memory", {1, 144, 2048}, {B, 144, 2048}, {B, 144, 2048}}}}};
  prep.half_io = {"ck", "cv"};
  s.push_back(std::move(prep));
  auto kv = [](int64_t b, int64_t len = 1056) { return std::vector<int64_t>{2, b, 16, len, 24}; };
  auto ckv = [](int64_t b) { return std::vector<int64_t>{2, b, 16, 144, 24}; };
  PlanSpec step{"formula/step_batched_fp16.onnx", "formula/step_fp16.plan", ModelGroup::kFormula,
                {{{"tokens", {1, 3}, {B, 3}, {B, 3}},
                  fixed("pos", {1}),
                  {"kb", kv(1, 64), kv(B), kv(B)},
                  {"vb", kv(1, 64), kv(B), kv(B)},
                  {"ck", ckv(1), ckv(B), ckv(B)},
                  {"cv", ckv(1), ckv(B), ckv(B)}}},
                3.0};
  step.host_shapes = true;
  step.len_inputs = {"kb", "vb"};
  step.len_outputs = {"kb_out", "vb_out"};
  step.len_axis = 3;
  step.half_io = {"kb", "vb", "ck", "cv", "kb_out", "vb_out", "logits"};
  s.push_back(std::move(step));
  // The same step with a read-only self-attention cache (formula.h): kb / vb at their current length L (64..1056),
  // outputs logits and the new rows kn / vn [2, B, 16, 3, 24]. Its ONNX is derived from step_batched_fp16.onnx by
  // tools/formula/step_kvc.py. Optional: built when the models dir has it, used by FormulaRecognizer when built.
  PlanSpec kvc{"formula/step_kvc_fp16.onnx", "formula/step_kvc_fp16.plan", ModelGroup::kFormula,
               {{{"tokens", {1, 3}, {B, 3}, {B, 3}},
                 fixed("pos", {1}),
                 {"kb", kv(1, 64), kv(B, 256), kv(B)},
                 {"vb", kv(1, 64), kv(B, 256), kv(B)},
                 {"ck", ckv(1), ckv(B), ckv(B)},
                 {"cv", ckv(1), ckv(B), ckv(B)}}},
               3.0};
  kvc.half_io = {"kb", "vb", "ck", "cv", "kn", "vn", "logits"};
  kvc.optional = true;
  s.push_back(std::move(kvc));
  // LayoutNet, FP16 (autocast; attention masks -3e4 instead of -1e9 so they fit). Units 2..1500
  // (pages with more skip the model, as the reference does). OmniDocBench table pages, CPU
  // reference: TEDS FP32 0.511, FP16 0.511.
  auto units = [](int64_t n) { return std::vector<int64_t>{1, n}; };
  s.push_back({kTableOnnx, kTablePlan, ModelGroup::kTables,
               {{{"feats", {1, 2, 68}, {1, 256, 68}, {1, 1500, 68}},
                 {"mask", units(2), units(256), units(1500)},
                 {"pairf", {1, 2, 2, 2}, {1, 256, 256, 2}, {1, 1500, 1500, 2}},
                 fixed("image", {1, 1, 1024, 1024}),
                 {"boxes", {1, 2, 4}, {1, 256, 4}, {1, 1500, 4}},
                 fixed("valid", {1, 2})}},
               2.0});
  // OrderNet, FP16 (scored like FP32 on olmOCR-bench / OmniDocBench order), lines 2..2048 (longer
  // pages keep XY-cut).
  s.push_back({kOrderOnnx, kOrderPlan, ModelGroup::kOrder,
               {{{"feats", {1, 2, 16}, {1, 256, 16}, {1, 2048, 16}}, {"mask", {1, 2}, {1, 256}, {1, 2048}}}},
               2.0});
  // Page orientation (PP-LCNet_x1_0_doc_ori, FP32, fixed 1x3x224x224; orient.h). Optional: only
  // when doc_ori.onnx is in the models dir.
  PlanSpec ori{"doc_ori.onnx", "doc_ori.plan", ModelGroup::kOcr, {{fixed("x", {1, 3, 224, 224})}}, 1.0};
  ori.optional = true;
  s.push_back(std::move(ori));
  // Table-cell detector (table_cells.h): YOLOv8 cells, NHWC 1x640x640x3, FP16 with FP32 I/O.
  // Optional: only when table_cells_fp16.onnx is in the models dir.
  PlanSpec cells{kCellsOnnx, kCellsPlan, ModelGroup::kTables, {{fixed("inputs_0", {1, 640, 640, 3})}}, 1.0};
  cells.optional = true;
  s.push_back(std::move(cells));
  // Script router (script_router.h): Indra OCR 1.2's script classifier and recognizers, FP32, line ink maps
  // [B, 1, H, W] + widths [B]. Two profiles (engine_build.h router_batch): narrow lines in larger batches, wide
  // lines in small ones. H = 32, the base recognizer's window 96. Optional: only when the models dir has indra/.
  for (const auto &[name, h] : std::initializer_list<std::pair<const char *, int64_t>>{
           {"script", 32}, {"rec_base", 96}, {"rec_cjk", 32}, {"rec_rtl", 32}, {"rec_world", 32}}) {
    PlanSpec r{std::string("indra/") + name + ".onnx", std::string("indra_") + name + ".plan", ModelGroup::kOcr,
               {{{"x", {1, 1, h, 32}, {router_batch(name, false), 1, h, 256}, {router_batch(name, false), 1, h, kRouterNarrow}},
                 {"widths", {1}, {router_batch(name, false)}, {router_batch(name, false)}}},
                {{"x", {1, 1, h, 32}, {1, 1, h, 1024}, {router_batch(name, true), 1, h, kRouterWide}},
                 {"widths", {1}, {1}, {router_batch(name, true)}}}},
               1.0};
    r.optional = true;
    s.push_back(std::move(r));
  }
  return s;
}

}  // namespace

const std::vector<PlanSpec> &plan_specs() {
  static const std::vector<PlanSpec> specs = make_specs();
  return specs;
}

const std::vector<ModelAsset> &model_assets() {
  static const std::vector<ModelAsset> assets = {{"keys_tiny.txt", ModelGroup::kOcr, "tiny"},
                                                 {"keys_small.txt", ModelGroup::kOcr, "small"},
                                                 {"keys_small.txt", ModelGroup::kOcr, "medium"},
                                                 {kNanoRecCharset, ModelGroup::kOcr, kNanoRec},
                                                 {"formula/tokenizer.json", ModelGroup::kFormula},
                                                 {kRouterVocab, ModelGroup::kOcr, "", true}};
  return assets;
}

std::string trt_version() {
  const int v = getInferLibVersion();  // major * 10000 + minor * 100 + patch
  return std::to_string(v / 10000) + "." + std::to_string(v / 100 % 100) + "." + std::to_string(v % 100);
}

void build_plan(const PlanSpec &spec, const std::string &onnx_dir, const std::string &plan_dir) {
  const std::string onnx = onnx_dir + "/" + spec.onnx;
  if (!fs::exists(onnx)) throw std::runtime_error("missing ONNX model: " + onnx);
  BuildLogger logger;
  std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
  if (!builder) throw std::runtime_error("TensorRT: cannot create a builder");
  std::unique_ptr<nvinfer1::INetworkDefinition> net(builder->createNetworkV2(0));  // strongly typed (TRT 11)
  std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*net, logger));
  bool parsed = false;
  if (spec.half_io.empty()) {
    parsed = parser->parseFromFile(onnx.c_str(), static_cast<int>(nvinfer1::ILogger::Severity::kERROR));
  } else {  // FP16 inputs: declared so in the model bytes before parsing (half_inputs_onnx)
    std::ifstream f(onnx, std::ios::binary);
    std::string model((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    half_inputs_onnx(model, spec.half_io);
    parsed = parser->parse(model.data(), model.size(), onnx.c_str());
  }
  if (!parsed) {
    std::string err = "cannot parse " + onnx;
    for (int i = 0; i < parser->getNbErrors(); ++i) err += std::string("\n  ") + parser->getError(i)->desc();
    throw std::runtime_error(err);
  }
  if (spec.host_shapes) fold_shape_scatters(*net);
  if (spec.logits_output) {
    nvinfer1::ILayer *softmax = nullptr;
    for (int i = net->getNbLayers() - 1; i >= 0 && !softmax; --i)
      if (net->getLayer(i)->getType() == nvinfer1::LayerType::kSOFTMAX) softmax = net->getLayer(i);
    if (!softmax || net->getNbOutputs() != 1) throw std::runtime_error("no softmax output to strip in " + onnx);
    // The ONNX parser imports some Softmax nodes (older opsets) as flatten-to-2D -> Softmax ->
    // reshape back: then the logits to export are the input of that flatten, at the output's rank.
    nvinfer1::ITensor *logits = softmax->getInput(0);
    const int rank = net->getOutput(0)->getDimensions().nbDims;
    for (int i = 0; i < net->getNbLayers() && logits->getDimensions().nbDims != rank; ++i) {
      nvinfer1::ILayer *l = net->getLayer(i);
      if (l->getType() == nvinfer1::LayerType::kSHUFFLE && l->getOutput(0) == logits &&
          l->getInput(0)->getDimensions().nbDims == rank)
        logits = l->getInput(0);
    }
    if (logits->getDimensions().nbDims != rank) throw std::runtime_error("logits of " + onnx + " are not at the output's rank");
    net->unmarkOutput(*net->getOutput(0));
    if (logits->getType() != nvinfer1::DataType::kHALF)
      logits = net->addCast(*logits, nvinfer1::DataType::kHALF)->getOutput(0);
    net->markOutput(*logits);
    // FP16 whatever the ONNX's precision: hp's argmax (cuda_argmax_logits) reads FP16 and the
    // recogniser sizes its output buffer for it. An FP32 ONNX (Paddle's tiny / medium export)
    // would otherwise give FP32 logits: read as FP16 they decode to noise, and they overrun the
    // buffer (illegal memory access, intermittently).
  }
  std::vector<std::vector<uint16_t>> fp16_weights;  // referenced by the network until the build ends
  if (!spec.fp16_scopes.empty() && strip_casts(*net, spec.fp16_scopes, fp16_weights) == 0)
    throw std::runtime_error("no FP32 casts to strip in " + onnx);
  if (!spec.half_io.empty()) half_io(*net, spec.half_io, spec.plan);
  if (!spec.len_inputs.empty()) pad_length_axis(*net, spec.len_inputs, spec.len_outputs, spec.len_axis, spec.plan);
  if (spec.drop_identity) bypass_identities(*net);
  std::unique_ptr<nvinfer1::IBuilderConfig> cfg(builder->createBuilderConfig());
  // Tactic workspace: the spec's, but at most 60% of the free device memory, so a small GPU
  // (or one shared with a desktop) builds with fewer tactics instead of failing. On a 6 GB card
  // with nothing else running this changes nothing.
  size_t workspace = static_cast<size_t>(spec.workspace_gb * (1ull << 30));
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) workspace = std::min(workspace, free_b / 10 * 6);
  (void)cudaGetLastError();
  cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, workspace);
  // LayoutNet: the image canvas side comes from the model's own header (ONNX metadata "liteparse.tablenet",
  // cfg.img.side: 768 for v1.5.0; absent = 1024, v1.0.1).
  int tn_side = 1024;
  if (spec.onnx == kTableOnnx) {
    std::ifstream f(onnx, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const size_t key = bytes.rfind("liteparse.tablenet");
    const size_t at = key == std::string::npos ? key : bytes.find("\"side\":", key);
    if (at != std::string::npos && at - key < 8192) tn_side = std::atoi(bytes.c_str() + at + 7);
    if (tn_side != 1024 && tn_side != 768) throw std::runtime_error("LayoutNet: unexpected image side in " + onnx);
  }
  for (const Profile &p : spec.profiles) {
    nvinfer1::IOptimizationProfile *prof = builder->createOptimizationProfile();
    for (InputRange in : p) {
      if (spec.onnx == kTableOnnx && in.name == "image") in.min = in.opt = in.max = {1, 1, tn_side, tn_side};
      using S = nvinfer1::OptProfileSelector;
      if (!prof->setDimensions(in.name.c_str(), S::kMIN, to_dims(in.min)) ||
          !prof->setDimensions(in.name.c_str(), S::kOPT, to_dims(in.opt)) ||
          !prof->setDimensions(in.name.c_str(), S::kMAX, to_dims(in.max)))
        throw std::runtime_error("bad profile for input " + in.name + " of " + spec.onnx);
    }
    cfg->addOptimizationProfile(prof);
  }
  std::unique_ptr<nvinfer1::IHostMemory> blob(builder->buildSerializedNetwork(*net, *cfg));
  if (!blob) throw std::runtime_error("TensorRT build failed: " + spec.onnx);

  const fs::path out = fs::path(plan_dir) / spec.plan;
  fs::create_directories(out.parent_path());
  const fs::path tmp = out.string() + ".tmp" + std::to_string(::getpid());
  {
    std::ofstream f(tmp, std::ios::binary);
    f.write(static_cast<const char *>(blob->data()), static_cast<std::streamsize>(blob->size()));
    if (!f) throw std::runtime_error("cannot write " + tmp.string());
  }
  fs::rename(tmp, out);
}

}  // namespace hp
