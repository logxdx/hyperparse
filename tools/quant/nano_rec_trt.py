"""OCRia-nano-1's rec_*.onnx (QDQ INT8 from ONNX Runtime's quantizer, the only form published) -> the same INT8 model
in the form TensorRT runs (explicit quantization), as nano/rec_latin.onnx in hyperparse-models.

1. Biases: ONNX Runtime stores them int32 behind a DequantizeLinear (TensorRT dequantizes 8-bit inputs only), and
   BatchNormalization's scale / bias as int8 (TensorRT has quantized weights on Conv / MatMul only): folded into
   FP32 initializers, exact.
2. Activations: asymmetric uint8 per tensor -> symmetric int8 (TensorRT's GPU INT8) over the same calibrated
   interval: scale = max(|lo|, |hi|) / 127. A zero-point-0 range was also the Relu the quantizer removed after a Conv
   or Add, so a Relu goes back in front of its QuantizeLinear (exact: 127 * new scale is the old top).
Weights stay as published (int8, per channel). IDL line test (701 pages, hp's lines, ONNX Runtime): word F1 0.9328
vs 0.9346 for the published file; TensorRT 11.5 INT8 agrees with ONNX Runtime on 99.1% of CTC steps.

  python -I nano_rec_trt.py SRC.onnx OUT.onnx [--float-ops Conv,MatMul,...]   (debugging: keep some inputs float)
"""
import sys
import numpy as np, onnx
from onnx import numpy_helper

src, out = sys.argv[1:3]
m = onnx.load(src)
g = m.graph
init = {t.name: t for t in g.initializer}
consts = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in g.node
          if n.op_type == 'Constant' and n.attribute and n.attribute[0].type == onnx.AttributeProto.TENSOR}


def val(name):
    return numpy_helper.to_array(init[name]) if name in init else consts.get(name)


consumers = {}
for n in g.node:
    for i in n.input:
        consumers.setdefault(i, []).append(n.op_type)
folded, keep = [], []
for n in g.node:
    x = val(n.input[0]) if n.op_type == 'DequantizeLinear' else None
    # Folded: int32 biases, and quantized parameters of layers TensorRT has no INT8 weights for (BatchNormalization's
    # scale and bias): TensorRT takes quantized weights on Conv / MatMul only.
    if x is None or (x.dtype != np.int32 and
                     all(t in ('Conv', 'ConvTranspose', 'MatMul', 'Gemm') for t in consumers.get(n.output[0], []))):
        keep.append(n)
        continue
    s = val(n.input[1]).astype(np.float32)
    zp = val(n.input[2]).astype(np.float32) if len(n.input) > 2 and n.input[2] else np.zeros_like(s)
    if s.ndim == 1 and s.size > 1:  # per-channel along `axis` (biases are 1-D)
        axis = next((a.i for a in n.attribute if a.name == 'axis'), 0)
        shp = [1] * x.ndim; shp[axis] = -1
        s, zp = s.reshape(shp), zp.reshape(shp)
    folded.append(numpy_helper.from_array(((x.astype(np.float32) - zp) * s).astype(np.float32), n.output[0]))
del g.node[:]
g.node.extend(keep)
g.initializer.extend(folded)

# Activations: ONNX Runtime quantized them asymmetric uint8 (per tensor); TensorRT's GPU INT8 is symmetric int8.
# Each QuantizeLinear and its DequantizeLinears get the symmetric int8 range covering the same calibrated interval:
# scale = max(|lo|, |hi|) / 127, zero point 0 (lo, hi = (0 - zp) * s, (255 - zp) * s). Values keep their range;
# resolution halves on ranges that were one-sided.
n_sym = 0
for q in [n for n in g.node if n.op_type == 'QuantizeLinear']:
    zp = val(q.input[2]) if len(q.input) > 2 and q.input[2] else None
    if zp is None or zp.dtype != np.uint8:
        continue
    s = float(val(q.input[1]))
    lo, hi = (0.0 - float(zp)) * s, (255.0 - float(zp)) * s
    s_new = max(abs(lo), abs(hi)) / 127.0
    sn, zn = q.output[0] + '_sym_scale', q.output[0] + '_sym_zp'
    g.initializer.extend([numpy_helper.from_array(np.array(s_new, np.float32), sn),
                          numpy_helper.from_array(np.array(0, np.int8), zn)])
    if int(zp) == 0:
        # A zero-point-0 uint8 range clamps at 0: ONNX Runtime's quantizer removed the Relu after these Convs / Adds
        # (it is the range's floor). Made explicit again; the top (255 s = 127 s_new) is the int8 saturation, so the
        # result is exact. (A Clip here instead breaks TensorRT 11.5's INT8 fusion: all-blank output.)
        rl = q.output[0] + '_relu'
        g.node.insert(list(g.node).index(q), onnx.helper.make_node('Relu', [q.input[0]], [rl], name=q.name + '_relu'))
        q.input[0] = rl
    q.input[1], q.input[2] = sn, zn
    for d in g.node:
        if d.op_type == 'DequantizeLinear' and d.input[0] == q.output[0]:
            d.input[1], d.input[2] = sn, zn
    n_sym += 1
print(f'{n_sym} activation QuantizeLinear made symmetric int8')

# --float-ops A,B: activations feeding only these op types stay float (their DequantizeLinear reads the clamped
# value directly; the QuantizeLinear goes when nothing else reads it).
float_ops = set(sys.argv[sys.argv.index('--float-ops') + 1].split(',')) if '--float-ops' in sys.argv else set()
if float_ops:
    dq_src = {n.output[0]: n.input[0] for n in g.node if n.op_type == 'DequantizeLinear'}

    def op_kind(n):  # Conv with a 3-D weight (1-D convolution) is 'Conv1d'
        if n.op_type == 'Conv':
            w = val(dq_src.get(n.input[1], n.input[1]))
            if w is not None and w.ndim == 3:
                return 'Conv1d'
        return n.op_type

    cons = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(op_kind(n))
    qof = {n.output[0]: n for n in g.node if n.op_type == 'QuantizeLinear'}
    n_float = 0
    for d in g.node:
        if d.op_type == 'DequantizeLinear' and d.input[0] in qof and cons.get(d.output[0]) and \
                all(t in float_ops for t in cons[d.output[0]]):
            src_t = qof[d.input[0]].input[0]
            del d.input[:]
            d.input.append(src_t)
            del d.attribute[:]
            d.op_type = 'Identity'
            n_float += 1
    read = {i for n in g.node for i in n.input}
    nodes = [n for n in g.node if not (n.op_type == 'QuantizeLinear' and n.output[0] not in read)]
    del g.node[:]
    g.node.extend(nodes)
    print(f'{n_float} activations kept float (feeding {sorted(float_ops)})')
used = {t for n in g.node for t in n.input}
kept = [t for t in g.initializer if t.name in used]
del g.initializer[:]
g.initializer.extend(kept)
nodes = [n for n in g.node if not (n.op_type == 'Constant' and n.output[0] not in used)]
del g.node[:]
g.node.extend(nodes)
onnx.checker.check_model(m)
onnx.save(m, out)
left = sum(n.op_type == 'DequantizeLinear' for n in g.node)
print(f'{len(folded)} bias / BatchNormalization DequantizeLinear folded; {left} DequantizeLinear left (INT8)')
