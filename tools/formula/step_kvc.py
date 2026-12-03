"""PP-FormulaNet-S decode step without the per-step full KV copy (graph surgery on the models repo's
formula/step_batched_fp16.onnx).

  python -I tools/formula/step_kvc.py <snapshot>/formula/step_batched_fp16.onnx <out>/formula/step_kvc_fp16.onnx [mode]
  (onnx 1.23.2, numpy; from the models repo's 94ad726 file, sha256 197c8fb3..., the default mode writes sha256
  483ea349d576b82a...)

The original step scatters the 3 new tokens' K/V into the self-attention cache inputs kb / vb [2, B, 16, 1056, 24]
(ScatterElements), attends over the whole scattered cache (positions >= pos + 3 masked with -65504 before an FP32
softmax) and outputs the scattered caches as kb_out / vb_out: every step materialises, copies and transposes the
whole cache, padded to 1056 slots. The new graph, per decoder layer:
  - takes the cache read-only, at its current length L (kb / vb [2, B, 16, L, 24], rows < pos written; L dynamic, so
    the build needs no padding to 1056);
  - scores over concat(Kc, kn) [B, 16, L + 3, 24] (the cache, then the 3 new rows), masked at cache positions >= pos
    (the new rows' slots, not written yet) and not at the new rows (the original lets all 3 queries see all 3);
    the same set of unmasked logits as the original's, the masked ones exactly 0 after the FP32 softmax either way;
  - out = p . concat(Vc, vn): one GEMM, rounded to FP16 once as before (masked rows weigh exactly 0).
Outputs kn / vn [2, B, 16, 3, 24] (the new rows of both layers); the caller writes them into its cache at pos.
Everything else (embeddings, cross-attention, FFN, logits) is untouched.
Modes (third argument): kvcat (default, the above); vcat (two score GEMMs - cache, new rows - and concatenated scores,
no K copy); split (also two value GEMMs summed in FP16: three roundings, rejected). Every mode flips near-tie tokens on
a few formulas compared with the original graph (perf-audit/FORMULA.md)."""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

src, dst = sys.argv[1], sys.argv[2]
MODE = sys.argv[3] if len(sys.argv) > 3 else "kvcat"
assert MODE in ("vcat", "kvcat", "split"), MODE
m = onnx.load(src)
g = m.graph

LAYERS = [  # q, cache K, cache V, new K, new V, attention output (value-weighted sum, [B, 16, 3, 24])
    ("/Mul_2_output_0", "/Gather_9_output_0", "/Gather_10_output_0", "/Transpose_1_output_0", "/Transpose_2_output_0",
     "/MatMul_4_output_0"),
    ("/Mul_8_output_0", "/Gather_25_output_0", "/Gather_26_output_0", "/Transpose_9_output_0", "/Transpose_10_output_0",
     "/MatMul_16_output_0"),
]
producers = {o: n for n in g.node for o in n.output}
for row in LAYERS:
    for t in row:
        assert t in producers, t

# The key-position constant [1, 1, 1, 1056] the original mask compares with pos + 3.
ge = next(n for n in g.node if n.op_type == "GreaterOrEqual")
arange_name = ge.input[0]
consts = {n.output[0]: n for n in g.node if n.op_type == "Constant"}
ar = numpy_helper.to_array(consts[arange_name].attribute[0].t)
assert ar.shape == (1, 1, 1, 1056) and (ar.flatten() == np.arange(1056)).all(), "unexpected position constant"

new_nodes, inits = [], []


def c(name, arr):
    inits.append(numpy_helper.from_array(np.asarray(arr), name))
    return name


def node(op, ins, outs, **kw):
    new_nodes.append(helper.make_node(op, ins, outs, name="kvc/" + outs[0], **kw))
    return outs[0]


c("kvc_i0", np.array([0], np.int64))
c("kvc_i2", np.array([2], np.int64))
c("kvc_i3", np.array([3], np.int64))
c("kvc_axis_last", np.array([3], np.int64))
c("kvc_neg", np.array(-65504.0, np.float32))
c("kvc_big", np.array([1 << 30], np.int64))
# Cache length L from layer 0's cache [B, 16, L, 24]; the mask for positions >= pos over 0..L-1.
L = node("Shape", [LAYERS[0][1]], ["kvc_shape"])
Lv = node("Gather", [L, "kvc_i2"], ["kvc_L"], axis=0)
arL = node("Slice", [arange_name, "kvc_i0", Lv, "kvc_axis_last"], ["kvc_pos_L"])
ge2 = node("GreaterOrEqual", [arL, "pos"], ["kvc_ge"])
gef = node("Cast", [ge2], ["kvc_ge_f"], to=TensorProto.FLOAT)
maskc = node("Mul", [gef, "kvc_neg"], ["kvc_mask"])
# kvcat: the mask over [cache, new rows] (the new rows unmasked).
c("kvc_zero3", np.zeros((1, 1, 1, 3), np.float32))
maskfull = node("Concat", [maskc, "kvc_zero3"], ["kvc_mask_full"], axis=-1)

for li, (q, Kc, Vc, kn, vn, out) in enumerate(LAYERS):
    p = f"kvc_l{li}_"
    if MODE == "kvcat":  # one score GEMM over concat(Kc, kn), as the original's single GEMM over the scattered cache
        kfull = node("Concat", [Kc, kn], [p + "kfull"], axis=2)
        kt = node("Transpose", [kfull], [p + "kT"], perm=[0, 1, 3, 2])
        sa = node("MatMul", [q, kt], [p + "sa"])
        sa32 = node("Cast", [sa], [p + "sa32"], to=TensorProto.FLOAT)
        s = node("Add", [sa32, maskfull], [p + "s"])
    else:
        kt = node("Transpose", [Kc], [p + "kcT"], perm=[0, 1, 3, 2])
        sc = node("MatMul", [q, kt], [p + "sc"])
        sc32 = node("Cast", [sc], [p + "sc32"], to=TensorProto.FLOAT)
        scm = node("Add", [sc32, maskc], [p + "scm"])
        knt = node("Transpose", [kn], [p + "knT"], perm=[0, 1, 3, 2])
        sn = node("MatMul", [q, knt], [p + "sn"])
        sn32 = node("Cast", [sn], [p + "sn32"], to=TensorProto.FLOAT)
        s = node("Concat", [scm, sn32], [p + "s"], axis=-1)
    pr = node("Softmax", [s], [p + "p"], axis=-1)
    pr16 = node("Cast", [pr], [p + "p16"], to=TensorProto.FLOAT16)
    # The attention output keeps its name: its consumers (head merge, out projection) are unchanged.
    if MODE == "split":  # rejected: two GEMMs summed in FP16 round each output three times (19 of 96 NACA formulas changed)
        pc = node("Slice", [pr16, "kvc_i0", Lv, "kvc_axis_last"], [p + "pc"])
        pn = node("Slice", [pr16, Lv, "kvc_big", "kvc_axis_last"], [p + "pn"])
        oc = node("MatMul", [pc, Vc], [p + "oc"])
        on = node("MatMul", [pn, vn], [p + "on"])
        node("Add", [oc, on], [out])
    else:
        # One GEMM over [cache rows, new rows]: each output is rounded to FP16 once, as in the original, and the
        # masked cache rows weigh exactly 0, so the non-zero terms are the original's in its order (rows < pos, then
        # the new rows). The concat copies V at the cache's current length; K needs no copy (two score GEMMs).
        vfull = node("Concat", [Vc, vn], [p + "vfull"], axis=2)
        node("MatMul", [pr16, vfull], [out])

# New-row outputs for both layers, FP32 at the graph boundary as the original's outputs (half_io makes them FP16).
for name, idx in (("kn", 3), ("vn", 4)):
    us = [node("Unsqueeze", [LAYERS[li][idx], "kvc_i0"], [f"kvc_{name}{li}_u"]) for li in range(2)]
    cat = node("Concat", us, [name + "_pre_cast"], axis=0)
    node("Cast", [cat], [name], to=TensorProto.FLOAT)

# Drop the old producers of the attention outputs, add the new nodes, and rewire the graph outputs.
old_out = {row[5] for row in LAYERS}
nodes = [n for n in g.node if not (set(n.output) & old_out)] + new_nodes
outs = [o for o in g.output if o.name not in ("kb_out", "vb_out")]
for name in ("kn", "vn"):
    outs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, [2, "B", 16, 3, 24]))
# Dead-node elimination from the outputs.
need = {o.name for o in outs}
prod = {o: n for n in nodes for o in n.output}
keep, stack = set(), list(need)
while stack:
    t = stack.pop()
    n = prod.get(t)
    if n is None or id(n) in keep:
        continue
    keep.add(id(n))
    stack.extend(x for x in n.input if x)
nodes = [n for n in nodes if id(n) in keep]
# Topological order (new nodes were appended after their consumers' old position).
order, done, avail = [], set(), {i.name for i in g.input} | {i.name for i in g.initializer} | {i.name for i in inits}
pending = list(nodes)
while pending:
    progress = False
    rest = []
    for n in pending:
        if all((not x) or x in avail for x in n.input):
            order.append(n)
            avail.update(n.output)
            progress = True
        else:
            rest.append(n)
    if not progress:
        raise SystemExit("cycle or missing input: " + ", ".join(x for n in rest for x in n.input if x and x not in avail)[:400])
    pending = rest

del g.node[:]
g.node.extend(order)
g.initializer.extend(inits)
del g.output[:]
g.output.extend(outs)
for inp in g.input:  # the caches at their current length
    if inp.name in ("kb", "vb"):
        inp.type.tensor_type.shape.dim[3].ClearField("dim_value")
        inp.type.tensor_type.shape.dim[3].dim_param = "L"
used = {x for n in g.node for x in n.input}
inits_keep = [i for i in g.initializer if i.name in used]
del g.initializer[:]
g.initializer.extend(inits_keep)
del g.value_info[:]
onnx.checker.check_model(m)
onnx.save(m, dst)
ops = {}
for n in g.node:
    ops[n.op_type] = ops.get(n.op_type, 0) + 1
print(f"wrote {dst}: {len(g.node)} nodes ({', '.join(f'{k}:{v}' for k, v in sorted(ops.items()))})")
