"""LayoutNet v1.5.0 (OCRia-nano-1 1.5.0 tablenet.onnx) -> hp's tablenet15_fp16.onnx, as README.md did for v1.0.1:
the two mask constants -1e9 -> -3e4, the `order` / `x` outputs pruned (hp reads node / pair / cls only; `x` feeds
liteparse's axial span head, which hp does not port: +0.4 ParseBench tables, 0 elsewhere), ModelOpt autocast FP16
with FP32 I/O, and the ONNX metadata (`liteparse.tablenet`, whose cfg.img.side = 768 engine_build reads) kept.

  python -I tablenet15_prep.py SRC_FP32_ONNX DUMP_DIR OUT_DIR    [CAL_DUMP=<subset dir>]

DUMP_DIR: liteparse's own LayoutNet inputs per page (feats / pairf / image / boxes / valid as raw f32 + .json
{n, fd, side}), dumped from its ONNX forward pass. Made from 40 pages (24 olmOCR-bench, 16 OmniDocBench); the
calibration used 12 of them with <= 120 units (CAL_DUMP), as 40 batches up to N = 258 ran out of host memory.
Writes tablenet15_fp32.onnx (the pruned FP32 reference) and tablenet_fp16.onnx. FP16 vs FP32 checked in hp
(TensorRT): ParseBench tables 75.0 / 75.0, OmniDocBench TEDS 57.4 / 57.3.
"""
import glob, json, os, subprocess, sys
import numpy as np, onnx
from onnx import numpy_helper

src, dump, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
m = onnx.load(src)
meta = {p.key: p.value for p in m.metadata_props}
assert "liteparse.tablenet" in meta and '"side":768' in meta["liteparse.tablenet"].replace(" ", ""), meta.keys()

# 1. masks
n_fixed = 0
for node in m.graph.node:
    if node.op_type != "Constant" or not node.attribute or node.attribute[0].type != onnx.AttributeProto.TENSOR:
        continue
    v = numpy_helper.to_array(node.attribute[0].t)
    if v.dtype == np.float32 and v.size == 1 and float(v.ravel()[0]) == -1e9:
        node.attribute[0].t.CopyFrom(numpy_helper.from_array(np.array(-3e4, np.float32).reshape(v.shape), node.attribute[0].t.name))
        n_fixed += 1
assert n_fixed == 2, n_fixed
fixed = f"{out}/tablenet15_fixmask.onnx"
onnx.save(m, fixed)

# 2. prune order / x
pruned = f"{out}/tablenet15_fp32.onnx"
onnx.utils.extract_model(fixed, pruned, ["feats", "mask", "pairf", "image", "boxes", "valid"], ["node", "pair", "cls"])
p = onnx.load(pruned)
del p.metadata_props[:]
for k, v in meta.items():
    p.metadata_props.add(key=k, value=v)
onnx.save(p, pruned)
print("outputs", [o.name for o in p.graph.output])


# 3. calibration batches
def load(js):
    d = json.load(open(js)); b = js[:-5]; n, fd, side = d["n"], d["fd"], d["side"]
    r = lambda ext: np.fromfile(f"{b}.{ext}", "<f4")
    return dict(feats=r("feats").reshape(1, n, fd), mask=np.ones((1, n), bool), pairf=r("pairf").reshape(1, n, n, 2),
                image=r("image").reshape(1, 1, side, side), boxes=r("boxes").reshape(1, n, 4), valid=r("valid").reshape(1, 2))


cal = f"{out}/calib"; os.makedirs(cal, exist_ok=True)
pages = sorted(glob.glob(f"{dump}/*.json"))
cal_pages = sorted(glob.glob(os.environ.get("CAL_DUMP", dump) + "/*.json"))
for i, js in enumerate(cal_pages):
    np.savez(f"{cal}/b{i:03d}.npz", **load(js))
print("calib batches", len(cal_pages))

# 4. autocast FP16
fp16 = f"{out}/tablenet_fp16.onnx"
subprocess.run([sys.executable, "-m", "modelopt.onnx.autocast", "--onnx_path", pruned, "--output_path", fp16, "-t", "fp16",
                "--calibration_data", cal, "--keep_io_types", "--providers", "cuda"], check=True)
q = onnx.load(fp16)
if "liteparse.tablenet" not in {x.key for x in q.metadata_props}:
    for k, v in meta.items():
        q.metadata_props.add(key=k, value=v)
    onnx.save(q, fp16)
    print("metadata re-added")

