"""Build the ONNX file shipped with underwater-lite from the EURS Track 2 leaderboard file.

Source: onnx/submitted_model.onnx in https://github.com/seantangth/EURS-MaCVi2027-APC_TDC-track2
(SHA-256 dfb217bc31ea9e4e7d9b9480bb0364569e1042253ba1b8e454c34b6d053003e5).

Only graph edits, no retraining. Every learned weight is kept as it is except one bias:

1. Segmentation logit offsets removed. The leaderboard file had +0.5 (fish) and +1.5 (elasmobranch) folded into the
   bias of the last segmentation conv. They were kept after comparing leaderboard scores, so they are subtracted here.
   The package can add them back after the model (``class_bias``); because bilinear resizing keeps constants, that gives
   the same logits as the leaderboard file.
2. Portrait override removed. The leaderboard file raised the sharpening gain to a fixed 3 when the (stretched) input
   looked like a portrait photo, to suit how the challenge scored portrait images. The gain now always comes from the
   predicted water type (0.25 to 3), as for every landscape image in the challenge.
3. Extra outputs. ``restored_base`` (restoration before the detail boost), ``detail`` (the luminance boost, one channel, added to all three colour channels)
   and ``water_type_probs`` (the 10-way water-type distribution the restoration branch predicts). ``restored_image``
   equals clip(restored_base + detail, 0, 1), so the package can scale the boost or switch it off.

Usage: python tools/make_onnx.py submitted_model.onnx src/underwater_lite/weights/underwater_lite.onnx
"""
import hashlib
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

SOURCE_SHA256 = "dfb217bc31ea9e4e7d9b9480bb0364569e1042253ba1b8e454c34b6d053003e5"
CLASSES = ["background", "coral", "fish", "elasmobranch", "other"]
LEADERBOARD_OFFSETS = {"fish": 0.5, "elasmobranch": 1.5}


def _prune(g):
    """Drop nodes and initializers that no graph output depends on."""
    prod = {o: n for n in g.node for o in n.output}
    need, stack = set(), [o.name for o in g.output]
    while stack:
        t = stack.pop()
        if t in need:
            continue
        need.add(t)
        if t in prod:
            stack.extend(i for i in prod[t].input if i)
    keep = [n for n in g.node if any(o in need for o in n.output)]
    removed = len(g.node) - len(keep)
    del g.node[:]
    g.node.extend(keep)
    inits = [t for t in g.initializer if t.name in need]
    del g.initializer[:]
    g.initializer.extend(inits)
    return removed


def main(src, dst):
    data = open(src, "rb").read()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise SystemExit("source ONNX is not the EURS Track 2 leaderboard file")
    m = onnx.load_from_string(data)
    g = m.graph
    nodes = {n.name: n for n in g.node}

    # 1. segmentation logit offsets
    bias = next(t for t in g.initializer if t.name == "head_seg.3.bias")
    users = [n for n in g.node if "head_seg.3.bias" in n.input]
    assert len(users) == 1 and users[0].op_type == "Conv"
    b = numpy_helper.to_array(bias).copy()
    for name, v in LEADERBOARD_OFFSETS.items():
        b[CLASSES.index(name)] -= np.float32(v)
    bias.CopyFrom(numpy_helper.from_array(b, bias.name))

    # 2. portrait override: k = (1 - s) * k_water + s * 3  ->  k = k_water
    mul = nodes["node_mul_85"]                      # k * high-pass
    assert mul.op_type == "Mul" and list(mul.input) == ["add_86", "sub_5"]
    assert nodes["node_add_86"].input[:] == ["mul_83", "mul_84"]
    assert nodes["node_mul_83"].input[:] == ["sub_9", "view_3"]
    mul.input[0] = "view_3"

    # 3. extra outputs
    out = nodes["node_clamp_21"]
    assert out.op_type == "Clip" and out.output[0] == "restored_image"
    assert nodes["node_add_87"].input[:] == ["clamp_20", "mul_85"]
    assert nodes["node_matmul_1"].input[:] == ["softmax_3", "t"]
    for tensor, name, shape in [("clamp_20", "restored_base", [1, 3, 768, 1024]),
                                ("mul_85", "detail", [1, 1, 768, 1024]),
                                ("softmax_3", "water_type_probs", [1, 10])]:
        g.node.append(helper.make_node("Identity", [tensor], [name], name=f"expose_{name}"))
        g.output.append(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape))

    removed = _prune(g)
    m.doc_string = ("underwater-lite: EURS (MaCVi WACV 2027) Track 2 model by team APC_TDC, with the leaderboard-only "
                    "logit offsets and portrait override removed. Weights: DINOv3 License, non-commercial research use; "
                    "see WEIGHTS_LICENSE.md.")
    onnx.checker.check_model(m, full_check=True)
    onnx.save_model(m, dst)
    params = sum(int(np.prod(t.dims)) for t in g.initializer)
    print(f"removed {removed} nodes, {params} parameters, wrote {dst}")
    print("sha256", hashlib.sha256(open(dst, "rb").read()).hexdigest())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
