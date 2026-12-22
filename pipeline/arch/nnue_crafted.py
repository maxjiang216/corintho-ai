"""Crafted, symmetry-invariant features (cpp/crafted_features.cpp; worklog
entry 34), cached per data set in runs/nnue-analysis/crafted_<name>.npz.

    python arch/nnue_crafted.py      # build the caches and check invariance
    python arch/nnue_crafted.py export TAG OUT.bin   # for cpp/crafted_eval.h
"""
import ctypes
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.dirname(HERE)
ROOT = os.path.dirname(PIPE)
sys.path.insert(0, HERE)
from features import symmetries  # noqa: E402

OUT = os.path.join(PIPE, "runs", "nnue-analysis")
KA, KB = 113, 51
CLASS_NAMES = None  # filled by shape_classes()


def engine_shapes():
    """kLineShapes cells, in the engine's order"""
    text = open(os.path.join(ROOT, "corintho_ai/cpp/include/util.h")).read()
    body = re.search(
        r"kLineShapes\[kNumLineShapes\] = \{(.*?)\n\};", text, re.S
    ).group(1)
    shapes = []
    for cells, count in re.findall(r"\{\{([^}]*)\},\s*(\d+),", body):
        v = [int(x) for x in cells.split(",")]
        shapes.append(v[: int(count)])
    assert len(shapes) == 34, len(shapes)
    return shapes


def shape_classes():
    """symmetry class (0-6) of each engine shape, and a name per class"""
    space = symmetries()[2]
    shapes = engine_shapes()
    key = {frozenset(s): j for j, s in enumerate(shapes)}
    cls = [-1] * 34
    names = []
    for j, s in enumerate(shapes):
        if cls[j] >= 0:
            continue
        for k in range(8):
            cls[key[frozenset(int(space[k][q]) for q in s)]] = len(names)
        r = {q // 4 for q in s}
        c = {q % 4 for q in s}
        if len(r) == 1 or len(c) == 1:
            line = r if len(c) > 1 else c
            edge = (min(line) in (0, 3)) if len(line) == 1 else None
            fixed = list(r)[0] if len(r) == 1 else list(c)[0]
            names.append(
                f"orth{len(s)} " f"{'edge' if fixed in (0, 3) else 'middle'}"
            )
        elif len(s) == 4:
            names.append("diag4")
        else:
            names.append(
                "diag3 main" if {0, 3, 12, 15} & set(s) else "diag3 short"
            )
    return np.array(cls, np.int8), names


def feature_names():
    _, cn = shape_classes()
    t = ("base", "column", "capital")
    a = []
    for p in ("S", "O"):
        a += [f"A {p} near-place {c} {x}" for c in cn for x in t]
        a += [f"A {p} near-move {c} {x}" for c in cn for x in t]
        a += [f"A {p} double {x}" for x in t]
    a += [f"A standing {c} {x}" for c in cn for x in t]
    a += ["A standing unfrozen cells", "A standing coverable cells"]
    b = []
    for p in ("S", "O"):
        b += [f"B {p} making {c} {x}" for c in cn for x in t]
        b += [
            f"B {p} wins now",
            f"B {p} one reply",
            f"B {p} double",
            f"B {p} min replies",
        ]
    b += ["B standing breakers"]
    assert len(a) == KA and len(b) == KB
    return a, b


def crafted(x8):
    lib = ctypes.CDLL(os.path.join(PIPE, "build", "libcorintho_crafted.so"))
    x8 = np.ascontiguousarray(x8, np.uint8)
    cls, _ = shape_classes()
    a = np.zeros((len(x8), KA), np.float32)
    b = np.zeros((len(x8), KB), np.float32)
    lib.corintho_crafted(
        x8.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int64(len(x8)),
        np.ascontiguousarray(cls).ctypes.data_as(ctypes.c_void_p),
        a.ctypes.data_as(ctypes.c_void_p),
        b.ctypes.data_as(ctypes.c_void_p),
    )
    return a, b


def cached(name, x8):
    path = f"{OUT}/crafted_{name}.npz"
    if os.path.exists(path):
        z = np.load(path)
        if len(z["a"]) == len(x8):
            return z["a"], z["b"]
    a, b = crafted(x8)
    np.savez(path, a=a, b=b)
    return a, b


def main():
    from nnue_analysis import load_data
    from nnue_feature_train import load_window

    cls, names = shape_classes()
    print("classes:", dict(enumerate(names)), "sizes", np.bincount(cls))
    # invariance: features of the 8 symmetric copies must be equal
    d = load_data(f"{OUT}/heldout_g44.npy", 20000, seed=3)
    sym = symmetries()[0]
    a0, b0 = crafted(d["x8"])
    for k in range(1, 8):
        a, b = crafted(d["x8"][:, sym[k]])
        assert np.array_equal(a, a0) and np.array_equal(b, b0), k
    print("invariant under all 8 symmetries (20k positions)")
    an, bn = feature_names()
    for nm, v in list(zip(an, a0.T)) + list(zip(bn, b0.T)):
        if v.std() > 0 and ("double" in nm or "wins" in nm or "short" in nm):
            print(
                f"  {nm:40s} mean {v.mean():.3f} nonzero {np.mean(v > 0):.1%}"
            )
    x8, _ = load_window()
    cached("window41_44", x8)
    for g in (43, 44):
        dd = load_data(f"{OUT}/heldout_g{g}.npy")
        cached(f"heldout_g{g}_p20", dd["x8"][dd["P"] >= 20])
    print("cached")


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


def export(tag, out):
    """A nnue_feature_train model (crafted / no-board variants) as
    cpp/crafted_eval.h's file: int32 n_in, hidden, use_a, use_b, no_board;
    float32 scale[n_crafted], W1 [h][n_in], b1, W2 [32][h], b2, W3 [32], b3"""
    import json

    import torch
    from nnue_feature_train import crafted_select, load_window

    rec = None
    for line in open(f"{OUT}/train.jsonl"):
        r = json.loads(line)
        if r["tag"] == tag:
            rec = r
    assert rec and not rec["extra"] and not rec["lines"], rec
    assert not rec.get("res_table"), "reserve table not supported"
    mode = rec.get("crafted", "")
    sd = torch.load(f"{OUT}/model_{tag}.pt", map_location="cpu")["model"]
    w = {k: v.float().numpy() for k, v in sd.items()}
    scale = np.zeros(0, np.float32)
    if mode:
        from nnue_feature_train import crafted_scale

        scale = crafted_scale(mode)
    h, n_in = w["l1.weight"].shape
    assert n_in == 70 + len(scale)
    hdr = np.array(
        [n_in, h, "A" in mode, "B" in mode, bool(rec.get("no_board"))],
        np.int32,
    )
    with open(out, "wb") as f:
        hdr.tofile(f)
        for x in (
            scale,
            w["l1.weight"],
            w["l1.bias"],
            w["l2.weight"],
            w["l2.bias"],
            w["l3.weight"][0],
            w["l3.bias"],
        ):
            np.ascontiguousarray(x, np.float32).tofile(f)
    print(
        f"{out}: {tag}, n_in {n_in}, hidden {h}, crafted '{mode}', "
        f"no_board {bool(rec.get('no_board'))}"
    )


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "export":
    export(sys.argv[2], sys.argv[3])
