"""Evaluators on the search's leaves (cpp/ab_leaves.cpp; worklog entry 34).

    python arch/nnue_leaf_eval.py LEAVES.npy TAG...

Target: the exact value if solved, else the label search's value. Prints
MSE overall and by horizon P for ab-1 gen 44 and each nnue_feature_train
TAG (symmetry-averaged), and how often each crafted group is nonzero on the
leaves vs the training positions.
"""
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
from nnue_analysis import OUT, PIPE
from nnue_analysis import Net as Gen44  # noqa
from nnue_analysis import inputs, load_net
from nnue_crafted import cached as crafted_cached  # noqa: E402
from nnue_crafted import crafted
from nnue_feature_train import CRAFTED_GROUPS, load_window  # noqa: E402
from nnue_motifs import model_value  # noqa: E402


def main():
    a = np.load(sys.argv[1])
    a = a[a[:, 73] >= 20]
    exact = a[:, 72]
    t = np.where(np.isfinite(exact), exact, a[:, 70]).astype(np.float32)
    x8 = a[:, :70].astype(np.uint8)
    P = a[:, 73]
    ca, cb = crafted(x8)
    cab = np.concatenate([ca, cb], 1)
    print(
        f"{len(a)} leaves, solved {np.isfinite(exact).mean():.1%}, "
        f"|target| {np.abs(t).mean():.3f}, var {t.var():.3f}"
    )
    buckets = ((20, 27), (28, 35), (36, 48))

    def report(name, v):
        s = f"{name:22s} mse {np.mean((v - t) ** 2):.4f}"
        for lo, hi in buckets:
            m = (P >= lo) & (P <= hi)
            s += f"  P{lo}-{hi} {np.mean((v[m] - t[m]) ** 2):.4f}"
        print(s, flush=True)

    d = {"x8": x8}
    g44 = Gen44(load_net(f"{PIPE}/runs/ab-1/gen_44/net.pt"))
    report("gen44", g44.value(inputs(d)))
    for tag in sys.argv[2:]:
        report(tag, model_value(tag, x8, cab))
    xw, _ = load_window()
    wa, wb = crafted_cached("window41_44", xw)
    wab = np.concatenate([wa, wb], 1)
    print("group nonzero: leaves / training")
    for g, r in CRAFTED_GROUPS.items():
        r = list(r)
        print(
            f"  {g:12s} {np.mean((cab[:, r] != 0).any(1)):.1%} / "
            f"{np.mean((wab[:, r] != 0).any(1)):.1%}"
        )


if __name__ == "__main__":
    main()
