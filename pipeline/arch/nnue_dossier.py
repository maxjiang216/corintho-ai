"""Per-unit dossiers for automated interpretation (worklog entry 34):
weights as boards, correlations with rules features, top-activating
positions as text. python arch/nnue_dossier.py OUT.txt [--layer 1|2]
[--units 213,254,...] [--top 16]"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nnue_analysis import inputs  # noqa: E402
from nnue_analysis import OUT, RES, Net, handcrafted, load_data, load_net


def board_text(x8):
    """4x4 board; each space its stack bottom-up (b column-c capital-C),
    '*' if frozen, '.' if empty; then reserves"""
    b = (x8[:64] > 0).reshape(16, 4)
    cells = []
    for s in range(16):
        st = "".join(ch for ch, on in zip("bcC", b[s, :3]) if on) or "."
        cells.append((st + ("*" if b[s, 3] else "")).ljust(5))
    rows = [" ".join(cells[r * 4 : r * 4 + 4]) for r in range(4)]
    r = x8[64:70]
    rows.append(
        f"to move: b{r[0]} c{r[1]} C{r[2]} | opponent: b{r[3]} "
        f"c{r[4]} C{r[5]}"
    )
    return "\n".join(rows)


def grid(v):
    v = np.asarray(v).reshape(4, 4)
    return "\n".join(" ".join(f"{x:+6.2f}" for x in r) for r in v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--units", default="")
    ap.add_argument("--top", type=int, default=16)
    ap.add_argument("--net", default="runs/ab-1/gen_44/net.pt")
    ap.add_argument("--data", default=f"{OUT}/heldout_g43.npy")
    a = ap.parse_args()
    w = load_net(a.net)
    net = Net(w)
    d = load_data(a.data, 100000, seed=1)
    z = np.load(f"{OUT}/probe_features.npz")
    # recompute features on this sample
    from nnue_analysis import tactics

    tac = tactics(d["x8"])
    F, names = handcrafted(d, tac)
    r = net.run(inputs(d))
    A = r[f"a{a.layer}"].cpu().numpy()
    imp = np.array(
        __import__("json").load(open(f"{OUT}/ablation.json"))[f"imp{a.layer}"]
    )
    units = (
        [int(u) for u in a.units.split(",")]
        if a.units
        else list(np.argsort(-imp)[: a.top])
    )
    rng = np.random.default_rng(0)
    with open(a.out, "w") as f:
        for u in units:
            act = A[:, u]
            f.write(
                f"\n######## layer {a.layer} unit {u}  (ablation "
                f"importance {imp[u]:.4f}, rank "
                f"{int((imp > imp[u]).sum()) + 1})\n"
            )
            f.write(
                f"active (>0) in {np.mean(act > 0):.1%} of positions, "
                f"saturated (=1) in {np.mean(act >= 1):.1%}\n"
            )
            if a.layer == 1:
                W1 = w["W1"][u]
                for t, nm in enumerate(
                    ("base", "column", "capital", "frozen")
                ):
                    f.write(
                        f"weights from {nm} bits (board layout):\n"
                        f"{grid(W1[t:64:4])}\n"
                    )
                f.write(
                    "reserve weights (input = count/4): "
                    + ", ".join(
                        f"{RES[i]} {W1[64 + i]:+.2f}" for i in range(6)
                    )
                    + f"; bias {w['b1'][u]:+.2f}\n"
                )
                out = w["W2"][:, u]
                o = np.argsort(-np.abs(out))[:5]
                f.write(
                    "strongest outgoing weights to layer-2 units "
                    "(unit: weight, that unit's output weight W3): "
                    + ", ".join(
                        f"{j}: {out[j]:+.2f} (W3 {w['W3'][j]:+.2f})" for j in o
                    )
                    + "\n"
                )
                # direct effect sign on value (linearized through mean L2
                # gating)
                gate = (
                    ((r["a2"] > 0) & (r["a2"] < 1))
                    .float()
                    .mean(0)
                    .cpu()
                    .numpy()
                )
                eff = float((out * gate * w["W3"]).sum())
                f.write(
                    f"approximate effect of this unit on the output "
                    f"(W2 x gate x W3): {eff:+.3f} per unit "
                    f"activation\n"
                )
            else:
                f.write(
                    f"output weight W3 {w['W3'][u]:+.2f}; bias "
                    f"{w['b2'][u]:+.2f}\n"
                )
            cs = []
            for i, nm in enumerate(names):
                if F[:, i].std() > 0 and act.std() > 0:
                    cs.append((np.corrcoef(F[:, i], act)[0, 1], nm))
            cs.sort(key=lambda c: -abs(c[0]))
            f.write(
                "correlation of activation with features: "
                + ", ".join(f"{nm} {c:+.2f}" for c, nm in cs[:8])
                + "\n"
            )
            f.write(
                f"mean target when active {d['target'][act > 0].mean():+.3f}"
                f", inactive {d['target'][act <= 0].mean():+.3f}\n"
            )
            top = np.argsort(-act)[:400]
            pick = rng.choice(top, 6, replace=False)
            f.write(
                "--- six of the 400 most-activating positions "
                "(activation, target, P):\n"
            )
            for i in pick:
                f.write(
                    f"[act {act[i]:.2f}, target {d['target'][i]:+.2f}, "
                    f"P {d['P'][i]}, tactics legal {tac[i, 0]} "
                    f"wins-now {tac[i, 3]} line-stands {tac[i, 1]}]\n"
                    f"{board_text(d['x8'][i])}\n"
                )
            low = np.where(act <= 0)[0]
            f.write("--- three positions where it is off (same P range):\n")
            for i in rng.choice(low, 3, replace=False):
                f.write(
                    f"[target {d['target'][i]:+.2f}, P {d['P'][i]}]\n"
                    f"{board_text(d['x8'][i])}\n"
                )


if __name__ == "__main__":
    main()
