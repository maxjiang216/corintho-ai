"""Lines, reserves and shapes (worklog entry 34): line counts per position,
the reserve x near-line interaction, and value by line shape class.
python arch/nnue_lines_study.py"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nnue_analysis import load_data  # noqa
from nnue_analysis import LINE_SHAPES, OUT, Net, inputs, load_net
from nnue_feature_train import load_window  # noqa: E402

PIPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES = ("base", "column", "capital")


def tops(x8):
    b = (x8[:, :64] > 0).reshape(-1, 16, 4)
    top = np.full(b.shape[:2], -1)
    for t in range(3):
        top[b[:, :, t]] = t
    return top, b[:, :, 3]


def shape_class(s):
    r = [p // 4 for p in s]
    c = [p % 4 for p in s]
    n = len(s)
    if len(set(r)) == 1:
        kind = "row"
        edge = r[0] in (0, 3)
    elif len(set(c)) == 1:
        kind = "col"
        edge = c[0] in (0, 3)
    else:
        kind = "diag"
        edge = None
    if kind == "diag":
        return f"diag{n}" + (
            ""
            if n == 4
            else (" main" if s[0] in (0, 3) or s[-1] in (15, 12) else " short")
        )
    return f"orth{n} " + ("edge" if edge else "middle")


def shape_state(top, t):
    """complete [n, 34] and near [n, 34] for type t"""
    comp = np.zeros((len(top), 34), bool)
    near = np.zeros((len(top), 34), bool)
    for j, s in enumerate(LINE_SHAPES):
        tt = top[:, s]
        k = (tt == t).sum(1)
        e = (tt == -1).sum(1)
        comp[:, j] = k == len(s)
        near[:, j] = (k == len(s) - 1) & (e == 1)
    return comp, near


def main():
    x8w, tw = load_window()
    key = lambda x: (x[:, 64:70].astype(np.int64) * 5 ** np.arange(6)).sum(1)
    kw = key(x8w)
    cnt = np.bincount(kw, minlength=5**6)
    tab = np.bincount(kw, tw, minlength=5**6) / np.maximum(cnt, 1)
    ds = [load_data(f"{OUT}/heldout_g{g}.npy") for g in (43, 44)]
    d = {k: np.concatenate([x[k] for x in ds]) for k in ds[0]}
    m = d["P"] >= 20
    d = {k: v[m] for k, v in d.items()}
    x8, t = d["x8"], d["target"]
    base = tab[key(x8)]
    resid = t - base
    v44 = Net(load_net(f"{PIPE}/runs/ab-1/gen_44/net.pt")).value(inputs(d))
    top, frozen = tops(x8)
    out = {}

    # 1. how many lines
    lines_max = np.zeros(len(x8), int)
    near_n = np.zeros(len(x8), int)
    for ti in range(3):
        comp, near = shape_state(top, ti)
        sub = comp.copy()
        for j, s in enumerate(LINE_SHAPES):  # drop 3-lines inside a 4-line
            if len(s) == 3:
                for j4, s4 in enumerate(LINE_SHAPES):
                    if len(s4) == 4 and set(s) <= set(s4):
                        sub[:, j] &= ~comp[:, j4]
        lines_max += sub.sum(1)
        near_n += near.sum(1)
    out["standing_lines_hist"] = np.bincount(lines_max).tolist()
    out["near_lines_hist"] = np.bincount(near_n).tolist()
    print(
        "standing lines per position (maximal):",
        np.round(np.bincount(lines_max) / len(x8), 4),
    )
    print(
        "near-complete lines per position:",
        np.round(np.bincount(near_n)[:10] / len(x8), 3),
    )

    # 2. reserve x near line: residual over the reserve table, by type and
    # who holds that type in reserve (no standing line)
    quiet = lines_max == 0
    print(
        "\nnear line of type t (no line standing): mean residual over the "
        "reserve table (target, gen 44), by reserves of t "
        "[own>0/opp>0]; share of positions"
    )
    res2 = {}
    for ti in range(3):
        _, near = shape_state(top, ti)
        has = near.any(1)
        own = x8[:, 64 + ti] > 0
        opp = x8[:, 67 + ti] > 0
        for o in (0, 1):
            for p in (0, 1):
                g = quiet & has & (own == o) & (opp == p)
                ctl = quiet & ~has & (own == o) & (opp == p)
                if g.sum() < 200:
                    continue
                r_t = resid[g].mean() - resid[ctl].mean()
                r_v = (v44 - base)[g].mean() - (v44 - base)[ctl].mean()
                res2[f"{TYPES[ti]} own{o} opp{p}"] = [
                    float(r_t),
                    float(r_v),
                    float(g.mean()),
                ]
                print(
                    f"  {TYPES[ti]:8s} own {'>0' if o else '=0'} opp "
                    f"{'>0' if p else '=0'}: target {r_t:+.3f}, gen44 "
                    f"{r_v:+.3f}  ({g.mean():.1%})"
                )
    out["near_by_reserve"] = res2

    # 3. by shape class: near and complete effects (residual over table and
    # over 'no such feature'), frequency
    print(
        "\nper shape class: frequency and mean residual (target - reserve "
        "table) when present, near (quiet) / standing"
    )
    rows = {}
    for ti in range(3):
        comp, near = shape_state(top, ti)
        for j, s in enumerate(LINE_SHAPES):
            c = shape_class(s)
            rows.setdefault((TYPES[ti], c), {"near": [], "comp": []})
            rows[(TYPES[ti], c)]["near"].append(near[:, j] & quiet)
            rows[(TYPES[ti], c)]["comp"].append(comp[:, j])
    tab3 = {}
    for (tn, c), v in sorted(rows.items()):
        nr = np.stack(v["near"], 1).any(1)
        cp = np.stack(v["comp"], 1).any(1)
        a = [
            float(nr.mean()),
            float(resid[nr].mean()) if nr.any() else 0,
            float(cp.mean()),
            float(resid[cp].mean()) if cp.any() else 0,
        ]
        tab3[f"{tn} {c}"] = a
        print(
            f"  {tn:8s} {c:14s} near {a[0]:6.1%} {a[1]:+.3f} | standing "
            f"{a[2]:6.2%} {a[3]:+.3f}"
        )
    out["by_shape"] = tab3
    with open(f"{OUT}/lines_study.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
