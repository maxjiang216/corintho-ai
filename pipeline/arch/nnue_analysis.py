"""Weight-level analysis of the small alpha-beta value network
(worklog 2026-09-25-nn-architectures, entry 34).

    python arch/nnue_analysis.py SECTION [--net runs/ab-1/gen_44/net.pt]
        [--data runs/nnue-analysis/heldout_g44.npy]

Sections print a report and save runs/nnue-analysis/<section>.json.
The network is 70 -> 256 -> 32 -> 1 (clipped ReLU, tanh), evaluated here in
float (the engine uses int8; entry 23: mean error 0.006).
Inputs: 16 spaces x (base, column, capital, frozen), then the side to
move's reserves (base, column, capital) and the opponent's, count / 4.
The target is ab_loop's: the exact value where solved, else
0.8 x search value + 0.2 x outcome.
"""
import argparse
import ctypes
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from features import symmetries  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = os.path.join(PIPE, "runs", "nnue-analysis")
TYPES = ("base", "column", "capital", "frozen")
RES = (
    "own base",
    "own column",
    "own capital",
    "opp base",
    "opp column",
    "opp capital",
)
LAM = 0.8


# ---------------------------------------------------------------- loading


def load_net(path):
    ck = torch.load(path, map_location="cpu")
    w = {k: v.float().numpy() for k, v in ck["model"].items()}
    return {
        "W1": w["l1.weight"],
        "b1": w["l1.bias"],  # [256, 70]
        "W2": w["l2.weight"],
        "b2": w["l2.bias"],  # [32, 256]
        "W3": w["l3.weight"][0],
        "b3": float(w["l3.bias"][0]),
    }


def load_data(path, rows=0, seed=0):
    a = np.load(path, mmap_mode="r")
    if rows and rows < len(a):
        idx = np.sort(np.random.default_rng(seed).choice(len(a), rows, False))
        a = a[idx]
    a = np.asarray(a)
    exact = a[:, 72]
    solved = np.isfinite(exact)
    target = np.where(solved, exact, LAM * a[:, 70] + (1 - LAM) * a[:, 71])
    return {
        "x8": a[:, :70].astype(np.uint8),  # inputs x 4
        "search": a[:, 70],
        "outcome": a[:, 71],
        "exact": exact,
        "solved": solved,
        "P": a[:, 73].astype(np.int64),
        "game": a[:, 74].astype(np.int64),
        "ply": a[:, 75].astype(np.int64),
        "target": target.astype(np.float32),
    }


class Net:
    """Float forward pass with every intermediate, on the GPU"""

    def __init__(self, w):
        self.w = w
        t = lambda x: torch.tensor(x, device=DEV)  # noqa: E731
        self.W1, self.b1 = t(w["W1"]), t(w["b1"])
        self.W2, self.b2 = t(w["W2"]), t(w["b2"])
        self.W3, self.b3 = t(w["W3"]), w["b3"]

    @torch.no_grad()
    def run(
        self, x, mask1=None, mean1=None, mask2=None, mean2=None, batch=1 << 17
    ):
        """x: float inputs [n, 70] (numpy or torch). mask1/mask2: units to
        replace by mean1/mean2 (ablation). Returns dict of numpy arrays."""
        outs = {k: [] for k in ("z1", "a1", "z2", "a2", "z3", "v")}
        for i in range(0, len(x), batch):
            xb = torch.as_tensor(x[i : i + batch], device=DEV).float()
            z1 = xb @ self.W1.T + self.b1
            a1 = z1.clamp(0, 1)
            if mask1 is not None:
                a1 = torch.where(mask1, mean1, a1)
            z2 = a1 @ self.W2.T + self.b2
            a2 = z2.clamp(0, 1)
            if mask2 is not None:
                a2 = torch.where(mask2, mean2, a2)
            z3 = a2 @ self.W3 + self.b3
            for k, v in zip(outs, (z1, a1, z2, a2, z3, torch.tanh(z3))):
                outs[k].append(v)
        return {k: torch.cat(v) for k, v in outs.items()}

    def value(self, x, **kw):
        return self.run(x, **kw)["v"].cpu().numpy()


def inputs(d):
    return d["x8"].astype(np.float32) * 0.25


def mse(a, b):
    return float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(obj, f, indent=1, default=float)


def grid(v, fmt="{:6.2f}"):
    """16 values as a 4x4 board (space i = row i // 4, column i % 4)"""
    v = np.asarray(v).reshape(4, 4)
    return "\n".join(" ".join(fmt.format(x) for x in r) for r in v)


# ---------------------------------------------------------------- features


def tactics(x8):
    """int16 [n, 8], cpp/analysis_features.cpp"""
    lib = ctypes.CDLL(os.path.join(PIPE, "build", "libcorintho_tactics.so"))
    x8 = np.ascontiguousarray(x8, np.uint8)
    out = np.zeros((len(x8), 8), np.int16)
    lib.corintho_tactics(
        x8.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int64(len(x8)),
        out.ctypes.data_as(ctypes.c_void_p),
    )
    return out


TACTIC_NAMES = (
    "legal",
    "line stands",
    "line-making",
    "wins now",
    "blunders",
    "opp legal",
    "opp line-making",
    "opp wins now",
)

LINE_SHAPES = []  # 34 shapes: runs of 3 or 4 in rows, columns, diagonals
for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
    for n in (3, 4):
        for r in range(4):
            for c in range(4):
                cells = [(r + k * dr, c + k * dc) for k in range(n)]
                if all(0 <= a < 4 and 0 <= b < 4 for a, b in cells):
                    LINE_SHAPES.append([a * 4 + b for a, b in cells])
assert len(LINE_SHAPES) == 34, len(LINE_SHAPES)


def handcrafted(d, tac=None):
    """Named per-position features (float32 [n, k], names)"""
    x = d["x8"] > 0
    b = x[:, :64].reshape(-1, 16, 4)
    has = b[:, :, :3]
    # top type: highest piece type present
    top = np.full(b.shape[:2], -1)
    for t in range(3):
        top[has[:, :, t]] = t
    occupied = has.any(2)
    f, names = [], []

    def add(name, v):
        names.append(name)
        f.append(np.asarray(v, np.float32))

    add("P", d["P"])
    add("ply", d["ply"])
    add("occupied", occupied.sum(1))
    add("frozen", b[:, :, 3].sum(1))
    for t in range(3):
        add(f"top {TYPES[t]}", (top == t).sum(1))
    add("stack height sum", has.sum((1, 2)))
    add("full towers (b+c+cap)", has.all(2).sum(1))
    r = d["x8"][:, 64:70].astype(np.float32)
    for i in range(6):
        add(RES[i], r[:, i])
    add("own reserves", r[:, :3].sum(1))
    add("opp reserves", r[:, 3:].sum(1))
    add("reserve diff", r[:, :3].sum(1) - r[:, 3:].sum(1))
    # line potential: shapes whose spaces all have the same top type t
    # minus one (k of n), the rest empty
    for t in range(3):
        near = np.zeros(len(x), np.float32)
        for s in LINE_SHAPES:
            tt = top[:, s]
            k = (tt == t).sum(1)
            e = (tt == -1).sum(1)
            near += (k == len(s) - 1) & (e == 1)
        add(f"near lines {TYPES[t]}", near)
    centre = [5, 6, 9, 10]
    add("centre occupied", occupied[:, centre].sum(1))
    add("corner occupied", occupied[:, [0, 3, 12, 15]].sum(1))
    if tac is not None:
        for i, n in enumerate(TACTIC_NAMES):
            add(n, tac[:, i])
        add("wins now > 0", tac[:, 3] > 0)
        add("opp wins now > 0", tac[:, 7] > 0)
        add("legal - opp legal", tac[:, 0] - tac[:, 5])
        add("safe moves", tac[:, 0] - tac[:, 4])
        add("all moves blunder", (tac[:, 4] == tac[:, 0]) & (tac[:, 0] > 0))
    return np.stack(f, 1), names


# ---------------------------------------------------------------- sections


def sec_stats(net, d, a):
    """Weights, activations, dead and saturated units, effective rank"""
    w = net.w
    r = net.run(inputs(d))
    a1, a2 = r["a1"].cpu().numpy(), r["a2"].cpu().numpy()
    z1 = r["z1"].cpu().numpy()
    v = r["v"].cpu().numpy()
    res = {}
    res["mse_target"] = mse(v, d["target"])
    res["mse_outcome"] = mse(v, d["outcome"])
    res["var_target"] = float(np.var(d["target"]))
    print(
        f"MSE vs target {res['mse_target']:.4f} (target variance "
        f"{res['var_target']:.4f}), vs outcome {res['mse_outcome']:.4f}"
    )
    for name, a_ in (("L1", a1), ("L2", a2)):
        zero = (a_ <= 0).mean(0)
        one = (a_ >= 1).mean(0)
        dead = int(((a_ <= 0).all(0)).sum())
        always_on = int(((a_ > 0).all(0)).sum())
        linear = int((((a_ > 0) & (a_ < 1)).all(0)).sum())
        sat = int((a_ >= 1).all(0).sum())
        res[name] = {
            "units": a_.shape[1],
            "dead": dead,
            "always_on": always_on,
            "never_clipped (linear)": linear,
            "always_saturated": sat,
            "mean_zero_frac": float(zero.mean()),
            "mean_sat_frac": float(one.mean()),
            "zero_frac_hist": np.histogram(zero, bins=10, range=(0, 1))[
                0
            ].tolist(),
            "sat_frac_hist": np.histogram(one, bins=10, range=(0, 1))[
                0
            ].tolist(),
        }
        print(
            f"{name}: {a_.shape[1]} units, dead {dead}, always on "
            f"{always_on}, never clipped {linear}, always saturated {sat}; "
            f"mean zero {zero.mean():.1%}, mean saturated {one.mean():.1%}"
        )
        print(
            "  zero-fraction histogram (0-10%..90-100%):",
            res[name]["zero_frac_hist"],
        )
        print("  saturated-fraction histogram:", res[name]["sat_frac_hist"])
        # participation ratio of activations (effective dimensionality)
        c = np.cov(a_.T)
        ev = np.clip(np.linalg.eigvalsh(c), 0, None)
        pr = ev.sum() ** 2 / (ev**2).sum()
        k90 = int(np.searchsorted(np.cumsum(ev[::-1]) / ev.sum(), 0.9) + 1)
        k99 = int(np.searchsorted(np.cumsum(ev[::-1]) / ev.sum(), 0.99) + 1)
        res[name]["participation_ratio"] = float(pr)
        res[name]["pcs_90"] = k90
        res[name]["pcs_99"] = k99
        print(
            f"  activation participation ratio {pr:.1f}; PCs for 90% "
            f"variance {k90}, 99% {k99}"
        )
    for name, m in (("W1", w["W1"]), ("W2", w["W2"])):
        s = np.linalg.svd(m, compute_uv=False)
        er = float(np.exp(-(p := s / s.sum()) @ np.log(p)))
        stable = float((s**2).sum() / s[0] ** 2)
        k90 = int(np.searchsorted(np.cumsum(s**2) / (s**2).sum(), 0.9) + 1)
        # power-law tail exponent of the eigenvalue spectrum (Hill estimator
        # on the top half), the WeightWatcher-style "alpha"
        ev = np.sort(s**2)[::-1]
        k = max(2, len(ev) // 2)
        alpha = 1 + k / np.sum(np.log(ev[:k] / ev[k - 1]))
        res[name + "_svd"] = {
            "shape": list(m.shape),
            "top_sv": s[:8].tolist(),
            "entropy_rank": er,
            "stable_rank": stable,
            "sv_90": k90,
            "hill_alpha": float(alpha),
        }
        print(
            f"{name} {m.shape}: singular values {np.round(s[:6], 2)}, "
            f"entropy rank {er:.1f}, stable rank {stable:.1f}, "
            f"{k90} for 90% energy, Hill alpha {alpha:.2f}"
        )
    # pre-activation range (quantization headroom)
    res["z1_range"] = [float(z1.min()), float(z1.max())]
    print(f"L1 pre-activation range {z1.min():.2f}..{z1.max():.2f}")
    # weight magnitudes by input group
    W1 = w["W1"]
    board = np.abs(W1[:, :64]).reshape(-1, 16, 4)
    res["W1_abs_by_type"] = board.mean((0, 1)).tolist()
    res["W1_abs_reserve"] = np.abs(W1[:, 64:]).mean(0).tolist()
    print(
        "mean |W1| by plane (base, column, capital, frozen):",
        np.round(board.mean((0, 1)), 3),
        "reserves:",
        np.round(np.abs(W1[:, 64:]).mean(0), 3),
    )
    # output weight structure
    W3 = w["W3"]
    print("W3 (L2 -> output):", np.round(W3, 2), "b3", round(w["b3"], 3))
    res["W3"] = W3.tolist()
    # L2 units' effective output contribution: |W3| x std of activation
    contrib = np.abs(W3) * a2.std(0)
    res["L2_contrib"] = contrib.tolist()
    order = np.argsort(-contrib)
    print(
        "L2 units by |W3| x std(a2):",
        [(int(i), round(float(contrib[i]), 3)) for i in order[:12]],
    )
    print(
        "  mean a2 of the 16 reserve-aware units (16-31):",
        np.round(a2[:, 16:].mean(0), 2),
    )
    return res


def ablate_units(net, x, target, layer, a1m, a2m, base):
    """Mean-ablate each unit of a layer; MSE increase per unit"""
    n = a1m.shape[0] if layer == 1 else a2m.shape[0]
    out = np.zeros(n)
    for u in range(n):
        m = torch.zeros(n, dtype=torch.bool, device=DEV)
        m[u] = True
        kw = (
            {"mask1": m, "mean1": a1m}
            if layer == 1
            else {"mask2": m, "mean2": a2m}
        )
        out[u] = mse(net.value(x, **kw), target) - base
    return out


def sec_ablation(net, d, a):
    """Unit importance by mean ablation, pruning curves, input-group
    ablation"""
    x = inputs(d)
    t = d["target"]
    r = net.run(x)
    v = r["v"].cpu().numpy()
    base = mse(v, t)
    a1m, a2m = r["a1"].mean(0), r["a2"].mean(0)
    res = {"base": base}
    imp1 = ablate_units(net, x, t, 1, a1m, a2m, base)
    imp2 = ablate_units(net, x, t, 2, a1m, a2m, base)
    res["imp1"], res["imp2"] = imp1.tolist(), imp2.tolist()
    o1 = np.argsort(-imp1)
    print(f"base MSE {base:.4f}")
    print(
        "L1 importance (MSE increase when mean-ablated), top 15:",
        [(int(i), round(float(imp1[i]), 4)) for i in o1[:15]],
    )
    print(
        "  quantiles of L1 importance:",
        np.round(np.quantile(imp1, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]), 5),
    )
    print(
        "  units with importance < 1e-4:",
        int((imp1 < 1e-4).sum()),
        "< 1e-3:",
        int((imp1 < 1e-3).sum()),
    )
    print(
        "  reserve-aware units (192-255) mean importance "
        f"{imp1[192:].mean():.4f}, board-only {imp1[:192].mean():.4f}"
    )
    o2 = np.argsort(-imp2)
    print("L2 importance:", [(int(i), round(float(imp2[i]), 4)) for i in o2])
    # pruning curve: remove the least important units cumulatively
    curve = []
    for k in (0, 16, 32, 64, 96, 128, 160, 192, 224, 240):
        m = torch.zeros(256, dtype=torch.bool, device=DEV)
        m[torch.as_tensor(np.argsort(imp1)[:k].copy(), device=DEV)] = True
        e = mse(net.value(x, mask1=m, mean1=a1m), t)
        curve.append((k, e))
    res["prune_curve"] = curve
    print(
        "pruning L1 (units removed, MSE):",
        [(k, round(e, 4)) for k, e in curve],
    )
    # input groups: set to the data mean (marginal ablation)
    xm = x.mean(0)
    groups = {}
    for s in range(16):
        groups[f"space {s}"] = [s * 4 + j for j in range(4)]
    for j, tname in enumerate(TYPES):
        groups[f"plane {tname}"] = [s * 4 + j for s in range(16)]
    for i in range(6):
        groups[RES[i]] = [64 + i]
    groups["own reserves"] = [64, 65, 66]
    groups["opp reserves"] = [67, 68, 69]
    gi = {}
    for g, cols in groups.items():
        xx = x.copy()
        xx[:, cols] = xm[cols]
        gi[g] = mse(net.value(xx), t) - base
    # permutation (shuffle the group across positions, jointly)
    rng = np.random.default_rng(0)
    gp = {}
    for g, cols in groups.items():
        xx = x.copy()
        xx[:, cols] = x[rng.permutation(len(x))][:, cols]
        gp[g] = mse(net.value(xx), t) - base
    res["input_mean_ablation"] = gi
    res["input_permutation"] = gp
    print("input groups (MSE increase: set to mean / permuted):")
    for g in groups:
        print(f"  {g:14s} {gi[g]:8.4f} {gp[g]:8.4f}")
    print("space importance (permutation) as a board:")
    print(grid([gp[f"space {s}"] for s in range(16)], "{:7.4f}"))
    return res


def sec_symmetry(net, d, a):
    """Invariance under the 8 board symmetries; symmetric decomposition of
    W1; unit orbits (units that are symmetric copies of each other)"""
    sym = symmetries()[0]
    x = inputs(d)
    t = d["target"]
    vals = np.stack([net.value(x[:, sym[k]]) for k in range(8)], 1)
    res = {}
    res["mse_by_symmetry"] = [mse(vals[:, k], t) for k in range(8)]
    res["mse_sym_average"] = mse(vals.mean(1), t)
    res["mean_std_across_symmetries"] = float(vals.std(1).mean())
    res["sign_disagree"] = float(
        (np.sign(vals).min(1) != np.sign(vals).max(1)).mean()
    )
    print("MSE by symmetry:", np.round(res["mse_by_symmetry"], 4))
    print(
        f"MSE of the 8-symmetry average {res['mse_sym_average']:.4f} "
        f"(identity {res['mse_by_symmetry'][0]:.4f})"
    )
    print(
        f"mean std of the value across the 8 copies "
        f"{res['mean_std_across_symmetries']:.4f}; sign differs in "
        f"{res['sign_disagree']:.1%} of positions"
    )
    # value asymmetry by P
    by = {}
    for lo, hi in ((20, 27), (28, 35), (36, 48)):
        m = (d["P"] >= lo) & (d["P"] <= hi)
        by[f"P{lo}-{hi}"] = float(vals[m].std(1).mean())
    res["std_by_P"] = by
    print(
        "  std across symmetries by P:",
        {k: round(v, 4) for k, v in by.items()},
    )
    # W1 board part: projection onto the invariant subspace (average of a
    # row over the 8 symmetries) for each unit: how symmetric is each unit
    W1 = net.w["W1"]
    inv = np.argsort(sym, axis=1)
    Wb = W1[:, :70]
    rows_sym = np.stack([Wb[:, inv[k]] for k in range(8)], 0)  # [8, h, 70]
    avg = rows_sym.mean(0)
    board_energy = (Wb[:, :64] ** 2).sum(1)
    inv_energy = (avg[:, :64] ** 2).sum(1)
    frac = inv_energy / np.maximum(board_energy, 1e-12)
    res["unit_invariant_fraction"] = frac.tolist()
    print(
        f"per-unit invariant energy fraction of the board weights: "
        f"median {np.median(frac):.2f} (1 = fully symmetric unit, "
        f"1/8 = generic)"
    )
    # orbit matching: for each unit u and symmetry k, the best cosine
    # match of u's transformed weight row among all units
    Wn = Wb / np.linalg.norm(Wb, axis=1, keepdims=True)
    best = np.zeros((W1.shape[0], 8))
    for k in range(8):
        tk = Wb[:, sym[k]]  # unit u applied to symmetric board
        tk = tk / np.linalg.norm(tk, axis=1, keepdims=True)
        cos = tk @ Wn.T
        best[:, k] = cos.max(1)
    res["orbit_best_cos"] = best.mean(0).tolist()
    print(
        "mean best cosine of a unit's symmetric image with any unit, per "
        "symmetry:",
        np.round(best.mean(0), 3),
    )
    # count distinct features up to symmetry: greedy clustering where two
    # units are the same feature if some symmetry maps one to the other with
    # cosine > 0.9
    h = W1.shape[0]
    same = np.zeros((h, h), bool)
    for k in range(8):
        tk = Wb[:, sym[k]]
        tk = tk / np.linalg.norm(tk, axis=1, keepdims=True)
        same |= (tk @ Wn.T) > 0.9
    left = set(range(h))
    orbits = []
    while left:
        u = min(left)
        members = {v for v in left if same[u, v] or same[v, u]}
        members.add(u)
        orbits.append(sorted(members))
        left -= members
    sizes = np.bincount([len(o) for o in orbits])
    res["orbit_sizes"] = sizes.tolist()
    res["n_orbits"] = len(orbits)
    print(
        f"{len(orbits)} distinct features up to symmetry (cosine > 0.9) "
        f"among {h} units; orbit size counts {sizes.tolist()}"
    )
    return res


def sec_material(net, d, a):
    """Learned value of reserve pieces and board material: change of the
    pre-tanh output (search units: / 8) per piece, by P"""
    x = inputs(d)
    r = net.run(x)
    z = r["z3"].cpu().numpy()
    res = {}
    print(
        "mean change of the pre-tanh output when one reserve piece is "
        "added (only where count < 4), by P band:"
    )
    for i in range(6):
        row = {}
        for lo, hi in ((20, 27), (28, 35), (36, 48)):
            m = (d["P"] >= lo) & (d["P"] <= hi) & (d["x8"][:, 64 + i] < 4)
            xx = x[m].copy()
            xx[:, 64 + i] += 0.25
            dz = net.run(xx)["z3"].cpu().numpy() - z[m]
            row[f"P{lo}-{hi}"] = float(dz.mean())
        res[RES[i]] = row
        print(f"  {RES[i]:12s}", {k: round(v, 3) for k, v in row.items()})
    # board piece-square table: average output change when the top piece on
    # an empty space is set to a lone piece of each type (not always legal;
    # a probe of the learned function, not of real moves)
    print(
        "adding a lone piece to an empty space, mean output change "
        "(4x4, P 28-48):"
    )
    m0 = d["P"] >= 28
    xs = x[m0][:20000]
    zs = net.run(xs)["z3"].cpu().numpy()
    pst = np.zeros((3, 16))
    for t_ in range(3):
        for s in range(16):
            e = xs[:, s * 4 : s * 4 + 3].sum(1) == 0
            if e.sum() < 100:
                pst[t_, s] = np.nan
                continue
            xx = xs[e].copy()
            xx[:, s * 4 + t_] = 1.0
            pst[t_, s] = (net.run(xx)["z3"].cpu().numpy() - zs[e]).mean()
        print(f" {TYPES[t_]}:")
        print(grid(pst[t_]))
    res["pst"] = pst.tolist()
    # first-order attribution of the frozen bits
    fz = np.zeros(16)
    for s in range(16):
        on = xs[:, s * 4 + 3] > 0
        if on.sum() < 50:
            fz[s] = np.nan
            continue
        xx = xs[on].copy()
        xx[:, s * 4 + 3] = 0
        fz[s] = (net.run(xx)["z3"].cpu().numpy() - zs[on]).mean()
    print("clearing a frozen bit (where set), mean output change:")
    print(grid(fz))
    res["frozen_clear"] = fz.tolist()
    return res


def sec_interactions(net, d, a):
    """Pairwise interaction between spaces: for spaces i, j, the mean |f(x)
    - f(x without i) - f(x without j) + f(x without both)| over positions
    where both are occupied (removing = clearing the space)"""
    x = inputs(d)
    m = d["P"] >= 24
    x = x[m][:6000]
    z = net.run(x)["z3"].cpu().numpy()
    occ = x[:, :64].reshape(-1, 16, 4)[:, :, :3].sum(2) > 0

    def cleared(xx, spaces):
        y = xx.copy()
        for s in spaces:
            y[:, s * 4 : s * 4 + 4] = 0
        return net.run(y)["z3"].cpu().numpy()

    single = np.stack([cleared(x, [s]) for s in range(16)], 1)
    inter = np.full((16, 16), np.nan)
    for i in range(16):
        for j in range(i + 1, 16):
            both = occ[:, i] & occ[:, j]
            if both.sum() < 100:
                continue
            xx = x[both]
            fij = cleared(xx, [i, j])
            v = z[both] - single[both, i] - single[both, j] + fij
            inter[i, j] = inter[j, i] = np.abs(v).mean()
    # by relation: same line shape (adjacent / gap) vs not
    in_line = np.zeros((16, 16), bool)
    for s in LINE_SHAPES:
        for p in s:
            for q in s:
                in_line[p, q] = True
    iu = np.triu_indices(16, 1)
    vals, lined = inter[iu], in_line[iu]
    ok = np.isfinite(vals)
    res = {
        "matrix": np.nan_to_num(inter).tolist(),
        "mean_in_line": float(vals[ok & lined].mean()),
        "mean_not_in_line": float(vals[ok & ~lined].mean()),
    }
    print(
        f"mean |interaction| for pairs sharing a line {res['mean_in_line']:.4f}"
        f", pairs sharing none {res['mean_not_in_line']:.4f}"
    )

    # by geometry
    def rel(i, j):
        ri, ci, rj, cj = i // 4, i % 4, j // 4, j % 4
        dr, dc = abs(ri - rj), abs(ci - cj)
        if dr == 0 or dc == 0:
            kind = "orthogonal"
        elif dr == dc:
            kind = "diagonal"
        else:
            kind = "knight-ish"
        return f"{kind} {max(dr, dc)}"

    byrel = {}
    for i, j in zip(*iu):
        if np.isfinite(inter[i, j]):
            byrel.setdefault(rel(i, j), []).append(inter[i, j])
    res["by_relation"] = {k: float(np.mean(v)) for k, v in byrel.items()}
    for k in sorted(byrel):
        print(f"  {k:14s} {np.mean(byrel[k]):.4f} ({len(byrel[k])} pairs)")
    print("row sums of |interaction| (which spaces interact most):")
    print(grid(np.nansum(inter, 1), "{:6.3f}"))
    return res


def r2(pred, y):
    return float(1 - np.mean((pred - y) ** 2) / max(np.var(y), 1e-12))


def ridge_fit(Xtr, ytr, Xte, lam=1e-2):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = np.c_[(Xtr - mu) / sd, np.ones(len(Xtr))]
    B = np.c_[(Xte - mu) / sd, np.ones(len(Xte))]
    w = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ ytr)
    return B @ w


def sec_probes(net, d, a):
    """Linear probes: which rules features are linearly readable from the
    raw inputs, from layer 1 and from layer 2 (what the network computes)"""
    n = min(len(d["P"]), a.rows_probe)
    sub = {k: v[:n] for k, v in d.items()}
    tac = tactics(sub["x8"])
    F, names = handcrafted(sub, tac)
    x = inputs(sub)
    r = net.run(x)
    reps = {
        "inputs": x,
        "L1": r["a1"].cpu().numpy(),
        "L2": r["a2"].cpu().numpy(),
    }
    half = n // 2
    res = {}
    print(f"{n} positions; R^2 of a ridge probe (test half) from:")
    print(
        f"  {'feature':24s} {'inputs':>7s} {'L1':>7s} {'L2':>7s} "
        f"{'corr(v)':>8s} {'corr(resid)':>11s}"
    )
    v = r["v"].cpu().numpy()
    resid = sub["target"] - v
    for i, name in enumerate(names):
        y = F[:, i]
        if y.std() == 0:
            continue
        row = {}
        for rn, X in reps.items():
            row[rn] = r2(ridge_fit(X[:half], y[:half], X[half:]), y[half:])
        row["corr_value"] = float(np.corrcoef(y, v)[0, 1])
        row["corr_resid"] = float(np.corrcoef(y, resid)[0, 1])
        res[name] = row
        print(
            f"  {name:24s} {row['inputs']:7.3f} {row['L1']:7.3f} "
            f"{row['L2']:7.3f} {row['corr_value']:8.3f} "
            f"{row['corr_resid']:11.3f}"
        )
    np.savez_compressed(
        os.path.join(OUT, "probe_features.npz"),
        F=F,
        names=np.array(names),
        tac=tac,
        n=n,
    )
    return res


def sec_residual(net, d, a):
    """Where the network errs, and which features explain the error: a
    gradient-boosted model on inputs alone vs inputs + rules features,
    fitted to the residual"""
    sys.path.append(os.path.join(os.environ.get("PYLIB", "")))
    import lightgbm as lgb

    n = min(len(d["P"]), a.rows_probe)
    sub = {k: v[:n] for k, v in d.items()}
    z = np.load(os.path.join(OUT, "probe_features.npz"))
    F, names = z["F"][:n], list(z["names"])
    x = inputs(sub)
    v = net.value(x)
    t = sub["target"]
    resid = t - v
    res = {}
    print("MSE by P band (network vs target; target variance):")
    for lo, hi in ((20, 23), (24, 27), (28, 31), (32, 35), (36, 41), (42, 48)):
        m = (sub["P"] >= lo) & (sub["P"] <= hi)
        if m.sum() == 0:
            continue
        res[f"P{lo}-{hi}"] = [
            mse(v[m], t[m]),
            float(np.var(t[m])),
            int(m.sum()),
        ]
        print(
            f"  P {lo}-{hi}: {mse(v[m], t[m]):.4f} / {np.var(t[m]):.4f} "
            f"({m.sum()} positions)"
        )
    # tactical slices
    tac = z["tac"][:n]
    slices = {
        "line stands": tac[:, 1] > 0,
        "wins now": tac[:, 3] > 0,
        "opp wins now (null move)": tac[:, 7] > 0,
        "every move blunders": (tac[:, 4] == tac[:, 0]) & (tac[:, 0] > 0),
        "some move blunders": tac[:, 4] > 0,
        "quiet (none of these)": (tac[:, 1] == 0)
        & (tac[:, 3] == 0)
        & (tac[:, 7] == 0)
        & (tac[:, 4] == 0),
    }
    print("tactical slices (share, network MSE, mean target, mean value):")
    for k, m in slices.items():
        res["slice " + k] = [
            float(m.mean()),
            mse(v[m], t[m]),
            float(t[m].mean()),
            float(v[m].mean()),
        ]
        print(
            f"  {k:26s} {m.mean():6.1%} {mse(v[m], t[m]):.4f} "
            f"{t[m].mean():+.3f} {v[m].mean():+.3f}"
        )
    half = n // 2
    Xi = x
    Xf = np.c_[x, F]
    out = {}
    for tag, X in (("inputs", Xi), ("inputs+features", Xf), ("features", F)):
        m = lgb.LGBMRegressor(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            verbose=-1,
        )
        m.fit(X[:half], resid[:half])
        p = m.predict(X[half:])
        out[tag] = {
            "resid_r2": r2(p, resid[half:]),
            "mse_after": mse(v[half:] + p, t[half:]),
        }
        print(
            f"GBM on the residual from {tag:16s}: R^2 "
            f"{out[tag]['resid_r2']:.3f}, MSE {mse(v[half:], t[half:]):.4f}"
            f" -> {out[tag]['mse_after']:.4f}"
        )
        if tag == "inputs+features":
            gain = m.booster_.feature_importance("gain")
            fn = [f"in{i}" for i in range(70)] + names
            o = np.argsort(-gain)[:20]
            out["top_gain"] = [(fn[i], float(gain[i] / gain.sum())) for i in o]
            print(
                "  top features by gain:",
                [(fn[i], round(float(gain[i] / gain.sum()), 3)) for i in o],
            )
    res["gbm"] = out
    return res


def sec_generations(net, d, a):
    """How the network changed over self-play: CKA between generations'
    layer-1 representations, output agreement, unit matching"""
    x = inputs(d)[:20000]
    gens = [
        g
        for g in (1, 5, 10, 20, 30, 35, 40, 42, 43, 44)
        if os.path.exists(f"{PIPE}/runs/ab-1/gen_{g}/net.pt")
    ]
    acts, vals, nets = {}, {}, {}
    for g in gens:
        nets[g] = load_net(f"{PIPE}/runs/ab-1/gen_{g}/net.pt")
        r = Net(nets[g]).run(x)
        acts[g] = r["a1"].cpu().numpy().astype(np.float64)
        vals[g] = r["v"].cpu().numpy()

    def cka(A, B):
        A = A - A.mean(0)
        B = B - B.mean(0)
        hsic = np.linalg.norm(A.T @ B) ** 2
        return hsic / (np.linalg.norm(A.T @ A) * np.linalg.norm(B.T @ B))

    res = {"gens": gens}
    print(
        "linear CKA of layer-1 activations, and value MSE between "
        "generations (vs gen 44):"
    )
    last = gens[-1]
    rows = []
    for g in gens:
        c = cka(acts[g], acts[last])
        e = mse(vals[g], vals[last])
        # fraction of units whose weight row is nearly unchanged
        w0, w1 = nets[g]["W1"], nets[last]["W1"]
        cosu = (w0 * w1).sum(1) / (
            np.linalg.norm(w0, axis=1) * np.linalg.norm(w1, axis=1)
        )
        rows.append((g, c, e, float(np.median(cosu))))
        print(
            f"  gen {g:2d}: CKA {c:.3f}, value MSE {e:.4f}, median "
            f"per-unit W1 cosine {np.median(cosu):.3f}"
        )
    res["rows"] = rows
    # how much do consecutive late generations change?
    for g0, g1 in ((40, 42), (42, 43), (43, 44)):
        if g0 in vals and g1 in vals:
            print(
                f"  gen {g0} -> {g1}: value MSE {mse(vals[g0], vals[g1]):.4f}"
                f", CKA {cka(acts[g0], acts[g1]):.3f}"
            )
    return res


SECTIONS = {
    "stats": sec_stats,
    "ablation": sec_ablation,
    "symmetry": sec_symmetry,
    "material": sec_material,
    "interactions": sec_interactions,
    "probes": sec_probes,
    "residual": sec_residual,
    "generations": sec_generations,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sections", nargs="+", choices=list(SECTIONS) + ["all"])
    ap.add_argument("--net", default=f"{PIPE}/runs/ab-1/gen_44/net.pt")
    ap.add_argument("--data", default=f"{OUT}/heldout_g44.npy")
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--rows-probe", type=int, default=100000)
    a = ap.parse_args()
    net = Net(load_net(a.net))
    d = load_data(a.data, a.rows)
    secs = list(SECTIONS) if "all" in a.sections else a.sections
    for s in secs:
        print(f"\n===== {s} =====")
        save(s, SECTIONS[s](net, d, a))


if __name__ == "__main__":
    main()
