"""What does the best crafted model still get wrong? (worklog entry 34)

    python arch/nnue_motifs.py [TAG]     # default c_h256_AB

On the held-out sets (ab-1 gens 43 and 44, P >= 20), with the model's
value averaged over the 8 symmetries:

1. noise floor: positions that occur more than once (up to symmetry) with
   different targets; the pooled within-position variance of the target is
   error no evaluator can remove
2. learnable residual: gradient-boosted trees (LightGBM, from $PYLIB) on the
   residual, from cell states, reserves, the crafted features and the
   tactics counts; trained on gen 43, R^2 on gen 44
3. motifs: every pair of cells with their stack states (up to symmetry),
   mean residual where the pair occurs, ranked by t; and the residual by
   reserve count (the last piece of a type)

Writes runs/nnue-analysis/motifs_TAG.json and prints a summary.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import symmetries  # noqa: E402
from nnue_analysis import OUT, load_data  # noqa: E402
from nnue_crafted import cached as crafted_cached  # noqa: E402
from nnue_feature_train import crafted_scale  # noqa: E402
from nnue_feature_train import cached_tactics, crafted_select

TAG = sys.argv[1] if len(sys.argv) > 1 else "c_h256_AB"
STACK = ["empty", "b", "c", "bc", "C", "bC", "cC", "bcC"]


def model_value(tag, x8, ca):
    rec = None
    for line in open(f"{OUT}/train.jsonl"):
        r = json.loads(line)
        if r["tag"] == tag:
            rec = r
    sd = torch.load(f"{OUT}/model_{tag}.pt", map_location="cpu")["model"]
    w = {k: v.float() for k, v in sd.items()}
    sym = symmetries()[0]
    mode = rec.get("crafted", "")
    if mode:  # ca: all 164 (mode AB) columns; select and drop as trained
        from nnue_feature_train import crafted_drop

        cm = ca[:, :113] if mode == "A" else ca[:, 113:] if mode == "B" else ca
        drop = [g for g in rec.get("crafted_drop", "").split(",") if g]
        cm = crafted_drop(cm, mode, drop)
        c = torch.from_numpy(cm / crafted_scale(mode))
    else:
        c = torch.zeros((len(x8), 0))
    out = np.zeros(len(x8), np.float32)
    with torch.no_grad():
        for k in range(8):
            x = torch.from_numpy(x8[:, sym[k]].astype(np.float32) * 0.25)
            if rec.get("no_board"):
                x[:, :64] = 0
            h = torch.cat([x, c], 1) @ w["l1.weight"].T + w["l1.bias"]
            h = h.clamp(0, 1) @ w["l2.weight"].T + w["l2.bias"]
            v = h.clamp(0, 1) @ w["l3.weight"].T + w["l3.bias"]
            out += torch.tanh(v[:, 0]).numpy() / 8
    return out


def canonical_keys(x8):
    """a 64-bit hash of each position's smallest symmetric copy (random
    weights, wrapping arithmetic; collisions negligible at 200k rows)"""
    sym = symmetries()[0]
    w = np.random.default_rng(0).integers(0, 2**63, 70, dtype=np.uint64)
    h = np.stack(
        [(x8[:, sym[k]].astype(np.uint64) * w).sum(1) for k in range(8)], 1
    )
    return h.min(1)


def noise_floor(d):
    keys = canonical_keys(d["x8"])
    _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    m = (cnt[inv] > 1) & ~d["solved"]
    t, g = d["target"][m], inv[m]
    mean = np.bincount(g, t) / np.maximum(np.bincount(g), 1)
    n = np.bincount(g)
    groups = np.sum(n > 0)
    within = np.sum((t - mean[g]) ** 2) / max(len(t) - groups, 1)
    return {
        "rows_in_repeats": int(m.sum()),
        "positions": int(groups),
        "within_var": float(within),
        "P_median": float(np.median(d["P"][m])) if m.any() else None,
    }


def cell_states(x8):
    b = (x8[:, :64].reshape(-1, 16, 4) > 0).astype(np.int64)
    return b[:, :, 0] + 2 * b[:, :, 1] + 4 * b[:, :, 2] + 8 * b[:, :, 3]


def pair_motifs(st, r, top=25, min_count=300):
    """mean residual per (cell i, state a, cell j, state b) up to symmetry"""
    space = symmetries()[2]
    n = len(r)
    oh = np.zeros((n, 16, 16), np.float32)
    oh[np.arange(n)[:, None], np.arange(16)[None, :], st] = 1
    sums, cnts = {}, {}
    rv = r.astype(np.float32)
    for i in range(16):
        for j in range(i + 1, 16):
            s = np.einsum("n,na,nb->ab", rv, oh[:, i], oh[:, j])
            c = np.einsum("na,nb->ab", oh[:, i], oh[:, j])
            for a in range(16):
                for b in range(16):
                    if c[a, b] == 0:
                        continue
                    key = min(
                        tuple(
                            sorted(
                                ((int(space[k][i]), a), (int(space[k][j]), b))
                            )
                        )
                        for k in range(8)
                    )
                    sums[key] = sums.get(key, 0) + s[a, b]
                    cnts[key] = cnts.get(key, 0) + c[a, b]
    sd = r.std()
    rows = []
    for key, c in cnts.items():
        if c < min_count:
            continue
        mean = sums[key] / c
        rows.append((mean / sd * np.sqrt(c), mean, int(c), key))
    rows.sort(key=lambda z: -abs(z[0]))

    def name(cell, s):
        return f"{STACK[s & 7]}{'*' if s & 8 else ''}@{cell // 4}{cell % 4}"

    return [
        {
            "t": round(float(t), 1),
            "mean_resid": round(float(m), 4),
            "count": c,
            "pattern": f"{name(*k[0])} + {name(*k[1])}",
        }
        for t, m, c, k in rows[:top]
    ]


def reserve_table(x8, r):
    out = {}
    for side, off in (("S", 64), ("O", 67)):
        for t, nm in enumerate(("base", "column", "capital")):
            v = x8[:, off + t]
            out[f"{side} {nm}"] = {
                int(k): [
                    round(float(r[v == k].mean()), 4),
                    int((v == k).sum()),
                ]
                for k in np.unique(v)
            }
    return out


def learnable(parts, r):
    sys.path.insert(0, os.environ.get("PYLIB", ""))
    import lightgbm as lgb

    (f43, r43), (f44, r44) = parts
    m = lgb.LGBMRegressor(
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        verbose=-1,
    )
    m.fit(f43, r43)
    p = m.predict(f44)
    r2 = 1 - np.mean((r44 - p) ** 2) / np.var(r44)
    return float(r2), m.feature_importances_


def main():
    from nnue_crafted import feature_names

    an, bn = feature_names()
    res = {"tag": TAG}
    parts, all_r, all_st, all_x8 = [], [], [], []
    for g in (43, 44):
        d = load_data(f"{OUT}/heldout_g{g}.npy")
        res[f"noise_g{g}"] = noise_floor(d)
        m = d["P"] >= 20
        d = {k: v[m] for k, v in d.items()}
        ca = crafted_select(crafted_cached(f"heldout_g{g}_p20", d["x8"]), "AB")
        v = model_value(TAG, d["x8"], ca)
        r = d["target"] - v
        res[f"mse_g{g}"] = float(np.mean(r**2))
        tac = cached_tactics(f"heldout_g{g}_p20", d["x8"]).astype(np.float32)
        st = cell_states(d["x8"])
        feats = np.concatenate(
            [st, d["x8"][:, 64:70], ca, tac, d["P"][:, None]], 1
        ).astype(np.float32)
        parts.append((feats, r))
        all_r.append(r)
        all_st.append(st)
        all_x8.append(d["x8"])
    names = (
        [f"cell{i}" for i in range(16)]
        + [f"res {s}{t}" for s in "SO" for t in "bcC"]
        + an
        + bn
        + [f"tac{i}" for i in range(parts[0][0].shape[1] - 16 - 6 - 164 - 1)]
        + ["P"]
    )
    r2, imp = learnable(parts, None)
    res["lgbm_resid_r2_g44"] = r2
    order = np.argsort(-imp)[:25]
    res["lgbm_top"] = [[names[i], int(imp[i])] for i in order]
    r, st, x8 = (np.concatenate(z) for z in (all_r, all_st, all_x8))
    res["reserves"] = reserve_table(x8, r)
    res["pairs"] = pair_motifs(st, r)
    with open(f"{OUT}/motifs_{TAG}.json", "w") as f:
        json.dump(res, f, indent=1)
    print(
        json.dumps(
            {k: v for k, v in res.items() if k not in ("pairs", "reserves")},
            indent=1,
        )
    )
    for p in res["pairs"]:
        print(p)


if __name__ == "__main__":
    main()
