"""Supervised checks of the analysis' suggestions (worklog entry 34): the
ab-1 recipe (nnue_distill.py train: h256, mono 64/16, clip-w2 1.98,
min-p 20, AdamW 3e-3 one-cycle, batch 4096, a random symmetry per sample,
lambda 0.8 targets) on generations 41-44, with options:

    --extra NAMES   append rules features (cpp/analysis_features.cpp) as
                    inputs; they are symmetry-invariant scalars
    --init PT       warm start (as ab_loop) instead of a fresh network
    --hidden H, --steps S, --seed N

Reports MSE against the held-out sets' targets, by P band, appended to
runs/nnue-analysis/train.jsonl.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from features import symmetries  # noqa: E402
from nnue_analysis import OUT, load_data, tactics  # noqa: E402

DEV = "cuda"
from nnue_analysis import LINE_SHAPES  # noqa: E402

_M = torch.zeros(16, 34)
for _j, _s in enumerate(LINE_SHAPES):
    _M[_s, _j] = 1
LINE_M = (_M.to(DEV), _M.sum(0).to(DEV))


def _shape_orbits():
    """class of each of the 34 shapes under the 8 board symmetries"""
    space = symmetries()[2]
    key = {frozenset(s): j for j, s in enumerate(LINE_SHAPES)}
    cls = [-1] * 34
    c = 0
    for j, s in enumerate(LINE_SHAPES):
        if cls[j] >= 0:
            continue
        for k in range(8):
            cls[key[frozenset(int(space[k][q]) for q in s)]] = c
        c += 1
    return np.array(cls)


_cls = _shape_orbits()
LINE_POOL = torch.zeros(34, int(_cls.max()) + 1)
LINE_POOL[np.arange(34), _cls] = 1
LINE_POOL = LINE_POOL.to(DEV)
GENS = [f"{PIPE}/runs/ab-1/gen_{g}/data.npy" for g in (41, 42, 43, 44)]
TESTS = {"g43": f"{OUT}/heldout_g43.npy", "g44": f"{OUT}/heldout_g44.npy"}

# name -> (column of tactics(), scale) or a derived function
EXTRA = {
    "legal": lambda t: t[:, 0] / 48,
    "line": lambda t: t[:, 1].astype(np.float32),
    "making": lambda t: np.minimum(t[:, 2], 8) / 8,
    "win": lambda t: (t[:, 3] > 0).astype(np.float32),
    "blunders": lambda t: t[:, 4] / 48,
    "safe": lambda t: (t[:, 0] - t[:, 4]) / 48,
    "allblunder": lambda t: ((t[:, 4] == t[:, 0]) & (t[:, 0] > 0)).astype(
        np.float32
    ),
    "opplegal": lambda t: t[:, 5] / 48,
    "oppmaking": lambda t: np.minimum(t[:, 6], 8) / 8,
    "oppwin": lambda t: (t[:, 7] > 0).astype(np.float32),
}


def cached_tactics(name, x8):
    path = f"{OUT}/tactics_{name}.npy"
    if os.path.exists(path):
        t = np.load(path)
        if len(t) == len(x8):
            return t
    t0 = time.time()
    t = tactics(x8)
    np.save(path, t)
    print(
        f"tactics for {name}: {len(x8):,} rows, {time.time() - t0:.0f} s",
        flush=True,
    )
    return t


def crafted_scale(which):
    """Fixed per mode (the maximum over ab-1 gens 41-44), so a feature means
    the same across generations; saved on first use"""
    path = f"{OUT}/crafted_scale_{which}.npy"
    if not os.path.exists(path):
        from nnue_crafted import cached as crafted_cached

        x8, _ = load_window()
        ca = crafted_select(crafted_cached("window41_44", x8), which)
        np.save(path, np.maximum(ca.max(0), 1).astype(np.float32))
    return np.load(path)


def load_window_lam(gens, lam):
    rows = np.concatenate([np.load(p) for p in (gens or GENS)])
    exact = rows[:, 72]
    t = np.where(
        np.isfinite(exact), exact, lam * rows[:, 70] + (1 - lam) * rows[:, 71]
    ).astype(np.float32)
    keep = rows[:, 73] >= 20
    return rows[keep, :70].astype(np.uint8), t[keep]


def crafted_select(ab, which):
    a, b = ab
    parts = ([a] if "A" in which else []) + ([b] if "B" in which else [])
    return np.concatenate(parts, 1).astype(np.float32)


# Feature groups (columns of crafted mode "AB"), for --crafted-drop
CRAFTED_GROUPS = {
    "A_S_place": range(0, 21),
    "A_S_move": range(21, 42),
    "A_S_double": range(42, 45),
    "A_O_place": range(45, 66),
    "A_O_move": range(66, 87),
    "A_O_double": range(87, 90),
    "A_standing": range(90, 113),
    "B_S_making": range(113, 134),
    "B_S_tactics": range(134, 138),
    "B_O_making": range(138, 159),
    "B_O_tactics": range(159, 163),
    "B_breakers": range(163, 164),
}


def crafted_drop(ca, which, groups):
    """zero the named groups' columns (mode AB only), so the model never
    sees them; the input width is unchanged"""
    if not groups:
        return ca
    assert which == "AB", "--crafted-drop needs --crafted AB"
    ca = ca.copy()
    for g in groups:
        ca[:, list(CRAFTED_GROUPS[g])] = 0
    return ca


def extras(t, names):
    if not names:
        return np.zeros((len(t), 0), np.float32)
    return np.stack([EXTRA[n](t) for n in names], 1).astype(np.float32)


def line_features(x):
    """Per line shape (34) and top type (3): the shape is complete (all
    spaces topped by the type) and near (all but one, the last empty), from
    float inputs [n, 70] on the GPU; follows any board symmetry of x"""
    b = x[:, :64].reshape(-1, 16, 4)[:, :, :3] > 0
    top = torch.stack(
        [
            b[:, :, 0] & ~b[:, :, 1] & ~b[:, :, 2],
            b[:, :, 1] & ~b[:, :, 2],
            b[:, :, 2],
        ],
        2,
    ).float()
    empty = (~b.any(2)).float()
    M, n = LINE_M
    k = torch.einsum("bst,sl->btl", top, M)  # [n, 3, 34]
    e = (empty @ M)[:, None, :]
    complete = (k == n).float()
    near = ((k == n - 1) & (e == 1)).float()
    mode = os.environ.get("LINES_MODE", "all")
    if mode == "complete":
        return complete.flatten(1)  # 102
    if mode == "near":
        return near.flatten(1)  # 102
    if mode == "pooled":  # counts per symmetry class of shapes (7 x 3 x 2)
        P = LINE_POOL
        return torch.cat(
            [(complete @ P).flatten(1), (near @ P).flatten(1)], 1
        )  # 42
    if mode == "spaces":  # entry 03's input: space in a standing line, by type
        return ((complete @ M.T) > 0).float().flatten(1)  # 48
    return torch.cat([complete.flatten(1), near.flatten(1)], 1)  # 204


class Net(nn.Module):
    """Small (nnue_distill.py) with extra inputs after the 70; mono as
    there (extras are free, like board inputs)"""

    def __init__(self, n_in, hidden, mono_m=64, mono_m2=16, table=False):
        super().__init__()
        # --res-table: a learned value per reserve tuple (5^6), added
        # before the tanh; the network is the residual
        self.table = nn.Embedding(5**6, 1) if table else None
        if table:
            nn.init.zeros_(self.table.weight)
        self.register_buffer("pow5", 5 ** torch.arange(6))
        self.l1 = nn.Linear(n_in, hidden)
        self.l2 = nn.Linear(hidden, 32)
        self.l3 = nn.Linear(32, 1)
        self.m1, self.m2 = hidden - mono_m, 32 - mono_m2
        self.project()

    @torch.no_grad()
    def project(self):
        w1, w2, w3 = self.l1.weight, self.l2.weight, self.l3.weight
        m1, m2 = self.m1, self.m2
        if m1 == w1.shape[0]:  # mono off: only the int8 clip
            w2.clamp_(-1.98, 1.98)
            return
        w1[:m1, 64:70] = 0
        w1[m1:, 64:67].clamp_(min=0)
        w1[m1:, 67:70].clamp_(max=0)
        w2[:m2, m1:] = 0
        w2[m2:, m1:].clamp_(min=0)
        w3[:, m2:].clamp_(min=0)
        w2.clamp_(-1.98, 1.98)

    def forward(self, x):
        h = self.l1(x).clamp(0, 1)
        h = self.l2(h).clamp(0, 1)
        z = self.l3(h).squeeze(1)
        if self.table is not None:
            k = (torch.round(x[:, 64:70] * 4).long() * self.pow5).sum(1)
            z = z + self.table(k).squeeze(1)
        return torch.tanh(z)


def load_window(gens=None):
    rows = np.concatenate([np.load(p) for p in (gens or GENS)])
    exact = rows[:, 72]
    t = np.where(
        np.isfinite(exact), exact, 0.8 * rows[:, 70] + 0.2 * rows[:, 71]
    ).astype(np.float32)
    keep = rows[:, 73] >= 20
    return rows[keep, :70].astype(np.uint8), t[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--extra", default="")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default="")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--res-table", action="store_true")
    ap.add_argument("--mono-m", type=int, default=64)
    ap.add_argument("--mono-m2", type=int, default=16)
    ap.add_argument(
        "--crafted",
        default="",
        help="A, B or AB: crafted invariant features "
        "(nnue_crafted.py), scaled by their maximum",
    )
    ap.add_argument(
        "--gens",
        default="",
        help="comma-separated data.npy paths (default ab-1 41-44)",
    )
    ap.add_argument(
        "--init-same",
        default="",
        help="warm start from a model of this script (same "
        "inputs), e.g. the previous generation",
    )
    ap.add_argument("--lam", type=float, default=0.8)
    ap.add_argument(
        "--crafted-drop",
        default="",
        help="comma-separated CRAFTED_GROUPS to zero",
    )
    ap.add_argument(
        "--no-board",
        action="store_true",
        help="zero the 64 board inputs (reserves + extras only)",
    )
    ap.add_argument(
        "--lines",
        action="store_true",
        help="append line_features (204 inputs)",
    )
    a = ap.parse_args()
    names = [n for n in a.extra.split(",") if n]

    gens = [g for g in a.gens.split(",") if g]
    x8, target = (
        load_window(gens or None)
        if a.lam == 0.8
        else load_window_lam(gens or None, a.lam)
    )
    wname = (
        "window41_44"
        if not gens
        else "w_"
        + "_".join(
            os.path.basename(os.path.dirname(g)) + str(os.path.getsize(g))
            for g in gens
        )
    )
    tac = cached_tactics("window41_44", x8) if names else None
    ex = extras(tac, names) if names else np.zeros((len(x8), 0), np.float32)
    scale = None
    if a.crafted:
        from nnue_crafted import cached as crafted_cached

        drop = [g for g in a.crafted_drop.split(",") if g]
        ca = crafted_drop(
            crafted_select(crafted_cached(wname, x8), a.crafted),
            a.crafted,
            drop,
        )
        scale = crafted_scale(a.crafted)
        ex = np.concatenate([ex, ca / scale], 1)
    states = torch.from_numpy(x8).to(DEV)
    ext = torch.from_numpy(ex).to(DEV)
    tgt = torch.from_numpy(target).to(DEV)
    sym = torch.from_numpy(symmetries()[0]).to(DEV)

    torch.manual_seed(a.seed)
    nl = (
        line_features(torch.zeros(1, 70, device=DEV)).shape[1]
        if a.lines
        else 0
    )
    net = Net(
        70 + ex.shape[1] + nl, a.hidden, a.mono_m, a.mono_m2, a.res_table
    ).to(DEV)
    if a.init_same:
        net.load_state_dict(torch.load(a.init_same, map_location=DEV)["model"])
    if a.init:
        sd = torch.load(a.init, map_location=DEV)["model"]
        with torch.no_grad():
            net.l1.weight.zero_()
            net.l1.weight[:, :70] = sd["l1.weight"]
            for k in (
                "l1.bias",
                "l2.weight",
                "l2.bias",
                "l3.weight",
                "l3.bias",
            ):
                net.state_dict()[k].copy_(sd[k])
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05
    )
    g = torch.Generator(device=DEV).manual_seed(a.seed)
    board_off = torch.ones(70, device=DEV)
    board_off[:64] = 0
    t0 = time.time()
    for step in range(a.steps):
        idx = torch.randint(0, len(tgt), (4096,), device=DEV, generator=g)
        k = torch.randint(0, 8, (4096,), device=DEV, generator=g)
        x = torch.gather(states[idx], 1, sym[k]).float() * 0.25
        if a.no_board:
            x = x * board_off
        x = torch.cat(
            [x, ext[idx]] + ([line_features(x)] if a.lines else []), 1
        )
        loss = ((net(x) - tgt[idx]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        net.project()
        sched.step()
    result = {
        "tag": a.tag,
        "gens": gens,
        "init_same": a.init_same,
        "extra": names,
        "lines": a.lines and os.environ.get("LINES_MODE", "all"),
        "res_table": a.res_table,
        "crafted": a.crafted,
        "crafted_drop": a.crafted_drop,
        "no_board": a.no_board,
        "mono": [a.mono_m, a.mono_m2],
        "hidden": a.hidden,
        "steps": a.steps,
        "seed": a.seed,
        "init": a.init,
        "train_s": round(time.time() - t0, 1),
    }
    net.eval()
    with torch.no_grad():
        for tn, path in TESTS.items():
            d = load_data(path)
            d = {k: v[d["P"] >= 20] for k, v in d.items()}
            tt = (
                cached_tactics(f"heldout_{tn}_p20", d["x8"]) if names else None
            )
            xs = torch.from_numpy(d["x8"]).to(DEV).float() * 0.25
            xe = (
                torch.from_numpy(extras(tt, names)).to(DEV)
                if names
                else torch.zeros((len(xs), 0), device=DEV)
            )
            if a.crafted:
                ca = crafted_drop(
                    crafted_select(
                        crafted_cached(f"heldout_{tn}_p20", d["x8"]), a.crafted
                    ),
                    a.crafted,
                    drop,
                )
                xe = torch.cat([xe, torch.from_numpy(ca / scale).to(DEV)], 1)
            if a.no_board:
                xs = xs * board_off

            def feed(xk):
                return torch.cat(
                    [xk, xe] + ([line_features(xk)] if a.lines else []), 1
                )

            v8 = (
                torch.stack([net(feed(xs[:, sym[k]])) for k in range(8)], 1)
                .cpu()
                .numpy()
            )
            v = v8[:, 0]
            t = d["target"]
            result[f"{tn}_mse"] = float(np.mean((v - t) ** 2))
            result[f"{tn}_mse_sym8"] = float(np.mean((v8.mean(1) - t) ** 2))
            for lo, hi in ((20, 27), (28, 35), (36, 48)):
                m = (d["P"] >= lo) & (d["P"] <= hi)
                result[f"{tn}_P{lo}-{hi}"] = float(np.mean((v[m] - t[m]) ** 2))
    os.makedirs(OUT, exist_ok=True)
    torch.save(
        {"hidden": a.hidden, "extra": names, "model": net.state_dict()},
        f"{OUT}/model_{a.tag}.pt",
    )
    with open(f"{OUT}/train.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
