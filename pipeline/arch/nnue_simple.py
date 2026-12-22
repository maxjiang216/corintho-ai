"""How simple can the evaluation be? (worklog entry 34, the developer's
hunch that Corintho's evaluation is simple because the game is tactical.)

Models, all with a tanh output and a learned reserve table (5^6, added
before the tanh), trained like nnue_feature_train.py (gens 41-44, P >= 20,
a random symmetry per sample, lambda-0.8 targets):

    table       the reserve table alone
    linear      + a weight per input bit (64 board bits)
    linlines    + a weight per line-shape feature (204)
    ntuple8     + per line shape (34), a learned value for the joint state of
                its spaces, a space being top type x frozen (8 states:
                8^3 / 8^4 entries per shape)
    ntuple16    as ntuple8, a space being its stack (b, c, C) x frozen (16)
    ntuple8l    ntuple8 + linlines
    mlpH        nnue_feature_train's network, H hidden units, line inputs

    python arch/nnue_simple.py MODEL [--hidden H] [--steps S] [--seed N]

Appends to runs/nnue-analysis/simple.jsonl: MSE vs target (heldout g43,
g44) and vs gen 44's own value (fidelity).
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
from nnue_analysis import LINE_SHAPES, OUT
from nnue_analysis import Net as Gen44  # noqa: E402
from nnue_analysis import inputs, load_data, load_net
from nnue_feature_train import line_features  # noqa: E402
from nnue_feature_train import DEV, TESTS, load_window

POW5 = torch.tensor([5**i for i in range(6)], device=DEV)


def reserve_key(x):
    return (torch.round(x[:, 64:70] * 4).long() * POW5).sum(1)


class Simple(nn.Module):
    def __init__(self, kind, hidden=32, n_crafted=0):
        super().__init__()
        self.kind = kind
        # --crafted: a linear term on the crafted invariant features, passed
        # as columns after the 70 inputs
        self.crafted = (
            nn.Linear(n_crafted, 1, bias=False) if n_crafted else None
        )
        if self.crafted is not None:
            nn.init.zeros_(self.crafted.weight)
        self.table = nn.Embedding(5**6, 1)
        nn.init.zeros_(self.table.weight)
        self.bias = nn.Parameter(torch.zeros(1))
        n_lin = {"linear": 64, "linlines": 64 + 204, "ntuple8l": 64 + 204}
        self.lin = (
            nn.Linear(n_lin[kind], 1, bias=False) if kind in n_lin else None
        )
        if self.lin is not None:
            nn.init.zeros_(self.lin.weight)
        if kind.startswith("ntuple"):
            k = 16 if kind == "ntuple16" else 8
            self.k = k
            sizes = [k ** len(s) for s in LINE_SHAPES]
            self.register_buffer(
                "offset",
                torch.tensor(np.r_[0, np.cumsum(sizes)[:-1]], device=DEV),
            )
            self.tuples = nn.Embedding(int(sum(sizes)), 1)
            nn.init.zeros_(self.tuples.weight)
            # shapes padded to 4 spaces; pad index -1 -> state 0, power 0
            sp = np.full((34, 4), 0)
            pw = np.zeros((34, 4), np.int64)
            for j, s in enumerate(LINE_SHAPES):
                sp[j, : len(s)] = s
                pw[j, : len(s)] = k ** np.arange(len(s))
            self.register_buffer("sp", torch.tensor(sp, device=DEV))
            self.register_buffer("pw", torch.tensor(pw, device=DEV))
        if kind == "mlp":
            self.mlp = nn.Sequential(
                nn.Linear(70 + 204, hidden),
                nn.Hardtanh(0, 1),
                nn.Linear(hidden, 32),
                nn.Hardtanh(0, 1),
                nn.Linear(32, 1),
            )

    def space_states(self, x):
        b = (x[:, :64].reshape(-1, 16, 4) > 0).long()
        if self.k == 16:
            return (
                b[:, :, 0] + 2 * b[:, :, 1] + 4 * b[:, :, 2] + 8 * b[:, :, 3]
            )
        top = torch.where(
            b[:, :, 2] > 0,
            3,
            torch.where(b[:, :, 1] > 0, 2, torch.where(b[:, :, 0] > 0, 1, 0)),
        )
        return top + 4 * b[:, :, 3]

    def forward(self, x):
        if self.crafted is not None:
            x, c = x[:, :70], x[:, 70:]
        z = self.table(reserve_key(x)).squeeze(1) + self.bias
        if self.crafted is not None:
            z = z + self.crafted(c).squeeze(1)
        if self.kind == "mlp":
            return torch.tanh(
                z + self.mlp(torch.cat([x, line_features(x)], 1)).squeeze(1)
            )
        if self.lin is not None:
            f = x[:, :64]
            if self.kind != "linear":
                f = torch.cat([f, line_features(x)], 1)
            z = z + self.lin(f).squeeze(1)
        if self.kind.startswith("ntuple"):
            st = self.space_states(x)  # [n, 16]
            idx = (st[:, self.sp] * self.pw).sum(2) + self.offset  # [n, 34]
            z = z + self.tuples(idx).squeeze(2).sum(1)
        return torch.tanh(z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--crafted", default="")
    a = ap.parse_args()
    x8, target = load_window()
    ex = np.zeros((len(x8), 0), np.float32)
    if a.crafted:
        from nnue_crafted import cached as crafted_cached
        from nnue_feature_train import crafted_select

        ex = crafted_select(crafted_cached("window41_44", x8), a.crafted)
        scale = np.maximum(ex.max(0), 1).astype(np.float32)
        ex = ex / scale
    ext = torch.from_numpy(ex).to(DEV)
    states = torch.from_numpy(x8).to(DEV)
    tgt = torch.from_numpy(target).to(DEV)
    sym = torch.from_numpy(symmetries()[0]).to(DEV)
    torch.manual_seed(a.seed)
    net = Simple(a.kind, a.hidden, ex.shape[1]).to(DEV)
    params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05
    )
    g = torch.Generator(device=DEV).manual_seed(a.seed)
    t0 = time.time()
    for step in range(a.steps):
        idx = torch.randint(0, len(tgt), (4096,), device=DEV, generator=g)
        k = torch.randint(0, 8, (4096,), device=DEV, generator=g)
        x = torch.gather(states[idx], 1, sym[k]).float() * 0.25
        x = torch.cat([x, ext[idx]], 1)
        loss = ((net(x) - tgt[idx]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    tag = (
        a.kind
        + (str(a.hidden) if a.kind == "mlp" else "")
        + (f"+{a.crafted}" if a.crafted else "")
    )
    res = {
        "model": tag,
        "params": params,
        "steps": a.steps,
        "seed": a.seed,
        "train_s": round(time.time() - t0, 1),
    }
    g44 = Gen44(load_net(f"{PIPE}/runs/ab-1/gen_44/net.pt"))
    net.eval()
    with torch.no_grad():
        for tn, path in TESTS.items():
            d = load_data(path)
            m = d["P"] >= 20
            xs = torch.from_numpy(inputs(d)[m]).to(DEV)
            if a.crafted:
                ca = crafted_select(
                    crafted_cached(f"heldout_{tn}_p20", d["x8"][m]), a.crafted
                )
                xs = torch.cat([xs, torch.from_numpy(ca / scale).to(DEV)], 1)
            v = (
                torch.cat(
                    [net(xs[i : i + 65536]) for i in range(0, len(xs), 65536)]
                )
                .cpu()
                .numpy()
            )
            t = d["target"][m]
            ref = g44.value(inputs(d)[m])
            res[f"{tn}_mse"] = float(np.mean((v - t) ** 2))
            res[f"{tn}_g44_mse"] = float(np.mean((ref - t) ** 2))
            res[f"{tn}_fidelity"] = float(np.mean((v - ref) ** 2))
            for lo, hi in ((20, 27), (28, 35), (36, 48)):
                mm = (d["P"][m] >= lo) & (d["P"][m] <= hi)
                res[f"{tn}_P{lo}-{hi}"] = float(np.mean((v[mm] - t[mm]) ** 2))
    with open(f"{OUT}/simple.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
