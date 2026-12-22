import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from oracle import advance, legal, start, state, sym

sys.path.insert(0, "pipeline/arch")
import features
import sup

d = Path(__file__).parent
features.LIB = str(d / "libcorintho_features.so")
turns = defaultdict(list)
chunks = []
seen_slots = set()
reused = 0
for line in open(d / "trace"):
    if line.startswith("C "):
        chunks.append(list(map(int, line.split()[1:])))
    if not line.startswith("T "):
        continue
    _, s, g, slot, t, u, k, n, stats, m = line.strip().split(" ")
    if t == "0" and (s, slot) in seen_slots:
        reused += 1
    seen_slots.add((s, slot))
    turns[int(s), int(g)].append(
        (int(t), int(slot), int(u), int(k), int(n), stats, int(m))
    )
meta = json.load(open(d / "fresh/selfplay.json"))
assert len(turns) == meta["games"] and sorted(c[0] for c in chunks) == list(
    range(meta["seed"], meta["seed"] + meta["chunks"])
)
N = meta["turns"]
S, M = sym()
assert all(np.array_equal(a, b) for a, b in zip([S, M], features.symmetries()))
X = np.zeros((N, 70), "B")
V = np.zeros(N, "f")
P = np.zeros((N, 96), "f")
L = np.zeros_like(P, bool)
i = 0
counts = Counter()
games = []
scores = []
fixtures = {}
for s, ng, nt in chunks:
    first = i
    for g in range(ng):
        rows = turns[s, g]
        pos = start()
        base = i
        path = []
        last = -1
        for j, (t, slot, u, k, n, stats, m) in enumerate(rows):
            assert (t, u) == (j, j % 2)
            if j and last != slot:
                counts["moves between slots"] += 1
            if j == 0 and slot != g:
                counts["opening slot differs from index"] += 1
            last = slot
            ids, lines = legal(*pos)
            assert len(ids) == n and m in ids, (s, g, t, m, ids)
            counts["forced"] += n == 1
            counts["overlap"] += len(lines) > 1
            counts["four"] += any(len(a) == 4 for a, b, c in lines)
            X[i] = state(*pos)
            L[i, ids] = True
            vis = {}
            ev = {}
            for item in filter(None, stats.split(",")):
                a, b, c = item.split(":")
                a = int(a)
                b = int(b)
                assert a in ids
                if b > 0:
                    vis[a] = b
                    ev[a] = float(c)
            if not k and t < 6 and vis:
                for a in vis:
                    P[i, a] = np.float32(vis[a]) * np.float32(
                        1 / sum(vis.values())
                    )
            else:
                P[i, m] = 1
                if not k and vis:
                    tied = [a for a in vis if vis[a] == max(vis.values())]
                    assert m in tied
                    if min(ev[a] for a in tied) < ev[m]:
                        counts["wrong tie"] += 1
                        fixtures.setdefault(
                            "tie", (s, g, t, m, tied, [ev[a] for a in tied])
                        )
                if not k and not vis:
                    counts["fallback"] += 1
                if not k and len(vis) > 1:
                    counts["hard multi"] += 1
            assert P[i, m] > 0
            pos = advance(*pos, m)
            path.append(m)
            i += 1
        ids, lines = legal(*pos)
        assert not ids
        q = int(bool(lines))
        scores.append(q * (-1) ** (len(rows) - 1))
        V[base:i] = [q * (-1) ** j for j in reversed(range(len(rows)))]
        counts["draw" if not q else "decisive"] += 1
        fixtures.setdefault("win" if q else "draw", path)
        games.append(path)
    assert i - first == nt
assert i == N
print(
    counts,
    "opening on previously observed slot",
    reused,
    fixtures,
    "first",
    np.mean(scores) / 2 + 0.5,
    meta["first_player_score"],
    flush=True,
)
json.dump(games, open(d / "games.json", "w"))
X.tofile(d / "x")
np.packbits(L, 1, bitorder="little").tofile(d / "l")
z = np.load(d / "fresh.npz")


def check(x, v, p, mask):
    assert np.array_equal(x, X)
    assert np.array_equal(v, V)
    assert np.array_equal(p, P.astype("e"))
    assert np.array_equal(mask, np.packbits(L, 1, bitorder="little"))


x, v, p, mask = [z[k] for k in ["states", "values", "policies", "legal"]]
check(x, v, p, mask)
for kind in ["flip", "other", "swap", "drop"]:
    a = v.copy()
    b = p.copy()
    j = np.flatnonzero(v != 0)[0]
    if kind == "flip":
        a[j] *= -1
    if kind == "other":
        a[j] = v[
            next(
                t
                for t in np.where(v == -v[j])[0]
                if t > 50 and X[t, :64].sum() == 0
            )
        ]
    if kind == "swap":
        hi, lo = b[j].argmax(), b[j, 48:].argmin() + 48
        b[j, [hi, lo]] = b[j, [lo, hi]]
    try:
        check(x[:-1] if kind == "drop" else x, a, b, mask)
    except AssertionError:
        print("rejected", kind)
    else:
        raise ValueError(kind)
A, B, C = [
    np.load(d / f"fresh/{k}.npy", mmap_mode="r")
    for k in ["states", "values", "policies"]
]
data = sup.Data(str(d / "fresh.npz"), "cpu", None, False)
for k in range(8):
    for lo in range(0, N, 20000):
        h = slice(lo, min(lo + 20000, N))
        idx = torch.arange(N)[h]
        xx, vv, pp, ll = data.batch(idx, torch.full_like(idx, k))
        assert np.array_equal(xx, A[k::8][h]) and np.array_equal(
            xx.numpy() * 4, X[h][:, S[k]]
        )
        assert np.array_equal(vv, B[k::8, 0][h]) and np.array_equal(vv, V[h])
        assert np.array_equal(C[k::8][h], P[h][:, M[k]]) and np.array_equal(
            pp, p[h][:, M[k]]
        )
        assert np.array_equal(ll, L[h][:, M[k]]) and np.array_equal(
            ll, features.features(xx.numpy())[0]
        )
        assert all(
            torch.isfinite(t) for t in sup.losses(vv, pp, vv, pp, ll, True)
        )
print(
    "sym passed",
    N * 8,
    "swapped masks differing",
    np.any(L[:, M[2]] != L[:, M[6]], 1).sum(),
    "swapped policies differing",
    np.any(P[:, M[2]] != P[:, M[6]], 1).sum(),
    "max mass err",
    abs(p.astype("f").sum(1) - 1).max(),
)
