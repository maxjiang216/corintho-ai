import json
import sys
from pathlib import Path

import numpy as np
from oracle import advance, legal, sym

d = Path(__file__).parent
sys.path.insert(0, "pipeline/arch")
import features  # noqa: E402

features.LIB = str(d / "libcorintho_features.so")
R = Path("pipeline/runs")
xs = []
ns = []
for i in range(1, 6):
    r = R / f"solve-0/gen_{i}"
    z = np.load(r / "data.npz")
    x = z["states"]
    v = z["values"]
    p = z["policies"]
    legal_mask = np.unpackbits(z["legal"], 1, bitorder="little")
    meta = json.load(open(r / "samples/selfplay.json"))
    assert len(x) == meta["turns"] and np.isin(v, [-1, 0, 1]).all()
    assert (
        (p >= 0).all()
        and (abs(p.astype("f").sum(1) - 1) < 0.001).all()
        and not ((p > 0) & (legal_mask == 0)).any()
    )
    assert np.array_equal(
        legal_mask, features.features(x.astype("f") * 0.25)[0]
    )
    starts = np.where(~x[:, :64].any(1))[0]
    assert len(starts) == 25000 and (x[starts, 64:] == 4).all()
    last = np.r_[starts[1:], len(x)] - 1
    assert (p[last].max(1) == 1).all()
    end = []
    for row, m in zip(x[last].tolist(), p[last].argmax(1).tolist()):
        b = [
            sum((row[j + t] // 4) << t for t in range(3))
            for j in range(0, 64, 4)
        ]
        ids, lines = legal(*advance(b, row[3:64:4].index(4), row[64:], m))
        assert not ids
        end.append(int(bool(lines)))
    assert np.array_equal(end, v[last])
    assert np.all((v[:-1] == -v[1:]) | np.isin(np.arange(len(x) - 1), last))
    print(
        i,
        len(x),
        len(starts),
        "score",
        0.5 + v[starts].mean() / 2,
        "reported",
        meta["first_player_score"],
        "onehot",
        (p.max(1) == 1).sum(),
        "draws",
        25000 - sum(end),
        "seed",
        meta["seed"],
    )
    ns.append(len(x))
    xs.append(x)
x = np.concatenate(xs[1:])
v5 = np.load(d / "val5.npy")
v4 = np.load(d / "val4.npy") - ns[0]
starts = np.flatnonzero(~x[:, :64].any(1))
g = np.searchsorted(starts, v5, "right") - 1
print(
    "validation",
    len(v5),
    "games",
    len(np.unique(g)),
    "val-only games",
    np.sum(
        np.bincount(g, minlength=len(starts)) == np.diff(np.r_[starts, len(x)])
    ),
    "in previous train pool",
    ((v5 < sum(ns[1:4])) & ~np.isin(v5, v4)).sum(),
    "dropped/epoch",
    (len(x) - len(v5)) % 4096,
)
S, _ = sym()


def packed(x):
    b = np.packbits(x[:, :64] != 0, axis=1)
    return np.ascontiguousarray(b).view(">u8").ravel().astype("uint64")


h = packed(x)


def dup(h):
    r = x[:, 64:].astype("uint32") @ (5 ** np.arange(6, dtype="uint32"))
    keys = np.rec.fromarrays([h, r]).view("V12").ravel()
    train = np.ones(len(h), bool)
    train[v5] = False
    return np.isin(keys[v5], keys[train]).sum()


print("exact dup", dup(h))
for s in S[1:]:
    for j in range(0, len(x), 100000):
        a = slice(j, j + 100000)
        h[a] = np.minimum(h[a], packed(x[a][:, s]))
print("D4 dup", dup(h))
t = np.load(R / "nnue/targets.npz")
X = t["states"]
V = t["target"]
H = t["horizon"]
off = 0
for i in range(1, 6):
    r = R / f"relabel-27/gen_{i}"
    z = np.load(r / "data.npz")
    x = z["states"]
    v = z["values"]
    p = z["policies"]
    meta = json.load(open(r / "samples/selfplay.json"))
    sl = slice(off, off + len(x))
    off += len(x)
    assert np.array_equal(X[sl], x)
    h = 2 * x[:, 64:].sum(1) + (
        x[:, :64].reshape(-1, 16, 4)[:, :, :3].sum(2) > 0
    ).sum(1)
    assert np.array_equal(h, H[sl]) and np.array_equal(
        V[sl][h <= 27], v[h <= 27]
    )
    print(
        "relabel",
        i,
        meta["solves_capped"],
        meta["solves"],
        (h <= 27).sum(),
        "onehot",
        (p.max(1) == 1).sum(),
        meta["seed"],
    )
assert off == len(X)
print("distill exact", sum(H <= 27), "total", off)
