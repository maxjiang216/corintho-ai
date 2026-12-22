import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from oracle import advance, legal, moves, start, state

sys.path.insert(0, "pipeline/arch")
import export

d = Path(__file__).parent
R = Path("pipeline/runs")


def square(i):
    return "abcd"[i % 4] + str(4 - i // 4)


names = [
    ("BCA"[a - 16] + square(b))
    if a >= 16
    else (square(a) + {1: "R", -1: "L", 4: "D", -4: "U"}[b - a])
    for a, b in moves
]
for g in range(1, 6):
    path = R / f"solve-0/gen_{g}"
    z = np.load(path / "data.npz")
    x = z["states"]
    v = z["values"]
    p = z["policies"]
    o = 0
    starts = np.where(~x[:, :64].any(1))[0]
    print(
        g,
        "parity score",
        (1 + v[starts][::2].mean() / 2 - v[starts][1::2].mean() / 2) / 2,
        "opening most common",
        np.bincount(
            x[starts + 1, :64]
            .reshape(-1, 16, 4)[:, :, :3]
            .reshape(-1, 48)
            .argmax(1)
        ).max(),
    )
    pos = None
    for i in range(50):
        raw = (path / f"samples/game_{i}.txt").read_text()
        mov = [names.index(m) for m in re.findall("CHOSE MOVE (.{3})", raw)]
        s = start()
        for j, m in enumerate(mov):
            if not j:
                found = list(
                    np.where((x[starts + 1] == state(*advance(*s, m))).all(1))[
                        0
                    ]
                )
            if j > 0:
                found = [
                    a
                    for a in found
                    if np.array_equal(x[starts[a] + j], state(*s))
                    and p[starts[a] + j, m] > 0
                ]
            assert m in legal(*s)[0]
            s = advance(*s, m)
        ids, lines = legal(*s)
        assert not ids
        assert (
            ("GAME IS DRAWN" in raw)
            if not lines
            else (f"PLAYER {2 - len(mov) % 2} WON" in raw)
        )
        assert len(found) > 0
        if i == 0:
            print("log first match at", found[:10])
        if i:
            assert pos + i in found
        else:
            pos = found[0]
        o += len(mov)
    print("logs", o)
with torch.no_grad():
    t = np.load(R / "nnue/targets.npz")
    x = t["states"]
    y = t["target"]
    h = t["horizon"]
    pick = np.random.default_rng(42).choice(
        np.where(h > 27)[0], 8192, replace=False
    )
    net = export.load(R / "solve-0/gen_5/net.pt")
    v = net(torch.tensor(x[pick]).float() / 4)[0].numpy()
    print("teacher max", abs(v - y[pick]).max())
    pick = np.random.default_rng(42).choice(
        np.where(h <= 27)[0], 512, replace=False
    )
    with open(d / "exact", "w") as f:
        for a, b in zip(x[pick], y[pick]):
            print(int(b), *a, file=f)
for name in [
    "solve-0",
    "solve-0b",
    "solve-27",
    "solve-line",
    "relabel-27",
    "loop-1",
    "night-1",
    "night-2",
    "full-2",
]:
    files = list((R / name).glob("*/*/test.json"))
    sp = [
        json.load(open(f)) for f in (R / name).glob("*/samples*/selfplay.json")
    ]
    print(
        name,
        "test",
        len(files),
        "sp",
        len(sp),
        "caps",
        sum(a.get("solves_capped", 0) for a in sp),
        "unknown",
        sum(a.get("solve_unknown_games", 0) for a in sp),
        "unknown field",
        sum("solve_unknown_games" in a for a in sp),
    )
