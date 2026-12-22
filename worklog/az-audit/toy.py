from pathlib import Path

import numpy as np

d = Path(__file__).parent
r = np.random.default_rng(42)
t = np.load("pipeline/runs/nnue/test.npz")
ix = t["exact_idx"]
v = t["exact"]
sel = np.concatenate(
    [r.choice(np.where(v == a)[0], 64, replace=False) for a in [-1, 1]]
)
z = np.load("pipeline/runs/solve-0b/gen_5/data.npz")
x = z["states"]
assert np.array_equal(x, t["states"])
for mode in ["true", "shuf"]:
    arr = {k: z[k][ix[sel]] for k in ["states", "policies", "lines", "legal"]}
    arr = {k: np.tile(a, (17, 1)) for k, a in arr.items()}
    y = np.tile(v[sel], 17)
    if mode == "shuf":
        r.shuffle(y[:-128])
    np.savez(
        d / f"{mode}.npz",
        **arr,
        values=y,
        source=np.repeat([0, 1], [2048, 128]),
        dirs=["train", "probe"],
    )
