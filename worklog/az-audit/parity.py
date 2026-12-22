import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "pipeline/arch")
import export
import features

d = Path(__file__).parent
features.LIB = str(d / "libcorintho_features.so")
x = np.fromfile(d / "states", "f").reshape(-1, 70)
mask = features.features(x)[0]
with torch.no_grad():
    net = export.load("pipeline/runs/solve-0/gen_5/net.pt")
    v, logits = net(torch.from_numpy(x))
    p = logits.masked_fill(~torch.from_numpy(mask), -1e9).softmax(1).numpy()
for name in ["cuda", "trt"]:
    a = np.fromfile(d / name, "f").reshape(-1, 97 * 8192)
    w = a[:, :8192].reshape(-1)
    q = a[:, 8192:].reshape(-1, 96)
    assert np.isfinite(a).all()
    q[~mask] = 0
    mass = q.sum(1)
    print(name, "mass", mass.min(), "zero", (mass == 0).sum())
    idx = np.where(mass == 0)[0]
    print(
        "zero ids",
        np.random.default_rng(42).choice(747638, 32768, replace=False)[idx],
        "legal counts",
        mask[idx].sum(1),
    )
    q /= np.maximum(mass[:, None], 1e-30)
    for err in [abs(w - v.numpy()), abs(q - p).max(1)[mass > 0]]:
        print(err.mean(), np.quantile(err, [0.99, 1]))
    print("topdiff", ((p.argmax(1) != q.argmax(1)) & (mass > 0)).sum())
