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
legal_mask = features.features(x)[0]
V = []
T = []
with torch.no_grad():
    for i in range(6):
        a = np.fromfile(d / f"archive{i}/out", "f").reshape(-1, 97 * 8192)
        q = a[:, 8192:].reshape(-1, 96)
        T.append(a[:, :8192].reshape(-1))
        ck = torch.load(
            f"pipeline/runs/solve-0/gen_{i}/net.pt",
            weights_only=False,
            map_location="cpu",
        )
        print(
            i,
            "init",
            ck["args"].get("init"),
            "zero",
            ((q * legal_mask).sum(1) == 0).sum(),
        )
        net = export.load(f"pipeline/runs/solve-0/gen_{i}/net.pt")
        V.append(net(torch.from_numpy(x))[0].numpy())
print(abs(np.array(V)[:, None, :] - np.array(T)[None, :, :]).mean(2))
