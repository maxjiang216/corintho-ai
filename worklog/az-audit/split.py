import sys
from pathlib import Path

import numpy as np
import torch

d = Path(__file__).parent
sys.path.insert(0, "pipeline/arch")
import export  # noqa: E402
import sup  # noqa: E402

root = Path("pipeline/runs/solve-0")
for g in [4, 5]:
    n = sum(
        len(np.load(root / f"gen_{j}/data.npz")["values"])
        for j in range(g - 3, g + 1)
    )
    order = torch.randperm(
        n,
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(g + 1),
    )
    np.save(d / f"val{g}", order[: int(0.02 * n)].sort()[0].cpu().numpy())
a = sup.Data(
    [str(root / f"gen_{j}/data.npz") for j in range(2, 6)], "cuda", None, False
)
net = export.load(root / "gen_5/net.pt").cuda()
torch.backends.cuda.matmul.allow_tf32 = False
print(
    sup.evaluate(net, a, torch.tensor(np.load(d / "val5.npy"), device="cuda"))
)
