import hashlib
from pathlib import Path

import numpy as np

R = Path("pipeline/runs")
for path in [R / "night-1/it4/data.npz", R / "night-2/it1/data.npz"]:
    z = np.load(path)
    src = z["source"]
    x = z["states"]
    v = z["values"]
    p = z["policies"]
    print(path, len(src), z["dirs"][-1])
    if "night-1" in str(path):
        start = np.where(~x[:, :64].any(1))[0]
        ends = np.r_[start[1:], len(x)]
        seen = set()
        seen1 = set()
        total = 0
        for a, b in zip(start, ends):
            if src[a] < 4:
                continue
            h = hashlib.sha256(x[a:b])
            h.update(v[a:b])
            h.update(p[a:b])
            k = h.digest()
            if a == start[-25000]:
                print("train current", len(seen), "of", 225000)
            if src[a] == 13 and k in seen:
                total += 1
            if src[a] < 13:
                seen.add(k)
            seen1.add(k)
        print("all", len(seen1), "overlap val games", total, "of", 25000)
    # exact, all bytes incl training targets
    val = src == src.max()

    def ids(x, v, p):
        for a in range(0, len(x), 40000):
            s = slice(a, a + 40000)
            arr = np.concatenate(
                [x[s], v[s, None].view("B"), p[s].view("B")], 1
            )
            yield from (
                hashlib.blake2b(i, digest_size=16).digest() for i in arr
            )

    keys = np.fromiter(ids(x, v, p), dtype="V16", count=len(src))
    print(
        "val",
        sum(val),
        "full identical train row",
        np.isin(keys[val], keys[~val]).sum(),
        "unique rows all last 10",
        len(np.unique(keys[src > src.max() - 10])),
        sum(src > src.max() - 10),
    )
    del keys, x, p, v
