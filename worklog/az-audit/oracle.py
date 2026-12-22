import numpy as np

# A stack is a bit set of piece types. Move IDs order right, down, left, up,
# then placements by piece type. Sources 16..18 denote placements.
edges = [(i, i + 1) for i in range(16) if i % 4 != 3] + [
    (i, i + 4) for i in range(12)
]
moves = (
    edges
    + [(b, a) for a, b in edges]
    + [(16 + t, i) for t in range(3) for i in range(16)]
)
longs = (
    [list(range(a, a + 4)) for a in range(0, 16, 4)]
    + [list(range(i, 16, 4)) for i in range(4)]
    + [[0, 5, 10, 15], [3, 6, 9, 12]]
)
shapes = [
    (s, None) for s in longs + [[1, 6, 11], [4, 9, 14], [2, 5, 8], [7, 10, 13]]
] + [(s[i : i + 3], s) for s in longs for i in [0, 1]]


def state(b, f, r):
    return [
        4 * ((x >> t) & 1) if t < 3 else 4 * (i == f)
        for i, x in enumerate(b)
        for t in range(4)
    ] + r


def start():
    return [0] * 16, -1, [4] * 6


def advance(b, f, r, m):
    a, z = moves[m]
    b = b.copy()
    r = r.copy()
    if a >= 16:
        r[a - 16] -= 1
        b[z] |= 1 << (a - 16)
    else:
        b[z] |= b[a]
        b[a] = 0
    return b, z, r[3:] + r[:3]


def legal(b, f, r):
    top = [x.bit_length() for x in b]
    lines = [
        (s, full, top[s[0]])
        for s, full in shapes
        if top[s[0]]
        and top[s[0]] == top[s[1]] == top[s[2]]
        and (len(s) == 3 or top[s[0]] == top[s[3]])
    ]
    ids = []
    for m, (a, z) in enumerate(moves):
        if z == f or a == f:
            continue
        if a >= 16:
            if not r[a - 16] or (b[z] and top[z] != a - 16):
                continue
        elif not b[z] or (b[a] & -b[a]) != 1 << top[z]:
            continue
        if lines:
            nt = top.copy()
            nt[z] = a - 15 if a >= 16 else top[a]
            if a < 16:
                nt[a] = 0
            if any(
                all(nt[j] == t for j in s)
                and not (full and all(nt[j] == t for j in full))
                for s, full, t in lines
            ):
                continue
        ids.append(m)
    return ids, lines


def sym():
    S = []
    M = []
    for k in range(8):
        q = np.rot90(np.arange(16).reshape(4, 4), -(k // 2))
        if k % 2:
            q = q[:, ::-1]
        q = q.flatten().tolist()
        S.append(
            [4 * q[i // 4] + i % 4 for i in range(64)] + list(range(64, 70))
        )
        M.append(
            [moves.index((q[a] if a < 16 else a, q[z])) for a, z in moves]
        )
    return np.array(S), np.array(M)
