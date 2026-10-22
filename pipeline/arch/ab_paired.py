"""Game-by-game comparison of two ab_match runs (worklog
2026-09-25-nn-architectures, entry 27).

With --ab-depth (alpha-beta at a fixed depth) and fixed MCTS searches, a
match is deterministic given its seed, so two runs with the same seed and
openings differ only where the alpha-beta settings differ. Each argument is
an ab_match stderr log ("game N: ab S ..." lines).

    arch/ab_paired.py A.err B.err
"""

import math
import re
import sys


def load(path):
    scores = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"game (\d+): ab ([0-9.]+)", line)
            if m:
                scores[int(m[1])] = float(m[2])
    return scores


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    games = sorted(set(a) & set(b))
    diff = [b[g] - a[g] for g in games]
    n = len(games)
    mean = sum(diff) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in diff) / (n - 1))
    same = sum(x == 0 for x in diff)
    print(
        f"{n} games: A {sum(a[g] for g in games) / n:.3f}, "
        f"B {sum(b[g] for g in games) / n:.3f}, B-A {mean:+.4f} "
        f"+- {1.96 * sd / math.sqrt(n):.4f} (95%), identical results "
        f"{same}/{n}"
    )


if __name__ == "__main__":
    main()
