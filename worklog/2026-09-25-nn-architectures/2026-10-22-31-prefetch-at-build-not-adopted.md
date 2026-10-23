# 31 — Prefetching each child's table line at build: not adopted

2026-10-22, branch `perf/on-main` after entry 30. Exact in every variant;
slower in every variant. The premise (entry 29's idea 2) was wrong.

## What was tried

Baseline: entry 30 (`e25ce05`), which prefetches every child's table line
in one loop after the sort, just before the children are searched.

1. Prefetch in `addChild`, right after `doMove`, for every built child;
   the loop after the sort removed. P <= 27 1.96 -> 2.15 s, P <= 29
   10.47 -> 12.06 s. Cause, likely: 64% of nodes that build children win
   at once and never probe; before, they computed no child keys and issued
   no prefetches, now every built child did.
2. Only once a win is ruled out: line-making children after their pass
   (if no win), quiet children as they are built, all children after the
   pass when a line stands. P <= 27 1.97 -> 2.06 s, P <= 29 10.40 ->
   11.01 s. Kept as `data/solver-prefetch-at-build-2026-10-22.patch`.

Both: identical result and nodes per position at P <= 27 and P <= 29.

## Why the premise was wrong

> Correction (entry 32): every counter below was taken on builds that
> already prefetch (after the sort). The low stall counts show that
> prefetch hides the latency, not that there is none: the 16 MB table
> does not fit L1, and a solve's touched part fits L2. Moving the
> prefetch earlier had nothing left to hide; removing it would not be
> free (entry 13).

Variant 2 against the baseline, P <= 27, 2 interleaved rounds:

| counter | base | variant 2 |
|---|---|---|
| cycles | 8.73-8.75G | 9.30-9.38G |
| instructions | 25.79G | 25.88G |
| branch misses | 80.4M | 72.9M |
| loads missing L2 | 0.38M | 0.35M |
| cycles stalled on an L2 miss | 21-25M | 19-22M |

Cycles stalled on L2 misses are ~0.25% of the run: at these sizes the
table is effectively in cache, so there is no memory latency to hide.
Entry 29's "18.5% of cycles on `solver.cpp:68` (`boardMatches`)" is not a
memory stall. Likely skid or a dependency on the bucket compare; the 46%
of L2-miss samples there were 46% of a tiny total. Lesson: check
`cycle_activity.stalls_l2_miss` (or topdown's memory-bound share,
13% in entry 29, which is mostly L1/L2-hit latency here) before
attributing cycles on a load line to memory.

Variant 2 has fewer branch misses but 7% more cycles at equal
instructions; not explained (front-end or port pressure from the extra
loops are guesses, unmeasured).

## Next

- Re-profile after entry 30 to see what `boardMatches`' cycles really are
  (`perf annotate` on the bucket compare and what feeds it).
- Entry 29's idea 3, the branch-free child sort: the sort lines were 19%
  of misses before entry 30.
