# 33 — Quiet children as moves only: not adopted (store forwarding)

2026-10-23, branch `perf/on-main`, from `b254fee`. `solver.cpp` only.
Exact in every variant; slower in every variant. Not committed; the
diff (build-one-ahead version) is `data/solver-lazy-children-2026-10-23.patch`.

## TL;DR

- Entry 32's idea: a quiet child of a lineless node stores only its move;
  its Game is copied and `doMove`d when the search reaches it; the
  prefetch key comes from the parent key (`childKey`, from the
  2026-10-17 WIP).
- Same result and nodes on every position at P <= 27 (24,702,005 nodes)
  and P <= 29 (129,631,883); the -O2 assert build checks `childKey`
  against `Game::key` on every lazily built child.
- **Slower: P <= 29 11.11/11.06 -> 11.70/11.59 s; P <= 27 cycles
  +2 to +6%,** despite stores per node 92.7 -> 86.1 and loads 185 -> 177.
- Cause found: **store-forward blocks 0.36M -> 8.5M.** Built-one-ahead
  removes them (0.12M) but is still **+5% cycles**: instructions +1.4%
  (`childKey` for every prefetch instead of reading a built key, plus the
  built checks), and entry 30 already skips quiet builds in the 64% of
  nodes that win at once.

## Store forwarding

A store sits in the store buffer before it reaches L1. A load of the
same bytes soon after takes the value from the buffer, but only if one
buffered store covers every byte it needs. `doMove` updates a reserve
with a 1-byte store (`--pieces_[i]`); `Game::key` reads all six reserves
as one 6-byte `memcpy` (4 + 2 byte loads). Searching a lazily built child
at once runs `key()` in the `search` prologue a few cycles after that
byte store: the load spans it, cannot forward, and waits for the store
to commit. `perf annotate` on `ld_blocks.store_forward`: 17% of samples
on the prologue's `mov 0x8(%rdx),%eax` / `movzwl 0xc(%rdx),%ecx` (the
`pieces_` loads). Before, every child was built long before its search,
so its stores had committed.

## Measurements (P <= 27, P-core 2, per run)

| arm | cycles | instructions | SF blocks | stores |
|---|---|---|---|---|
| old (`b254fee`) | 8.72-8.86 G | 25.76 G | 0.35-0.37M | 2.29 G |
| lazy | 9.15-9.45 G | 25.91 G | 7.8-8.6M | 2.13 G |
| lazy, built one ahead | 9.14-9.34 G | 26.12 G | 0.11-0.13M | 2.17 G |
| old + 6-byte `pieces_` RMW in `doMove` | 8.99-9.22 G | 26.32 G | 63M | |
| lazy + same RMW | 9.20-9.31 G | 26.12 G | 40M | |

The `doMove` rewrite (store `pieces_` as the same 6-byte word `key`
loads) made things worse: other code reads single reserve bytes soon
after (`getLegalMoves`), and those now span the 4 + 2 byte stores.
Reverted. Topdown: memory-bound 12.1-12.5 -> 13.7-14.2% with lazy;
L1 misses, L2 misses and stalls are unchanged.

## Lessons

- Fewer stores did not mean fewer cycles: L1 hits 99.93%, the solver is
  more core-bound (~23%) than memory-bound (~12%).
- Building something and reading it back at once can cost more than
  building it early; check `ld_blocks.store_forward` when moving work
  later.

## Untried

Passing the child key (already computed by `childKey` for the prefetch)
into `search`, so a lazily built child never runs `key()` on its fresh
Game. Changes `search`'s signature and the table-move path.
