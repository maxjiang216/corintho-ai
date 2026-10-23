# 30 — Line-making children built first, from their own mask

2026-10-22, branch `perf/on-main`. `corintho_ai/cpp/src/solver.cpp`
(`Solver::search`, child building). Exact: same result and node count on
every position.

## TL;DR

- Entry 29's idea 1 (branch-free `MoveMask::test`) was a **wrong
  diagnosis**: built and measured, it changed nothing (instructions,
  branch misses, cycles equal). The disassembly shows why: `forEachMove`
  already runs separate `lo` and `hi` loops, so the compiler knows which
  word each `test` reads and there is no `i < 64` jump. The mispredict
  perf attributed to `util.h:126` is the caller's `je` right after the bit
  test: "does this child make a line?" (`solver.cpp:421`), which depends on
  the position. Reverted.
- The fix aimed at that branch: with no line standing, build the children
  from two masks, `legal & making` then `legal & ~making`, instead of one
  pass that asks per child. With a line standing, children are still
  asked (`hasLine`) one by one.
- **P <= 27, 5 interleaved rounds, P-core: cycles x0.880 (0.84-0.92),
  instructions x0.898, branch misses x0.773** (104.1M -> 80.4M).
- Single runs: P <= 27 2.77 -> 2.52 s, P <= 29 14.96 -> 13.31 s.

## Why the order is unchanged

The children are insertion-sorted (stable) by replies, then by history
within a quiet group. A line-making child's `replies` is its opponent's
legal move count (<= kNumMoves); a quiet child's is `kNumMoves + 1 +
rank`. So line-making children always sort before quiet ones, and within
each set the children still arrive in move order, as before. The stable
sort therefore yields the same sequence. The first winning move found is
the same too: only line-making moves can win at once, and they are still
visited in move order.

## Why instructions fell 10%, not just misses

Entry 29's node profile: 64% of the nodes that build children end in an
immediate win. Before, quiet children with lower move IDs than the winner
were built (a Game copy and `doMove` each) and then discarded. Now the
line-making children come first, so a win is found before any quiet child
is built. (Inferred from the counts, not measured separately.)

## Gates

- `solver_bench` results TSV: index, P, result and nodes identical at
  P <= 27 (5,271 positions, 24,702,005 nodes) and P <= 29 (5,871
  positions, 129,631,883 nodes).
- Only `Solver::search` changed; the engine, the game rules and MCTS are
  untouched, so their digests do not apply.

## Next

- Entry 29's idea 2 (prefetch each child's table line as it is built),
  then the branch-free child sort (idea 3, still 19% of misses before this
  change; re-profile first).
