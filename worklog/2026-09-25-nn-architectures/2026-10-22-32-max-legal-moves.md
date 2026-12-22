# 32 — At most 48 legal moves; L1 and register notes

2026-10-22, branch `perf/on-main`. `util.h` (`kMaxLegalMoves`),
`solver.cpp` (child array and order sized 48, assert). Exact; neutral.

## The bound (the developer's observation, made a proof)

`kNumMoves = 96` is the move-ID space (48 stack moves: 24 adjacent pairs
in both directions; 48 placements: 16 spaces x 3 types), not the most
moves legal at once. From `Game::basicLegalMoves`:

- Placements: an empty space allows 3; an occupied space at most 1 (a
  lone base takes only a column, a column top only a capital, a capital
  top nothing; a capital may not go on a lone base).
- Stack moves need both spaces occupied, and the moving stack's bottom
  must be exactly one level above the destination's top. So of each
  adjacent pair at most one direction is legal (the developer's point).

With S the occupied spaces and e(S) the adjacent pairs inside S:
legal <= 3(16 - |S|) + |S| + e(S) = 48 - 2|S| + e(S). Every space has at
most 4 neighbours, so e(S) <= 2|S|, and for nonempty S the top-left-most
occupied space has no occupied neighbour above or to its left, so
e(S) < 2|S|. **At most 48 legal moves, and 48 only on the empty board.**
Lines and empty reserves only remove moves.

Checked empirically on 4,088,798 positions from 200k random games: never
both directions of a pair legal; max 15 stack moves, max 48 placements,
max 48 in total (the start).

## Change and measurements

Solver child storage and `order[]` sized `kMaxLegalMoves` (48) instead of
96, with `assert(n < kMaxLegalMoves)` when a child is added. Frame about
5.2 KB -> 2.9 KB. Same result and nodes per position at P <= 27 and
P <= 29; the -O2 assert build passes P <= 27. P <= 27, 3 interleaved
rounds: cycles x0.992 (0.964-1.013), instructions x1.000: neutral, as
expected (unused slots were never touched). Kept for tidiness and as the
documented bound; a denser move encoding (24 pair IDs + a direction) could
use it later.

## L1 and register picture (for the next steps)

P <= 27 after entry 30: ~1,040 instructions, ~185 loads and ~93 stores
per node; L1 hit rate 99.93%; topdown ports-utilization 37% (Golden Cove
has 3 load ports and 2 store ports). Stores, sampled: child construction
(`solver.cpp:419`, 19%; plus 13% with no line info), `SpaceInfo` in
`getLegalMoves` (`game.cpp:96`, 8%), the `search` prologue's 6 pushes
(7.5%), `doMove` on the child in memory (~6%).

Ideas, untested: quiet children store only their move, with the
prefetch key computed from the parent key (`childKey`, the stashed WIP);
`SpaceInfo` packed into 64-bit words so it stays in registers.

Not to do: dropping the prefetch loop. The table is 16 MB; a P <= 27 solve
touches a few hundred KB of it (fits L2, not L1). Probes hit L1 because the
existing prefetch puts them there (entry 13: P <= 30 66.1 -> 56.5 s).
