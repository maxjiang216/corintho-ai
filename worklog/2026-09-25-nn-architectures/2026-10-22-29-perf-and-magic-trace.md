# 29 — perf and magic-trace: where the engine and the solver lose time

2026-10-22, branch `perf/on-main` (entry 28). Profiling only; no code
changed. The ideas at the end are untested.

## Setup

- perf was unusable before: Ubuntu's default `kernel.perf_event_paranoid`
  is 4. The developer ran `sudo sysctl kernel.perf_event_paranoid=1`
  (until reboot). That allows profiling one's own processes, Intel PT
  included, but not `perf stat -C` (CPU-wide; needs 0) or the kernel.
- The i7-12700H has `intel_pt`, LBR, `avx_vnni`, and hybrid PMUs: use
  `cpu_core/<event>/` and pin to a P-core (`taskset -c 2`).
- Topdown per process: `perf stat -M TopdownL1,TopdownL2 --cputype core`.
- magic-trace v1.2.4 (static binary from the GitHub release) works here.
  Gotchas: `-trigger` needs the mangled name (`_ZN6Solver5storeEmmiiii`;
  LTO inlines `Solver::solve`, so pick a function that survives);
  `attach -pid` needs the solver's own PID (not a wrapper shell's `$!`);
  a snapshot at program exit shows only teardown. Command used:

      taskset -c 2 SOLVER_BENCH bench/results/solver-positions.bin 29 2000000000 1 &
      magic-trace attach -pid <solver pid> -trigger _ZN6Solver5storeEmmiiii -o solver-p29.fxt

  Trace kept in `bench/results/perf-2026-10-22/solver-p29.fxt`; open it at
  magic-trace.org (or ui.perfetto.dev) in the usual browser. Not yet read.
- pprof considered, not used: gperftools samples on a timer and cannot
  attribute hardware events (branch misses, L2 misses), which carried
  every finding here. pprof's value would be its viewer; a flame graph
  from `perf script` gives the same.

## Alpha-beta engine (`ab_bench`, depth 6, gen 44, 300 positions P 32-40)

- 16.6G instructions, 5.07G cycles: **IPC 3.27**. Branch misses 2.0% (32M).
  LLC misses 0.4M: not memory-bound.
- Topdown: retiring 58%, **branch mispredicts 16%**, backend 13% (memory
  4%), frontend 11.5%.
- Cycles: network ~62% (`fromActivations` 24%, `updateView` 19%,
  `leafValue` 19%), `search` 17% + scan 8%, `getLegalMoves` 8.5%,
  `memmove` 2.6% (probably Game copies, unchecked).
- Branch misses by line: `small_net.h:378` layer-3 loop over nonzero units
  15% (loop exit; trip count is data-dependent), `small_net.h:312/322`
  sparse layer-2 loops 20% (same), `small_net.h:206` reserve-delta loops
  in `updateView` 7%, `game.cpp:140` 6%, ordering lines in `alphabeta.h`
  ~25% spread out.

## Solver (`solver_bench`, P <= 27, 5,271 positions, 24.70M nodes)

- 28.7G instructions, 11.2G cycles: **IPC 2.57**. Branch misses 3.8%
  (104M, ~4.2 per node). LLC misses 0.35M. (Run under background load,
  so trust counters, not wall time.)
- Topdown: retiring 42%, **branch mispredicts 22-23%**, memory-bound 13%,
  core-bound 11%, frontend 10%.
- Cycles: `Solver::search` 77%, `getLegalMoves` 22%. **18.5% of all
  cycles on `solver.cpp:68`** (`boardMatches`, the table bucket compare),
  which also holds 46% of sampled L2-miss loads (44% more have no line).
- Branch misses by line: insertion sort of children (`solver.cpp:444,
  456`) 19%; `forEachMove` loop exits (`util.h:163, 168`) 16%;
  `game.cpp:140` (runs in `breakersOfLines`) 13%; **`MoveMask::test`
  (`util.h:126`) 9%**; the per-child line check (`solver.cpp:421`) 8%;
  `c.replies == 0` (`:424`) 4%.

## The magic-trace snapshot, read

Read with Perfetto's trace processor (`pip install perfetto pandas`;
`TraceProcessor(trace="solver-p29.fxt")`, SQL over the `slice` table)
rather than the web UI.

- The default snapshot holds **310 us** (about 2,300 `getLegalMoves`
  calls). `-snapshot-size` raises it.
- **Call stacks are garbled**: the recursion of `Solver::search` is not
  reconstructed (it appears once, under `getLegalMoves`, which spans the
  whole window). So per-node durations cannot be read off this trace. The
  likely cause is the LTO -O3 build; the magic-trace wiki's advice (no LTO,
  frame pointers, `noinline` on `search`) would be needed for a node view.
- Leaf calls are timed reliably:

  | call | n | median | p90 | p99 | max |
  |---|---|---|---|---|---|
  | `getLegalMoves` | 2,297 | 24 ns | 38 ns | 153 ns | 245 ns |
  | `doMove` | 226 | 11 ns | 21 ns | 72 ns | 131 ns |
  | `Solver::store` | 90 | 14 ns | 124 ns | 2.0 us | 12.0 us |

- `getLegalMoves` starts are 82 ns apart at the median (p90 297 ns): a
  rough node cadence. These three calls cover 28% of the window; the rest
  is `search`'s own inlined body (sort, probe, prefetch), as perf found.
- `store`'s long tail includes "untraced" (kernel) spans of 1-6 us. Not
  page faults: the whole P <= 27 run has 4,845 page faults and 0.5% kernel
  cycles. Probably interrupts or tracing overhead; ignore.

## Ideas, untested (one change per commit, exact gates)

1. **Branch-free `MoveMask::test`.** (Entry 30: wrong diagnosis, no
   change; the miss is the caller's line test, fixed there instead.) `i < 64 ? lo-test : hi-test` compiled
   to a jump that flips once per node (moves arrive in ID order), ~9% of
   the solver's misses. Write `const uint64_t w = i < 64 ? lo : hi;
   return (w >> (i & 63)) & 1;` and check the asm for a cmov. Exact by
   construction; also used by the AB engine.
2. **Prefetch each child's table line when the child is built**
   (`solver.cpp:418-430`), not after the sort: today the first child,
   searched first and the one that cuts 88% of the time, gets no lead
   time. Exact (nodes unchanged).
3. **Branch-free child sort**: pack (replies, history, index) into one
   uint64 key and sort with a small network or a branch-free insertion
   (cmov swaps). The sort is 19% of the solver's misses. Exact if ties
   keep the same stable order.
4. **AB layer 3**: the nonzero loop's exit mispredicts (15% of AB
   misses). A full 32-term FMA chain is exact except the -0 corner but
   ~128 cycles of latency, likely slower; a tree sum is fast but not
   bit-identical (needs a statistical check). Measure before choosing.
5. **AB layer 2**: same pattern (variable group count, 20% of misses);
   e.g. pad the group list to a multiple of 3 with a zero group.
6. A node-level magic-trace: a no-LTO build with `noinline` on `search`
   and a larger `-snapshot-size`, to see per-node time and whether the
   probe stall lands on the first child as idea 2 assumes.
7. The lazy-children WIP (stash) on top of #172, re-measured with
   `perf stat` instruction and miss counts instead of wall time alone.

Measure each with `perf stat -e cpu_core/{cycles,instructions,branch-misses}/`
plus interleaved wall time, and the solver gate (same result and nodes per
position) or `ab_bench`'s nodes and moves digest.
