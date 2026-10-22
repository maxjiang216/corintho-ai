# 27 — Alpha-beta engine speed: evaluation, killers, rules ordering

> Written on branch `claude/clever-babbage-zquxqe` as entry 26; renumbered 27
> when rebased onto #172 (whose entry 26 is the SAT work). Timings here
> predate #172. Entry 28 re-measures on top of it.

2026-10-16. `pipeline/cpp/small_net.h`, `pipeline/cpp/alphabeta.h`,
`pipeline/arch/nnue_distill.py` (`export --perm-data`), `arch/ab_loop.sh`,
new tools `cpp/leaf_bench.cpp` (`make build/leaf_bench`),
`arch/ab_paired.py`, `ab_match --ab-depth`.

**Result: alpha-beta self-play is 2.5x faster (time x0.406 at 18 threads,
x0.407 on one pinned P-core), at equal strength.** Measured end to end on a
quiet machine, HEAD (`ad44843`) against all of this entry's changes, same
seeds (3 interleaved pairs, all within +-1%):

| | HEAD | now |
|---|---|---|
| 1 thread pinned (taskset -c 2), 2,000 positions, depth 5 | 10.60 s | 4.31 s |
| 18 threads, 50,000 positions, depth 5 | 31.51 s | 12.78 s |

For ab-1's 800k-position generations (log of gens 41-44: self-play ~600 s
at 1,330 positions/s, mix + train + export ~180 s, ~12.9 min in all) that
is self-play ~245 s and **~7.4 min per generation; training is now ~45% of
a generation** and the next target.

## How it started

The developer asked about low-level, behaviour-preserving optimization:
superoptimization, where instructions sit in memory, caching, data
movement. The measurements below ruled most of those out as stated and
pointed at the evaluation's dependency chains and branches, then at move
ordering. Everything was measured on gen_44 of run ab-1
(`runs/ab-1/gen_44/net.bin`, h256 int8, monotone).

## Ruled out (measured)

- **Code layout (BOLT, function ordering, alignment).** The hot code is
  ~13 KB (`search` 5.4K, `leafValue` 3.4K, `getLegalMoves` 1.6K,
  `updateView` 1.5K, `doMove`); a P-core's L1i is 32 KB (E-core 64 KB).
  Entry 27 of the earlier worklog (PGO) was already neutral.
- **The transposition table's size.** 2^20 entries x 24 B = 24 MB per
  thread (430 MB at 18 threads, L3 is 24 MB in all) looked like a DRAM miss
  per interior probe. It is not the cost: 18 threads, 20k positions, 3
  interleaved reps:

  | log2 entries | wall (s) |
  |---|---|
  | 20 (current) | 12.45 / 13.12 / 13.26 |
  | 18 | 13.16 / 13.77 / 14.38 |
  | 16 | 13.81 / 14.28 / 15.12 |
  | 14 | 13.86 / 14.05 / 14.41 |

  Smaller tables lose reuse between moves (more nodes) and gain nothing per
  node. (Load from another job may have touched these numbers.)
- **Threads.** Aggregate nodes/s levels off from 14 threads (14 physical
  cores): 6: 25M, 12: 41M, 14: 44M, 18: 45M, 20: 46M nodes/s. SMT adds
  nothing; 14 threads would free 4 at no cost (worth re-measuring with the
  new code).
- **An evaluation cache.** Leaves repeating a recently evaluated position
  (one thread, 3,000 positions, 51M leaves, direct-mapped by key): 7.1%
  (2^16 entries), 9.6% (2^20), 14.2% (2^24). A probe on every leaf costs
  about what the hits save.
- **Superoptimizers (STOKE, Souper)** fit small scalar code (`childBoard`,
  `Game::key`, `boardHasLine`), a few percent of a node. The practical form
  here was reading the assembly and llvm-mca on the vector loops.
- **Tools:** `perf` is blocked (`perf_event_paranoid=4`); valgrind cannot
  decode AVX-VNNI (`vpdpbusd`), so no cachegrind. Timing is TSC counters
  (`-DAB_PROFILE`), `leaf_bench`, and pinned interleaved wall time.

## Measurement tools added

- `-DAB_PROFILE` now also times the interior accumulator update and the key
  + table probe (`g_prof[8]`, `[9]`, printed by `ab_match`), and counts
  cutoffs by remaining depth: nodes expanded, cut, cut by the first move,
  moves tried per cut, the cutting move's class (printed by `ab_selfplay`).
- `ab_selfplay` prints nodes and nodes per position: at a fixed depth and
  seed it is deterministic, so orderings can be compared by nodes on a busy
  machine.
- `ab_match --ab-depth D` (with `--ab-seconds 1e30`): alpha-beta at a fixed
  depth, MCTS at fixed searches, so a match is deterministic given its
  seed. `arch/ab_paired.py A.err B.err` compares two such runs game by game.
  The strength checks below are 600 games at depth 5 against MCTS (solve-0
  gen 5, 11,000 searches), seed 1: absolute scores are low (~0.29-0.30,
  depth 5 is shallow) but every arm plays the same openings.
- `build/leaf_bench NET.bin`: `scoreFromParent` on 897 parent/child pairs
  from games played by a depth-3 search (the first version used random
  moves, whose leaves are much less sparse; it misled one decision, below).
  Prints a checksum of every score (equal: bit-identical) and the best of
  2000 passes after a 0.3 s warm-up (without it an idle core's first run
  read 2x slow).
- Bit-identity: md5 of `ab_selfplay --positions 1500 --threads 1 --depth 5
  --seed 7` with `net44_perm` (gen 44 exported with `--perm-data`; equal to
  the plain net for the int8 paths):

  | state | hash |
  |---|---|
  | HEAD, also every evaluation change; `AB_ORDER=keys AB_KILLERS=0` | `bd00e48c` |
  | killers, scored order; `AB_ORDER=keys` | `283cfe2f` |
  | rules order, unstaged; `AB_STAGE=0` | `efbe5897` |
  | staged; the leaf shortcut (exact) | `621b652a` |
  | full evaluation path (`AB_INCREMENTAL=0`), HEAD order | `ecf47cde` |

## 1. Layer 2: sparse, 12 accumulators (bit-identical)

The layer-2 loop (`fromActivations`, 64 groups of 4 activations, 4
`vpdpbusd` per group into 4 ymm accumulators) had two costs:

- **A dependency chain:** every group adds into the same 4 registers, so
  each `vpdpbusd` waits for the previous one's result. llvm-mca
  (`-mcpu=alderlake`): 7.1 cycles per group with 4 accumulators, 3.55 with
  8, 2.37 with 12 (throughput bound 2.0). 12 = 3 sets x 4, taking groups in
  turn, 15 of the 16 ymm registers.
- **A branch per group** (`if (groups[g] == 0) continue;`), on the data.

The ab-1 networks are very sparse: gen 44 has **88.5% of activations and
61-62% of 4-groups all zero** at search leaves and at game positions alike
(entry 23's distilled network had 13.7% zero groups). So skipping zeros
pays, but not by a branch, which mispredicts on a 62/38 pattern. Now: the
nonzero groups' indices from a compare, `movemask` and a 256-entry table, 8
groups at a time (Stockfish's approach), then the 12-accumulator loop over
those only. Integer sums are the same in any order.

ns per leaf (`leaf_bench`, best of runs; the machine was loaded by another
job, ~18 threads, so absolute values are high, ratios hold):

| layer 2 | P-core | E-core |
|---|---|---|
| HEAD (4 accumulators + branch skip) | 139.7 | 268.4 |
| dense, 12 accumulators, no skip | 111.6 | 329.0 |
| **sparse list, 12 accumulators** | **82.5** | **230.4** |

With the random-move benchmark the dense version had looked best (P-core
158.7 -> 82.2 ns); on realistic leaves it is slower than HEAD on E-cores,
whose VNNI throughput (not latency) is the limit. The sparse list replaced
it before commit.

## 2. Permuted hidden units (bit-identical for int8)

Zeros come in groups only by chance (a random permutation keeps 62%).
`nnue_distill.py export --perm-data DATA.npy [--perm-rows 50000]`
reorders the hidden units so units often zero together share a group:
greedy, the unit most often zero, then the 3 units most often zero with the
group so far. Zero patterns use small_net.h's exact layer-1 quantization
(`lround(w x 254)`, bias x 1016, zero iff sum >> 3 <= 0). w1 columns, b1 and
w2 columns are permuted in `net.bin` only; `net.pt` (warm starts) is not.
gen 44: **all-zero groups 62.0% -> 76.6%**, ~18 s. `ab_loop.sh` passes each
generation's own `data.npy` (gen 0 has none and stays unpermuted, still
correct). A plain export is byte-identical to the old `net.bin`.

Leaf: P-core 82.5 -> 83.1 ns (no change: no longer layer-2 bound), **E-core
230.4 -> 174.5 ns (-24%)**. The int8 evaluation (integer sums) is exactly
the same; the float reference path (`AB_FLOAT=1`, not used in play) sums
layer 2 in unit order, so its last bits change (hash `2b08171d` ->
`69f525b8`).

## 3. Layer 3: branch-free (bit-identical)

A leaf profile with `lfence; rdtsc` around each part (instrumented total 2x
the real one, so shares only): reduce + layer 3 30%, layer 1 + pack 23%,
layer 2 21%, nonzero list 14%, row lists 12%. `SmallNet::output` (32
clipped ReLU x w3 + b3) compiled to a vector compare, then **a branch per
element** for the clamp at 1, then a serial chain of 32 `vfmadd231ss`, plus
a `vdivss` (1 / (127 x w2_scale)) per leaf. Now:

- the clamps are `_mm256_max_ps(0, x)` and `_mm256_min_ps(1, y)`, the
  operand order of `std::max(x, 0.0F)` / `std::min(y, 1.0F)` (same values,
  sign of zero included);
- the FMA chain keeps its order (`std::fma`, what clang contracted the
  original to) but visits only nonzero terms, from a bit mask (`fma(0, w,
  out) == out`);
- the scale is stored once (`w2_inverse_`).

Leaf (quiet): P-core 79.0 -> 66.3 ns (-16%), E-core 163.4 -> 132.6 ns
(-19%). Hashes equal on all three evaluation paths.

**Evaluation changes together, end to end** (quiet, 4 pairs, same seeds,
identical output): 1 thread -19.6% (10.66 -> 8.57 s), 18 threads -16.7%
(19.00 -> 15.84 s).

## 4. Killer moves (behaviour change, equal strength)

Baseline cutoff statistics (depth 5, 3,000 positions): 67% of cutoffs by
the first move tried; at depth 1 (parents of leaves, where every move tried
costs an evaluation) only **51%**, 2.31 moves tried per cut; the cutting
moves there were line-making 61%, quiet 38%, table 1%.

Killers: the last two quiet moves (not making a line) that cut off at each
ply, cleared per `choose`, tried right after the table's move.
`AB_KILLERS=2` (default) puts them above the line-making moves, 1 just above
the other quiet moves, 0 off.

| | nodes per position (3 seeds) |
|---|---|
| off | 28,934 / 28,461 / 29,086 |
| 1 (above quiet moves) | 27,880 / 27,453 / 26,956 (-5%) |
| **2 (above line-making moves)** | **17,184 / 17,365 / 16,961 (-40%)** |

With mode 2, depth-1 nodes cut by the first move 88%, 1.34 moves per cut.
With LMR off the saving is only 8.6% (40.0k -> 36.6k nodes), and where games
coincide 99.9% of search values are equal (ordering does not change a
plain alpha-beta value): most of the 40% is LMR, a better alpha early
leaving fewer reduced moves to re-search. Since that is also more pruning:
**600 games vs MCTS at depth 5: 0.288 (off) vs 0.289, paired +0.001 +-
0.030**, 503/600 identical results. Wall time, pinned: **-32%** (8.63 ->
5.86 s, 3 seeds).

## 5. The rules ordering (behaviour change, equal strength)

The developer: simplify, use rules where it makes sense, the game is highly
tactical. Ablations in the scored order with killers (nodes per position,
mean of 2-3 seeds, base 17.33k):

| removed | nodes |
|---|---|
| line-making moves first | +26% |
| the immediate-win check (child search finds it instead) | +18% |
| quiet moves' type rank | +2.5% |
| history | +1.4% (but +5% nodes/s) |
| ordering line-makers by reply count | +1% |

(With history off the type rank changes nothing: the generator's order is
already stacks moved, then bases, columns, capitals placed.) Without history
and type rank: nodes +2.0%, wall -3.5%. So the order is now built from
rules, with no scores and no sort: the table's move; a line-making move the
opponent cannot answer returns a win at once; the killers; line-making
moves, fewest replies first; quiet moves as generated. The history table,
the 64-bit keys and the selection pick are gone from the default path
(`AB_ORDER=keys` keeps the scored order, history, `AB_ORDER_DEPTH` and
`AB_SOLVER_ORDER`).

Wall **-11.8%** (11.90/11.66/11.28 -> 10.31/10.38/10.05 s) for +2% nodes.
**600 games: 0.289 (keys) vs 0.296 (rules), paired +0.007 +- 0.026**,
531/600 identical. The keys run reproduces mode 2's earlier match exactly
(167-13-420), which also confirms the permuted net plays identically.

Tried and reverted: passing a line-making move's reply mask (computed for
the immediate-win check) to that child's search, which recomputes it.
Bit-identical, but -0.4% (consistent, 10.50/10.54/10.19 -> 10.45/10.51/
10.13 s): with killers first, most line-making moves are never searched.
Also considered: an early break in reply counting. Move generation is
bit-parallel over the whole board (`computeSpaceInfo`, `basicLegalMoves`,
one AND per line), so "any reply?" costs as much as the whole mask.

## 6. Staged ordering (behaviour change, equal strength)

The scan (a line test for every legal move, replies for line-making ones)
was still 123 TSC cycles per node with no scores (520 per expanded node),
while 88% of depth-1 nodes cut off on their first move. Stage 1 is now the
table's move and the killers (each killer checked legal and quiet with one
line test); the scan runs only if they do not cut off. The immediate-win
check moves after the killers, so a node with both a forced win and a
refuting killer may return the killer's cutoff score. `AB_STAGE=0` restores
the unstaged order exactly.

Wall **-15.0%** (10.52/10.58/10.22 -> 8.95/8.95/8.73 s), nodes +6%. **600
games: 0.296 vs 0.304, paired +0.008 +- 0.013**, 582/600 identical.

## 7. Leaves without move generation (bit-identical)

Every visited leaf ran `getLegalMoves` only to learn whether a line stands
(line extension) and whether any move exists (game over). Counted at depth
5 (3,000 positions, 56M nodes): **a line stands at 11.3% of leaves** (11.8%
of interior nodes); of leaves without one, 99.98% have a piece in reserve
for the side to move and an empty space, and 0.005% are terminal. Any piece
may go on an empty space (a base needs one; a column or capital fits on
empty spaces, which are never frozen and hold no lone base), so a leaf with
no line, a reserve piece and an empty space is evaluated at once, from
`Game::key`'s words (`canPlace`). Finer existence rules (a column on an
unfrozen base, a capital on a column, movements: the developer's
suggestions) would cover only the remaining 0.02%, so they were not added.

Wall **-6.2%** (9.03/8.87/8.72 -> 8.45/8.38/8.13 s), all hashes equal.

## Profile now (before 6 and 7)

`-DAB_PROFILE`, fixed depth 5, 6 threads on separate P-cores, TSC cycles
per node (~620 per node in all; timers cost the rest):

| part | cycles |
|---|---|
| network evaluation (leaves, 70% of nodes) | 178 |
| move ordering (scan; replies 33) | 123 |
| move generation | 49 |
| interior accumulator update | 46 |
| child copy + doMove | 19 |
| key + table probe | 8 |

Stages 6 and 7 since took most of the ordering scan and of move generation
at leaves.

## Next options

- Training is now ~45% of a generation (fewer steps, larger batches,
  overlapping training with the next self-play).
- Interior accumulator update (46 cycles per node): fused into one pass
  (as the leaf already is), and lazy for the second view (depth-1 nodes'
  children read one view).
- The line-making moves as a bitboard set (a new top completes a 3-run
  through its destination; placements first), for the scan that remains.
- Re-measure the self-play split: the per-position solver at P <= 27 and
  `rootScores` sampling (2.6x per position in entry 25) now weigh more;
  sampling from the search already done is a data change.
- Re-test 14/16/18/20 threads; an equal-time match (2 s per move) to see the
  strength gain from deeper search.
- Strength checks here are one network (gen 44) at depth 5 against MCTS;
  differences below ~+-0.03 are not ruled out for killers, +-0.013 for
  staging.

## 8. Training as a CUDA graph (same algorithm, 3.7x faster)

After the engine work, a generation split (800k positions; log of gen 44
plus the measured x0.406): self-play ~245 s, training ~165 s (80k steps),
the match against MCTS every 5 generations ~9 min (~110 s per generation),
export ~18 s, mix 4 s. Training a 26k-parameter network at batch 4096 is
~0.2 GFLOP per step, yet a step took 2.1-3.6 ms and slowed with CPU load:
kernel launches, not GPU work.

`nnue_distill.py train` now records the step (gather by symmetry, forward,
loss, backward, AdamW, w2 clip, monotone projection) as a CUDA graph and
replays it (`GraphStep`, as in `fit.py`); the random rows and symmetries are
still drawn eagerly and copied in, so the random sequence is unchanged.
`--no-graph` is the earlier eager loop.

- **OneCycleLR also cycles Adam's beta1**, writing a new float into each
  group's `betas` every step; a recorded graph keeps the beta1 of its
  capture. The first version did exactly that (0.006 off eager after 10
  steps). beta1 is now a GPU tensor the schedule's value is copied into
  after each `sched.step()` (`sync_beta1`).
- PyTorch 2.14 captures a tensor beta1 only in the single-tensor update
  (`fused=False, foreach=False`); fused and foreach fail to capture, a
  tensor beta2 too, and the constructor takes tensor betas only as a pair
  (beta1 is swapped in after the schedule is built). **Fused AdamW is
  therefore not used:** it would need `cycle_momentum=False`, a training
  change. A 4-step check through beta1 = 0.95, 0.9, 0.5, 0 matched eager
  exactly.
- **The graph is bit-identical to eager with the same optimizer** after 10,
  100, 1,000 and 8,000 steps (checked with a temporary eager-capturable
  option, since removed). The capturable single-tensor optimizer differs
  from the old default by rounding (9.5e-7 after 10 steps, 0.44 max weight
  difference after 8,000: training amplifies it), inside the seed-to-seed
  spread on the test set:

  | 8,000 steps from gen 44 | P28-35 teacher MSE | P28-35 outcome MSE | train_s |
  |---|---|---|---|
  | eager, seeds 1 / 2 / 3 | 0.1465 / 0.1476 / 0.1481 | 0.5576 / 0.5592 / 0.5592 | 29.7 / 30.1 / 28.4 |
  | graph, seed 1 | 0.1474 | 0.5582 | 4.7 |

**80k steps: 45.2 s** (gen 44's log: 165.4 s). Per generation ~9.2 ->
~7.2 min with matches (~5.4 min without). What remains, by size:
self-play ~245 s, matches ~110 s per generation, training ~45 s, the export
permutation ~18 s.
