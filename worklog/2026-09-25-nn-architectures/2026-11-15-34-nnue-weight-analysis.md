# 34 — Weight-level analysis of the alpha-beta network (ab-1 gen 44)

2026-11-15. Scripts: `pipeline/arch/nnue_analysis.py` (sections),
`pipeline/arch/nnue_dossier.py` (per-unit dossiers for auto-interp),
`pipeline/arch/nnue_feature_train.py` (supervised checks),
`pipeline/cpp/analysis_features.cpp` (tactical features, built by hand:
`clang++-20 -std=c++17 -O2 -DNDEBUG -march=native -fopenmp -fPIC -shared -w
-I../corintho_ai/cpp/include -I../gsl/include cpp/analysis_features.cpp
../corintho_ai/cpp/src/{util,move,game}.cpp -o build/libcorintho_tactics.so`).
Outputs in `pipeline/runs/nnue-analysis/` (gitignored): one JSON per
section, `train.jsonl`, dossiers, `autointerp_predicates.py`,
`autointerp_scores.json`. The residual section needs lightgbm (installed
outside the venv; `PYLIB=<dir>` adds it to the path).

## Why

The developer asked for weight-level analysis of the NNUE, classical
methods and the recent LLM-driven interpretability methods, to find which
features matter and how to improve the network.

The network is `runs/ab-1/gen_44/net.pt`, the reference for all engine work
since entry 27. ab-1 stopped at gen 45, before gen 45's network was trained. It is h256,
monotone 64/16, and float here (the engine uses int8; mean error 0.006,
entry 23).

## Data

The ab-1 generations are training data for gen 44, so held-out sets were
played fresh (200k positions each, depth 5, as ab_loop):
- `heldout_g44.npy`: played by gen 44, seed 1045.
- `heldout_g43.npy`: played by gen 43, seed 1043.

The target is ab_loop's: exact where solved, else 0.8 x search + 0.2 x
outcome. Gen 44 MSE vs target: 0.1676; the target's variance is 0.578.

## Classical analyses (`nnue_analysis.py stats ablation symmetry material interactions probes residual generations`)

1. **Sparsity and capacity.**
   - L1 is 88% zeros, and 190 of 256 units are off in more than 90% of positions.
   - No dead units. The participation ratio is 44; 96 PCs carry 90% of the variance.
   - Mean-ablation importance is spread out: 153 units are below 1e-3 each, but
     pruning 64 units costs +9% MSE and pruning 128 costs +29%. Width is used.
   - W1 stable rank is 3.8, with one big direction (the reserve/material
     direction).
   - L1 pre-activations reach -50: big negative biases drive the sparsity.
2. **Inputs** (mean-ablation / permutation MSE increase):
   - The reserves dominate: own 0.75, opponent 0.72.
   - Then capitals 0.14, the frozen plane 0.10, columns 0.09, bases 0.06.
   - Centre spaces are about 2x the corners.
3. **Frozen bit.** Every position has exactly one: the last move's destination.
   - So the frozen plane is a one-hot "where the opponent just moved".
   - 49% of its weight energy is a per-unit constant, which is a disguised bias.
   - (A "clear the bit" probe was out of distribution; discarded.)
4. **Material** (pre-tanh change per reserve piece added):
   - own: base +0.55-0.60, column +0.77-0.97, capital +0.62-0.73;
   - opponent: base -0.53-0.60, column -0.73-0.83, capital -0.73-0.90.
   - Columns are worth the most. The opponent's capital costs more than one's own capital gains.
5. **Symmetry: the clearest weight-level finding.**
   - The value is far from invariant:
     - the std across the 8 symmetric copies is 0.065 (0.086 at P 20-27);
     - the sign differs in 12% of positions.
   - Averaging the 8 copies: MSE 0.1676 → 0.1574 (−6.1%); 4 copies −5%, 2 copies −3.6%.
   - Same on both held-out sets, and for gen 43's network.
   - The identity orientation is the worst of the 8 by ~1%, on both data
     sets and both networks. A search-selection effect is possible; not
     settled.
   - Units are not symmetric copies of each other: 170 distinct features
     up to symmetry (cosine > 0.9), and 125 of them have no partner.
6. **Pairwise space interactions** (second difference with spaces cleared):
   - pairs sharing a line: 0.208; others: 0.171. Weak geometry.
   - The centre interacts the most.
7. **Linear probes** (R² from inputs / L1 / L2):
   - "line stands" 0.08 / 0.63 / 0.61: computed by L1.
   - legal-move count 0.41 / 0.76 / 0.66.
   - wins-now 0.07 / 0.32 / 0.36: barely represented.
8. **Residual.**
   - By P: P 20-27 has MSE 0.33-0.36 (about 1/3 of its variance); P 36+ 0.06-0.08.
   - Slices:
     - wins-now positions (3%): the target is +1.000, the network says +0.734;
     - every-move-blunders (3%): the target is -1.000, the network says -0.739;
     - quiet positions (10%): MSE 0.068.
   - A gradient-boosted model on the residual:
     - from raw inputs: R² ≈ 0. The network has extracted what the raw inputs give;
     - from rules features: R² 0.08. Top features: safe moves, reserve diff,
       mobility difference, blunders.
9. **L2 unit 2** has W3 = +10.2 and is active in 0.5% of positions
   (mean target +0.96). It is the network's attempt at a win-now detector.
   L2 unit 31 (the most important) is a "not lost" gate (corr -0.59 with
   all-moves-blunder).
10. **Generations.**
    - Per-unit W1 cosine to gen 44: gen 10 0.91, gen 30 0.97, gen 43 0.998.
      Features locked in early under warm starts.
    - Consecutive late generations differ by value MSE 0.003.
    - Not stuck at init: the weights grew ~20x, and the cosine to gen 0 is 0.09.

## LLM-driven interpretability (auto-interp, Bills et al. 2023 style)

- Dossiers covered the 8 most important board-only L1 units whose best
  handcrafted-feature correlation was ≤ 0.23. Each held weight grids,
  outgoing weights, and top/off positions as text.
- A blind explainer subagent read them, without feature correlations or
  my hypotheses. It wrote an explanation plus a numpy predicate per unit.
- Scored on the other held-out set:

| unit | explanation (explainer) | predicate corr | best handcrafted |
|---|---|---|---|
| 43 | ≥2 of 3 capitals on short diagonal 1-6-11 (value up) | 0.993 | 0.23 |
| 13 | ≥2 capitals on diagonal 4-9-14, unless the last move landed on an end (up) | 0.982 | 0.20 |
| 34 | last move landed on corners 0, 3 or 15 (not 12) | 0.978 | 0.19 |
| 80 | last move landed on space 6, not topped by a capital | 0.987 | 0.10 |
| 6 | complete capital line on diagonal 7-10-13 (side to move usually lost) | 0.993 | 0.22 |
| 46 | capital line on diagonal 2-5-8 (strongest value-down unit) | 0.900 | 0.19 |
| 177 | capitals on 6 and 11 with 1 capital or frozen (partner of 43, down) | 0.965 | 0.19 |
| 33 | capital line on 4-9-14, or ends + frozen middle (partner of 13, down) | 0.974 | 0.20 |

Caveat: the predicates reuse the dominant weights, so a high correlation is
partly by construction. The explanations themselves are checkable and
consistent.

Reading: units enumerate individual line shapes. Each short diagonal gets
its own pair, "almost made (good)" and "made, must break (bad)". Units also
encode where the last move landed. Hidden capacity goes into line patterns
that could be inputs.

## Supervised checks (`nnue_feature_train.py`; gens 41-44, P ≥ 20, the ab-1 recipe, 80k steps, from scratch unless noted)

Held-out MSE on heldout_g44 (P ≥ 20):

| variant | MSE | vs scratch | P 20-27 | P 28-35 | P 36+ |
|---|---|---|---|---|---|
| scratch h256, seeds 0/1 | 0.1718 / 0.1731 | — | 0.360 | 0.158 | 0.072 |
| warm start from gen 43 (as ab-1) | 0.1672 | −3% | 0.347 | 0.154 | 0.071 |
| 160k steps | 0.1688 | −2% | 0.354 | 0.155 | 0.070 |
| h512 | 0.1576 | −9% | 0.329 | 0.144 | 0.067 |
| line-shape inputs (+204), seeds 0/1 | 0.1577 / 0.1561 | −9% | 0.329 | 0.143 | 0.066 |
| + line stands only | 0.1664 | −3.5% | 0.348 | 0.153 | 0.070 |
| + opp legal count only | 0.1659 | −4% | 0.347 | 0.153 | 0.069 |
| + legal count only | 0.1638 | −5% | 0.344 | 0.151 | 0.067 |
| + opp wins-now only | 0.1619 | −6% | 0.334 | 0.150 | 0.070 |
| + wins-now only | 0.1617 | −6% | 0.331 | 0.150 | 0.071 |
| + all-moves-blunder only | 0.1586 | −8% | 0.321 | 0.149 | 0.071 |
| + legal, opp legal, safe moves | 0.1449 | −16% | 0.292 | 0.136 | 0.065 |
| + line, win, opp win, all-blunder | 0.1442 | −16% | 0.285 | 0.136 | 0.067 |
| + all 10 tactical features | 0.1369 | −21% | 0.271 | 0.128 | 0.064 |
| + lines + all tactical | 0.1345 | −22% | 0.267 | 0.125 | 0.063 |

- heldout_g43 gives the same ordering.
- Seed noise is ~±0.001.
- The 8-symmetry average still gains 3-5% on every variant.

## Caveats before acting

- **Distribution.** These are self-play root positions, not AB leaves.
  - Leaves with a standing line are extended (`AB_LINE_EXTEND`), so "line
    stands" and much of "all moves blunder" are rare at evaluated leaves.
  - Their gain here overstates their gain at leaves.
  - A leaf-sampled test set is needed: dump leaf positions from `ab_selfplay`.
- **Cost.** The leaf skips move generation for 89% of leaves (entry 23).
  - Legal counts cost a `getLegalMoves` for each side.
  - Wins-now costs a reply generation per line-making move. 87% of quiet
    positions have one (2.6 on average); only 3.7% of those win.
  - Line-shape inputs depend on the board only, so they can be updated
    incrementally (a move touches ≤ 2 spaces).
- MSE is not strength. Each candidate needs an equal-time `ab_match`
  (and paired seeds).

## Candidate improvements, by expected value per cost

1. **Line-shape inputs.**
   - −9% MSE, the same as doubling the width.
   - Incremental and cheap: 204 sparse binary inputs, few change per move.
   - The network currently spends units on individual diagonals.
2. **Symmetry.**
   - 2-orientation averaging: −3.6% at 2x evaluation.
   - Or attack the cause: invariance is not learned (std 0.065). Options are
     a symmetrization loss (penalize variance across the 8 copies) and
     longer or larger training.
3. **Mobility inputs** (legal / opp legal): −5% / −4% alone, −16% with safe moves.
   - Needs leaf move generation (~+25-50% node time, a guess; measure).
4. **Win-now at quiet leaves.** As an input or as a leaf extension: −6% alone.
   Expensive as computed here; a cheaper test (lineMakingMoves + a
   "breakable?" check) could do.
5. h512 matches line inputs on MSE, but entry 23 found smaller and deeper beats bigger.
6. Warm-started chains lock features in by gen 10. A periodic
   from-scratch retrain on the window is −3% worse than warm here, so the
   warm start is fine for now.

## Next

Leaf-distribution test set; then an `ab_match` of line-shape inputs (needs
`small_net.h` support for extra input rows).

## Addendum: a reserve table with the network as residual (developer's question)

The developer asked whether a lookup table of the average value per reserve
tuple (5^6 = 15,625 entries), with the network as a residual, would be
better.

**The table alone** (empirical means from gens 41-44, P ≥ 20):
- 9,086 tuples are used;
- held-out MSE 0.275 (R² 0.53), against the network's 0.17.
- Reserves explain about half the variance.

**Learned jointly** (`nnue_feature_train.py --res-table`): an embedding added
before the tanh, initialized to 0.

| variant | g44 MSE | vs its baseline |
|---|---|---|
| h256 + table, seeds 0/1 | 0.1730 / 0.1724 | 0% (scratch 0.1725) |
| h256 + lines + table | 0.1582 | +0.8% (lines 0.1569) |
| h128 | 0.1938 | (h256 +12%) |
| h128 + table | 0.1910 | −1.4% |
| h256, no monotone constraint | 0.1668 | −3.3% |
| h256, no monotone constraint, + table | 0.1663 | −3.6% |

- The table adds nothing at h256. The reserve inputs enter layer 1
  linearly, and the network already learns the material table.
- The capacity goes into the board: halving the width costs +12%.
- The monotone constraint (64/16) costs 3.3% MSE here. Entry 24 measured
  ~1% against outcomes, and no strength difference in 200 games.

## Addendum: which line inputs, and entry 03

The developer recalled that line inputs had not gone well before. Entry 03
(AZ 12x100, value + policy, game-result targets) added "space is in a
standing line" (16 or 48 inputs): loss 1.0281 -> 1.0157 (-1.2%), much less
than width or masking.

On this bench (`LINES_MODE`, h256, seed 0; scratch 0.1725):

| line inputs | g44 MSE | vs scratch |
|---|---|---|
| near-complete shapes only (102) | 0.1631 | -5.4% |
| entry 03's per-space, by type (48) | 0.1614 | -6.4% |
| complete shapes only (102) | 0.1609 | -6.7% |
| complete + near (204), seeds 0/1 | 0.1577 / 0.1561 | -9.0% |

- Entry 03's own feature gives -6.4% here. The difference is the
  bench, not the feature:
  - The value there was scored against single +-1 outcomes (MSE ~0.59,
    mostly irreducible), diluted by the policy loss.
  - The network was a larger AZ network.
- My expectation that near-complete lines carry the gain was wrong:
  standing lines alone give more.
- Caveat: the AB search extends leaves with a standing line, so at the
  leaves it evaluates, the complete/per-space inputs are almost always 0.
  Only the near-complete part is likely to transfer. A leaf-sampled test
  set decides this.

## Addendum: lines, reserves, shapes; double lines; simple models; pooled inputs

`arch/nnue_lines_study.py` (held-out g43 + g44, P >= 20):
- **Standing lines:** 0 in 85.0% of positions, exactly 1 in 15.0%, never 2.
  Near-complete lines: ~2 per position.
- **Reserves x near lines** (residual over the reserve table, no standing line):
  - a near base line: +0.13 when only the side to move holds bases,
    -0.12 when only the opponent does;
  - capital: +0.06 when both hold capitals, +0.13 to +0.27 when one does.
  - Small where both sides hold the type (most positions).
- **By shape class:** capital lines on the 4 short diagonals stand out:
  - near +0.49 (other capital shapes +0.09 to +0.10);
  - standing -0.83 (others -0.2 to -0.4).
  - Reason (RULES-CHECKLIST §4): a capital cannot be covered, and short
    diagonals have no 4-shape to extend into. Only moving one of the line's
    stacks away breaks it, and one of them is frozen just after the line
    is made.
- **Double lines** (scratchpad program, every move from 200k positions):
  - 2,524 moves make 2+ lines; 85% leave the opponent no legal move.
  - The other 382 are answered only by a stack move from one line onto the
    space that extends the other to four. Every such reply leaves a
    4-line. Never a placement, never a clean break.
  - Why (the developer): both lines run through the space the move landed
    on, which is frozen.
- **Simple models** (`arch/nnue_simple.py`, all with a reserve table; g44 MSE;
  gen 44 0.1676):

  | model | MSE |
  |---|---|
  | table | 0.275 |
  | + linear board bits | 0.274 |
  | + linear line shapes | 0.227 |
  | n-tuple 8 states | 0.199 |
  | n-tuple 16 states | 0.184 |
  | h16 / h32 / h64 + lines | 0.202 / 0.191 / 0.178 |

  - The board has no additive value: patterns only.
  - h64 with line inputs is within 3% of h256 without them.
- **Pooled line inputs** (the developer: the value is invariant, so per
  symmetry class of shapes): 7 classes x 3 types x (near, standing) = 42
  counts. h256, seeds 0/1:
  - pooled: 0.1612 / 0.1611 (-6.6%);
  - per shape (204): 0.1569 (-9.0%).
  - Pooling keeps ~3/4 of the gain. The rest is where the line is, which
    the network combines with the location-specific board inputs
    (frozen space, neighbouring stacks).

## Addendum: crafted invariant features (the developer's choice over per-shape inputs)

`cpp/crafted_features.cpp` (built to `build/libcorintho_crafted.so` like
the tactics library), `arch/nnue_crafted.py` (caches; checks that all
features are equal on the 8 symmetric copies, 20k positions),
`nnue_feature_train.py --crafted A|B|AB [--no-board]`,
`nnue_simple.py --crafted`. Shape classes come from the engine's
`kLineShapes` order. 7 classes:

| class | shapes |
|---|---|
| orth4 edge | 4 |
| orth3 edge | 8 |
| orth4 middle | 4 |
| orth3 middle | 8 |
| diag4 | 2 |
| diag3 main | 4 |
| diag3 short | 4 |

**Tier A** (static, board + reserves, 113 values), per side (S to move; O as
if to move, frozen cleared):
- near-by-placement and near-by-move per class x type. The last cell can
  take the type by p's placement (the placement rules of
  `basicLegalMoves`, p's reserves) or by an adjacent stack move.
  - Stack moves need an occupied destination.
  - Only column-bottomed stacks go onto a base top, and only a lone
    capital onto a column top.
- static double threats per type: a cell completing two maximal shapes.
  It catches 100% of engine double-line moves; 0.8% of positions are
  extras, mostly where a standing line makes the move illegal.
- the standing line's class x type, its unfrozen cells, and its cells S can cover.

**Tier B** (one ply by the engine, 51 values), per side:
- line-making legal moves by class x type of the line made;
- of them: win now, exactly one reply, double line;
- the fewest replies;
- the standing line's exact breaker count.

Bugs found by the invariance check, both fixed:
- a double line was credited to an orientation-dependent shape;
- a 3 inside a 4 counted as a second line.

Results (g44 MSE, P >= 20, no monotone constraint; gen 44 0.1676):

| model | MSE | vs gen 44 |
|---|---|---|
| h64 board only | 0.2055 | +23% |
| h64 no board + A (exactly invariant) | 0.1805 | +8% |
| n-tuple16 + A | 0.1769 | +6% |
| n-tuple8 + AB | 0.1767 | +5% |
| h32 no board + AB (exactly invariant) | 0.1669 | 0% |
| h64 no board + AB (exactly invariant) | 0.1644 | -2% |
| h64 + A | 0.1643 | -2% |
| n-tuple16 + AB | 0.1652 | -1% |
| h32 + AB | 0.1580 | -6% |
| h64 + AB | 0.1501 | -10% |
| h256 + A | 0.1451 | -13% |
| h256 + AB | 0.1378 | -18% |

- A 32-unit network with no board inputs (reserves + 164 crafted features)
  equals gen 44 and is exactly symmetric.
- With static features only, h64 + board equals gen 44 at 1/4 width.
- Tier B is itself a one-ply search, so for alpha-beta it overlaps with
  what the search sees. Tier A is the fair "static evaluation" result.

**Cost.** The prototype (scalar, per-shape loops), single thread, pinned:
- tier A: 2,820 TSC cycles per position;
- A + B: 10,000.
- The current leaf evaluation is ~438 (entry 23), a node ~600.

Not usable as written. Tier A as bitboards: per type, the top planes and
the completable masks for each side, then 34 masked popcounts. It should
fit in a few hundred cycles, and changes only for shapes through the moved
cells. That is the next measurement. Tier B costs a reply generation per
line-making move; leave it to the search.

**Process note:** three training jobs in parallel ran out of GPU (6 GB) and
host memory; run them one at a time.

## Addendum: strength at equal depth, and crafted self-play (run ab-c1)

The developer: breaking the plateau matters most, speed second.

**Tools:**
- `AlphaBeta::setLeafEval` (alphabeta.h): replaces the small network at the
  leaves. It is unset by default: `ab_bench` gives the same nodes and move
  digest, and `ab_selfplay` writes byte-identical output (1 thread, seed 7).
- `cpp/crafted_eval.h`: a float network on board inputs + crafted features.
  Features are computed from scratch at every leaf. It matches PyTorch to
  6 decimals.
- `cpp/ab_duel.cpp` (`make build/ab_duel`): alpha-beta vs alpha-beta with
  any two evaluators, fixed depth, `--opening 4` random plies with each
  opening played twice (colours swapped), solver adjudication at P <= 27.
  gen 44 against itself: exactly 0.500.
- `ab_selfplay --crafted PATH --cls "..."`.
- `arch/nnue_crafted.py export TAG OUT.bin`. The crafted scale is fixed in
  `runs/nnue-analysis/crafted_scale_{A,AB}.npy`.
- Trainer options: `--gens --init-same --lam`.

**Duels at depth 5** (1000 games = 500 openings; the new model against
gen 44 int8; files `runs/nnue-analysis/duels/*_d5.txt`):

| model (held-out MSE) | score vs gen 44 | Elo |
|---|---|---|
| retrain, no crafted (control, 0.1668) | 0.496 +- 0.013 | -3 |
| h64 + A (0.1643) | 0.480 +- 0.014 | -14 |
| h32 no board + AB (0.1669) | 0.538 +- 0.013 | +26 |
| h64 + AB (0.1501) | 0.566 +- 0.013 | +46 |
| h256 + A (0.1451) | 0.569 +- 0.013 | +48 |
| h256 + AB (0.1378) | 0.613 +- 0.013 | +80 |

- The control is even, so the gain comes from the features, not from the
  retrain or the float path.
- Strength follows held-out MSE.
- Fixed depth ignores the evaluators' cost: crafted is ~14k cycles per
  evaluation against gen 44's ~0.5k.

**Cost after making the float network sparse** (columns of nonzero inputs and
active units; 0.8 -> 0.096 s per move for h256 AB at depth 5):
- ~13.9k cycles per evaluation, of which features 8.8k.
- `craftedRow` always computes both tiers, even for A-only models. Easy
  saving later: tier A alone is 2.8k.

**Run ab-c1** (`run-exp ab-c1 arch/crafted_loop.sh`, GENS=3, 2026-11-15
~14:30; log `runs/ab-c1.log`, progress `runs/ab-c1/progress.log`):
- Starts from c_h256_AB. Each generation: 200k self-play positions at
  depth 5 with the crafted model, 40k training steps warm-started on a
  4-generation window (ab-1 gens 42-44 at first), lambda 0.8, then duels
  against ab-1 gen 44 and the previous model (1000 games, depth 5).
- **What to check:** whether the duel score against gen 44 keeps rising
  across generations (from 0.613), and whether each generation beats its
  predecessor. ab-1 plateaued at gens 30-44.
- Caveat: equal depth, not equal time.

**ab-c1 result** (finished 16:16; files `runs/ab-c1/gen_g/duel_*.txt`,
`train.txt`). Scores are the crafted model's, 1000 games at depth 5,
+- one paired standard error (~0.012):

| gen | vs ab-1 gen 44 | Elo | vs previous gen | Elo | held-out g44 MSE |
|---|---|---|---|---|---|
| 0 (c_h256_AB) | 0.613 | +80 | - | - | 0.1378 |
| 1 | 0.606 | +74 | 0.523 | +16 | 0.1387 |
| 2 | 0.586 | +61 | 0.511 | +8 | 0.1402 |
| 3 | 0.617 | +83 | 0.497 | -2 | 0.1454 |

- **No further climb.** Against the gen 44 anchor the score stays at
  0.59-0.62 (all within ~2 standard errors of gen 0). The head-to-head
  gains (+16, +8, -2) shrink to zero and do not show up against the
  anchor, i.e. at most ~+20 Elo, within noise.
- So the crafted features are a one-time step (~+80 Elo at equal depth),
  not a way out of the plateau: the self-play loop with the better
  evaluator plateaus again at once.
- Held-out MSE on ab-1's gens 43/44 rises as the window moves to the
  crafted model's own games; a distribution shift, not a strength signal
  (strength vs gen 44 does not fall with it).
- Reading: with the evaluator's capacity no longer the limit, the plateau
  sits elsewhere: the training targets (depth-5 search, lambda 0.8), the
  data (positions from depth-5 play, P >= 20 only), or depth itself.
  Candidates: deeper search for targets or self-play; more exact-solved
  targets (lower the solver threshold); equal-time matches to see what
  the step is worth after its 30x cost.

## Addendum: which crafted features matter, at the leaves, and line threats in the search

The developer asked: can the crafted features be pruned (many are a simple
step from each other), are there other motifs (piece arrangements, using
up the last of a type), and does "one placement away" help at all given
the search.

**Group ablation** (`arch/crafted_ablation.sh`, trainer option
`--crafted-drop`: the group's columns zeroed in training and test; h256,
mode AB, no monotone constraint, 80k steps, ab-1 gens 41-44). Seed noise:
c_h256_AB (seed 0) 0.1378 vs abl_base_s1 0.1370 on g44.

**Leaf set** (`cpp/ab_leaves.cpp`, `runs/nnue-analysis/leaves_c0.npy`):
60,485 positions the depth-5 search evaluates, sampled while c_h256_AB
plays itself (P >= 20), each labelled by a depth-7 search with ab-1 gen 44
(independent of the crafted features; if anything it favours gen 44), or
exactly when solved (25%). `arch/nnue_leaf_eval.py` scores models there.
- Leaves are lopsided (mean |target| 0.865): the search mostly looks at
  bad moves.
- No line stands at any leaf (the line extension searches on), so the
  standing-line groups (A_standing, B_breakers) are always 0 there (15%
  of training positions).
- The side to move has a line-making move at 92% of leaves (73% of
  training positions).

| model | held-out g44 | leaves | leaves P20-27 |
|---|---|---|---|
| gen 44 | 0.1676 | 0.2605 | 0.437 |
| nomono_s0 (retrain, no crafted) | 0.1668 | 0.2616 | 0.439 |
| c_h256_A | 0.1451 | 0.2273 | 0.368 |
| c_h256_AB | 0.1378 | **0.1428** | 0.233 |
| ab-c1 gen 3 | 0.1454 | 0.1543 | 0.246 |

Dropping one group (or a set), against c_h256_AB:

| dropped | held-out g44 | leaves |
|---|---|---|
| none (seed 1) | 0.1370 | 0.1435 |
| A_S_place / A_S_move / A_S_double | 0.1389 / 0.1384 / 0.1373 | 0.1426 / 0.1435 / 0.1444 |
| A_O_place / A_O_move / A_O_double | 0.1377 / 0.1385 / 0.1379 | 0.1441 / 0.1435 / 0.1438 |
| A_standing / B_breakers | 0.1401 / 0.1391 | 0.1442 / 0.1425 |
| B_S_making / B_O_making | 0.1380 / 0.1384 | 0.1447 / 0.1429 |
| **B_S_tactics** | 0.1384 | **0.1571** |
| B_O_tactics | 0.1397 | 0.1436 |
| all near (A place + move, both sides) | 0.1432 | 0.1458 |
| all making counts (B) | 0.1376 | 0.1445 |
| all standing | 0.1424 | 0.1462 |
| all opponent | 0.1429 | 0.1450 |

- At the leaves the crafted model's gain is 45% (0.261 -> 0.143), against
  17% on training positions. Tier B is most of it (A alone 0.227).
- One group carries it: B_S_tactics, four numbers for the side to move
  (line-making moves that win now, that leave one reply, that make two
  lines, and the fewest replies). Dropping it costs +10% at the leaves;
  every other group or set at most +2.4%.
- Everything else is redundant at the leaves, as the developer suspected
  for "one placement away"; on training positions the standing-line
  groups matter most (+3%), and they never occur at leaves.
- The per-class making counts add nothing beyond the tactics summary.

**Residual motifs** (`arch/nnue_motifs.py`, c_h256_AB on the held-out
sets, symmetry-averaged; `runs/nnue-analysis/motifs_c_h256_AB.json`):
- LightGBM on the residual from cell states, reserves, all crafted
  features and the tactics counts (trained gen 43, tested gen 44): R^2
  0.02. Top splits: P, legal-move counts, blunders.
- Cell pairs (stack state x frozen, up to symmetry): the strongest are
  small (+-0.02-0.06 on 2-30k positions, residual sd ~0.37): e.g. a frozen
  base+column stack next to a capital -0.056 (2.5k); no large motif.
- The last piece of a type: residual +0.022 when the side to move has no
  capitals left, -0.024 when the opponent has none (2-4k positions each).
- Repeated positions (noise floor) are too few (~170, all early) to say.
- So what the model still gets wrong is not a static pattern; label noise
  or deeper tactics.

**Line threats in the search** (`AB_QUIESCE`, `AlphaBeta::setQuiesce`,
`ab_duel` spec suffix `+q1`/`+q2`; off by default: ab_bench at depth 6,
300 positions, still 9188992 nodes, digest 41f7fa6eaf92eee5). At a depth-0
leaf with no line standing:
- 1: a line-making move after which the opponent has no reply is a win.
- 2: also, instead of standing pat, each line-making move is searched (the
  opponent's breaks by the line extension, then the network), once per
  leaf.
- Entry 22 extended only standing lines (a line made by the last move);
  "quiescence over line threats" was listed there as a lever, never tried.
- ab_bench, depth 6: mode 1 9.18M nodes, 2.79 s (+9%); mode 2 17.95M
  nodes, 4.64 s (1.8x), against 2.56 s.

Duels, 1000 games, score of A (+- ~0.012); `runs/nnue-analysis/duels/`
q_*.txt (depth 5) and t_*.txt (equal time):

| A vs B | depth 5 | equal time |
|---|---|---|
| gen 44 + q1 vs gen 44 | 0.543 (+30) | 0.513 at 50 ms (+9) |
| gen 44 + q2 vs gen 44 | 0.597 (+68) | 0.508 at 50 ms (+6) |
| crafted vs gen 44 | 0.613 (+80) | 0.338 at 100 ms (-117) |
| gen 44 + q2 vs crafted | 0.461 (-27) | 0.668 at 100 ms (+123) |
| crafted + q2 vs crafted | 0.540 (+28) | - |

- At equal depth the line-threat search recovers most of what the crafted
  features give, and the two partly add.
- **At equal time nothing beats plain gen 44**: the line-threat search's
  gain is about what its 2x cost buys in plain depth, and the crafted
  model loses ~120 Elo (30x per evaluation). In live play strength is set
  by nodes per second, not by the evaluation's quality.
- (The ablation was training on the GPU during these duels; the load is
  the same for both sides.)
- Where better evaluation and search can still help: the training
  labels. Self-play at fixed depth with q2 (or deeper) gives better
  targets for ~2x compute per generation; the test is whether the network
  trained on them beats gen 44 at equal time.
- Fixed: random openings can end the game (a line nobody can break); this
  crashed ab_leaves (SIGFPE, an empty move list) and would have crashed
  ab_duel. ab_leaves skips such games; ab_duel scores them as the game
  loop does. Openings with a legal move are unchanged.

**Minimal sets** (`arch/crafted_minimal.sh`; all other groups dropped):

| kept | held-out g44 | leaves |
|---|---|---|
| none (nomono_s0) | 0.1668 | 0.2616 |
| B_S_tactics (4 values) | 0.1563 | 0.1562 |
| + B_O_tactics (8) | 0.1548 | 0.1569 |
| + near-by-placement and doubles, both sides (56) | 0.1463 | 0.1488 |
| all 164 | 0.1378 | 0.1428 |

Four numbers give 88% of the crafted features' gain at the leaves
(0.262 -> 0.156 of 0.262 -> 0.143) and 40% on training positions; the
rest is spread thin over many groups.
