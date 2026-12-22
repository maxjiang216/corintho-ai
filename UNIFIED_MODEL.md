# A unified Corintho model and how to prove it is stronger

**Decision memo · 20 December 2026** · Based on `perf/on-main` at `1314e16`, the November experiments in this working tree, and the local run logs. The comparison target is one CPU thread per game. GPU training and batched self-play have their own cost budgets.

> **Update, 22 December 2026:** the [AlphaZero audit](worklog/AZ-CORRECTNESS-AUDIT.md) was finished after this memo. It invalidates the AZ-vs-AZ match results quoted below, and it found that the MCTS opponent in the alpha-beta matches had search errors. Those are fixed now, so re-measure first. [MODELS.md](MODELS.md) has the current order of work.

**Build one fast player.** Start with the generation 44 alpha–beta (AB) engine and its incremental 256-unit value network. Train it on positions from both AB and AlphaZero (AZ), using stronger searches and the exact solver to improve the labels. Let the same network learn to predict AZ move preferences and tactical threats during training. Export just the value network first. This gives us a direct test of whether the extra knowledge survives at the speed that made AB competitive.

**First experiment.** Freeze the generation 44 data and engine. Compare an unchanged retrain with a student trained on a sample of actual search leaves. Then add AZ supervision on the same positions. Run both through the existing int8 exporter and play timed matches. Delay the next long self-play run until one of these changes beats the control.

**What would count as a new best?** A repeatable, equal-time win over the strongest frozen AB opponent, with a separate win over the AZ reference, including on unseen strong openings. No experiment yet establishes that for the proposed model. There is no external rating claim here.

[Results](#what-the-matches-tell-us) · [Integration decisions](#what-to-incorporate) · [Model design](#proposed-model-and-training-loop) · [Next experiments](#experiment-order-and-promotion-criteria) · [Reproduction](#local-records-and-reproduction)

## What the matches tell us

**Scoring convention.** Match *score* is (wins + half the draws) / games. Earlier AZ experiments reported *decisive win rate*, excluding draws. Each percentage below uses the original convention. The horizon `P = 2 × total pieces in reserve + occupied spaces` bounds the remaining plies. A solve at P ≤ 27 is a decision to attempt an exact result, with a node cap.

### AlphaZero established a strong reference and exposed cycling

| Experiment | Result | Implication |
|---|---|---|
| [Corrected training data][sym] and [residual networks][recipe] | Two swapped move symmetries had misaligned 2 of 8 policy copies. After correction, masked residual 256×4 reached 60.2% policy top-1 against 51.0% for the masked 12×100 baseline. | Store one state, rotate state, mask and policy together, and normalize over legal moves. Keep all 96 move IDs even though at most 48 are legal. |
| [First matches][first] | At 1,600 searches each, 256×4, 384×4 and 512×4 won 53.6%, 59.8% and 65.1% of decisive games against `full-2/gen_1` (1,600 games each). The 512×4 took about 40% more self-play time than gen 93. | Keep the 512×4 residual policy/value model as the GPU teacher. The strong from-scratch recipe used a peak learning rate of 0.032. Warm starts used 0.01. |
| [Night 1][night1] and [night 2][window] | Night 1's chained rating gained 128 Elo, yet iteration 4 won only 51.9% against iteration 1. Widening replay from about 1.4 to a target of 4 large iterations yielded 70.2% against `full-2/gen_1` in 3,200 games. | Track actual coverage and fixed opponents. The wider run's first window had 28 of the planned 40 sample directories. |
| [Small generations][loop] | With four 25k-game generations in replay, generation 10 beat generation 5 at 60.3%. Against the same `full-2/gen_1` anchor it slipped from 70.5% to 68.9%. | A window measured only in generations hides large changes in data volume. More epochs on old data also improved loss while losing matches. |

The original 95-generation cloud run had [line-breaking defects][rules], an [incorrect draw backup][draw] and the symmetry error. Its rating chain is historical context. The [promotion audit][gate] also withdrew the earlier claim that the gate routinely passed noise. Use the corrected engine and fresh match results to compare models.

### Alpha–beta caught up through depth, then improved through self-play

The [first student][distill] learned from 3.73M AZ positions, using solver values at P ≤ 27 and the AZ network above that. At P 28–35, h1024 reached 0.051 mean squared error (MSE) against the teacher, close to a second AZ network's 0.055. That agreement alone did little for the initial player's strength.

[Search trials][absearch] and [int8 trials][int8] used `solve-0/gen_5` as the AZ opponent with 11,000 MCTS searches. Each row used the same 100 random four-ply openings with colours reversed, one CPU thread per side, and common adjudication at P ≤ 27. The original two-second AB limit was only a nominal budget.

| AB change | Mean depth | Nodes/s per thread | AB score |
|---|---:|---:|---:|
| Initial h1024 float | 5.5 | 147k | 28.5% |
| Solver-inspired ordering, standing-line extension, late-move reductions, fuller use of the clock | 8.1 | 241k | 44.5% |
| h256 float | 9.0 | 597k | 46.8% |
| h256 int8 | 9.6 | 1.12M | 48.5% |
| h256 int8 with incremental first layer | 10.0 | 1.46M | 52.75% |
| Fused leaf path in that experiment | 10.2 | 1.96M | 53.25% |

The first row actually used 1.60 s versus 2.29 s for MCTS. The last used 1.72 s each. The last few results were compatible with parity at this sample size. The later discovery of int16 overflow on self-play weights supersedes the accumulator choice in that last row.

**The strongest historical evidence for AB comes from the [from-scratch loop][abloop].** The saved `pipeline/runs/ab-1/gen_*/match.txt` files give the following results against the same AZ opponent. The runs reused opening seeds, so the generations are correlated. Training began with a random network, played at depth 5, and increased the search weight in unsolved targets from 0.3 to 0.8 as the network learned. The final generation used 800,372 new positions from 43,662 games and 3.20M rows across four generations.

| Generation | Games | AB wins / draws / losses | AB score | Mean seconds per move, AB / AZ |
|---|---:|---:|---:|---:|
| 5 | 200 | 107 / 6 / 87 | 55.0% | 1.68 / 1.61 |
| 10 | 200 | 115 / 3 / 82 | 58.25% | 1.69 / 1.60 |
| 15 | 200 | 108 / 6 / 86 | 55.5% | 1.70 / 1.70 |
| 20 | 200 | 117 / 8 / 75 | 60.5% | 1.67 / 1.70 |
| 25 | 200 | 120 / 1 / 79 | 60.25% | 1.66 / 1.68 |
| 30 | 400 | 239 / 8 / 153 | 60.75% | 1.67 / 1.67 |
| 35 | 400 | 235 / 15 / 150 | 60.625% | 1.66 / 1.68 |
| 40 | 400 | 227 / 11 / 162 | 58.125% | 1.70 / 1.71 |

Generation 30 won 47 opening pairs, lost 3 and split 150. Progress flattened by the last few evaluations. **Generation 44 is the last trained checkpoint and the November reference. Its directory contains no scheduled AZ match.** Generation 45 stopped during self-play. Re-match 30, 35 and 44 with the corrected engine before naming an incumbent.

### The strongest leaf evaluator lost on the clock

The [November study][nov] compared a plain network to 113 static features plus 51 tactical features. It also tried checking immediate line wins at leaves (`q1`) and searching line-making moves and replies (`q2`). All three variants faced plain generation 44. Each cell covers 500 opening pairs.

| Variant | Depth 5 score (95% interval) | Timed score (95% interval) | Budget per move |
|---|---:|---:|---:|
| h256 with all 164 features | 61.3% (58.8–63.8) | **33.8% (31.4–36.2)** | 100 ms |
| Generation 44 + q1 | 54.3% (52.0–56.6) | 51.35% (49.0–53.7) | 50 ms |
| Generation 44 + q2 | 59.7% (57.3–62.1) | 50.8% (48.6–53.0) | 50 ms |

I recomputed the intervals from `pipeline/runs/nnue-analysis/duels/*.err`. Average the two results for each opening, then take the mean ± 1.96 × sample standard deviation of pair means / √500. The depth-5 crafted player was side B, so its scores are inverted from the log. These intervals cover match variation for fixed weights. They exclude training-seed variation. Timed runs used a depth ceiling of 64. The crafted side averaged 103 ms against 95 ms for plain AB.

- **Why retain the features for training?** On 60,485 leaves sampled from crafted depth-5 play, the plain retrain scored 0.2616 MSE, all features 0.1428, and just four side-to-move tactical inputs 0.1562. Those four count line-making moves that win immediately, leave one reply, or make two lines, plus the minimum reply count. They recovered 88% of the MSE reduction. The experiment supplied them as inputs. Predicting them as auxiliary targets remains untested.
- **Why collect leaves separately?** A line stood on 15% of training positions and zero sampled leaves because AB extends forced replies. A line-making move existed at 92% of leaves. A quarter of leaf labels were exact, the rest came from generation 44 at depth 7. Sample plain AB leaves too, since this test reflects the crafted player's search.
- **Why stop the crafted loop?** Full evaluation cost roughly 30× as much. At depth 5, `ab-c1` scored 61.3%, 60.6%, 58.6%, 61.7% against generation 44 over generations 0–3. The initial gain persisted without a clear upward trend. Neither timed quiescence result rules out a small gain.

## What to incorporate

The speed measurements below use different workloads, mostly on an i7-12700H and RTX 3060 Laptop GPU. Each comparison stands on its own. Multiplying the ratios would double-count changes and ignore bottlenecks that moved. The [October profiles][profile] attributed about 62% of AB cycles to network evaluation, which is why the proposed model keeps the existing leaf path.

| Status | Component | Decision and evidence |
|---|---|---|
| In `origin/main` through `26f9920` | [C++ rules and MCTS][perf] | Share one rules engine. Preserve LTO, bitboards, arena allocation, corrected buffer sizing and node recycling, dynamic scheduling, contiguous child statistics, vectorized selection and compact batch slots. Early engine gains were 1.83× single-thread and 1.69× multithread. Removing the serial gather later saved 16% of engine plus gather time at 20 threads. |
| In main | [GPU pipeline][gpu], [TensorRT][trt] and [queueing][queue] | Use the C++ driver, compact I/O, folded BatchNorm and two groups of 2,000 games for teacher self-play. The first pipeline ran 25k-game generations in ~6.9 min. Compact TensorRT cut call time from 3.97 to 1.94 ms and self-play wall time by 22% in a later comparison. Queueing calls saved another 7–11% in its test. Recheck precision against fp32 for each teacher. |
| In main | [Exact solver][solver] and [line detection][sat] | Keep null-window solves, history, four-way table buckets, line-making masks and the proven board kernels. [Rechecking #172][rebase] on 5,271 positions at P ≤ 27 gave 29.77M → 24.70M nodes and 3.22 → 2.47 s with identical results. |
| On `perf/on-main` | [AB search and training][speed] | Carry over staged table and killer moves, rules ordering, skipped leaf move generation, sparse int8 layers, grouped units at export (`--perm-data`) and CUDA graph training with scheduled AdamW beta1. Depth-5 self-play took 31.51 → 12.78 s per 50k positions at 18 threads in the pre-rebase test. Training took 165.4 → 45.2 s for 80k steps. Repeat the paired strength check after integration. |
| On `perf/on-main` | [Accumulator fix and ordering][rebase] | Require int32 incremental sums. In the backup branch's gen 44 study, 11.7% of 200k rows exceeded int16 range. The speed penalty is worth numerical correctness. Rules plus staging took 1.33 s against 1.69 s for the best scored ordering with killers despite searching more nodes. Keep killers in AB. They slowed the exact solver. |
| On `perf/on-main` | [Line-making children first][children] and [48-move bound][bound] | Keep the two-mask traversal (12% fewer cycles at P ≤ 27, identical nodes and results) and 48-entry child arrays (neutral). Benchmark the uncommitted branch-free sort independently. |
| Working tree only | [November tools][nov] | Preserve the duel, leaf sampler, crafted features, optional quiescence and AB fuzz tests as separate reviewable changes. Keep expensive features and quiescence disabled in the serving baseline. The November notes and tools need to accompany any shared reproduction package. |
| Backup branch only | Opening diversity | Recover the analysis and options from `backup/clever-babbage-2026-10-22` selectively. Commits `959857c` and `49ad336` prototype random orientation and a book. The full agreed design in `a9da2a1` remains experimental. |

**Defer further low-level work** on PGO, generic evaluation caching, graph search, earlier child prefetch and lazy quiet-child construction. Only 6% of MCTS rows repeated within a search. [Sharing a self-play tree][shared] increased fresh rows from 69% to 87% at fixed new searches, so it merits an isolated training trial. [Earlier prefetch][prefetch] cost 5–15% and [lazy children][lazy] cost 2–6% more cycles. Reopen these only with a profile of the new workload.

### Use the solver without removing the positions that need training

| Intervention in AZ training | Observation at generation 5 | Decision |
|---|---|---|
| [Stop self-play at P ≤ 27][stop] | Against the same start, 24.1% decisive wins compared with 57.1% for normal play. Even adjudicating both sides at 27 recovered only 39.9%. | Preserve late-game rows. Search reaches them from earlier roots. |
| [Generate a solver continuation][playout] | 46.4% against `solve-0`, with drift in late-game values. | Keep the search's own position distribution as the control. |
| [Relabel normally played games][relabel] | 9% of values changed for 6.7% more self-play time. Relabel won 46.7% against one baseline and 51.8% against its replicate. The replicate itself won 47.5% against the first. | Leave AZ relabelling and [per-node solving][node] off by default. Compare training across seeds. The observed variation was about ±25 Elo after five generations. |

AB already keeps playing and stores separate search, outcome and exact labels. Retain this behavior. For live play, try a **budgeted root solve** at P ≤ 27 and use a verified move preserving the result. On timeout or an unknown result, fall back to AB with time reserved for it. A match adjudicated at 27 does not test move selection or clock use there. Require played-out matches too.

## Proposed model and training loop

```text
AB self-play roots and sampled leaves ─┐
AZ positions, legal masks and visits ──┼─► common replay ─► one 70 → 256 → 32 trunk
Solver results and deeper searches ────┘                         │
                                         ┌───────────────────────┴────────────────┐
                                     value head                       policy and tactics heads
                                         │                                  training only
                               existing int8 export
                                         │
                         timed AB with a budgeted root solve
```

1. **Keep the player compatible.** Start from `ab-1/gen_44/net.pt` with clipped ReLU, a tanh value, 64/16 reserve-monotone split, layer-two weights clipped at ±1.98 and random symmetry augmentation. Use the existing incremental [SmallNet][small]. [Hard symmetry tying][mono] lost accuracy. Monotone and plain students scored 49.5% and 49.0% against MCTS, too close to settle the constraint. Test removing it separately. Eight-way averaging cut gen 44 root MSE from 0.1676 to 0.1574. Try a training penalty for differing values across two orientations before paying for multiple evaluations in play.
2. **Join the data explicitly.** Reuse [AZ compaction][dataset] and the [AB row layout][rows]. Store 70 inputs as integers scaled by four, reserves for the mover first, and values in [−1, 1] from that player's perspective. Preserve run, game, ply, P, root/leaf, search settings, source model and label validity. Keep legal masks and visit distributions optional. Split by game before augmentation, exclude symmetry-equivalent held-out states, and report overlap. Track P 20–27, 28–35 and 36+ separately. Audit leaves below 20 before expanding the current training range.
3. **Set one value target per row.** Use a confirmed exact value first. Otherwise keep the mature AB root target `0.8 × search + 0.2 × outcome`. The outcome uses the first solved position backed up to the mover when available. Use depth-7 or q2 search alone on unsolved leaves with no outcome. Use AZ outcomes on AZ-only rows and test teacher values as a separate treatment. Convert raw AB scores through `searchValue` before mixing. Never turn a capped solve into a training draw.
4. **Add supervision without extra leaf work.** On AZ rows, predict the 96-way MCTS visit distribution with masked cross-entropy. On sampled AB positions, predict the four tactical quantities from the trunk using normalized counts. Compute each auxiliary loss only over rows with that label. Start with value MSE alone, then add one head at a time. Keep the existing monotone projection on the value path. Strip auxiliary weights at export and check value parity. If policy helps, test using it once at the root for ordering as a separate timed experiment.
5. **Control compute.** Hold batch size, update count, replay size and random seeds fixed for the first comparisons. Log CPU time for relabelling and GPU time for fitting. Compare surviving variants again at equal total training time. Replacing a fraction of shallow labels with stronger ones may buy more than doubling every search.

### Restore opening coverage deliberately

The backup branch's [variety study](#local-records-and-reproduction) measured 800k positions at depth 5. Four random opening plies plus temperature sampling gave 99.7% distinct positions up to symmetry in 275 s. Disabling sampling gave 85.5% in 162 s. Random search orientation recovered 92.3% in 160 s. A 10k-position near-best book plus random orientation took 126 s and gave 77.7% distinct positions, **with no rows at P ≥ 44**. The first player won about 8% from that book versus 39% with random openings. Test both distributions.

Implement the recorded book proposal as its own experiment. Build the whole tree each generation from depth-3 moves within 0.07 of the best in value units. Merge symmetric positions, remove decided starts and aim for roughly one book start per game (~50k). Use 95% book starts and 5% uniform distinct ply-3 starts. Play depth 5 with zero temperature and random orientation. Write each book position once with its own depth-5 label and the mean outcome of games passing through it. Keep search-only labels for unvisited positions. Check opening coverage, first-player wins and value error by colour before adopting it.

## Experiment order and promotion criteria

These are proposed budgets and gates. Freeze them before seeing the results.

1. **Make the comparison trustworthy.** Extend `pipeline/cpp/ab_duel.cpp` to accept two independent int8 networks. Both `small` players currently share one file. Add shared opening files to it and [ab_match][match], guard empty legal lists in the latter's opening loop, and report exhausted solves separately. Both tools currently score a second cap as half a point. Check self-vs-self, rule and sample symmetries, value signs, full vs incremental evaluation and the solver corpus. Run the [benchmark checks][bench] and fuzz cases before changing search.
2. **Establish baselines.** Play generations 30, 35 and 44 against each other and `solve-0/gen_5`. Calibrate MCTS searches to actual elapsed time on the test machine. Keep the historical four-ply suite for continuity and reserve separate near-best and normal-start tests. Freeze the strongest opponent using development games only.
3. **Screen students on frozen replay.** Use `ab-1` generations 41–44, warm-start from 43, 80k updates, batch 4,096, three paired seeds. Generate fresh test games and leaves. The old g43/g44 sets have already guided many choices. Start with these comparisons, keeping the total number of sampled rows constant.

   | Comparison | Change from the control | Question |
   |---|---|---|
   | A | Reproduce the generation 44 recipe | How much variation comes from retraining? |
   | B vs A | Replace 10% of root samples with plain AB leaves labelled at depth 7 or solved | Does training where inference happens help? |
   | C vs B | Add the four tactical prediction targets on the same rows | Can the network learn tactics without computing them in play? |
   | D vs B | Label a fixed subset of B's roots with AZ MCTS visits and train the policy head | Does AZ move choice improve the shared representation? |
   | E vs B | Relabel the same unsolved leaf subset using q2 at the same depth | Does extra tactical search buy enough to pay for generating labels? |

   Measure value error by P, sign accuracy on solved positions, policy top-1, symmetry spread, evaluator cycles, depth and nodes/s. Screen each export at depth 5 and 100 ms per move. Combine only changes that help timed play. Then test mixing in AZ-generated positions against an equal-sized AB-only control, separately from adding the policy loss.
4. **Test sustained learning.** Continue the best student and an unchanged control from a common checkpoint for 10 generations with at least three paired seeds. Compare every five generations. Test the book and a wider, subsampled window separately. Use new run directories and fix [ab_loop.sh][abscript] so the run seed offsets both self-play and training. Today `SEED` affects initialization while later steps use the generation number. Record distinct states per hour and strength per training hour.
5. **Confirm once on held-out openings.** Preselect one finalist. Start with 1,000 paired-colour games per opponent at the primary historical budget (~2 s per move), plus 100 ms as a secondary check. Play each opening twice, reverse colours and keep raw per-game logs. Report wins/draws/losses, score, pair wins/splits, actual mean and p95 time, solver caps, and results by opening family and colour. Repeat with adjudication disabled to test endgame play.

For promotion, require the lower 95% confidence bound on primary score to exceed 50% against both frozen opponents, with consistent gains across training seeds and no material regression on strong openings or in played-out games. Estimate match uncertainty by opening pair and report training-seed spread separately. If the interval crosses parity, keep the incumbent. Do not select a winner by chaining predecessor wins or repeatedly checking the same test set.

### Implementation traps to cover in tests

- [Leaf rows][leaves] store `NaN` for outcome. The current [target mixer][trainer] would spread that NaN into unsolved targets even with a zero outcome weight. Branch on label availability before arithmetic and assert finite training targets.
- Only AZ rows with actual visit targets contribute policy loss. Validate transformed moves against legality recomputed by the engine. A fixed-depth fail-low bound from AB is unsuitable as an exact policy score.
- A GPU-trained student still needs a matching CPU export. Compare float vs quantized predictions, verify full vs incremental int8 exactly, and measure the final executable. Browser deployment needs separate rules, runtime and latency checks.

## Local records and reproduction

The checkpoints and raw logs in `pipeline/runs/` are local and ignored by Git. Preserve the files, full hashes, source revision, working-tree changes, seeds, compiler flags, hardware and opening lists with each result. The following SHA-256 prefixes identify the files used for this review.

| Relative to `pipeline/runs/` | SHA-256 prefix |
|---|---|
| `ab-1/gen_30/net.bin` | `35b6def00c8b56d5` |
| `ab-1/gen_35/net.bin` | `59847ba9e57f9cb6` |
| `ab-1/gen_44/net.bin` | `205bfea097bf70bc` |
| `ab-1/gen_44/net.pt` | `73be821aefdb434b` |
| `solve-0/gen_5/model.onnx` | `8c695753e2d2b4c0` |

From the repository root, with the [pipeline toolchain][setup] and local checkpoints available, reproduce the fixed-depth check and locate the historical evidence.

```bash
git show a9da2a1:worklog/2026-09-25-nn-architectures/2026-10-16-27-self-play-variety.md
cd pipeline
cat runs/ab-1/gen_{5,10,15,20,25,30,35,40}/match.txt
cat runs/nnue-analysis/duels/{c_h256_AB_d5,q_q1_vs_small,q_q2_vs_small,t_*}.txt
out=$(mktemp -d)
make -j4 BUILD="$out" "$out/ab_bench"
AB_MAX_DEPTH=6 AB_CHECK_INCREMENTAL=1 AB_CHECK_LINES=1 \
  "$out/ab_bench" runs/ab-1/gen_44/net.bin ../bench/results/solver-positions.bin 32 40 300
```

**Verified on 20 December.** Fresh Clang 20 builds on the i7-12700H returned 9,188,992 nodes and move digest `41f7fa6eaf92eee5` on 300 positions in both native and AVX2 fallback builds. For the latter, use a fresh build directory and add `-mno-avxvnni` after `-march=native` in `CXXFLAGS`. Both passed the incremental and line checks. This verifies the fixed-depth sample only. The match tables use saved runs. No new model was trained for this review.

[perf]: worklog/2026-09-20-performance-and-plateau-investigation/README.md
[rules]: worklog/2026-09-20-performance-and-plateau-investigation/2026-09-20-04-line-breaking-fix.md
[draw]: worklog/2026-09-20-performance-and-plateau-investigation/2026-09-22-17-terminal-propagation.md
[gate]: worklog/2026-09-20-performance-and-plateau-investigation/2026-09-21-12-the-promotion-gate.md
[gpu]: worklog/2026-09-20-performance-and-plateau-investigation/2026-09-25-29-gpu-pipeline.md
[sym]: worklog/2026-09-25-nn-architectures/2026-09-25-03-supervised-bench-masking-symmetry-bug.md
[recipe]: worklog/2026-09-25-nn-architectures/2026-09-25-04-recipe-size-first-matches-overnight.md
[first]: worklog/2026-09-25-nn-architectures/data/first-matches.txt
[night1]: worklog/2026-09-25-nn-architectures/2026-09-26-05-night-1-plateau-and-cycling.md
[window]: worklog/2026-09-25-nn-architectures/2026-09-26-06-wide-window-and-small-generations.md
[loop]: worklog/2026-09-25-nn-architectures/data/loop-1-matches.tsv
[distill]: worklog/2026-09-25-nn-architectures/2026-10-03-21-small-value-networks.md
[absearch]: worklog/2026-09-25-nn-architectures/2026-10-03-22-alpha-beta-vs-mcts.md
[int8]: worklog/2026-09-25-nn-architectures/2026-10-03-23-int8-small-network.md
[abloop]: worklog/2026-09-25-nn-architectures/2026-10-04-25-alpha-beta-self-play.md
[nov]: worklog/2026-09-25-nn-architectures/2026-11-15-34-nnue-weight-analysis.md
[trt]: worklog/2026-09-25-nn-architectures/2026-09-25-01-gpu-bound-tensorrt-compact-io.md
[queue]: worklog/2026-09-25-nn-architectures/2026-09-26-09-driver-queueing-and-pipelining.md
[solver]: worklog/2026-09-25-nn-architectures/2026-09-26-08-endgame-solver.md
[sat]: worklog/2026-09-25-nn-architectures/2026-10-21-26-sat-superoptimized-line-detection.md
[rebase]: worklog/2026-09-25-nn-architectures/2026-10-22-28-rebase-onto-172.md
[profile]: worklog/2026-09-25-nn-architectures/2026-10-22-29-perf-and-magic-trace.md
[speed]: worklog/2026-09-25-nn-architectures/2026-10-16-27-alpha-beta-engine-speed.md
[children]: worklog/2026-09-25-nn-architectures/2026-10-22-30-line-making-children-first.md
[bound]: worklog/2026-09-25-nn-architectures/2026-10-22-32-max-legal-moves.md
[shared]: worklog/2026-09-25-nn-architectures/2026-09-26-17-shared-self-play-tree.md
[prefetch]: worklog/2026-09-25-nn-architectures/2026-10-22-31-prefetch-at-build-not-adopted.md
[lazy]: worklog/2026-09-25-nn-architectures/2026-10-23-33-lazy-children-not-adopted.md
[stop]: worklog/2026-09-25-nn-architectures/2026-09-26-18-solver-endings-hurt-training.md
[playout]: worklog/2026-09-25-nn-architectures/2026-09-26-19-solver-plays-games-out.md
[relabel]: worklog/2026-09-25-nn-architectures/2026-09-26-20-exact-relabelling.md
[node]: worklog/2026-09-25-nn-architectures/2026-09-26-15-node-solver-and-proven-endings.md
[small]: pipeline/cpp/small_net.h
[mono]: worklog/2026-09-25-nn-architectures/2026-10-03-24-symmetric-and-monotone-small-networks.md
[dataset]: pipeline/arch/dataset.py
[rows]: pipeline/cpp/ab_selfplay.cpp
[match]: pipeline/cpp/ab_match.cpp
[bench]: bench/README.md
[abscript]: pipeline/arch/ab_loop.sh
[leaves]: pipeline/cpp/ab_leaves.cpp
[trainer]: pipeline/arch/nnue_distill.py
[setup]: pipeline/README.md
