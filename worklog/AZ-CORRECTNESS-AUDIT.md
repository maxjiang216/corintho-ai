# Corintho AlphaZero correctness audit · 20 December 2026

**Suspend decisions based on the AZ match tables.** The driver feeds the wrong evaluations into search when it switches models. Servicing the outstanding requests changed **642 of 1,600** archived game scores. Separately, repeated game seeds and validation leakage undermine the training comparisons. Keep the existing checkpoints and data for diagnosis. The outcome labels passed independent replay, but the saved policies cannot supply the full visit targets proposed in [UNIFIED_MODEL.md](../UNIFIED_MODEL.md).

> **Update, 22 December 2026: all twelve findings now have a fix in the code.** The report below describes the code before the fixes, at `1314e16`, and its line numbers refer to that version.
>
> | Checked after the fix | Result |
> |---|---|
> | Unit tests, including new ones for findings 1, 3 and 4 | 53 of 53 pass |
> | Finding 2: two self-play runs with adjacent seeds (48 games each) | no shared games |
> | Finding 5: policy targets in those runs | 87-89% of rows have more than one visited move; before, every row from ply 6 was one-hot |
> | Finding 9: the two browser move sequences | both now correct |
> | Finding 10: the capped-solver job | stops with an error instead of writing 16 draws |
>
> **Not checked after the fix:** the exported policies on the GPU (4), the validation split on real replay (6), the TensorRT cache (7) and resume after a failure (11). No archived match has been replayed with the fixed driver, so the strength effect is still unknown. The scripts in `az-audit/` patch the old source and need updating before they run on the fixed code.

## Confirmed findings in priority order

### 1. Critical · AZ matches consume another model's predictions

[`corintho_play.cpp:701–720`](../pipeline/cpp/corintho_play.cpp#L701), [`trainer.cpp:284–310`](../corintho_ai/cpp/src/trainer.cpp#L284), [`selfplayer.cpp:447–463`](../corintho_ai/cpp/src/selfplayer.cpp#L447). A move can queue the opponent's first evaluation immediately. When the outgoing model has no more requests, the driver flips `to_play` and calls `doIteration` again with the old buffers. Already pending rows are consumed before the incoming network runs. This also happens on later turns, including batches of subtree leaves.

**Minimal test.** Run two test games, one per colour. At the first switch, check `trainer.num_requests(1)` before advancing. One game already needs its second player's root evaluated. Give the two networks opposite constant values and distinct favourite moves. Require every consumed prediction to match the requesting model, game and state. The existing `tests/cpp/trainer_test.cpp:143–184` repeats the faulty loop with random numbers and checks only sizes and completion.

**Measured effect.** I replayed `pipeline/runs/solve-0/gen_5/match_gen0`, seed 7005, 14 threads, 1,600 searches, 16 per batch, TensorRT fp16, no solver. All 1,600 baseline scores matched the saved `game_scores.txt` byte for byte. There were 800 pending rows at the first switch and 537,737 across 32 switches. In 537,734 cases even the state differed from that buffer slot's last input. A temporary control serviced those pending requests with the incoming model before the next iteration. No other search change was enabled.

| Generation 5 vs 0 | W | D | L | Decisive wins | Score including draws |
|---|---:|---:|---:|---:|---:|
| Archived and replayed | 890 | 42 | 668 | 57.12% | 56.94% |
| Service pending evaluations | 1,356 | 9 | 235 | 85.23% | 85.03% |

550 scores improved, 92 worsened. The second row measures sensitivity to one change. The other search issues below still prevent a reliable rating. The diagnostic extra calls bypass the driver's timing and row counters.

**Reach.** Present in the C++ driver from `2c1e265`, in the recorded `d3690ce` source and at HEAD. The legacy `corintho_ai/python/main.pyx:154–177` has the same sequence. Treat all results from this test path as compromised, including first architecture matches, overnight chains, loop and solver comparisons, and promotion decisions in `pipeline/run.py`. I found 55 local test JSONs one level below generation/iteration directories across full-2 (4), night-1 (24), night-2 (5), loop-1 (7) and five solver/relabel runs (15). Only the table above was replayed at historical scale. The old cloud binaries and any changed promotions are unknown. Training with `to_play=-1` and the single MCTS opponent in `ab_match.cpp:185–201` bypass this switch. The residual loop has no promotion gate, so this finding alone does not invalidate its saved game results.

### 2. High · Overnight self-play repeats entire games across the train/validation boundary

[`overnight.sh:83–91`](../pipeline/arch/overnight.sh#L83) increments the seed by one per directory. [`corintho_play.cpp:376–388`](../pipeline/cpp/corintho_play.cpp#L376) also increments it by one per chunk. With 25,000 games and 2,000 per chunk, adjacent directories share 12 of 13 chunk seeds. Within an iteration they also share a model. The last chunk uses only the first 1,000 games of a stream.

**Reproduce** with two calls on the same model using seeds 4001 and 4002, two chunks each. Compare the second chunk of the first call against the first of the second call by game, allowing for finish order. Require disjoint RNG streams across directories except for deliberate paired comparisons. [duplicates.py](az-audit/duplicates.py) hashes contiguous sequences of states, values and policies between empty boards and also checks whole rows.

| Saved evidence | Observed |
|---|---|
| `night-1/it4/data.npz`, ten new directories | 43,000 distinct complete games among 250,000. The nine new training sources have 41,000 among 225,000. |
| Same iteration, held-out source | 23,000 of 25,000 **whole games** already in training. 689,373 of 732,211 rows match training including both targets. |
| `night-2/it1/data.npz`, 35% row sampling | 211,729 of 255,922 validation rows match training including both targets. Sampling removed game boundaries. |

The arithmetic predicts 21 full distinct seeds and one half seed, exactly 43,000 games. Present in the overnight sources (`ae47343`, `211f2ab`, merged in `abe87c8`). This reduces effective coverage and compromises validation, including the starting model for `solve-0`. It does not establish the strength cost. Revisit the window and cycling interpretations in architecture entries 05–06.

The current [loop.sh:116–119](../pipeline/arch/loop.sh#L116) also advances seeds by one per generation, but the model changes. Adjacent `solve-0` generations 1–5 had **zero** matching complete state-plus-policy sequences in my comparison. By design `relabel-27` and `solve-0` generation 1 share all 746,245 states and policies, with 67,093 changed values. Do not treat those two datasets as independent.

### 3. High · Search backs up decisive leaves with the wrong sign

[`trainmc.cpp:761–776, 829–837`](../corintho_ai/cpp/src/trainmc.cpp#L761). The terminal and exact-leaf paths move to the parent, add the leaf's own value, then negate. A losing child should contribute **+1** to its parent. It contributes **−1**. The neural evaluation path at lines 338–348 flips between nodes correctly. The discrete win, draw and loss flags are separate and can be right while the sums that guide other branches are wrong.

**Regression.** Replay the `win` prefix in [cases](az-audit/cases) with [mcts.cpp](az-audit/mcts.cpp), seed 42, uniform priors, zero neural values, noise off. The only move, 6, wins immediately. Relative to the initial root sum the increment is −1 instead of +1. In the two-ply `loss` prefix, 92 then 6 is forced. The root increment is +1 instead of −1, including when the first child is solved with node horizon 48 and cap 5,000. Assert the delta at each depth independently of the result flags.

**Separate root offset.** A fresh root starts at zero ([node.h:256](../corintho_ai/cpp/include/node.h#L256), `trainmc.cpp:174–195, 228–237`), yet `receiveEval` subtracts the provisional +1 used for ordinary new leaves. A root-only evaluation of 0 should sum to 0. It sums to −1. Thus the one-ply win finishes at −2 and both solved draw fixtures at −1. Check a fresh root before any child, then a retained child. This offset affects reported root estimates. Root selection uses child statistics.

**Impact.** With only the two parent contribution signs inverted in a temporary build, CPU gen_93, seed 42, 80 games, six threads, 128 searches, 16 per batch, 70 games changed state sequences, 72 changed policy sequences and 31 changed outcomes. The strength effect remains unknown. Terminal logic dates to `44d665c`, fresh-root accounting to the 2023 search (`4f2a60d`, `a4967ba`), and per-node solving is present at `d3690ce`. Shared TrainMC affects self-play, AZ matches, and MCTS in AB comparisons. The optional node solver was off in `solve-0`. Browser `web/trainmc.js:357–366` repeats the terminal sign order. Existing outcome rows describe the games actually played.

### 4. High · The compact export sometimes gives every legal move probability zero

[`export.py:26–29`](../pipeline/arch/export.py#L26) takes softmax over all 96 logits. [`model.py:183–199`](../pipeline/model.py#L183) narrows to fp16 before [`trainmc.cpp:246–261, 298–322`](../corintho_ai/cpp/src/trainmc.cpp#L246) filters and normalizes. Illegal logits can dominate a model trained only on legal logits. Rounding can erase **all** legal mass. Search divides by zero, creating NaNs before conversion to integer priors. The eventual integer result is not portable.

**Reproduce** with zero-based row 35,601 of `solve-0/gen_5/data.npz` and the generation 5 ONNX model. All 37 legal entries were zero on both backends. Require positive finite legal mass and compare legal-normalized probabilities to a masked fp32 softmax. Include a synthetic large illegal logit. Test the actual exported path, since fp32 algebra alone misses this case.

| Backend on the same 32,768 positions | Mean / max absolute value error | Zero legal mass | Max legal policy error on positive-mass rows | Legal top move changes on those rows |
|---|---:|---:|---:|---:|
| ORT CUDA, compact | 1.02e−7 / 4.11e−6 | 21 | 0.4611 | 5 |
| ORT TensorRT fp16, compact | 0.000801 / 0.02214 | 15 | 0.2744 | 63 |

Compact path from `abe87c8`. Copies of the archived TensorRT engines for generations 0 through 5 had 10, 7, 10, 15, 15 and 15 zero-mass rows respectively on this same sample. Generation 4 played generation 5's games. Historical search calls were not recorded, so their failure rate is unknown. The distillation value loader uses PyTorch's value head directly.

### 5. High for reuse · Most saved policies discard the visit distribution

[`trainmc.h:169`](../corintho_ai/cpp/include/trainmc.h#L169), [`trainmc.cpp:148–163, 366–452, 513–514`](../corintho_ai/cpp/src/trainmc.cpp#L148). Unresolved openings through ply 5 normalize visits over non-losing children. Ordinary later moves, proven roots and solver continuations store only the chosen action. This implemented temperature convention predates the residual loop (`4312c11`). The mismatch is with the proposed use in `UNIFIED_MODEL.md:120,154` and the worklog description of visits.

**Test.** Fresh chunk seed 12202026, game 0, ply 6 has 1,238 visits on move 61 and 194 on 58, among others. The target gives 61 all the mass. 69,460 fresh unresolved rows had multiple eligible visited moves and a hard target. In `solve-0/gen_5`, all 597,698 rows from ply 6 onward were one-hot, plus 79 earlier rows. Require explicit target kind and visit counts before using a row for full visit supervision. The discarded counts cannot be recovered from the compact files. This applies across the AZ replay and its students trained on policy. The existing value-only NNUE targets do not use that column.

### 6. High for evaluation · The validation split leaks games, states and earlier training rows

[`sup.py:290–304, 335–361`](../pipeline/arch/sup.py#L290), [`loop.sh:129–136`](../pipeline/arch/loop.sh#L129), present in `abe87c8` and the archived run. The 2% split samples rows independently and changes each generation. It estimates fit to familiar games. It cannot measure generalization to independent games.

**Regression.** Recreate the CUDA permutations for generations 4 and 5 using generator seeds 5 and 6. Infer game starts from empty boards and compare exact board bits and six reserves, then canonicalize over all eight transforms. Require disjoint games and report or exclude equivalent states, including all earlier warm-start training data. For generation 5, all 45,235 validation games also contributed training-pool rows. Of 59,756 validation rows, 34,798 match a training state exactly, 39,897 match up to symmetry and 44,019 were in generation 4's training pool by row identity. These groups overlap. Pool membership does not prove a row reached an optimizer step. The last incomplete batch skips 3,524 shuffled rows per epoch.

The reported metrics reproduce exactly (value MSE 0.3839544, policy CE 1.1346465, top-1 0.7017371). The split affects the interpretation of metrics across `loop-1` and the solver runs. The loop always saves the final epoch. All five `solve-0` result records also report that epoch as best. No validation-based model substitution was found.

### 7. High if a path is reused · TensorRT can serve old weights after replacing ONNX

[`backend.cpp:61–83, 199–204`](../pipeline/cpp/backend.cpp#L61), `abe87c8`. The cache directory depends on the parent directory. On this installation the generated engine filename is identical for generations 0–5 despite distinct weights.

**Regression.** Prime a disposable directory with generation 5, replace its ONNX with generation 4 while keeping the cache and start a new process. Require predictions to agree with an isolated generation 4 export. Instead all 32,768 outputs were byte-identical to generation 5 (SHA-256 prefix `ecf1ed4c1ae34269` vs clean generation 4 `bda4f1d7b3cf07c8`). This can also affect two same-architecture files beside each other. Use immutable directories or include the ONNX digest in the cache path.

**No observed swap in solve-0.** Each generation has its own directory. On copied historical engines, each value output was closest to the matching PyTorch checkpoint. Mean absolute errors were 0.00070–0.00126 on the diagonal and at least 0.0375 off it. No saved match is known to have used a stale engine.

### 8. Medium · Equal visits favour the opponent and the fallback truncates priors

- [`trainmc.cpp:495–508`](../corintho_ai/cpp/src/trainmc.cpp#L495), `4f2a60d`. For tied visits it maximizes the child's evaluation, which belongs to the opponent. With two one-visit children 48 and 49 valued −0.75 and +0.5, require 48. The deterministic three-search test picks 49. I saw 35 such decisions in fresh self-play. Seed 12202026, game 276, ply 19 chose 61 over 52 with 1,027 visits each and child sums −730.253 and −790.747. This can affect all TrainMC play and hard targets, including the AB opponent. `web/trainmc.js:421–437` shares the comparison.
- [`trainmc.cpp:354–363, 450–460, 515–525`](../corintho_ai/cpp/src/trainmc.cpp#L354), `834b525`. The running maximum is an integer. Ordinary fractional probabilities truncate to zero. With one search, no noise and move 48 highest, require 48. It picks the last opening edge, 95. This also applies when no eligible child has visits. No fallback was observed in the full-budget fresh trace. No archived strength effect established.

### 9. Medium · Browser moves and terminal decisions diverge

[`web/engine.js:142–260`](../web/engine.js#L142) and `web/line_breakers.js` retain the old table approach (`c6539bc`). On 123,029 identical pre-move states, the browser added 70 moves and omitted 91 across 158 positions. It allowed continuation after 19 of 4,128 C++ terminals. State encoding agreed when forced down the recorded sequence.

**Regression.** Play IDs `69 81 57 13 84 60 54` from empty. Require move 17 in the browser mask. It is missing. After `80 60 72 50 20 65 56 0 85 72 48 68` require 24 absent. The browser offers it. Check both masks and terminal outcomes after every ply. `web/corintho.js:703,724` also still misstates empty placements and diagonals. These findings concern browser play. The current C++ training path passed the independent rules comparison.

### 10. Medium · Twice-capped solves are recorded as solved draws

[`selfplayer.cpp:201–237`](../corintho_ai/cpp/src/selfplayer.cpp#L201), [`corintho_play.cpp:407–419, 724–735`](../pipeline/cpp/corintho_play.cpp#L407). Present at `d3690ce` and HEAD. The driver documents a draw convention, but the resulting rows have no label-validity flag. `finalize` calls `adjudicate(0, …, "SOLVED")` on an unknown result. Training counts unknown games in aggregate and still writes their labels. Testing ignores the unknown count.

**Regression.** Run the cap job in [run.sh](az-audit/run.sh) with gen_93, seed 42, 16 games, 32 searches, horizon 46, cap 1, one solver thread. All 32 attempts capped including retries. All 16 games were unknown, logged game 0 says solved draw and all 256 augmented values were zero. Require the unresolved status to survive into the row or continue ordinary play. Track capped matches separately.

No unknown games were reported by the 25 saved self-play summaries in `solve-0`, `solve-0b`, `solve-27`, `solve-line` and `relabel-27`. The 173 capped attempts in `solve-line` did not leave unresolved games. Match exposure is unknown. `ab_match.cpp:165–171` independently gives half a point after a second cap. Relabelling instead retains the outcome after failure (`selfplayer.cpp:171–189`), which `nnue_distill.py:79–82` would incorrectly assume exact below the threshold. I found no such caps in the distillation source.

### 11. Medium · Resume can mix settings or mark an incomplete evaluation finished

[`loop.sh:64–79, 91–104, 107–165`](../pipeline/arch/loop.sh#L64), `abe87c8` onward. `config.txt` is written once and never compared with the environment. Existence of `test.json` skips both parsing it and recording the match. The driver writes directly to that final filename at `corintho_play.cpp:735`.

**Regression.** [resume.py](az-audit/resume.py) runs a copy of the loop with stubbed fit and export processes. With existing A and seed 7, resume requesting B and seed 9. The next fit uses parent A and seed 9001 while the config still says 7. Require an explicit mismatch or a consistent run. Simulate a stop after summary append with truncated match JSONs containing just `{`. Resume exits 0, writes `gen.done`, leaves zero match rows and duplicates the summary. Require complete parseable results and one row per scheduled match. This can lose an evaluation. The training loop has no gate.

**Failure controls passed.** After writing temporary output, fit exit 41 left no final checkpoint, export exit 42 left a completed checkpoint but no final ONNX, and neither set `gen.done`. Retry completed. I tested failure injection only in `loop.sh`. Older `overnight.sh:70–75,108–117` uses final paths for the initial export and fit. The recorded `solve-0` config says three generations while progress records extension to five. This is evidence of a stale manifest only. The five warm-start paths and replay windows agree with the intended chain.

### 12. Reporting · Self-play's first-player score flips odd games

[`trainer.cpp:72–80`](../corintho_ai/cpp/src/trainer.cpp#L72) alternates colours for a model match (`f98d20e`). [`corintho_play.cpp:420–432,598`](../pipeline/cpp/corintho_play.cpp#L420) reports this as first-player score during training (`2c1e265`). If player one wins both games, the field should be 1 and is 0.5. Verify it against opening outcomes. The fresh score was **13.89%** vs **51.10%** reported. In `solve-0` generations 1–5 the true percentages were 16.048, 17.424, 16.436, 17.356 and 16.232. Parity flipping reproduced the logged 49.744, 50.304, 49.980, 49.728 and 49.924. This affects summaries and colour analyses. Match colour alternation is appropriate and sample labels are written separately.

## Scope and evidence

I audited `perf/on-main` at `1314e167931b86b29dc514be78366e1684aaba5b` with the existing working tree. Nine tracked files had edits, including the solver's branch-free child sort, Makefile, AB search/self-play and fuzz changes. Untracked work included the unified memo, audit prompt, November AB/NNUE tools, tests and worklog material. I used the working solver and a fresh Clang 20 release build with LTO, native CPU and OpenMP. I left production code, prior edits and existing runs untouched. The audit helpers create instrumented copies under a temporary directory. Revision IDs above identify observed code or blame history. Historical binary hashes were unavailable.

**Active path.** `pipeline/arch/loop.sh` → `corintho_play train` → `Trainer` → per-game `SelfPlayer` and two `TrainMC` trees → raw NPY → `arch/dataset.py` → `arch/sup.py` → `arch/export.py` → ORT TensorRT → `corintho_play test`. The README's `run.py/fit.py` recipe is a separate older loop. The saved `solve-0/config.txt` references `d3690ce`. Its gen 0 checkpoint equals `night-2/it1/net.pt` by SHA-256. The archived gen 5 data came from gen 4, seed 100005, 25,000 games, 13 chunks, two groups of 2,000, 14 threads, 1,600 searches, 16 per evaluation, c_puct 3, epsilon 0.25, solver off. The gen 5 fit used generations 2–5 in order, 2,987,824 positions, residual 512×4 with post-activation and BatchNorm, masked policy, random symmetry, batch 4,096, two epochs, peak LR 0.01, 100 warm-up steps, seed 5.

### Concurrent replay and negative controls

- Fresh self-play used the **gen 5** export, seed 12202026, the same concurrency and search settings, and 4,128 games. The three chunks wrote 59,726, 59,480 and 3,823 positions. The original driver logs only the first chunk. The diagnostic records chunk seed, local game, slot, ply, mover, known status, legal count, child IDs, visit counts, child values and actual choice before sample serialization. It joins by chunk completion order and game index, never by thread or slot.
- A chunk creates a fresh Trainer. Games own sample vectors. Active network slots move when games finish (`trainer.cpp:228–282`). I observed 3,745 slot changes between turns and 114 openings on slots previously seen in another game's trace within that chunk, plus 128 games in a reused group. All 4,128 openings had empty boards, six full reserves and 48 legal moves. A separate gen_93 CPU comparison with 80 games, seed 42, 128 searches and six threads gave identical sample digest `76751fab74e9a30e` for default staggering and `--stagger 1`.
- [oracle.py](az-audit/oracle.py) independently enumerates 96 moves and 34 shapes, simulates changes to tops, tests every standing line including both triples inside a four, checks frozen endpoints, consumes reserves only on placement and swaps mover reserves. No missing, duplicate or misassigned turns. The 123,029 rows include 4,138 single moves, 2,934 with overlapping shapes and 2,917 with fours. All games reached zero moves. Lines gave 3,933 decisive outcomes and no lines gave 195 draws.
- [replay.py](az-audit/replay.py) compared each mover and terminal-derived sign to `SelfPlayer::writeSamples` (lines 100–135) through `Trainer::writeSamples` (139–149), compact bytes, little-endian masks and `Data.batch` tensors (`sup.py:100–119,212–217`). All 984,232 orientations agreed with independent rotations/reflections of cells and move endpoints. Masked loss was finite. Maximum fp16 policy mass error was 0.000353. Flipping a value, copying an opposite opening label from another game, swapping two legal policy entries or dropping a row each failed the comparison. Exchanging the historical quarter turns 2 and 6 changed expected policies on all 123,029 positions and masks on 118,632.
- The C++ line fix, quarter-turn fix (`873988e`) and discrete draw propagation fix are active. The two-drawing-move fixture produces a deduced draw, where testing the parent instead of its children would deduce a loss. Fake-network tests also retained the correct child and grandchild, cleared the new root parent and ignored a dominant illegal prior. See [rules](RULES-CHECKLIST.md), the [line fix](2026-09-20-performance-and-plateau-investigation/2026-09-20-04-line-breaking-fix.md), [draw investigation](2026-09-20-performance-and-plateau-investigation/2026-09-22-17-terminal-propagation.md) and [symmetry investigation](2026-09-25-nn-architectures/2026-09-25-03-supervised-bench-masking-symmetry-bug.md). Legacy full-2 samples were reported as pre-fix in `night-2/it1/dataset.log`. Compaction takes the identity copy.

### Historical replay, distillation and fit

- Across `solve-0/gen_{1..5}/data.npz` I checked 3,734,069 rows, 125,000 openings, normalized legal policies, recomputed C++ masks, one-hot final moves, independent terminal results and alternating value sequences. No discrepancy. The 250 surviving move logs (7,466 turns) matched the recorded boards and winners. The first logged game starts at compact game index 2,000 in generations 1, 2 and 5, and 0 in 3 and 4. The driver's printed chunk number is a completion ordinal (`corintho_play.cpp:433–438`). There is no independent move log for the other 124,750 games. Their last move was inferred from the policy. This cannot exclude a consistently misassigned whole game.
- `pipeline/runs/nnue/targets.npz` matched all 3,728,261 states and horizons from `relabel-27/gen_{1..5}` (recorded `4ac5d77`). All 1,302,652 rows at P ≤ 27 matched the saved relabelled values. Re-solving 512 randomly selected rows with the current solver, cap five million, gave zero mismatches or caps. The same solver family produced the labels, which limits the independence of this check. On 8,192 sampled rows above 27, maximum error against the generation 5 PyTorch teacher was 0.00000311. Both selections used NumPy seed 42. These are useful historical value controls. Do not pool them with independent evaluation data. The [student study](2026-09-25-nn-architectures/2026-10-03-21-small-value-networks.md) also selected checkpoints on its test set. The later `ab-1` loop initializes a separate player.
- Tiny CUDA fit used `sup.py` with 64 exact wins and 64 exact losses from `nnue/test.npz` aligned to `solve-0b/gen_5`, each repeated 16 times, identical clean probe states, no symmetry, seed 42. Residual 64×2, batch 128, 12 epochs, LR 0.003. Clean value MSE fell from 0.5132 after epoch one to 0.000294. Shuffling the training values across copies gave 1.08225 against the clean probe. Policy top-1 was 99.22% in both. This measures memorization of known answers. It cannot establish held-out strength.

## Reproduction and limits

From the repository root with the local pipeline environment, ignored runs and models present, use the following commands. Each invocation creates a new temporary directory and prints its path. The CPU wrapper ran end to end. For GPU and history I ran the component experiments separately. GPU and history require CUDA. The GPU run uses an RTX 3060 Laptop GPU here with ORT 1.30.0 and the project's TensorRT provider. CPU uses gen_93, 96 games in 40/40/16 chunks and a 32-game match. The scripts print observed discrepancies. A successful script exit does not certify a clean engine.

```bash
bash worklog/az-audit/run.sh cpu
bash worklog/az-audit/run.sh gpu
bash worklog/az-audit/run.sh history
```

An initial temporary match build mixed the trace-specific Trainer header with the original object and aborted at exit. I discarded that run, isolated the headers, rebuilt, and verified the historical baseline before using the results.

The [diagnostic harness](az-audit/run.sh) packages the individual experiments. The original audit outputs are local and temporary in `/tmp/az1220`. See `trace`, `fresh/`, `fresh.npz`, `replay2.log`, `fullbefore{.log,/game_scores.txt}`, `fullafter{.log,/game_scores.txt}`, `web.log`, `archive.log`, `history2.log`, `duplicates.log`, `logs.log`, `resume.log`, `fit.jsonl` and `ablate.log`. To reproduce the ancillary sign comparison, build the ordinary driver and a copy with `cur_eval - 1.0F` changed to `-cur_eval - 1.0F` only at trainmc.cpp lines 774 and 835. Use the settings in finding 3 with `--in-flight 80 --groups 1 --digest`. Compare states, policies and opening values split at empty boards. The 32,768 export inputs are `default_rng(42).choice(747638,32768,replace=False)` from gen 5, in batches of 8,192. SHA-256 identifiers follow.

| Artifact under `pipeline/runs` | SHA-256 |
|---|---|
| `solve-0/gen_5/net.pt` | `8a3b66aef9e9dbb1a99d9c8fd1c3e5f41759c6d865792242d1a6511e0cd96ec2` |
| `solve-0/gen_5/model.onnx` | `8c695753e2d2b4c03e6bc5a5f30f5bc54ca86d55599504754d41f0c33e1bb727` |
| `solve-0/gen_5/data.npz` | `ca8d17378fc1aa7eb118f72f574ac9dc9e847c75cf891be665e11ee7bb0f5c62` |
| `nnue/targets.npz` | `01f6a738cda11d00d8a438f0dbb294d659dd0aeb868bb76ecf0eae958415980f` |

**Decision before training.** Preserve historical labels and frozen models. Review the match handoff and search accounting first. Recheck exported legal priors, allocate disjoint game seeds, keep game and target provenance, and evaluate on new held-out games. Regenerate full visit supervision if that objective is required. I did not rerun the training ladder, establish a new ranking, audit the entire AB pipeline or verify the historical web deployment. No production fixes were applied.
