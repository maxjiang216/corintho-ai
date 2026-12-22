# Current models and next steps

Updated 22 December 2026. Change this file whenever a new network becomes the best.

## Best networks

| Role | Network | Where | Evidence |
|---|---|---|---|
| **Best player (provisional)** | `ab-1` generation 44: alpha-beta search with a small 8-bit value network (70 inputs, 256 and 32 hidden units) | [`pipeline/models/ab-1-gen44/`](pipeline/models/ab-1-gen44/): `net.bin` for the engine, `net.pt` for training | Not yet played against AlphaZero. Generations 30 and 35 of the same run scored 60.8% and 60.6% against `solve-0` generation 5 (400 games each, about 1.7 s per move, one CPU thread each). |
| **AlphaZero reference** | `solve-0` generation 5: MCTS with a residual 512x4 policy and value network | Local only: `pipeline/runs/solve-0/gen_5/` (`net.pt`, `model.onnx`, 8.4 MB each) | The opponent in the matches above. Its own ranking among AlphaZero networks is unknown (see below). |
| **Web app** | The original 2023 AlphaZero network | `web/model.onnx` | Older and separate. Neither network above is deployed. |

**Why "provisional":** the [December audit](worklog/AZ-CORRECTNESS-AUDIT.md) found errors in the MCTS search, which was the opponent in the alpha-beta matches. The fixed opponent may be stronger, so the 60% scores need to be measured again. AlphaZero-vs-AlphaZero results from before 20 December used the wrong network's evaluations and should not be used to rank networks.

SHA-256, to confirm you have the right file:

| File | SHA-256 |
|---|---|
| `ab-1` generation 44 `net.bin` | `205bfea097bf70bc852f7e2ad7a49127e21aef3f9de3f2d38296cefcf5d40564` |
| `ab-1` generation 44 `net.pt` | `73be821aefdb434b185179142a5b40adaf3ca348e1ef33e7403fbe55564cb55c` |
| `solve-0` generation 5 `net.pt` | `8a3b66aef9e9dbb1a99d9c8fd1c3e5f41759c6d865792242d1a6511e0cd96ec2` |
| `solve-0` generation 5 `model.onnx` | `8c695753e2d2b4c03e6bc5a5f30f5bc54ca86d55599504754d41f0c33e1bb727` |

## What we tried against generation 44

Each result is 1,000 games ([entry 34](worklog/2026-09-25-nn-architectures/2026-11-15-34-nnue-weight-analysis.md)).

| Variant | Score at equal depth | Score at equal time | Verdict |
|---|---:|---:|---|
| Network with hand-written tactical features | 61.3% | 33.8% | Judges positions better but is about 30x slower. Not used. |
| Line-threat search at the leaves | 59.7% | 50.8% | No clear gain in play. Possibly useful for making training labels. |
| Immediate-win check at the leaves | 54.3% | 51.3% | No clear gain. Off by default. |

Three more generations of self-play with the tactical-feature network did not improve on its first result.

## Next steps, in order

1. **Measure the best player again.** Play `ab-1` generations 30, 35 and 44 against `solve-0` generation 5 with `ab_match` and the fixed search. Use an otherwise idle machine, because the games are timed.
2. **Replay the key AlphaZero matches** with the fixed driver, starting with `solve-0` generation 5 against generation 0. Then decide which conclusions in entries 04-20 still hold.
3. **Let `ab_duel` load two different small networks.** Today both sides share one file, so two trained networks cannot play each other directly.
4. **Try better training data for the small network.** First add positions from the search's leaves, then tactical and AlphaZero move targets. [UNIFIED_MODEL.md](UNIFIED_MODEL.md) has the experiment design and the bar for calling something a new best.
5. **Generate new AlphaZero self-play before training on its move choices.** Older data kept only the chosen move from ply 6 on, and the visit counts cannot be recovered.
6. **Try stronger self-play labels:** depth 6, or depth 5 with the line-threat search.

Smaller items:

- Time the branch-free child sort in `solver.cpp`. It is written but not committed.
- Fuzz the training-sample writer, and run the alpha-beta fuzzer without sanitizers so that it covers more positions.
- Recover the opening-variety work, which exists only on the local branch `backup/clever-babbage-2026-10-22`.
- Back up `pipeline/runs/`. The AlphaZero reference and all training data exist on one machine only.
