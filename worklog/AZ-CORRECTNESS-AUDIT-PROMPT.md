# Corintho AlphaZero correctness audit prompt

Audit the current Corintho AlphaZero pipeline end to end before we use its models or data for more training. Work in `~/projects/corintho-ai`. Identify the active code path, configuration, and working-tree changes first. Preserve existing edits. Run small diagnostic jobs and write your findings to `worklog/AZ-CORRECTNESS-AUDIT.md`. Leave production fixes for review.

Read these notes in `~/projects/big2-ai` for concrete failure patterns.

- `worklog/CASE-STUDY-scrambled-labels.md`
- `worklog/GAME-AI-CHECKLIST.md`
- `worklog/HANDOFF-2026-12-20.md`, especially the outside audit and stale game-state findings
- `worklog/2026-12-19-web-cpu-search-rules/2026-12-19-02-model-bug-audit.md`

In Big2, interleaved games overwrote one another’s result labels, and a reused game slot inherited the previous game’s last move. Both produced plausible training data. Design tests that would catch the Corintho equivalents under normal concurrency and after slots have been reused. Read Corintho’s `worklog/RULES-CHECKLIST.md`, the relevant worklog entries, and `UNIFIED_MODEL.md`. Verify that documented fixes apply to the active path.

## Audit steps

1. **Replay freshly generated, concurrent self-play independently.** Trace a row from game ID and ply through the C++ writer, compaction, augmentation, and the tensors used for loss. Rebuild its state and legal moves from the recorded moves. Check the mover, policy-to-move mapping, terminal result, value sign, and every label by game ID. Run past the first wave of games and compare reused slots with fresh ones. Check for missing, duplicate, or misassigned rows. If logs lack provenance, add temporary diagnostic output.
2. **Verify the rules and MCTS with known answers.** Cover frozen stacks, overlapping lines and line breaking, reserve updates, wins versus draws, and positions with one legal move or none. Compare the production engine with an independent rules oracle on reachable states. Check browser parity separately where it has its own rules. Use a deterministic fake network and tiny solved positions to test player perspective, backup signs, terminal propagation, legal priors, visit targets, subtree reuse, and solver caps. Include the historical swapped symmetry rows and draw-propagation bug as regression cases.
3. **Verify training and export.** Check that all eight symmetries transform states, legal masks, and policy indices consistently. Check label availability, policy normalization, dropped turns, replay selection, and train/validation overlap. Compare PyTorch and the actual exported inference backend on identical saved positions. Run a tiny known-answer fit and a shuffled-label control. Test whether resume or a failed fit or export can admit a partial generation or select the wrong checkpoint.
4. **Trace the impact.** Check existing AlphaZero checkpoints and replay data, especially `pipeline/runs/solve-0/gen_5` and any data we plan to reuse for distillation. For every confirmed bug, record which revisions, datasets, checkpoints, and match results are affected. Distinguish observed impact from cases where provenance is missing.

## Report

Lead with confirmed findings in severity order. For each finding, give the file and line, the shortest reproducer, expected versus actual behavior, and a test that would fail before a fix. List checks that passed and gaps you could not verify. Include commands, seeds, concurrency settings, sample counts, and artifact paths. Demonstrate that the most important checks catch intentionally corrupted data, such as a flipped value sign, swapped policy indices, or a label copied from another game.
