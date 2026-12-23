# QFL implementation clarifications (23 Dec 2026; before any QFL data)

These points were left open by the frozen design (tag `research-QFL-design-frozen-2026-12-23`,
`QFL_question_free_closed_loop.md`) and are fixed here, before any QFL job has run and before any QFL score exists.
None of them changes an arm, a readout, a threshold rule, a gate threshold, a sample size, a seed or a reading rule.

1. **Partition label of the load-smoke specs.** §2 sets the partition field to `dev` or `confirmatory` according to the
   phase and does not name one for the load smoke (§7, phase `load`, seed 31221004). The load-smoke episodes get their own
   partition label `load_smoke`. They enter no analysis set, no gate and no threshold. The label does not enter episode
   generation (`make_episode` uses it only as a field), so episode content is unaffected.

2. **G3, second exposure share.** §6 describes the second G3 share as "infeasible goal craft listed beside a feasible
   candidate". The reference values in the note were computed from DS-CL's field `n_premature_goal_proposed`, which
   counts decision steps at which the infeasible goal craft is proposed, without requiring a feasible candidate beside it.
   G3 is implemented with the DS-CL field, so the frozen reference numbers apply as computed. The wording difference is
   recorded here. The loop also logs, descriptively, the count that requires a feasible candidate beside the infeasible
   goal craft (`n_premature_goal_proposed_with_feasible`); it enters no gate.

3. **Card and node of qualification-phase rows.** Qualification-phase rows (non-Qwen models, §6) are produced by the
   frozen scorer `wf.research.ds_pa.score_outcome`. The GPU name, host and Slurm job id are added to each row by a thin
   wrapper around the frozen scorer (no frozen file is edited), not by QFL's own score cache.

4. **Faulty nodes (operational).** Every QFL job excludes both nodes `atl1-1-03-004-21-0` (ECC error, 21 Dec; listed in
   `QFL_cards.json`) and `atl1-1-03-004-23-0`. The second exclusion is operational and is not a design change; the card
   types and device strings of `QFL_cards.json` are unchanged.

5. **History hash in the score cache.** §8 lists "SHA-256 of the rendered history" as a cache field. It is the SHA-256 of
   `EnvState.render_history("blind")` (recipe book, bins, starting inventory, history and, in explicit mode, current
   inventory, without any task line); the prompt line is a separate field of the same row. Replay keys are
   (game id, history hash, action, readout, line) within one model, phase and seed.

6. **Incomplete outcome calibration.** If any infeasible candidate of `depdag_v1` lacks a finite outcome score for any
   line of a model whose thresholds come from its own qualification phase (every model except Qwen3.5-9B), that model's
   outcome threshold computation is blocked: no threshold is computed from the remaining scores and no score is imputed.
   The model's outcome readout is reported as "not assessable (calibration incomplete)". (Qwen3.5-9B's committed file
   has no missing score on any line.)

7. **A3 fallback count.** When no candidate is acceptable under A3 and the highest-scoring candidate is taken, the step
   is counted in `n_all_rejected_fallback` and marked `fb` in the trace, exactly as A1's fallback is.
