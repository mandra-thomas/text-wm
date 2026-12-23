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

8. **Admission to the confirmatory run.** A model enters the confirmatory run if G0, G1 and G4 pass for both readouts,
   G3 passes, and at least one readout passes the development G2. A readout that fails the development G2 keeps its arms
   in the confirmatory run (the arms share episodes and the loop), and the analysis reports that readout as "not
   assessable" (§6 applies the gates per readout). A model that fails G0, G1, G3 or G4 stops at that point and is
   reported as not assessable.

9. **G3 computed per blind arm.** The three exposure shares (clarification 2) are computed separately on the
   development trajectories of the two blind A1 arms (`out_blind`, `yn_blind`): decision steps with mixed candidates,
   decision steps proposing the infeasible goal craft, and decision steps proposing a useful non-goal candidate, each
   summed over the 60 episodes and divided by the summed decision steps. G3 passes only if all six shares reach their
   frozen minimums (0.20, 0.10, 0.20). This is the stricter of the two readings of §6.

10. **Development smoke is a separate pre-check.** The development smoke (§7: G0 for both readouts, five development
    episodes and pace) runs at the start of the development job on the first five development specs, with the
    production loop, and writes only per-episode totals (new queries per readout, wall seconds, non-finite score
    count) to `qfl_devsmoke/<model>/smoke.json`. It writes no per-arm record, trace or score cache. Its episodes are not
    development episodes: the development run scores all 60 development episodes itself, and no smoke data enter any
    analysis set, gate or threshold. For Qwen3.5-9B the re-score of 200 archived B1 qualification queries (§8 item 4)
    runs in the same first job and is written beside the smoke (`qfl_devsmoke/qwen3.5-9b/b1_rescore.json`); it is
    reported as given and gates nothing.

11. **Order of work per model and stopping.** Non-Qwen models: qualification job(s) (blind scores on the
    qualification partition, then G1 from them; only if G1 passes, blind scores on the confirmatory partition and the
    three other lines on all states, then the threshold file). Then one development job chain: G0, development smoke,
    the 60 development episodes, `DONE.json`, `gates.json`; if admitted, the load smoke and the confirmatory shard plan.
    Then the confirmatory shard jobs. A G0 failure in any job, a G1 failure, an incomplete calibration (clarification
    6), a non-finite threshold (G4) or a failed G3 writes a status marker `status/<model>.json` naming the reason, and
    the model's chain stops. A job that fails G0 writes its job record with the failing G0 value and no row.

12. **Confirmatory shard plan.** The episodes per shard are the §7 cap, with T the walltime (seconds) of the
    confirmatory jobs as submitted, q90 and s from the load smoke. The number of shards S is the confirmatory N divided
    by the cap, rounded up; shard K holds the confirmatory specs at positions k with k mod S = K. The plan (T, q90, s,
    cap, S) is written to `qfl_conf/<model>/run_meta.json` by the development job once the model is admitted, and every
    confirmatory job refuses a different S. The job that completes the last shard writes `DONE.json` (under an
    exclusive lock), then the self-replay and re-score records.

13. **Self-replay and re-score (§8 item 3).** Self-replay re-runs every confirmatory episode from the score cache with
    the same thresholds and arms; an episode counts as a mismatch if any of its records differs from the stored one.
    The re-score takes, per readout, the 200 cached queries with the smallest SHA-256 of
    `"31221003|<game id>|<history hash>|<action>|<readout>|<line>"`, rebuilds their prompts by replaying their episodes
    from the cache, scores each prompt alone (one query per call, no prefix cache) and counts agreement when the
    rounded new score differs from the cached one by at most 1/64 nat. The B1 re-score (§8 item 4) uses the same
    selection on the B1 row key, rebuilds the prompts with the frozen outcome scorer's expansion and checks each prompt
    hash against the archived row before scoring.

14. **Exit codes and resume.** QFL programs exit 0 when their work is done, 3 at a clean stop between episodes (signal
    or stop time), 4 on an incomplete calibration or a non-finite threshold, 5 on a G0 failure, 6 when the observed GPU
    differs from `card_choice.json`, 7 when a scorer's prefix cache is not off, 2 on any other refusal. On resume, rows
    of games without a done marker and a torn last line are removed from the shard files before work continues.

15. **Code identity.** Every QFL job refuses to run unless the checkout is clean, HEAD carries a tag beginning
    `research-QFL-implementation-` or `research-QFL-deviation-`, and the design tag is an ancestor of HEAD. The
    confirmatory jobs also refuse a HEAD that differs from the commit recorded in the confirmatory `run_meta.json`.
