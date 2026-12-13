# Confirming review of W8e (research/W8e at 8dfe80a), pre-freeze

**Verdict: it can be frozen. I found nothing that must be fixed first.** All 23 earlier findings are either fixed or answered with a stated reason. None of the new problems below would crash the job, corrupt data or change the primary reading.

Two of them change the wording of a reading and cost one line each to fix, so I recommend fixing them before the freeze:
- **N1:** the regret qualifier is lost when a positive result is read as "negligible".
- **N2:** the settled-take counts are read with a margin meant for success points.

N3 and N4 concern pre-specified readouts: one is missing and one is only partly built. The rest are wording and robustness issues.

**What I ran** (scratch only, under `/private/tmp/claude-501/s/713173697456/scratchpad/w8e_confirm/`):
- **Tests.** The job's own test call (`test_w8e.py` plus W8d's test that the reused modules are byte-identical): 18 passed in 4 s.
- **Gate routing check.** At the gate's defaults (30 episodes, seed 4244) the check passes in 0.2 s. A mutant isolated planner that sends every key to the model makes it fail, so the check now detects misrouting.
- **End-to-end run.** All 24 models went through the real `model_units` with a fake runner and a fake language model, on 150 episodes. 7B PR seed 8 was left out of the manifest to exercise the path for absent runs. Then I ran `analysis.main`. Everything was written, NOT_RUN was recorded and listed, and the report rendered.
- **Analysis on missing data.** On an empty run folder, and on a folder with only the 1B models and no training gate, the analysis does not crash and reads "not computed".
- **Timing at 1,000 episodes.** One model's five runs plus the saved settled predictions took about 6 s of CPU. The attribution took 0.15 s per model.
- **Per-seed simulation and power table.** `scripts/research/W8e_perseed_sim.py` reproduces the section 5 per-seed table exactly (low bracket: mean 6.56, SD 3.72; probe bracket: mean 10.94, SD 5.17). The section 8 power table matches a noncentral-t calculation (6 seeds: 0.93, 0.98, 0.77, 0.58; 5 seeds: 0.84, 0.93, 0.64, 0.47).
- **Diff of the reused modules.** `git diff 1949d17 8dfe80a` touches no W8c, W8 or house module.

## Earlier findings

| # | Status | Note |
|---|---|---|
| M1 | Fixed | The primary is renamed. The headline pairs it with the deployed bound and the settled-take counts, and section 1 states that its sign carries little information. |
| M2 | Fixed | `attribute()` replays each episode and splits the isolated harm by step, rule (forced or threshold, with h ≤ k matching `EpisodeState.decide`), kind and origin. It sums to the harm, which is tested. The settled-only-line bracket is declined with a reason. |
| M3 | Fixed, partly | Every settled query is saved with its probability, kind and on-path flag. But "share crossing the exact competitor" became "share at least 0.5" (see N3). |
| M4 | Fixed | Explanation Rg is added, the T1 wording is neutral, and baseline and line-effect contrasts are read in nats with a 0.25 margin. The swapped replay is declined with a sound reason. |
| M5 | Fixed | The (P − PR) 1B − 7B contrast is a secondary, and the wording condition in `primary()` matches section 6. |
| M6 | Fixed | The per-seed simulation and power range are reproduced, and the report prints each seed's value, the SD and d_z. |
| M7 | Fixed, partly | The 95%-upper-limit rule per size is implemented. The "analytic cap" is said to be reported but is not computed (N4). |
| M8 | Fixed | The caveats are stated, harm by kind comes through the attribution, and the outcome rows are added. |
| M9 | Answered | P runs for every seed before PR. Within a model the isolated runs are not moved first; the reason (the on-path flags need the plain runs first) is valid, and the isolated runs measured about 1.5 s of CPU. |
| M10 | Fixed | Value of information is stated as unmet, decision-change direction, d_z and per-seed values are printed, labels say "exploratory (pre-specified)", and the S3 recomputation is labelled. |
| M11 | Fixed | The gate uses a settled-only predictor that raises on other keys, plus a planted predictor at 0.6 (verified by the mutation above). |
| M12 | Fixed | The qualifier is printed in the report's first lines and in section 7. |
| I1 | Fixed | 7B needs the seed-3 pair and at least 5 seeds with both arms. Runs absent from the manifest get NOT_RUN, a mismatching run fails, and 1B still needs all 12. Tested. |
| I2 | Fixed | The submit script uses `sacct`: pending or running jobs become dependencies, completed jobs need their output file, any other state is refused. RESUME still needs the job IDs, but completed jobs drop out, so it works. |
| I3 | Fixed | `gate.json` is deleted at the start of `main()`. |
| I4 | Fixed | As M11. |
| I5 | Fixed | The column for the isolated run without the line is computed and printed. |
| I6 | Fixed | Labels now say "avoidable retry or locked-box takes". |
| I7 | Fixed | The references' commit must equal `W8D_COMMIT`, and the base path must be non-empty and exist. |
| I8 | Fixed | A `time` criterion in the gate is checked before the base model loads. |
| I9 | Answered | Stated in section 10. Recovery works by passing the new `MODE=traingate` job's ID as `W8D_TRAIN`; the script would refuse the old timed-out ID (see N8). |
| I10 | Fixed | The module-hash test is in the job's pytest call and passes. |
| I11 | Fixed or answered | Settled predictions are saved, `W8e_cpu.sbatch` is added, and full prompt logs are declined in section 11. |

## New findings

**N1 (minor; recommend fixing, one line). A negligible positive or negative T1 loses the regret qualifier.**
- `analysis.py:243` and `:247` test `base.startswith("difference (positive)")` and `"difference (negative)"`.
- W8c's `_reading` returns `"difference (positive, within the margin: negligible)"` for a negligible result, which matches neither string. In that case the "not shown lower at 7B" qualifier is silently dropped.
- Section 6 says the qualifier applies to every positive difference.
- Fix: test `startswith("difference (positive")` and `startswith("difference (negative")`.

**N2 (minor; recommend fixing). The settled-take count secondaries are read with the 2-point margin meant for success points.**
- The two "Isolated avoidable retry / locked-box takes per episode … 1B minus 7B" rows go through `read()` with `MARGIN = 2.0`.
- Counts per episode lie between about 0 and 1, so the reading is always "negligible" or "no difference". The end-to-end run printed "difference (positive, within the margin: negligible)" for a +1.03 takes-per-episode contrast.
- Fix: give these rows no reading (estimate and interval only), or a margin stated in takes per episode.

**N3 (minor). The registration readouts use "share at least 0.5", not the decision-relevant threshold.**
- Methodological review M3 asked for the share of settled queries whose prediction beats the best exact live box at the same history.
- Section 1 itself says about 80% of the isolated cost comes from forced takes, where 0.5 is irrelevant and only the best competing live box matters.
- The saved rows already carry `hist`, so the exact live-box probabilities can be computed on CPU in `settled_readouts`.
- Recommend adding it now. Otherwise it can only ever be a post hoc exploratory readout, and section 12 should not call M3 fully "Adopted".

**N4 (minor). The deployed bound's "analytic cap" is promised but never computed.**
- Sections 8 and 12 (M7) say the cap, "avoidable settled takes per episode times the mean success forgone per take", is reported, with both parts.
- The analysis reports the counts only. Nothing computes the mean success forgone per take.
- Fix: add it to `summary()`. Each take's forgone success is the best exact live-box probability minus 0, which can be computed by replaying the "with" run as `attribute()` already does. Alternatively, delete the claim.

**N5 (minor; cost). The 7B per-model time and the total are understated, but the 3.0 GPU-hour cap still holds.**
- 2.7 min per 1B model times the stated 3.1 to 4 scaling gives 8.4 to 10.8 min per 7B model, not "7 to 9".
- The total is then about 2.3 to 2.8 h. The design states 1.9 to 2.4 h, lower than the scoping's own 2.1 to 2.5 h.
- The GPU-hour cap and the 3 h limit hold. At the upper end, though, the 160-minute stop would skip the last one or two 7B PR models (see N7).
- Fix: correct the numbers in section 10.

**N6 (minor; wording). Section 10 contradicts itself on run order.**
- It says "models run 1B first, then 7B by seed (P then PR), so a time limit costs the last 7B seeds", and then "Within each size, P runs for all seeds before PR".
- The code does the latter (`run_order()`).
- Fix: delete the stale clause. A time limit now costs 7B PR first.

**N7 (minor; consequence worth stating). Losing 7B PR models to the stop time changes T1's wording.**
- If 7B PR runs are lost, (P − PR) 1B − 7B has fewer seeds or is not computed, so it is "not shown positive".
- That automatically triggers the "P's whole line response" wording (`analysis.py:254-257`).
- This is conservative and correct by the rule, but the report should say when the condition failed for lack of PR runs rather than on the evidence. Fix: one sentence in the design, or a note when `did["n"] < 2`.

**N8 (minor; robustness).**
- **(a) Empty array under `set -u`.** `W8e_submit.sh:28` expands `"${DEPARG[@]}"` with `set -u`. When both W8d jobs have completed (for example on RESUME) the array is empty. That fails on bash older than 4.4. Check `bash --version` on ICE, or use `${DEPARG[@]+"${DEPARG[@]}"}`.
- **(b) The documented recovery is not what the script does.** Section 10's recovery for I9 says "resubmission without that dependency". The script instead refuses a W8D_TRAIN in state TIMEOUT. Recovery requires passing the ID of the traingate job; say so.

**N9 (minor). The CPU fallback analyses with `--commit` set to the checkout's HEAD.**
- If a re-tag after the freeze moves the checkout, `unit_ok` discards every finished model as "finished at another commit".
- Fix: accept a `COMMIT` override, or document that the fallback must run at the run's commit.

**N10 (trivial).**
- The report prints the seed-level SD unformatted, for example `1.2353559201847686`.
- `smoke_ok` does not check `settled_preds.jsonl.gz`, although section 10 says "every file written".
- The design's "Code." paragraph omits `W8e_cpu.sbatch` and the two per-seed scripts.

**Checked and correct in the new code:**
- `settled_rows`: the on-path sets are snapshotted right after the plain runs, the kind comes from the frozen history, and the rows serialise.
- `settled_readouts`: keys are paired across the two lines, and logits are clipped.
- The flow of `adapters()`, `model_units` and NOT_RUN through to `unit_ok`.
- The gate order and the deletion of the stale gate.
- `primary()`: the precondition, regret, without-line and replayed-action conditions use T1's seeds, d_z and per-seed values are reported, and sign disagreement comes first.
- `secondary()`: the deployed bound, attribution means and the `own` fields.
- `report()` on missing data.
- The `sacct` state parsing (with `-P`, "CANCELLED by …" is cut to CANCELLED, and an empty result is refused).
- `afterok` is kept only for pending or running jobs.
- The tests were not weakened by the revision.
