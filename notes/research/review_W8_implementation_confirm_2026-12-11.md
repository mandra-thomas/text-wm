# Confirming implementation review of W8, 2026-12-11

Reviewed: commit 0da3dc6 plus the edits to the design note and `W8_cpu.sbatch` that were committed during this review. No stored per-probe score was opened and no cluster job was run. I did not complete a local run of the test suite (the machine was overloaded, and I stopped it after three minutes); the reported 23 passes on the cluster are not mine. My own checks were small scripts on planted predictors, and reading.

**Verdict: do not freeze yet.** One new BLOCKING bug (A) and two SHOULD-FIX items (B, C). All three are fixes of a few lines. Once A and B are fixed and C is fixed or knowingly accepted, the code can be frozen without another full review.

## Remaining items

### A. BLOCKING: the final analysis crashes as soon as a PR run exists (`analysis.py:196`, the `control_PR` line)

`mean_sd` (`sim.py:63-67`) returns its interval as numpy numbers, so `x["cost"]["ci95"][1] <= CONTROL_MAX` is a numpy boolean. `json.dump` cannot write one. I ran `analysis.main` on planted P, PR and Q runs, and it stopped with `TypeError: Object of type bool is not JSON serializable`, leaving only `metrics.json.tmp`. `W8_report.md` is written after `metrics.json`, so there would be no report at all after a successful GPU job. The tests miss it because they call `analyse` and `report`, never `main`.

*Fix.* Wrap the comparison in `bool(...)`, and make the interval ends plain floats in `mean_sd`. Add to the end-to-end test a call to `AN.main` with all the runs present. With those three values converted, I confirmed that `main` finishes and the report renders; no other value failed. The placement and forecast branches of `analyse` still have no test and I only read them, so the test should include a small `offline` folder too.

### B. SHOULD-FIX: a two-seed test still takes part in Holm's correction (`analysis.py:187`)

Section 5.3 says a test with fewer than three seeds is not computed and counts as p = 1. The code passes `r.get("p")`, and `contrast` gives a p-value with two seeds as well. If that p-value is small, it uses up the strictest step and the other tests face a weaker one. Example: p = 0.001 from a two-seed T3 and p = 0.02 for T1 gives T1 an adjusted p of 0.04, a "difference"; under the rule as written it is 0.06. I confirmed that a two-seed p-value enters the correction. The existing test only drops to one seed, where there is no p-value.

*Fix.* Pass `r.get("p") if r["n"] == len(SEEDS) else None`, and test with exactly two seeds. The same test should not print its p-value in the report.

### C. SHOULD-FIX: adapter swapping is first exercised in the GPU job (`lm_loop.py:235-255`, `W8_cpu.sbatch:37`)

The smoke loads one adapter. Loading a second, making it active and deleting the first happens for the first time on the GPU, at the third run of the list. By reading, the calls and their order are right. But if they fail in the pinned PEFT version, every run after the first two fails, the gate has already passed, and the one GPU job has produced nothing for the primary tests.

*Fix.* Make the smoke list `P 0 aligned 4`, `PR 0 aligned 1`, `P 0 neutral 1`, and have the gate require all three `DONE` files and both scoring checks. The PR check also confirms that the swapped adapter is really the active one, because its scores must match B's for PR. Reduce `--n-check` if time matters.

## MINOR

- **State after a failed load.** If `load_adapter` fails after registering the name, a later run of the same model finds the name in `peft_config`, skips loading, and would score with untrained adapter weights. The hash check makes this very unlikely, and the scoring check catches it unless `check.json` was already written. Safer: on failure, delete the name if present, or always reload.
- **Simulation time limit.** The chain refuses an existing run folder, so a simulation cut at its one-hour limit cannot resume through the chain, and the gate then fails. Confirm that job 7688592 finished well inside an hour, or ask for two.
- **One mismatch would stop the analysis.** `contrast` raises an error if two runs' episodes differ, and `analyse` does not catch it. It cannot happen within one commit and one run folder.
- **Wording, section 5.1.** Expected success is not free of "the coin flips": an episode whose first take succeeds gets no credit for a second. The mean is still exactly the success rate, so the outcome is valid.

## Status of the earlier findings

| Earlier finding | Status |
|---|---|
| 1. Recalibration fit (was BLOCKING) | Resolved. It converged on all 80 synthetic shapes used before, with a positive slope; a failure becomes one run's error |
| 2. Exact probabilities | Resolved. House and prefix are redrawn together, so the rejection depends only on the task and history |
| 3. Scoring tolerance | Resolved |
| 4. Stale outputs | Resolved. Commit checks, new run folder, old gate file deleted first, episode hashes that include the configuration |
| 5. Time limit | Resolved. Primary runs are about half the sequences and come first; my estimate is 15 to 40 minutes on the allowed GPUs |
| 6. Broken tables | Resolved, with a column-count check |
| 7. Missing runs; Holm | Missing runs resolved; Holm only partly (item B) |
| 8. One bad file stops everything | Resolved in the GPU job and in loading; the analysis still stops for item A |
| 9. Carried-object probes | Resolved |
| 10. Curve columns | Resolved |
| 11. Adapter files in the gate | Resolved |
| 12. Dependencies that hang | Resolved |

## Rewritten parts checked and found correct

- **`score_triples`.** Batch tokenisation, order restoration after sorting by length, the earliest kept position, the mask offsets and the gathered tokens all give B's quantity.
- **`Runner.run`.** `DONE` is written last, files go through a rename, a failed run is recorded and the next starts, and reruns skip only runs of the same commit and length.
- **Contrast signs.** T1, T2, T3 and the descriptive contrasts are positive when the first-named side is worse. Planted effects came out in the right direction.
- **Expected success and strict takes.** Recorded against the exact answer with the task line for every deployment, including the one without it.
- **Reference episodes.** The no-prefix reference uses the same configuration and hash as the no-prefix model runs. Runs of 1,000 pair with the first 1,000 of 1,500.
- **Forecast.** Paired by episode hash, over exactly the measured episodes, with its validity computed only on the models asked with the task line.
- **Simulation.** Unit names carry the noise seed and configuration and live in a per-commit folder; the independent-error baseline uses the matching floor and noise.
- **Gate.** Each criterion reads the field it describes and fails closed on absent, torn or old input. A failed gate exits normally, so the GPU job starts, reads the file and stops at once.
- **Chain script.** The optional dependency expands correctly with and without a fourth argument under `set -u`. MODE and RUN_DIR reach the job through the environment, not through a comma-separated export list. If the gate job crashes, the GPU job is removed and the analysis still runs.
