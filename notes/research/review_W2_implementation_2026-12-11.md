# W2 implementation review (commit efabeab, pre-freeze, no scores exist)

**Verdict:** do not freeze yet. Seven bugs must be fixed. Two would kill or hang the chain (B1, B4). Two would produce wrong checkpoint results (B2, B5). One makes the confirmatory study unable to reach a reading within its time limits, with nothing in the code noticing (B3).

Disclosure: I ran one `scp` that targeted `/storage/ice1/2/1/gmat3/research/W2/t.py`, outside the allowed `review_tmp`, and deleted that path straight afterwards. Everything else stayed inside `review_tmp`, which is now empty. Nothing was submitted or edited.

## BUGS (must fix)

**B1. The CPU check crashes, so the data gate can never be written.** `scripts/research/W2_check.py:56-58`.
- What happens: `controls()` raises `ValueError: unparsed action 'inventory'`. Four of the 236 "You" successes are `inventory` actions ("You are carrying: a lettuce 1."), and the regular expression in `obj()` does not match them.
- Verified: the dev run 7688111 already died this way (`logs/W2-devcheck_7688111.err`). Every check before that line passed.
- Fix: return `None` for actions without an object and score the cue as 0.0 (documented), or exclude those four items from the two cue baselines and report the count.

**B2. Every checkpoint is scored in train mode, with LoRA dropout on.** `wf/research/w2/run.py:164` together with `310-318`.
- What happens: `on_ckpt` calls `val_loss` first, and `val_loss` ends with `model.train()`. `score(...)`, or `E.score_items(...)` for the 7B anchor, then runs in train mode with dropout 0.05 active. The parent `train_wm.train` calls `model.eval()` after its validation loss (`train_wm.py:216-221`).
- Consequences:
  - Every learning-curve number is noisy and wrong.
  - Scoring also advances the dropout random state, so training after each checkpoint is no longer a pure function of the seed. The anchor gets extra random draws that A2's runs did not have.
  - The smoke's reload check compares a dropout-noised in-memory score with a clean reloaded one under a 2% limit, so it would probably fail. Gate failures are never retried, so the study would stop.
- Final evaluations are clean, because `pm.eval()` runs at line 333.
- Verified: I ran `val_loss` on an eval-mode module in the dev copy, and `training` was `True` afterwards.
- Fix: have `val_loss` restore the mode it found, and call `m.eval()` in `on_ckpt` immediately before scoring. Put `assert not model.training` in `score`. Add a unit test.

**B3. The screening does not fit its time limits, and no gate notices.** `pace/W2_jobs.json`; `W2_smoke_readout.py:89-106`.
- The limit: 12 runs in a 3 h job at 90% requires at most 0.225 h per run, including all scoring.
- The rate probe finished on an L40S and gives 7,921 and 7,937 tokens/s. These are optimistic for W2. The probe never calls `.train()`, so gradient checkpointing and dropout were both inactive. That is why its two settings show identical speed and memory (about 31.3 GB). The probe then ran out of memory at micro-batch 16,384, so scoring speed was never measured and `rate_probe.json` was not written.
- Cost per run:
  - Training alone is at least 5.7M / 7,900 = 720 s (0.20 h), and perhaps 950 to 1,100 s with checkpointing on.
  - Each checkpoint scores 5,215 sequences, about 1.7M tokens. Scaling A2's measured 7B rate (3.62M tokens in 700 s) by about 5.5 gives about 60 s, 14 times.
  - The final evaluation is 16,216 sequences, about 180 s.
  - The total is about 0.5 to 0.6 h per run on an L40S.
- What happens: each screening job keeps about 4 to 5 runs, so about seeds 1 and 2 finish. Every primary arm then falls below the three-seed minimum and reads "not interpretable". The smoke gate still passes and about 12 GPU-h are spent.
- E1 has the same problem: about 5 of its 9 runs fit.
- Fix:
  1. Make the plan part of the gate. Pass only if every screening arm keeps the pre-specified number of seeds (at least 3, preferably 5).
  2. Cut cost. At checkpoints, score the aligned, swapped and neutral lines on `curve_fail` plus neutral on `succ` (A2's 1,417 sequences), and keep the symbolic lines and legitimate-use items for the final evaluation or a few checkpoints. Set `grad_ckpt=False` for 1B (31 GB at 8,192 tokens fits the L40S). Together these give roughly 0.33 h per run.
  3. Rebalance the jobs to 10 and 10. ScreenB has 8 runs in the same 3 h and cannot take screenA's dropped ones.
  4. Re-run the probe with `.train()` and a guarded micro-batch. The E1 hours and the 14 h cap need re-planning: the limits sum to 13.25 h plus 0.5 h for the probe, so no retry fits.

**B4. If stage 0 fails or times out, the whole chain hangs forever and no report is written.** `pace/W2_submit.sh:25-29`.
- What happens: the screening and anchor jobs use `afterok` on stage 0. The cluster has `DependencyParameters=(null)`, so nothing cancels jobs whose dependency can never be met. They would stay pending, and so would E1 and the analysis.
- Stage 0 is likely to be tight at its 1.5 h limit:
  - Base scoring is about 4 min.
  - The smoke has seven process launches, 14 full 1B checkpoint evaluations and a full final evaluation, about 35 min.
  - The sweep is 4 or 5 points of 2.85M tokens, about 25 to 45 min. In A2 the edge-extension point won.
- Verified: `scontrol show config`; the timings are estimates.
- Fix: add `--kill-on-invalid-dep=yes` to the screening and anchor jobs, or use `afterany` for all (the jobs already check the gates themselves). Give stage 0 at least 2 h, or score a small item subset in the smoke.

**B5. The learning-curve tables stop at step 37 of about 173, for every arm with mixed step counts.** `analysis.py:327`.
- What happens: `curves()` keeps only steps common to all seeds. Optimizer steps are 174, 173, 173, 172 and 173 for seeds 1 to 5, and the late checkpoints round differently (172: 49, 74, 98, 123, 147; 173: 49, 74, 99, 124, 148; 174: 50, 75, 99, 124, 149). With all five seeds nothing after step 37 survives, including the final checkpoint. The report prints the truncated table without saying so.
- The seed-paired natural-minus-arm column has the same problem.
- Verified: step counts computed from the dev check's token totals, and the step lists by running `ckpt_steps`.
- Fix: align by checkpoint index (or nominal fraction k/7), and report the step range. The planted test misses this because it uses 174 steps for every seed.

**B6. One crashed run stops every remaining run in its job.** `pace/W2_runs.sbatch:27` under `set -e`.
- A non-finite loss, a memory error or a truncated `train_metrics.jsonl` line on resume in the first run loses up to 11 others. Nothing in the design says this is intended.
- The analysis still runs after a and b (`afterany`) and lists the missing runs, so this is loss rather than misreporting.
- Fix: `... || { echo "FAILED ${r}"; rc=1; }`, and exit with `rc` at the end.

**B7. The submit script ignores `sbatch` failures.** `pace/W2_submit.sh:15, 24-29`.
- What happens: inside `$(sub ... | tail -1)` bash drops `-e`, so a refused submission returns an empty ID and the script continues.
- Verified with a mock `sbatch` that refused screenB. E1 was also refused, because its dependency became `afterany:102:`. The script then tried the analysis with `afterany::104`, and exited 0.
- This is plausible because the 50-job limit is shared by all studies.
- Fix: after each `sub`, `[[ "$id" =~ ^[0-9]+$ ]] || exit 1`, and print what was already submitted.

## SHOULD-FIX

**S1. The half-run adapter is never saved.** `run.py:226-228`. Saving sits inside `if (step + 1) in ckpts`, and half the run (step 86 or 87) is not in the checkpoint list, so only steps 6 and 18 are saved. Design 4.5 promises step 87, and the unit test asserts only the list. Either save outside the checkpoint branch, or drop it from the design, which also saves scratch.

**S2. A non-positive natural-arm effect gives nonsense confirmatory readings.** `analysis.py:270-288`. If training lowers the natural arm's effect below the backbone's, the share is a ratio of two negatives. I planted this case: the absent arm read "material, size not determined" with share 0.99, and the symbolic arm read "none". Require the natural arm's mean gain to be positive (for example, a one-sided test at the same level), otherwise "not interpretable: the natural arm shows no acquired effect". The OLMo-2-1B backbone's own effect is unknown, so this is not hypothetical.

**S3. The cost projection assumes the same GPU type later.** `W2_stage0.sbatch:7`, `W2_runs.sbatch:7`. The constraint allows L40S, A100, H100 and H200. In Workstream B the same 1B model trained in 122 s on faster nodes (at least one an H100) and 308 s on an L40S. If stage 0 lands on an H100 and the runs on an L40S, the projection is about 2.5 times too optimistic and the jobs time out. Pin all jobs to one type, or record the GPU and scale for it.

**S4. The smoke's reload check is fragile.** `W2_smoke_readout.py:54-68`. It compares scores made under two plans (checkpoint and final), so batch padding differs. Bf16 logits move in steps of about 0.06 to 0.125 nats, and that noise is added to the rounding being tested. In A2's smoke, with identical batches, the ratio was 0.41%. With B2 fixed it probably passes, but a false failure ends the study. Re-score the same plan after reloading.

**S5. "Peak memory fits the GPU" is listed as a check but never checked.** `W2_smoke_readout.py:69-70`. It is only recorded, and only for `N_a`, because the 7B smoke stops before writing `DONE.json`. Save the peak per run and check it, or remove the claim.

**S6. The projection uses the maximum step and checkpoint times.** `W2_smoke_readout.py:81, 85`. One slow step drops runs; A2's slowest 7B step was 36.6 s against a median of 25.4 s. It also omits about 1 to 2 s per checkpoint for saving state, and hard-codes 60 s loading although `sample.json` records `load_s`. Use the median with a stated margin.

**S7. The report does not print what it should.** `W2_analysis.py:349-352`. `incomplete`, `anchor_error`, and the runs dropped by the smoke plan go only to the JSON or nowhere. A reader cannot tell "dropped by the plan" from "crashed". The anchor's `except` should be `Exception`, since a `TypeError` there blocks the primary report. Runs that failed competence are averaged into the curves without a mark.

**S8. A design statement about A2's R seed 1 is not exact.** Sections 4.3 and 4.4 say the anchor shares its step plan with A2's P and R seed 1. A2's R grouped steps from its own token counts (2,839,637 against 2,839,265). The step count (174) and curve steps match, but the groups can differ. Correct the wording.

**S9. The expand gate is written once, even after an infrastructure failure.** If a screening job times out, E1 runs (`afterany`) and can write a permanent `false`; a legitimate resubmission of the screening then cannot release E1. State this as intended, or write the gate only when all allowed screening runs are finished.

## MINOR

- `gates.allowed` has no distinction between "no" and a Python error; both skip the run quietly.
- The smoke's 5% resume tolerance is loose. On the same GPU the losses should agree to about 1e-3.
- `holm` shrinks the family when an arm is not interpretable; use three always.
- `included()` silently skips the format-control AUC flag if `controls.json` is missing.
- The reading "none" includes strongly negative shares; say so in the report.
- `train_metrics.jsonl` is not written atomically, so a kill mid-line makes every resume crash. The parent has the same weakness.
- If killed between saving state and writing the metrics line, that checkpoint's metrics row is lost (the score file survives, and the analysis uses the score file).
- `scripts/research/W2_ledger.sh`, mentioned in the submit script, does not exist.
- The trajectory pool is not hash-pinned; only the sample's ID hash and token count are compared with A2.
- Three codes are in this Mac's word list ("degas", "rafik", "kafiz"); cosmetic.
- The log banner does not print `JOB`.
- `val_loss_own` duplicates `val_loss_natural` in the natural arm.

## Scratch
- One 1B run leaves about 19 MB of scores (14 checkpoints of 5,215 records plus 16,216 final, about 213 bytes each). With 24 MB adapters it totals about 90 MB with the two intermediates actually saved today, or about 115 MB once S1 is fixed.
- All 29 1B runs are therefore 2.6 or 3.3 GB, plus about 0.1 GB for the anchor.
- Transient resume states add about 0.15 GB per 1B job and 0.5 GB for the anchor. The peak could slightly exceed 4 GB if S1 is fixed by saving, so drop one intermediate adapter. There are 14 checkpoints, not 15.

## Wall time
- **Anchor:** 2.75 h is enough. A2's P seed 1 took 25.4 s per step, about 102 s per checkpoint and 700 s for the final items, so I estimate about 1.9 h, and the plan projects about 2.1 h against a 2.48 h allowance. A2's P run actually took 1.71 GPU-h, not 1.5.
- **Stage 0, screening and E1:** not plausible as written (B3, B4).

## Verified and found correct
- **Training loop:** same loss, weights, optimizer, schedule, warm-up, clipping and resume logic as `train_wm.train`, apart from B2 and the differences the design lists. The state stores the step count and learning rate, and refuses a mismatch.
- **Step plan:** computed from the natural arm and used for every arm and the anchor.
- **Anchor inputs:** A2's and A's budget, weights and items are byte-identical, the trajectory directory is the same link, `hp.json` matches its pin at 1.6e-3, and `wf/research` matches A2's checkout except for `w2`. Seed-1 tokens, steps and trajectory IDs equal A2's. The LoRA seeding order is the same.
- **Scoring:** `item_jobs` and `score` match `eval_wm` on index alignment, the "minus" candidate and the tag. Final evaluations read the saved adapter in eval mode.
- **Resume:** a kill before the first checkpoint, mid-training, after training, or during evaluation is valid. Metrics are truncated to the resumed step, score files are atomic, and `DONE.json` is written last. I found no stale-file read.
- **Data:** the permutation is a true within-verb permutation over the sample, weights travel with observations, `_rng` is SHA-256 seeded and so stable across processes, randomized lines reproduce A's draws, and the absent and symbolic lines are built correctly. All data and prompt checks in the dev run passed; the longest item is 728 tokens.
- **Gates:** a missing, partial or false gate file blocks work, and dependent jobs then exit 0. Resubmitting stage 0 with existing gates skips the smoke and resumes the sweep by point.
- **Statistics:** the Fieller derivation is right. In 400 random cases its bounds matched direct inversion to within 1e-5 for every bounded interval. The analysis and report also run with zero runs.
- **Environment:** package versions match the assertion, SciPy and pytest are present, the 1B and 7B weights are present with index files, and all GPU constraint names exist.
