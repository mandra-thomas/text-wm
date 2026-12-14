# Independent implementation review of DR2, 2026-12-12

A fresh reviewer briefed with the design note and code paths only, on commit 192b2e1. Saved verbatim below. Responses
are in `DR2_design.md`, section 14.

---

DR2 implementation review: worktree research/DR2 at 192b2e1, reviewed 2026-12-12

**What I checked and how.** I read the design note (sections 1 to 11), both runner files (`wf/research/dr2/data.py` and `run.py`), B2's and B's runners, `DR2_analysis.py`, the parts of `DR_analysis.py` and `metrics.py` that DR2 uses, the probe builder, and all four Slurm scripts. I also ran these checks on the CPU:
- The full test suites (`test_DR2` and `test_DR`).
- The exact quantities on the committed probe files.
- The checkpoint probe subset against what `ckpt_metrics` needs.
- Two planted gate scenarios that the tests do not cover.
- An empty-study analysis, of the kind a calibration failure leaves.
- Bash stubs of the `one`, `retry` and `calib` control flow under `set -euo pipefail`.

**Confirmed correct (verified by running code):**
- The exact excesses on the new probes are −1.948, −0.962, 0, +0.890 and +1.603 nats (probability −0.178 to +0.199), as the design states.
- The legitimate LR9 effect Δ is 0.478 nats over 900 unsettled probes, so the margin is ±0.159.
- At LR1 the exact interventional goal difference is exactly 0 on every unsettled probe, so `ckpt_metrics`' uncorrected E equals DR's E.
- Both probe files have complete pairs: 150 per settled type, 120 certain, no missing twins, 300 sighting probes.
- The checkpoint filter in `run.py` selects 1,200 of 2,520 probes per generator, and `ckpt_metrics` runs on that subset without a KeyError.
- Checkpoint steps are 78, 156 and 313 of 626 steps in stage B.
- No stage-B arm and no stage-A set produces auxiliary sequences, so `n_main = len(seqs)` is right.
- The analysis completes and writes a report when no run exists and calibration failed.
- The shell functions behave as intended under `set -e`: retry once, count failures, stop on the third.
- Tests: `test_DR2` 9/9 pass; together with `test_DR`, 47 passed and 1 skipped (torch).

**Runner, by reasoning (peft 0.22.0 per `notes/research/README.md`; not run, no torch here):**
- `PeftModel.from_pretrained(..., is_trainable=True)` resets `inference_mode` to False, so only the LoRA weights require gradients. AdamW gets exactly those; an empty list would crash, not train silently.
- With peft's default `autocast_adapter_dtype=True`, the bfloat16 stage-A weights should be copied into float32 LoRA parameters. Stage B would then continue the bf16-rounded stage-A weights in float32, as in stage A and B2. I could not confirm this without peft (see finding 12).
- A resumed stage-B run loads its own final adapter, which already holds the continued weights. Nothing needs stacking.
- Checkpoint scoring is a no-grad, eval-mode pass. LoRA dropout is 0, OLMo 2 has no dropout, and the batch-order random generator is numpy's, which scoring does not touch. So scoring does not change the training trajectory beyond GPU nondeterminism.

## Findings

**1. MAJOR — the time limits are too tight on an L40S; the C2 branch would probably be killed before its gate runs.** Files: `pace/research/DR2_submit.sh:18` (calibration, 2:50) and `:20` (main, 7:40).

My estimate uses DR's measured pace:
- DR's GPU job took 1 h 12 min on an L40S for the smoke plus 10 runs, about 6.2 to 6.4 minutes per 20,000-episode run including model loading.
- B2 measured on an H100: 125 s of training, 25 s of final scoring, about 10 s of midpoint scoring. An L40S takes about 2.3 times as long.

Applied to DR2:
- **Stage A** (1,250 steps, 80,000 episodes generated and tokenised, 2,520 probes scored) takes about 15 minutes on an L40S, not the design's "about twice" 6.5 minutes.
- **Each stage-B arm** takes about 7 minutes. Its three checkpoint scorings cover 1,200 probes each, against B2's single 1,320-probe midpoint.
- **Calibration:** the smoke (about 10 min), 6 stage-A runs (about 92 min) and 6 C1 runs (about 36 min) come to about 2:18. The C2 branch adds about 36 min, giving about 2:54. That exceeds the 2:50 limit.
- **Main:** 8 × (15 + 6 × 7.2) is about 7:50, also over 7:40.

Why it matters:
- C1 failing is a realistic outcome; OLMo's competence failure is why DR2 exists. If it happens on an L40S, the job is likely killed during the last C2 runs, before the gate is evaluated.
- No verdict means the main job is cancelled. The design says a time-limit kill is not an infrastructure failure, so it may not be resubmitted. The study would end with nothing.
- For the main job the loss is smaller (part of seed 107, so 7 seeds), but still avoidable.

Fixes:
- Use the cap. 12 minus 10.5 leaves 1.5 GPU-hours, so for example calibration 3:30 and main 8:20 (total 11:50). Move the calibration deadline earlier so main can still start by 16 Dec about 11:20.
- Skip checkpoint scoring for `r0_LR9`: pass `--ckpt-fracs` with no values for that arm. `curves()` never reads it.
- Skip C2 when stage A already fails (finding 5).
- Re-derive the cost table in design section 9 from these per-run figures.

**2. MAJOR — the calibration gate counts stage-A competence and stage-B competence separately, not seed by seed.** File: `scripts/research/DR2_analysis.py:97-98`.

The design asks for "at least 5 of 6 seeds competent after stage A **and** after stage B". The code requires at least 5 competent stage-A runs and, separately, at least 5 competent stage-B runs.

Verified with a planted case: stage A competent on seeds 200 to 204 and stage B competent on seeds 201 to 205. Only 4 seeds are competent at both, yet the gate returns "pass" with C1.

Why it matters: the gate decides the whole study. This is its most lenient reading, and the design does not state it.

Fix: count seeds whose stage-A run and whose stage-B run (for that configuration) are both competent, and require at least 5. Report the stage-A count separately for information. Add the planted case above as a test.

**3. MAJOR — the gate says "calibration failed" when unfinished seeds could still change the outcome.** File: `DR2_analysis.py:99`.

`incomplete` is true only when fewer than 5 runs finished. Verified: stage A complete, C1 with 5 finished runs of which 4 are competent, and the sixth crashed twice. The gate returns "calibration failed", not "incomplete".

Consequences:
- Under C1 alone, an infrastructure crash sends the study to C2. That is a protocol deviation: C2 is meant to run only if C1 fails scientifically.
- In the final gate, the same situation would record a scientific failure that is never retried, when the honest status is "incomplete".

Fix: "pass" if at least 5 seeds are jointly competent. "Calibration failed" only if, even counting every unfinished seed as competent, fewer than 5 could be (for stage A and for every configuration). Otherwise "incomplete". Add the planted case.

**4. MAJOR — a crash in the gate script is treated as "C1 failed", and the job then ends with exit 0 and no verdict.** Files: `pace/research/DR2_calib.sbatch:79-88`; `DR2_analysis.py:325`.

The gate script returns 1 both for "calibration failed" and for any Python traceback. The batch script treats any status other than 0 or 2 as "C1 failed" and runs C2.

Verified with a Bash stub: if the final gate also crashes, no `gate_calib.json` exists. The `head` inside `$(...)` fails, but `echo` returns 0, so the job exits 0. Main then exits 0 ("gate absent"), and the analysis writes an uninformative report on 16 December.

Fix:
- Give "failed" its own exit code (for example 10), keep 2 for "incomplete", and let a crash give 1.
- In the batch script, branch on the status read from the written JSON file, not on the exit code alone.
- If neither a verdict file nor a `.incomplete` file exists after the gate, `exit 1`.
- Apply the same pattern to the competence gate at `DR2_main.sbatch:51-52`. That one already handles a missing file correctly.

**5. MINOR — C2 is run even when stage A has already failed.** File: `DR2_calib.sbatch:81-85`.

If fewer than 5 stage-A starts are competent, no configuration can pass, but six C2 runs (about 36 L40S minutes) are still trained. That makes finding 1 worse.

Fix: read `stage_a.competent` from `gate_C1.json`. If it is below 5, copy `gate_C1.json` to `gate_calib.json` as the verdict, recorded explicitly as "calibration failed (stage A)".

**6. MINOR — the start is scored at a different precision from the weights the arms continue.** Files: `run.py:205-206`; `DR2_analysis.py` `stage_a_baseline`, `knowledge`, `calib_gate`.

Stage A's own scores (stage-A baseline, competence after stage A, and the paired "change from the start") come from the float32 adapter. Every arm starts from the bfloat16 copy. The difference is probably below 0.01 nats.

Fix: state it, or rescore stage A from the bf16 copy after `keep_bf16` (cheap: one scoring per seed).

**7. MINOR — the report does not say which calibration verdict and learning rate applied.** File: `DR2_analysis.py:230-256, 362-365`.

- `report_extra` never prints the calibration verdict, the chosen configuration or the stage-B learning rate. These are in the JSON only.
- After a calibration failure, the report says "Competence condition … NOT met … rm1 0/0" and "gate stopped the study" without naming the gate (seen in the empty-study run).
- The report also mixes two competence definitions: DR's sighting-only rule in the DR section, and DR2's four-criterion rule in the "competent share" column.

Fix: add a calibration paragraph (status, configuration, learning rate, per-configuration counts), name the gate that stopped the study, and label the two competence definitions.

**8. MINOR — the knowledge estimands are narrower than the design.** File: `DR2_analysis.py:199-224`.

Design section 5 asks for:
- each registration type as a change from the start: only sighting, certain success, retry and history slope have changes, not locked, carried or elsewhere;
- "each change's dose slope": none is computed, although the docstring claims it;
- knowledge and history calibration for "every arm": `r0_LR9` is excluded.

Fix: add the missing changes and the per-seed dose slopes, or amend the design to match.

**9. MINOR — the secondary estimands skip the provenance and readability filters, and the analysis never checks the start hash.** File: `DR2_analysis.py:114-224`.

- `legit_use` (a pre-specified secondary reading), `stage_a_baseline`, `knowledge` and `curves` read every run with DONE, without the commit, probe-file and clean-tree checks that `A.collect` applies, and without the non-finite and reply-mass filter.
- The analysis never checks that each stage-B run's `init_sha` equals the hash of its own seed's `A/seed<s>/adapter_final_bf16`. Only the smoke checks this.

Fix: one helper that applies `A.provenance_problem` plus the readability rule to every run read (including `r0_LR9` and stage A), and an `init_sha` check per stage-B run. List removed runs in the report.

**10. MINOR — the smoke scores the main probes.** File: `DR2_calib.sbatch:41`.

The tiny smoke models (seed 951) score the main probe file. That contradicts design section 7 ("the main probes meet no model before the main stage"). It is harmless, since no goal effect is read.

Fix: score the calibration probes in the smoke, still checking the main and reference hashes, or reword the design.

**11. MINOR — the runner's docstring and its resume behaviour differ from the code.** File: `wf/research/dr2/run.py`.

- The docstring (lines 9-20) says "three changes, and nothing else". The batch-order generator also changed, from `[seed, 5]` to `[seed, 5, 0/1]` (line 60). Harmless, but undeclared.
- The docstring says the float32 copy is deleted "after DONE"; it is deleted before.
- The resume path from `adapter_final_bf16` (lines 180-181) is in practice unreachable: the bf16 copy is only made after complete scores and `run_meta`. It is untested. If it were ever reached with a partial float32-scored file, it would mix bf16-scored rows into it.

Fix: correct the docstring. Either drop `adapter_final_bf16` from the resume tuple, or delete `scores_final.jsonl` before rescoring from it.

**12. MINOR — nothing checks numerically that stage B continues the stage-A weights.** Files: `run.py:190-192`; the smoke gate.

Stage B's start is checked only through the recorded hash. Nothing asserts that the loaded LoRA weights equal the file and are float32 trainable parameters. That depends on peft's `autocast_adapter_dtype` default, which I could not run here.

Fix: after loading, assert that every trainable parameter is float32 and requires gradients, and that it equals the safetensors tensor cast to float32. Record the stage-B validation loss before step 1 in `val.json`. In the ICE dry run, check it is close to stage A's final validation loss.

**13. MINOR — scratch use is under-estimated.** Design section 9 counts 62 adapters (2.9 GB). The code keeps:

- 8 stage-A adapters
- 48 stage-B adapters
- 6 calibration stage-A adapters
- 6 or 12 calibration r0 adapters
- 4 smoke adapters

That is 72 to 78 adapters at about 48 MB each (24.1 M LoRA parameters in bf16), or 3.5 to 3.8 GB. With score files (about 5 MB per stage-B run), the total is likely just over the approved 3.5 GB.

Fix: delete the smoke and calibration adapters after the gate, or update the figure and the approval.

**14. MINOR — a resubmission can be pre-empted by the queued final analysis.** File: `DR2_analysis.sbatch:17, 22-24`.

The `DR2-final` job (FINAL=1, 16 Dec 19:30) is queued as soon as the first analysis refuses. After any manual resubmission, for example after an incomplete calibration, it can still fire. The resubmitted main may run until 19:40, so the final job could write a partial report and SHA256SUMS. The fresh analysis then exits "report already written". Also, if `sbatch` fails, `tee` still creates `JOB_FINAL`.

Fix:
- Add to the resubmission procedure in `DR2_runs.md`: scancel `DR2-final` and remove `JOB_FINAL`.
- Have the analysis refuse while `squeue -h -n DR2-main,DR2-calib` is non-empty.
- Write `JOB_FINAL` only when `sbatch` succeeds.

**15. MINOR — a failed smoke gate exits 0.** File: `DR2_calib.sbatch:39, 61`.

Main then runs and exits 0, and the 16 December report says nothing about the smoke. A code crash inside the smoke (`RUN` at lines 42 and 44) exits non-zero without writing a gate file.

Fix: exit non-zero on smoke failure, so main is cancelled, and have the analysis report mention the smoke gate.

**16. MINOR — gaps in the tests.**

- `test_DR.py::test_planted_null_and_not_determined` is flaky. It seeds from `abs(hash(name))`, and Python's string hash changes between processes. Verified: it failed in 2 of about 5 runs without a fixed hash seed and passed with hash seeds 0 to 5. Design section 14 relies on "the full test suites in the training environment". Use `zlib.crc32` or set `PYTHONHASHSEED=0`.
- No test covers:
  - the per-seed rule or the incomplete-versus-failed boundary (findings 2 and 3);
  - crash versus failure exit codes;
  - the Slurm control flow, the C1-to-C2 branch and the learning rate passed to main (a stub-`RUN` dry run of the scripts would do);
  - the runner's checkpoint filter (it is in `run.py`, which needs torch);
  - legitimate-use readings "exceeded" and "not determined";
  - provenance in DR2.
- The "not competent for lack of sighting" case also fails certain success (`_scores_for` sets both), so it does not isolate the sighting criterion.
- `test_stage_a_is_w6_tester_text…` claims to test task-independence but only checks episode length.
- The "refusal under an incomplete calibration file" test writes "incomplete" into the verdict file itself. The pipeline never does that: it writes a `.incomplete` file and leaves the verdict absent, which is covered elsewhere.

**Checked and not a problem:**
- **Seeds:** stage-A training and validation streams (1,050,000 + seed and 1,060,000 + seed) collide with neither W6's streams, nor each other, nor the family, house or probe streams.
- **Generators:** each run filters probes by its generator; calibration probes are LR1 only.
- **Checkpoint indexing:** files are sorted by step and then the final file is appended, giving 4 indices.
- **DR's competence gate:** it loads LR1 probes by default.
- **The learning rate passed to main:** read from `stage_b_lr`.
- **Config equality:** `stop_before_scoring` is excluded; `init_sha` is included.
- **The "finished but stopped before DONE" path:** it writes DONE without retraining.
- **Clean-tree and freeze-tag checks:** present in all three jobs and the submit script; `.pytest_cache` and `__pycache__` are ignored.
- **Deadlines:** the sum of limits is 10.5 GPU-hours, within the 12 cap.

Verdict: needs another review after fixes (a short confirming review of findings 1–4 and their new tests is enough)

---

## Confirming review (same reviewer, findings 1 to 4, commit ff3a3ec), saved verbatim

Confirming review of DR2 implementation findings 1 to 4, at ff3a3ec (branch research/DR2)

**What I did.** I read the diff from 192b2e1 to ff3a3ec for the analysis script, the four Slurm scripts, the runner (`run.py`), both test files and the responses in design section 14. I then ran these checks on the CPU:
- `test_DR2` and `test_DR` together: 47 passed and 1 skipped (it needs torch). DR's planted tests now use a fixed seed (`crc32`).
- My two planted gate cases from the first review.
- A Bash copy of the new calibration branching, run with every combination of gate exit codes.
- A planted analysis with `--check-provenance` and one stage-B run whose recorded start hash is wrong.

## Findings 1 to 4

**1. The time limits: fixed.**
- The new limits are 3:20 for calibration and 8:30 for main, 11.83 GPU-hours in total (cap 12).
- The calibration estimate with C2 is about 3:00, so there is now margin.
- The LR9 arm is no longer scored at checkpoints. C2 is skipped when the stage-A starts already rule out a pass.
- The from-base anchor runs last in the main job, so a time limit costs only the anchor. On an L40S the main estimate (7:40 plus 0:50) equals the limit, so the anchor may be partly lost there. The design accepts that.
- The deadlines are consistent:
  - Calibration must start by 01:40 on 16 December.
  - Main must start by 11:00 and finish by 19:30.
  - The final analysis is queued for 19:45, after main's deadline.

**2. The seed-by-seed rule: fixed (verified).**
- My planted case now returns "calibration failed": stage A competent on seeds 200 to 204, stage B on 201 to 205, so only 4 seeds are competent at both. Before the fix it returned "pass".
- The case is now a test ("joint").

**3. "Incomplete" versus "failed": fixed (verified).**
- My case of 5 finished stage-B runs, 4 competent and 1 unfinished now returns "incomplete".
- "Calibration failed" is returned only when no configuration could reach 5 even if every unfinished run turned out competent.
- "Calibration failed (stage A)" is returned when the starts alone already rule out a pass.
- Tests cover an unfinished stage-B run, an unfinished stage-A run, and the stage-A failure.

**4. Exit codes and the missing verdict: fixed (verified).**
- The gate now returns 0 for pass, 10 for a failure (and writes a verdict file), and 2 for incomplete (it writes only the `.incomplete` file). Any other code is a crash.
- I ran the batch script's branching with every combination. C1 passes, giving a verdict. C1 fails because of stage A, giving a verdict with no C2 runs. C1 fails otherwise, so C2 runs and then:
  - C2 gate exits 0 or 10: verdict written, exit 0;
  - C2 gate exits 2 or 1: exit 1, no verdict.
- When C1's gate is incomplete or crashes, the job exits 1. The final check fails the job if no verdict file exists.
- Calibration adapters are deleted only after a verdict exists, so a resubmission can still continue C2.

**The start-hash check also works.** In the planted analysis with provenance checking, the run with the wrong start hash was removed from the primary family and from the secondary estimands, and it was listed. The other estimands and the predictions still computed. The test suite does not exercise this path (new item 4).

## New items the fixes introduced

**1. MINOR — the "a DR2 job is still queued" refusal also counts jobs that are just finishing.** File: `DR2_analysis.py`, the `squeue` call in `main`.
- By default, `squeue` also lists jobs in the "completing" state (CG).
- Slurm can release an `afterany` dependency while the main job is still completing. If that happens, the first analysis job refuses, and the report is delayed to the queued final run at 19:45 on 16 December.
- The result would be late, not wrong.
- Fix: list only states that mean training may continue, for example `-t PD,R,CF,S,RQ`.

**2. MINOR — the label "reduced, within margin" overstates what it shows, and P5 counts it as confirmed.** Files: `legit_use` and `score_predictions` in `DR2_analysis.py`, and P5 in design section 3.
- The label is given when the upper end of the 95% interval lies between minus a third of the exact effect and 0.
- That class can only be reached after "kept" has failed. Its 95% interval ends below 0, so for "kept" to fail, the lower end of the 90% interval must reach minus a third of the exact effect.
- So the data do not show that at least two thirds of the effect was learned. For example: model minus exact −0.30, 95% interval −0.50 to −0.10, against a third of the exact effect, 0.159. The point estimate is a 37% loss, yet the class is "reduced, within margin" and P5 scores "confirmed".
- The code follows the design, so this is a pre-specification issue. It is cheap to fix before the freeze, and cannot be fixed after it.
- Fix: rename the class "reduced, size not determined" and score P5 "undecided" for it. Do the same for "exceeded, within margin" if it is meant symmetrically. Scoring "exceeded" as confirmed is fine.

**3. MINOR — the resubmission rule is nearly empty under the cap.** 3:20 plus 8:30 leaves 0.17 GPU-hours. So "an incomplete calibration, including a time-out, permits one resubmission" only works if the main limit is cut, for example to 7:40 by dropping the anchor. That would leave about 1 hour for the unfinished C2 runs. State that rule in `DR2_runs.md`.

**4. MINOR — no test covers the start-hash removal.** It runs only with `--check-provenance`, and the planted tests run without it. It worked in my manual check; adding it as a test would be cheap.

**Nit.** `"${CK[@]}"` with an empty array under `set -u` needs Bash 4.4 or later. ICE's RHEL 9 has Bash 5.1, so it is fine there.

**Checked and not a problem:**
- `init_check`'s parameter-to-file key mapping matches.
- Casting to float32 happens before the optimizer is built.
- `val_loss_start` uses no random stream, so it does not change training.
- Stage F (the from-base anchor) uses the same data and batch order as stage B for the same arm and seed. Its config records no start. Its adapters are deleted, and it is filtered as a run with no start.
- The smoke now scores the calibration probes and still checks the main-probe hashes. A failed smoke exits 1 and the report names the smoke gate.
- `JOB_FINAL` is written only when `sbatch` succeeds.

fix first: new items 1 and 2 (one-line changes, no further review needed); otherwise freeze
