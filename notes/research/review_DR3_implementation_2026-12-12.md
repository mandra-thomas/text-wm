# DR3: independent implementation review (2026-12-12), verbatim

Reviewer: a fresh agent, briefed with the design note, the run record and the code paths only, on commit 3de6869.
Saved verbatim below.

---

**Summary.** I read the design and the run record, all of the DR3 code, the batch scripts, and the frozen DR and DR2 functions the code calls. The CPU test suite passes (15 tests, about 3 minutes). I also ran four extra checks in a scratch folder, without touching the worktree:
- a stubbed dry run of the main job's seed loop under `set -euo pipefail`;
- the two-stage analysis with provenance switched on and deliberately wrong start hashes;
- the analysis with no assigned seeds;
- a case that can tell the pooled reading condition apart from DR's per-arm one.

Most of the code matches the design:
- The recipes, learning rates, episode counts, seeds and probe files are right.
- Calibration scores only the neutral line, and its gate logic is correct: the tie goes to D3, S1 needs the start and the continuation to be competent seed by seed, and "incomplete" writes no verdict file.
- The scorer and training-loop copies differ from the frozen code only where the design says.
- The patched reading condition does take effect inside the private copy of DR_analysis.
- The Holm correction is over six tests, the T6 legitimate-use classes are DR2's, and the stopped report after a failed calibration computes no contrast.

But the main job has one fatal shell bug: it kills the job at the moment the platform gate should first run. There are also three major problems. Two are in how the main job, the gate and the analysis interact on resubmission. The third is a missing provenance check in the two-stage branch.

**Findings**

1. **FATAL — the main job exits with status 1 right after the second assigned seed.**
   - **Where:** `pace/research/DR3_main.sbatch`, line 122: `read -r -a FIRST2 < <(head -2 "$ASSIGNED" | tr '\n' ' ')`.
   - **Bug:** `tr` turns every newline into a space, so `read` reaches end of input without a final newline and returns status 1. The command is in the body of an `if`, not its condition, so `set -e` applies and the script exits.
   - **How it shows on the cluster:** I reproduced it in the stubbed dry run (rc=1 just after "== seed 401"). The job dies after the twelve runs of the first two seeds. The platform gate never runs, and neither `MAIN_END` nor `ADAPTERS.sha256` is written. The analysis then refuses and queues itself for 16 December. A resubmission dies the same way after its first seed, because ASSIGNED already lists two seeds. The study would get at most two seeds, and every primary test would read "not computed".
   - **Fix:** use `mapfile -t FIRST2 < <(head -2 "$ASSIGNED")`, or append `; echo` inside the process substitution, or add `|| true`.
   - **Also:** add a CPU test that runs both batch scripts with `RUN`, `start-check` and `platform-gate` stubbed. My dry run, after this fix, completed all 24 direct seeds, and in the two-stage branch reached 16 starts with 14 assigned.

2. **MAJOR — on resubmission, the platform gate runs too early.**
   - **Where:** `pace/research/DR3_main.sbatch`, lines 121–126.
   - **Bug:** The condition is "ASSIGNED has at least two lines and no gate file exists". Suppose the first job died (for example, a node failure) after seed 401 was written to ASSIGNED but before the gate ran. The resubmission then runs the gate after the first iteration (seed 400), while seed 401's runs are still unfinished.
   - **How it shows:** I reproduced it. The gate is called with `--seeds 400 401` after seed 400 only. Unless all six runs of seed 400 are competent, the gate reads "incomplete". The job then stops with reason "platform gate incomplete" and exit 5, which wastes the single resubmission the design allows.
   - **Fix:** run the gate only once the loop has passed the second line of ASSIGNED in the current job (for example, `[[ $SEED == $(sed -n 2p "$ASSIGNED") ]]` or any later seed). Alternatively, require every run of both seeds to have been attempted in this job.

3. **MAJOR — the chained analysis computes contrasts immediately after an infrastructure stop, which then forbids the resubmission the design allows.**
   - **Where:** `pace/research/DR3_main.sbatch` writes `MAIN_END` on line 129 for every reason, including "failures" and "platform gate incomplete", which then exit 5 (line 134). `scripts/research/DR3_analysis.py`, lines 578–583, treats any existing `MAIN_END` as "the main job has ended".
   - **How it shows:** The analysis is `afterany` on the main job, so it starts at once and computes every contrast on the partial runs. The design's rule "once any contrast has been computed, no DR3 training job is submitted or resubmitted" then rules out the resubmission that section 10 grants for "a crash the retry did not fix". The run record's "cancel the queued analysis first" cannot be done in time, because the analysis starts the moment the main job exits.
   - **Fix:** in `analyse`, treat a `MAIN_END` whose reason is "failures" or "platform gate incomplete" as not ended. That is, refuse with exit 3 and queue the final analysis, unless `--final` is given or the deadline has passed. Alternatively, do not write `MAIN_END` for those two reasons.

4. **MAJOR — in the two-stage branch, the LR9 arm's start hash is never checked, and the per-arm competence tables ignore the start check.**
   - **Where:** `scripts/research/DR3_analysis.py`, lines 363–368 (the DR2 `usable` start-hash check runs only on the coupling-arm runs in the metrics table), lines 370–374 and 378 (`usable_any`, used for T6), and lines 396–405 (competence by arm).
   - **How it shows:** I planted a wrong start hash on `r0_LR9` for seed 400 and on `rp1` for seed 401, with provenance switched on.
     - T6 still used all five LR9 runs, including the wrong one.
     - `rp1|401` was correctly removed from the primary tests, but it was still counted in rp1's competence share, in the knowledge tables, in the P7 prediction and in the complete-block sensitivity seeds.
     - LR9 runs that are unusable are never listed in the report's invalid runs.
   - **Why it matters:** Design section 12 says the analysis checks every run's start hash, and DR2 checked its own LR9 arm this way.
   - **Fix:** in the two-stage branch, make `usable_any` call `D2.usable(d, root/"runs"/"A"/f"seed{s}"/"adapter_final_bf16")`. Use that one usability rule for T6, competence by arm, knowledge and sensitivity, and add LR9 invalid runs to the invalid list.

5. **MINOR — a platform-gate failure prints no estimates.**
   - **Where:** `scripts/research/DR3_analysis.py`, lines 576–577 and 596–611, against lines 625–627.
   - **Bug:** A failed platform gate sets `stopped_by`, so the stopped-report branch returns before anything is computed. The block at lines 625–627, which removes readings but keeps estimates, can never run.
   - **Why it matters:** Design section 11 and the run record both say "estimates printed without readings".
   - **Fix:** leave the platform gate out of the early stopped branch and let lines 625–627 handle it.

6. **MINOR — the secondary rules are read against the old five-test Holm readings.**
   - **Where:** `scripts/research/DR3_analysis.py`, after line 392.
   - **Bug:** `A.analyse` computes `secondary_readings` using T3's reading under Holm over five tests. DR3 then recomputes the readings over six tests but does not recompute the secondary rules, so their offset branch can disagree with the printed T3 reading.
   - **Fix:** add `res["secondary_readings"] = A.secondary_readings(res["secondary"], prim, res["exact_log_ratio_slope"])` after the six-test readings are set.

7. **MINOR — the two-stage start counter and seed order go wrong on resubmission.**
   - **Where:** `pace/research/DR3_main.sbatch`, lines 97 and 104–106.
   - **Bug:** Seeds already in ASSIGNED do not add to `starts`, so a resubmission can attempt up to 16 new starts on top of those already made, against the design's cap of 16. Also, a seed whose start crashed is neither assigned nor marked NOT_ASSIGNED. A resubmission retries it before finishing seeds assigned after it, against "assigned seeds are completed before new ones".
   - **Fix:** also add 1 to `starts` for seeds in ASSIGNED in the two-stage branch. Optionally, complete assigned seeds in a first pass before attempting new starts.

8. **MINOR — the calibration gate's contrast-blind check only looks at the final score file.**
   - **Where:** `scripts/research/DR3_analysis.py`, lines 103–108.
   - **Bug:** `neutral_only` checks `scores_final.jsonl` only. Checkpoint files are read by `ckpt_competence` without being checked.
   - **Why it matters:** No contrast is computed from them, but the design says the gate refuses any file with another line.
   - **Fix:** apply `neutral_only` to every `scores_ckpt*.jsonl` as well.

9. **MINOR — some pre-specified secondary outputs are not computed.**
   - **Emergence:** the main runs' scores at 1/4 and 1/2 of training are produced but never read. The design lists "emergence at 1/4 and 1/2 of training" (section 11) as pre-specified secondary output.
   - **Scales for the LR9 arm:** "every arm" in section 6 is not met. They can be computed against the interventional probability without the arm references.
   - **Dissociation:** the joint distribution of registration and goal effect per item is not reported.
   - **Fix:** add these as descriptive outputs before freezing, or record their absence in the design.

10. **MINOR — P1 is scored more narrowly than the design states.**
    - **Where:** `scripts/research/DR3_analysis.py`, lines 329–336.
    - **Bug:** The design falsifies P1 whenever T1's 95% interval lies entirely outside 0.4 to 1.2. The code applies that clause only when the reading is "difference". A "not determined" T1 with an interval of, say, −0.03 to 0.19 therefore scores "undecided" instead of "falsified".
    - **Fix:** apply the interval clause for any reading that has a 95% interval, or change the design's wording.

11. **MINOR — one cell of the power table is wrong.**
    - **Where:** `notes/research/DR3_design.md`, line 330.
    - **Bug:** In the "no reversal, prior 0.3" scenario, the pessimistic T5 "no reversal" cell says 1.00. `DR3_power.json` gives 0.49 (the optimistic 0.99 is right). The other cells I checked match.
    - **Fix:** change "(1.00)" to "(0.49)".

12. **MINOR — the tests do not cover the riskiest parts.**
    - **Reading-condition test:** `tests/research/test_DR3.py`, lines 266–273, uses 4 of 8 failing seeds in rm1. DR's original per-arm condition also passes at 4 of 8, so the test cannot show that the pooled patch works. I checked separately that it does, using 5 failing seeds: competence condition met, rm1 learned 3 of 8, rm1 qualified. Use 5 of 8.
    - **Batch scripts:** no test exercises them; finding 1 is the result.
    - **Two-stage provenance:** no test runs the two-stage layout with provenance switched on; finding 4 is the result.

13. **MINOR — smaller robustness points; none blocks a freeze.**
    - **"Incomplete" is stricter than section 7's rule.** The calibration gate says "incomplete" when D3 has 8 of 8 finished and competent while D1 has runs still open, even though D1 could at best tie and a tie goes to D3. Design section 12 asks for exactly this, so the code follows the spec, but the wording in section 7 should be reconciled with it.
    - **Phase 2 trains continuations behind failed starts.** `pace/research/DR3_calib.sbatch`, lines 108–114, still trains a continuation when the start has finished and is not competent. That costs about 4 minutes a seed for a seed that cannot count. Skipping it is safe under the gate's logic, and it lowers the risk of a timeout. My estimate of the phase-2 worst case is about 2.3 to 2.5 hours against a 2:40 limit.
    - **No fetch retry in the main job.** The calibration job retries the backbone download once on exit 75 (lines 44–52); the main job (lines 51–52) does not.
    - **The smoke never runs the LR9 arm.** It also never runs a run with an empty `--ckpt-fracs`, or a stage-A start scored on all three lines. Their first execution will be in the main job.

**Verdict:** freeze after the listed fixes (no further review needed). This assumes the stubbed dry run of both batch scripts in finding 12 is added and passes, including a resubmission case with two seeds already assigned.

Scratch files from the checks are in `/private/tmp/claude-501/s/713173697456/scratchpad/dr3rev/` (`sim_main.sh`, `prov_s1.py`, `patch.py`, `empty.py`).

---

## Confirming implementation review (commit 59aec81), verbatim

DR3 confirming check (commit 59aec81): every finding I raised and methodological findings 1 to 3 are resolved correctly in the code; I found nothing new that blocks a freeze, only three minor points below.

**What I checked.** I read the new seed loop `pace/research/DR3_main_loop.sh`, the changes to `DR3_main.sbatch` and `DR3_calib.sbatch`, the rewritten `scripts/research/DR3_analysis.py`, the new tests, and the rewritten power section of the design against `DR3_power.json`. I also ran ten of the sixteen tests locally, in batches of up to seven, and all passed: the main-loop dry run (on macOS bash 3.2), the calibration gate, start check and platform gate, the two-stage provenance case, refusal and stopped reports, refusal when provenance removes every run, the frozen-code, scorer and training-loop source comparisons, and the fresh-seeds check. The other six do not finish within two minutes here and are left to the ICE run: the three planted-analysis tests, the competence-loss test, the probe-hash test and the exact-references test. I read the competence-loss test; its expectations follow from the code as written.

**Implementation findings, now resolved:**

- *Finding 1 (fatal end-of-file read).* `FIRST2=( $(head -2 "$ASSIGNED") )` no longer fails at end of input. The dry run completes all 24 seeds in the direct branch and reaches the 16-start limit in the two-stage branch. I also checked that `[[ … ]] && x=…` as the last command of an `if` body does not trigger `set -e`.
- *Finding 2 (gate too early on resubmission).* The gate now runs only once the loop has reached the second line of ASSIGNED. The dry-run test confirms it waits for seed 2's six runs.
- *Finding 3 (analysis right after an infrastructure stop).* `MAIN_END` reasons "failures", "platform gate incomplete" and "start check crashed" now cause a refusal (exit 3). They match exactly the reasons for which the main job exits 5.
- *Finding 4 (start hash and usability).* One usability rule now covers every arm, the LR9 arm included, and applies the start hash under S1. The same rule feeds T6, competence by arm, knowledge, scales and the sensitivity blocks. Unusable LR9 runs are listed in the invalid runs.
- *Findings 5 to 13.*
  - A failed platform gate now prints estimates without readings.
  - The secondary rules are recomputed after the new readings.
  - The start counter now includes assigned seeds.
  - Checkpoint files are checked for neutral-only rows.
  - Emergence, LR9 scales and dissociation cells are added; emergence uses DR2's `ckpt_metrics`, which works on the checkpoint subsets because main checkpoints are scored on all three lines.
  - The P1 interval clause applies to any reading.
  - The power table matches the JSON in every cell I compared at 16 seeds and in the 12-seed T5 cell; the old wrong cell is gone.
  - The competence-condition test now distinguishes the new rule.
  - Phase 2 of the calibration skips continuations behind non-competent starts, and the calibration gate treats them as "cannot count", consistently.
  - The main job's backbone fetch now retries once on exit 75.
  - The smoke now runs a case with an empty checkpoint list, and the gate expects it.

**Methodological findings 1 to 3, now resolved:**

- *Finding 1 (competence attributed to treatment).* A coupled arm is now called lower in competence than r0 only by an exact paired McNemar test against r0 on the same seeds. The 0.75 share is descriptive only. A shortfall in r0 or r0_LR9 is reported as a platform problem. P7 is defined against r0.
- *Finding 2 (gates read the wrong arms).* The platform gate reads only r0 and r0_LR9 (at least 3 of 4). The reading condition is r0's competent share of at least 0.5, using DR2's four criteria throughout. T6 is additionally conditioned on the LR9 arm's share.
- *Finding 3 (pretrained tendency masks T5).* T5 is now rm1 minus r0 on settled retries, paired by seed. The raw rm1 value and r0's settled-retry effect are reported as secondary. The power test confirms the paired T5 is blind to a common settled offset.

**Findings**

1. **MINOR — P1 can be scored "falsified" from a test that reads "not computed".**
   - *Where:* `scripts/research/DR3_analysis.py`, line 358, `score_predictions`.
   - *How it would show:* With two or three complete seeds, T1 reads "not computed" but `t_summary` still returns a 95% interval. If that interval lies entirely outside 0.4 to 1.2, P1 is scored "falsified".
   - *Fix:* add `t1["reading"] != "not computed"` to the interval clause.

2. **MINOR, cosmetic — the report's status line is misleading after an infrastructure stop.**
   - *Where:* `scripts/research/DR3_analysis.py`, lines 674–678.
   - *How it would show:* Because `main_ended` is reset to False for those reasons, a later `--final` run reports "main job record absent", although `MAIN_END` exists and gives the reason.
   - *Fix:* print the record whenever the file exists.

3. **MINOR, carried over — in the two-stage branch, a seed whose start crashed is still retried before later assigned seeds.**
   - *How it would show:* On resubmission such a seed is neither assigned nor marked not assigned, so the loop reaches it first. This conflicts only with the wording "assigned seeds are completed before new ones".
   - It cannot bias anything: selection of starts happens before treatment, and the three-failure stop bounds it. A note in the run record is enough.

Verdict: freeze

**Responses.** Points 1 and 2 fixed as proposed (one-line changes, at the freeze commit). Point 3 noted in `DR3_runs.md`.
