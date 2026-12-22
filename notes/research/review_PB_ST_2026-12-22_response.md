# Response to the PB-ST review of 2026-12-22

Response to `notes/research/review_PB_ST_2026-12-22.md`, for a confirming review. Branch `research/PB-ST`; commits
f2d1443, c1b1230 (tag `research-PB-ST-calib3-2026-12-22`), cc32840 (tag `research-PB-ST-dev-2026-12-22`) and the commit
that adds this file. Line numbers are those of that commit. Nothing is frozen. Two CPU jobs ran for the revision:
calibration 3 (job 7873905, design 9.1) and the planted rerun (job 7874027, design 8.0 to 8.6); both finished, and their
outputs were copied off and verified (1,210 of 1,210 files identical by SHA-256).

## Blocking

**B1 (the competence gate would most likely fail).** Fixed by a rule-based recipe change written before running.
Design section 9.1 (ladder R1 to R3 and the rule, lines 665 to 706; result, line 708 onward);
`scripts/research/PBST_calib3.py` (run list with `neutral_only` for every run, line 36; readout and decision from line 39);
`pace/research/PBST_calib3.sbatch`. Result: all 8 seeds pass every rung, so R1 (80,000 episodes, 2,000 steps) is used;
the R1 uncoupled runs reach KL 0.011 to 0.020 against the bar of 0.084 (calibration 2: 0.078 and 0.099). The main run
list uses the recipe through `PBST_main.recipe` (`scripts/research/PBST_main.py`, `list OUT N CALIB3.json`). Limit: the
scratch cell's recipe at 80,000 episodes was not calibrated (H4 has its own gate).

## Major

**M1 (registration part of the competence rule not neutral).** Carried and locked registration are reported, not gated:
`scripts/research/PBST_main.py` lines 33 (constants) and 63 (`competence`); design section 7, line 341 (rule) and 344
(revision). Planted check: design 8.6 (line 601): the planted H-twin family now passes in every replicate (earlier rule:
11 of 20 and 0 of 20 replicates met the gate). The gate reads the uncoupled run, not the coupled one (premise correction
in section 7).

**M2 (H2's "not significant" condition).** Equivalence reading with disjoint regions: `wf/research/pbst/analysis.py`
line 124 (`reading_equiv`); design section 6, line 255. Effect on power: design 8.3, line 538 onward.

**M3 (H2 read without checking that the task effect was learned).** Learned-effect gate of 1.0 nat, fixed before data:
`analysis.py` line 28 (`LEARNED_MIN`) and line 189 (`stratum_test`); design section 5, line 151.

**M4 (H-twin side read from 3 seeds; design and code disagreed on the size rule).** One stratum rule for both strata:
`analysis.py` line 173 (`enough`); design section 7, line 331, and the table of section 6.1 (line 279). In the rerun the
exact learner at noise 2 is read as expected in 16 of 20 replicates at 64 seeds (review: 4 of 20).

**M5 (power rests on an uncalibrated noise level).** Not calibrated, by the sprint lead's decision: the only quantity that
would calibrate it (the spread of replay minus uncoupled goal effects) is a between-arm task-line contrast and is not
computed before the freeze. Design 8.0 item 4 (line 398); power is reported at noise 1, 1.5 and 2 (design 8.3, the
paragraph "Power if the noise is higher", line 530). Disclosed as open in design section 12, item 5.

**M6 (H-override cannot separate an override from a misreading; mixed Holm family).** The Holm family is H2, HU, HL:
`analysis.py` line 27 (`PRIMARY`); design section 5, line 125. The H-override label says that the two are not separated:
`analysis.py` line 35 (`OVERRIDE`); design 6.1, line 292.

**M7 (HL's main confound is composition by history length).** Length-stratified HL: `analysis.py` line 346
(`ratio_diff_strat`); planted length learners: `wf/research/pbst/planted.py` line 41 (`LENGTH`); design 5.1 (line 191;
composition named first at line 193; the bias bound at line 204). The bias bound b was set by the pre-written rule from
the rerun: b = 0.15 (named-line learner, noise 2, 0.101 rounded up), so HL stays primary; `analysis.py` line 30
(`HL_BIAS`); design 8.5, line 560.

## Minor

**m1 (run identity checked late).** `wf/research/pbst/batch.py` line 82 (`check_identity`, exit 2 before any work);
`scripts/research/PBST_main.py` line 75 (`load`: probe-file SHA asserted) and line 101 (freeze commit asserted).

**m2 (broken pool reruns in-flight runs).** `batch.py` line 57 (`pool_map`): in-flight runs are logged FAILED, nothing is
resubmitted and nothing more starts in the job; design section 10, stop rule (line 788).

**m3 (planted competence had no generating code).** `scripts/research/PBST_planted_competence.py` (requirement at line
9); output `notes/research/PB_ST_planted/competence_planted.json`, reported in design 8.6 (line 601). The superseded
`competence_planted_seeds32.json` is deleted. The requirement is not met for the two length learners (0.945 and 0.777 of
seed-runs against 0.95), through the retry criterion on their shallow planted registration; reported, nothing changed.

**m4 (gate-failed label not on the test readings).** `PBST_main.py` line 125: every test's reading is prefixed.

**m5 (labels that claim more than the interval shows).** "H-twin (full or graded, not separated)": `analysis.py` line 405;
"registered items: effect reversed": `analysis.py` line 37 (`REVERSED`); design 6.1 table (line 279 onward).

**m6 (time estimate left out episode generation).** Data generation is timed per key (`batch.py` line 50, `make_data`)
and was measured on the cluster in calibration 3. `--time=02:30:00` in `pace/research/PBST.sbatch` line 12, derived in
design section 10 (line 760): measured block of 172 s data, 681 s phase 0, 692 s phase 1; four blocks 103 minutes, x1.3
plus the 15-minute stop margin. The scratch runs' time is extrapolated from the measured stage-2 rate.

**m7 (run record out of date).** `notes/research/PB_ST_runs.md` lines 8 and 9 (end states) and line 26 (calibration 3
readout, competence only).

**m8 (smaller points).**
- Composition named first as HL's main caveat: design 5.1, line 193; 8.5 (line 560) reports the stratified values first.
- Explanation of the abstentions in 8.3 corrected (interval width under the equivalence reading): design line 538.
- Section 6.1 and section 7 agree on the unregistered-stratum rule: **not true at 84939ec** (confirming review N1:
  the 6.1 row still said "fewer than 3 seeds"). Corrected before the freeze: the 6.1 row now reads "fewer than
  max(3, 0.8 n) of the n complete seeds have 40 unregistered items, or the unregistered stratum's learned twin effect
  has its 90% lower bound at or below 1.0 nat", as section 7 and `analysis.enough`/`stratum_test` apply it.
- Stage-1 carried registration close to 2 nats: reported, not gated (M1); calibration 3's stage-1 values 2.02 to 2.94
  nats are in design 9.1.
- Failed runs retried by the continuation job: stated in the stop rule, design line 788.

## Results that the confirming review should weigh (new since the review)

- Seed count 32 by the rule (all six no-override learners 20 of 20 at noise 1). At noise 2 and 32 seeds the no-override
  readings are right in 15 to 45% of replicates and 3 of 120 are a false H-override; none at 48 or 64 seeds (design 8.2,
  8.3).
- b = 0.15 lies exactly at the threshold for moving HL out of the Holm family (design 8.5).
- Open points kept: the noise level is uncalibrated (M5); HU's jackknife p is unchecked for anti-conservatism at a null
  ratio of 0.25; H2 and HU are not read if the learned twin effect is not above 1.0 nat (design section 12, item 5).
