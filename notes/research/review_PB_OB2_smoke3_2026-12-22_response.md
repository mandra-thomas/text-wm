# Response to the review of PB-OB2 smoke 3 (2026-12-22)

**Object.** `notes/research/review_PB_OB2_smoke3_2026-12-22.md` (at 89e2f83). Every finding is fixed as below, with
the sprint lead's decisions (which include the owner's requirements). Line numbers refer to commit 692cc84. The M4 entry, and the code from `fit_epochs` on, changed in the next
commit, so that entry names functions and sections instead. Files: design note `notes/research/PB_OB2_smoke3_design.md` (D), `wf/research/ob2/smoke3.py` (S),
`tests/research/test_ob2_smoke3.py` (T), `pace/research/PB_OB2_smoke3.sbatch` (B). Nothing has been tagged or
submitted, and no data of this smoke exist.

## Blocking

**B1 (6b measures which source wins, not competence).**

- 6a's pairs are now also matched on the number of never-shown cells: S 168 (`n_never`) and S 173 (`match_key`); D 137.
- The matched pool is 150,000 episodes (S 71; D 3, "Items"). At the archived rate of 190 count-matched pairs per
  60,000 episodes, that gives about 475 pairs, of which 400 are scored.
- 6b is descriptive in both directions and never fails a run: S 235. Reported are the shift of the u items when the line
  calls the front "shown empty", the shift of the n0 items when it calls it "never shown", and $R$. $R \ge 0.75$ only
  words the stated-only GO reading (S 691 `apply_rule`; D 286).
- The note says that the swap contradicts the views on every item, and why that makes 6b uninterpretable as a gate: a
  sound reader that combines the two sources, or that reads the views alone, would fail it (D 169).
- The count learner is on the must-fail list (S 446). The reconciler is on the must-pass list (S 418, S 442) and passes
  all six checks with $R = 0.50$.
- Check 6 is now the same criterion in both formats, 6a plus 6c (S 206 `gate6`). The inherited gate is changed to match
  (D 359).

**Alternative not taken.** The review's minimum alternative, keeping 6b as a gate with a threshold below 0.5, was not
taken.

## Major

**M1 (zero-step logs never position-checked).**

- New check 6c requires a gap of at least 1.5 nats within each recorded-step count (0, 1, 2): S 224; D 157. The rule,
  fixed now:
  - a step count with at least 50 scored pairs uses the matched gap on those pairs;
  - otherwise, which is always the case at zero steps, it uses check 4's gap on the practice items with that step
    count. At least 20 u and 20 n0 items are required, or `check` stops (S 582; D 94).
- The zero-step positional learner is on the must-fail list (S 432, S 446), and it fails 6c (section 6 of D).
- The pre-specified breakdowns are reported whatever the outcome: S 294 `breakdowns`; D 192. They cover steps, tail
  length, last tail action, number of never-shown objects, distance to the front cell, p tercile, and seed (one run per
  seed). Check 4's breakdowns carry bootstrap intervals over logs, 6a's over pairs.
- "Anything positional gives exactly 0" now applies only to what lies after the recorded views (D 148).

**M2 (a not-assessable format selected a format or DROPped).**

- Three-status format rule: S 670 `format_status`. The decision is accepted only if it is the same whichever way an
  undetermined format would have come out, otherwise "not assessable" with one infrastructure resubmission: S 680
  `rung_decision`; D 254.
- The review's three cases are tested: T 216.
- An enumerating test covers all $7^4 = 2401$ combinations of run status at rung 1, and the same again at rung 2 after
  a clean rung-1 failure: T 193. It checks the rule against an independent oracle that fills the not-assessable runs
  both ways. It passes.

**M3 ("crashed twice" unreachable).**

- The crash count is the folders set aside plus the unfinished folder itself, the same count in `train` and `summary`
  (S 810 `crash_count`, used at S 860 and S 878).
- A test with real folders goes from crashed once to crashed twice, and checks the reading: T 247.
- The job now runs `summary` also after a failed `train` (B 41 to 44). Section 8 says that after a killed job the
  summary is run by hand from the same tag (D 302).

**M4 (DROP at a recipe the study does not use).** The two-rung ladder is fixed now.

- Rung 1 is D3. Rung 2 is the study's existing recipe R2, exactly as `config.RECIPES` defines it and `train.py` runs
  it: learning rate 1e-3, micro-batch 32, stage 1 of 20,000 transcripts in one pass, then stage 2 of 40,000 further
  transcripts in one pass from stage 1's adapter, with a fresh optimiser and schedule. Rung 2 runs only if no format is
  competent at rung 1 (S `RUNGS`, `run_one`, `cmd_train`; D section 3).
- The one forced difference from the study's R2 is that stage 2's transcripts are neutral, because the smoke is
  contrast-blind.
- An earlier version of this fix (692cc84) used "60,000 distinct transcripts at 1e-3". The lead's "R1" was a naming
  slip for R2.
- DROP is read only after both rungs fail, and is worded "at these two recipes (D3 and the study's R2)" (S
  `apply_rule`; D section 7).
- Each rung is costed (D section 9): rung 2's upper bound is 94 min, and both rungs together 187 min.
- The time limit is `--time=04:05:00`, 1.31 times the upper bound with both rungs. The reservation is 4.1 GPU-h of the
  cap of 12.0.

## Owner's reporting requirements

- Both thresholds are fixed constants before any run: 1.5 nats (S 75, `MATCHED_GAP_MIN`, with OB2_T's gap) and the
  descriptive 0.75 (S 79). They are stated in D 137.
- Continuous scores are reported beside pass/fail, with 95% bootstrap intervals: S 259 `bootstrap_gate`, called in
  S 787 `gate_from_scores`. Practice statistics resample logs, since the four items of a log are one unit; matched
  statistics resample pairs. The requirement said "over items"; resampling logs is the clustered version of that.
- Decision sensitivity: the rule is applied again with every 1.5-nat threshold moved to 1.25 and to 1.75, and with the
  $R$ cut at 0.65 and 0.85. It is reported in `summary.json` and never used to choose (S 81, S 787, S 913; D 294).
- If both formats pass, the old format is used. The stated reason is that it is the natural representation of partial
  observability, which is the study's object (S 646 `GO_OLD`; D 278).
- If only the stated format passes, the study goes ahead with the narrower conclusion written into the GO text (S 646
  `GO_STATED`; D 286).

## Minor

- **m1 (what 6a's matching covers):** D 148. The matching covers everything after the recorded views. Within the
  record, reconstructing visibility from the poses is an acceptable route.
- **m2 (threshold justification):** D 187 for 1.5 nats; D 169 for 0.75, which is undefined as a derived value and is
  now descriptive only.
- **m3 (vacuous must-fail condition):** kept. The count learner and the zero-step positional learner are added (S 446).
  The note says which of the conditions only test the matching code (D 111).
- **m4 (commit guards):** `git_commit` raises instead of returning "unknown" (S 90). `summary` and `train` compare
  check.json and every finished run with the current checkout (S 860, S 913). Tested at T 247 and T 270.
- **m5 (table notes):** the pair set is stated (all 190 count-matched pairs), and $R$ is reported only when check 4's
  gap is at least 0.5 nats (S 80; D 238).
- **m6 (reason for GO old):** D 278.
- **m7 (CPU work on the GPU node):** accepted and stated with its cost (D 347).

## Reachability with the new matching (archived screen-1 data; tables fitted to 20,000 episodes; development practice set)

The matched pool gives 190 count-matched pairs: 102 with one recorded step, 88 with two. The figures below are the gap
of check 4, the matched gap of 6a, and the gaps within 0, 1 and 2 recorded steps, in nats.

- **Exact line reader, exact view reader, reconciler:** +7.29, +7.29, and +7.29 at every step count. All six checks
  pass. $R$ is 1.00, 0.00 and 0.50 respectively.
- **Shortcut (b), the review's learner:** +0.56, 0.00, and +0.70, 0.00, 0.00. It fails.
- **Count learner:** +0.06, 0.00, and +0.25, 0.00, 0.00. It fails.
- **Zero-step positional learner:** +4.10, +6.89, and **+0.26**, +6.89, +6.89. It passes the five checks and **fails
  6c**, as required. On screen 1's 800 items the zero-step gap is +0.45.

## Not fixed, or open

- **The zero-step condition at rung 2's budget.** With tables fitted to 60,000 episodes, the zero-step positional
  learner's zero-step gap is +1.33 on the practice set and +1.50 on screen 1's items. It still fails, but only just.
  6c's zero-step branch is therefore weak evidence of view reading at rung 2. This is stated in D sections 6, 7 and
  12; the figures are reported in `check.json` and do not gate.

## Response to the confirming review (2026-12-22)

- **N1 (limits of a GO not produced by the code): fixed.** `go_limits` in `wf/research/ob2/smoke3.py`, called by
  `cmd_summary`, writes `limits` into `summary.json` for any GO: every breakdown cell outside the gated step strata,
  in the four end-of-training runs of the GO's rung, whose check-4 gap or 6a matched gap is below 1.5 nats (cells where
  a gap cannot be computed are listed apart). A rung-2 GO has "weaker on zero-step logs (design section 7)" appended
  to its text. The breakdowns are also copied into `continuous`. Tested (`test_go_limits_written_by_the_code`); design
  sections 5 and 7 say so.
- **N2 (wording of the common recipe): fixed.** Design section 3 now lists only what both rungs share; the schedule
  and micro-batch are given per rung (D3: one cosine over all steps, micro-batch 16; R2: per-stage warm-up and cosine,
  micro-batch 32). The memory paragraph of section 9 says the same.
- **N3 (practice reproduction depends on the sbatch): kept as a stated limit.** The sbatch always passes `--dev-sha`
  and stops if the file is missing, so the planned path checks the reproduction. A hand run of `data` without
  `--dev-sha` records `practice_reproduced: null`; such a run is not the planned path and must be disclosed.
- **N4 (bootstrap missing from the time table): fixed.** Section 9 has a row for the bootstrap and breakdowns (about
  10 minutes at most over 28 checkpoints); the upper bound is 197 min, and `--time=04:05:00` is 1.24 times that. The
  reservation (4.1 GPU-h) is unchanged; the sbatch comment is updated.
- **N5 (memory at micro-batch 32 not measured): kept as a stated limit.** An out-of-memory failure gives two crashes
  at rung 2, so rung 2 is not assessable and yields no GO and no DROP; the logged-deviation route of section 9 is the
  remedy. Rung 1's `peak_gb` shows the headroom.

