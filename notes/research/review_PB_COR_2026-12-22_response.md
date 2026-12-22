# Response to the independent review of PB-COR (2026-12-22)

Response to `review_PB_COR_2026-12-22.md` (written against 50f375b). The fixes are in commits 6c20f93 and 8a30afa and the commit
that adds this file, all on `research/PB-COR`. Line numbers refer to the commit that adds this file. The decision and reason for each
finding were fixed in the fix handoff before any code was edited. The sprint lead confirmed three of the choices: P4's total-regret
part is tested as strictly lower with margin zero; P3's contrast uses the items registered by the condition's own model; and the
derived planted scenario gets a settled residual on ordinary training, plus a new no-residual scenario in which P3 must not pass.
No freeze tag was made, and no calibration or main run was submitted.

## Blocking

**B1, runner not importable.** Both sbatch files now call `$PY -m wf.research.pbcor.run` from the checkout root
(`pace/research/PB_COR_calib.sbatch` line 33, `pace/research/PB_COR_main.sbatch`
line 36). `check_package` in `wf/research/pbcor/run.py` (line
327) refuses to start unless the imported `wf.research.pbcor.data` lies under the checkout
whose commit is recorded. Both sbatch files take the overrides `PBCOR_RUN`, `PBCOR_PLAN` and `PBCOR_LIMIT_S`, so the smoke is the
calibration file itself with a tiny run list (`pace/research/PB_COR_runlist_smoke.json`: 2 seeds, exact weights and ordinary
training, 20 steps, both worlds). **Smoke through the real sbatch path:** the rerun (Slurm 7874863, commit 8a30afa, exec checkout `$ROOT/exec/smoke-8a30afa`, output `$ROOT/smoke/calib-8a30afa`, log `$ROOT/logs/PB-COR-smoke_7874863.out`) was still queued on ice-cpu when this file was committed, so its outcome is not recorded here. It passes only if the runner, the calibration summary and the gate all return 0 and the gate prints a lead. The first smoke (Slurm 7874209, commit 6c20f93)
found a real defect, which is fixed: the disk check, now run every 60 s (m7), walked the run folder while a worker renamed a unit's
`.tmp` folder, and `rglob` raised `FileNotFoundError`, which killed the scheduler. `disk_mb` (run.py line
314) now skips entries that vanish during the walk; there is a test for it.

## Major

**M1, Holm and non-assessable primaries.** `decide()` in `scripts/research/PB_COR_analysis.py` decides whether each primary is
assessable first (enough seeds, platform gate, clean-data gate for P1 and P2, P3 testable). It then runs Holm on p = raw if the primary
is assessable, else p = 1, and keeps the raw value as `p_one_sided_raw` (line 408).
Test: `test_holm_enters_non_assessable_primaries_with_p_one`.

**M2, readable-seed rule.** The 75% `REG_SHARE` rule is removed. A P3 unit is testable only if at least `MIN_SEEDS` (24) seeds are
readable (line 368). P3 is "not testable" unless both soft-target units
meet that rule. The readable count is reported per unit and in the report. Test: `test_p3_readable_seed_rule_and_contrast`.

**M3, size part.** It is now the paired linear contrast $h_s = \tfrac12\beta_{\mathrm{ML},s} - |\beta_{\mathrm{arm},s}|$, tested one-sided as an
ordinary part. Code: `size_h` (line 267), and `arm_parts` (line
291), so it enters the arm's largest p, the Bonferroni factor and Holm, in
both worlds. The same part is used in `classify` and in the clean-data gate (line 350).
`halved()` and `HALF_LOW` are removed. The absolute value stops an overcorrection beyond half from counting as halving, and the note now
says that the guard within the margin is the legitimate-share part (section 9). Per-seed share removed and $h_s$ for every condition are
stored in `size_per_seed` in `metrics.json`. Planted boundary scenarios remove 0.45 and 0.40 of the inappropriate share while staying
selective in direction (`boundary45`, `boundary40` in `scripts/research/PB_COR_planted.py`, line
57). In PB-COR-dev3 they support P1 and P2 in 0 of 100 replicates at every seed count and
noise setting. Power at 24 seeds and high noise is unchanged (P1 0.97 and 0.98, P2 0.90 and 0.85), so the stronger wording "at least
halved" is kept. Test: `test_size_part_is_a_tested_part`. Note: section 9, "The size part", and section 12 point 1.

**M4, P4 total regret.** P4 is now an intersection-union test over both worlds of two parts: information regret lower, and total regret
lower, the latter tested as strictly lower with margin zero (lines 386
to 387). The deferred part is reported in `diff_points`. Test:
`test_p4_needs_total_regret_too`. Note: section 9, P4.

**M5, P3 contrast with ordinary training.** `registered(p, strata, p_ml)` (line 97)
adds ordinary training's effect on the items the condition's model registers, read on the same probes. Each unit's p is the larger of
the equivalence p and the one-sided contrast p (ordinary minus condition greater than 0), and P3's p is the largest over testable units
(line 370). The reading names its scope; if no exact-weights unit is
testable it reads "soft targets only (reference, not a repair)". In the planted runs, `derived` now gives ordinary training a 0.5-nat
settled residual, and the new `p3null` scenario has none: P3 is supported in 0 of 100 there at 24 and 32 seeds, against 1.00 under
`derived`. Test: `test_p3_readable_seed_rule_and_contrast`. Note: section 9, P3.

**M6, run identity.** `run.py` writes `RUN_IDENTITY.json` on first start and refuses a differing identity or a finished unit of
another commit or plan (`check_identity`, line 340). Every unit's record carries
`plan_sha256`. The analysis `load()` refuses mixed commits or plans, a mismatch with the identity file, a checkout HEAD other than the
units' commit, and a (world, seed) whose conditions read different prepared arrays (`check_units`, line
174). The analysis reads the lead from `--calib-file`, re-checks it and records its
SHA-256 (`read_calibration`, line 216). `--lead` is gone from the command line.
`calibration()` requires every unit of the plan and writes the commit, the plan hash and completeness (line
488). The new `scripts/research/PB_COR_gate.py` requires commit equal to HEAD,
plan hash equal to the committed calibration list, completeness and a valid lead. The main sbatch uses it (line
32), and the calibration sbatch runs it on its own output (line
40), so the smoke exercises the main job's reader. Tests:
`test_run_identity_refusal`, `test_load_refuses_mixed_runs_and_checks_calibration`, `test_calibration_requires_every_unit`.

**M7, TG disclosure and prior work.** The note's opening disclosure now says that TG's result was known before this revision. The
record shows that the matched-shrink selectivity contrast entered on 2026-12-22 (code 542fa61, note 736bef6), after TG's result of
2026-12-15, and that TG's post hoc finding is its likely motivation. The size part, the lead rule and these fixes were also written
knowing TG's result. Whether the settled-outcome test, which is in the first committed note (c263fc3, 2026-12-16), predates TG's result
cannot be established. Section 1 now gives one prior-work list with titles, each identifier checked on its abstract page: Gasse et al.
2021 (2106.14421), Chen et al. 2022 (2206.04890), Douglas et al. 2024 (2402.05829). It also says that tagged mixing is essentially
Gasse et al.'s setting, so P2 through tagged mixing would be a replication. Section 12 point 9 was rewritten to match.

**M8, planted planner sensitivity.** There are four planner-noise levels (`PLAN_NOISE`, planted line
64). The deferred part was added to the pool, and the between-seed SD of the ordinary
model's total regret is reported per summary cell. Result (dev3, 24 seeds, high probe noise): P4 power is 1.00 at every level, with SD
0.10 to 0.51 points against expected differences of 3.5 and 7 points. P4 stays saturated, and the note says plainly that P4's power with
trained models is not estimated and is only a sensitivity range. The calibration's neutral-line planner value was computed and dropped,
so the noise is not calibrated. 24 seeds was chosen on P1 to P3. The "logit noise gave the same rates" sentence is deleted. Also
disclosed: the lead's planner tree is its perfect learner's (optimistic), and probe noise is independent across the conditions of a seed.
One finding of this fix: in the code the log-scale and logit-scale 0.5 levels have the same form (`tree_noise` applies one standard
deviation to both), so they differ only in their draws. Note: section 4 and section 12 point 8.

## Minor

- **m1.** The false-reading rates from the dev3 confusion are stated beside the rule (section 4, "False readings"). "Partial" readings
  now list in brackets the parts that also hold at 0.05 divided by the number of parts (`classify`, line
  322).
- **m2.** The predictions now say the redrawn line reads "loss of competence" and the penalty "loss of competence" or "blanket"
  (section 9, Predictions).
- **m3.** The note says that a positive contrast alone is not selectivity, and gives 0.342 for the best single factor against 0.399
  (section 9, selectivity statistic). The secondary per-kind matched shrink `sel_contrast_kind` (`sel_kind`, line
  127) is reported under `secondary`.
- **m4.** The uninformative-world reading is renamed "reduced and more accurate (selectivity not assessable in this world)"
  (`LR1_CORRECTED`, line 295, and planted `CATS`). The report prints a sentence
  above the uninformative-world table, and section 9 says that the selectivity verdict is the informative-world reading alone.
- **m5.** The IPWT covariate-shift sentence is added (section 3).
- **m6.** P4 reports the lead's per-condition competence and qualifies the reading if the lead is not competent (line
  416). The low-noise gap of the incompetent scenario is disclosed (section 4).
- **m7.** The disk check runs every 60 s (run.py line 393), and is robust to folders renamed during
  the walk (see B1).
- **m8.** Each arm unit records content SHA-256 hashes of `data.npz`, `transcript.npy` and `hidden.npy`, computed from array bytes by key
  (`content_sha256`, run.py line 147). The analysis refuses a (world, seed) whose conditions
  disagree (`check_units`).
- **m9.** The main sbatch starts no new unit in the last 30 minutes (line 35).
- **m10.** `pace/research/PB_COR_job.sh` is deleted; nothing referenced it.
- **m11.** The two status paragraphs are replaced by the single statement asked for (note, top).
- **m12.** The gate includes the size part, and the note says that the gate is conditionally dependent on the primaries (section 8).
- **m13.** The 555 files of the first calibration were hashed without being read and made read-only on ICE. The manifest is tracked
  as `notes/research/PB_COR_calib1_SHA256SUMS`, and its SHA-256 is given in section 8.
- **m14.** Nothing to fix.

## Not fixed or open

- P4's power with trained models remains unestimated (saturated in the planted runs at every planner-noise level).
- In the incompetent scenario at high noise, P1 (0.71 to 0.76) and P2 (0.70 to 0.76) fall below 0.8 at 24 seeds.
- P2's power at 24 seeds and high noise varies between scenarios that share the deployable learners (0.70 to 0.90), by more than
  binomial error. This is unexplained.
- The log-scale and logit-scale 0.5 planner levels have the same form.
- The tiny run of the planted script needs `--npool` of at least 48 (the smoke replicate uses 48 roots).
