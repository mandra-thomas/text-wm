# Response to the independent review of PB-E3A (2026-12-22)

The review ([review_PB_E3A_2026-12-22.md](review_PB_E3A_2026-12-22.md), on e17f4f5) found no blocking defect, 6 major
and 16 minor findings. All 22 are fixed in this commit. The sprint lead decided M1, M2/M4, M3, M5, M6 and the job-time
point of m16; those decisions are followed as given and noted where they differ from the reviewer's proposal. Line
numbers refer to the files as of this commit. Nothing was tagged, frozen, reserved or submitted.

## Major

**M1, primary × paired difference.** The primary carries the claim (lead's decision). A table of primary reading ×
paired-difference reading → claim is in `notes/research/PB_E3A_design.md` §5 "Claim" (line 138), implemented as
`combined_claim` (`scripts/research/pb_e3a_analysis.py` line 270) and written to `metrics.json` and the top of the
report as `claim`. The paired difference only upgrades an H-SP support to "moved with the pair"; it never creates or
changes a support. Where it disagrees (H-SP with "no difference", or H-scaled with "difference as the source posterior
predicts"), the claim stays the primary's and the disagreement is stated; this differs from the reviewer's "no claim"
example, because the lead ruled that the primary carries the claim. The design now says (line 122) that, given TLD's
observed 0.442, $D$ cannot test H-linear (it implies about 0.34) and is reported only for H-SP against H-scaled; the
reading label is now "no difference (as H-scaled predicts)" (`reading_diff`, line 254). The realized-$D$ note (0.178,
93%) is added. Tests: `test_combined_claim_table` (`tests/research/test_pb_e3a.py` line 441), claim assertions in
`test_analysis_readings_of_planted_learners` and `test_analysis_exact_learner_with_seed_noise_reads_hsp_everywhere`
(line 296).

**M2, pinned analysis code.** `B2_analysis.py` must have SHA-256 `32bb4d4c…` (the file at B2's tag 611b4ea), checked in
`load_b2_analysis` (analysis line 80, constant line 59); TLD's `theory_lowdose_analysis.py` must have `6b96b469…`
(TLD's tag), checked at the start of `analyse` (line 455). Both hashes go to `metrics.json` (`code_sha256`). Test:
`test_analysis_refuses_missing_comparators_and_unpinned_code` (line 384), which edits `MASS_MIN` and is refused.

**M3, no reading under a failed gate.** When the gate does not pass, `competent_seeds.reading_if_applied` is `None` and
the report prints numbers only (analysis line 514; report). The field carries `role: "descriptive (sensitivity), not a
test"` in all cases. Design §5 (line 167) and §6. Test: assertions added to
`test_analysis_competence_failure_blocks_readings` (line 325).

**M4, run provenance.** `provenance_problems` (analysis line 157) and `check_study_provenance` (line 386): every finished
main run and the anchor must carry the `--expect-commit` (new, required, full 40-character commit of the freeze tag) with
`pb_e3a_dirty == false`, `config.git_commit` and `run_meta.git_commit` equal to 611b4ea, `run_meta.git_dirty == false`,
its own arm, world and seed, B2's probe hash, and equal data hashes in `train_meta` and `run_meta`; an unfinished folder
started under another commit is refused too. Following the lead, a failure **refuses the analysis** (SystemExit) rather
than marking the run invalid. The comparators are checked for B2's commit and a clean tree (all 72 archived comparators
pass: 611b4ea, clean, H100). Commits found go to `metrics.json` (`provenance`). Design §6 "Run provenance" (line 198).
Test: `test_analysis_refuses_wrong_provenance` (line 368; stray PB-E3A commit, dirty tree, wrong B2 commit, wrong seed).

**M5, anchor.** Job 1 is submitted with `--constraint=gpu-h100` (`pace/research/PB_E3A_submit.sh` line 16). Design §7
(lines 212 and 220): a failed reproduction is reported, is not a gate, and is flagged in the results (`ANCHOR NOT
REPRODUCED` at the top of the report and in `metrics.json`) and logged as a deviation (lead's decision; the reviewer's
"investigate before the analysis" is not adopted). The anchor's excess (overall and lengths 1 to 5) is computed and
compared with TLD's (`anchor_block`, analysis line 409); missing reference files no longer raise. If the anchor ran on
another GPU despite the constraint, that is a flagged deviation, with the tolerances $10^{-3}$ (validation loss) and
0.02 nats (excess) reported. Test: `test_analysis_anchor_reproduced_and_flagged` (line 400).

**M6, precision condition.** Adopted (lead's decision): "supported" requires the 95% half-width to be below half the
distance from the supported prediction to its nearest rival (0.082 for the primary; 0.065 for H-SP and H-linear and
0.080 for H-scaled in secondary 1); otherwise "not determined (imprecise …)". `reading3` (analysis line 231, condition
line 248); design §5 (line 105). Not applied to the paired difference (open point below). Simulated rates with and
without the condition, from `scripts/research/pb_e3a_power.py` (new; output `notes/research/PB_E3A_power.json`), are in
design §5 "Power" (line 170):

With H-SP true, the primary reads "H-SP supported" at SD 0.08 with 12 seeds in 0.95 of simulations without and with
the condition (0.94 → 0.79 at 8 seeds); at SD 0.12, 0.94 → 0.64 (12 seeds). With the truth midway between H-SP and a
rival, each neighbour is falsely "supported" at SD 0.08 (12 seeds) in 0.10 → 0.10, at SD 0.10 in 0.25 → 0.22, at SD
0.12 in 0.35 → 0.23 (reproducing the review's 35%), and at SD 0.16 in 0.32 → 0.09. The condition therefore cuts false
support mainly at large SD and costs power there; at SD 0.10 to 0.12 a midway truth still reads as a neighbour in
about 22% of runs each, which the design now states. Secondary-1 figures are in the design.

Test: `test_reading3_branches_and_precision` (line 417).

## Minor

- **m1.** Design line 103: "contains 0.264 and at least one rival". Test of the all-three case in line 417.
- **m2.** Design §6 (line 188) and §8: the gate "uses no excess or contrast; its result is fixed before any reading";
  the comment in `analyse` says the same.
- **m3.** `gate` (analysis line 348): status "incomplete" when any arm has fewer than 12 of its 24 runs valid; readings
  then read "no reading (incomplete)". Test: `test_gate_incomplete_and_denominator_guard` (line 458).
- **m4.** `check_comparators` (analysis line 370) refuses unless TLD `M10` and B2 `S` and `P` have all 12 seeds with
  `DONE` in each world. Test: line 384 (one B2 run removed).
- **m5.** `scripts/research/pb_e3a_run.py` lines 32–45: `_git` exits on any error, and the commit must be a full
  40-character hash. Test: `test_launcher_refuses_without_git` (line 176).
- **m6.** `pace/research/PB_E3A_runs.sbatch` lines 37–39 (`flock` on `$R/locks/job<N>.lock`); the submit script
  refuses if a job of that name is queued or running (`squeue`). Design line 244.
- **m7.** Submit script: `--submit` submits the three jobs held and prints the IDs, the ledger reservation follows,
  then `--release ID1 ID2 ID3` (checks the IDs are PB-E3A jobs and runs `scontrol release`). The dry run prints
  `mkdir -p $R/logs $R/locks` first. Design §9 (line 251).
- **m8.** The analysis runs on the laptop on the copied-off data; no cluster analysis job (design §9, analysis
  docstring, submit-script header).
- **m9.** The analysis appends a record to `ANALYSED` in the study root it reads (analysis line 633); the sbatch (line
  40) and the submit script refuse while `$R/ANALYSED` exists, and the design (§8, line 238) has `date > $R/ANALYSED`
  written on the cluster before copy-off. `--final` with fewer than 72 runs is refused until a line naming `--final`
  is in `PB_E3A_deviations.md` (`--deviations`, analysis `analyse`). Test: `test_analysis_refuses_incomplete_and_checks_exploration`
  (line 338) and the `ANALYSED` assertion in the exact-learner test.
- **m10.** Design §8 (line 231) and the sbatch comment: B2's trainer resumes only the scoring; a crash in training
  restarts that run's training.
- **m11.** Design §11 (line 283): ratio of means against mean of ratios, bias about $R \cdot \mathrm{CV}^2 \approx +0.01$.
- **m12.** Design §3 (line 70): H-scaled pinned to 0.428; the literal reading (0.442) is tested empirically by secondary 2.
- **m13.** New tests: preflight at 3,000 episodes (line 140; all checks except the 20,000-episode data hashes pass),
  launcher `main` with B2's trainer stubbed (line 150: `--arm M10m` accepted, provenance written before B2's main),
  every `reading3` and `reading_diff` branch (line 417), the secondary-1 reading (line 296), the anchor block (line
  400), the competent-seed path (lines 296, 325), the denominator guard (line 458). The share-of-random-steps test now
  uses 3,000 episodes and tolerance 0.015 (line 71). The analysis tests call `pytest.importorskip("scipy")` (line 273).
- **m14.** Per-run `run_meta.gpu` in `metrics.json` (`gpu`) and counts by GPU type in the report (analysis line 488).
  Job 1 is pinned to an H100 (M5); jobs 2 and 3 are not (queue time), as the reviewer allowed.
- **m15.** Secondary-1 power (with and without the precision condition) is in design §5 "Power" (above).
- **m16.** Preflight given as about 5 CPU-minutes (design §7 line 212, sbatch comment). Job 1: about 5 minutes of
  preflight, 25 runs at ×1.3 (about 103 minutes) and one retry, about 111 minutes, so its limit is raised to 2:15:00 on
  its `sbatch` command line; no seed needs to move. Jobs 2 and 3 stay at 2:00:00 (about 107 minutes). The reservation
  rises to about 5.2 GPU-h (the preflights hold a GPU) and the hard bound to 6.25 GPU-h (design §9, line 260).

## Open points

- The precision condition is applied to "supported" readings of the primary and secondary 1 only, as the lead's rule
  is worded. The paired difference keeps its containment rule; applying the same condition to it (half-gap 0.082) is
  a choice left to the lead before the freeze.
- Tests: all 31 tests of `tests/research/test_pb_e3a.py` pass on the laptop in an existing environment with scipy
  (no package installed): 30 in the full run (26 minutes on a loaded laptop), the remaining one after a fix to the test
  helper (rerun alone). Without scipy the analysis tests now skip instead of erroring.
