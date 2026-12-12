# Confirming review of W8d (commit b433846, branch research/W8d)

## Verdict

W8d can be frozen once one text-and-table error is corrected (N1). A second item (N2) must be done before the approval request goes to the owner, though it does not block the freeze tag.

The revision really does address M1. The title and section 1 now say plainly that the owner's literal question cannot be answered in this planner configuration. They also give the most probable reading ("no difference") and what that reading would and would not add. The null cells in section 7 are reworded to match, and the decision to run is left to the owner. Every other earlier finding is either fixed in the code and scripts or answered with a stated reason.

The code is correct where I checked it:
- **Tests:** all 20 W8d tests pass in 18 s.
- **Frozen modules:** the SHA-256 values in the test match the files at `research-W8c-design-frozen-2026-12-12-r1`.
- **Probe table:** the per-kind table in section 5 reproduces exactly from the archived B2 and B7Bt scores.
- **Precision table:** the section 8 table reproduces exactly from the code embedded in `W8d_power.py`.
- **Training loop:** I simulated the time guard, the retry rule and `break 2` under `set -euo pipefail`. They behave as the design says, and the training gate always runs.

The main new problem is a wrong statement about how Holm's correction treats S3. The analysis code applies Holm correctly; only the design's description and its precision table are wrong.

## Earlier findings

| Finding | Status | Note |
|---|---|---|
| M1 (fatal as framed): design cannot answer the owner's question | answered | Retitled and re-scoped. The literal question is stated as unanswerable, the expected "no difference" is stated, nulls are reworded, and the owner decides. The response says this is "stated … in the proposal summary", but that file does not exist (N2). Two small residues: N10 and N11. |
| M2: primary family rests only on the 0.5-threshold planner | answered | The primary stays on the threshold planner, by deliberate choice. Value of information is now run for P only on 160 episodes (V3 is a named secondary), and realised-success S3 and the regret contrast R3 are added. The justification is again said to be "in the summary" (N2). |
| M3: pooled probe table | fixed | Per-kind table added; I recomputed it from the archive and it matches. The probe layer is computed per kind, and settled takes are split into retry and locked. |
| M4: smaller line cost from a worse planner without the line | fixed | The regret condition (95% interval) is in section 6 and the code, mirrored for negative S3, and tested. Section 7's wording is stronger than the code's (N4). |
| M5: "negligible" missing from the S3 table | fixed | Rows for positive-negligible and the negatives added; sign disagreement under a null stated. |
| M6: variance below the sampling floor | fixed, but see N1 | Floor and spreads of 0.7 to 1.4 added; the table reproduces. However, the "judged at α/2" premise it adopted from the review is wrong. |
| M7: failure paths in the job chain | fixed / answered | (1) Time guard at 112 min; I simulated it and it works. (2) Prepare limit raised to 2 h. (3) No pre-freeze 7B smoke, because the cap is 0; planner restricted to H200 instead. (4) Smoke tied to seed 3 because W8c's frozen gate hard-codes `SMOKE = (("P",3),("PR",3))`. |
| M8: test of U against G is weak | fixed | First-action take share (paired) and the empty-look stratum are named secondaries; stratum regeneration is tested. See N13. |
| M9: S2 | fixed | `FAMILY = ("S1","S3")`; S2 is secondary and unadjusted; the comparator-competence asymmetry is in section 4. |
| M10: incomplete confounds | fixed | Section 4 lists them all, with the "never scale" wording. |
| M11: overreach against option (a) | fixed | The bullet is now conditional and labelled weaker. |
| M12: preservation and provenance | mostly fixed | Provenance manifest covers every run file except DONE; the base-id quirk is recorded; true bases go into `metrics.json`. The archive copy is still a manual step for the coordinator (N9). |
| M13: value-of-information units likely cut | fixed | Arithmetic checked (111 to 140 min). At a factor of 4 the last value-of-information unit starts at about 129 min, before the 145-min stop. |
| M14: reuse of W8c's 1B units | fixed | The frozen-hash test is correct. That units exist at 5acfd27 is claimed from metadata; I could not verify it without ssh. |
| M15: controls and wording | fixed | PR is the negative control, the calibrated 1B − 7B contrast is added, "design simulation" wording used, per-seed ratios reported. |
| I1: training timeout loses the gate | fixed | Guard on runs and retries; the gate cannot fail the job. Only `du -sh` could still exit non-zero, and only if no run folder exists. |
| I2: `break` leaves only the inner loop | fixed | `break 2`; verified by simulation. |
| I3: scoring check across GPU types | fixed | Planner job constrained to `gpu-h200`. |
| I4: base metadata; revision check | fixed | (a) recorded in the design; (b) revision check added to the GPU script. |
| I5: condition seed sets | fixed | `on(…, k)` restricts every condition to its test's seeds; tested. |
| I6: layers and probe layer | fixed | Layers use `keep1`/`keep7`; probe layer reads finished runs only and reports wrong crossings. |
| I7: no resume path | fixed (caveat N7) | `RESUME=1` and `MODE=traingate` added. |
| I8: stop margin | fixed | `STOP_MIN=145`. |
| I9: pre-submission checks | fixed | Both tags, the B7Bt learning rate (archived `gate.json` stores the string `'1e-4'`, so the check passes) and W8c's units are checked. The W8c check looks at only one DONE file (`P/seed3/w8`). |
| I10: pipe and prepare failure | fixed | `grep … >/dev/null`; fail-closed prepare path stated. |

## New findings

**N1 (MUST-FIX, design text and table only): S3 is judged at α = 0.05, not α/2, whenever S1 is rejected first.**

Section 6 says "S1 will usually have the smaller p, so S3 is usually judged at α/2". Section 8's table, the M6 response and the comment in `W8d_power.py` repeat this. Holm's step-down works the other way:
- the smallest p is compared with α/2;
- if that test is rejected, the next p is compared with α.

`wf/research/w8/analysis.py::holm` gives `holm([1e-5, 0.04]) = [2e-5, 0.04]`, so S3's Holm p equals its raw p when S1 is significant. S1 is predicted at about +5 points and "detected with near certainty", so in practice S3 is judged at 0.05.

This error came from the methodological review (M6) and was adopted. The analysis code is correct; the operating characteristics are mis-stated. I reran the embedded simulation at α = 0.05 (six seeds, 20,000 replications):

| Seed-level spread | True effect 0 | True effect 1 | True effect 2 | True effect 3 | Smallest effect detected 80% of the time |
|---|---|---|---|---|---|
| 0.7 | 0.05, 0.95, 0.00 | 0.80, 0.20, 0.01 | 1.00, 0, 0 | 1.00, 0, 0 | 1.05 |
| 1.0 | 0.05, 0.94, 0.01 | 0.50, 0.38, 0.11 | 0.97, 0.01, 0.02 | 1.00, 0, 0 | 1.45 |
| 1.4 | 0.05, 0.79, 0.17 | 0.30, 0.36, 0.34 | 0.80, 0.02, 0.18 | 0.98, 0, 0.02 | 2.05 |

Each cell gives the chances of the readings "difference", "no difference" and "not determined".

Fix: tabulate this case as the expected one, with α/2 as the case where S1 is not rejected. Then correct the section 8 bullets accordingly:
- a reduction of 2 points or more is detected with probability 0.80 to 1.00 (not 0.64 to 1.00);
- a true null reads "difference" about 5% of the time (not 2 to 3%).

**N2 (MUST-FIX before the approval request): the proposal summary does not exist.**

The responses to M1 ("stated here and in the proposal summary") and M2 ("stated as a deliberate choice in the summary") both rely on it. The coordinator's rules (Addendum 5) require `notes/research/W8d_proposal_summary.md`, and it is the only thing the owner sees. It is absent from the worktree and from git history. It must carry, in plain words:
- the owner's literal question is unanswerable in this configuration;
- the expected reading is "no difference", with what that adds and what it does not;
- the primary family deliberately relies on the threshold planner;
- a true null reads "not determined" up to about 17% of the time;
- reductions of 1 to 2 points cannot be resolved;
- the cost of 4.92 GPU-hours.

**N3 (minor, reading wording): absence of equivalence is read as a difference.**

`analysis.py:279-280` now appends "; the two sizes' planners also differ without the line" to every S3 reading, including "no difference" and "not determined", whenever the 90% interval of the size gap without the line is not inside ±2. That only means the gap was not shown to be small, not that it was shown to differ. Use "the sizes are not shown to match without the line". The same applies to S1/S2's inherited "P and PR also differ without the line".

**N4 (minor, design and code disagree): section 7 states a cause the code only hedges.**

The section 7 row "Positive (not negligible) | not positive" says "The line cost is smaller at 7B *because* the 7B planner without the line is worse". The code (lines 274-278) says "*may be* smaller … not shown lower". An R3 interval that merely includes 0 does not establish that cause. Align the design to the code. The mirror row for negative S3 has the same problem.

**N5 (minor, precision of a secondary): V3's assumed spread ignores that it is a difference of two models.**

Section 8 gives V3 a seed-level spread of 2.3 to 3.1 points, which is one model's sampling error at 160 episodes. V3 subtracts the 7B line cost from the 1B one, so by the reasoning the design already uses for S3 its sampling floor alone is

$$2.3\sqrt{2(1-\rho)},$$

which is 2.3 to 3.25 points before any variation between training runs. The smallest detectable effect is then roughly 4.5 to 5.5 points rather than 3.4 to 4.5. Restate it.

**N6 (minor, reproducibility): the revised scripts do not run.**

`W8d_power.py` and `W8d_probe_prelim.py` hold the new computations as unexecuted strings (`REVISED`, `PER_KIND`), so running either script does not print the tables that sections 5 and 8 cite. I had to `exec` the strings to reproduce them (both match). Make them executable, for example behind a flag.

**N7 (minor, budget wording): a resume after a re-tag reruns every planner unit.**

Section 10 says that with `RESUME=1` "finished runs and units [are] skipped". W8c's runner skips a unit only if its DONE matches the current commit and episode count, and the analysis's `unit_ok` drops units from another commit. A resume after a deviation re-tag, the usual reason to resume, therefore reruns every planner unit, up to the full 2.75 h, and the smoke. Say so: "skipped only at the same commit".

**N8 (minor): the report's precondition label is wrong.**

`report()` prints "Precondition of S2 and S3" but shows only `replication_1B` on S3's seeds. Section 6 defines the precondition for S3 only, yet the code also applies it to S2 (`rep1_s2`). Either define it for S2 in the design and print both, or drop it from S2.

**N9 (minor, carried from M12): the archive copy has no owner or job.**

Copying the adapters to the archive is still "the coordinator's tooling … should be made as soon as the training gate has passed". With the owner away and the pipeline unattended, name who does it and by when. For example, the coordinator could pull `adapter_sha256.txt`, `provenance_sha256.txt`, `train_gate.json` and the run folders the same day training ends and verify them with `sha256sum -c`. The adapters are the only copy.

**N10 (minor, M1 residue): the settled-route milestone is called "costed" but has no cost.**

Section 11 calls the settled-route configuration "a costed milestone" but gives no GPU-hours or calendar estimate. M1 asked for one. Give a rough figure or drop the word "costed".

**N11 (minor, wording):**
- Section 1, point (ii): "the 7B models' better reading of evidence does not protect this planner" should read "does not protect it by 2 points or more". The design itself says a reduction of 1 to 2 points cannot be resolved.
- Section 7, positive row: "It says nothing about the settled-retry reduction" is too strong if retry takes also fall. The settled-route-by-kind secondary would then speak to it. Say "read with the settled-route secondary".

**N12 (nit): planned-absent units are reported as unused.**

The report's "Units not used" will list 12 "not run" lines for 7B PR value-of-information units that were never planned (`collect` loops over every W8c unit for both arms). Skip PR's value-of-information units at 7B, or label them "not planned".

**N13 (nit, informational): the empty-look stratum is large.**

The "prefix with a look that found nothing" stratum covers 61% (seed 3) and 65% (seed 4) of episodes. A broader stratum, "a look that did not report the goal", covers 64% and 67%, so the two are nearly the same. As a contrast it is weak, though it does no harm. Worth one sentence in the design so a null there is not over-read.

## What I did

- Read the design at b433846, both earlier reviews, the full diff, the reused W8c runner, gate and analysis functions, and the owner's remit.
- Ran the W8d tests (20 passed, 18 s).
- Checked the frozen-module hashes against the W8c tag.
- Recomputed the section 5 probe table from the archived B2 and B7Bt `scores_final.jsonl` files. It matches; this used probe scores only, not W8c outcomes.
- Reran the precision simulation at α/2 (it matches the design) and at α (the table above).
- Simulated the training loop's guard and `break 2` logic in bash.
- Checked that the archived B7Bt `calib/gate.json` stores `lr` as the string `'1e-4'`.

I read no W8c planner outcome, used no ssh and submitted nothing. My scratch scripts are in `/private/tmp/claude-501/s/713173697456/scratchpad/w8d_confirm/`.
