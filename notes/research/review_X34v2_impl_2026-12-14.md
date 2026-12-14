# Independent implementation review of X34 v2 (2026-12-14), saved as delivered

Reviewer: a fresh subagent given only file paths and the hard rules (read and run CPU code only, edit nothing, no
sealed readings); it was not given the author's conclusions. The text below the rule is its report. Its wording is
unchanged; some bulleted sub-lists were flattened into paragraphs when it was saved. Responses are in
`X34v2_design.md` §11.2.

---

# Implementation review — X34 v2 (generator, items, analysis, power)

Branch `research/X34-v2-design` at 81e5a88, working tree clean. Read and ran CPU code only; edited nothing in the repository (scratch under `/tmp/claude-0/`). Test suite: `tests/research/` 34 passed in 11 s. No model score was sought, opened or inferred.

**Summary.** One BLOCKING problem (the analysis cannot read the scoring plan the design itself specifies), two MAJOR (a U-only redraw of the partner object Y creates an asymmetry between U and N0; the documented build command does not reproduce the dry build), and minor issues. The generator law, the reference probabilities, the class construction, determinism, the outcome table and the power numbers check out.

---

## I1 — BLOCKING — With I0/I1 scored under the neutral line only (§8), every gate fails and nothing is read
**Where:** `wf/research/x34v2/analysis.py` `_cols` lines 73–75 (drops any item lacking any of aligned/swapped/absent), G-complete line 199, G-gap lines 136–137, 205.
**What is wrong.** Design §8 (and the M13 response in §11) says "I0 and I1 feed only G-gap and get the neutral line only." `_cols` admits an item to its class only if all three yn lines exist, so no I0/I1 item ever enters `cls`; `G_gap_auc` is never computed and `G_gap` is False; G-complete sees (0, 300) for i0/i1 and is also False. T2 and T3 are then "gate failed: descriptive only" for every model, and the account reading is "not determined". The design also contradicts itself: §5 G-complete says "every tail-gap class … all three lines", while §8 scores I0/I1 on one line.
**How established.** `/tmp/claude-0/gcomp.py`: the test file's planted-effect synth with the aligned/swapped rows of I0/I1 dropped. With all arms: gates all True, T2 positive, reading "consistent…". With neutral-only I0/I1: `G_complete=False, G_gap=False`, `complete_items` i0 = i1 = (0, 300), T2 "gate failed", reading "not determined".
**Fix.** Per-class required arms (U, N0: all three; I0, I1: `absent` only); compute G-gap from neutral-only items; define G-complete per class on its required arms and change the §5 wording; add a test with neutral-only I0/I1 rows. (Or score I0/I1 under all lines and redo the §8 cost.)

## I2 — MAJOR — Y is re-drawn for U only, so "Y next to the cell in front" never occurs in U but does in N0
**Where:** `wf/research/x34v2/items.py` lines 297–318 (`for y in y_pool` loop).
**What is wrong.** For U, the builder tries each shown object as Y until the mission readings agree with the construction reading. Any Y adjacent to the front cell fails (the aligned mission reading then gives p = 0), so U keeps only non-adjacent Y's. N0/I0/I1 take the first Y with no such filter. Design §3.3 says "Y is drawn among the objects shown" and §3.4 says an item "is kept only if both agree", i.e. drop the item, not redraw Y. The result is a systematic difference between the two T3 classes in task-line content, which the cue report cannot detect (no feature uses Y's position). The rule uses only what the log shows, so it is not hidden-information leakage, but it is a construction difference between U and N0.
**How established.** `/tmp/claude-0/yadj.py`, reading Y's and the front cell's positions from the text alone (`text_reading`) on a byte-identical rebuild of the dry build. Y adjacent to the front: U matched 0/252, U unmatched 0/48, N0 30/252 (12%), I0 24/300, I1 29/300. The build's `u_reference_readings_disagree_for_this_y` = 24 counts these redraws.
**Fix.** Apply one log-only rule to every class (e.g. Y never adjacent to the front cell), or drop the U item instead of redrawing and report the count; add Y-adjacency to the covariate report and a test that its rate is equal for U and N0.

## I3 — MAJOR — The §9 build command does not reproduce the dry build and cannot fill the full plan
**Where:** `items.py` `main` line 523 (default `--max-worlds 3000`), `build` line 397; `dry_build_report.json` (no `max_worlds` recorded); design §9 step 2 and §8 "Builder time".
**What is wrong.** The dry build visited 4,336 worlds, which is exactly 2 × 2,168 (the stop at twice the worlds needed to fill U, I0, I1). It must have been run with `--max-worlds ≥ 4,336`, but the report does not say so. The documented command `python -m wf.research.x34v2.items OUT --per-class 300 --tag …` uses the 3,000 cap and cuts the N0 search short. For the full plan (600/class), U alone needs about 4,300 worlds to fill, so U cannot fill under the default and Gate B fails.
**How established.** Rebuild with `--max-worlds 5000` reproduced the committed `items_sha256` (501613f1…) and every report field. With the documented default (3,000): N0 222 instead of 252 (78 U items unmatched instead of 48), U–N0 surface cue AUC 0.60.
**Fix.** Record `max_worlds` in the report; make the default cap derive from the stopping rule (no fixed 3,000, bounded by the seed span); state the exact command and cap in §9; update the §8 builder-time numbers for 600/class.

## I4 — MINOR — Choosing the first eligible candidate per world uses information beyond the item's own log (measured negligible)
**Where:** `items.build` lines 410–421.
**What is wrong.** The U item for a world is the first eligible (t, j) in a seeded order, so its selection depends on whether other candidates (including later-t ones, whose eligibility depends on views later in the walk that the item's log does not show) were eligible. The reference is therefore not exactly the probability given the prompt, as claimed in §3.3/§3.4.
**How established.** `/tmp/claude-0/selbias.py`, 9,000 dry-span worlds in three runs, with "front cell holds any object" as the label (expected K·p; about 8 times the events of the X-only calibration). First eligible candidate, as built: 426 observed vs 426.9 expected over 1,462 items (per-run z 0.33, −0.65, 0.23). All eligible candidates: 524 vs 519.4. No bias is detectable at this sensitivity (about 8% relative), which is also a stronger calibration of the reference than the design's z = 0.32 on 300 items.
**Fix.** State this in §3.4; optionally choose candidates by a rule that depends only on the chosen candidate (e.g. a random (t, j) and accept/reject).

## I5 — MINOR — R1 is never computed or reported
**Where:** `analysis.values` / `_cols(items, v, "yn")`.
**What is wrong.** §6.1: "The R1 readout is reported descriptively." R1 rows are parsed into `v["full"]` and never used.
**Fix.** Add an R1 descriptive block, or drop the sentence from §6.1.

## I6 — MINOR — G-gap silently passes without its cue input
**Where:** `analysis.py` line 204, `max(AUC_MIN, (cue_auc_i1_i0 or 0.0) + CUE_GAP)`.
**What is wrong.** A missing builder cue AUC silently lowers the threshold to 0.70. G-balance fails on missing input; G-gap should too.
**Fix.** G-gap False when `cue_auc_i1_i0 is None`.

## I7 — MINOR — `account_reading` defaults T3a to "positive"
**Where:** `analysis.py` line 245.
**What is wrong.** A caller that leaves out `t3a` gets "consistent" without the baseline check that M4 requires.
**Fix.** Default to `ND` and require it.

## I8 — MINOR — The Holm family shrinks to one test when T3 is gated
**Where:** `analysis.py` lines 210–212.
**What is wrong.** If G-unc or G-balance fails, T2 is read with an unadjusted p. §6.1 says Holm is "over T2 and T3", and `power.readings` always uses m = 2.
**Fix.** Fix m = 2 in advance, or state in the design that the family is the eligible tests.

## I9 — MINOR — The Monte Carlo filter is on the probability scale
**Where:** `items.py` line 92 (`REF_SE_MAX = 0.01`), used at line 311.
**What is wrong.** All other tolerances moved to log-odds (M12). At p = 0.03 a standard error of 0.01 is about 0.34 in log-odds, larger than the 0.10 and 0.30 filters. No effect so far: on the dry build the largest log-odds standard error is 0.067 (median 0.041).
**Fix.** A log-odds filter, e.g. se / (p(1 − p)) ≤ 0.05.

## I10 — MINOR — Tests that would pass despite a bug
- `tests/research/test_x34v2_items.py` line 66 tests `lines[:-1] + [I.UNRECORDED]`. `lines[-1]` was already UNRECORDED, so this is the unmodified history, not a planted error.
- The mission readings are never compared with exact enumeration (`y_cell` is always None in `test_x34v2_generator.py`). I checked them (`/tmp/claude-0/mission.py`) and they are correct: construction 0.06770 exact vs 0.06836 sampled (SE 0.00068); aligned mission 0.07194 vs 0.07255; swapped mission 0.06675 vs 0.06740. With Y adjacent to the front, the aligned mission reading is exactly 0, as it should be. This deserves a committed test.
- No analysis test uses neutral-only I0/I1 (it would have caught I1). `test_holm_and_outcome_table_are_exhaustive` does not check that a negative T1 gives "against", nor the specific readings of table rows 9–12, nor the "gate failed" and "not read by v1" labels.
- No test checks that U and N0 are built symmetrically (I2).

## I11 — MINOR — Stale or inexact text
- `generator.py` docstring lines 27–29 say the prompt does not state the number of objects; the notes line now states it.
- `power.py` lines 15 and 63 use `N0_SHARE = 0.91`; the dry build gave 0.84. I re-simulated at 0.84 (1,000 replications): T3 positive for "account, medium" (r = 1) went from 93.2% to 92.3%, for "account, small" from 21.9% to 19.2%. Negligible.
- §7 says T3 is "never positive" under a uniform shift; `power.json` shows 0.1–0.3% positive in four of the twelve cells.

## I12 — MINOR — Build bookkeeping
- The `reasons` counters are bumped by every `candidate` call for every wanted class (e.g. `i0_front_not_floor` increments when U is wanted, and the N0 sweep tries all 24 (t, j) per world). The report's "full rejection reasons" (51,264 `n0_front_not_floor`) are therefore not item counts.
- `n0_quota_met` (line 394) checks each key separately, but the final allocation allows at most one N0 per world across keys, so the loop can stop while the allocation still falls short.
**Fix.** Count reasons for the wanted class only; check the quotas against the allocation itself.

---

## Checked and found correct
- **Generator law vs MiniGrid 3.3.0 source.** `PutNextLocal.gen_mission`; `RoomGrid.place_agent` (placed first, re-drawn while an object is in front); `place_in_room` with `reject_next_to` (Manhattan < 2); `add_distractors(all_unique=True)`; `check_objs_reachable`; `validate_instrs` with `objs_next` (Manhattan adjacency) and whole-level regeneration. The acceptance weight reach × (1 − a/C(n,2)) is correct for a uniform mission pair. The reachability replica (`reachable_all`) matches MiniGrid. Only walls and doors block the view, so in this single open room every room cell in the 7×7 window is visible, which agrees with the text-side window.
- **Reference estimator.** Rao-Blackwellized f = 1{front ∈ slots}/K, the ratio standard error, and the mission-reading weights (aligned reach·1{X not adjacent to Y}; swapped reach·1{Z not adjacent to Y} with X ≠ Z, weight 1/(K(K−1))) all match exact enumeration. The rule-free 1/U is the correct "uniform over unseen floor" probability.
- **Determinism.** A full rebuild (`--tag dry --max-worlds 5000`) reproduced `items_sha256` 501613f1… and every field of `dry_build_report.json`. String and list seeding throughout; no set order affects any draw.
- **All 1,152 dry items.** The text-side class equals the builder class for every item. For every item the three lines' prompts differ only in the task line (`prompts.only_task_line_differs`, both readouts). The notes line lists 8 objects. X and Z never appear in U or N0 logs. No N0 front was stood on. The matched U key multiset equals N0's exactly; 48 U items are unmatched, equal to the reported shortfall.
- **Labels.** The engine label is used only for settled classes (a builder check that never fires) and for the U calibration; it never decides whether a U item is kept.
- **Report numbers.** The §3.5 figures match my rebuild: reference mean 0.075, percentiles 0.039/0.062/0.120, 16% above 0.1, max 0.5, largest Monte Carlo SE 0.0056, z = 0.32, covariates, cue AUCs 0.58/0.72. The p = 0.5 item is real: 2 unseen floor cells, 2 unseen objects.
- **Seed partition.** `check_v2_seeds` keeps evaluation, dry and validation spans disjoint and away from v1's practice partition.
- **Analysis.** T2, T3 (matched U only, pooled SD), DN0, T3a (weighted least squares with bootstrap multiplicities, divided by the pooled SD) and G-unc (matched U) follow the §6.1 formulas. The world-clustered bootstrap uses the same draws for every quantity. Holm is correct. `account_reading` follows the §6.3 row order exactly, including T1 and DN0 negative giving "against" and T3a gating "consistent". `summary` applies the intersection-union rule. Readings are scale-free (×5 invariance).
- **Power.** Formulas and true values are right; t(3) noise is scaled correctly. Every §7 figure matches `power.json`: 94% (100%), 44% (69%), 20% (39%), 87%, 93%/100% reversal, 7% (60%), bootstrap agreement 94.5–100% (T2) and 97.5–100% (T3). The §8 pass counts and GPU-hour arithmetic are consistent with 0.31 s per pass.
