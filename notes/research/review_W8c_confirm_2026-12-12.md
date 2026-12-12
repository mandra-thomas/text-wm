# Confirming review of W8c (2026-12-12)

**Scope.** I reviewed worktree `text-wm-research-W8c`, branch `research/W8c`, HEAD 6965673, against the two earlier reviews of e8c00ca: the methodological review (findings M1 to M21) and the implementation review (findings I1 to I11). I read the revised design note (`notes/research/W8c_design.md`, including the section 12 response tables), the run record draft, and every changed file:

- `wf/research/w8c/core.py`, `lm.py`, `sym.py`, `sim.py`, `gate.py`, `analysis.py`;
- `tests/research/test_w8c.py`;
- `pace/research/W8c_cpu.sbatch`, `W8c_gpu.sbatch`, `W8c_submit_chain.sh`, `W8c_runlist.txt`.

I edited no repository file. Scratch scripts and logs are in `/private/tmp/claude-501/s/713173697456/scratchpad/w8c_confirm/`.

**What I ran locally.** All of it used exact, perfect-learner and planted predictors on fresh episode seeds 91301 to 91304, which belong to no model's episode set. No trained model was involved.

1. **The test file:** 24 passed and 2 skipped (the torch tests), in 69 s.
2. **Exact-model hybrids** (`hyb.py`). The question: does the route decomposition put zero line cost on a model with no distortion? The input was the exact predictor in both roles, through all four hybrids. The run covered the paired configuration in LR9 and in LR1, 400 episodes each, under both planners.
3. **Perfect learner of P's data** (`learner.py`, LR9, 300 episodes). This compares the implemented hybrids with the methodological reviewer's scratch decomposition, and counts model queries to test the claim that hybrids need no extra scoring.
4. **A planted constant shift of +2 nats on every goal take** (`constshift.py`, 300 episodes), standing in for explanation I.
5. **The analysis on an empty run folder,** plain and with one failed DR model planted.

## Verdict in brief

The fatal methodological finding (M1) and the implementation blocker (I1) are both really fixed.

- **The hybrids are implemented as the design describes.** They reproduce the reviewer's decomposition of the perfect learner and give exactly zero line cost for an exact model. Under the value-of-information planner they need no model scoring beyond the model's own lookahead tree.
- **The GPU job now reaches the analysis** whatever the closed loop does.
- **The comparator rule, the attributable condition, O3's companion condition, the per-test margins and Holm** are implemented as written.

The fixes introduced four new should-fix problems and no new fatal or blocker one:

- a crash path in the analysis;
- a wrong explanation label in the threshold planner's decomposition;
- a GPU retry rule that breaks the cap;
- quantities the response table says are reported but never reach the output.

There are also one interpretive gap in the joint outcome table and several minor items.

---

## Status of the earlier findings

### Methodological review

| Finding | Status | Note |
|---|---|---|
| M1 (fatal): planner contrast does not separate level from ranking | CONFIRMED FIXED | See the verification below; new findings N2 and N5 follow from it |
| M2: comparator and attributable rules dropped | CONFIRMED FIXED | O1 and O2 run on 11 seeds (PR seed 8 excluded through `B2_INCOMPETENT`), with an all-12-seeds sensitivity analysis; attributable gap restored for O1 and O2 |
| M3: O3 confounded by noise sensitivity | PARTLY | Companion condition and costs with and without the line are done; the spread of each prompt's error never reaches the output (N4) |
| M4: O2's null confuses planner and configuration | CONFIRMED FIXED | `lm|thr_voi|P-PR` is computed, and section 7 conditions O2's null reading on it |
| M5: layer 2 uses the wrong reference | CONFIRMED FIXED for the role-matched reference | The promised comparison against the aligned reference is computed but never output (N4) |
| M6: DR direction reading fixed by the configuration | CONFIRMED FIXED | Rows reworded; strata by the oracle's first action computed for rm1, rp1 and r0 under every planner |
| M7: D+ prediction rests on the wrong quantity | PARTLY, as declared | Partial-learner table D and bridge predictors added; DR's measured history slope not simulated |
| M8: line cost overclaimed | CONFIRMED FIXED | |
| M9: outcome table incomplete | PARTLY | Joint table added; one cell lacks a condition and the O2-negative row is incomplete (N5) |
| M10: margin borrowed | CONFIRMED FIXED | 2 points for O1 to O3, 1 point for D+ and D− |
| M11: magnitude only exploratory | PARTLY, as declared | Per-seed dose-response slope added as a secondary |
| M12: run order | CONFIRMED FIXED | Interleaved by seed, 5 h limit, diagnostics batched; see N7 and N13 |
| M13: node pin optional | PARTLY | Constraint hard-coded, but the feature's scope was never checked (N12) |
| M14: observation check | CONFIRMED FIXED | Competence judged on looks only |
| M15: thin variance estimates | CONFIRMED FIXED | The sign-flip p-value is in `metrics.json` only (N11) |
| M16 to M21 | CONFIRMED | Stated in the design; DR exposure appears in the report's exposure section (M18) |

### Implementation review

| Finding | Status | Note |
|---|---|---|
| I1 (blocker): stop-time crash | CONFIRMED FIXED | See below; caveat N7 |
| I2: wrong exact reference without the line | CONFIRMED FIXED | `*_pi_role` recorded; tested to give zero error in both roles |
| I3: DR dynamics sensitivity missing | CONFIRMED FIXED | D+, D−, mild arms and asymmetry; `dr_distortion` runs before `secondary` |
| I4: node not pinned | PARTLY | Same as M13 (N12) |
| I5: non-primary failure loses the DR loops | CONFIRMED FIXED | Order is now DR references, loops, analysis, then W6 references and design simulation (guarded), then the analysis again |
| I6: prepare failure cancels the symbolic job | CONFIRMED FIXED | Residue: the `BPATH=$(...)` line in prepare is unguarded, but it is very unlikely to fail |
| I7: per-episode diagnostic calls | CONFIRMED FIXED | One `prefetch` per round |
| I8: analyses race | PARTLY | Per-job folder and atomic per-file replace are done; the set of files is not replaced atomically as a whole, and the last job to finish wins even if its data are older |
| I9: missing units not listed | CONFIRMED FIXED | One wrong label (N8) |
| I10: `git rev-parse` failures | CONFIRMED FIXED | Commit read once by the job script; programs refuse anything else |
| I11.1, I11.3, I11.4, I11.7 | CONFIRMED FIXED | |
| I11.8: sign disagreement order | FIXED | Ordering quirk remains (N9) |
| I11.9: one bad DR model stops the report | FIXED, but the fix introduced a crash (N1) | |
| I11.2, I11.5, I11.6, I11.10 | Not adopted or noted | Acceptable; I11.2 matters more under the new run order (N13) |

### M1 in detail

**The definitions are implemented as written.** `core.Hybrid` has four modes, and all use the exact distribution under the run's own task line. Write $\pi(h,b)$ for the exact success probability of taking the goal from box $b$ at history $h$, and $\hat\ell(h,b)$ for the model's log-odds. The per-history mean excess is

$$\bar e(h) = \operatorname{mean}_{b\ \text{unsettled}} \Bigl[\hat\ell(h,b) - \operatorname{logit}\bigl(\operatorname{clip}(\pi(h,b),\,0.02,\,0.98)\bigr)\Bigr].$$

The level hybrid predicts $\operatorname{logit}\operatorname{clip}(\pi) + \bar e(h)$ on every goal take, and the pattern hybrid predicts $\hat\ell - \bar e(h)$. At a history impossible in the world, the model's prediction stands in. Only the looks-only mode can reach such a history, because it uses the model's look predictions; that case is tested.

**An exact model shows no spurious line cost.** I had worried that the 0.02 floor (which puts settled boxes at 0.02 and certain ones at 0.98) would break the goal-free invariance for the level hybrid. It does not. With the exact predictor as the "model", all four hybrids gave a line cost of exactly 0.00 and changed no decision, under both planners, in LR9 and in LR1 (400 episodes each).

**The reviewer's decomposition is reproduced.** For the perfect learner of P's data, cost against the oracle in points (standard error about 1.2):

| Predictor | Value-of-information planner | Threshold planner |
|---|---|---|
| The learner itself | 7.3 | 6.3 |
| Takes only | 7.1 | 6.3 |
| Looks only | −0.15 | 0.0 |
| Pattern only | 0.0 | 0.0 |
| Level only | 7.2 | 6.3 |

The methodological reviewer's numbers were 7.1 to 7.2, 6.9, 0.5, 0.0 and 6.8. So the share rule would label this learner "history-varying level, through take predictions", which is the design's prediction.

**No extra scoring is confirmed for the value-of-information planner.** The model's query counter stayed at 64,584 through all four hybrids. The threshold planner's hybrids read only histories inside the same cache's lookahead tree; in my run on a cache built from the threshold planner alone, they added 1,236 queries. The only exception is a branch the model itself prunes (probability at most $10^{-12}$). Such a query is scored live, which is harmless because the hybrids run while the model is still loaded (`lm.py`, lines 291 to 298; `sym.py`, lines 255 to 260).

**The approach can discriminate, with one exception.** A constant shift (I) leaves the value-of-information line cost at 0, so the decomposition is not run, which is correct. A settled-only distortion keeps $\bar e \approx 0$, so the pattern hybrid carries it (IIr). The look route shows up in the looks share (IIo). The exception is the threshold planner's labels (N2).

### I1 in detail

- `udir.mkdir` now precedes the stop check, and the marker write is wrapped in `try`.
- A test covers a stop time in the past.
- The `lm` line in `W8c_gpu.sbatch` ends in `|| echo`, so the analysis line always runs after the loop, whatever its exit status.
- The analysis does not run only when the gate fails (`exit 0` by design; the symbolic job then reports) or when Slurm's time limit kills the job. N7 covers the second case.

---

## New findings

### SHOULD-FIX

**N1. The analysis crashes if any retrained DR model's metrics fail.**
- *Where:* `analysis.py`, lines 632 and 633.
- *What goes wrong:* the I11.9 fix stores `{"error": ...}` for a failed model. `M["dr_repro"]` then indexes `d["repro_exact"]` and `d["repro_within_tol"]` on every entry. I reproduced the `KeyError` by planting one error entry: `analyse` crashed.
- *Consequence:* the final analysis of the symbolic job is deliberately unguarded, and the GPU job's analysis would crash the same way, so one malformed score file leaves no report at all.
- *Fix:* use `d.get(...)` there, and report the number of models with errors.

**N2. The threshold planner's decomposition is labelled with explanations it cannot separate.**
- *Where:* `analysis.py`, lines 462 to 467, applied to the `thr_voi` unit at line 628.
- *What goes wrong:* for the threshold planner, the level hybrid carries any level shift, constant or history-varying. With a planted constant +2-nat shift (explanation I), the threshold planner's line cost was 8.4 points. The takes and level hybrids carried all of it and the pattern hybrid none, so the report would read "history-varying level (explanation IIh)" for a constant shift.
- *Fix:* for `thr_voi`, use the labels "per-history level (constant or varying; this planner cannot tell them apart)" and "within-history pattern", and keep IIh and IIr for the value-of-information planner. A stronger, optional fix, which costs CPU only on cached scores: add a fifth hybrid, the exact log-odds plus the model's mean excess over all histories of the episode set. That would separate I from IIh within the decomposition itself rather than only through the O3 signature.

**N3. The GPU retry rule does not fit the cap.**
- *Where:* design section 10, "Retries: one ... with identical code".
- *What goes wrong:* 5.34 of the 6 GPU-hours are already reserved. The shared brief requires the worst case to fit the cap through job count and `-t`, but one automatic retry of the 5-hour GPU job would make the worst case 10.34.
- *Fix:* state that a GPU retry is limited to the remaining cap (at most 0.66 h, so `-t 0:39`, resuming finished units), or that the GPU job is not retried automatically. CPU retries are unaffected.

**N4. Two quantities promised in section 12 never reach the output.**
- *Where:* `unit_summary` (`analysis.py`, lines 99 and 142) computes them; `layers()` and `metrics.json` drop them.
- *What is missing:*
  - `pred_error_without_vs_aligned` (the M5 response: "the aligned reference reported beside them");
  - `open_logodds_error_sd` (the M3 response: "the spread of each prompt's log-odds error ... reported").
- *Fix:* add both, with and without the line, to `layers()` and to the report's layer table.

**N5. One joint O2 × O3 cell is not specific to explanation I.**
- *Where:* design section 7, the cell "O2 no difference / O3 positive", read as I.
- *What goes wrong:* this cell is also produced when P and PR both pay under the new planner (action selection, explanation III, with P paying more under the threshold planner). Section 6 already states the right signature for I: a value-of-information line cost for P that is not a difference.
- *Fix:* write that condition into the cell, using the secondary `lm|P|voi|line_cost` (preferably requiring "no difference"). Otherwise the cell should read "compatible with I or III". Also replace the "—" cells of the "O2 negative" row with "reported as found".

### MINOR

**N6. A hybrid failure discards the primary unit.**
- *Where:* `lm.py`, lines 291 to 298; `sym.py`, lines 255 to 260.
- *What goes wrong:* the hybrid replays share the unit's `try`, so any exception there prevents `DONE` and drops that seed's O2 and O3 (or D+ and D−) data, although the raw files are already written. I found no path that raises, but the coupling is unnecessary.
- *Fix:* wrap the hybrid loop in its own `try`, write `HYBRID_ERROR.json`, and list it in the report.

**N7. The stop-time reserve is smaller than stated.**
- *Where:* design section 10; `STOP_MIN=275` with a 5-hour limit.
- *What goes wrong:* the stop check applies only before a unit starts. A P paired-configuration unit with hybrids (about 8.5 to 9 minutes by section 10's numbers) that starts at 274 minutes leaves about 16 minutes for the analysis, not 25. The full analysis (about 10,000 compressed files plus 150 DR metric computations) has not been timed. This matters only if the symbolic job finishes first.
- *Fix:* time the analysis on the dry-run outputs and set `STOP_MIN` to 265, or skip a unit whose expected duration would overrun the stop time.

**N8. Models never started are listed under the wrong reason.**
- *Where:* `analysis.py`, lines 164 to 168.
- *What goes wrong:* an OLMo model never started because of the stop time has no `check.json`, so it is listed as "scoring check missing" instead of "not run (stop time)".
- *Fix:* look at the unit folders' `NOT_RUN.json` first.

**N9. O1's reading is assembled by string surgery.**
- *Where:* `analysis.py`, lines 353 to 364.
- *What goes wrong:* the "not interpretable" prefix is placed before the sign-disagreement prefix, which breaks "says so first". Because the attributable test splits on `"; "`, the suffix is appended only when the seeds also disagree in sign.
- *Fix:* build each reading from qualifiers in a fixed order, and decide attributability on the computed reading.

**N10. The decomposition rule differs slightly between design and code.**
- *Where:* design section 6; `analysis.py`, line 630.
- *What differs:* the design says "a difference", while the code requires a positive one, which is sensible. The code also decomposes "difference, within the margin: negligible" line costs, where the shares have a tiny denominator. DR's line-cost reading is computed with the 2-point margin, not 1.
- *Fix:* say "positive and not negligible" in the design and pass the platform's margin.

**N11. The sign-flip p-value is missing from the report table.** It is in `metrics.json` only. Add a column to the primary table.

**N12. The scope of the node constraint is unverified.** `--constraint=cpu-amd` is hard-coded, but nothing shows that the feature selects only AMD EPYC 7513 nodes, and the CPU is only logged.
- *Fix:* run `sinfo -o "%f %N"` once and record the result in the run record. If `cpu-amd` includes other AMD models, either narrow the constraint or state that reproduction is expected only on 7513 nodes. Runs are labelled and counted either way.

**N13. Every adapter is loaded twice per seed.** The run order P paired, PR paired, P W8's configuration, PR W8's configuration means 48 adapter loads instead of 24. Rescoring after a reload was not adopted (I11.2), so this doubles the reloads that are checked only by SHA-256. Ordering P paired, P W8's configuration, PR paired, PR W8's configuration keeps the interleaving by seed and halves the swaps.

**N14. Stale text in the job scripts and the run record.**
- The header of `W8c_gpu.sbatch` still says "W8's configuration first".
- The header of `W8c_cpu.sbatch` still lists the old order of the symbolic stages.
- `W8c_runs.md` says "see below" for job 7704229 (the symbolic dry run), but nothing follows. Its timing should be recorded, since it is the evidence for the symbolic job's 10-hour limit.

**N15. A null D+ leaves the direction question unanswered.** Section 8 now predicts D+ "small", and D− is expected to be about 0. If both read "no difference", the primary DR tests say nothing about direction, and only the stratified secondary does. Add that sentence to the "D+ no difference" row of section 7.

**N16. Negative perfect-learner costs are given without an interval.** Tables C and D give −0.2 for the perfect learners of rm1 and rmh, yet section 3 says a cost under the value-of-information planner is a regret, which cannot be negative in expectation. Give the paired standard error, or note that −0.2 is sampling error.

---

## Are the new predictions consistent, and does anything read as decided in advance?

**The predictions match the tables.** Table D's partial learners give a value-of-information cost of 7.4 points at every fraction from 0.5 to 1.0 for P. The threshold planner's cost grows with the fraction, from 2.1 at one half to 5.1 at 0.7. That yields the prediction "O3 about −2 to −5 under IIh", which matches the joint table cell "O2 positive / O3 negative". The D+ prediction ("small") rests on the step that Table D shows between fractions 0.7 and 1.0 (0.3 against 4.5 points), and the design says openly that DR's faster fall of the excess with history length could move it. The D− and O1 predictions are labelled as expected.

**Two qualifications.**
- *The O2 prediction uses the wrong quantity.* "Positive, up to about 7 points" uses the perfect learners' cost with the line, not a line cost, and ignores PR's line cost. As an upper bound it is acceptable, but it should say so.
- *The decomposition prediction rests on a scratch computation.* The prediction "history-varying level, through take predictions" rested on the methodological reviewer's code, not the implemented hybrids. My run confirms the implemented hybrids give the same answer for the perfect learner (with the line, against the oracle). The design simulation should include the hybrids of the perfect learner, so that the basis of this prediction is produced by the frozen code.

**Nothing in the readings is fixed by the code beyond what the design discloses.**

## Verdict

The design can be frozen once N1 to N5 are addressed. All five are small changes to code or text. N1 is a one-line fix; N2, N4 and N5 change labels, output fields or text; N3 states a retry limit. The minor items can go in the same commit or be logged.
