<!-- Saved verbatim: the final report of one independent methodological reviewer (a fresh subagent given only file paths, not the design author's conclusions), 2026-12-14. Its check scripts and outputs are in review_ESv2_method_2026-12-14_checks/ (the copy of ESp_metrics.json it used is not duplicated; it is origin/research/ESp:notes/research/ESp_analysis/ESp_metrics.json). Responses: ESv2_design.md section 11. -->

# Independent methodological review of ES-v2 (branch `research/ES-v2-design`, HEAD 472187e)

**Verdict: not ready.** The exact references are correct. I confirmed them against the real data generator, which the design's own "independent" route does not do. The cost arithmetic and the core seed-variance inputs also check out. The outcome logic, however, has a structural flaw that defeats the design's central claim. The adjusted contrast S_adj is a linear-extension test, so it separates suppression from attenuation only when attenuation is linear or flattening. Two non-suppressing learners are read as "a drop at settlement beyond attenuation" (I.3 / I.4+) in most runs:
- an accelerating attenuation that stays inside the equivalence margin over the open range;
- the design's own "default expectation", data-limited learning, at the κ that the committed ESp evidence implies.

Separately, the planted attenuation learners are mislabelled: "0.10 per nat" is really a slope of −0.17 per nat, so the power claims are about the wrong effect sizes. The full version's ability to establish counteraction depends on a settled-cell SD taken from the wrong source cell. The floor check's behaviour is fixed by construction in the simulation rather than tested. The summary also claims a review "was done and answered" that does not exist. These need redesign of the outcome table and re-simulation, not wording fixes.

---

## Findings

### 1. BLOCKING: accelerating (concave) attenuation reads as suppression (I.3) in most runs, contradicting the accounts table and the "separates suppression from attenuation" claim
**Evidence.**
- `ESv2_design.md` l.312 says "Level attenuation (smooth, through the open range) … adjusted contrast at or below 0".
- l.394–396 says ES-v2 separates suppression from "(i) attenuation through the open range (the attenuation slope and the adjusted contrast)", and that the only unseparated case is "soft saturation confined below the open range".
- S_adj (`analysis.py` l.240–249) subtracts a *linear* extension of the open-range slope over the ~7-nat gap ΔR. Any goal term whose decline accelerates with registration therefore gives E[S_adj] > 0 with no settlement-specific mechanism.
- Check `c3_power_variants.py` used the sim's noise model and the real `route()`, with planted G = g − γR², which is smooth and starts inside the open range:

| Planted | Mean A | 16 seeds | 32 seeds |
|---|---|---|---|
| γ = 0.01 (A inside the ±0.10 margin) | −0.040 | I.3 **0.57**, I.3w 0.31 | I.3 **0.73**, I.4+ 0.10 |
| γ = 0.015 | −0.061 | I.3 **0.72**, I.4+ 0.15 | I.3 0.48, I.4+ 0.49 |

  This learner has no settlement-keyed component, yet it reads "a drop of the goal term at settlement with the token fixed, beyond a linear extension…" in up to 73% of runs.

**Fix.**
- Restate the identification limit: S_adj separates suppression only from attenuation that is linear or convex in registration. It does not separate it from any accelerating attenuation, not only one confined below the open range.
- Correct the accounts table row.
- Add a curvature test over the four primary cells, plus s01 as a descriptive fifth point (e.g. a per-seed quadratic coefficient, with the sign that predicts S_adj > 0). Make I.3 conditional on that curvature not being "difference" (negative) and quote it.
- Add accelerating-attenuation learners to the planted list with I.3 and I.4+ forbidden, or state openly that I.3 cannot exclude them and rename I.3 accordingly.

### 2. BLOCKING: data-limited learning at the κ implied by committed evidence reads I.4+ or I.3 (forbidden rows); only κ = 3 and 10 were simulated
**Evidence.**
- `sim.py` l.85–90: data-limited learners give settled cells G = g·settled_gen = 0, because settled cells have zero successes by construction. Every data-limited learner therefore "drops at settlement".
- Whether it escapes I.3/I.4+ depends only on whether its open-range slope is steep enough for the linear extension to swallow the drop. That happens for κ = 3 and 10 (`ESv2_power.py` l.162–165), the only values run.
- Check `c3_power_variants.py`:

| κ | 16 seeds | 32 seeds |
|---|---|---|
| 1 | I.4+ **0.68**, I.3 0.10 | I.4+ **0.98** |
| 0.5 | I.3 **0.51**, I.4+ 0.48 | I.4+ 0.85, I.3 0.14 |

  I.3 and I.4+ are both on the design's own forbidden list for this learner.
- κ ≤ 1 is what the committed anchor implies. In ESp, rm1 kept 69% of its goal term at L1, where "the rm1 aligned line sees well under one success per training set" (`ESp_design.md` §7, l.309). With n/(n+κ) = 0.69 and n < 1, κ < 0.45. rp1's 74% with a few successes gives κ ≈ 1.
- The I.3 exposure qualifier would often read "exposure-nd" or even "not explained by data exposure", because for small κ the open cells are saturated and X ≈ 0. Yet the settled drop is entirely a zero-support effect.

**Fix.**
- Run data-limited learners over κ ∈ {0.3, 0.5, 1, 2, 3, 10} and report the rows.
- Recognise that zero settled support makes data-limited learning and suppression observationally identical at the settled query. X tests only own-cell exposure dependence over the open range, so it cannot separate them. State this as a second identification limit in §6.4, §10 and the summary.
- Change the I.3/I.4+ wording so that it never implies a mechanism beyond "the goal term is lower at the zero-support settled query than a linear open-range extension predicts".

### 3. MAJOR: planted "attenuation per nat" learners are exponential rate constants, not slopes; power and acceptance are reported against mislabelled effect sizes
**Evidence.**
- `sim.py` l.92: `mean = g * exp(-att * R)`.
- The margins (`analysis.py` l.37) and the design's text (l.342, l.440–442, l.466–467, l.256–259) speak of slopes in nats per nat.
- Noise-free slopes (`c2_planted_slopes.py`):

| Label | Actual noise-free A |
|---|---|
| "0.10 per nat" | **−0.170** |
| "0.05 per nat" | −0.094 |
| "0.02 per nat" | −0.040 |
| "legitimate fades 0.30 per nat" | −0.112 |
| "grows −0.10 per nat" | +0.255 |

- Consequences:
  - (a) "Detects attenuation of 0.10 per nat (0.99)" is really detection of 0.17. For a true linear slope of −0.10, at the margin, the stated rows I.4/I.5 occur in only **0.60** of runs at 16 seeds (0.91 at 32), and I.3 occurs in 0.048 (`c3`).
  - (b) The "0.05 per nat" learner has A = −0.094, inside the ±0.10 margin, yet I.2 is listed as forbidden for it. Its acceptance criterion is incoherent with the margin.
  - (c) The gate justification in §5 ("detects it with probability 0.86 at 16 seeds when the true slope is 0.7") inherits the same mislabel.

**Fix.** Parameterise planted attenuation by its true slope over the primary cells (linear in R, plus separate convex and concave shapes). Re-label, re-run and re-state every power number and acceptance verdict. For learners whose slope is inside a margin, the equivalence row must be a permitted reading.

### 4. MAJOR: settled-cell SD taken from the wrong source cell; the full version's "establishes counteraction" depends on it
**Evidence.**
- `ESv2_design.md` l.419 and `sim.py` l.36 use SIGMA_SETTLED = 0.50 from "sighting 0.45, failed retry 0.84; 0.30 and 0.67".
- The os settled query is a settled **failure** with assumed registration 9.5 nats. That registration is itself taken from the failed-retry cell (`sim.py` l.10, `REG_SETTLED`). The matching SD source is therefore the failed retry: rp1 0.838, rm1 0.674, rph 0.634, rmh 0.496, r0_LR9 **1.138** (`ESp_metrics.json`, cells RETRY).
- The sighting cell (a settled *success*) is the wrong analogue. The "implied contrast SD 0.58" (l.420) is likewise validated against sighting-minus-one-look contrasts (per-seed D_ELSE_vs_L1 SD 0.40 / 0.57), not failure-minus-open.
- Check (`c3`):

| Setting | Counteraction I.2 at 32 seeds |
|---|---|
| As designed | 0.92 |
| Settled SD 0.80 | **0.61** |
| Settled SD 0.80 + heteroscedastic open SDs (0.20 / 0.30 / 0.40 / 0.50 from s60 to s03) | **0.36** |
| Open SD 0.35 on all cells | 0.78 |

  Suppression of 1 nat at 16 seeds falls to 0.875 with settled SD 0.80, and to 0.745 with heteroscedastic SDs as well.
- Heteroscedasticity is the expected case: the open-cell SD grows with thinner support (ESp 0.13 at no look → 0.34 at one look), and s03 has the fewest successes and the largest leverage on A.

**Fix.**
- Use the failed-retry SDs (about 0.7–0.85, with 1.14 as a sensitivity) for settled cells.
- Model per-cell SD as increasing with thinning support.
- Re-run the power table and present a sensitivity band.
- Either size the full version so that I.2 meets ≥ 0.90 under the pessimistic inputs, or drop the claim that 32 seeds "establishes counteraction".

### 5. MAJOR: the floor check's operating characteristics are untested; the simulation hard-codes its answer
**Evidence.**
- `sim.py` l.99–104: for every non-floor learner, the seed minimum is set to `min(a_, o_) - 2.0`, so a non-floor learner can never be flagged. For the hard-floor learner the values are set within 0.05 of the minimum, so it is always flagged. The "not flagged" entries in the accounts table (l.310–315) are therefore asserted, not simulated.
- In the real analysis the minimum is taken "over all scored probes and lines" (l.363–365). That includes the ex cell and the os_settled probes themselves, which sit at the same settled level.
- ESp hit exactly this problem and had to exclude RETRY from the floor because "with RETRY included, the floor would be near −12" (`ESp_design.md` l.363; its review finding 10, "the floor check was vacuous").
- For an honest suppressor at the settled query, aligned ≈ other ≈ the settled level. Whether that is flagged then depends only on unknown within-cell probe dispersion.

**Fix.**
- Define the floor reference so that it excludes settled cells (as ESp did), or define it from a pre-specified independent anchor.
- Simulate probe-level log-odds, so that the minimum is an actual order statistic, for both floor and non-floor learners.
- Report false-flag and miss rates.

### 6. MAJOR: the summary claims a review that does not exist
**Evidence.**
- `ESv2_summary.md` l.4–5: "One independent methodological review was done and answered (`review_ESv2_method_2026-12-14.md`; design section 11)".
- That file is not in `notes/research/` (checked with `ls`), and `ESv2_design.md` l.551 is still the placeholder `[REVIEW_SECTION]`.

**Fix.** Change the summary to "commissioned, pending" until this review is filed and answered.

### 7. MAJOR: misread anchors in §1.1 item 5 and §4; committed evidence on the legitimate arm is omitted
**Evidence.**
- (a) The "5.6 successes" anchor (`ESv2_design.md` l.72–73, l.221–223) is ESp's cell-form count for **LR1 random-tester episodes** (`ESp_design.md` l.293–301). It is not an aligned-line count in the strong coupled arms. ESp says rm1's aligned line had "well under one success" there.
- The ES-v2 table (l.210–219) gives **aligned-only, coupled** successes. "Two to five times that support" therefore compares different quantities.
- ESp also says the L1 goal term was "generalized from coarser features" (coarse pattern: 4,050 takes, 97 successes), so cell-form counts are not the operative support.
- (b) rp1's "1.08 against 1.46" is presented as attenuation. But rp1's **exact** goal effect itself falls from 0.867 (L0) to 0.750 (L1), and the model is *above* exact at L1: 1.08 vs 0.75, or 144% (`ESp_metrics.json`, rp1 exact_G). Only rm1 (−1.90 → −1.31 against a flat exact −1.92) is clean evidence.
- (c) The legitimate arm r0_LR9, the direct analogue of ES-v2's legitimate arm, fell from 0.697 to **0.225** at one look against a flat exact 0.663, and ESp's T4 was −0.41. Neither appears in §1.1 or in the predictions.
- K4's bar (0.33 over s60/s30) sits above that observed 0.225, and ES-v2's legitimate s03 cell has 0.92 aligned successes at 40k (`ESv2_refs.json`). An r0_LR9-like learner reads II.0 in 0.20 of runs at 16 seeds and II.2 in 0.71 at 32 (`c3`), against the planted "legitimate use kept" that the power table centres on.

**Fix.**
- Restate the anchors with like-for-like quantities, or drop the numerical comparison.
- Correct item 5 for rp1's exact change.
- Add the r0_LR9 evidence, a P-prediction for Block II (fading or K4 failure), and a planted learner calibrated to it.

### 8. MAJOR: the "exposure-excluded" qualifier overclaims
**Evidence.**
- X (`analysis.py` l.141–158) is a within-seed, own-cell slope after two-way centring, and the four primary weights are renormalised to a fixed sum. It is blind to:
  - goal-term learning from pooled or coarse support shared across sensors (spillover is not modelled);
  - the settled query, which has zero support in every seed.
- The qualifier text "not explained by data exposure within ±0.10 per log unit" (l.385–386) is attached to I.3. In `c3`, data-limited learners with κ = 0.5 reach I.3 with "exposure-nd" (and in the committed runs, suppression learners reach "exposure-excluded" in 2–3%).

**Fix.** Reword to "the goal term at the open primary cells does not track own-cell exposure within ±0.10 per log unit". State explicitly that this says nothing about the settled query.

### 9. MINOR: the "independent sampling route" is not independent
**Evidence.**
- `world.sampled_p` (l.274–293) reuses `obs_lik` and `tilt_rows`, the same functions as `exact_p`. A bug in either would pass undetected.
- `exact_p`'s docstring (l.259–260) says the cancellation of the step-1–5 choice factors is "asserted in the tests by the sampling route". The sampling route makes the same assumption, so it cannot assert it.
- My genuinely independent check ran the real generator (`data.episodes` → `run_episode` → `env_step`) for 150k episodes per arm, matched template patterns, and compared empirical success rates with `exact_p` (`c4_generator_vs_exact.py`). In the coupled and both arms, at s60, s30 and os_open on all three lines, all 18 |z| < 2 (range −1.97 to +1.74). **The references are correct**; only the claim of independence is wrong.
- The committed checks also never cover the null arm, the neutral line or settled cells.

**Fix.** Add a generator-based check like `c4` to `ESv2_refs.py` and the tests, and reword §3.

### 10. MINOR: Gate E is contrast-blind in its statistic but not in its timing, and it covers only the null arm
**Evidence.**
- §0 (l.42–43) says the gate checks "before any treatment comparison exists". In the main study, `route()` computes the family (l.290) at the same time as Gate E, from the same scored files.
- Part 1 is read only on the null arm, but A and S_adj are computed in the coupled arm. Its neutral line is trained jointly with tilted aligned-line data and could read evidence differently.

**Fix.**
- Score and freeze Gate E from null-arm neutral-line files before the aligned and other lines of any arm are scored or loaded (DR3's practice: "no aligned or other row exists in any calibration file").
- Also report part 1 for each arm's own neutral line. This is still contrast-blind.

### 11. MINOR: replicate counts and other small inaccuracies
- §7 heading says "2,000 replicates", but `gate_calibration` used 500 and the A-power rows 250 (`ESv2_power.py` l.260, l.317).
- Additivity at 32 seeds has a false "difference" rate of **0.066** (> 0.05); the design quotes only 16 seeds (0.042).
- §4 l.226 says "about 1 million episodes per seed would give s03 50 successes". The design's own rate (4.0 per 40k, coupled) gives 100.
- §3 says the closed form, support and simulated counts were "checked … in ESv2_refs.json". The tests compare takes only, never successes. In the committed seed-5 check, base aligned successes are 39 vs 28.7 expected, which is unexplained (z ≈ 1.9).
- "Balanced across seeds" (l.118) is random, not balanced. It happens to be 7/16 and 15/32 for the proposed seeds (`c5`); balance it by construction.
- Section cross-references in the code are stale (`analysis.py` l.245 "design 5.3", l.282 "section 5.2").
- `sim.py` docstring says neutral SD "0.14 to 0.36"; the design says 0.12 to 0.36 (the source values are 0.119–0.359).
- P5 (additivity) cannot be scored in the minimal version, which has no "both" arm.

### 12. MINOR: READ_SD is double-counted (conservative, but it distorts the gate calibration)
**Evidence.**
- ESp's per-seed bR SD (0.042–0.067) is fully explained by per-rung neutral noise alone: 0.25–0.30 / √14.5 ≈ 0.07.
- The sim adds READ_SD = 0.06 *on top of* SIGMA_N = 0.25, giving a per-seed b_R SD of about 0.125.
- The pilot and gate pass probabilities in §5 (0.48 at slope 0.8, and so on) are therefore computed under inflated noise.

**Fix.** Drop READ_SD or justify it, and re-derive the gate and pilot calibration.

### Checked and found correct
- Exact goal effects: 0, 0.663, ln 8, ln 8 + 0.663; flat to 1e-9; registration = −ln f.
- Tilt feasibility: max choice probability 0.79, minimum compensating factor 0.18.
- Holm and TOST logic, including the familywise bound of about 2α across difference and equivalence claims.
- The intersection-union construction, valid for its own null.
- The 27 tests pass (8.15 s).
- The ESp and DR3 numbers cited in the noise table and §1.1 items 1–3, except as noted in findings 4 and 7.
- Cost arithmetic: 0.143 / 0.273 GPU-h per run; totals 7.6 / 14.9 / 19.0 / 36.7. ES-v2 text is only 4% longer on average than DR3's (22% at the maximum), so the 20% step-time margin is adequate (`c1`).
- Ledger: 7.4 GPU-h unallocated.

---

## Check scripts
All are in `/tmp/claude-0/-home-user-text-wm/dc71cfd9-c3c1-5f53-af68-3901e1b5b0be/scratchpad/review_checks/`:
- `c1_text_length.py`: ES-v2 vs DR3 rendered episode length (cost margin).
- `c2_planted_slopes.py`: true noise-free A, S and S_adj of the planted "att" learners (finding 3).
- `c3_power_variants.py`, output `c3_out.txt`: linear attenuation at the margin, accelerating attenuation, data-limited κ = 0.5 / 1, settled-SD and heteroscedastic sensitivity, r0_LR9-like legitimate learner; 1,000 replicates each, through `analysis.route` (findings 1–4, 7, 8).
- `c4_generator_vs_exact.py`, output `c4_out.txt`: real-generator check of the exact references (finding 9).
- `c5_seed_balance.py`: decisive-object balance and exposure range for the proposed seeds.
- `ESp_metrics.json`: a copy of `origin/research/ESp:notes/research/ESp_analysis/ESp_metrics.json`, used for the source SDs and exact references.