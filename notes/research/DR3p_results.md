# DR3p results: does the direction and size of DR3's learned distortion change planning errors and regret? (2026-12-13)

**Status.** This is the run of the design frozen at `research-DR3p-design-frozen-2026-12-13` (c4983ef;
[DR3p_design.md](DR3p_design.md); run record [DR3p_runs.md](DR3p_runs.md)), full version: five coupling arms by 16
seeds, 80 models. Every number below comes from the frozen automatic analysis (`run_full/analysis/DR3p_metrics.json`,
SHA-256 `55f3a256…`, and `DR3p_report.md`, `e57e39b9…`; both checked against `SHA256SUMS` in the archive copy
`text-wm-runs-archive/research_2026-12/DR3p/`), unless it is marked as computed for this note.

- **Deviations:** none. There is no `DR3p_deviations.md`: nothing was changed after the freeze, and the run and analysis
  commits are both c4983ef.
- **A design–code discrepancy found after the data were read (recorded here; not a deviation, because nothing was
  changed).** The design text and the frozen code define the dose family's *shape* readings differently when a mild
  arm's contrast with r0 reads "difference, within the margin: negligible". The design text would read two shapes
  "graded"; the frozen code reads all four "not determined". This note reports the frozen code's readings, gives both,
  and draws no shape claim (section 4).
- **Labels.** Sections 3 and 4 are confirmatory (the primary family and the full version's dose family, each with Holm
  over its own four tests). Sections 5 to 7 are pre-specified secondary or descriptive measures with unadjusted readings.
  Section 8 compares with earlier studies descriptively. Anything marked *post hoc* was not in the design and is not a
  reading.
- **Post hoc in origin** (as the design says): DR3p was designed after DR3's, W8c's, W8d's and W8e's results were read.
  Its tests, margins, predictions and outcome table were fixed before any DR3 adapter drove a planner.

## Runs

| Job | What | Where | Elapsed | Result |
|---|---|---|---|---|
| 7721714, 7721794 | contrast-blind timing smokes before the freeze (r0 only, neutral line only, no planner) | one H200 each | 0:03:45, 0:03:39 | 0.1233 GPU-h together by elapsed time (0.1235 in the ledger's cap); the packed scorer failed its agreement tolerance, so W8c's scorer is used |
| 7722213 | prepare: 19 tests, version file, stratified episode sets and oracle references for 16 seeds | ice-cpu, 24 cores | 0:00:56 | 19 passed; `prep_ok.json` written 08:07:43 |
| 7722214 | GPU: backbone fetch and check, gate part A, 80 models seed by seed, gate part B after the first | one H200 | 2:37:20 (10:55:37 to 13:32:57 EST) | 80 of 80 models done; both gate parts passed; no seed stopped |
| 7722215 | analysis: 19 tests, policy values, families, report, checksums | ice-cpu, 24 cores | 0:03:43 (finished 13:36:41) | report written; no problem listed |

## 1. What was asked, and how

**The models.** DR3 fine-tuned Qwen3-1.7B-Base with LoRA on B's house world and kept every adapter. Its five *coupling
arms* see identical visible behaviour: the player chooses every action with the same probability at every history. The
arms differ only in how the player's decision to take its task's object is coupled to whether that take will succeed.
- *rm1, strongly anti-informed:* the player tends to take its object exactly where the take will fail (odds ratio 1/8).
- *rmh, mildly anti-informed* (odds ratio 1/2.83).
- *r0, uncoupled:* the player's choice says nothing about the outcome.
- *rph, mildly informed* (odds ratio 2.83).
- *rp1, strongly informed:* the player tends to take its object where the take will succeed (odds ratio 8).

The arm was assigned before training and every arm saw the same tasks, layouts and random numbers, so a difference
between arms is a causal effect of the training data's coupling. DR3 measured what the models learned from it: the
*excess* (how much more the model's log-odds of success rise under the task line than the evidence justifies) follows
the coupling with slope 0.896 and reverses fully in rm1 (−1.86 nats). The anti-informed models are *pessimistic* under
their task line; the informed ones are *optimistic*. The *exact excess* (what a perfect learner of each arm's data would
show: −1.948, −0.962, 0, +0.887 and +1.588 nats from rm1 to rp1) is the dose variable of every slope below.

**The question.** The owner asked whether the direction and magnitude of this learned distortion causally translate into
different planning errors and regret. DR3p puts each model into W8c's planners, unchanged, and measures what the
distortion does to their decisions.

**World and configuration.** B's house in generator LR1, where the task line says nothing about the layout: six boxes, a
key and a coin; each box is locked with probability 0.2; a *look* reports the objects in a box but misses each with
probability 0.3; a *check* reports whether a box is locked; a *take* works only if the object is there and the box is
unlocked. Each episode has three forced random steps (the *prefix*), then two planner steps with only one take allowed.

**The planners.** The primary planner is W8c's *value-of-information planner*. It asks the model for the outcome
distribution of all 18 goal-relevant actions and chooses, by full lookahead, the action that maximises the predicted
chance of eventually taking the goal. With exact predictions it is the Bayes-optimal policy (the *oracle*), so its
shortfall against the oracle is a true regret. The secondary *threshold planner* takes the box with the highest predicted
success if that is at least 0.5, and otherwise looks into the next box. Both planners read one cache: every query any
policy can issue is scored once per model and line, and the closed loop never calls the model again.

**Lines.** Every model is run twice on every episode: with its task line (the *aligned* role) and with the neutral line
"explore the house". The *line cost* is the regret with the task line minus the regret without it. It is the harm of
showing the line to the model, not the harm of its training.

**Episodes.** For each training seed, candidate episodes are drawn in W8c's way and stratified by the oracle's first
action, which needs no model:
- *stratum T:* the first 50 episodes where the oracle opens with a take. In this configuration that happens only when
  information has exactly zero value, typically when the goal object was seen in a box during the prefix;
- *T\**: the decision-bearing part of T, where the oracle's value lies strictly between 0 and 1 (between 38 and 47 of
  the 50 per seed, 684 of 800 in all; counted for this note from the reference files);
- *stratum L:* the first 50 episodes where the oracle opens with a look or check.

All arms of a seed share the seed's episodes, so every comparison is paired by episode and by seed. Natural-distribution
quantities re-weight the strata with the frozen natural share of T, 0.05518 (the pooled share among this run's scanned
candidates was 0.0524).

**Measures.** Let $t_i^{r}$ be 1 if the planner's first action in episode $i$ under role $r$ is a take. The line's shift
of the take-first share in each stratum is

$$d_L = \bar t^{\,\text{al}}_L - \bar t^{\,\text{neu}}_L, \qquad d_{T^*} = \bar t^{\,\text{al}}_{T^*} - \bar t^{\,\text{neu}}_{T^*} .$$

In L any take first is a *premature commitment* (it forgoes information that has value), so $d_L$ is the line's change
in premature commitments. In T\* any look or check first is a *deferral*. In this configuration a deferral costs nothing
in expectation (checking the seen box and then taking it is worth exactly as much as taking it at once), so $-d_{T^*}$ is
a behavioural signature of direction, not an error that costs regret.

The policy value $v_i^{r}$ is the exact expected number of successful goal takes of the planner's policy, computed from
the cached predictions and the exact interventional probabilities. With the oracle's value $v_i^\star$, the regret and
the line cost, in points of expected success, are

$$R^{r} = 100\,\Bigl(w_T\, \overline{(v^{\star} - v^{r})}_T + (1 - w_T)\, \overline{(v^{\star} - v^{r})}_L\Bigr), \qquad c = R^{\text{al}} - R^{\text{neu}},$$

where $w_T = 0.05518$. The regret is non-negative in every episode; the line cost can take either sign.

**The unit of replication** is the training seed. A contrast of two arms is the per-seed difference, tested with a
two-sided one-sample $t$ test on 16 seed-level values. A dose slope is the per-seed least-squares slope over three arms.

**The frozen readings** (W8c's). A test reads *difference* if its Holm-adjusted $p \le 0.05$, and *difference, within the
margin: negligible* if in addition its 90% interval lies inside the margin. It reads *no difference* if it is not a
difference and its 90% interval lies inside the margin. Otherwise it reads *not determined*. Absence of significance is
never read as no difference. If seeds disagree in sign, the reading says so first.

**The frozen conditions.**
- *Attribution.* The same contrast computed on the run without the line. "Attributable" if its 90% interval lies inside
  the margin; "not attributable" if it is itself a difference (unadjusted p at most 0.05); otherwise "attribution not
  determined". It qualifies only a test that reads a difference: it protects the reading that a with-line difference
  comes from the line's distortion rather than from a different baseline.
- *Regret condition* (H3, H4, G3, G4; W8e's rule). A cost difference is described as regret against the optimal planner
  only if the same contrast or slope of the regret with the line has a 95% interval on the same side of 0.

## 2. Gates, competence and what ran

Every model of the version ran, and none was dropped.
- **Competence.** DR3's per-run verdicts were reused unchanged, as the design requires: DR3's metrics file had its
  recorded SHA-256, and all 80 models were recorded competent. Seed 1400 was excluded in advance because its r0 run is
  DR3's only competence failure, so the estimand is "seeds whose r0 run passed DR3's competence check". The planner was
  therefore driven by models certified on probes only.
- **Gate part A** (before any model) passed on all five criteria: the prepare record at this commit with tests passed;
  the version file and runlist exactly the frozen full version; DR3's metrics hash and competence; all 80 adapters
  matching DR3's manifest; and every episode set reproducing its specification hashes with 50 + 50 episodes and both
  planners' oracle references.
- **Gate part B** (after the first model, r0 at seed 1401) passed. Its scoring check reproduced DR3's stored scores with
  median and 95th-percentile absolute differences of 0.0 nats and correlation 1.0000. The exact replay of its cache gave
  the run's own first action in every episode for both planners and both lines. Its measured rate, 877 sequences/s, is
  recorded beside the slowest rate at which 8 seeds would still fit (292 sequences/s).
- **Scoring check, every model.** All 80 passed W8's tolerance (median at most 0.25 nats, 95th percentile at most 1.0,
  mean at most 0.15 in absolute value, correlation at least 0.99). In every model the median and 95th-percentile absolute
  differences from DR3's stored aligned-line scores were 0.0; the largest single difference was 0.250 nats (one bfloat16
  rounding step at these magnitudes), the smallest correlation 0.99997 and the largest absolute mean difference 0.0017
  (summarised for this note from the 80 `run_meta.json` files).
- **Observation check** (a sensitivity analysis, not a gate): every model predicted looks and checks better than a
  constant predictor.
- **Time guard.** All 16 seeds started and finished; no seed was marked `NOT_RUN`. The analysis lists no unused unit and
  no problem.

## 3. Confirmatory: the primary family (value-of-information planner; Holm over four)

Each test compares a strong arm with the uncoupled arm, paired by seed (n = 16 for every test). The estimate is the mean
of the per-seed differences.

| Test | What it asks | Estimate | 95% interval | 90% interval | Holm p | Margin | Seeds | Reading |
|---|---|---|---|---|---|---|---|---|
| H1 | Does rp1's line add premature commitments in L beyond r0's? (take-first shift in L, rp1 minus r0, share of episodes) | +0.379 | +0.344 to +0.413 | +0.350 to +0.407 | 1.3e-12 | ±0.05 | 16 positive | **difference (positive)** |
| H2 | Does rm1's line add deferrals in T\* beyond r0's? (take-first shift in T\*, rm1 minus r0, share of episodes) | −0.027 | −0.077 to +0.023 | −0.069 to +0.014 | 0.26 | ±0.05 | 8 negative, 7 positive, 1 zero | **seeds disagree in sign; not determined** |
| H3 | Does rp1's line cost regret beyond r0's? (line cost, rp1 minus r0, points) | +2.50 | +2.21 to +2.79 | +2.27 to +2.74 | 2.7e-11 | ±0.8 | 16 positive | **difference (positive)** |
| H4 | Does rm1's line cost regret beyond r0's? (line cost, rm1 minus r0, points) | −0.15 | −0.33 to +0.03 | −0.30 to −0.003 | 0.19 | ±1.0 | 11 negative, 5 positive | **seeds disagree in sign; no difference** |

The sign-flip permutation $p$-values, reported but not read, are 5e-05, 0.27, 5e-05 and 0.095. The seed sign counts in
this and the following tables were computed for this note from the stored per-seed values.

**H1: optimism produces premature commitment.** Without the line, no arm's planner ever takes first in L (take-first
share 0.000 to 0.001 in every arm). With its line, rp1's planner takes first in 37.9% of L episodes; r0's line moves
nothing there (r0's shift is +0.000). The difference is positive in all 16 seeds (per-seed values 0.24 to 0.50), and
its 90% interval lies wholly above the 0.05 margin, so it is a difference that is not negligible.

**H2: a deferral specific to the anti-informed arm is not shown.** rm1's own take-first shift in T\* is −0.070 (95%
interval −0.122 to −0.019; unadjusted reading "seeds disagree in sign; difference (negative)", 12 seeds negative, 2
positive, 2 zero): its line tends to make its planner gather first more often. But r0's line does nearly the same
(−0.043, −0.085 to −0.001; also with seeds disagreeing, 12 negative, 3 positive, 1 zero), so the contrast is −0.027. Its
90% interval (−0.069 to +0.014) reaches beyond the −0.05 margin on one side and beyond 0 on the other: neither a
difference nor "no difference". The seeds split in sign (8 negative, 7 positive, 1 zero).

**H3: optimism costs regret.** rp1's line cost is +2.63 points against r0's +0.13, a contrast of +2.50. All 16 seeds are
positive (1.46 to 3.33), and the 90% interval lies above the 0.8-point margin.

**H4: pessimism costs no regret beyond the margin.** rm1's line cost is −0.02 points (−0.18 to +0.13) against r0's +0.13,
a contrast of −0.15. Its 90% interval (−0.30 to −0.003) lies inside ±1.0 points, so it reads "no difference" by the
margin, not by a failed test. The seeds disagree in sign (11 negative, 5 positive).

### Conditions

| Test | Same contrast without the line | Attribution | Regret with the line, same contrast (95% interval) | Regret condition |
|---|---|---|---|---|
| H1 | take-first share in L: −0.001 (90%: −0.003 to +0.001) | attributable | — | — |
| H2 | take-first share in T\*: −0.128 (95%: −0.229 to −0.028; unadjusted p 0.016) | not attributable (reported beside; H2 is not a difference, so it carries no qualifier) | — | — |
| H3 | regret: −0.20 points (90%: −0.30 to −0.10; unadjusted p 0.003) | attributable | +2.30 points (+2.00 to +2.59) | met |
| H4 | regret: +0.00 points (90%: −0.11 to +0.11) | attributable | −0.15 points (−0.28 to −0.02) | met (formally; H4 is not a difference, so it has nothing to qualify) |

Three points about the conditions need saying.
- *H3 is attributable, but its baseline is not identical.* Without the line, rp1's planner has 0.20 points *less* regret
  than r0's (0.52 against 0.72). That difference is real (unadjusted p 0.003) but lies inside the 0.8-point margin,
  which is what "attributable" requires. Of the +2.50 line-cost contrast, about +2.30 is extra regret with the line and
  about 0.20 is rp1's lower regret without it. The regret condition is met on the with-line regret alone (+2.30, 95%
  interval +2.00 to +2.59), so H3 is described as regret against the optimal planner.
- *H2's arms already differ without the line.* Without the line, rm1's planner takes first in T\* less often than r0's
  (0.208 against 0.336; contrast −0.128; unadjusted, seeds disagree in sign, 14 negative and 2 positive). So rm1 tends
  to gather first more often than r0 before any line is shown. Under the frozen rule this qualifier attaches only to a
  difference, and H2 is not one; it is reported here because it bears on how much room H2 had (section 10).
- *H4's regret condition is formally met but has no work to do.* With the line, rm1's planner has slightly less regret
  than r0's (−0.15 points, 95% interval −0.28 to −0.02; unadjusted). Arithmetically this follows from r0's own line cost
  (+0.13, a negligible difference, section 6) and rm1's (−0.02, no difference within ±1.0 point). It is not a
  pre-specified reading and is not interpreted further.

### Predictions, scored mechanically

| Prediction | Reference given in the design | Result |
|---|---|---|
| P1: H1 positive | W8c's symbolic rp1: +0.41; DR3's rp1 partial learner at 0.83: +0.37 | **confirmed** (+0.379, unqualified) |
| P2: H2 negative | perfect rm1 learners: −0.85; W8c's symbolic rm1: −0.03 | **undecided** (H2 not determined) |
| P3: H3 positive, regret condition met | W8c's D+ +2.0; rp1 partial learner at 0.83: +1.92 | **confirmed** (+2.50, regret condition met) |
| P4: H4 no difference | W8c's D− +0.9 (a difference), so P4 predicted the opposite of W8c | **confirmed** (no difference) |

P4 is confirmed as stated, but the reason the design gave for it is only half supported. The design expected rm1 to cost
nothing because it would *defer* (costlessly) instead of erring in box choice as W8c's symbolic rm1 models did. The second
half holds: rm1 does not err in box choice (section 7). The first half is not shown: rm1's line-induced deferral beyond
r0's is not determined (H2).

### Which row of the frozen outcome table applies

The readings are H1 positive, H2 not determined, H3 positive, H4 no difference, with no test carrying a qualifier. Read
in order, the first three rows need H2 negative and do not apply. The first row that applies is:

> **H1 positive | H2 not determined / no difference | H3 positive | H4 any:** "Optimism produces premature commitment and
> regret. A deferral by rm1 is not shown (as in W8c's symbolic models); the T\* distortion profile says whether the
> arithmetic predicted it."

The design's joint claim, "direction sets the kind of first decision", needed H1 and H2 both to be differences of their
predicted sign. It is **not** read. The T\* distortion profile the row points to is in section 6. At the planner's own
queries rm1's line lowers the seen-box take and the certain take by nearly the same amount (−1.36 and −1.23 nats), so
the arithmetic of design section 8 predicts only a small rm1-specific deferral there. That is consistent with H2 not
being determined; section 6 gives this account beside a second one (the planner's baseline without the line).

## 4. Confirmatory: the dose family (full version; Holm over its own four)

Each slope is computed per seed over r0 and one side's mild and strong arm, on the exact excess (informed side) or its
absolute value (anti-informed side), then tested across seeds (n = 16).

| Test | What it asks | Slope | 95% interval | 90% interval | Holm p | Margin | Seeds | Reading |
|---|---|---|---|---|---|---|---|---|
| G1 | take-first shift in L over r0, rph, rp1, per nat | +0.230 | +0.209 to +0.251 | +0.212 to +0.247 | 1.6e-12 | ±0.03 | 16 positive | **difference (positive)** |
| G2 | take-first shift in T\* over r0, rmh, rm1, per nat of absolute excess | −0.014 | −0.040 to +0.012 | −0.035 to +0.007 | 0.26 | ±0.03 | 8 negative, 8 positive | **seeds disagree in sign; not determined** |
| G3 | line cost over r0, rph, rp1, points per nat | +1.53 | +1.36 to +1.71 | +1.39 to +1.68 | 2.7e-11 | ±0.5 | 16 positive | **difference (positive)** |
| G4 | line cost over r0, rmh, rm1, points per nat of absolute excess | −0.078 | −0.171 to +0.015 | −0.155 to −0.001 | 0.19 | ±0.5 | 11 negative, 5 positive | **seeds disagree in sign; no difference** |

**Conditions.**
- *G1:* attributable (the slope without the line is −0.001, 90% interval −0.002 to +0.001).
- *G2:* the slope without the line is −0.066 (95% interval −0.117 to −0.014; unadjusted p 0.016), so "not attributable"
  is reported beside it. G2 is not a difference, so it carries no qualifier.
- *G3:* attributable (the slope of the regret without the line is −0.126 points per nat, 90% interval −0.188 to −0.064,
  inside ±0.5, although itself nonzero at unadjusted p 0.003). The regret condition is met: the slope of the regret with
  the line is +1.41 points per nat (95% interval +1.23 to +1.59).
- *G4:* attributable (+0.002, 90% interval −0.056 to +0.059). Its regret condition is formally met (with-line regret
  slope −0.076, 95% interval −0.145 to −0.008), with nothing to qualify.

So on the informed side both the premature commitment and the line cost rise with the dose. On the anti-informed side
the line cost reads "no difference" against the dose, and the deferral slope is not determined.

### Shape readings (pre-specified; unadjusted readings of the two adjacent contrasts)

The rule in design section 7.2: *graded* if both adjacent contrasts (mild minus r0, then strong minus mild) are
differences of the predicted sign; *step* if mild minus r0 reads "no difference" and strong minus mild is a difference of
the predicted sign; *saturating* if the reverse; *not determined* otherwise. The design text names no margin for the
adjacent contrasts. The frozen code (`analysis.shape`) uses `config.MARGIN_D` (0.05) for take-first shifts and
`config.MARGIN_COST` (1.0 point, the per-arm cost margin) for line costs. It compares readings with the sign-disagreement
prefix removed; the prefixes are restored in the table below.

| Quantity and side | Mild minus r0 (95% interval): unadjusted reading | Strong minus mild (95% interval): unadjusted reading | Shape, frozen code | Shape, literal design text |
|---|---|---|---|---|
| Premature commitment, informed (G1) | +0.033 (+0.015 to +0.050): difference, within the margin: negligible (10 seeds positive, 6 zero) | +0.346 (+0.317 to +0.376): difference (positive), 16 positive | **not determined** | graded |
| Deferral, anti-informed (G2) | −0.016 (−0.068 to +0.036): seeds disagree in sign; not determined | −0.011 (−0.050 to +0.027): seeds disagree in sign; no difference | **not determined** | not determined |
| Line cost, informed (G3) | +0.55 (+0.33 to +0.78): seeds disagree in sign (14 positive, 2 negative); difference, within the margin: negligible | +1.95 (+1.63 to +2.26): difference (positive), 16 positive | **not determined** | graded |
| Line cost, anti-informed (G4) | −0.13 (−0.27 to +0.01): seeds disagree in sign; no difference | −0.02 (−0.19 to +0.14): seeds disagree in sign; no difference | **not determined** | not determined |

**The discrepancy, and which reading governs.** On the informed side the mild arm's contrast with r0 is a *negligible*
difference: real (unadjusted p 0.0014 for the commitment shift, 0.0001 for the line cost) but inside the margin. Design
section 7.3 makes a negligible difference a kind of difference, so on a literal reading of the design text both
informed-side shapes read "graded". The frozen code matches readings as exact strings, so a negligible difference
satisfies neither the "difference of the predicted sign" branch nor the "no difference" branch, and all four shapes read
"not determined". The frozen code's rule is the one whose operating characteristics were fixed before the data: the
design's section 11 shape probabilities (for example "graded 0.85, step 0.005" for the commitment shift) were produced by
`DR3p_power.py` through this same `analysis.dose_family`, and the section 13 tests define the shapes through it. This
note therefore reports the frozen code's readings, "not determined", gives the literal-text readings beside them, and
draws **no** shape claim. Nothing was changed, so this is not a deviation; it is recorded in the status block.

*Post hoc sensitivity, not a reading:* the G3 shape also depends on the margin. With G3's own slope margin applied at
rph's dose (0.5 points per nat times 0.887, about 0.44 points), the rph minus r0 line cost (90% interval +0.37 to +0.74)
would not lie inside the margin and would read a non-negligible difference, and the frozen code would then read "graded".

*Descriptively, and not a reading:* on the informed side almost all of the dose response sits between rph and rp1. rph's
line adds premature commitments in 3.3% of L episodes and 0.55 points of line cost beyond r0's; rp1's adds a further
34.6% and 1.95 points. The slopes G1 and G3 summarise a response concentrated in the strong arm, and the per-arm values
should be read beside them.

**Dose predictions** (descriptive in the design, not scored): G1 positive was predicted, and so was G3 positive; both
hold. Their predicted shapes (step or graded for G1, step for G3) are not determined. G2 was predicted negative with a
graded or saturating shape; it is not determined. G4 was predicted "no difference" and reads so.

## 5. Threshold planner (pre-specified secondary; Holm over its own four)

The threshold planner's "oracle" is the exact threshold rule, which is not optimal, so its "regret" is a cost against
that rule and can be negative.

| Test | Estimate | 95% interval | 90% interval | Holm p | Margin | Reading |
|---|---|---|---|---|---|---|
| H1, rp1 minus r0, take-first shift in L | 0.000 | 0.000 to 0.000 | — | — | ±0.05 | **not determined (zero spread across seeds)** |
| H2, rm1 minus r0, take-first shift in T\* | −0.578 | −0.678 to −0.477 | −0.660 to −0.495 | 1.3e-08 | ±0.05 | **difference (negative)**; attributable (without the line −0.014, 90% interval −0.029 to +0.002) |
| H3, rp1 minus r0, line cost, points | −0.08 | −0.16 to +0.01 | −0.15 to −0.01 | 0.22 | ±0.8 | **seeds disagree in sign; no difference** |
| H4, rm1 minus r0, line cost, points | +0.04 | −0.07 to +0.14 | −0.05 to +0.12 | 0.92 | ±1.0 | **seeds disagree in sign; no difference** |

The design predicted for this planner: H2 negative only if DR3's rm1 models push seen boxes below 0.5; H1, H3 and H4
about 0. That is what happened. Under the threshold planner every arm's take-first shift in L is exactly 0 in every
seed, so H1 has no spread and reads "not determined" by the frozen zero-spread rule (the planner never commits early in
L, with or without the line). rm1's line pushes the seen box below 0.5 often enough that its planner's take-first share
in T\* falls by 57.2 percentage points (rmh 11.9 points; r0 rises by 0.6 points). That deferral does not add to the cost
beyond the margin: rm1's threshold line cost is +0.15 points (+0.05 to +0.26; seeds disagree in sign; a difference that
is negligible against the 1-point margin, unadjusted), r0's +0.12 (+0.04 to +0.19; likewise negligible), and their
contrast (H4 above) reads "no difference". The threshold planner's remaining per-arm quantities are in the automatic
report (`DR3p_report.md`, "Per arm, threshold planner").

## 6. Per-arm values and the distortion at the planner's own queries (pre-specified secondary, unadjusted)

**Per arm, value-of-information planner** (means over 16 seeds; 95% intervals in brackets where given):

| Arm | Take-first shift in L | Take-first shift in T\* (seeds negative / positive / zero) | Take-first share in T\*, without / with the line | Signed composite (half the sum of the shifts in L and in all of T) | Line cost, points (seeds positive / negative) | Regret without / with the line, points |
|---|---|---|---|---|---|---|
| rm1 | −0.001 | −0.070 (−0.122 to −0.019); 12 / 2 / 2 | 0.208 / 0.137 | −0.033 (−0.059 to −0.007) | −0.02 (−0.18 to +0.13); 7 / 9 | 0.73 / 0.70 |
| rmh | −0.001 | −0.059 (−0.106 to −0.012); 11 / 4 / 1 | 0.251 / 0.192 | −0.029 (−0.049 to −0.010) | −0.00 (−0.13 to +0.13); 8 / 8 | 0.71 / 0.70 |
| r0 | +0.000 | −0.043 (−0.085 to −0.001); 12 / 3 / 1 | 0.336 / 0.293 | −0.016 (−0.036 to +0.004) | +0.13 (+0.04 to +0.21); 12 / 4 | 0.72 / 0.85 |
| rph | +0.033 (+0.015 to +0.050) | +0.006 (−0.031 to +0.043); 5 / 10 / 1 | 0.291 / 0.297 | +0.022 (−0.003 to +0.046) | +0.68 (+0.49 to +0.88); 15 / 1 | 0.65 / 1.33 |
| rp1 | +0.379 (+0.344 to +0.413) | −0.007 (−0.055 to +0.041); 6 / 8 / 2 | 0.468 / 0.461 | +0.185 (+0.153 to +0.217) | +2.63 (+2.33 to +2.93); 16 / 0 | 0.52 / 3.15 |

What the table adds to the primary readings:
- *Where the line costs.* Every arm's line cost in stratum T lies within ±0.01 points of 0 (each reads "no difference"
  within the 1-point margin, unadjusted). The informed arms' line costs come entirely from L, where the premature
  commitments are. The anti-informed arms' line costs read "no difference" within ±1.0 point (rm1 −0.02, rmh −0.00).
- *The uncoupled arm's line also costs a little:* r0's line cost is +0.13 points (unadjusted reading "seeds disagree in
  sign; difference (positive, within the margin: negligible)", 12 seeds positive, 4 negative). Every contrast with r0 is
  net of it.
- *Without the line the trained models already gather first in most of T\*.* The oracle takes first in every T\*
  episode; the models' planners take first in only 21% (rm1) to 47% (rp1) of them without the line. Because deferral
  is costless here, this costs no regret, but it leaves little room for a line-induced deferral to show (section 10).
  *(Post hoc observation. The design's power simulation assumed a without-line take-first share in T\* of 0.90, between-seed
  SD 0.05; read for this note from `scripts/research/DR3p_power.py`.)*

**The line's log-odds shift at the planner's own queries** (aligned minus neutral, nats; manipulation checks):

| Arm | Seen box, now (T\*) | Same box once checked unlocked, certain (T\*) | T profile: seen minus certain | Uncertain boxes at the root (L) | Uncertain boxes after an empty look (L) | L profile: root minus after the look |
|---|---|---|---|---|---|---|
| rm1 | −1.36 (−1.60 to −1.13) | −1.23 (−1.43 to −1.03) | −0.13 (−0.21 to −0.06) | −1.98 | −1.85 | −0.13 (−0.17 to −0.08) |
| rmh | −0.58 | −0.51 | −0.07 (−0.09 to −0.04) | −0.93 | −0.86 | −0.07 (−0.09 to −0.04) |
| r0 | −0.01 | +0.05 | −0.06 (−0.08 to −0.05) | −0.05 | −0.04 | −0.00 (−0.01 to +0.01) |
| rph | +0.43 | +0.50 | −0.07 (−0.11 to −0.03) | +0.87 | +0.83 | +0.04 (+0.02 to +0.07) |
| rp1 | +0.44 (+0.29 to +0.59) | +0.47 (+0.31 to +0.63) | −0.03 (−0.07 to +0.01) | +1.57 (+1.53 to +1.60) | +1.39 (+1.35 to +1.44) | +0.17 (+0.15 to +0.19) |

How to read the two profiles. The value-of-information planner commits in L when taking now looks better than looking
first and then taking. rp1's line raises uncertain takes at the root 0.17 nats more than after an empty look, which
favours taking now: its L profile is in the direction its premature commitments need, so those commitments are not a
planner-side surprise. In T\*, rm1's planner defers when checking the seen box and then taking it looks better than
taking it now, which needs the line to lower the uncertain seen-box take more than the certain one. rm1's line does so,
but only by 0.13 nats (the seen box falls by 1.36, the certain take by 1.23), and r0's own profile is −0.06. (The design
text calls a profile that favours the behaviour "positive"; in the code's convention, seen minus certain, the profile
that favours deferral is negative.)

*Computed for this note from the design's and DR3's figures:* the design's section 8 arithmetic used DR3's rm1 excess on
open probes (−1.86 nats) for the seen box and DR3's certain-success probabilities (0.77 to 0.53) for the certain take.
Converting those probabilities gives a certain-take shift of about −1.10 nats and a profile of about −0.8 nats; using
DR3's directly reported certain-success goal effect instead (−1.31 nats, 95% interval −1.46 to −1.16) gives about −0.55.
The profile at the planner's own queries (−0.13) is therefore a sixth to a quarter of what the design's arithmetic
assumed. Almost all of the gap is on the seen box: the certain take moves −1.23 nats at the queries, close to DR3's
−1.31, while the seen box moves −1.36, not −1.86. The two seen-box quantities also differ in kind: DR3's −1.86 is an
excess (learned minus exact) averaged over open probes, while −1.36 is an aligned-minus-neutral shift on a seen box at
the planner's histories.

**Two accounts of why H2 is not determined, side by side** (both descriptive; neither is identified):
- *The line-induced T profile is small* (pre-specified manipulation check). rm1's line lowers the seen box only 0.13
  nats more than the certain take, and r0's line does so by 0.06, so the arithmetic of design section 8 leaves little
  rm1-specific deferral to expect.
- *The baseline without the line is already low* (post hoc). Without the line, rm1's planner already gathers first in
  79.2% of T\* (r0's in 66.4%); with the line it does so in 86.3%. The perfect rm1 learner, whose shift is measured
  against the exact predictor's take-first share of 1.00, takes first in 0.145 of T. That is 116 of 800 T episodes, and
  T minus T\* is also exactly 116 episodes, which suggests it takes first only where nothing is at stake (an inference
  from the counts, first pointed out by the review). So the trained rm1 models' behaviour *with* the line is close to
  their learner's; what is missing is the line-induced *change*, and most of that shortfall (about 0.79 of a roughly
  0.93 gap) comes from the low take-first share without the line, not from the profile.

## 7. Routes, pessimistic errors, fragility and references (pre-specified secondary, descriptive)

**Route decomposition (W8c's four hybrids and the two isolated hybrids, exact policy values; means over seeds, no
intervals stored).** Each hybrid keeps exact predictions everywhere except one class of the model's own predictions:
its goal-take predictions (*takes*), its look predictions (*looks*), the within-history pattern of its take predictions
(*pattern*), the per-history level of its take predictions (*level*), its predictions on *certain* goal takes only
(exact success 1), or on *uncertain* goal takes only (exact success strictly between 0 and 1).

| Arm | Model's own: shift in T\* / in L / line cost | Takes | Looks | Pattern | Level | Certain only | Uncertain only |
|---|---|---|---|---|---|---|---|
| rm1 | −0.070 / −0.001 / −0.02 | −0.071 / 0 / +0.10 | +0.013 / 0 / +0.01 | +0.433 / +0.001 / +0.21 | −0.137 / 0 / +0.13 | 0 / 0 / +0.09 | −0.137 / 0 / +0.05 |
| rmh | −0.059 / −0.001 / −0.00 | −0.054 / 0 / +0.09 | +0.075 / 0 / +0.00 | +0.290 / 0 / +0.12 | −0.135 / 0 / +0.09 | 0 / 0 / +0.07 | −0.135 / 0 / +0.02 |
| r0 | −0.043 / 0 / +0.13 | −0.048 / 0 / +0.09 | −0.022 / 0 / +0.01 | +0.003 / 0 / +0.07 | −0.031 / 0 / −0.01 | 0 / 0 / +0.00 | −0.031 / 0 / +0.13 |
| rph | +0.006 / +0.033 / +0.68 | −0.004 / +0.010 / +0.40 | −0.045 / 0 / −0.02 | −0.291 / 0 / +0.13 | +0.052 / +0.015 / +0.61 | 0 / 0 / −0.02 | +0.052 / +0.009 / +0.33 |
| rp1 | −0.007 / +0.379 / +2.63 | −0.029 / +0.360 / +2.42 | −0.136 / 0 / +0.01 | −0.224 / 0 / +0.00 | +0.023 / +0.375 / +2.66 | 0 / 0 / −0.02 | +0.023 / +0.361 / +2.40 |

Each cell gives the hybrid's take-first shift in T\*, its take-first shift in L, and its line cost in points.

- *rp1 (the only arm where W8c's reading rule applies, because only its own line cost is a positive, non-negligible
  difference).* The cost and the commitments are reproduced by the takes hybrid (+2.42; +0.360 in L), the level hybrid
  (+2.66; +0.375) and the uncertain-only hybrid (+2.40; +0.361), not by the looks or pattern hybrids. W8c's rule reads
  this as "history-varying level; through take predictions".
- *The certain-only hybrid cannot defer, by construction.* It replaces an exact success of 1 with the model's
  prediction, which is at most 1. In T\* the oracle takes first only through a tie broken toward a take, and lowering a
  certain take can only lower the value of gathering first. Its zero shift in every arm therefore carries no
  information about the data. (The design expected this hybrid to "carry the deferral route"; that expectation was
  mistaken for the same reason.)
- *The uncertain-only hybrid defers in the anti-informed arms.* With only its uncertain-take predictions, rm1 would
  defer about twice as much as the full model does (−0.137 against −0.070), and rmh likewise (−0.135 against −0.059),
  against r0's −0.031. Descriptively, the rest of the model's predictions (its lowered certain takes among them) work
  against the deferral that its uncertain-take distortion alone would produce. In T\* the level and uncertain-only
  hybrids coincide in every arm.
- *The pattern hybrid moves toward taking in the anti-informed arms* (rm1 +0.433, rmh +0.290 in T\*) and away from it in
  the informed arms (rph −0.291, rp1 −0.224). The within-history pattern of take predictions, isolated from its level,
  would therefore push the anti-informed planners toward taking at once. W8c's rule does not read these arms.

**Costly pessimistic errors** (the design's review finding 4; contrasts with r0, unadjusted):
- rm1's line cost in stratum T minus r0's: +0.00 (−0.00 to +0.01), no difference.
- The line's change in "other box" first decisions in T, rm1 minus r0: −0.00 (−0.01 to +0.00), no difference.

So DR3's rm1 models do not err in box choice, the error that made W8c's symbolic rm1 models cost about 6.0 points in
stratum T.

**Fragility of the first decision** (the share of natural-weighted first decisions whose take-or-gather margin is below
what a 0.25-nat shift of the best take would move; a flag for decisions inside the scorer's bfloat16 rounding):

| Arm | Without the line | With the line |
|---|---|---|
| rm1 | 0.052 | 0.026 |
| rmh | 0.053 | 0.035 |
| r0 | 0.043 | 0.047 |
| rph | 0.046 | 0.356 (0.287 to 0.425) |
| rp1 | 0.068 | 0.919 (0.894 to 0.945) |

This is the most important caveat on H1 and H3. rp1's line brings its planner's take-or-gather comparison to within a
0.25-nat shift of switching in 92% of first decisions; rph's in 36%. Without the line, and in the other arms, 3% to 7%
are that close. This is consistent with the premature commitments happening at near-ties that the line creates, where
which way each decision falls depends on predictions to within about a quarter of a nat. (The diagnostic covers all
first decisions, of which 38% are premature; it was not computed on the premature subset.) The run is deterministic and the effect is consistent across
seeds (16 of 16 positive, seed SD 0.065), but the *exact share* of premature commitments (0.38) is not robust to small
changes in the predictions. A scorer with a float32 vocabulary head, which differs from W8c's by a 95th percentile of
about 0.16 nats (timing smoke 2), could move it in either direction. That is not tested here.

**Other pre-specified descriptive quantities.**
- *Strictly settled failing takes* (retries of a failed take and the like) occur at most 0.002 times per episode in any
  arm, with or without the line. The settled route plays no part here, as the design expected.
- *First decisions against the oracle* (natural weights, with the line): 12% (rp1) to 26% (rm1) agree with the
  oracle's exact action. Most of the rest choose a different look or check (50% in rp1, 69% to 74% in the other arms),
  at little cost (regret 0.52 to 0.73 points without the line). The line changes the first action in 66% to 87% of
  episodes in every arm, mostly between near-equivalent information actions.
- *W8c's path line cost* estimates the same quantity as the exact line cost with outcome noise: for rp1 +1.90 (95%
  interval +0.48 to +3.32) against the exact +2.63 (+2.33 to +2.93). The across-seed 95% interval of the exact measure is
  about 4.7 times narrower (computed for this note from the two intervals). This is not comparable with the design's
  "about six times more precise", which refers to per-seed precision; the across-seed interval also includes
  between-seed variance, which exact values do not reduce.
- *Side asymmetry:* rp1's line cost minus rm1's is +2.65 points (+2.28 to +3.03). The design's caveat applies: the
  asymmetry is conditional on a configuration in which the pessimistic side's natural error, deferral, is costless.

**Theory references** (perfect learners of each arm's data, exact policy values, means over seeds).

| Reference | Take-first share in T | Take-first share in L | Regret, natural, points |
|---|---|---|---|
| Goal-free control | 1.00 | 0.00 | 0.00 |
| Perfect learner of rm1 (and of rmh) | 0.145 | 0.00 | 0.20 |
| Perfect learner of rph | 1.00 | 0.00 | 0.00 |
| Perfect learner of rp1 | 1.00 | 0.97 | 4.96 |

The trained rp1 models commit prematurely in 37.9% of L episodes and have a line cost of 2.63 points, between the
perfect learner (97%, 4.96) and nothing; the design simulation's partial learner at DR3's measured fraction 0.83 gave 37%
and 1.92 points on a different episode set (descriptive). The trained anti-informed models differ from their perfect
learners mainly without the line: with the line rm1's planner gathers first in 86.3% of T\*, close to its learner, but
without the line it already does so in 79.2%, whereas the learner's shift is measured against the exact predictor,
which always takes first in T (section 6).

## 8. Beside DR3, W8c, W8d and W8e (descriptive; platforms and studies differ)

**DR3.** DR3 measured the distortion on probes; DR3p measures what it does to a planner. The two scales disagree about
which side matters, and the reason is the planner.
- On DR3's thresholded probe decisions, rm1's distortion had the larger consequence: its aligned line flipped 19.1% of
  unsettled decisions and 46% of certain-success decisions toward failure, while rp1's moved almost no decision across
  0.5. The threshold planner, which also decides at 0.5, behaves the same way here: rm1's take-first share in T\* falls
  by 57 percentage points with the line, and rp1's take-first share in L does not move.
- The value-of-information planner does not threshold at 0.5. It compares taking now with gathering first, and both
  sides of that comparison move with the line. For rm1 they move almost equally, so few take-or-gather decisions change
  (the line still changes which look or check comes first in about two thirds of episodes, as in every arm), and rm1's
  line cost reads "no difference" within ±1.0 point. For rp1 the line favours taking now enough to commit in 38% of L
  episodes, consistent with tipping near-ties (section 7), and that costs regret.
- DR3's settled failures (large in nats, tiny in probability) and the post hoc qualification added to
  `DR3_results.md` after DR3x (exploratory, about fifteen contrasts with uncorrected p-values: the anti-informed retry
  pattern looks like a history-blind offset early in training, then the history-dependent conditional; spread to settled
  retries not supported) concern settled retries. DR3p's planners almost never reach a settled failing take (at most 0.002 per
  episode), so DR3p says nothing new about them.
- DR3 found the model's excess varies with history length 1.4 to 2 times more than the exact conditional does. The
  positive L profile of rp1 (+0.17 nats: the root is raised more than after an empty look) is the planner-level trace of
  a history-varying excess, and W8c's level hybrid carries rp1's cost. This is a description, not an identification.

**W8c (symbolic models, same planners and configuration).**

| Quantity | DR3p (Qwen3-1.7B-Base, LoRA) | W8c symbolic models |
|---|---|---|
| rp1 line cost minus r0's (W8c's D+, here H3), points | +2.50 (+2.21 to +2.79), difference (16 of 16 seeds positive) | +2.0 (+1.7 to +2.3), seeds disagree in sign (29 of 30 positive); difference |
| rm1 line cost minus r0's (W8c's D−, here H4), points | −0.15 (−0.33 to +0.03), seeds disagree in sign; no difference | +0.9 (+0.6 to +1.2), seeds disagree in sign (27 of 30 positive); difference |
| rph line cost minus r0's, points | +0.55 (+0.33 to +0.78), seeds disagree in sign; negligible (unadjusted) | +0.8, difference |
| Per-arm line costs, value-of-information planner, rm1 / rmh / r0 / rph / rp1, points | −0.02 / −0.00 / +0.13 / +0.68 / +2.63 | +0.7 / +0.1 / −0.2 / +0.6 / +1.8 |
| rp1's take-first shift in L | +0.379 | +0.41 |
| rm1's take-first shift in T (all of T) | −0.065 | −0.03 |
| rm1's line cost in stratum T, points | +0.002 | about 6.0 |
| Threshold planner, rm1 line cost, paired configuration | +0.15 | +1.0, difference |

The optimistic side replicates across platforms in sign and in comparable magnitude: the same planner, configuration
and arm give a premature-commitment shift (+0.379 against +0.41) and a line-cost contrast (+2.50 against +2.0) of the
same sign. The two were not formally compared, and the line-cost intervals barely overlap (per-arm rp1 line costs 2.63
against 1.8). The pessimistic side does not replicate: H4's 95% upper limit (+0.03) lies below the whole of W8c's D−
interval (+0.6 to +1.2). W8c's symbolic rm1 models paid through box choice (about 6.0 points in stratum T), and DR3's
rm1 models do not (+0.002). A narrow replication is a boundary condition, not generality. The remaining per-arm
quantities of both studies are in DR3p's automatic report and W8c's results note (section 6); they are not tabulated
side by side here.

**W8d and W8e.** These studied B2's privileged-data models at 1B and 7B, not DR3's coupling arms. W8d found a 7B line
cost (P minus PR, +4.5 points; its S1, under the *threshold* planner in W8's configuration, not the value-of-information
planner in the paired configuration used here) that was attributable. W8e found that counterfactual costs on hopeless (settled) takes were
real, while the settled route as deployed carried under 1 point. DR3p's cost runs through a different route: uncertain
takes, not settled ones, and the isolated uncertain-take hybrid (+2.40) carries nearly all of the deployed line cost
(+2.63). DR3p uses one backbone at one size and says nothing about scale.

## 9. Exploratory: the bridge (pre-specified as descriptive only)

Across the 80 models, the correlation of each model's DR3 excess with its signed commitment shift $S$ is 0.69, and with
its line cost 0.74 (value-of-information planner). Under the threshold planner the correlations are 0.80 and −0.14.
These pool five arms whose doses differ by design, so they mostly restate the between-arm pattern of sections 3 and 4;
within-arm variation in the excess is small. They are not evidence of a within-arm dose response.

## 10. Interpretation

At the level of the arm, which is where the design allows conclusions: the strongly informed coupling causes the task
line to make this value-of-information planner commit to a take where looking first is optimal (H1), and that costs
regret against the optimal planner (H3). The informed-side slopes of commitment and line cost on the dose are positive
(G1, G3); their shape is not determined. The strongly anti-informed coupling's line costs no more than the uncoupled
arm's, within ±1.0 point (H4 "no difference"; the margin is 40% of the H3 effect, so smaller costs are not excluded),
and the anti-informed line-cost slope reads "no difference" within ±0.5 points per nat (G4). Whether the anti-informed
coupling adds deferrals beyond r0's is not determined (H2, G2). So the answer to the owner's question is asymmetric
between the two sides of the coupling, in this configuration only: here the informed side costs and the anti-informed
side does not beyond the margins. The distortion at the queries describes this pattern but does not identify it as the
cause.

Why the anti-informed side stayed quiet is described, not identified, by three pre-specified observations and one post
hoc one.
- At the planner's own queries, rm1's line lowers the seen box now and the same box once certain by nearly the same
  amount (−1.36 and −1.23 nats). The value-of-information planner reads the difference between these, so a large but
  nearly uniform pessimism moves few take-or-gather decisions. This matches the design's third account ("a shift equal
  at the compared histories moves nothing") on the anti-informed side only. The informed side contradicts that account.
  The isolated hybrids add a nuance: rm1's uncertain-take predictions alone would defer about twice as much as the full
  model does (section 7).
- rm1's models do not err in box choice, so W8c's route for pessimism's cost is absent.
- Deferral is costless in this configuration, so the deferral that rm1's line tends to produce (its own shift −0.070,
  seeds disagreeing in sign) does not add regret; rm1's line cost reads "no difference" within ±1.0 point.
- *(Post hoc.)* Without the line, every arm's planner already gathers first in most of T\* (a take-first share of 0.21
  to 0.47 against the oracle's 1.00). rm1's planner tends to gather first even more often than r0's without the line
  (H2's "not attributable" condition, seeds disagreeing in sign), so there was little room left for the line to add
  deferrals beyond r0's. The design's
  power simulation assumed a without-line take-first share in T\* of 0.90 (between-seed SD 0.05); the observed H2 resembles its "symbolic-like" scenario
  (H2 detected with probability 0.12 there).

On the informed side, the premature commitments are consistent with near-ties the line itself creates (92% of rp1's
first decisions are fragile with the line), and the perfect and partial learners show a steep step between fractions 0.5 and 1 of the
excess. So the 38% share and the 2.5-point cost are properties of where DR3's rp1 recipe happens to land (fraction 0.83)
on a steep curve, not stable constants of "optimism".

## 11. What this does and does not show

**What it shows.** Within B's house world in LR1, W8c's paired configuration, W8c's value-of-information planner, and
DR3's Qwen3-1.7B-Base LoRA adapters (seeds 1401 to 1416, every arm competent on DR3's probes):
- the strongly informed coupling causes the line to produce premature commitments (+0.379 of L episodes beyond r0's)
  and regret against the optimal planner (+2.50 points of line cost beyond r0's, +2.30 points of regret with the line).
  Both contrasts are positive in all 16 seeds, and both are attributable by the frozen rule: the same contrasts without
  the line lie inside their margins, although rp1's regret without the line is 0.20 points lower than r0's;
- the strongly anti-informed coupling's line costs no more than r0's line, within ±1.0 point (H4: −0.15, 90% interval
  −0.30 to −0.003); costs below that margin are not excluded;
- the informed-side slopes of commitment and line cost on the dose are positive (G1 +0.230 per nat, G3 +1.53 points per
  nat), with no shape claim;
- under the threshold planner (secondary) the picture reverses in behaviour but not in cost: rm1's line produces many
  deferrals (−0.578 against r0), while the strong arms' line-cost contrasts with r0 read "no difference" within their
  margins (every arm's own threshold line cost lies between +0.04 and +0.15 points).

**What it does not show.**
- That the line makes the anti-informed models defer more than the uncoupled models do (H2, G2: not determined). "Direction
  sets the kind of first decision" is therefore not read.
- The shape of the dose response: all four shape readings are "not determined" under the frozen rule.
- That pessimism is harmless in general. Deferral is costless only in this configuration (one take, two steps, a seen
  object cannot be elsewhere) and only relative to W8c's tie-break. A longer horizon or more takes could make it costly.
- That the exact size of rp1's commitment share is robust: 92% of its first decisions with the line are inside a
  0.25-nat margin.
- Anything about the training's harm beyond showing the line (the line cost is the harm of showing the line), about
  mechanisms inside the model (the distortion table and hybrids describe which predictions carry a decision), about
  other worlds, backbones, recipes, planners or sizes. Nothing about scale.

**What would change the conclusion.**
- *Rescoring with a float32 head* (or perturbing the cached predictions by about 0.25 nats) that moved rp1's commitment
  share far from 0.38, or removed it, would weaken H1 and H3 as quantitative findings. The direction is consistent across
  all 16 seeds, but the run cannot show how robust the size is.
- *A configuration where deferral costs* (more steps, more takes, a different tie-break) could make H4 positive.
- *More seeds* could determine H2 either way. Its 90% interval (−0.069 to +0.014) contains both 0 and the −0.05 margin;
  the seed SD is 0.094.
- *A different recipe that put the learned fraction elsewhere on the steep part of the curve* would change the size of
  the informed effect, possibly a great deal (the 0.5 learner commits in none of L).

## 12. Next steps (suggestions only; nothing here is approved)

- A CPU-only sensitivity check on the archived caches: perturb or round the cached predictions within the scorer's
  precision and recompute rp1's commitment share and line cost. It needs no GPU, and it would say whether the 0.38 is
  stable. It would be post hoc and should be labelled so.
- No further GPU work is needed to answer the primary question as asked. A study of costly deferral would need a
  different configuration, and should be designed only if the owner wants the pessimistic side tested where it can cost.

## 13. Compute and storage

**GPU use.** The main GPU job used 2:37:20 on one H200, 2.622 GPU-h, against a reservation of 3.92 GPU-h (the 3 h 55 min
limit), 67% of it. The two timing smokes used 3:45 and 3:39 of elapsed time, 0.1233 GPU-h; the ledger books them as
0.123 actual and uses 0.1235 (0.0625 + 0.061, rounded per job) in DR3p's final cap. With them DR3p used 2.745 GPU-h by
elapsed time; the ledger's cap is 2.746. The unused 1.30 GPU-h of the main reservation was released.

**Measured per model, against the design's costing.**

| Quantity | Design estimate | Measured |
|---|---|---|
| Scoring rate, W8c's scorer | 700 sequences/s (below both smoke-2 measurements, 854 and 780) | 874 on average (799 to 885 per line), 877 at gate B |
| Scoring per model, 96,000 sequences | about 137 s | about 110 s (54.0 to 60.1 s per line) |
| Whole unit per model | about 147 s | 114 to 121 s, mean 115.3 s |
| Model-hours, 80 models | 3.27 | 2.56 |
| Fixed overhead per job | about 4 min | about 3 min before the first unit (fetch 10.3 s, base load 3.7 s, gate A) |
| Adapter swap | 0.52 s | 0.51 to 0.89 s, mean 0.57 s |
| Storage | about 0.8 GB | 145 MB |
| CPU analysis | about 30 min | 3 min 43 s (tests 2 min 31 s of it) |

The per-model cost came in at 78% of the estimate (115.3 against 147 s) and the GPU job at about 78% of the
estimate before the 1.15 safety factor (2.62 against about 3.34 h). The 700 sequences/s costing was conservative, as
intended; the seed-wise time guard never bound.

## 14. Verification done for this note

- The checksums of `DR3p_metrics.json` and `DR3p_report.md` match `SHA256SUMS` in the archive copy.
- From the raw per-model planner records and the episode and oracle reference files, H1's and H2's 16 per-seed values
  were recomputed independently and match the stored values exactly. The T\* membership was rebuilt from the oracle's
  values for this.
- From the stored per-seed values, the means, 95% and 90% intervals, t-test p-values and the Holm adjustment of H1 to
  H4 were recomputed and match. G1, G2, G3 and H3 were recomputed from the per-model values and match.
- The frozen per-model analysis (`analysis.model_summary`) was rerun on two models (rp1 seed 1407 and rm1 seed 1412;
  about 10 s each, one process). Their line costs and take-first shifts match the stored values exactly. The whole
  analysis was not rerun locally, because it would take about 15 minutes in one process.
- The gate outcomes, scoring checks, unit times and rates were read from `gate.json`, the 80 `run_meta.json` files and
  the job logs.

## 15. Independent review and responses

One independent adversarial reviewer read the frozen design, the frozen analysis code, the archived outputs, the logs,
the ledger and the draft of this note, and recomputed the primary and dose tests from the stored values. Its review is
saved verbatim as [review_DR3p_results_2026-12-13.md](review_DR3p_results_2026-12-13.md). It found every confirmatory
number, reading, condition, prediction score and the outcome-table row correct. It raised four major findings, all in
the interpretive sections and in the framing of the shape readings, plus eleven minor findings and nits. Each was
checked against the metrics file before it was accepted. All are accepted and fixed; none changes a confirmatory reading.

| Finding | Response |
|---|---|
| 1 (major) Isolated-hybrid take-first shifts omitted; the certain-only zero holds by construction | Fixed. Section 7 now tabulates every arm's take-first shifts in T\* and L and its line cost for all six hybrids, beside the model's own. It states that the certain-only hybrid cannot defer by construction, and that the design's expectation for it was mistaken. It also describes the uncertain-only hybrid's larger anti-informed deferral (rm1 −0.137 against the model's −0.070). |
| 2 (major) "This is why" overclaimed the cause of the H2 null | Fixed. Section 6 now gives two descriptive accounts side by side: the small line-induced T profile (pre-specified) and the low take-first baseline without the line (post hoc). It quotes the with-line and without-line shares beside the learner's (86.3% and 79.2% gathering first). Sections 3 and 7 were reworded to match. |
| 3 (major) Section 10's answer was worded at the level of the distortion and carried a shape claim | Fixed. Section 10 now states the answer at the arm level, with the margins (and that the H4 margin is 40% of the H3 effect), and without "only optimism costs", "magnitude decides how much" or a shape claim. "Between rph and rp1" was removed from section 11's list and remains only as the labelled descriptive paragraph in section 4. |
| 4 (major) Shape readings: design text and code disagree; wrong justification; not logged; margin source; missing prefixes | Fixed. Section 4 gives both readings in one table (frozen code: not determined throughout; literal design text: graded for G1 and G3). It cites the power simulation and the tests as the reason the code's rule governs. It names `config.MARGIN_D` and `config.MARGIN_COST` as the margin source, restores the sign-disagreement prefixes, and adds a labelled post hoc note on how the G3 shape depends on the margin. The discrepancy is recorded in the status block. No `DR3p_deviations.md` was created, because nothing was changed. |
| 5 "Few decisions change" | Fixed: "few take-or-gather decisions change", with the note that the line still changes the first information action in about two thirds of episodes, and the margin for the cost. |
| 6 "No effect" claims without a margin | Fixed in sections 5, 6, 10 and 11. The incorrect claim that no arm's threshold line cost is measurable is replaced by the values and readings. |
| 7 Sign disagreement left out | Fixed. Prefixes and counts were added for r0's line cost, the per-arm T\* shifts, H2's without-line contrast and W8c's D+ and D−. |
| 8 Attribution conflated with seed consistency | Fixed in section 11. |
| 9 "About a sixth" rested on one conversion and compared unlike quantities | Fixed. Both versions are given (a sixth to a quarter), the gap is located on the seen box, and the difference in kind between the two seen-box quantities is stated. |
| 10 DR3x cited without its post hoc label | Fixed. The qualification is now cited as the post hoc, exploratory addition to `DR3_results.md`. |
| 11 Precision ratio not like for like | Fixed. The ratio is kept but labelled as across-seed, and stated to be not comparable with the design's per-seed figure. |
| 12 Basis of the W8c and W8d comparisons | Fixed. The comparison now says "same sign, comparable magnitude, not formally compared", that H4's 95% upper limit excludes W8c's D− interval, and that W8d's +4.5 is S1 under the threshold planner in W8's configuration. |
| 13 Pre-specified secondaries omitted or partial | Fixed or pointed to. Per-arm values of the signed composite are added to section 6 and W8c's four hybrids for every arm to section 7 (including rm1's pattern hybrid, +0.433). The per-arm line costs of both studies are given side by side in section 8. The threshold planner's per-arm block and the full side-by-side with W8c are pointed to in the automatic report and W8c's note, not retabulated. |
| 14 Fragility measured on all first decisions, not the premature ones | Fixed: "consistent with", and the scope of the diagnostic is stated. |
| 15 Rounding and wording | Fixed: smoke GPU-h by elapsed time (0.1233) beside the ledger's 0.1235; scoring 54.0 to 60.1 s per line; "percentage points"; the power simulation's 0.90 baseline stated consistently and marked as read for this note. |
