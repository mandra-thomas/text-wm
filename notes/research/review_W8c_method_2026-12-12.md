# Review of W8c design: methodological (2026-12-12)

**Reviewer brief.** This is an independent, adversarial methodological review of `notes/research/W8c_design.md` at commit e8c00ca on branch `research/W8c`. I read the shared brief and addenda 1 to 4; W8's planner design and results; W8b's design and results; B2's, DR's (design and results) and DK's results notes; and the code in `wf/research/w8c/` (core, sim, analysis, gate, lm, sym), `pace/research/W8c_*` and `scripts/research/W8c_dev_*.py`. I edited no project file.

**My own check.** To test the design's account of *why* the two planners differ, I ran a small CPU route decomposition with the design's own code. It used exact predictors and perfect learners only, no trained model. The episodes came from fresh design-type seeds 91234 to 91236, which match no model's episode set, and there were 200 to 400 episodes per cell, so the numbers are approximate. The scripts are in `/private/tmp/claude-501/s/713173697456/scratchpad/w8c_methrev/` (`route.py`, `route2.py`, `uni.py`). Nothing in this check touches treatment outcomes.

## Summary verdict

Several parts of the design are sound:
- the pairing by episode and by training seed;
- the training seed as the unit of replication;
- the absence of model selection;
- the oracle and goal-free premise checks;
- the regret property of the value-of-information planner.

I checked the pre-freeze GPU job's script. Its planner throughput was measured on the untrained base model, and the adapters only rescored probes, so I found no leakage of treatment outcomes. I also confirmed that the value-of-information planner is nearly immune to a uniform log-odds shift even with noise: a +2-nat shift with 1 nat of noise cost +0.3 ± 0.2 points, against +4.9 for the threshold planner.

The three primary questions are answerable as designed:
- whether the line cost survives a different planner;
- whether the privileged-data models (P) differ from the matched-action replayed models (PR);
- whether the coupling arms of DR cost the planner.

What is **not** answerable as designed is the design's central interpretive claim, that O2 and O3 reveal whether the task line's distortion is a "level" shift or a "ranking/observation" distortion. My decomposition shows that the mechanism the design attributes to explanation II is not where the perfect learner's cost comes from (finding 1). Beyond that, the comparator-competence and "attributable" rules of W8 and W8b were silently dropped. The DR "direction" reading is largely fixed in advance by the configuration. And several outcome rows overclaim.

---

## FATAL

### 1. The planner contrast does not separate "level" from "ranking/observations". The mechanism given for explanation II is contradicted by the design's own perfect learner.

**Where:** §3 point 2; §5 (explanations I and II); §7 rows for O2 and O3; §8 "A new route for P" and "The layers of section 9 decide between I and II"; §9 layer 2.

**The claim.** The design says the value-of-information planner ignores a level shift, and that it pays for explanation II through look predictions ("it stops looking"), a route the threshold planner never sees. From this:
- O2 positive is read as "the line distorts the model's ranking, not only its level";
- O3 negative is read as "the distortion is relative (settled against unsettled boxes, or looks)".

**What the value-of-information planner actually compares.** At the first decision in the paired configuration, it weighs taking from box $b$ now against looking into box $c$ and then taking:

$$\hat p(\text{success}\mid h,\text{take } b) \quad\text{against}\quad \sum_o \hat p(o\mid h,\text{look } c)\,\max_{b'} \hat p\bigl(\text{success}\mid h\cdot(\text{look } c, o),\text{take } b'\bigr).$$

The two sides are take predictions at *different histories*: now, and after a hypothetical look. Suppose the model adds a log-odds shift $\delta(h)$ to every unsettled take.
- If $\delta(h)$ is the same at every history, the comparison is roughly preserved, because probabilities are small. This is the design's "immunity to level shifts".
- If $\delta(h)$ varies with the history, the comparison moves. A privileged player's data teach exactly that kind of variation: having looked without taking is evidence the goal cannot be taken (W8 §6, lesson 4).

**Route decomposition for B's privileged learner (LR9, paired configuration).** Each row gives the cost against the oracle in points, with paired standard errors of about 1 point.

| Predictor | Value-of-information planner | Threshold planner |
|---|---|---|
| Perfect learner of P's data | 7.1 to 7.2 | 5.3 to 6.0 |
| Learner's take predictions, with exact looks and checks | 6.9 | 5.3 |
| Exact takes, with the learner's look and check predictions | 0.5 | 0.0 |
| The learner's within-history pattern only (each history's mean excess over unsettled boxes removed) | 0.0 | 0.0 |
| The exact pattern plus the learner's per-history level only | 6.8 | 6.0 |

The value-of-information planner's cost for P's learner therefore comes almost entirely from **a level of excess on takes that differs between the histories the planner compares**. Two things contribute almost nothing:
- the ranking of boxes within a history, which costs 0.0;
- the look predictions, which cost 0.5.

The threshold planner pays for the same per-history level. So the axis that separates the planners is a shift *constant across histories* against one that *varies with the history*. It is not "level against ranking/observations".

**DR's informed learner gives the same picture.** For DR's strongly informed arm (rp1, LR1), the perfect learner costs 4.7. Its takes alone cost 2.1, its looks alone 0.07, and the rest is their interaction.

**What follows:**
- **O2 positive** does not show a ranking distortion. A rank-preserving but history-dependent miscalibration produces it.
- **W8's recalibration result** used a two-parameter monotone map, which keeps the ranking. That result does not imply a constant shift across histories, so explanation I's basis is weaker than stated.
- **The planned layer-2 discriminator** ("P's look error is more negative with the line than without it") targets a route worth about 0.5 points for the perfect learner. It cannot decide between I and II.
- **The O3 rows** ("largely a level shift" and "relative ... or looks") are mislabelled. They are also confounded with noise sensitivity (finding 3).

**Fix.** The fix is cheap and needs no extra GPU time.
1. **Restate the explanations along the axes the planners actually discriminate:**
   - I: a log-odds shift constant across histories;
   - IIh: a shift that varies with the history, especially falling after looks;
   - IIr: within-history ranking, such as settled against unsettled boxes;
   - IIo: look and check predictions.
2. **Pre-specify a route decomposition** on each model's own predictions, replaying both planners on the same episodes with four hybrid predictors:
   - the model's takes with exact looks and checks;
   - exact takes with the model's looks and checks;
   - the model's takes with each history's mean excess removed;
   - the exact pattern plus the model's per-history mean excess.
3. **This is free.** In the paired configuration, the first decision's tree expands every look and check outcome. So every history any hybrid planner can reach at step 2 is already in the model's cache. The only requirement is to save the cache (query key to outcome distribution) explicitly. At present only prompt hashes and log-probabilities are logged (`lm.py`, line 109).
4. **Make the decomposition the pre-specified basis for the I/II reading,** with a numerical rule. One example: call a model's cost "history-varying level" if the per-history-level hybrid recovers at least two thirds of its value-of-information line cost.
5. **Replace or retitle O3's interpretation** accordingly.
6. **Correct §8's "new route for P" paragraph.**

---

## SHOULD-FIX

### 2. The comparator-competence and "attributable" rules of W8 and W8b were dropped from O1 and O2.

**Where:** §6 "Seed inclusion"; `analysis.py`, `primary()`.

**What the earlier studies required.**
- W8 read T1 (P against PR) as an information effect only if PR planned competently: a 95% upper bound of at most 5 points against the exact planner.
- W8b required the comparator to be competent, and called a difference "attributable" only if the gap *without* the line lay within ±2 points.

**What W8c does instead.** It keeps neither rule: "Nothing else excludes a seed". PR seed 8 enters the primary tests although its failure of B2's dynamics check is known in advance. That check asks whether a look that showed the object predicts success. The value-of-information planner leans on exactly that skill, because it values a look through the take predictions *after* a hypothetical sighting.

**Why it matters.**
- **An incompetent PR seed** can have a near-zero or erratic line cost. That either makes P − PR equal P's own cost or inflates the spread between seeds, which is how W8's T1 became "not determined".
- **Without the attributable condition,** a P − PR difference could come from P and PR differing without the line.

**Fix.**
- Restore W8b's comparator rule, computed on runs without the line, or base the primary on seeds in which both models pass B2's frozen dynamics check. Either choice is fixed now from data that predate W8c, and the other becomes the sensitivity analysis.
- Restore the attributable condition for O1 and O2: the 90% interval of the gap without the line must lie within ±2 points.
- Add the analogous condition for O3: each planner's cost without the line, against its *own* oracle, within ±2 points.

### 3. O3 is confounded by the planners' unequal sensitivity to random error and to the prompt without the line.

**Where:** §6 (O3); Table B.

**The confound.** One nat of random error costs the value-of-information planner 5.9 points but the threshold planner 2.8 (Table B). The line cost is a difference between two prompts, the task line and "explore the house". The model may be noisier on one of them, for example because explore episodes are fewer or behave differently in P's data. If so, the value-of-information planner's line cost moves for reasons unrelated to any line-induced distortion. Noisier predictions without the line shrink that planner's line cost and push O3 positive, which the design reads as "level".

**Fix.**
- Report each model's cost against the oracle with and without the line, under both planners.
- Report the dispersion of each prompt's log-odds error, measured against the role-matched exact value (finding 5).
- Condition O3's reading on the no-line condition of finding 2.
- Base the I/II reading on the route decomposition of finding 1, not on O3 alone.

### 4. O2's "no difference" reading and the planner comparison confuse planner with configuration.

**Where:** §6 (O1 against O2); §7 row "O2 no difference".

**The confound.** O1 uses W8's configuration (three planner steps, two takes); O2 uses the paired configuration (two steps, one take). The row "O2 no difference: the harm is specific to threshold-like decision rules" needs a P − PR difference for the *threshold* planner in the *same* paired configuration. That contrast is only secondary (`lm|thr_voi|P-PR`). Without it, a null O2 could mean the harm is specific to W8's configuration. In that configuration the settled route carries 25% consequence, against 9% in the paired one.

**Fix.** Either put the threshold planner's P − PR on the paired configuration into the family in place of O1, or make O2's "no difference" reading conditional on that contrast being a difference. O1 is the near-predetermined replication: W8 and W8b put P's line cost at +5.6 and +5.5, and W8b's descriptive P − PR was +5.1. It can be kept as a stated replication.

### 5. Layer 2 (prediction error) measures the run without the line against the wrong reference.

**Where:** `core.py`, `root_diagnostics`, lines 374 to 375; §9 layer 2.

**The bias.** The exact references are always computed under the aligned task line. In LR9, the generator without the line ("explore the house") has the goal present with probability 0.5, against 0.9 with the line. So the "error without the line" includes a legitimate prior difference. At a box with no information, the exact success probability is $0.9\cdot\tfrac16\cdot0.8 = 0.12$ with the line and $0.5\cdot\tfrac16\cdot0.8 \approx 0.067$ without it. That makes the no-line open-take error about 0.65 nats more negative before the model does anything wrong. The look error is biased the same way.

This biases exactly the comparison the design uses to decide between I and II ("look error more negative with the line than without it"), and it biases against II. It does not affect DR, because in LR1 the two priors are equal.

**Fix.** Compute the errors without the line against the goal-free exact distribution (task line 2), and report both references. Also pre-specify the statistic and threshold of any rule that uses the layers. At present §8 says the layers "decide" between I and II but gives no rule.

### 6. The DR "direction" reading is largely fixed in advance by the configuration.

**Where:** §7 rows "One positive, the other no difference" and "D+ and D− both no difference"; §8 predictions for D−.

**Why the outcome is predictable.** In LR1's paired configuration, the oracle looks first in 95% of episodes (Table A notes). Pessimism (the anti-informed arm rm1) pushes the planner toward looking, which it already does. It can therefore cost only in the roughly 5% of episodes where the oracle takes at once. The margin then makes the reading close to certain. Thirty seeds at about 0.9 points of sampling error per seed, judged against a ±2-point margin, will almost always give "no difference".

So the row "the direction of the distortion, not only its size, decides whether it reaches decisions (explanation V)" would be a property of this configuration's base rate, not of the direction of the distortion.

The same holds for the threshold planner on DR: it is predicted to cost 0 for every arm because "no DR learner's prediction crosses 0.5 in LR1". That makes it a planner-specific insensitivity check, not a bridge test.

**Fix.**
- Reword the rows to "in this configuration, where the optimal planner already looks first in 95% of episodes".
- Pre-specify a stratified secondary: line cost in episodes where the oracle takes first, against those where it looks first. Only the first stratum lets pessimism cost.
- Consider adding the value-of-information planner on W8's configuration for the symbolic models only. §11 says this is affordable on CPU, and it would show whether the asymmetry survives a different horizon.

### 7. The D+ prediction rests on the wrong quantity.

**Where:** §8 predictions, row D+ ("below the perfect learner's 4.5, since DR's rp1 models learned about 0.7 of the exact excess on open probes").

**Why.** Finding 1 shows that the value-of-information cost runs through how the take excess *varies across histories*, plus its interaction with looks, not through its mean size. DR found that trained models' informed-side excess falls with history length faster than the exact value: a slope of −0.195 per step against −0.080. That is precisely the dimension this planner pays for. Trained rp1 models could therefore cost as much as the perfect learner, or more. The prediction "below 4.5" is not derived from the right quantity.

**Fix.**
- Derive the prediction from a simulated partial learner that interpolates exact and learner log-odds at the measured fraction, with DR's measured history slope.
- In the bridge regression, add each model's history slope of the excess, and its look error at the planner's own queries, as predictors beside the excess on open probes and the goal effect on settled retries.

### 8. Line cost is described as "the harm of the line-induced distortion alone", which overclaims.

**Where:** §3 point 1 ("any model's line cost is the harm of the line-induced distortion alone; nothing legitimate is lost by dropping the line").

**Why it overclaims.** This is true for exact predictors. For a learned model, dropping the line moves the query into the "explore the house" regime. That regime has its own learned errors: W8 found P's no-line uncertain takes 0.9 to 1.4 nats below the exact value, partly the prior effect of finding 5. The line cost is therefore the cost of the distortion with the line *minus* the cost of the model's errors without it. It can be negative.

**Fix.** Reword the claim, and report the cost without the line against the goal-free exact planner for every arm. The analysis computes `cost_without`, but the design does not interpret it.

### 9. The outcome table is incomplete and some rows overclaim.

**Where:** §7.

**Missing rows:**
- O1 negative;
- O2 negative (PR pays more);
- the combinations of O2 and O3, which together are what would discriminate I from II;
- D+ or D− negative (the line *helps* relative to r0, which is possible because a line cost is not a regret);
- "not computed" and "not interpretable" for O2 and O3;
- the "difference, within the margin: negligible" reading. It exists in code (`analysis.py`, lines 245 to 246) and in §8, but not in §6's list of readings or in §7.

**Overclaims:**
- "O3 positive: ... largely a level shift" (finding 1);
- "D+ positive: ... costs an optimal planner". The planner is optimal only with exact predictions.
- "O2 no difference: the harm is specific to threshold-like decision rules" (finding 4).

**Fix.** Add a joint O2 × O3 table, with each cell mapped to the restated explanations of finding 1, and the missing rows. Define "negligible" in §6.

### 10. The margin is borrowed from another configuration.

**Where:** §6 readings and the margin.

**The problem.** The ±2-point margin is W8's: the cost of a perfect learner of R's data in W8's configuration. In the paired configuration the oracle succeeds in 32.6% of episodes (LR9) and 16.7% (LR1). The perfect learners' costs are 7.4 (P) and 4.5 (rp1). So 2 points is 27% to 44% of the effect of interest, and it makes "no difference" easy in LR1.

**Fix.** Justify a margin for each configuration, for example a fixed fraction of the relevant perfect learner's cost, or 1 point for LR1 given 30 seeds. Fix it now.

### 11. The DR bridge tests "magnitude" only in exploratory analyses, with a linear model for a threshold-like response.

**Where:** §6 (D+ and D− use 2 of the 5 arms); the exploratory regression.

**The problem.** The owner asked about magnitude and direction. The primary tests compare only the two extreme arms with r0, so the mild arms enter only as secondary contrasts. The line cost is likely a step function of the distortion (W8, lesson 1: cost appears only once a decision point is crossed). Pearson correlations and linear slopes against the excess will then mislead.

**Fix.**
- Pre-specify a secondary dose-response test: a slope of line cost on the coupling for each sign, computed per seed and tested over seeds.
- Report the smallest distortion that flips the first decision, from planted, history-varying shifts.

### 12. The run order risks losing the informative tests to the time limit.

**Where:** §10; `pace/research/W8c_runlist.txt`.

**The risk.** The GPU job runs W8's configuration for all 24 models first. That gives O1, the most predictable test. The paired configuration for O2 and O3 follows seed by seed. The estimate is 3.6 hours against a 4 h 05 min stop. The adapter overhead was assumed at 20% and never measured inside the planner loop, because the planner was timed on the base model. If the job runs slower, seeds 11 to 14 of O2 and O3 drop, and fewer than 9 seeds gives "not computed".

**Fix.** Run the paired configuration first, or interleave the two by seed. Either merge each adapter before scoring, or time the adapter on the probe rescoring that job 7703994 already ran.

### 13. "DR's models" depends on an optional node pin.

**Where:** §4 (the symbolic job is "pinned to DR's node type"); `W8c_submit_chain.sh`, line 18.

**The problem.** The pin applies only if `SYM_CONSTRAINT` is set. On the Intel nodes, rp1 seed 0 did not reproduce: median difference 0.25 nats, correlation 0.95.

**Fix.** Make the constraint mandatory, or else describe the bridge as "DR's recipe, retrained", not "DR's models". In fairness, the bridge itself is internally consistent either way, because the excess is recomputed from the retrained model's own scores (`analysis.py`, `dr_distortion`).

---

## MINOR

### 14. The observation check is badly calibrated for checks.

**Where:** `lm.py`, lines 142 to 159.

For checks, the history-ignoring constant (lock probability about 0.2) is nearly the exact answer at most histories. So "better than the constant" is a fragile bar: a competent model can fail it on rounding, or pass it trivially. Use separate criteria, for example the divergence relative to the untrained base model, or a criterion on looks only.

### 15. The power analysis rests on thin variance estimates.

The spread between seeds comes from three of W8b's seeds, and those were threshold-planner runs. The per-episode spread for the value-of-information planner comes from exact and planted predictors, which probably understate how often real models change decisions. State these assumptions, and add a sign-flip permutation test as a robustness sensitivity. A single outlying PR seed can dominate a $t$ test on 12 seeds.

### 16. In the paired configuration the value-of-information planner is a one-step rule.

With two steps and one take, it is a myopic value-of-information rule: take now, or one look or check and then take. The two planners also differ in *where* they look, since the threshold planner always looks into the lowest-numbered box. Say both explicitly.

The single take also mutes the retry route that B2 found (consequence 9% against 25%). B2's settled-retry finding is therefore barely exercised by O2 and O3.

### 17. The 7B charge is answered only for B7Bt.

W8LM's off-the-shelf Qwen3-8B, with stated rules, cannot answer P − PR. It could, however, test planner dependence at a larger scale. State why it was not used. About 1.2 GPU-hours remain under the cap.

### 18. LR1 exposure is not gated.

The gate reads only B2's references. The DR primary tests run on LR1 episode sets whose exposure, on the routes that matter, is never checked or reported in the gate. At least report it.

### 19. The calibration diagnostic is under-used.

It recalibrates takes only. Under both planners, "calibration removes the threshold planner's cost but not the value-of-information planner's" would itself point to a history-varying level or the look route. Pre-specify this reading.

### 20. Some tests in the family are near-certain.

O1 is near-certain positive and D− near-certain null. This is acceptable for Holm, but say which readings are expected, so that they are not presented as discoveries.

### 21. D+ and D− difference against r0, which adds noise.

Differencing each arm against r0 adds r0's sampling noise, although r0's expected line cost is 0 by construction. The arm's own line cost tested against zero is in the secondaries. That is fine, but say why the difference was chosen as primary.

---

## Leakage and outcome-dependence check

I found no use of treatment outcomes before the freeze:
- **Planner throughput** (`scripts/research/W8c_dev_gpu.py`) was measured on the untrained base model.
- **The adapters** only rescored probes.
- **The DR reproduction check** (`W8c_dev_repro.py`) runs no planner.
- **The design simulation** uses exact, perfect-learner and planted predictors only.
- **Seeds, episode counts, stop time and run order** are fixed and independent of results.
- **Episode-set bases** do not overlap W8's or W8b's.

The configuration and the predictions were, however, chosen knowing the probe-level distortions of B2 and DR, and the paired configuration's properties (D− null, level immunity) shape the readings. The design discloses that it is post hoc. Its O2 and O3 predictions are stated conditionally ("positive under II, about 0 under I") rather than committed, which is acceptable only once the joint outcome table of finding 9 exists.

## Priority of fixes before the freeze

1. **Finding 1.** Restate the explanations, save each model's per-query cache, and pre-specify the hybrid-predictor route decomposition with a rule.
2. **Findings 2 and 3.** Restore the comparator-competence and attributable conditions, including the no-line condition for O3.
3. **Finding 5.** Use the role-matched exact reference in layer 2.
4. **Findings 4, 6, 7 and 9.** Make O2 conditional on the threshold planner's P − PR in the same configuration; reword the D− and direction rows and add the stratified secondary; rederive D+'s prediction; complete the joint outcome table.
5. **Findings 10 to 13.** Margin for each configuration, a dose-response secondary, run order, and a mandatory node pin.
