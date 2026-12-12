# Review of XA (method and code), 2026-12-12

Independent reviewer (fresh general-purpose agent), briefed with the plan and code paths only. Saved verbatim. Responses are in `XA_plan.md`, section 6.

# Adversarial review of XA (plan at 7eeb73a, code at 18ab780)

## How I reviewed it and the overall verdict

I read the plan and all three XA scripts, and compared them with `B2_analysis.py`, `B_analysis.py`, DR's `metrics.py` and the B2, B7Bt and FAM results notes. I ran the test file. I ran the driver once with one seed per cell (output in /private/tmp/claude-501/s/713173697456/scratchpad/xa_smoke1/). I also ran some small checks on the B2 probe file and on single P runs from 1B and 7B (seed 3).

**I found no fatal flaw.** Several pieces of plumbing are sound:

- **Twin pairing.** Every pair id is unique within a world, and each twin has the same settlement type and history length as its settled probe.
- **Own-reference keys.** They match `B2_analysis.B_OWN_REF` and `B_analysis.OWN_REF`.
- **Definitions.** Flips, dissociation, the unsettled excess E and the flag agree with the source code.
- **Formulas.** Cross-entropy minus entropy equals KL, the expected Brier score is correct, and the Shapley parts sum to the total.
- **Seed pairing across backbones.** The results notes confirm the same training data and order for each seed.
- **Cross-check against stored metrics.** Per-run values for OLMo-1B, OLMo-7B, Qwen and DR-scratch match to about 1e-17.

However, several method problems would lead to wrong readings of question 2 (counteraction against suppression) and of the backbone comparisons. There are also two real code defects: one arm of Workstream B is dropped silently, and the test file fails.

## Findings

### 1. Major (method): in LR9 the twin's legitimate goal effect confounds retention and the goal part, and the benchmark for the excess ratio is wrong

This is plan §3, patterns 1 and 2, `XA_analysis.retention` and `seed_value`.

In the B2 probe file, the twin's exact interventional goal effect is 0 in LR1. In LR9 it is about 0.74 to 0.78 nats for every settlement type. The settled exact value is 0 in both worlds. So in LR9, a model that applies the legitimate part correctly and keeps all of the inappropriate part has a raw retention below 1, with no suppression of the inappropriate part.

Write the twin goal effect as the legitimate part plus an excess, $g' = D' + e'$. Under counteraction $g = g'$, and the "excess" ratio the code computes is

$$\frac{g}{g' - D'} = \frac{g'}{e'} > 1,$$

not 1. For 1B P on retry in LR9 that is about $3.43/2.66 \approx 1.29$. The excess ratio equals 1 under a different account: the legitimate route is removed and the inappropriate part is kept.

The default readout averages the two worlds within a seed. That applies to retention, the Shapley split, the slopes and the report tables, so the LR9 confound leaks into every headline number for question 2.

**Fix.** Make LR1 the primary world for question 2. Report LR9 separately with both benchmarks stated (ratio $g'/e'$ under counteraction, 1 under "legitimate route removed"). In LR9, also run the Shapley split against the counterfactual twin goal effect $g' - D'$.

### 2. Major (method): a third account is missing, in which each task line reads the evidence differently because of training exposure; the data already show sign reversals

The plan's identity $g' - g = r^a_i - r^o_i$ says "suppression" is the same thing as "the aligned line registers the evidence more". B2's own results attribute exactly that pattern on carried probes to exposure. P sees 1,300 to 2,300 retakes of carried objects under the naming task line against about 35 under the other line.

The smoke run shows it plainly:

- **Carried.** For 1B P, 99% (LR1) and 100% (LR9) of settled carried items have $g < 0$. The mean settled goal effect is −5.4 and −7.1 nats against twin values of +2.9 and +3.7, so retention is about −1.9.
- **Elsewhere, LR1.** The settled effect exceeds the twin's (1.66 against 1.03), so retention is above 1.

Neither of these fits the plan's two accounts or its outcome rules. Exposure asymmetry between the lines can produce $r^a > r^o$ on retry as well, with no "goal term" involved.

**Fix.** Name this as account E (registration that depends on the line, driven by exposure). Use B2's exposure counts per type and per line (`B2_exposure.py`) as a predictor of $r^a - r^o$ across types and arms. Add outcome categories for reversal ($g < 0$) and amplification ($g > g'$). Treat carried probes as their own case, not as evidence on counteraction against suppression.

### 3. Major (method and code): the item-level slope (pattern 3) has regression artifacts, and the check for readout compression cannot separate the accounts

This is `XA_lib.settled_metrics`, lines 255–259.

**Shared variation between the other and neutral lines.** The gap uses the aligned and other lines; registration uses the neutral line. The other and neutral lines move together strongly: the correlation of the settled other and neutral log-odds is 0.95 for 1B P and 0.76 for 7B P. Any item-specific component the two lines share enters the gap with one sign and $r_i$ with the opposite sign. I planted pure counteraction (mean gap −0.003) with a shared other/neutral component of SD 0.5. The slope of the gap on $r_i$ came out at −0.33, not 0. Because the shared component differs between backbones, the bias differs too, so comparing slopes across backbones is confounded.

**The two-predictor check uses a covariate that sits inside the outcome.** It regresses the gap on $r_i$ and the twin other-line log-odds, which itself appears in the gap with coefficient −1. On 1B P in LR1 the covariate's coefficient is −0.31 with that covariate and −0.03 with the twin neutral line. Readout compression also predicts a positive coefficient on $r_i$ in this regression. So the check cannot tell compression from evidence-scaled suppression.

**Pooled worlds.** The slope is averaged over worlds per seed, but for 1B P it is 0.52 in LR1 and 0.03 in LR9.

**Fix.**
- Use a covariate that is not part of the gap, the twin neutral line. Compression then predicts a coefficient on the twin neutral line equal to minus the coefficient on $r_i$; evidence-scaled suppression predicts 0 for that coefficient.
- Measure each item's registration from the other seeds (leave one seed out) or from the PR arm, which removes shared variation and attenuation.
- Report the slopes per world.

### 4. Major (method): the plan's list of algebraically necessary relations is partly wrong and incomplete

**"Must fall" is conditional.** Write $f(b,g) = \sigma(b+g) - \sigma(b)$. It falls as $b$ falls only when $b < -g/2$, that is, when the twin's midpoint log-odds is below 0. For 1B P on retry in LR9, 45% of twins have a positive midpoint (12% in LR1). Lowering the baseline first *raises* their probability shift.

**Flips can rise.** When the twin's other line is above 0, lowering $b$ can create a flip.

**Other mechanical ties the list omits:**
- The dissociated share requires $\ell_a > 0$, so at a fixed goal effect it is mechanically pulled down by stronger registration.
- On settled probes the exact probability is 0, so KL and log loss reduce to $\text{softplus}(\ell)$. Question 5's settled-probe losses therefore mostly measure registration.
- The Shapley parts depend on which line is the baseline (other line here, neutral line in the flag removal).
- The bound $f \le g/4$ holds only for $g \ge 0$.

**Fix.** State the conditions, add the missing relations, and report the Shapley split with the neutral line as baseline as a sensitivity check.

### 5. Major (method): the cross-backbone comparisons confound backbone with learning rate and test the wrong quantity

**Learning rate.** The rates differ: $10^{-3}$ for OLMo-1B, $10^{-4}$ for OLMo-7B, $3 \times 10^{-4}$ for Qwen (B7Bt and FAM results). Every "7B against 1B" difference, including "registration rises", is a backbone-by-learning-rate difference. The plan's question 1 and pattern 4 never mention this.

**The prediction in pattern 4 is wrong.** Counteraction predicts that the settled goal effect is unchanged across models only if the twin goal effect is also unchanged. `cross_model_decomp`'s "goal part" on settled probes mixes differences in learned twin strength with suppression.

**Fix.** Compare retention and the gap, or take the difference between the settled goal part and the twin goal part.

**Missing within-backbone test.** B2 has `scores_mid.jsonl` for every 1B run (B7Bt and FAM do not). Registration roughly doubles from the midpoint to the end of training, so midpoint against final is a within-seed, within-backbone, within-rate change in evidence strength. The plan does not use it.

### 6. Major (code): B's T arm is dropped silently, and the cross-check hides it

This is `XA_lib.load_scores` line 216 and `XA_analysis.crosscheck` lines 390, 404 and 421.

- **The drop.** B scored T with `tag_mode="tag"`, `query_tag="explore"` (`B_analysis.analyse`). XA keeps only untagged rows, so T is entirely NaN: `n_missing_scores_in_world` = 12,600 per world, every T metric NaN, and the report shows the flag and losses as "n/a".
- **ECE shows 0 instead.** For T the 10-bin reliability gap prints +0.000, because NaN predictions fall into no bin.
- **The cross-check hides it.** It reports B-1B flag `n=24, max_abs_diff 5.6e-17`. Those 24 include T's two NaN differences, which Python's `max()` skips depending on list order.

**Fix.**
- Load T with tag mode "tag" and query tag "explore".
- In the cross-check, use `np.nanmax`, count non-finite differences, and fail on any.
- Print `n_missing_scores_in_world` in the report and stop on unexpected missing scores.
- Make `losses` return NaN when predictions are missing.

### 7. Major (tests): `XA_test.py` fails

Running `python scripts/research/XA_test.py` exits with code 1. `test_pipeline` hits the probe-file SHA guard in `collect` ("probe file … is not B2's"), so "ALL TESTS PASSED" is never printed. The checks for cross-model pairing, world averaging and the report never ran.

When I bypassed the guard in a scratch script (monkeypatched, nothing edited), the pipeline test passed. Even then, nothing exercises:

- an LR9 twin with a positive legitimate effect, or the excess ratio;
- a settled goal effect below 0;
- tagged score rows;
- the B probe format or DR references;
- the cross-check;
- NaN handling.

**Fix.** Make the SHA guard configurable for tests. Add planted LR9 cases that check the benchmarks from finding 1, and a case with tagged rows.

### 8. Major (method and code): the ratio estimators blow up

Retention-by-bin ratios in the smoke run include −501,087 (DR-OLMo r0) and −11.9 (Qwen PRm). Per-seed retention is meaningless where the twin goal effect is about 0.2 to 0.4 nats: PR, S, PRm, Q and r0. A mean of per-seed ratios with a t interval is fragile even for P.

**Fix.** Make the gap ($g' - g$, in nats, with an interval) the primary quantity. Report ratios only where the twin effect is clearly nonzero (P, and DR's ±1 doses), using a Fieller or bootstrap interval on the ratio of seed means.

### 9. Major (DR): the sign convention misreads the negative-dose arms

For rm1 and rmh the twin goal effect is negative. Suppression then gives a negative gap and a negative slope. The plan's "suppression predicts a positive slope", and a flip split that counts only upward flips, would read them backwards. In the smoke run, DR-scratch rm1 has slope −0.63, with a settled effect of −0.66 against a twin effect of −1.87.

**Fix.** Normalise by the sign of the twin effect and use downward flips for negative arms. A cleaner test for DR: regress the settled goal effect on the twin goal effect across the five doses (30 seeds each). Counteraction predicts a slope of 1.

### 10. Minor: some item-level summaries pool the two worlds

`pooled_items`, `rbin_pooled`, the quantiles and `figdata` pool LR1 and LR9, so the 0.77-nat legitimate LR9 twin effect enters the ratios by registration bin. Compute these per world.

### 11. Minor: two flag decompositions do not mean what their labels say

The "flag, all goal removed" variant replaces aligned and other with neutral on open probes too. P's own reference there has a real aligned-minus-neutral coupling of about +2 nats, so the variant *raises* the flag (1B P: 0.079 to 0.255). It does not measure "flag without goal distortion".

The settled-removal variant uses the neutral line as baseline, while the rest of the plan uses the other line.

**Fix.** Remove only the deviation from the own reference, and use one baseline line throughout.

### 12. Minor: the units of the flag correlations

Runs from both worlds are treated as independent, arms are pooled (each with its own reference), and "three backbones|P" pools across backbones, which invites a Simpson's-paradox reading. B has 3 seeds, so a per-arm Spearman correlation rests on 6 non-independent points. Use seed-level values within an arm and world, or describe without correlating.

### 13. Minor: question 4's claim about the neutral reference has an exception

The plan says the neutral line's own reference equals the interventional one for every arm. That is false for B's R arm: R's own neutral reference differs from the interventional one by +1.46 to +1.59 nats on average (B and B2 probe files). It holds for the B2-format arms and for P, S, P5, the mixtures and rand.

### 14. Minor: smaller code points

- XA's competence uses the sighting rule only, without B2's mass and non-finite validity checks. This is harmless here, since no stored run is invalid.
- `flag_metrics` divides by `n` without a guard.
- The plan says "a goal part equal to the whole log-odds change" under planted suppression. That mixes probability and log-odds units; the test actually checks the planted Shapley value, so the wording should match.

## Files

- Plan: /Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-research-XA/notes/research/XA_plan.md
- Code: /Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-research-XA/scripts/research/XA_lib.py, XA_analysis.py, XA_test.py
- Smoke output (one seed per cell): /private/tmp/claude-501/s/713173697456/scratchpad/xa_smoke1/XA_report.md and XA_metrics.json
- Pipeline-test bypass script: /private/tmp/claude-501/s/713173697456/scratchpad/run_pipe.py

I did not edit any repository file, commit or push.
