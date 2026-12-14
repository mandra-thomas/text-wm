# Independent methodological review of the DR3p design (research/DR3p, f443173)

Reviewer: an independent, adversarial methodological reviewer, briefed only with the design, the code paths and the context documents. Date: 2026-12-13.

## What was reviewed and how

I read the design note `notes/research/DR3p_design.md` in full. From the code I read `wf/research/dr3p/config.py`, `episodes.py`, `policy.py`, `refs.py`, `analysis.py` and the relevant parts of `lm.py` and `pack.py`, plus `scripts/research/DR3p_power.py` and the committed power outputs (`notes/research/DR3p_power_minimal.json`, `DR3p_power_full.json`). For the planners I read the frozen copies of W8c's `core.py` (tie rule, hybrids, `voi_decide`) and W8's `make_spec`. For context I read addendum 6 and the shared brief with addenda 4 and 5; DR3's results note and the relevant parts of its design; W8c's design (planners, estimands, family, DR accounts) and its results (DR sections); and the summary of W8e's results. On ICE I read the design-simulation output (`dev/design/design.json`) and both timing smokes (`timing/timing.json`, `timing_2/timing.json`). I also read the scratch script that derived the power SDs from W8c's run records (`dr3p_pow_w8c.py`, which is in the session scratchpad, not in the repository).

I ran one small CPU check on the laptop (about 20 s, one process). It built a 60 + 60 stratified LR1 set with the design's own code (`episodes.build`, seed 29031) and computed the exact oracle's policy values (`policy.episode_values`) on the 60 stratum-T episodes. The result: 50 episodes have oracle value 0.8, 7 have value 1.0 and 3 have value 0.0. The natural share of T in that scan was 0.062. No trained model was touched, and nothing was edited, submitted or committed.

Each finding below is rated fatal, major or minor. Each says what is wrong, why it matters and what would fix it. Overall I found nothing fatal to the design's logic: arms are randomised, episodes are shared, and the stratification is pre-treatment. Several major findings must still be fixed before the freeze. Without them, the most likely outcome has no pre-written interpretation, the "direction" test cannot support the claim it is used for, and the power numbers overstate what the confirmatory claims can achieve.

## What the design gets right (so that the findings are read in proportion)

These points held up under scrutiny.
- The arm is assigned at random before training, so arm-to-planning differences are causal.
- Each seed's episodes are shared across arms and across the two task-line roles, so every comparison is paired by episode.
- The stratification is pre-treatment. A stratum is a function of the task and the prefix history only. Because W8's `make_spec` rejects prefixes using the task and history only, the exact posterior inside each stratum is still the true one, and the exact interventional probabilities used for scoring stay valid after stratification.
- Each seed gets its own episode set. Episode-sampling error therefore enters the seed-level variance instead of being a hidden shared component.
- The neutral line ("explore the house") is one of the world's three tasks (`house/world.py`, `TASKS`), so it is in the training distribution and is a fair baseline within each model.
- The value-of-information planner is Bayes-optimal under exact predictions, which gives "regret" a strict meaning.
- The scorer decision follows a rule written before smoke 2 (finding 15).

## Findings

### 1. The code contradicts the design on the version definitions, episode count, H2 margin, default scorer and power scaling (major, blocking)

The design (sections 5, 7, 10 and 11) and the code that would be frozen with it disagree on parameters that decide what runs and how it is read.
- *Episodes per stratum.* The design says $N = 100$ in both versions. `config.N_PER_STRATUM = 150`, and `episodes.build` takes it as its default.
- *Versions.* The design's minimal version is rm1, r0 and rp1 on 10 seeds, and its full version is the five coupling arms on 10 seeds, with r0_LR9 as an optional extension. `config.VERSIONS` instead defines "minimal" as all five coupling arms on 10 seeds and "full" as six arms (including r0_LR9) on 16 seeds.
- *H2 margin.* The design gives H2 a margin of 0.05. `config.MARGIN_SHIFT = 0.03`, and `analysis.MARGINS["H2"]` and the per-arm shift readings use it. The committed power runs therefore used 0.03 while the design text reasons with 0.05 (for example, "a 0.05 margin needs about 25 seeds").
- *Scorer.* The design says DR3p scores with W8c's scorer. `lm.py run` defaults to `--scorer packed`, with a pack check and a per-model fallback. If the default were used and a model's pack check passed, that model would be scored by the packed scorer, which the design rejected.
- *Power scaling.* The power script's docstring says the SDs are "rescaled to DR3p's 150 episodes per stratum". The design says the base values are for 150 episodes and are multiplied by 1.15 for 100. The square root of 150/100 is 1.22, not 1.15 (see finding 6).

Why it matters: if the code were frozen as it stands and launched as "minimal", it would run 50 models of 300 episodes each. At the measured rate of about 1.13 s per episode, plus about 10 s per model, that is about 350 s per model. Inside the 2 h 25 min limit, seed-interleaved, only about 4 complete seeds would finish. Every primary test would then read "not computed", because 8 seeds are needed.

Fix:
- Make `config.py` match the design, or the reverse, before the freeze.
- Make the H2 margin a single number used by the design text, the analysis and the power runs, and rerun the power simulation with it.
- Make `--scorer plain` (W8c's scorer) the only option for `run`, or the default with the packed path refusing to run outside timing mode.
- Write the chosen version into a frozen file (for example in `prep_ok.json` or `gate.json`). The analysis should read the version from there and refuse a `--version` that disagrees. As written, the version is a command-line choice that could be made after data exist, which is a forking path.

### 2. The most likely outcome has no row in the outcome table, and other plausible outcomes are missing (major)

The design's own power table predicts that under its predicted scenario H4 reads "not determined" with probability about 0.70 (minimal) and 0.72 (full). The modal outcome is therefore H1 positive, H2 negative, H3 positive and H4 not determined. The outcome table has no row for this combination:
- row 1 needs H4 "no difference or negligible";
- row 2 needs H4 positive;
- row 3 needs H2 not determined or no difference;
- the last row ("not determined, not computed") sits in the H1 column and says only "as defined in section 7".

Other plausible outcomes also have no interpretation:
- H1 positive with H3 "no difference" or "not determined", meaning the line shifts commitment but measurable regret does not follow. This is quite possible, given that the rp1 learner at fraction 0.5 commits no more than the oracle.
- H3 or H4 negative. A line cost is not a regret and can be negative; W8c's outcome table had such a row.
- H1 positive carried by only one side (finding 3).
- H1 or H2 qualified "not attributable" (only H3 and H4 have a qualifier row).

The prediction scoring also ignores the attributable qualifier for P1 and P2. "Confirmed" can therefore stand beside "not attributable".

Fix:
- Add a row for the modal outcome. A natural reading is that direction sets the kind of first decision and optimism costs regret, while the pessimistic side's regret is not determined at this precision; report its interval against the 0.97-point margin and the stratum-T line cost (finding 4).
- Add rows for "commitment shifts, no regret shown" and for negative line costs.
- Add a catch-all rule: any combination not listed is reported test by test, with no joint interpretation.
- Make P1 and P2 "undecided" when their test carries the "not attributable" qualifier, as P3 already is when the regret condition fails.

### 3. H1 does not test what row 1 of the outcome table concludes from it (major)

H1 is the slope over arms of the signed commitment shift. The signed commitment shift averages the line's shift of the take-first share in the two strata:

$$S = \tfrac12\,(d_L + d_T).$$

Both strata are near a bound for one of the strong arms. In stratum T, rp1's take-first share sits near the ceiling already without the line. In stratum L, rm1's sits near the floor, because the oracle never takes first there. So in practice rp1's value of $S$ is about half of its $d_L$, and rm1's is about half of its $d_T$. H1 is therefore one slope joining two different behaviours measured in two different strata.

In the minimal version the doses are −1.948, 0 and +1.588 nats. The least-squares slope is

$$b = \frac{-1.828\,S_{\text{rm1}} + 0.120\,S_{\text{r0}} + 1.708\,S_{\text{rp1}}}{6.27}.$$

Take the predicted rm1 deferral alone ($d_T = -0.30$, so $S_{\text{rm1}} = -0.15$), with no premature commitment in rp1. Then $b = 0.044$ per nat, more than twice the 0.02 margin. Take rp1's predicted premature commitment alone ($S_{\text{rp1}} = 0.185$). Then $b = 0.050$. Either side alone therefore gives "H1 positive".

Two consequences follow. First, H1 and H2 partly measure the same thing, since both are driven by rm1's $d_T$. Second, the premature-commitment half of account D1 ("optimism makes the planner take before looking") has no confirmatory test of its own. Yet row 1 of the outcome table and P1 read H1 as showing it.

Fix: replace H1 with the mirror image of H2, namely rp1's $d_L$ minus r0's $d_L$ (premature commitments where looking first is optimal). Use a margin in share points, for example 0.05, the same as H2. Read "direction maps onto the kind of error" only if both H1′ and H2 are differences of their predicted sign. Keep the slope of $S$ as a pre-specified secondary, and keep the five-arm monotonicity description. This costs nothing on the GPU and makes the family's tests closer to independent.

### 4. A "deferred commitment" in stratum T is a costless departure set by a tie-break, not a planning error (major)

The design notes (section 3) that the oracle takes first only when information has exactly zero value. Stratum T is therefore exactly the set of episodes where taking now and checking-then-taking are tied for the oracle. The oracle "takes first" there only because W8c's priority rule breaks ties within $10^{-9}$ toward a take. With a look-first priority, stratum T would be close to empty and every "deferral" would count as agreement.

My CPU check also found that about 5% of stratum-T episodes have oracle value 0 (the goal was seen in a box known to be locked, so nothing can succeed) and about 12% have value 1 (seen and checked unlocked). In those episodes nothing at all is at stake.

Three consequences follow.
- *H2 is not a test of a planning error.* A deferral costs nothing in expectation, so it is a behavioural signature, not an error in the owner's sense of "planning errors and regret".
- *H2's sign is set by the history profile of the distortion, not by pessimism as such.* In stratum T the rm1 planner compares the seen-box take now (about 0.385 with the line) with check-then-take, which is about 0.8 times the certain-success prediction after the check. Suppose the line lowered the certain take by the same −1.86 nats as the sighting take: from the neutral 0.77 to about 0.34. Then check-then-take is worth about 0.27, the planner takes at once, and rm1 does not defer. rm1 defers only because DR3's certain-success shift is smaller (0.77 to 0.53, giving about 0.42). So H2 tests whether the line distorts uncertain takes more than certain ones, which is account D3's territory, rather than "pessimism makes the planner look before taking".
- *The margin is narrow relative to scorer precision.* The gap between 0.385 and 0.42 is about 9% in relative terms. A 0.2-nat change in the take's log-odds moves a prediction of 0.385 by about 12%, so bfloat16 rounding of the reply scores (finding 15) can flip these decisions.

Fix:
- Relabel $-d_T$ as "deferral (costless in this configuration)" throughout, including the sub-question 1 wording, P2 and the outcome table, and state the tie-break dependence.
- Exclude stratum-T episodes whose oracle value is 0 or 1 from $d_T$ (or report $d_T$ with and without them), fixed now. They are about 17% of T and carry no decision.
- Pre-specify, as named secondaries with unadjusted readings, the measures of costly pessimistic error that the stratification makes measurable: rm1's line cost in stratum T minus r0's, and the share of "other box" first decisions in T for rm1 minus r0. W8c's symbolic rm1 models cost 6.0 points in T while their take-first shift there was only −0.03. That is exactly the kind of error H2 cannot see.

### 5. The minimal version cannot answer the magnitude question, and in the full version a straight-line slope does not fit the predicted step (major)

In the minimal version, H3 and H4 are two-point slopes: the arm's line cost minus r0's, divided by a fixed dose. They are contrasts rescaled into "points per nat". Any nonzero difference reads as a "slope", so P3's wording "rising with the dose" and the label "magnitude" cannot be supported by the minimal version. In effect, H3 and H4 are then W8c's D+ and D− repeated on a new platform (finding 10).

In the full version the design's own simulation predicts a step: the rph learners cost nothing, and the rp1 learner costs only near the full coupling (fraction 0.5 gives 0, 0.83 gives 0.37, 1 gives 0.97 take-first in L). A least-squares slope over r0, rph and rp1 then does not separate "graded" from "step". Section 10 says the mild arms are there to answer exactly that question.

Fix:
- In the minimal version, name H3 and H4 as strong-arm contrasts. Give their margins in points: 0.79 and 0.97 are what 0.5 points per nat already implies at the strong arms. Remove "rising with the dose" and "magnitude" from P3, P4 and the outcome table for that version, and state that the minimal version tests direction-specific cost at the strong arms only.
- In the full version, keep the slope but add a pre-specified shape reading on the informed side, using rph − r0 and rp1 − rph:
  - *graded* if both are positive differences;
  - *step* if rph − r0 reads no difference and rp1 − rph is a difference;
  - *not determined* otherwise.
  Do the same on the anti-informed side.
- State in the allocation request that the owner's question names magnitude explicitly, and that only the full version (or a version with fewer episodes per model that still includes the mild arms) addresses it.

### 6. The power analysis leaves out the conditions the confirmatory claims depend on, and its SDs have unclear provenance (major)

(a) *The qualifiers are not simulated.* The simulation holds the neutral line's take-first shares at the constants 0.9 and 0.05 and the neutral-line regret at 0 (`DR3p_power.py`, `simulate`). As a result:
- the attributable condition for every test passes by construction, because a 90% interval of zero width always lies inside the margin;
- the regret condition for H3 becomes the same test as H3 itself.

In the real data the neutral-line regret varies by seed. DR3 also found that arms differ slightly without the line: certain-success predictions without the line are 0.77 in rm1 and r0 but 0.84 in rp1. The 0.84 to 0.86 reported for H3 is therefore the probability of the reading "difference", not the probability that P3 is confirmed or that a difference survives unqualified. The 90% interval of a two-point slope of the no-line regret, with a per-seed SD near 1 point and 10 seeds, has a half-width close to the 0.5-per-nat margin. "Not attributable" by imprecision alone is therefore plausible.

(b) *Where the SDs come from.* The table's "base values for 150 episodes" were not produced by any stated rescaling. The rm1 stratum-T SD of 0.10 was measured at about 56 episodes and the rp1 stratum-L SD of 0.16 at about 944, and both were kept roughly as they were. The extra factor of 1.15 for 100 episodes is less than the square root of 1.5, which is 1.22. More importantly, a per-seed SD has two parts:
- episode sampling, which shrinks with the number of episodes;
- true model-to-model heterogeneity between training seeds, which does not.

The design never separates them. It is also not stated whether the SDs of the symbolic platform's path measure transfer to exact policy values on a pretrained LoRA platform. DR3's dose slope had $d_z = 15.9$, which suggests much less seed heterogeneity there. The script that derived the SDs (`dr3p_pow_w8c.py`) is in a scratch folder, not in the repository.

(c) *The predicted scenario sits on a cliff.* H3's power depends on rp1 committing prematurely, which the partial learners show switching on between fraction 0.5 and 0.83. Under the "small" scenario H3's power is 0.07 to 0.08. The power target is met only at one point on a steep curve.

Fix (all CPU, before the freeze):
- Compute the episode-sampling part of every SD directly. Run the exact and partial learners (rp1 at 0.83, rm1 at 0.96) on the actual 10 seeds' stratified sets with exact policy values; their seed-to-seed spread is pure episode sampling. Add a heterogeneity part taken from W8c's records (the observed variance minus its sampling part) as an upper bracket.
- Simulate neutral-line regret and take-first shares with their own noise, and their correlation with the aligned line inside each model. Report the probability that each prediction is confirmed, including the qualifiers.
- Report H3's power over a grid of rp1 $d_L$ values (0, 0.1, 0.2, 0.37, 0.5).
- Commit the SD-derivation script and its output.

### 7. The predictions are hard to falsify, and the primary family barely separates the competing accounts (major)

The design's own null runs show:
- H1 reads "no difference" with probability 0.23 (minimal) or 0.46 (full);
- H2 essentially never reads "no difference" (a 0.05 margin needs about 25 seeds; with the code's 0.03 it needs more);
- H3 reads "no difference" with probability 0.08 to 0.11;
- H4 reads "no difference" with probability about 0.25.

P1 to P3 can therefore be confirmed but rarely falsified, and P4 mostly stays undecided.

In the accounts table, D2, D3 and D5 make the same primary predictions (about 0 for H1 and H2, with H3 and H4 "either" or about 0). D1 and D4 differ only on H4, the weakest test. The primary family can thus detect "something moved" but cannot choose among the accounts it lists.

Fix:
- State these falsification probabilities in section 11.
- Pre-specify, with reading rules, the secondaries that do separate the accounts:
  - the "other box" share in T, rm1 minus r0, separates D2 and D4's "pessimism costs through box choice" from D1;
  - the distortion profile at the planner's own queries (finding 8) separates D3 from D5;
  - the hybrids separate level from pattern.
- If the budget allows, use the seeds-versus-episodes trade in finding 9 to make H2 able to read "no difference".

### 8. The middle link (distortion to decision) can be measured from the saved caches on CPU, but is not planned, and the decomposition cannot represent the decisive route (major)

The owner's question is whether the learned *distortion* causally translates into planning errors. The design measures arm to planning and, rightly, says it does not identify the middle link (section 1). Much of that link can still be measured at no GPU cost, because every query the planner can ask is already in each model's saved cache.

(a) *Distortion at the planner's own queries.* For each model, the line's log-odds shift on the seen-box take at the root of stratum-T episodes, and on the certain take after a check-unlocked branch. Finding 4 shows that the ratio of these two shifts is what decides H2. On stratum L, the shift on unseen-box takes at the root and after an empty look is what decides premature commitment. These are manipulation checks, and the outcome-to-interpretation rows should be conditioned on them. For example, "rm1 does not defer although its certain-take shift is as large as its seen-take shift" is predicted by the arithmetic, whereas "rm1 does not defer although the certain-take shift is much smaller" would be a planner-side surprise.

(b) *The decomposition cannot represent the certain-success route.* W8c's level and pattern hybrids compute the per-history excess over unsettled goal takes only. At the post-check history in stratum T there are no unsettled goal takes: the seen box is certain and the others are settled-failing. The mean excess at that history is therefore 0, and the level hybrid predicts the clipped exact value of 0.98 there. That is the perfect learner's behaviour, not the trained model's 0.53. So the route decomposition cannot attribute H2. In addition, it is computed only for arms whose own line cost is a positive, non-negligible difference, so it is never computed for $d_T$ at all.

Fix:
- Add (a) as a pre-specified descriptive analysis, computed per model from the cache.
- Add an isolated hybrid in the style of W8e: exact predictions everywhere except the model's own predictions on goal takes whose exact success is 1. Compute it with and without the line for every arm, and report its share of $d_T$ as well as of the line cost.
- Compute the four W8c hybrids descriptively for every arm, not only when the line cost reads positive, and keep W8c's reading rule for the reading.
- Until these are in place, word the results at the arm level ("the coupling changes...") rather than "the distortion causes...".

### 9. The split between seeds and episodes should be chosen for information gain, not fixed at 10 seeds by 100 + 100 episodes (major, on information gain rather than validity)

Per-model cost is linear in episodes. If seed heterogeneity is small, as DR3's $d_z = 15.9$ suggests, then seeds and episodes buy precision almost one for one. Seeds additionally buy degrees of freedom, a better-behaved t test and robustness to one odd seed.

H2's only route to falsification ("no difference") needs about 25 seeds at the assumed SDs, and DR3 has 22 usable seeds (1401 to 1422). For the same GPU time, for example 20 seeds with 50 + 50 episodes may serve H2 and H4 better than 10 seeds with 100 + 100. Whether it does depends on the variance split that finding 6 asks for. The argument in section 10 ("two more seeds buy little, so the budget goes to arms") compares 10 with 12 seeds at a fixed episode count. It does not consider the trade with episode count.

Fix: once the CPU variance decomposition of finding 6 exists, choose the number of episodes per stratum and the number of seeds per version to maximise the probability of a determined reading (difference or no difference) across H1′, H2 and H3. Do this before the freeze, from simulation only, and record the choice and its reason in the design.

### 10. The novelty claim against W8c is overstated, and the study is in effect a cross-platform replication; say so (minor)

Section 2 says W8c's episode sets "gave a deferred commitment almost no room to appear". But W8c had 30 seeds of about 56 stratum-T episodes each, about 1,700 in all, against DR3p's 1,000. W8c also reported the split by stratum (rm1 +6.0 points where the oracle takes first) and its secondaries included the per-sign dose slopes. The design itself computed rm1's $d_T$ of −0.03 from W8c's records.

Exact policy values reduce noise but leave the estimand unchanged (finding 13). In the minimal version H3 and H4 are W8c's D+ and D−, rescaled. What is genuinely new is the platform: a pretrained language model whose distortion has a different profile. Its certain successes are distorted, its length gradients are 1.4 to 2 times the exact ones, and it learns 0.96 and 0.83 of the excess rather than 1.00 and 0.69. That is worth knowing. It is a boundary condition across platforms, not a new kind of measurement.

Fix: rewrite "What is new" accordingly. Use W8c's symbolic estimates as the named reference for each prediction, and pre-specify a descriptive comparison with W8c (no test, since recipes and backbones differ). Say explicitly that P4 predicts the opposite of W8c's D− (+0.9, a difference), and why: deferral instead of box-choice error.

### 11. The "same on both sides" part of sub-question 2 has no test, and the answer is partly fixed by the configuration (minor)

Sub-question 2 asks whether the dependence of regret on the size of the distortion is the same on both sides. Nothing in the primary family compares the two sides; the rp1 − rm1 line cost is a secondary with no stated role. Section 3 already says the configuration makes deferral costless, so the configuration largely fixes in advance an asymmetry in regret that runs through deferral.

Fix: pre-specify the per-seed difference of the two sides' slopes or contrasts as a secondary with a reading. Make the outcome table say that any asymmetry found is conditional on a configuration in which the pessimistic side's natural error has no cost.

### 12. The attributable rule needs a stated purpose in a randomised design (minor)

Because arms are randomised, an arm difference in the line's effect is caused by the coupling whatever the arms do without the line. The rule therefore does not protect the causal claim. What it does protect is the attribution to the line's distortion rather than to a different neutral baseline. For example, a different neutral baseline can put an arm nearer to a decision boundary, so that the same distortion crosses more decisions. The wording "not attributable: the arms also differ without the line" is acceptable, but the design should say what it means. Its power should also be simulated (finding 6a).

### 13. "Exact policy value" is the same estimand as W8c's path measure, but the equality is not yet tested, and the threshold planner's "regret" is not a regret (minor)

W8c's path measure is the summed exact success probability of the takes made, along looks drawn from the episode's hidden layout. Averaged over layouts and look noise consistent with the prefix, it equals the exact policy value, provided the episode is drawn from the prior and the prefix rejection depends only on the observed history. `make_spec` satisfies both conditions. So the estimand is the same, with less variance, and after natural re-weighting the population is the same as W8c's.

Three qualifications:
- The two tests that would show the equality (the exact predictor's policy value against W8c's brute-force value, and the path measure averaged over layouts against the policy value) are listed as "still to add". They are the only checks on `policy.value`, which defines every regret in the primary family, so they must exist and pass before the freeze, for both planners.
- With exact values, regret is at least 0 in every episode, not only in expectation. The design should say so.
- For the threshold planner, the analysis's "oracle" is the exact threshold planner (`episode_values(oracle, ..., planner)`), which is not Bayes-optimal. Its "regret" can be negative, and the regret condition in the threshold family does not mean regret against the optimal policy. Word the threshold family accordingly.

### 14. The natural weight is estimated from the stopping rule (minor)

The natural share of stratum T is computed as the number of T candidates over the number of candidates scanned, up to the candidate that filled the slower stratum (`episodes.build`). This is an inverse-sampling estimate, slightly biased upward. Its random variation is tied to the very sets being analysed. The bias is small, about 1% of the share, but there is no reason to carry it.

Fix: compute the share once on CPU from a large independent candidate stream, for example 100,000 episodes of a design seed. Freeze that constant and use it for every natural-weighted quantity, with the per-version pooled estimate reported beside it.

### 15. Scoring with W8c's scorer is the right decision; record its cost and the decision noise it brings (minor)

The rule "use whichever scorer meets the tolerance against W8c's scorer" was fixed before smoke 2, and the tolerance was not loosened afterwards. Neither new scorer met it, so falling back to W8c's scorer is the correct application. It also keeps comparability with DR3's stored scores, which W8c's scorer reproduces with median and 95th-percentile differences of 0.000, and DR3's dose and distortion measurements rest on those scores. I endorse it.

Two notes should be added.
- *Cost.* W8c's scorer runs about 2.5 times slower than the packed one (854 against about 2,100 sequences per second). At the minimal version's size that is roughly 1.2 GPU-hours of the 6-hour pool, and the allocation request should say so.
- *Decision noise.* The bfloat16 head quantises logits in steps of 0.125 to 0.25 nats. Rescoring the same probes reproduces DR3's stored scores with a maximum difference of 0.25 nats, and the float32 head differs at the 95th percentile by 0.16 to 0.23 nats. Finding 4 shows that stratum-T decisions can sit within that distance of the decision boundary. Add a CPU-only fragility diagnostic per arm and role: the share of first decisions that would change if any single reply score moved by 0.25 nats.

### 16. The seed choice, the exclusion of seed 1400 and the reuse of DR3's competence records are acceptable (minor)

Excluding seed 1400 is a selection after treatment, on r0's competence. It removes the whole seed from every arm and was fixed from a record that existed before this design, so it is symmetric across arms and blind to planner outcomes. It changes the estimand slightly, to "seeds whose r0 run passed DR3's competence check". DR3's own complete-competent blocks (22 seeds) matched its primary estimates.

Taking the first 10 seeds in DR3's assignment order is also blind to outcomes. DR3's per-seed probe results were known, but the selection did not use them.

Reusing DR3's competence verdicts unchanged meets the constraint. As a consequence there is no planner-level competence gate, because the observation check is a sensitivity analysis only. That is acceptable, provided the results note says the planner is driven by models certified on probes only.

The timing smokes scored the neutral line of r0 seeds 1400 to 1405 on a separate timing set and ran no planner, so no treatment contrast was seen. Using W8c's run records to derive SDs and the −0.03 shift is a post hoc reading of another study's data, used only for design. It is labelled as such and is fine, once the script is committed (finding 6).

### 17. The runtime comes from a short measurement; add a safeguard against falling below 8 seeds (minor)

The rate of 850 sequences per second for W8c's scorer comes from a single pass of 4,800 sequences on one adapter (5.62 s), extrapolated about 40-fold to 192,000 sequences per model. The extrapolation is supported by the gather scorer's similar rate on 28,800 sequences, twice. The production path (`LMPredictor` via `Cached.prefetch`) may also batch differently from the timing path (`plain_logprobs` with `bs` 384; `LMPredictor`'s default is 128).

Fix: have the gate record the first model's measured scoring rate. Compute in advance the slowest rate at which at least 8 complete seeds still fit the limit; for the minimal version that is roughly 600 sequences per second. Have the job write a flag if the measured rate is below it. This is not a scientific gate, only a record that explains a "not computed" reading if one occurs.

### 18. The design simulation's exact policy values are not yet available, so the predictions rest on noisy path costs (minor)

`design.json` contains no `policy_value` block. The predicted costs in section 8 are W8c path costs on 300 episodes, and the negative values of −0.45 and −0.61 show noise of about half a point. The scenario values feed the power runs.

Fix: rerun `refs.py design` at the code to be frozen, before the freeze. Restate the predicted regrets and line costs as exact policy values, and update the "as predicted" scenario if they move.

### 19. Smaller code points to pass to the implementation review (minor)

- The `episodes.py` docstring says the oracle takes first "in about one episode in ten"; that is LR9's rate, and LR1's is 0.057.
- In a three-arm version, `contrasts()` loops over the mild arms (empty seed lists go into `seed_t`) and computes `S_monotone` over all five arms, so it is always False.
- The per-arm shift readings use a 0.03 margin that the design never states.
- `policy._child` does not update `planner_looks` after a look. This is harmless in the paired configuration, because the threshold planner's second step is a forced take, but the test in finding 13 should cover it.

## Overall verdict

**Freeze after the listed fixes; no redesign is needed.**

The study asks a causal question that the randomised arms answer, on episodes that are new, paired and stratified before treatment, with a planner whose regret is well defined. None of the findings breaks that core. All the fixes are text, analysis code or CPU simulation, and none needs GPU time or any data from DR3p.

Blocking before the freeze:
- **Finding 1:** make the code match the design, freeze the version in a file, and lock the scorer to W8c's.
- **Finding 2:** complete the outcome table, especially the modal outcome.
- **Finding 3:** give the premature-commitment side its own primary test in place of the composite slope, or else restrict what H1 is allowed to conclude.
- **Finding 4:** relabel deferral as costless, exclude episodes with nothing at stake, and pre-specify the stratum-T measures of costly error.
- **Finding 5:** honest wording for the minimal version, and a shape reading for the full version.
- **Finding 6:** redo the power simulation with noisy neutral-line values and a separated variance, and commit its provenance.
- **Finding 13:** the policy-value tests.

Strongly recommended before the freeze, because they decide how much the study can actually tell the owner:
- **Finding 7:** state the falsification probabilities and the secondaries that discriminate the accounts.
- **Finding 8:** the distortion at the planner's queries and the certain-success hybrid; without them the "distortion causally translates" half of the question is answered only at the arm level.
- **Finding 9:** choose seeds versus episodes from the variance decomposition.

The rest are minor and can be handled in the response table.
