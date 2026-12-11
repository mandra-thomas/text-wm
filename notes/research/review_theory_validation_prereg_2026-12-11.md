<!-- Independent methodological review of notes/research/theory_validation_prereg.md (version 1), 2026-12-11, saved verbatim. The response table is in version 2 of the pre-registration, section 5. -->

# Adversarial review: `theory_validation_prereg.md`, before any quantity is computed

## What I did, and what I did not do

I read the pre-registration, the theory note (sections 0, 3.3, 4, 6, 8 and 9) and the noisy-reader code in `scripts/research/theory_sim.py`. From workstream A I read the design note (sections 4.3 and 9 and deviation D-A8), the results note, and `arms.py`, `prep.py`, `policies.py`, `train_wm.py` and `eval_wm.py`. From B I read `B_results.md`, the policy code in `world.py`, the data-building code in `data.py`, and the reference map and `run_metrics` in `B_analysis.py`.

On the archive side I opened the schemas of `support.json`, `weights.json`, `sample.json`, `items_fail.jsonl`, `eval/items.jsonl` and `eval/heldout_steps.jsonl`.

I did **not** compute any match or no-match success rate from the training trajectories. Two kinds of numbers do appear below, and both come only from material that is already public:

- **Decision regions.** These are computed from the per-seed observed values in `A_coreport_posthoc_R5seeds.json` and `A_metrics_frozen_19runs.json`.
- **Back-of-envelope illustrations.** These use numbers already printed in A's frozen design note, section 9.

I also counted how many held-out steps qualify for the eta estimate, without reading their outcomes.

The pre-registration is still untracked in the `research/theory-validation` worktree. Neither `theory_validation_A.py` nor its tests exist yet.

**Overall verdict.** Part A cannot do what section 1 asks of it in its current form, for three reasons:

1. The "blind" cell quantities are already public, close enough to the primary ones to matter.
2. The decision rules make "not determined" close to certain for every primary verdict, and which region each verdict lands in can be worked out today.
3. The primary formula is not the learner the theory note actually simulates, and switching to that learner changes which verdict region V1 lands in.

Part B is honestly labelled post hoc, but its fitting rule is not fair to the accounts it compares.

---

## Fatal

### F1. The cell quantities are not unknown (Status paragraph; section 2.3)

The Status paragraph says no quantity the theory computes from the training data is known yet. That is not true.

- **`support.json`.** A's `data/support.json` was written on 2026-12-04 by `prep.py` and is in the archive. For the seed-1 samples of the privileged arm P, the same-information arm S and the more-exploration arm P′, it holds the unweighted failure rate and count of goal-object and other-object actions in every "verb by determination status" cell (key `goal_object_failure_rate_by_cell`).
- **Almost every object-verb transition is labelled determined.** In `weights.json` the "undetermined" cells for take, move, clean, cool and heat hold between 1 and 22 transitions, against thousands in the determined cells. So "verb by determined" is, in practice, the pre-registration's primary verb-only cell. The file therefore already contains the unweighted seed-1 values of the two success rates of section 2.3: the match rate (actions on the task's object) and the no-match rate (actions on any other object).
- **The design note quotes them.** Section 9 of A's frozen design note, which was read when deviation D-A8 was decided, states the take row outright. Goal-object takes fail 2.4% (P) and 2.3% (S) of the time. Other-object takes fail 99.5% and 99.6%. It also states that "the marginal 'goal-object actions succeed' association is therefore present in both arms at nearly the same strength."
- **The weighted rates follow too.** The primary weighted rates are one line of arithmetic away, using the per-cell weights that the same section quotes: failure weights 1.41, 0.62 and 0.50 for P, S and P′, success weights 0.93, 1.18 and 1.35.

**What to change.** Disclose all of this in the Status paragraph. Drop the claim that V1, V2, V4 and V5 are blind to the cell quantities. Either relabel them "formula fixed after the seed-1 cell rates were public", or move the confirmatory weight to quantities that genuinely have not been read (see M1).

### F2. The primary verdicts can be worked out now, and almost all come out "not determined" (sections 2.5 and 2.6)

The observed values and their seed spread are published. So for each verdict I can compute in advance which predicted values would make it "met" (the 90% interval falls inside the factor-2 band around the prediction) and which would make it "contradicted" (the 99% interval falls outside it). I used the pre-registration's own rules: a delta-method log ratio with Welch degrees of freedom for ratios, and a seed t interval for levels.

| Verdict (observed value) | Standard error of the log, degrees of freedom | "Met" only if the prediction lies in | "Contradicted" only if the prediction lies outside |
|---|---|---|---|
| V1: shift ratio, privileged over same-information (1.97) | 0.245, 5.6 | 1.59 to 2.43 | 0.39 to 10.0 |
| V2: shift ratio, more exploration over privileged (2.12) | 0.251, 5.6 | 1.73 to 2.58 | 0.41 to 11.0 |
| V3: shift ratio, randomized over same-information, five seeds (0.225) | 0.436, 4.5 | never: the 90% half-width, 0.90, exceeds log 2 | 0.017 to 2.9 |
| V3 with the frozen three seeds (0.30) | 0.514, 2.2 | never | 0.002 to 54 |
| V4: same-information nats (1.94) | about 0.09, 4 | 1.16 to 3.1 | 0.63 to 5.8 |
| V5: privileged nats (3.26) | about 0.13, 4 | 2.1 to 4.9 | 0.88 to 11.4 |

**V3 is structurally empty.** It can never be met. Under the floor rule (a predicted ratio below 0.05), contradiction requires the observed ratio's 99% lower bound to exceed 0.10, but that bound is 0.035. So V3 returns "not determined" whatever the cell quantities turn out to be.

**V2 cannot register the exploration result.** The account predicts P′ below P, and the observed ratio is 2.1. The observed ratio's 95% interval, about 1.13 to 4.0, excludes 1. Even so, V2 reads "not determined" unless the predicted ratio is below 0.41. The pre-registration's statement that "if the ratio of mean cell gaps is below 1 and V2 is contradicted, the account cannot produce A's exploration result" therefore almost never triggers. A clear miss of direction would be reported as "not determined".

**The published numbers put V1, V4 and V5 in the "not determined" region too.** The illustration below uses only the take verb and seed 1, with the section 9 numbers. It assumes the section 2.3 mixture formula and the weighted rates.

- The match success rate is about 0.964 (P) and 0.988 (S). The no-match rate is about 0.0033 (P) and 0.0076 (S).
- The cell gap is therefore about 0.96 for P and 0.98 for S. The predicted V1 ratio is about 0.98, which lands in "not determined".
- The cell log ratio is about 5.7 nats for P and 4.9 for S. Both are "not determined" under V5 and V4.

**Rival accounts land in the same region.** The policy-blind null predicts a ratio of 1. A "count" account predicts the ratio of goal-object take counts, 8,539 over 2,680, about 3.2. Both also give "not determined" for V1. So the family cannot tell the account from its competitors.

**What to change.**

- Publish this table in the pre-registration, extended to every verdict, the A2 replication and the secondary analyses, so readers can see what each verdict can and cannot return.
- Replace V2 with a directional test: does the observed P′-over-P log ratio lie on the predicted side of 0?
- Drop V3 from the primary family, or restate it as a level test on the randomized arm alone, if that has power.
- Re-derive the remaining verdicts as tests that have power (M1 and M2).

### F3. The primary formula is not the theory's own noisy reader, and the verdicts depend on that choice ("Why these" in section 2.3)

The pre-registration models a reader whose *prediction* is a mixture: with probability $1-\eta$ it gives the exact answer, and otherwise it gives the cell's success rate. On a determined failure this gives the following success probabilities under the aligned and swapped tasks:

$$\hat p_{\text{aligned}} = \eta\, r_1, \qquad \hat p_{\text{swapped}} = \eta\, r_0.$$

The theory note's noisy reader is different. In `theory_sim.py`, the class `NoisyReader` is Bayes-optimal given a verdict seen through a noisy channel. Its prediction is a posterior in which each true verdict is weighted by its logged count within match or no-match. On a determined failure, in the small-$\eta$ limit, its success odds are proportional to the logged ratio of determined successes to determined failures within the match or no-match class. That has two consequences:

- Its log-odds contrast is a difference of logits, not a difference of logs:

$$\Lambda_{\text{Bayes}} = \operatorname{logit} r_1 - \operatorname{logit} r_0, \qquad \Lambda_{\text{prereg}} = \log r_1 - \log r_0.$$

- Its probability shift is roughly proportional to the match success odds, not to $r_1 - r_0$.

On A's data the match success rate is close to 1, so the two formulas diverge sharply.

- **Log-odds.** Using the same take-verb numbers, the Bayes version predicts about 9.0 nats (P) and 9.3 nats (S), against 5.7 and 4.9 for the mixture. The S value, 9.3, falls in V4's "contradicted" region.
- **V1.** The weighted match success odds are about 26.8 (P) and 80.8 (S). The weights act on the rare goal-object failures, so they move these odds a great deal. The Bayes reader therefore predicts a P-over-S ratio somewhere between about 0.33 in the linear regime and about 1 near saturation. That range straddles the contradiction boundary of 0.39. The mixture predicts about 0.98.

So the class of the verdict depends on a modelling choice that the pre-registration does not derive from the theory note, and that was made while section 9 was public.

**What to change.** Pre-specify both formulations, derived explicitly: the prediction-level mixture and the Bayes noisy reader with its count-weighted posterior. State which one is primary and why, before anything is computed. Report both, under the same rules.

---

## Major

### M1. "Equal reading error across arms" is a substantive assumption, the data already strain it, and a sharper test is available (section 2.6, "V1 to V3 hold the reading-error rate equal")

**The ratio tests are joint tests.** V1 to V3 test the cell model and the assumption that eta, the reading-error rate, is equal across arms, at the same time. A contradiction cannot be attributed to either part.

**Eta already looks unequal.** Each seed draws its own sample of about 54,000 steps, so the cell gap should barely change from seed to seed. Yet the observed shift varies 3.3-fold across privileged seeds, from 0.057 to 0.191. Its coefficient of variation (standard deviation divided by mean) is about 0.46 for P, 0.24 for S and 0.9 for R. Under the account, eta therefore varies severalfold within an arm, and its spread differs between arms.

**Under the mixture, each arm carries its own testable restriction.** The account has one free parameter per arm and makes two observable predictions, so it can be checked inside a single arm, with no assumption about other arms:

$$\frac{p_{\text{swapped}}}{p_{\text{aligned}}} = \frac{r_0}{r_1}.$$

**A cleaner, independent eta exists.** A scored its 292 determined-success items under both the aligned and the swapped task (`eval/items.jsonl`, set `succ`). Under the mixture, those items have

$$p_{\text{swapped}} \approx 1 - \eta\,(1 - r_0),$$

which identifies eta from items other than the failures. The mixture also predicts that the aligned-minus-swapped probability shift on success items is the same $\eta G$ as on failures, which is a sharp test on the same scale. Before using this, check whether the success-item goal effects in the frozen metrics file have been read, and disclose the answer.

**What to change.** Make the primary verdicts the per-arm restriction, on both scales, plus the cross-item-type prediction. Report eta equality across arms as a separate quantity.

### M2. V4 and V5 use a two-sided band where the model implies a one-sided bound (sections 2.3 and 2.5)

When eta varies from item to item, the model's log-odds contrast is never smaller than the cell log ratio:

$$\operatorname{logit}(\eta r_1) - \operatorname{logit}(\eta r_0) \;\ge\; \log r_1 - \log r_0 .$$

The two are close only when $\eta r_1$ is small. That condition fails for many items: P′ flips 27% of items. Observed nats above the cell log ratio are what the model predicts, not a miss.

**What to change.** Either test the bound one-sidedly, or compute the full item-level prediction. In the second option, eta for each item comes from that item's aligned-task probability, the model then predicts the swapped-task probability, and the comparison is made on that.

### M3. The verb-only cell drops object identity and pools absent objects with present ones (section 2.2)

**Where the no-match transitions come from.** A's exploratory component proposes "<type> k" for all 48 vocabulary types and instances 1 to 4 (`policies.py`, `candidate_actions`, the "unseen" pool). These objects are mostly absent from the room, and actions on them nearly always fail. So the no-match rate is set largely by how the exploratory candidate set was designed.

**The evaluation contrast is different.** On the evaluation side, the swapped task names an object that *is* in the room.

**For the randomized arm, the verb-only cell has a nonzero gap by construction.** The match rate there is enriched for informed actions in proportion to how often each object type appears as a goal. This is exactly the theory note's "proxy" route, which it classes as misspecification (source iv). Proposition 5 of the theory note says a learner that keeps object identity has a gap of zero. V3 therefore tests the proxy mechanism, not the theory's population-level claim. Since A's section 11.3 points to a lexical object match as the likely source of R's residual, this matters.

**What to change.** Add a pre-specified "verb by object type" coarsening, or "verb by whether the object was named or seen", that excludes absent-object proposals from the no-match class. Say plainly what each coarsening assumes about the learner.

### M4. Published results already contradict the primary cell (sections 2.2 and 2.7)

The verb-only cell predicts the same effect for every item with the same verb, whatever the item's failure reason. A's published results show large differences by failure reason:

- **Section 11.3.** For the privileged arm on items whose history does not name the object, "contents or open state" (all take actions) gives 6.27 nats, "away from the receptacle" gives 1.50, and "not holding the object" gives 5.08.
- **Section 6.** The items the doubting-reader account predicts positive give 5.14 nats, against 2.96 for the rest.

**What to change.** Pre-specify a within-verb heterogeneity check by failure reason as a falsification test of the primary cell, and say the primary cell already fails it descriptively. Consider a history-feature coarsening, defined for successes as well as failures: whether the agent is at the action's receptacle, whether the receptacle is open, and whether the agent is holding the object, all from `history_facts`.

### M5. The held-out eta estimate (section 2.7, item 2) is close to circular and very small

**Why it is circular.** The estimate is the model's aligned-task false-success probability on goal-object determined failures, divided by the match rate. The predicted shift then simplifies to

$$\hat\eta\,G = \bar p_{\text{held-out}}\left(1 - \frac{r_0}{r_1}\right) \approx \bar p_{\text{held-out}}.$$

The observed shift is about the aligned-task probability on the evaluation items. So the test mostly compares one aligned-task probability with another. It is not independent of the outcome.

**How small it is.** For run P seed 1, the qualifying held-out steps are 38 from the P policy, 19 from the S policy and 110 from the P′ policy. All were chosen by the exploratory component. Only one is a "cool" action, and one or two S steps fall in some verbs.

**What is left open.** The pre-registration does not say which source policy's steps are used, whether to average the ratios or take the ratio of averages, or what to do when a verb has one step.

**What to change.** Replace this with the success-item eta of M1, or drop it.

### M6. Error control is asymmetric and favours the theory (section 2.5)

"Met" uses a 90% interval with no multiplicity correction. "Contradicted" uses a Bonferroni 99% interval. The margin is justified by precision ("cannot resolve a tighter band"). That makes "met" reachable, but it does not make "met" mean anything.

**What to change.**

- Use the same error rate for both claims, for example 98% intervals for both: two one-sided tests at 1% each, Bonferroni over five.
- If "met" is claimed only jointly for V1 to V5, say so; that is an intersection-union test. Correct any individual reading.
- Justify the factor 2 scientifically, by showing that the named competitor accounts fall outside the band (see M7).

### M7. No competitor accounts are run through the same rules

A "met" verdict is evidence for the account only if rival accounts are not also met. Pre-specify, and run through identical rules:

- the policy-blind null: ratio 1, nats 0;
- a goal-action count account: ratios of goal-object action counts, which B's own post hoc "support asymmetry" account echoes;
- an exploration-share account;
- the untrained backbone.

Call the account supported only where it is met and the competitors are not.

### M8. The interval methods do not fit the data (section 2.5)

- **The delta method is poor here.** It is inaccurate for the randomized arm, with a coefficient of variation of about 0.9 and five seeds, and for P′ with three seeds.
- **The prediction is treated as fixed.** Its own per-seed variation is ignored.
- **The analysis is unpaired where pairing exists.** Each R run trains on the P sample of the same seed.

**What to change.** Pre-register a per-seed eta, the observed value divided by that seed's own cell gap, and compare log eta across arms with Welch t, pairing R with P. Alternatively use Fieller intervals. State the scale (log of seed values, or log of the mean) for every verdict; section 2.5 says "stated per verdict", but the table does not state it.

### M9. The reference check in section 2.4 would stop V2

The co-report file contains only the backbone and arms P, S and R. P′ and T are in `A_metrics_frozen_19runs.json` (field `prob_shift_first`; P′ seeds 0.2727, 0.1807, 0.2368). As written, the stop rule halts the analysis for P′. Name a reference file for each arm. Do the same for A2, whose reference file is not named.

### M10. Residual researcher freedom

1. **Support rule.** The support threshold covers only the secondary cells. The verb-only cell has no rule, although the randomized arm's heat, cool and clean match counts could be small.
2. **Post hoc seeds.** R seeds 4 and 5 were added after A's results were read (deviation D-A12). Using them in a confirmatory verdict is outcome-dependent extension. Make the three-seed reading co-primary, or state why it is not.
3. **Match check.** There is no threshold for agreement between the computed match flag and the stored `targets_goal_object` flag. Also check P′, not only P and S.
4. **Floor rule.** For ratios it is internally inconsistent: the band is ±0.05, but the contradiction threshold is 0.10. It also does not say what happens if the same-information arm's cell gap is near zero or negative, which would make the predicted ratio blow up or change sign.
5. **Secondary cells.** No rule says secondary coarsenings cannot rescue a failed primary.
6. **Section 4 misses an outcome.** It has no branch for "all five not determined", the likely result. Add the sentence "the data cannot assess the account quantitatively".

### Part B

**B1 (major). The neutral-line fit is not fair to the mixture accounts.** Under the neutral task line, B's informed component never takes: `informed_dist` only looks or checks under "explore the house". So every neutral-task take in training is exploratory, except in R, whose task lines are redrawn. The neutral sub-distribution therefore has no selection, and an eta fitted there describes how the model reads a different training population from the one that carries the excess. Meanwhile the additive account is fitted directly on the aligned-versus-other unsettled effect.

*What to change:* use one fit domain for every account. Fit on the unsettled probes under all three task lines, predict the settled probes, length bands and types, and keep the neutral fit as secondary. State the task-invariance of eta as an assumption.

**B2 (major). The additive account is built on the model's own neutral log-odds.** It therefore inherits the model's reading errors on settled probes, including R's optimism, while the mixture accounts have to earn them. Its probability predictions also depend on fixing the offset for the other-object task line at 0. That convention suits A's "lift under the aligned task", which was read before the choice. *What to change:* report the symmetric convention, or build the account on the exact reference, as variants.

**B3 (major). Settled-type signs are circular for the account that wins them.** Only the post hoc support account can produce the negative "carried" sign; every other account predicts one common sign across types. The carried sign is the datum that generated the support account. *What to change:* exclude it from any tally. State that retry and locked signs, P5's types and the other arms' types were all read before the note was written, so the type comparison is not a test of any account.

**B4 (major). The comparison rule has little reach and is not an equivalence test.**

- With 2 degrees of freedom the 95% multiplier is 4.30. "Consistent" is reachable only where the half-width is at most the tolerance, and those cells are already known. For example, P's settled effect at LR1 has a half-width of 1.06, so it can never be consistent; the locked type, with a half-width of 0.42, can.
- Requiring the prediction to sit inside the observed interval is not an equivalence test.

*What to change:* list the reachable cells now. Use per-seed paired differences, observed minus predicted (each prediction is fitted per run). Call a cell "within tolerance" only when the 90% interval of that difference lies inside plus or minus the tolerance.

**B5 (minor). Clipping.** The clip to $[10^{-4}, 1-10^{-4}]$ is stated only for the shrinkage account. The exact reader's settled log-odds are minus infinity. The shrinkage parameter is fitted in log-odds and is pulled by the clipped settled targets at about −9.2. Report sensitivity to the clip (for example $10^{-3}$ and $10^{-5}$), or exclude settled probes from the fit.

**B6 (minor). Data checks and reporting.**

- Verify the regenerated training data at commit e740aae against the runs, by hash or counts.
- State that flagged runs are included, and give a without-flags sensitivity check where pairs exist.
- Forbid declaring a "best account", or pre-specify a scoring rule.
- State the number of comparisons: accounts times quantities times arms times generators.

---

## Minor (part A)

- **Freeze.** The code and the planted-effect tests do not exist yet, and the pre-registration is untracked. Freeze all three together with an annotated tag, as the project rule requires.
- **Section 2.7, item 4.** A Spearman correlation over five verbs carries almost no information. Report predicted against observed per verb, with intervals. Also show per-verb values in the primary table, so a pooled mean cannot hide opposite signs.
- **Section 2.7, item 7.** A legitimate-use observation can name both the aligned and the swapped objects. A blind learner of "the observation names the task's object" is not the log-probability of the whole observation. State how such items are handled.
- **Section 2.7, item 8.** Checkpoints are not aligned across arms, because the arms run different numbers of optimizer steps (about 116 for S against 174 for P). Compare checkpoints at matched fractions of training.
- **Section 2.7, item 6.** The A2 replication has three seeds, so its decision regions are likely empty. Compute and state them.
- **bf16 rounding.** Readout logits are rounded to bf16, in steps of 0.06 to 0.125 nats. That matters for the small shifts of R and T. Note it.
- **Match definition.** "Match" ignores the target receptacle that the task names, for example in "put a mug in desk". For move actions a learner could use that cue. Note it as an omitted feature.

---

## Required changes before computing

1. Rewrite the Status paragraph to disclose that the seed-1 goal-object and other-object failure rates by verb and determination status (`support.json`; design note section 9) and the weights (`weights.json`) are public. Relabel V1, V2, V4 and V5 accordingly (F1).
2. Add the full decision-region table for every verdict, A2 included. Drop V3 from the primary family. Make V2 directional (F2).
3. Derive both the prediction-level mixture and the Bayes noisy reader of `theory_sim.py`, pick the primary one with a reason, and report both (F3).
4. Restructure the primary family around the per-arm restriction (aligned against swapped probabilities, on both scales) and the success-item eta, with eta equality reported separately. Treat V4 and V5 as one-sided, or use item-level predictions (M1, M2). Drop or replace the held-out eta (M5).
5. Add an object-identity coarsening and a within-verb, by-failure-reason falsification check (M3, M4).
6. Use the same error rate for "met" and "contradicted". Justify the factor-2 margin by competitor separation. Run the named competitor accounts through the same rules (M6, M7).
7. Use per-seed log-eta or Fieller intervals, pair R with P, and state the scale for every verdict (M8).
8. Name the reference file for P′, T and A2. Close the open choices in M10, items 1 to 6.
9. Part B: give every account a common fit domain (fit on unsettled probes, predict settled ones). Fix the additive account's asymmetry. Exclude the carried sign from scoring. Use per-seed paired differences with interval-within-tolerance. Add a clip sensitivity check. List the reachable cells (B1 to B5).
10. Commit the code and the planted-effect tests with the amended note under an annotated tag before any cell quantity is computed.

**Files I relied on.**

- The pre-registration under review: `/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-research-theoryval/notes/research/theory_validation_prereg.md`
- Already holds the cell rates: `/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive/research_2026-12/A/data/support.json`
- Already holds the loss weights: `/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive/research_2026-12/A/data/weights.json`
- Section 9 quotes the take-verb rates: `/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-research-A/notes/research/A_natural_trajectories_design.md`
- The theory's own noisy reader (`NoisyReader`): `/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-research-theoryval/scripts/research/theory_sim.py`
- Reference values for P′ and T: `/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive/research_2026-12/A/analysis/A_metrics_frozen_19runs.json`
- B's policy under the neutral task line (`informed_dist`): `/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-research-B/wf/research/house/world.py`
- My decision-region script: `/private/tmp/claude-501/s/713173697456/scratchpad/regions.py`
