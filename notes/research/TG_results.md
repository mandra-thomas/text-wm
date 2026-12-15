# TG results: whose object is coupled, and whether inverse-propensity weighting removes the learned shortcut (2026-12-15)

**Status.** Run of the design frozen at `research-TG-design-frozen-2026-12-14` (dd65cc0; [TG_design.md](TG_design.md),
copied here unchanged from that tag; its "DRAFT" header was never edited, the tag is the freeze). The three primary tests
and the readings built on them were fixed before any TG model existed. The study itself was designed after earlier
house-world results had been read. Sections 1 to 5 report the frozen analysis exactly as it was computed on the cluster.
Section 6 is **post hoc** and descriptive. Files: [PB_AN_analysis/TG/](PB_AN_analysis/TG/).

**Short version.**

- Fine-tuning Qwen3-1.7B-Base on a player whose choices leak hidden information makes the model lean on the task line
  beyond what the evidence justifies. This does not need the coupled object to be the one the task names. When the *other*
  object is coupled the model learns 0.89 of the exact excess, against 0.81 for the named object. The difference (−0.079) was
  not predicted, and has the opposite sign to an account in which the named object is privileged.
- Training on the same biased episodes with exact inverse-propensity weights brings the *average* task dependence to within the
  fixed margin of a model trained on unbiased data. Its error for an uninformed actor is also within the margin, though
  higher: 0.020 against 0.013 nats.
- Post hoc: where the task line is honest evidence, the weighted model keeps on average 86% of the exact effect. Its excess log
  loss against the exact target falls about fivefold from the naive model's, and its excess Brier score sevenfold.
- Post hoc: **selective correction on uncertain outcomes is not shown.** Scaling the naive model's whole task effect down by one
  factor, borrowed from the weighted model, does as well there. A model trained on unbiased data does not beat such scaling
  either, so the weighting is about as selective as unbiased training, and both are only half as selective as an exact learner.
- Post hoc: on outcomes the history already settles, the weighting clearly changes three of five kinds (object carried, object
  seen elsewhere, certain success). For failed retries and locked boxes a change is not determined. Only on certain successes is
  the change visible in probability (the task line moves the prediction by 0.039 instead of 0.092).

## 1. What was done

**The world.** A small simulated house has six boxes. A key and a coin may each be hidden in a box, and boxes may be locked.
An episode starts with a task line ("find the key", "find the coin" or "explore the house"), followed by six actions (look in
a box, check its lock, take an object from it) and their replies. The model is trained to predict the replies. It is then
asked for the probability that a given take succeeds, under a task line that names the queried object (*aligned*) and one
that names the other object (*other*). The **goal effect** is the aligned minus the other log-odds of success. Log-odds are in natural units (*nats*): +0.69
doubles the odds. A *probe* is one fixed history plus one take, scored under each task line. It is *uncertain* if the history
leaves the outcome open and *settled* if the history decides it.

**Two versions of the world.** In the first (LR1) the task line says nothing about where things are, so the correct goal
effect is zero. In the second (LR9) the task line is honest evidence: a named object is in the house with probability 0.9
rather than 0.5. There the correct goal effect averages 0.480 nats over the uncertain probes. This part is *legitimate*.

**The players.** Every player picks each of the 24 actions with probability 1/24 at every visible history, so their
visible behaviour is the same. They differ in whether the choice of a certain take is *coupled* to its success, as it
would be for a player that can see the hidden layout. The coupling multiplies the odds of success, given that the take was
chosen, by eight. A model trained on such episodes learns that the choice itself is good news. That is right for the player
who made the choice and wrong for anyone who chooses without seeing the layout. The part of the goal effect beyond the
legitimate part is the **excess**. A perfect learner of the coupled data would show an excess of 1.588 nats in LR1 and 1.814 in
LR9.

DR and DR3, named below, are two earlier studies of the same couplings in the same house. DR used the small from-scratch model,
DR3 used Qwen. Their stored scores serve as comparison runs.

| Arm, in plain words | Code | World | Origin |
|---|---|---|---|
| Uncoupled player | r0 | LR1 | DR3, stored scores |
| Takes of the object the task *names* are coupled | rp1 | LR1 | DR3, stored scores |
| Takes of the object the task does *not* name are coupled | xp1 | LR1 | new |
| Uncoupled player, honest task line ("uncoupled") | r0_LR9 | LR9 | DR3, stored scores |
| Named object coupled, honest task line, trained as logged ("naive") | rp1_LR9 | LR9 | new |
| The *same episodes*, with each reply's loss weighted ("weighted") | rp1w_LR9 | LR9 | new |

**The weighting.** Each reply's loss is multiplied by the probability that an uncoupled player would have made the choices so
far, divided by the probability that the coupled player would have. This is inverse-propensity weighting, a classical method.
The weights are exact here because the simulator knows each episode's hidden layout and the player's rule. The estimator is not
exact: the loss is normalised within each batch, and weighting lowers the effective sample from 0.90 of the episodes at the
first step to 0.56 at the last.

**Models.** Qwen3-1.7B-Base, fine-tuned through small added weight matrices (LoRA; DR3's recipe), 16 training seeds per arm, 2,520 probes per world, of which
900 are uncertain. A second platform, a small transformer trained from scratch on abstract symbols, checks symmetry: its
two objects are interchangeable by construction, so any difference between coupling one or the other would be a fault in the
pipeline.

## 2. Completeness, gates, anchors and deviations

The smoke and platform gates were applied automatically by the jobs, before the analysis ran, and read competence only. When this
note was prepared, the gate records and the automatic report were opened together, so the checks below were not made blind to the
contrasts. They follow fixed rules and involve no choices.

| Check | Result |
|---|---|
| Jobs | prepare 7752921, smoke 7753001, scratch 7753003, main 7753002 (2 h 46 min, one H200), analysis 7753004: all completed, exit 0 |
| Runs | 49 of 49 Qwen runs (48 plus the anchor) and 30 of 30 scratch runs; no failed run; main job ended "complete" |
| GPU time | about 2.8 GPU-hours (main 2.77, smoke 0.07) |
| Prepare checks | probe and reference hashes match; exact references reproduce DR3's 15,120 and DR's 18,720 stored values with difference 0 |
| Smoke gate | passed; only neutral task lines scored; the weights reach training (supervised weight 0.972 of the unweighted arm's in this short run, 0.953 to 0.965 in the full runs) |
| Platform gate (first two seeds) | 6 of 6 new runs competent, 5 needed |
| Competence | all 96 Qwen runs (48 new, 48 reused) competent; scratch: xp1 fails at seeds 2, 15 and 19, rp1 at seed 19, so scratch tests use 27 of 30 seeds |
| **Anchor** (DR3's rp1 at seed 1401 retrained here) | excess 1.26173 nats in both; difference 0.0. No platform qualifier applies |

**Deviations.** No code or design change after the freeze. One operational event: the first prepare job (7752729) stopped at
a unit test because the cluster clone lacked older studies' tags. The tags were added and the prepare step was run again
(7752921), before any training job was submitted, which the design allows. One omission: the design's section 7 promised the excess
by history length beside the weights' effective sample, and the frozen script does not output it. It was computed afterwards from
the raw scores and is reported, as post hoc, in section 6.2.

## 3. The primary tests (Holm over three) and the checks they depend on

Each value is a mean over training seeds of a within-seed difference. The *share learned* is an arm's excess minus the LR1
uncoupled arm's at the same seed, divided by the exact excess. The *error* is the mean Kullback-Leibler (KL) divergence from the
exact probability, the expected log loss beyond a perfect predictor's, under the aligned task line only. Holm is the correction
for testing three hypotheses at once. The prefix "seeds disagree in sign" appears as soon as one seed has the other sign.

| Test | Question | Seeds | Estimate | 95% interval | 90% interval | Holm p | Margin | Seeds + / − | Frozen reading |
|---|---|---|---|---|---|---|---|---|---|
| Q1 | share of the exact excess learned: named object coupled minus other object coupled | 16 | −0.079 | −0.131 to −0.028 | −0.122 to −0.037 | 0.015 | ±0.10 | 4 / 12 | "seeds disagree in sign; difference (negative)" |
| P2 | excess, weighted minus uncoupled, nats | 16 | +0.079 | +0.007 to +0.152 | +0.020 to +0.139 | 0.055 | ±0.16 | 10 / 6 | "seeds disagree in sign; no difference" |
| Q3 | error for an uninformed actor, weighted minus uncoupled, nats of KL divergence | 16 | +0.007 | +0.001 to +0.013 | +0.002 to +0.012 | 0.055 | ±0.02 | 13 / 3 | "seeds disagree in sign; no difference" |

"No difference" is the frozen label for "Holm p above 0.05 and the 90% interval inside the margin". It does not mean zero:
both unadjusted 95% intervals exclude zero. For Q3 that means the weighted model is slightly less accurate. For P2 it means more
task dependence than in the uncoupled model, whose own average lies *below* the exact value; the weighted model's average is
the closer of the two.

| Check (unadjusted) | Estimate | 95% interval | Seeds + / − | Reading |
|---|---|---|---|---|
| MC1: the other-object coupling is learned at all (share of exact) | +0.892 | +0.847 to +0.938 | 16 / 0 | difference (positive): passed |
| MC2: naive minus weighted excess, nats | +1.502 | +1.425 to +1.578 | 16 / 0 | difference (positive): passed |
| S-Q1: Q1 on the from-scratch platform | −0.016 | −0.059 to +0.027 | 13 / 14 | seeds disagree in sign; no difference |
| S-MC1: the other-object coupling is learned from scratch | +0.701 | +0.673 to +0.730 | 27 / 0 | difference (positive): passed |
| Q3a: error for an uninformed actor, naive minus weighted | +0.172 | +0.162 to +0.182 | 16 / 0 | difference (positive) |
| Q3b: error for the layout-seeing player itself, weighted minus naive | +0.239 | +0.231 to +0.247 | 16 / 0 | difference (positive) |

## 4. The pre-specified joint readings (verbatim)

- Goal relevance (Q1): "the goal-irrelevant coupling is learned to a larger fraction (not predicted) (scratch symmetry check
  passed)".
- Weighting (P2): "inverse-propensity weighting brings the net average task dependence to that of the model trained on
  uncoupled data in the same world, within the margin; how much of the remaining dependence is legitimate and how much
  inappropriate is not separated".
- Accuracy (Q3): "for an actor that chooses without layout knowledge the weighted model is as accurate as the model trained on
  uncoupled data, within the margin".
- Evaluation policy: "crossover shown (descriptive)". The naive model is the better predictor for the player that sees the
  layout, and the weighted model for an actor that does not.

**What Q1 means.** The learned share (computed for this note from the frozen per-run values) is 0.813 (0.771 to 0.855) when the named object is coupled and 0.892 (0.847 to 0.938)
when the other object is. So the effect does not depend on the task line naming the coupled object; the model learns the
association between task line and outcome in either direction. An amplifying role for the named object, which the design
listed as possible, is contradicted in sign here. How large the opposite difference is remains open: the 90% interval
reaches past the 0.10 margin on one side and to −0.037 on the other, and 4 of 16 seeds have the other sign.

**What P2 and Q3 mean.** The naive model's excess is 1.515 nats, the weighted model's 0.013 and the uncoupled model's −0.066.
On the probability scale the excess is 0.224 (naive, where a perfect learner of its data would show 0.241), 0.010 (weighted) and 0.006 (uncoupled). These are averages, and an average
can reach the right value for the wrong reasons. Section 6 looks inside it. For Q3, the margin (0.02) is larger than the uncoupled
model's whole error (0.013), so "as accurate, within the margin" still allows the error to be about half as large again, which is
what is observed (0.020).

## 5. Pre-specified secondary quantities (unadjusted, descriptive)

- **Failed retries** (the same take already failed, so the correct goal effect is zero). Naive minus weighted: −0.140 nats
  (−0.588 to +0.307; 7 seeds positive, 9 negative). Whether weighting removes an effect there cannot be told. In LR1 the
  named-object arm's retry effect minus the mirrored effect of the other-object arm is −0.202 nats (−0.713 to +0.308) in
  Qwen and +0.060 (−0.140 to +0.260) from scratch.
- **The two regression coefficients** that the design demoted before data. Weighted minus uncoupled: +0.020 (−0.250 to
  +0.290) on the exact legitimate effect and −0.118 (−0.270 to +0.034) on the exact coupled excess. The weighted model's own
  coefficients are 0.426 and 0.376, the uncoupled model's 0.406 and 0.493, the naive model's 2.052 and 0.839. Neither model tracks the exact legitimate effect
  closely from probe to probe.
- **Predicted-outcome flips.** On uncertain probes the task line turns a predicted failure into a predicted success on 13.6%
  of probes in the naive model, 1.1% in the weighted and 1.0% in the uncoupled one. The correct share is zero; a perfect
  learner of the naive data would flip 28.6%.

## 6. Post hoc, descriptive: is the correction selective?

Everything here was chosen after the frozen report had been read (`scripts/research/TG_posthoc.py`). The probe groups were
defined from the exact references before any model output was split by them. The check in 6.6 was added after the script's first
output had been read, and the comparisons with a rival matched to the *uncoupled* model after the independent review. Intervals are 95%, unadjusted, over 16 seeds. The
script reproduces the frozen P2, MC2, Q3 and Q3a values.

### 6.1 The comparison that matters: uniform scaling-down

A smaller average goal effect is not by itself a *selective* correction. A method that simply shrank every task effect by the
same factor would also reduce the average. So the weighted model is compared with exactly that rival. For each seed, take the
naive model and multiply each task line's shift away from the neutral line by one factor $\lambda$:

$$
L_{\text{scaled}}(c) = L_{\text{naive}}(\text{neutral}) + \lambda \bigl( L_{\text{naive}}(c) - L_{\text{naive}}(\text{neutral}) \bigr),
$$

with $\lambda$ chosen so that the mean goal effect equals the weighted model's. The factor averages 0.246 (0.217 to 0.275).
This rival is not a usable method, because its factor is borrowed from the weighted model. It answers one question only: is
there anything in the weighted model beyond a smaller average?

### 6.2 Does the legitimate goal effect survive?

The 900 uncertain probes split cleanly. In 600 of them the object has not been located, so being named is honest evidence
(exact effect 0.718 nats). In the other 300 it has already been seen, so the task line adds nothing (exact effect 0.003),
although the take may still fail because of a lock. The naive data's exact *excess* is about the same size in both groups (1.87
and 1.69). A selective correction should give about 0.72 in the first group and about 0 in the second.

| Goal effect, nats | Exact | Naive | Weighted | Uncoupled | Naive, uniformly scaled |
|---|---|---|---|---|---|
| Task line informative (600 probes) | 0.718 | 2.545 | 0.616 | 0.540 | 0.629 |
| Task line uninformative (300 probes) | 0.003 | 0.894 | 0.249 | 0.161 | 0.221 |
| Difference between the groups | 0.715 | 1.651 | 0.367 | 0.379 | 0.408 |

- **Average kept where it is legitimate:** where the task line is informative, the weighted model's average is 86% of the exact
  effect, the uncoupled model's 75%. Weighted minus uncoupled is +0.075 nats (−0.010 to +0.160). This does not prove that all of
  it is the legitimate effect, because the same model also shows 0.249 nats where none is justified.
- **Mostly removed where it should be zero:** naive minus weighted is +0.646 (+0.487 to +0.805; 16 of 16 seeds). But 0.249
  nats remain, and the uncoupled model has a similar residue (weighted minus uncoupled +0.087, −0.074 to +0.249).
- **Only half the contrast between the groups:** the weighted model reproduces 51% of the exact difference between the two groups
  (28% to 75%), the uncoupled model 53% (41% to 65%).
- **Not better than uniform scaling:** weighted minus scaled is +0.027 nats (−0.081 to +0.135) in the uninformative group. (The
  value in the informative group, −0.014, is the same test again, because the factor fixes the overall mean.) Probe by probe the scaled naive model is closer to the exact goal effect than
  the weighted one (root mean squared error 0.239 against 0.450 nats; the scaled one is lower in 16 of 16 seeds).
- **By history length** (the omitted secondary), weighted minus uncoupled is +0.014 nats with no history (−0.075 to +0.103), +0.053
  (−0.052 to +0.159), +0.093 (+0.001 to +0.185), +0.101 (+0.026 to +0.177), +0.081 (+0.005 to +0.157) and +0.104 (+0.022 to
  +0.185) after five actions. The small leftover dependence is thus seen at longer histories, where the weights are most variable.
  That fits a variance cost of the weighting but does not prove it.

### 6.3 Is the model more accurate, or only less goal-dependent?

Both scores below compare predictions with the exact interventional probability. The log loss is the expected negative log
probability of the reply, the Brier score the expected squared error of the predicted probability. They are averaged over the two task lines. The
excess is what remains after subtracting a perfect predictor's score.

| Uncertain probes | Naive | Weighted | Uncoupled | Naive, uniformly scaled |
|---|---|---|---|---|
| Expected log loss, nats | 0.430 | 0.344 | 0.338 | 0.344 |
| Excess log loss, nats | 0.106 | 0.020 | 0.014 | 0.020 |
| Expected Brier score | 0.1329 | 0.1002 | 0.0988 | 0.0993 |
| Excess Brier score | 0.0380 | 0.0054 | 0.0040 | 0.0045 |

- The weighting improves accuracy as well as reducing the goal effect. Naive minus weighted is +0.086 nats of log loss (+0.079
  to +0.092) and +0.033 of Brier score (+0.031 to +0.034), in 16 of 16 seeds.
- The gain is all on the line that names the queried object (excess log loss 0.192 to 0.020). On the other line (0.020 and
  0.020) and the neutral line (0.019 and 0.019) nothing changes, so the weighting costs nothing detectable there.
- The weighted model is slightly less accurate than the uncoupled one (+0.006 nats, +0.000 to +0.012).
- Uniform scaling gives nearly the same accuracy: weighted minus scaled is +0.000 nats (−0.004 to +0.005), well inside Q3's margin
  of 0.02 (which was fixed for a different contrast), and +0.001 in Brier score (−0.000 to +0.002). So the accuracy gain does not
  show selectivity either.

### 6.4 Does it act on settled outcomes?

Here the history fixes the outcome, so the correct goal effect is zero. There are 150 probes of each failure kind and 120
certain successes.

| Goal effect, nats | Naive | Weighted | Uncoupled | Scaled | Naive minus weighted (95%) | Seeds + / − |
|---|---|---|---|---|---|---|
| Failed retry | +0.659 | +0.799 | +0.472 | +0.176 | −0.140 (−0.588 to +0.307) | 7 / 9 |
| Box known to be locked | +0.644 | +0.419 | +0.285 | +0.167 | +0.225 (−0.017 to +0.466) | 11 / 5 |
| Object already carried | −6.309 | +0.073 | −0.103 | −1.552 | −6.383 (−7.367 to −5.398) | 0 / 16 |
| Object seen in another box | −1.390 | −0.204 | −0.411 | −0.337 | −1.186 (−1.511 to −0.862) | 0 / 16 |
| Certain success | +0.898 | +0.296 | +0.152 | +0.219 | +0.602 (+0.427 to +0.778) | 16 / 0 |

The same five kinds, weighted model minus the uniformly scaled naive model:

| | Weighted minus scaled, nats (95%) | Seeds positive | Closer to the correct value of zero |
|---|---|---|---|
| Failed retry | +0.623 (+0.349 to +0.896) | 14 of 16 | scaled |
| Box known to be locked | +0.252 (+0.140 to +0.365) | 14 of 16 | scaled |
| Object already carried | +1.626 (+1.244 to +2.007) | 16 of 16 | weighted |
| Object seen in another box | +0.132 (+0.018 to +0.247) | 11 of 16 | weighted |
| Certain success | +0.077 (−0.053 to +0.206) | 9 of 16 | not determined |

- **Failed retries:** nothing to correct was established. The naive model's effect is not distinguishable from the uncoupled
  model's (+0.187, −0.451 to +0.824). On average every model gives these takes a success probability below 0.001.
- **Locked boxes:** the naive model has more goal effect than the uncoupled one (+0.359, +0.141 to +0.576). Whether the
  weighting removes it is not determined. The weighted model also reads lock reports less well than the naive one: its average
  false success probability under the aligned line is 0.033 against 0.020 (14 of 16 seeds), like the uncoupled model's 0.029.
- **Carried objects and objects seen elsewhere:** the weighting removes a large *negative* effect. Uniform scaling would have
  left −1.55 nats on carried objects; the weighted model is at +0.07. The practical size is negligible: on average all models
  put success below 0.005 on these probes.
- **Certain successes:** the goal effect falls by two thirds. In probability the task line moves the prediction by 0.092 in the
  naive, 0.039 in the weighted and 0.025 in the uncoupled model. The weighted model is also *less* right about these sure things: under the aligned
  line it gives 0.844 against the naive model's 0.928, as the uncoupled model does (0.828).

### 6.5 What the data support about selectivity

**The weighted model is close to a model trained on uncoupled data.** Over all uncertain probes the gap is P2 itself, +0.079 nats,
inside the margin but not zero. Where the task line is uninformative, the weighted model's probe-by-probe error in the goal effect
is a little larger (+0.102 nats, +0.021 to +0.184). Within the settled kinds no gap is determined, with wide intervals and no
margin fixed for them.

**The correction is not one scaling factor.** On settled outcomes the weighted and scaled models differ clearly on four of five
kinds. The weighting is nearer the truth on two of them and further from it on the other two. That is what returning to the
uncoupled model, flaws included, would look like.

**On uncertain outcomes nothing beyond a smaller average is shown.** The probes could have shown it. Scaling leaves 0.221 nats
where the correct effect is 0.003, so a fully selective model would have been about 0.22 nats below it, and the comparison
resolves about 0.11. The weighted model did not do so because it keeps 0.249 itself. But the test also has a ceiling: the model
trained on *unbiased* data does not beat the naive model scaled to its own average either (−0.023 nats in the uninformative
group, −0.092 to +0.046), and its probe-by-probe error is larger than the scaled one's (by 0.200 nats, 16 of 16 seeds). So the
lower error of the scaled rival does not make it a better correction. What limits selectivity here is how coarsely these models
read the history, not the weighting.

### 6.6 How robust is the unexpected sign in Q1?

Q1 subtracts the uncoupled model's own small offset twice. Without that subtraction the log-odds difference is −0.045 (−0.086 to
−0.004; 12 of 16 seeds negative) instead of −0.079. On the probability scale the comparison as designed gives −0.016 (−0.028 to
−0.003; 10 of 16 negative), about 8% of the exact excess of 0.197, the same proportion as in log-odds. On that scale without the
subtraction it is −0.004 (−0.013 to +0.006; 10 of 16 negative), so the sign is not established. The frozen label, "difference
(negative)", stands. This post hoc check adds that the size, and on one scale the sign, depend on the baseline correction. The
safe statement is that the data show no advantage for the named object.

## 7. What this shows and does not show

**Shows, in this house world and backbone.** (1) The learned shortcut is an association between the task line and outcomes; it
does not need the task line to name the coupled object. (2) With exact knowledge of the player's rule, reweighting alone,
without removing the task line or collecting new data, brings average task dependence and accuracy for an uninformed actor to
within the fixed margins of training on unbiased data. It also needs each episode's hidden layout, to compute the weights.

**Does not show.** (1) That weighting would work with *estimated* propensities; natural agent logs do not come with exact ones.
(2) That the correction is more selective on uncertain outcomes than a smaller average would be (section 6). (3) Anything about failed retries, where the naive model
had no established effect to remove. (4) Goal role and word repetition are still confounded in the natural-language arms. (5)
No planner was run. (6) One backbone, one recipe, one coupling strength.

**What would change the conclusion.** Selectivity would be shown by a weighted model whose goal effect falls to near zero where the
task line is uninformative while staying near 0.72 where it is informative. That needs a learner able to separate the two groups
in the first place, which this recipe does not produce even from unbiased data. More training data or a stronger learner comes
before a new correction method. Estimated or misspecified weights would test whether the remedy is usable.

## 8. Reproduction

Frozen analysis: `scripts/research/TG_analysis.py` at the tag, run by job 7753004. Its outputs are copied unchanged, with the
job's own checksums in `PB_AN_analysis/TG/SHA256SUMS.frozen_job`. Post hoc:
`python scripts/research/TG_posthoc.py --tg TG --dr3 DR3 --out TG_posthoc.json` on the copied-off run folders (archive `research_2026-12/TG` and `DR3`). Checksums of every file are in
`PB_AN_analysis/SHA256SUMS`. The independent review is saved verbatim in
[review_TG_results_2026-12-15.md](review_TG_results_2026-12-15.md); all its findings were accepted and fixed here.
