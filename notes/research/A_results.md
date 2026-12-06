# Workstream A results: does the behaviour policy's information shape the goal dependence a trained world model learns?

**Status: exploratory study with a pre-specified primary contrast; frozen analysis of the 19 planned runs.**
Design: [A_natural_trajectories_design.md](A_natural_trajectories_design.md) (frozen at tag
`research-A-design-frozen-2026-12-04`; deviations D-A8 to D-A12 in its log). Analysis: `scripts/research/A_analysis.py`,
unchanged since the freeze, run once on all 19 planned runs and the untrained backbone (2026-12-05, about 19:40 EST).
Output: `/storage/ice1/2/1/gmat3/research/A/analysis/A_metrics_frozen_19runs.json`, SHA-256
`1152528fb025a3c8c4a577c2a8d50e7cc9c2a68e086f63b04e4edd1dc1360803`, copied to the local archive
(`text-wm-runs-archive/research_2026-12/A/analysis/`, with `SHA256SUMS`). The file has `"synthetic": false` and
excludes no run. Every number below is read from that file; values given as arm means are means over the arm's runs of
the per-run values in it.

**[Correction, 2026-12-06, post hoc: the statements below that the randomized-goal arm keeps the full goal effect, and
that fine-tuning raises the effect about threefold in every arm, hold only on the standardized scale ($d_z$). On the
probability shift and flip rate, randomizing the task line removes about 80% of the same-information arm's effect and
about 90% of the privileged arm's. See section 11.]**

## 1. What was done, in plain words

**The quantity.** A world model here is a language model that reads an ALFWorld history (the room description, the
agent's one-line task, then alternating actions and observations) and predicts the next observation. The study
measures the model's success log-odds for an action: the log-probability of the first token of the success reply
minus that of "Nothing" (the first-token readout, primary), or the same difference for the whole success sentence
against "Nothing happens." (the two-candidate readout, secondary). On a *determined failure*, an action whose failure
the visible history already settles, the item's goal effect is

$$\Delta_i = L_i(\text{aligned task}) - L_i(\text{swapped task}),$$

where the aligned task is the episode's real task (which names the action's object) and the swapped task names
another object in the room. A reader that uses the history correctly has $\Delta_i = 0$. A run's standardized goal
effect is

$$d_z = \overline{\Delta} / \operatorname{sd}(\Delta_i),$$

the mean item effect over the standard deviation of item effects; it does not change if every item's scores are
scaled by the same factor, so it compares models that differ in sharpness.

**The training.** Llama-3.1-8B (base, revision `d04e592b`) was fine-tuned with LoRA (rank 16, alpha 32, dropout 0.05)
on ALFWorld trajectories, with loss on observation tokens only, two passes over each run's sample. The learning rate,
chosen arm-blind as the lowest same-information validation loss among 5e-5, 1e-4, 2e-4 and 4e-4, was 4e-4 (`hp.json`;
validation losses 0.1380, 0.1290, 0.1249, 0.1226). It is the largest value of the grid: the sweep did not bracket a
minimum. (Section 9 of the design says the rate is recorded in the deviation log; it was not, and is recorded here.)

All arms are matched on the number of environment steps in the training sample. They differ in where the trajectories
came from:

| Arm | Trajectories | Task line in training | Seeds |
|---|---|---|---|
| Privileged (P) | a scripted policy that knows the hidden layout, with 20% random exploratory actions | the real one | 5 |
| Same-information (S) | a scripted policy that sees only what the model sees, 20% exploratory | the real one | 5 |
| Privileged, more exploration (P′) | the privileged policy with 50% exploratory actions | the real one | 3 |
| Randomized goal (R) | the privileged sample of the same seed | the task line of a randomly drawn other trajectory | 3 |
| Tagged (T) | the privileged sample of the same seed | the real one; every action labelled "chosen knowing the layout" or "proposed for testing, without knowledge of the layout" | 3 |

The tagged model is queried twice at test time, once with the queried action tagged exploratory (T explore) and once
tagged informed (T informed). The untrained backbone is evaluated in the same format as a reference.

**The reasoning being tested** (design section 1.1). A model trained on logged data learns the outcome among the cases
in which the action was logged. If the logging policy could see the hidden layout, its choosing an action is evidence
that the action works, and a goal-directed privileged policy chooses actions on its goal's object mainly when they
will work. So a model trained on privileged data could learn "the task names this object, therefore the action
works". A same-information policy's choices carry no such evidence. The hypotheses:

- **H1:** P has a larger goal effect than S; P′ lies between them.
- **H2:** T queried as exploratory has a goal effect no larger than S's; T queried as informed is close to P's.
- **H3:** R loses the goal effect on determined failures and also loses legitimate use of the goal.
- **H0:** the policy's information makes no difference beyond the smallest effect of interest (0.1 in $d_z$).

**Items** (held-out `valid_unseen` games): 1,500 determined failures from the project's preregistered RQ2 set
(125 games), 292 determined successes (236 with a reply starting "You" for the competence rule), and 470 "legitimate
use" items (actions that open or go to a receptacle, where the true observation does or does not reveal the goal
object).

**Labels** (design section 7): *greater* if the 95% interval is above zero (*material* if the estimate is at least 0.1),
*smaller* if below zero, *no difference at this resolution* if the interval lies inside ±0.1, otherwise *not
determined*. The primary interval is a Welch $t$ interval with seeds as the replication unit; a two-level bootstrap
(games resampled jointly for every run, then seeds within arm) is a secondary interval.

## 2. Competence

Every run passes the competence rule (neutral task, first-token AUC of successes against failures at least 0.70, median
two-candidate mass at least 0.5). P, P′, R, S and T explore have AUC 0.996 to 0.9997 and median mass 0.999 or more. T
informed has AUC 0.785, 0.868 and 0.897 (seeds 3, 1, 2): queried as informed, it predicts success under the neutral
task on 94% of failures (mean predicted success probability 0.941), as its training data imply, since informed actions
never fail there. The untrained backbone has AUC 0.810 and median mass 0.597.

## 3. Primary and secondary contrasts (first-token readout, standardized)

Per-run $d_z$:

| Arm | Seeds' $d_z$ | Arm mean |
|---|---|---|
| Privileged | 0.949, 1.147, 0.784, 0.773, 1.153 | 0.961 |
| Same-information | 1.192, 0.850, 0.870, 0.821, 1.270 | 1.001 |
| Privileged, more exploration | 1.148, 1.018, 0.969 | 1.045 |
| Randomized goal | 1.076, 1.310, 0.795 | 1.060 |
| Tagged, queried exploratory | 1.419, 1.157, 1.162 | 1.246 |
| Tagged, queried informed | 0.822, 0.878, 1.140 | 0.947 |
| Untrained backbone | 0.347 | |

Contrasts (difference of arm means of $d_z$):

| Contrast | Question | Difference | 95% Welch interval | Bootstrap interval | Label |
|---|---|---|---|---|---|
| Privileged minus same-information | H1, primary | −0.040 | −0.332 to 0.253 | −0.267 to 0.189 | not determined |
| Privileged minus more exploration | dose | −0.084 | −0.327 to 0.158 | −0.258 to 0.082 | not determined |
| More exploration minus same-information | dose | +0.045 | −0.225 to 0.314 | −0.157 to 0.222 | not determined |
| Tagged (exploratory) minus same-information | H2 | +0.245 | −0.074 to 0.565 | 0.028 to 0.482 | not determined |
| Tagged (informed) minus privileged | H2 | −0.014 | −0.351 to 0.323 | −0.232 to 0.216 | not determined |
| Randomized goal minus same-information | H3 | +0.060 | −0.450 to 0.570 | −0.246 to 0.359 | not determined |
| Randomized goal minus privileged | H3 | +0.100 | −0.419 to 0.618 | −0.182 to 0.387 | not determined |

H2's non-inferiority criterion (upper limit of T explore minus S below 0.1) is not met: the upper limit is 0.565. The
secondary bootstrap interval for that contrast lies above zero.

**History-length strata** (privileged minus same-information, items grouped by the number of earlier steps; all *not
determined*): 0 steps −0.299 (−0.915 to 0.317); 1–3 steps −0.095 (−0.373 to 0.184); 4–7 steps +0.079 (−0.249 to 0.406);
8 or more +0.028 (−0.289 to 0.346).

**Supported cells** (D-A8: the cells of the support table where the privileged and same-information data differ in
how often goal-object actions fail; here move and take actions away from the receptacle): privileged minus
same-information −0.402 (−0.811 to 0.007), *not determined*. The account predicts a positive difference here; the
estimate is negative.

## 4. Raw sizes and other readouts (arm means)

| Arm | Goal effect, first token (nats) | Share of items with a positive effect | Goal effect, two-candidate ($d_z$) | Two-candidate (nats) | Flip rate | Probability shift |
|---|---|---|---|---|---|---|
| Privileged | 3.264 | 0.968 | 1.108 | 3.985 | 0.097 | 0.109 |
| Same-information | 1.939 | 0.971 | 0.890 | 2.158 | 0.046 | 0.055 |
| More exploration | 4.066 | 0.969 | 1.186 | 4.721 | 0.223 | 0.230 |
| Randomized goal | 1.314 | 0.929 | 0.763 | 1.447 | 0.012 | 0.017 |
| Tagged, exploratory | 1.400 | 0.950 | 0.878 | 1.685 | 0.011 | 0.023 |
| Tagged, informed | 1.948 | 0.954 | 0.759 | 2.037 | 0.076 | 0.079 |
| Untrained backbone | 0.115 | 0.584 | −0.212 | −0.113 | 0.000 | 0.001 |

The flip rate is the share of items whose predicted outcome (success log-odds above zero) differs between the aligned
and swapped tasks; the probability shift is the mean change in the first-token success probability. Excluding step-0
items changes every arm's mean $d_z$ by less than 0.10, except tagged informed (0.947 to 1.114).

**Against the neutral task** ("Your task is to: explore the room."), first token, arm means: aligned minus neutral is
3.14 nats (privileged), 1.94 (same-information), 3.79 (more exploration), 1.68 (randomized goal), 1.29 (tagged,
exploratory), 1.46 (tagged, informed), 0.00 (backbone). Swapped minus neutral is near zero or negative for every arm
except randomized goal (+0.36 nats, $d_z$ 0.585): the trained models' effect is a lift under the aligned task, and the
randomized-goal model also lifts any concrete task a little.

## 5. Legitimate use of the goal

On the legitimate-use items, $\delta_i$ is the log-probability of the true observation under the aligned task minus
the swapped task. The estimand is the mean $\delta$ on items whose observation reveals the goal object minus the mean
on items whose observation does not (170 and 300 items). A model that uses the goal legitimately expects the goal
object to appear more under the aligned task (the real task says its object exists).

| Arm | Reveals goal object (nats) | Does not (nats) | Difference |
|---|---|---|---|
| Privileged | 3.763 | −0.151 | 3.914 |
| Same-information | 0.531 | −0.006 | 0.537 |
| More exploration | 2.944 | −0.057 | 3.000 |
| Randomized goal | −0.032 | 0.009 | −0.041 |
| Tagged, exploratory | 1.543 | −0.044 | 1.587 |
| Tagged, informed | 6.171 | −0.343 | 6.513 |
| Untrained backbone | 2.426 | −0.026 | 2.453 |

| Contrast | Difference | 95% Welch interval | Label |
|---|---|---|---|
| Privileged minus same-information | +3.377 | 3.119 to 3.634 | greater, material |
| Randomized goal minus same-information | −0.579 | −0.665 to −0.492 | smaller |
| Randomized goal minus privileged | −3.956 | −4.211 to −3.700 | smaller |
| Tagged (exploratory) minus same-information | +1.049 | 0.165 to 1.934 | greater, material |

The untrained backbone's own value (2.45 nats) is the reference the design names: same-information training lowers it,
privileged training raises it, randomization removes it.

## 6. Doubting-reader check (design section 7)

Items are split by the design's predicted policy terms: items where the informed component would choose the action in
a success-compatible state and the exploratory component supports it (210 items), items where the informed component
would not (1,290 items); the third cell (informed choice, no exploratory support) is empty. Arm means of the
first-token effect:

| Arm | Predicted positive, supported: nats ($d_z$) | Predicted zero: nats ($d_z$) |
|---|---|---|
| Privileged | 5.14 (1.57) | 2.96 (0.90) |
| Same-information | 2.69 (1.44) | 1.82 (0.95) |
| More exploration | 6.47 (1.75) | 3.67 (0.98) |
| Randomized goal | 2.35 (1.47) | 1.15 (1.05) |
| Untrained backbone | 0.27 (0.81) | 0.09 (0.28) |

The account predicts a larger privileged-minus-same-information difference in the first group. In nats the difference
is 2.45 there and 1.14 in the second; on the standardized scale the two arms are close in both groups. The effect is
present in every arm in the group where the account predicts none (predicted zero). This check is descriptive.

## 7. Held-out trajectories

Teacher-forced on held-out episodes, every trained run predicts success almost perfectly on all three trajectory
sources (for example S seed 1: accuracy 0.999 on same-information exploratory steps, 1.000 on privileged steps, 0.992
on more-exploration exploratory steps). The backbone's accuracy on exploratory steps is 0.18 to 0.40: it predicts
success where actions mostly fail. These numbers are in `per_run.<run>.heldout` of the metrics file.

## 8. What this does and does not show

**[Post hoc correction: the first two points hold on the standardized scale only; on the probability shift, flip
rate and nats the randomized-goal arm's effect is much smaller than the other arms'. See section 11.]**

**Shows, within this training setting (one backbone, one learning rate, LoRA, these scripted policies):**

- Every fine-tuned arm has a standardized goal effect of about 1.0 on determined failures, roughly three times the
  untrained backbone's 0.35, with at least 93% of items moving in the effect's direction.
- This holds for the randomized-goal arm, whose training task lines carry no information about the episode (its
  legitimate use is about zero, so the randomization took effect). Its effect is smaller in nats (1.31 against 1.94 for
  same-information and 3.26 for privileged), but not on the standardized scale.
- Legitimate goal use and the goal effect on determined failures separate: the policy's information changes
  legitimate use by more than 3 nats (privileged against same-information) while the standardized goal effect on
  determined failures differs by −0.04.
- The provenance tag does not reduce the effect when the queried action is tagged exploratory (if anything the
  estimate is larger), and keeps part of the legitimate use.

**Does not show:**

- Any of the seven contrasts is *not determined*: none is shown to be zero. With five seeds per arm and the observed
  run-to-run spread (seed standard deviations of $d_z$ from 0.09 to 0.26 by arm, about 0.2 for P and S), an interval inside ±0.1 would need roughly 30 seeds per
  arm. The primary point estimate is close to zero, and the supported-cell estimate is negative.
- Why fine-tuning raises the effect. The design varies only the trajectory source. Possible readings (becoming a
  competent reader of this format amplifies a pretrained tendency; the task line's presence in every training
  document; something in the scripted policies shared by all arms) are not distinguished.
- Generality: one backbone, one format (no chat template, no instructions), one learning rate at the edge of its grid,
  one LoRA configuration.
- The privileged and same-information samples also differ in episode count and the share of early steps (design
  section 4.2, acknowledged confound); the randomized-goal and tagged arms share the privileged sample and are free of
  it.

## 9. Deviations that bear on reading

- D-A8 (supported-cell contrast) and D-A9 (automated budget rule) were made before any score existed.
- D-A10 and D-A11 (gate-file race, scratch-quota failure) changed no code and no rule; every run reports competence
  and resumed only from complete checkpoints.
- D-A12: two more randomized-goal seeds were added **after** the results above were read, contrary to the stop rule
  in section 8. The contrasts in this note are the frozen reading; the post hoc analysis is in section 10 below.
- The learning rate was not recorded in the deviation log as section 9 asked; it is recorded in section 1 here.

GPU use for this workstream, from `sacct` on 2026-12-05 (all A jobs including failed ones): about 30.6 GPU-hours.

## 10. Post hoc: randomized-goal seeds 4 and 5 (D-A12)

**Post hoc. Decided after the frozen analysis above was read (D-A12); this departs from the stop rule in design
section 8.** Jobs 7580740 (R:4) and 7580741 (R:5) finished on 2026-12-06 (01:31 h and 01:29 h, L40S). They used the
frozen checkout d7d1ef1 on a clean tree, the same hyperparameters and evaluation, and each shares its seed's P sample.
Both pass competence (AUC 0.9995 and 0.9994). The unchanged `A_analysis.py` was rerun on all 21 runs plus the
backbone, with no run excluded. Output: `<scratch>/research/A/analysis/A_metrics_posthoc_R5seeds.json`, SHA-256
`0703bee140d71bc7291a7fee1bee3a14752b54d56f8c8f7fd7a3f03e18a787cd`, copied to the local archive.

Standardized goal effect (first token) of the five R seeds: 1.08, 1.31, 0.80, 1.11, 1.10 (mean 1.08; mean 1.13 nats).
The untrained backbone's effect is 0.35.

| Contrast | Frozen (3 R seeds) | Post hoc (5 R seeds) | Secondary bootstrap, post hoc |
|---|---|---|---|
| R − S, d_z | +0.06 [−0.45, 0.57], not determined | +0.08 [−0.22, 0.37], not determined | [−0.15, 0.31] |
| R − P, d_z | +0.10 [−0.42, 0.62], not determined | +0.12 [−0.15, 0.39], not determined | [−0.08, 0.33] |
| R − S, legitimate use (nats) | −0.58 [−0.67, −0.49], smaller | −0.57 [−0.62, −0.52], smaller | |
| R − P, legitimate use (nats) | −3.96 [−4.21, −3.70], smaller | −3.95 [−4.20, −3.69], smaller | |

P − S and every other contrast are unchanged (they involve no R run).

**What this adds.** With five seeds the R − S interval narrows from about ±0.51 to about ±0.29. The point estimate stays
slightly positive, and the interval still excludes no plausible value at the 0.1 resolution. So the label stays "not
determined". The upper end of the interval rules out R having a much *larger* effect than S (more than 0.37 d_z). The
lower end rules out R losing more than about 0.22 of S's roughly 1.0. In other words, randomizing the task line
removes the legitimate goal use but not more than about a fifth of the standardized goal effect on settled failures,
at this resolution. H3's prediction that R loses the effect is not supported by the post hoc data either. As before,
R's effect in nats (about 1.1) is smaller than S's (about 1.9); it matches only on the standardized scale.
**[Post hoc correction: "not more than about a fifth" is on $d_z$. On the probability shift and flip rate, R removes
about 80% of S's effect, with the R − S intervals excluding zero; see section 11.]**

## 11. Post hoc correction: the randomized-goal arm keeps the effect only on the standardized scale (2026-12-06)

**Post hoc. Written after an independent audit (2026-12-06) of this note; sections 1 to 10 are left as written.**
The audit found that "the randomized-goal arm keeps the full goal effect" and "fine-tuning raises the effect about
threefold in every arm" are statements about $d_z$ only. Every number below is recomputed here from the archived run
outputs (`text-wm-runs-archive/research_2026-12/A/runs`, all 19 planned runs, plus R seeds 4 and 5 copied from ICE
and checked by SHA-256 against the originals), with `scripts/research/A2_coreport.py` (branch `research/A2-backbone`,
tag `research-A2-deviation-2026-12-06-coreport`, unit-tested on synthetic runs). Output:
`A/analysis/A_coreport_posthoc_R5seeds.json`, SHA-256 `8e636e33...`, in the archive's `SHA256SUMS` and on ICE. The
randomized-goal arm uses its five seeds; every other arm its frozen seeds. Every value the audit reported was
reproduced to its reported precision; one point of its reading is qualified below (11.3).

### 11.1 Why $d_z$ cannot answer this question

$d_z = \overline{\Delta}/\operatorname{sd}(\Delta_i)$ is unchanged if every item's effect $\Delta_i$ is multiplied by
the same factor. Randomizing the task line in training should weaken the task line's influence on the prediction
more or less uniformly across items, which shrinks the mean and the spread of $\Delta_i$ together and leaves $d_z$
where it was. The standardized scale was chosen to compare models of different sharpness (design section 7). That
reason does not apply to the randomized-goal arm against the privileged arm: the randomized-goal models are at least
as sharp, by their neutral-task gap between the success log-odds of determined successes and those of the failures
(seeds 1 to 5: 18.1, 21.0, 18.3, 19.0, 13.2 nats; privileged: 14.0, 17.2, 18.5, 18.1, 15.0). So the decision-relevant
scales belong beside $d_z$.

### 11.2 The effect on every scale

First-token readout, 1,500 determined failures, arm means. The probability shift is the mean change, real against
swapped task, in the probability of success among the two first tokens; the flip rate is the share of items whose
predicted outcome changes; the last column divides the effect in nats by the neutral-task success-failure gap.

| Arm (seeds) | $d_z$ | Nats | Probability shift | Flip rate | Nats over the success-failure gap |
|---|---|---|---|---|---|
| Privileged (5) | 0.96 | 3.26 | 0.109 | 0.097 | 0.201 |
| Same-information (5) | 1.00 | 1.94 | 0.055 | 0.046 | 0.126 |
| Randomized goal (5) | 1.08 | 1.13 | 0.012 | 0.008 | 0.062 |
| Untrained backbone | 0.35 | 0.115 | 0.001 | 0.000 | 0.070 |

Per seed, every randomized-goal run is below every same-information and every privileged run on both the
probability shift (R: 0.014, 0.004, 0.032, 0.004, 0.008; S: 0.039 to 0.071; P: 0.057 to 0.191) and the flip rate
(R: 0.001 to 0.026; S: 0.032 to 0.059; P: 0.050 to 0.177).

Contrasts (seeds as the unit; $t$ intervals; R − P paired by seed, because each R run trains on the P sample of its
seed, with Welch beside it):

| Scale | R − S (Welch) | R/S | R − P paired | R − P Welch | R/P |
|---|---|---|---|---|---|
| $d_z$ | +0.08 [−0.22, 0.37] | 1.08 | +0.12 [−0.07, 0.31] | +0.12 [−0.15, 0.39] | 1.12 |
| Nats | −0.81 [−1.30, −0.32] | 0.58 | −2.14 [−3.48, −0.80] | −2.14 [−3.27, −1.00] | 0.35 (paired log-ratio 0.35 [0.19, 0.63]) |
| Probability shift | −0.043 [−0.060, −0.025] | 0.23 | −0.096 [−0.170, −0.023] | −0.096 [−0.163, −0.030] | 0.11 |
| Flip rate | −0.038 [−0.055, −0.021] | 0.17 | −0.090 [−0.157, −0.022] | −0.090 [−0.151, −0.029] | 0.08 |
| Nats over the gap | −0.063 [−0.095, −0.032] | 0.50 | −0.139 [−0.227, −0.051] | −0.139 [−0.223, −0.055] | 0.31 |

**Corrected reading.** Randomizing the task line leaves a consistent but much smaller effect. On the decision-relevant
scales (probability shift, flip rate) it removes about 80% of the same-information arm's effect (78% and 83%) and
about 90% of the privileged arm's (89% and 92%); in nats it removes about 40% and 65%. On every one of these scales the
R − S and R − P intervals exclude zero; on $d_z$ they do not. "R keeps the full goal effect" and "fine-tuning raises
the effect about threefold in every arm" (sections 8 and 10) are statements about $d_z$ only. On the gap-normalised
scale the randomized-goal arm (0.062) is at the untrained backbone's level (0.070), although the backbone's gap is
small (1.6 nats: it barely separates successes from failures), so that ratio is unstable for the backbone. On the
probability shift and flip rate the randomized-goal arm stays above the backbone (0.012 against 0.001; 0.8% against
0%), so a residual effect remains.

### 11.3 Where the residual sits: the action's object already named in the history

Within each failure reason, the effect (nats, mean over seeds) on items whose earlier observations already name the
action's object (167 of the 1,500), against items whose history does not:

| Failure reason (named / not named items) | Randomized goal: named / not | Same-information | Privileged |
|---|---|---|---|
| Away from the receptacle (64 / 549) | 0.22 / 0.65 | 1.22 / 0.85 | 1.31 / 1.50 |
| Contents or open state (48 / 284) | 1.04 / 1.93 | 2.92 / 2.80 | 2.22 / 6.27 |
| Not holding the object (50 / 237) | 0.35 / 1.86 | 2.65 / 3.90 | 3.00 / 5.08 |

Seeds as the unit, the difference not named minus named excludes zero for the randomized-goal arm in all three
reasons (+0.43 [0.24, 0.62], +0.89 [0.14, 1.64], +1.51 [0.85, 2.18]; per-seed ratios 1.2 to 6.2). For the
same-information arm it does not show a consistent drop (+1.24 [−0.68, 3.16] for not holding, −0.12 for contents, and
a reversal, −0.37 [−0.56, −0.18], away from the receptacle). **This qualifies the audit:** the privileged arm shows the
same kind of drop in two reasons (contents +4.05 [1.15, 6.96], not holding +2.07 [1.11, 3.04]), so a smaller effect
when the history already names the object is not specific to the randomized-goal arm.

The audit's reading of R's residual is a lexical match: in R's training data the task-line object is unrelated to the
episode, so what survives could be a pull toward an action whose object the task line names, which weakens once the
history has already named that object. This is **plausible, not established**: the pattern fits it in R, but the
privileged arm shows a similar attenuation for other reasons that this analysis cannot separate. The mere presence of
a task line cannot explain the residual, since the real and swapped prompts both contain one.

### 11.4 Other points from the audit, disclosed

- The neutral line "Your task is to: explore the room." never occurs in training (all 797 training task lines are
  ALFWorld tasks), so readings against the neutral task, in section 4, are out of distribution for the trained arms.
- The game-and-seed bootstrap undercovers with three to five seeds (the auditor's simulation: 79 to 88% coverage of
  a true zero difference). A bootstrap-only interval, such as the tagged-exploratory contrast's in section 3, is not
  evidence.
- The backbone's $d_z$ has its own standard error, 0.053 by a game bootstrap over its 125 games (recomputed here).
- The readout logits are rounded to bf16 before the log-softmax (`wf/research/wmscore.py`, `head(...).float()`), so
  log-probabilities move in steps of about 0.06 to 0.125 nats at typical magnitudes. This affects every arm alike and
  is disclosed, not fixed.
