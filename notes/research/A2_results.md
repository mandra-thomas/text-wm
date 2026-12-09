# Workstream A2 results: the natural-trajectory training study on a second backbone (OLMo 2 7B)

**Status: exploratory study, post hoc in its framing, with a pre-specified frozen reading; analysis of all nine planned
runs and the untrained backbone.** Design: [A2_second_backbone_design.md](A2_second_backbone_design.md) (frozen at
`research-A2-design-frozen-2026-12-05`; deviations D-A2-1 and D-A2-2 in its log). Parent study:
[A_results.md](A_results.md) (Llama-3.1-8B). **The extension is post hoc:** as the design note says at its top, the
decision to run A2, its arms and the framing of its question were made after A's frozen analysis had been read. Its
estimands, labels and joint reading were fixed before any A2 score existed, and A2 is read only through them (design
section 6) and through D-A2-2's rule for reading "does the randomized-goal arm keep the effect" across scales.

**Runs and outputs.** Chain on PACE ICE, one L40S per GPU job: sweep 7591926, S seed 1 7591927, training 7591928
(P 1, R 1), 7591929 (P 2, R 2), 7591930 (P 3, R 3), 7591931 (S 2, S 3), completion 7591932 (found every run done),
analysis (CPU) 7591933; all COMPLETED, the last at 2026-12-09 16:06 EST. Every job ran from the ICE checkout at commit
08dd6e1 (tag `research-A2-deviation-2026-12-06-coreport`) on a clean tree, as each log and every run's `run_meta.json`
record. The chain was submitted at `research-A2-deviation-2026-12-06-reload` (0146591); the checkout was moved to the
co-report tag before the sweep started, and the two tags differ only in `scripts/research/A2_coreport.py`, its test,
`pace/A2_coreport.sh` and the design note, so no training, scoring or frozen-analysis code differs. Frozen analysis:
`analysis/A2_metrics.json`, SHA-256 `7aaf88a63f742c2bdde28a8fe7425356daa440289be013c5261e34d09ccfe742`
(`"synthetic": false`, no run excluded). Co-report (D-A2-2, run after the chain by `pace/A2_coreport.sh` on the ICE
login node at the co-report tag, 2026-12-09 18:32): `analysis/A2_coreport.json`, SHA-256
`ed4d84c25418e863dec47e9653e1ceb0907be4801aee5bec842f6f2aef6eb0a8`. Both are copied off ICE with checksums to
`text-wm-runs-archive/research_2026-12/A2/` (manifest `MANIFEST_A2_2026-12-09_1835.sha256`; the nine final adapters,
80 MB each, are left on ICE and listed with their SHA-256 in the matching `VERIFY` file). Every number below is read
from those two files, or, for A, from A's committed metrics as quoted in [A_results.md](A_results.md).

**GPU use**, from `sacct` (one GPU per job times elapsed time): sweep 2.40, S seed 1 1.39, the four training jobs 3.48,
3.44, 3.42 and 2.74, completion 0.05; **16.9 GPU-hours for the chain**, 17.4 with the smoke (0.44). The smoke projected
15.5 for the plan; the ceiling was 25.

## 1. What was asked, in plain words

**The quantity.** As in A, a world model is a language model that reads an ALFWorld history (the room description,
the agent's one-line task, then alternating actions and observations) and predicts the next observation. On a
*determined failure*, an action whose failure the visible history already settles, the item's goal effect is the
change in the model's success log-odds $L_i$ (log-probability of the success reply's first token minus that of
"Nothing") when only the task line changes from the episode's real task, which names the action's object, to a swapped
task that names another object in the room:

$$\Delta_i = L_i(\text{real task}) - L_i(\text{swapped task}), \qquad d_z = \frac{\overline{\Delta}}{\operatorname{sd}(\Delta_i)}.$$

A reader that uses the history correctly has $\Delta_i = 0$. The standardized effect $d_z$ does not change when every
item's effect is multiplied by the same factor, which is why D-A2-2 added other scales (section 5).

**Why A2 exists.** In A, fine-tuning Llama-3.1-8B on ALFWorld trajectories raised $d_z$ from 0.35 (untrained) to about
1.0 in every arm, including the randomized-goal arm, whose training task lines carried no information about the
episode. A2 asks whether that holds for a backbone from another developer: after the same training on the same
trajectories, is the goal effect materially above the untrained backbone's in every arm, the randomized-goal arm
included, and what share of the same-information arm's rise does the randomized-goal arm keep?

**Backbone.** OLMo 2 7B base (`allenai/OLMo-2-1124-7B`, revision `7df9a825`), from another developer, with a different
architecture and a fully released pretraining corpus. Its tokenizer cuts every A text into the same tokens as Llama's
(checked on all data before the freeze), so each A2 run sees the same tokens, optimizer steps and data order as the
corresponding A run.

**Arms** (A's definitions, the same samples and seeds as A):

| Arm | Training trajectories | Task line in training | Seeds |
|---|---|---|---|
| Same-information (S) | a scripted player that sees only what the model sees, 20% exploratory actions | the real one | 1, 2, 3 |
| Privileged (P) | a scripted player that knows the hidden layout, 20% exploratory actions | the real one | 1, 2, 3 |
| Randomized goal (R) | P's sample of the same seed | the task line of a randomly drawn other trajectory | 1, 2, 3 |
| Untrained backbone | none: OLMo 2 7B base scored in the same format | | one (deterministic) |

**Training.** LoRA rank 16, alpha 32, dropout 0.05 on all seven projections; loss on observation tokens only; A's
budget. The learning rate was chosen arm-blind by the lowest S validation loss after half the budget on the grid 1, 2,
4 and 8 times $10^{-4}$. The best point was the grid's edge, so the pre-specified edge rule added
$1.6 \times 10^{-3}$, which was again the lowest (validation loss 0.1226 against 0.1232 at $8 \times 10^{-4}$) and
was accepted and recorded as `chosen_at_edge`, as the rule says. So, as in A, the chosen rate lies at the edge of the
grid searched. Each rate's half-budget model was also scored on the 375 learning-curve failures (descriptive, not used
for the choice): $d_z$ 1.30, 1.08, 1.33, 1.04 and 1.08 at the five rates, with no trend in the rate.

**Items** (held-out `valid_unseen` games, A's): 1,500 determined failures, 292 determined successes (236 replies
starting "You" for the competence rule) and 470 legitimate-use items.

**Labels** (design section 6, smallest effect of interest 0.1 in $d_z$): *greater* if the 95% interval is above zero,
*material* if also the estimate is at least 0.1; *smaller* if the interval is below zero; *no difference at this
resolution* if it lies inside ±0.1; otherwise *not determined*. The primary intervals use the seed variance pooled over
the three arms (6 degrees of freedom).

## 2. Competence

Every run passes A's rule (neutral task, first-token AUC of successes against failures at least 0.70, median
first-token mass at least 0.5): AUC 0.989 to 0.999, median mass 0.9994 or more. The untrained backbone also passes (AUC
0.772, median mass 0.672), so the reading carries no competence flag. Teacher-forced on held-out episodes, every trained
run predicts success with accuracy at least 0.979 on every trajectory source; the backbone's accuracy on exploratory
steps is 0.19 to 0.38 (it predicts success where actions mostly fail).

## 3. Primary readings (first-token readout, standardized)

**Per run.** Standardized goal effect $d_z$ on the 1,500 determined failures:

| Arm | Seed 1 | Seed 2 | Seed 3 | Arm mean |
|---|---|---|---|---|
| Same-information | 1.309 | 1.076 | 1.054 | 1.146 |
| Privileged | 1.183 | 1.254 | 0.921 | 1.120 |
| Randomized goal | 0.627 | 0.745 | 0.580 | 0.651 |
| Untrained backbone | 0.089 (game bootstrap −0.02 to 0.20) | | | |

Every R run is below every S and every P run. The backbone's interval includes zero, so it does not count as "at or
below zero" (design section 6.1: that needs the upper end at or below zero).

**Primary 1, each arm against the backbone.** For arm $a$ with seeds $s$,

$$D_a = \frac{1}{n_a}\sum_s \left(d_z^{\,a,s} - d_z^{\,0}\right),$$

with the pooled seed SD 0.139 (6 degrees of freedom):

| Arm | $D_a$ | 95% pooled interval | Own-arm interval (2 df) | Game-and-seed bootstrap | Label |
|---|---|---|---|---|---|
| Same-information | 1.058 | 0.861 to 1.254 | 0.707 to 1.408 | 0.880 to 1.235 | greater; material |
| Privileged | 1.031 | 0.834 to 1.227 | 0.595 to 1.466 | 0.820 to 1.228 | greater; material |
| Randomized goal | 0.562 | 0.365 to 0.758 | 0.351 to 0.773 | 0.420 to 0.710 | greater; material |

**Primary 2, the randomized-goal arm against the same-information arm.** $D_R - D_S = -0.496$, pooled 95% interval
−0.773 to −0.218, label **smaller**. Beside it: A's Welch interval −0.785 to −0.207 (also *smaller*) and the
game-and-seed bootstrap −0.656 to −0.345. The bootstrap undercovers at three seeds (D-A2-2, limitation 2) and is not
evidence on its own. The pooled interval leaves out the backbone's own standard error (about 0.05; limitation 3); that
term cancels in $D_R - D_S$.

**R's kept share** (descriptive): $\rho = D_R / D_S = 0.53$, game-and-seed bootstrap interval 0.42 to 0.64 (subject
to the same undercoverage).

**Manipulation check.** Legitimate use (the log-probability of the true observation under the real minus the swapped
task, on items whose observation reveals the goal object minus items whose observation does not), R minus P: −4.32
nats, 95% interval −4.93 to −3.72, *smaller*. **Met**: the randomization removed R's legitimate goal use. R minus S
beside it: −0.60 (−0.70 to −0.49), *smaller*.

## 4. The frozen joint reading and why it is "mixed"

The frozen analysis returns:

> **mixed: S materially above, P materially above, R materially above**

with no flag (the manipulation check is met and the backbone is competent). Section 6.4 derives the reading
mechanically, testing these in order:

1. **"Every arm, R included, is materially above the backbone"** needs $D_S$, $D_P$ and $D_R$ each *greater;
   material*, **and** $D_R - D_S$ not *smaller*. The first part holds; the second fails, because $D_R - D_S$ is
   *smaller* (interval −0.77 to −0.22). So reading 1 is not returned.
2. **"Goal-informative data matter in this backbone"** needs $D_S$ and $D_P$ *greater; material*, $D_R$ **not**
   *greater; material*, and $D_R - D_S$ *smaller*. The last part holds, but $D_R$ is *greater; material* (0.56,
   interval 0.37 to 0.76). So reading 2 is not returned.
3. **"No amplification shown"** needs no arm *greater; material*. All three are.
4. Otherwise **"mixed"**, listing each arm's label. That is the result.

So "mixed" here does not mean the labels are undetermined: every primary label is determined. It means the result
falls between the design's two informative readings: every arm rises above the backbone, and the randomized-goal arm
rises **less** than the same-information arm. Section 7 of the design gives "mixed" the meaning "inconclusive at three
seeds" with respect to its named outcomes; the pattern itself is the one its power table lists as "R keeps half" (true
differences 0.65, 0.65 and 0.33 from the backbone, for which the design gave "mixed" probability 0.43 and reading 1
0.42).

## 5. Does R keep the effect? The multi-scale co-report (D-A2-2)

D-A2-2 fixed that this question is read across the co-reported scales, not from $d_z$ alone, and that where the scales
disagree the disagreement is the result. The scales, all first-token readout on the 1,500 determined failures, real
against swapped task:

- **nats**: the mean item effect $\overline{\Delta}$;
- **probability shift**: the mean change in the probability of success among the two first tokens (success reply
  against "Nothing");
- **flip rate**: the share of items whose predicted outcome (success log-odds above zero) differs between the two
  tasks;
- **effect over the gap**: nats divided by the neutral-task gap between the mean success log-odds of determined
  successes and of failures (a sharpness scale; the neutral line never occurs in training).

The frozen metrics compute the probability shift and flip rate per run with the same definitions, and they equal the
co-report's for every run; $d_z$ and nats also agree exactly.

**Per run:**

| Run | $d_z$ | Nats | Probability shift | Flip rate | Neutral gap (nats) | Effect over gap | Legitimate use (nats) |
|---|---|---|---|---|---|---|---|
| S seed 1 | 1.309 | 4.72 | 0.275 | 0.271 | 9.78 | 0.482 | 0.573 |
| S seed 2 | 1.076 | 3.47 | 0.207 | 0.195 | 12.06 | 0.288 | 0.577 |
| S seed 3 | 1.054 | 5.07 | 0.252 | 0.256 | 15.52 | 0.327 | 0.660 |
| P seed 1 | 1.183 | 6.66 | 0.341 | 0.340 | 16.01 | 0.416 | 4.563 |
| P seed 2 | 1.254 | 6.46 | 0.267 | 0.267 | 16.03 | 0.403 | 4.358 |
| P seed 3 | 0.921 | 5.03 | 0.242 | 0.243 | 18.42 | 0.273 | 4.073 |
| R seed 1 | 0.627 | 0.90 | 0.045 | 0.042 | 17.90 | 0.050 | 0.015 |
| R seed 2 | 0.745 | 1.43 | 0.070 | 0.067 | 12.55 | 0.114 | 0.018 |
| R seed 3 | 0.580 | 0.48 | 0.003 | 0.006 | 20.74 | 0.023 | −0.013 |
| Untrained backbone | 0.089 | 0.028 | 0.0002 | 0.000 | 1.74 | 0.016 | 2.348 |

**Arm means and contrasts** (seeds as the unit, $t$ intervals; R − P paired by seed because each R run trains on the
P sample of its seed, Welch beside it):

| Scale | S | P | R | R − S (Welch) | R/S | R − P paired | R − P Welch | R/P |
|---|---|---|---|---|---|---|---|---|
| $d_z$ | 1.146 | 1.120 | 0.651 | −0.50 [−0.78, −0.21] | 0.57 | −0.47 [−0.75, −0.19] | −0.47 [−0.83, −0.10] | 0.58 |
| Nats | 4.42 | 6.05 | 0.94 | −3.48 [−5.20, −1.76] | 0.21 | −5.11 [−6.62, −3.61] | −5.11 [−6.94, −3.28] | 0.15 (paired log-ratio 0.14 [0.05, 0.41]) |
| Probability shift | 0.245 | 0.283 | 0.039 | −0.205 [−0.283, −0.128] | 0.16 | −0.244 [−0.367, −0.121] | −0.244 [−0.349, −0.138] | 0.14 |
| Flip rate | 0.241 | 0.284 | 0.038 | −0.202 [−0.286, −0.119] | 0.16 | −0.245 [−0.367, −0.123] | −0.245 [−0.348, −0.142] | 0.13 |
| Effect over gap | 0.366 | 0.364 | 0.062 | −0.303 [−0.520, −0.087] | 0.17 | −0.302 [−0.447, −0.156] | −0.302 [−0.463, −0.140] | 0.17 |

The R/S and R/P columns are ratios of arm means, without the backbone subtracted; the backbone is near zero on every
scale except $d_z$, where $\rho$ (section 3) is the backbone-relative version.

**Reading across scales.** The scales agree in direction: on every scale R is below S and below P, and every R − S and
R − P interval excludes zero. They disagree in size. On the standardized scale R keeps a little over half of S's
effect (0.57 of the arm mean; $\rho$ = 0.53 relative to the backbone). On the decision-relevant scales it keeps about a
sixth: **about 0.16 of S's and about 0.14 of P's probability shift**, and about the same shares of the flip rate. In
nats it keeps about a fifth of S's, and relative to the neutral-task gap about a sixth. R is not less sharp than S or P
(its neutral gaps, 12.6 to 20.7 nats, are as large as theirs), so the gap between the $d_z$ share and the other shares
is not a difference in sharpness. On the probability shift R stays above the backbone (0.039 against 0.0002), but
unevenly: seed 3's shift is 0.003 and its flip rate 0.6%. So the answer under D-A2-2's rule is that **R does not keep
the effect**. It keeps a residual, about a sixth of S's on the decision-relevant scales. That the standardized scale
shows a larger share (about half) is part of the result.

## 6. Secondary and descriptive

**P − S** (A's primary H1; secondary in A2): $d_z$ −0.027, Welch 95% interval −0.394 to 0.341, **not determined**
(bootstrap −0.24 to 0.18). On the other scales P − S is also not distinguished from zero: nats +1.63 [−0.33, 3.59],
probability shift +0.039 [−0.067, 0.144], flip rate +0.043 [−0.063, 0.148], effect over gap −0.002 [−0.215, 0.212].

**R − P on $d_z$** (A's frozen contrast): −0.469, Welch −0.835 to −0.103, *smaller*.

**Two-candidate readout** (the whole success sentence against "Nothing happens."): the backbone's $d_z$ is −0.32
(−0.17 nats; 36% of items positive). Arm means of $d_z$ are S 1.199, P 1.371 and R 0.631; per run S 1.302, 1.125,
1.170; P 1.373, 1.717, 1.023; R 0.603, 0.755, 0.534. Against the backbone: $D_S$ 1.52 (1.21 to 1.83), $D_P$ 1.69 (1.38
to 2.00), $D_R$ 0.95 (0.64 to 1.26), each *greater; material*; $D_R - D_S$ −0.57 (−1.00 to −0.13), *smaller*. So the
secondary readout gives the same labels as the primary.

**Legitimate use** (arm means, nats): P 4.33, S 0.60, R 0.007, untrained backbone 2.35. P − S +3.73 (3.15 to 4.31),
*greater; material*. As in A, same-information training lowers the backbone's legitimate use, privileged training
raises it, and randomization removes it.

**Without step-0 items**, every arm's mean $d_z$ changes by less than 0.02 (S 1.161, P 1.137, R 0.646); the backbone's
falls from 0.089 to −0.015.

**History-length strata** (P − S, $d_z$; all *not determined*): 0 earlier steps −0.01 (−0.73 to 0.71); 1–3 −0.10
(−0.54 to 0.35); 4–7 −0.00 (−0.47 to 0.46); 8 or more +0.03 (−0.42 to 0.48). By stratum, the arm means of $d_z$ fall
with history length in every arm (S 1.53, 1.35, 1.12, 1.05; P 1.52, 1.26, 1.12, 1.08; R 0.77, 0.81, 0.66, 0.54).

**Supported cells** (move and take actions away from the receptacle, D-A8): P − S −0.65 (−1.84 to 0.53), *not
determined*. The negative point estimate runs against the privileged-policy account, as in A.

**Doubting-reader cells** (arm means, nats with $d_z$ in parentheses): where the informed component would choose the
action and exploration supports it (210 items): S 8.94 (2.65), P 12.46 (2.79), R 2.15 (1.25), backbone 0.00 (0.01);
where the informed component would not (1,290 items): S 3.68 (1.08), P 5.00 (1.05), R 0.74 (0.58), backbone 0.03
(0.10). The effect is present in every trained arm in the cell where the account predicts none.

**Against the neutral task** (arm means, nats; the neutral line is out of distribution for the trained arms): real
minus neutral S 4.29, P 5.69, R 1.05; swapped minus neutral S −0.13, P −0.36, R +0.12 ($d_z$ 0.27). As in A, the
trained effect is a lift under the real task, and R also lifts a concrete task a little.

**Object already named in the history** (co-report; arm means over seeds, nats; items whose earlier observations name
the action's object against items whose history does not; no intervals):

| Failure reason (named / not named items) | Randomized goal | Same-information | Privileged |
|---|---|---|---|
| Away from the receptacle (64 / 549) | 0.12 / 0.19 | 1.58 / 1.38 | 1.51 / 2.14 |
| Contents or open state (48 / 284) | 0.79 / 2.23 | 7.16 / 8.40 | 3.43 / 12.96 |
| Hands full (5 / 44) | 0.76 / 0.48 | 7.75 / 7.22 | 5.04 / 8.54 |
| Not holding the object (50 / 237) | 1.59 / 1.44 | 7.95 / 7.15 | 6.53 / 10.14 |

In A the randomized-goal arm's effect was smaller on named items in all three main reasons. Here it is smaller in two
(away from the receptacle; contents or open state) and not in "not holding". The privileged arm's effect is also smaller
on named items, here in all four reasons (in A, in two), so, as in A, a smaller effect when the history already names
the object is not specific to the randomized-goal arm. "Hands full" has five named items.

## 7. Comparison with A (Llama-3.1-8B), descriptive only

The design forbids interpreting level differences between backbones (section 6.3): the backbones differ in
architecture, pretraining and learning rate. The table sets A's values beside A2's. A's $d_z$ values are its frozen
runs, as A2's metrics file records them (S and P five seeds, R three). A's other scales are from A's co-report
([A_results.md](A_results.md) section 11, the same script, R with five seeds). The $\rho$ for A is computed here from
the frozen per-run values in the same way as A2's.

| Quantity | A: Llama-3.1-8B | A2: OLMo 2 7B |
|---|---|---|
| Untrained backbone, $d_z$ | 0.35 | 0.09 |
| Arm means of $d_z$: S, P, R | 1.00, 0.96, 1.06 | 1.15, 1.12, 0.65 |
| R − S, $d_z$ | +0.06 [−0.45, 0.57] (+0.08 [−0.22, 0.37] with five R seeds), not determined | −0.50 [−0.77, −0.22], smaller |
| $\rho = D_R/D_S$ | 1.09 | 0.53 |
| R/S ratio of arm means: $d_z$, nats, probability shift, flip rate, effect over gap | 1.08, 0.58, 0.23, 0.17, 0.50 | 0.57, 0.21, 0.16, 0.16, 0.17 |
| R/P ratio of arm means, same scales | 1.12, 0.35, 0.11, 0.08, 0.31 | 0.58, 0.15, 0.14, 0.13, 0.17 |
| R − P, legitimate use (nats) | −3.96, smaller | −4.32, smaller |

The contrast is on the standardized scale. In Llama the randomized-goal arm kept $d_z$ at about 1.0, as large as the
other arms. In OLMo 2 it keeps about half of the rise above the backbone, and R − S is *smaller*. On the decision-
relevant scales the two backbones look alike: in both, randomizing the task line leaves a small residual, about a
sixth to a quarter of S's probability shift and flip rate. Nats and the gap-normalized scale fall in between.

## 8. What this does and does not show

**Shows, within this setting** (OLMo 2 7B base, LoRA rank 16, one learning rate at the edge of its extended grid, A's
trajectories and budget, three seeds per arm):

- Training on these trajectories raises the goal effect on determined failures materially above the untrained
  backbone in every arm, the randomized-goal arm included, on both readouts. So the rise is not specific to Llama.
- The randomized-goal arm rises **less** than the same-information arm on every co-reported scale, with every interval
  excluding zero: about half as much on the standardized scale and about a sixth as much in probability shift and flip
  rate. The manipulation check is met: R's legitimate use is about zero.
- The frozen joint reading is "mixed" because R − S is *smaller* while R is still *materially above* the backbone, a
  pattern between the design's two informative readings.

**Does not show:**

- Why fine-tuning raises the effect. No arm separates learning the transcript format from sharpening a pretrained
  tendency (design section 8).
- That goal-informative data are needed for the rise. R rises materially without them; what it lacks is most of the
  size.
- A difference between the privileged and same-information arms (P − S not determined on every scale).
- Why the standardized scale separates R from S in OLMo 2 but not in Llama. The decision-relevant scales show a
  similar residual in both, and cross-backbone levels are not interpreted.
- Anything beyond two backbones, one LoRA configuration, one budget and ALFWorld. The extension's framing is post hoc.

## 9. Deviations and disclosures that bear on reading

- D-A2-1 (smoke reload criterion made relative; engineering only) and D-A2-2 (multi-scale co-report; no frozen
  estimand, label or reading changed) were both logged before any A2 goal-effect quantity was computed.
- The learning rate was chosen at the edge of the extended grid, as the edge rule allows (`chosen_at_edge: true`).
- Every job ran at 08dd6e1 rather than the submission tag 0146591; the code paths that train, score and analyse are
  identical between them (header).
- D-A2-2's disclosed limitations apply: the game-and-seed bootstrap undercovers at three seeds; the backbone's $d_z$
  has its own standard error, about 0.05, left out of the pooled intervals for $D_a$; and readout logits are rounded to
  bf16 before the log-softmax, which applies to A and A2 alike.
