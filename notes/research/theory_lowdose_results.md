# Low-dose test of the source-posterior account: results (2026-12-15)

**Status.** The prediction record ([theory_ae_prediction_record_2026-12-14_lowdose.md](theory_ae_prediction_record_2026-12-14_lowdose.md))
was last changed and pushed on 2026-12-14 at 15:05 EST, tagged `research-theory-lowdose-2026-12-14` (bc25851) at 17:20, and the
training job started at 17:43. The theory is in [theory_agent_experience.md](theory_agent_experience.md), sections 5 and 7. The
analysis script was run unchanged from a clean checkout of that tag. Sections 1 to 4 are the frozen test. Section 5 is
**post hoc** and descriptive. Files: [PB_AN_analysis/TLD/](PB_AN_analysis/TLD/).

**Short version.** Mixing only 5% or 10% of episodes from a better-informed player into training data gives the model about
30% and 44% of the full distortion that purely privileged data produce. The distortion is an unjustified reliance on the task
line. The account fixed in advance predicted 31% and 43%. Proportional dilution predicted 5% and 10% and is excluded. The frozen
reading is **"Proposition D supported"** at both doses.

## 1. What was asked

**Setting.** A simulated house has six boxes, some locked, in which a key and a coin may be hidden. An episode is a task line
("find the key"), then six actions and their replies. A model is trained on episodes and predicts the reply to each action. A
*probe* is one fixed history plus one take action, scored under each task line; it is *uncertain* if the history does not settle
the outcome. A player that can
see the hidden layout (the *privileged* player) tends to take an object where the take will work. A model trained on its
episodes therefore learns that, when the task names an object, choosing to take it is a sign of success. For an actor that
cannot see the layout this is wrong. The wrong part is the **excess**: the model's change in log-odds of success when the task
line names the queried object rather than the other one, minus the change that the exact interventional probabilities justify.

**Question.** What happens when only a few training episodes come from the privileged player and the rest from a player that
sees only what the model sees?

- **Linear dilution:** 5% privileged episodes give 5% of the full excess.
- **The source-posterior account (Proposition D):** a learner of mixed data predicts as if it first asked "which player
  probably produced this transcript?". Where a choice is far more likely under the privileged player, even a rare privileged
  source dominates, so a small share already has a large effect.

Proposition D is Bayes' rule for a mixture of two sources, which is classical. The question was whether a fine-tuned language model
follows it.

**What was already known.** The prediction record discloses that an earlier three-seed study of the same model and worlds
(Workstream B) had mixtures at shares of 25 to 75%, at or above the exact curve. At 25% in LR1 the relative excess was about 0.80,
where the exact curve gives 0.68 and proportional dilution 0.25. A steep curve was therefore expected, and excluding proportional
dilution at lower shares is no surprise. What was new is the numerical match at 5% and 10%, which had never been trained.

**The measure.** For each seed and world, the relative excess is

$$
R = \frac{E_{\text{mixture}} - E_{\text{same-information}}}{E_{\text{privileged}} - E_{\text{same-information}}} .
$$

It is 0 if the mixture behaves like the pure same-information data and 1 if it behaves like the pure privileged data. If the
models learn the same fraction of every exact excess, that fraction cancels, so neither prediction has a free parameter.

## 2. What was run, in plain words

B2 is the earlier twelve-seed replication of Workstream B. Its recipe, probe file and stored runs are reused here.

| Arm | Training episodes | Runs | Origin |
|---|---|---|---|
| Same-information (S) | 20,000 from the player that sees only what the model sees | 24 | B2, stored |
| 5% mixture (M05) | the seed's S episodes, each swapped with probability 5% for one of the seed's P episodes | 24 | new |
| 10% mixture (M10) | the same with 10% | 24 | new |
| Privileged (P) | 20,000 from the player that sees the layout | 24 | B2, stored |

Both players also act at random on 20% of steps. The model is OLMo 2 1B with LoRA adapters, in B2's recipe. Each arm has 12 training seeds (3 to 14) in each of two worlds. In
LR1 the task line says nothing about the layout. In LR9 a named object is more likely to be present, and that legitimate part is
subtracted. The excess is measured on 900 uncertain probes per world. The unit of analysis is the seed.

## 3. Completeness, anchor and deviations

| Check | Result |
|---|---|
| Job | 7752725 completed, exit 0, 2 h 32 min on one H100 (2.5 GPU-hours) |
| Runs | 48 of 48 finished; no failed or retried run; 9,360 finite score rows in each |
| Comparators | all 48 B2 runs present, also trained on H100 |
| Configuration | each new run's configuration equals B2's S run of the same seed and world except for the arm name |
| Probe file | SHA-256 equal to B2's frozen one (39bb76e7…) |
| **Reproduction of B2** | B2's S run (seed 3, LR1) retrained here: validation loss 0.0680184 and excess 0.1057708 in both, and the score file is byte-identical |
| Seeds with both worlds | 12 (the amended rule needs 8) |

**Deviations:** none from the record. The command wrote its output to this analysis's own folder, not the folder named in the
theory note. It ran as CPU job 7759766.

## 4. The frozen test

**The rule.** Average the relative excess over the two worlds for each seed, then take the 95% interval over seeds. The reading is
"Proposition D supported" if the interval contains the source-posterior value and excludes the privileged share, "linear dilution
supported" in the reverse case, "neither prediction" if it excludes both, and "not determined" if it contains both. The 10% arm is
primary.

| Arm | Seeds | Relative excess | 95% interval | Source posterior predicts | Linear dilution predicts | Frozen reading |
|---|---|---|---|---|---|---|
| **10% (primary)** | 12 | **0.442** | 0.392 to 0.493 | 0.428 | 0.10 | **"Proposition D supported (primary)"** |
| 5% (secondary) | 12 | 0.299 | 0.255 to 0.343 | 0.308 | 0.05 | "Proposition D supported (secondary)" |

By world (reported by the frozen script; the record attaches no reading to single worlds):

| World | Arm | Relative excess | 95% interval | Source posterior | Linear | Range over seeds |
|---|---|---|---|---|---|---|
| LR1 | 5% | 0.313 | 0.247 to 0.379 | 0.359 | 0.05 | 0.188 to 0.546 |
| LR1 | 10% | 0.501 | 0.400 to 0.603 | 0.492 | 0.10 | 0.311 to 0.890 |
| LR9 | 5% | 0.285 | 0.217 to 0.353 | 0.257 | 0.05 | 0.164 to 0.477 |
| LR9 | 10% | 0.383 | 0.323 to 0.444 | 0.364 | 0.10 | 0.259 to 0.588 |

- In each world and at each dose, the interval contains the source-posterior value and excludes the linear one.
- **Per-seed signs.** All 48 low-dose runs have a positive relative excess, and all 48 lie above their privileged share.
- In nats, the mean excess in LR1 is 0.05 (S), 0.52 (5%), 0.81 (10%) and 1.66 (P). In LR9 it is 0.08, 0.49, 0.64 and 1.58.

**What this does and does not establish.** There were two rival predictions and four possible readings, and the data fall on one
prediction and far from the other. It was the first comparison of this theory with data that did not exist when the prediction was made. An interval that contains a
predicted value is compatible with it, not proof of it: at 10% any account predicting between 0.39 and 0.49 would pass. The two
doses share their S and P runs and their mixing draws, so they are not independent confirmations.

## 5. Post hoc, descriptive

Chosen after the reading was known (`scripts/research/theory_lowdose_posthoc.py`). Intervals are 95%, unadjusted.

### 5.1 Is the result driven by noisy denominators?

The seed-to-seed spread of the relative excess comes in large part from the privileged runs in the denominator (LR1, seed 4: the
privileged excess is only 0.97, which gives the outlying 0.890). Dividing the means instead of averaging the ratios (jackknife
intervals) gives nearly the same answer:

| World | 5% (exact) | 10% (exact) |
|---|---|---|
| LR1 | 0.295, 0.237 to 0.352 (0.359) | 0.472, 0.391 to 0.553 (0.492) |
| LR9 | 0.268, 0.206 to 0.329 (0.257) | 0.369, 0.313 to 0.426 (0.364) |

With this version the 5% arm in LR1 falls just below the predicted value. Averaged over the two worlds, as in the frozen rule, it is
0.281 (0.243 to 0.320) at 5%, against a predicted 0.308, and 0.421 (0.381 to 0.460) at 10%, against 0.428. The readings would be the
same.

B2's competence rule asks that, after a look has shown the object, the model predict at least half the exact success probability.
It removes one seed (the privileged run of seed 12 in LR1), and the frozen statistic becomes 0.303 (0.256 to 0.351) and 0.447 (0.392 to 0.502).

### 5.2 Is a common learned fraction plausible?

The prediction assumes that mixtures and privileged runs learn the same fraction of their exact excess. The privileged runs
learn 0.86 (LR1) and 0.83 (LR9). The mixtures learn 0.71 and 0.86 at 5%, and 0.83 and 0.84 at 10%. The assumption is roughly
right in three of the four cases. At 5% in LR1 the mixture learns less. Workstream B's earlier impression, from three seeds at
shares of 25 to 75%, that mixtures learn a *larger* fraction than privileged data is not seen at these lower shares. The higher
shares were not tested again.

### 5.3 Does the match hold inside the average?

By the number of actions already in the history (ratio of means, with the exact value in brackets):

| History length | LR1, 5% | LR1, 10% | LR9, 5% | LR9, 10% |
|---|---|---|---|---|
| 0 | 0.374 (0.384) | 0.515 (0.516) | 0.378 (0.384) | 0.515 (0.516) |
| 1 | 0.232 (0.306) * | 0.419 (0.418) | 0.177 (0.208) * | 0.264 (0.298) * |
| 2 | 0.181 (0.285) * | 0.351 (0.393) | 0.157 (0.157) | 0.213 (0.234) |
| 3 | 0.211 (0.289) * | 0.355 (0.402) | 0.215 (0.135) | 0.258 (0.211) |
| 4 | 0.372 (0.486) | 0.645 (0.689) | 0.268 (0.257) | 0.405 (0.385) |

A star marks intervals that exclude the exact value. Length 5 is left out because the privileged arm's exact excess there is
about zero (−0.03 and −0.05 nats), so the ratio has no meaning. With no history the match is within 0.01, but those probes are only
12 distinct questions with one exact value. The 5% arm in LR1 falls short at lengths 1 to 3, and both LR9 arms fall slightly short
at length 1. The pooled agreement therefore hides some shortfalls, all starred cases being below the exact learner.

The no-history probes are about one in eight, yet they supply 39 to 52% of the mixtures' excess. The result does not rest on them
alone: on lengths 1 to 5 only, the frozen statistic is 0.272 (0.198 to 0.347) at 5%, against an exact 0.277, and 0.425 (0.327 to
0.524) at 10%, against 0.391.

Ratios also hide levels. In nats, with no history, the models match the exact excess in LR1 (10%: 2.35 against 2.36) and slightly exceed
it in LR9 (2.47 against 2.36, interval 2.37 to 2.56). They fall below it once there is a history (length 2: 0.73 against 1.09). The privileged arm falls below in the same way (2.09 against 2.76),
which is why the ratio still fits.

**Length 5 separates the accounts.** There the privileged data's exact excess is about zero, so *any* fraction of it, linear
dilution included, predicts about zero for a mixture. The source posterior predicts a positive excess, because after a long
history a transcript's likely source still matters although purely privileged data no longer show an effect.

| Length 5, excess over same-information, nats | Observed | 95% interval | Seeds positive | Source posterior |
|---|---|---|---|---|
| LR1, 5% | 0.146 | 0.106 to 0.185 | 12 of 12 | 0.219 |
| LR1, 10% | 0.242 | 0.195 to 0.289 | 12 of 12 | 0.301 |
| LR9, 5% | 0.100 | 0.013 to 0.186 | 10 of 12 | 0.123 |
| LR9, 10% | 0.127 | 0.044 to 0.210 | 9 of 12 | 0.176 |

All four exclude zero, with sizes of 67 to 81% of the exact value. The exact learner would also have more excess from a mixture than
from purely privileged data here. The models' differences have that sign but are not determined: in LR1 +0.068 (−0.290 to +0.426)
at 5% and +0.165 (−0.193 to +0.522) at 10%, in LR9 +0.058 (−0.210 to +0.327) and +0.086 (−0.144 to +0.316).

### 5.4 Does each probe follow the source posterior, or a uniform fraction of the privileged pattern?

A rival with the same average would be that a mixture model shows the same fraction of the privileged effect on every probe.
The two differ from probe to probe, because the posterior depends on how telling each transcript is.

| Correlation over 900 probes, excess averaged over seeds | LR1, 5% | LR1, 10% | LR9, 5% | LR9, 10% |
|---|---|---|---|---|
| with the exact excess at that share | 0.82 | 0.90 | 0.90 | 0.92 |
| with the exact excess of pure privileged data | 0.66 | 0.72 | 0.61 | 0.62 |
| with the trained privileged models' own excess | 0.84 | 0.90 | 0.84 | 0.86 |

When both exact patterns enter one regression per seed, the source-posterior pattern carries the fit (slopes 0.57, 0.73, 0.76
and 0.87) and the pure-privileged pattern gets a slope near zero (−0.00, −0.02, −0.00 and −0.03; slightly but clearly negative at 10%). So the mixtures are not scaled copies
of the *exact* privileged pattern. 
Against the *trained* privileged models' own pattern the correlations separate less, because in LR1 that pattern is itself
correlated 0.92 to 0.93 with the source posterior's (0.87 to 0.89 in LR9). Both then get positive slopes (source posterior 0.20, 0.33,
0.57 and 0.68; trained privileged 0.15, 0.20, 0.07 and 0.07). History length separates them better. Subtract from each mixture
the one fraction of the trained privileged excess that matches its average. Under a uniform fraction nothing should remain at any
length. What remains is positive with no history (+0.36, +0.20, +0.53 and +0.70 nats) and negative after one action (−0.19, −0.16,
−0.25 and −0.29) and two (−0.24, −0.25, −0.17 and −0.25), in the order LR1 5%, LR1 10%, LR9 5%, LR9 10%. All twelve intervals
exclude zero. The exact account, treated the same way, has the same signs in every cell (+0.11, +0.11, +0.58 and +0.69 with no
history). A uniform fraction of the trained privileged effect is therefore rejected too. Slopes below 1 show that the models are
weaker than the exact learner.

### 5.5 Is dilution excluded if it is linear in probability instead?

Yes. If the mixture's *probabilities* were the share-weighted average of the two pure sources', the relative excess would be 0.099
at 5% and 0.174 at 10% (means of the two worlds). The frozen intervals start at 0.255 and 0.392.

## 6. What this implies, and limits

**Implication.** In this world, filtering most but not all of a better-informed agent's episodes is much less effective than its
share suggests: with 95% of episodes clean, about 30% of the full distortion remains, on average over this probe set. Here the size
could be computed in advance, because the simulator gives both how much more likely the informed agent is to make each choice and
what each source implies about the outcome. It also needs the learned fraction to be roughly common, which fails at 5% in LR1.

**Limits.** One model (OLMo 2 1B), one recipe, one simulated house, and a privileged player whose choices are very telling. The
curve would be flatter for a less distinctive player. Only two shares were new. The test covers uncertain outcomes only, and says nothing about outcomes the history settles or about planning.
Nothing here shows that the model represents the source explicitly; it shows that its predictions are close to those of a learner
that does.

## 7. Reproduction

```
python scripts/research/theory_lowdose_analysis.py --tld TLD/runs/OLMo-2-0425-1B --b2 B2/runs/OLMo-2-0425-1B \
  --probes B2/probes/probes.jsonl --curve notes/research/theory_ae_lowdose_curve.json --out theory_lowdose_result.json
python scripts/research/theory_lowdose_posthoc.py --tld TLD/runs/OLMo-2-0425-1B --b2 B2/runs/OLMo-2-0425-1B \
  --probes B2/probes/probes.jsonl --out theory_lowdose_posthoc.json
```

The independent review is saved verbatim in
[review_theory_lowdose_results_2026-12-15.md](review_theory_lowdose_results_2026-12-15.md). All its findings were accepted and fixed
here. One table differs by definition: the review expressed the exact account's leftover by history length with the *models'*
overall fraction, and section 5.4 uses the exact account's own.
