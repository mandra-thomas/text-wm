# Low-dose test of the source-posterior account: results (2026-12-15)

**Status.** The prediction record ([theory_ae_prediction_record_2026-12-14_lowdose.md](theory_ae_prediction_record_2026-12-14_lowdose.md))
was committed, with an amendment, before any run existed, and tagged `research-theory-lowdose-2026-12-14` (bc25851). The
analysis script was run once, unchanged, from a clean checkout of that tag. Sections 1 to 4 are the frozen test. Section 5 is
**post hoc** and descriptive. Files: [PB_AN_analysis/TLD/](PB_AN_analysis/TLD/).

**Short version.** Mixing only 5% or 10% of episodes from a better-informed player into training data gives the model about
30% and 44% of the full task-line shortcut. The account fixed in advance predicted 31% and 43%. Proportional dilution
predicted 5% and 10% and is excluded. The frozen reading is **"Proposition D supported"** at both doses.

## 1. What was asked

**Setting.** In the simulated house, a model is trained on episodes and predicts the reply to each action. A player that can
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

Proposition D is Bayes' rule for a mixture of two sources, which is classical. The open question was whether a fine-tuned
language model follows it.

**The measure.** For each seed and world, the relative excess is

$$
R = \frac{E_{\text{mixture}} - E_{\text{same-information}}}{E_{\text{privileged}} - E_{\text{same-information}}} .
$$

It is 0 if the mixture behaves like the pure same-information data and 1 if it behaves like the pure privileged data. If the
models learn the same fraction of every exact excess, that fraction cancels, so neither prediction has a free parameter.

## 2. What was run, in plain words

| Arm | Training episodes | Runs | Origin |
|---|---|---|---|
| Same-information (S) | 20,000 from the player that sees only what the model sees | 24 | B2, stored |
| 5% mixture (M05) | the seed's S episodes with 5% replaced by the seed's P episodes | 24 | new |
| 10% mixture (M10) | the same with 10% | 24 | new |
| Privileged (P) | 20,000 from the player that sees the layout | 24 | B2, stored |

The model is OLMo 2 1B with LoRA adapters, in B2's recipe. Each arm has 12 training seeds (3 to 14) in each of two worlds. In
LR1 the task line says nothing about the layout. In LR9 a named object is more likely to be present, and that legitimate part is
subtracted. The excess is measured on 900 uncertain probes per world. The unit of analysis is the seed.

## 3. Completeness, anchor and deviations (checked before any contrast was read)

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

**What this does and does not establish.** The test had two named outcomes, and the data fall on one and far from the other. It
was the first comparison of this theory with data that did not exist when the prediction was made. An interval that contains a
predicted value is compatible with it, not proof of it: at 10% any account predicting between 0.39 and 0.49 would pass. The two
doses share their S and P runs and their mixing draws, so they are not independent confirmations.

## 5. Post hoc, descriptive

Chosen after the reading was known (`scripts/research/theory_lowdose_posthoc.py`). Intervals are 95%, unadjusted.

### 5.1 Is the result driven by noisy denominators?

The seed-to-seed spread of the relative excess comes largely from the privileged runs in the denominator (LR1, seed 4: the
privileged excess is only 0.97, which gives the outlying 0.890). Dividing the means instead of averaging the ratios (jackknife
intervals) gives nearly the same answer:

| World | 5% (exact) | 10% (exact) |
|---|---|---|
| LR1 | 0.295, 0.237 to 0.352 (0.359) | 0.472, 0.391 to 0.553 (0.492) |
| LR9 | 0.268, 0.206 to 0.329 (0.257) | 0.369, 0.313 to 0.426 (0.364) |

With this version the 5% arm in LR1 falls just below the predicted value. B2's competence rule removes one seed (a privileged
run in LR1), and the frozen statistic becomes 0.303 (0.256 to 0.351) and 0.447 (0.392 to 0.502).

### 5.2 Is a common learned fraction plausible?

The prediction assumes that mixtures and privileged runs learn the same fraction of their exact excess. The privileged runs
learn 0.86 (LR1) and 0.83 (LR9). The mixtures learn 0.71 and 0.86 at 5%, and 0.83 and 0.84 at 10%. The assumption is roughly
right in three of the four cases. At 5% in LR1 the mixture learns less. Workstream B's earlier impression, from three seeds,
that mixtures learn a *larger* fraction than privileged data is not repeated.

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
about zero (−0.03 and −0.05 nats), so the ratio has no meaning. With no history the match is within 0.01. The 5% arm in LR1 falls short at
lengths 1 to 3, and both LR9 arms fall slightly short at length 1. The pooled agreement therefore hides some real shortfalls,
all in the direction of learning less than the exact learner.

Ratios also hide levels. In nats the models match the exact excess with no history (LR1, 10%: 2.35 against 2.36) and fall
below it once there is one (length 2: 0.73 against 1.09). The privileged arm falls below in the same way (2.09 against 2.76),
which is why the ratio still fits.

Length 5 offers a sharper test that neither dilution nor a uniform fraction would pass: there the exact learner has *more*
excess from a 10% mixture than from purely privileged data (by 0.33 nats in LR1 and 0.22 in LR9). The models' differences have
that sign but are not determined: +0.165 (−0.193 to +0.522) and +0.086 (−0.144 to +0.316), with 7 of 12 seeds positive in each
world.

### 5.4 Does each probe follow the source posterior, or a uniform fraction of the privileged pattern?

A rival with the same average would be that a mixture model shows the same fraction of the privileged effect on every probe.
The two differ from probe to probe, because the posterior depends on how telling each transcript is.

| Correlation over 900 probes, excess averaged over seeds | LR1, 5% | LR1, 10% | LR9, 5% | LR9, 10% |
|---|---|---|---|---|
| with the exact excess at that share | 0.82 | 0.90 | 0.90 | 0.92 |
| with the exact excess of pure privileged data | 0.66 | 0.72 | 0.61 | 0.62 |
| with the trained privileged models' own excess | 0.84 | 0.90 | 0.84 | 0.86 |

When both exact patterns enter one regression per seed, the source-posterior pattern carries the fit (slopes 0.57, 0.73, 0.76
and 0.87) and the pure-privileged pattern gets about zero (−0.00, −0.02, −0.00 and −0.03). So the mixtures are not scaled copies
of the *exact* privileged pattern. Against the trained privileged models' own pattern the separation is weaker: both get positive
slopes (source posterior 0.20, 0.33, 0.57 and 0.68; trained privileged 0.15, 0.20, 0.07 and 0.07), and in LR1 the two
correlations are about equal. Part of what the mixtures show is thus shared with how this model learns from privileged data in
general. Slopes below 1 show that the models are weaker than the exact learner.

## 6. What this implies, and limits

**Implication.** In this world, filtering most but not all of a better-informed agent's episodes is much less effective than its
share suggests: with 95% of episodes clean, about 30% of the full distortion remains. The size can be computed in advance from
how much more likely the informed agent is to make each choice.

**Limits.** One model (OLMo 2 1B), one recipe, one simulated house, and a privileged player whose choices are very telling. The
curve would be flatter for a less distinctive player. Only two shares were new; the shares of 25% to 75% come from an earlier
three-seed study. The test covers uncertain outcomes only, and says nothing about outcomes the history settles or about planning.
Nothing here shows that the model represents the source explicitly; it shows that its predictions are close to those of a learner
that does.

## 7. Reproduction

```
python scripts/research/theory_lowdose_analysis.py --tld TLD/runs/OLMo-2-0425-1B --b2 B2/runs/OLMo-2-0425-1B \
  --probes B2/probes/probes.jsonl --curve notes/research/theory_ae_lowdose_curve.json --out theory_lowdose_result.json
python scripts/research/theory_lowdose_posthoc.py --tld TLD/runs/OLMo-2-0425-1B --b2 B2/runs/OLMo-2-0425-1B \
  --probes B2/probes/probes.jsonl --out theory_lowdose_posthoc.json
```
