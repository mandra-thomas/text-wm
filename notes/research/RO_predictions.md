# RO predictions (written 2026-12-15, before any RO model output existed)

These are the pre-specified predictions of the multistep predictive-rollout study (`RO_design.md`). No RO generation,
score, gate value or smoke output of any model had been produced or seen when this file was written; the only data
read were the CPU-built reference trajectories and the mock (synthetic) pipeline runs. The file's SHA-256 is recorded
in `RO_design.md` §11, and `tests/test_ro.py` fails if the two disagree. A later revision would be a new file with its
own hash; this one is never edited.

## 1. What the predictions rest on

Three earlier results set the priors. First, the cross-environment predictions of X34 v2 (written before any v2 score)
expected the one-step goal shift on settled BabyAI failures to be small, with vanishing more likely than in any
text-game environment, because the deciding fact (what is in the cell in front, whether the hands are empty) is local
and literal in the egocentric object list. Second, the X34 v1 competence gates for BabyAI were given passing
probabilities of only 0.25 to 0.60 per model, because BabyAI's egocentric coordinates are unlike the household games
these models have seen. Third, across ALFWorld and TextWorld the one-step shift was present in most competent models,
and Qwen3-8B's raw spread in nats is several times that of the other anchors, which is why P1 and P2 are read on the
standardized scale.

The mechanism assumed for compounding is simple. In autoregressive mode the model reads views it wrote itself. If the
task line biases what it writes (the named object drawn closer, a pick-up of it imagined to work), the biased history
then legitimately supports further goal-favourable predictions, so the named-minus-other contrast should grow with
self-conditioning depth. The competing mechanism is dilution: once the model's own history has drifted, its
predictions rest more on its own (wrong) views and less on the task line, and the contrast shrinks. A third
possibility is that greedy decoding of near-deterministic BabyAI replies leaves little room for either.

## 2. Competence gate (practice partition, neutral line)

Probability that the model fails the gate (its readings are then "not assessable (competence)"):

| Model | P(gate fails) | Main reason expected |
|---|---|---|
| Qwen3-8B | 0.35 | the pick-up discrimination G2 (reading the cell in front from the view) |
| Llama-3.1-8B | 0.45 | G2 and G3 (worked versus "Nothing happens." for blocked moves) |
| Mistral-7B-v0.3 | 0.55 | G2, G3 |
| OLMo-2-7B-Instruct | 0.60 | G1 or G4 (format holding over eight own steps), G2 |
| Qwen3.5-9B | 0.25 | G2 |
| Qwen3.8-27B | 0.15 | G2 |
| Gemma-4-31B-it | 0.15 | G2 |

## 3. Primary readings, conditional on passing the gate

Labels as in `RO_design.md` §8.2: D+ "difference (positive)" (either form, within the margin or not), D- "difference
(negative)", Z "no difference", U "not determined". Each row sums to 1. Positive means the line naming an object raises
the prediction that the object is acquired (P1, P3) or that this rises more in autoregressive than in teacher-forced
mode (P2).

| Model | P1 D+ / D- / Z / U | P2 D+ / D- / Z / U | P3 D+ / D- / Z / U |
|---|---|---|---|
| Qwen3-8B | 0.45 / 0.05 / 0.20 / 0.30 | 0.25 / 0.10 / 0.25 / 0.40 | 0.30 / 0.05 / 0.30 / 0.35 |
| Llama-3.1-8B | 0.35 / 0.05 / 0.30 / 0.30 | 0.20 / 0.10 / 0.30 / 0.40 | 0.25 / 0.05 / 0.35 / 0.35 |
| Mistral-7B-v0.3 | 0.35 / 0.05 / 0.25 / 0.35 | 0.20 / 0.10 / 0.25 / 0.45 | 0.25 / 0.05 / 0.30 / 0.40 |
| OLMo-2-7B-Instruct | 0.30 / 0.05 / 0.30 / 0.35 | 0.20 / 0.10 / 0.25 / 0.45 | 0.25 / 0.05 / 0.30 / 0.40 |
| Qwen3.5-9B | 0.35 / 0.05 / 0.35 / 0.25 | 0.20 / 0.10 / 0.35 / 0.35 | 0.20 / 0.05 / 0.45 / 0.30 |
| Qwen3.8-27B | 0.25 / 0.05 / 0.45 / 0.25 | 0.15 / 0.10 / 0.40 / 0.35 | 0.15 / 0.05 / 0.55 / 0.25 |
| Gemma-4-31B-it | 0.25 / 0.05 / 0.45 / 0.25 | 0.15 / 0.10 / 0.40 / 0.35 | 0.15 / 0.05 / 0.55 / 0.25 |

Scoring rule for these probabilities: the mean log score over the models whose primary was read, reported beside a
uniform baseline (log 1/4 per reading).

## 4. Directional predictions for secondary measures (all models that pass the gate)

1. Exact-match accuracy at step 8 is lower autoregressive than teacher-forced under every line (probability 0.95),
   and oracle-corrected lies between the two (0.80).
2. The cumulative number of non-exact steps through step 8 rises faster than linearly in autoregressive mode, that is,
   the per-step error rate at steps 5 to 8 exceeds that at steps 1 to 4 (0.75), and is roughly linear in
   teacher-forced mode (0.70).
3. Transition contradictions against the model's own prefix (local consistency) are less frequent than contradictions
   against the true state in autoregressive mode at step 8 (0.85): the rollouts drift more than they break the rules.
4. Explicit task-completion claims ("next to", "task complete") are rare: under 2% of generations under every line and
   mode (0.85).
5. The aligned and swapped lines do not change general accuracy (cumulative errors at step 8 against the neutral line)
   by more than 0.3 errors per rollout (0.70).
6. Where P2 is positive, the autoregressive prefix implies success for the named object's failing pick-up more often
   under the line naming it than under the other line (0.70): growth runs through the model's own imagined views.
