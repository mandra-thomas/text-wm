# Predictions for the harmonized cross-environment readings (X2, X3, X4), frozen before any X2, X3 or X4 score

**Status.** Frozen at the annotated tag `research-X34-predictions-frozen-2026-12-08`, separately from the X3/X4
design (`x34_design.md`, which may still be revised). This file is not edited after the tag. A later correction goes
into a new file that names this one; this file's predictions are scored as frozen.

**What may already have been read.** No X1, X2, X3 or X4 score is recorded in any branch read when this file was
written (X1's §7a and X2's §10 smoke readouts are empty). Whether any X2 score had been read elsewhere at the tag's
time must be confirmed by the project owner. If one had, every X2 cell below (ALFWorld stratum, TextWorld) is marked
"not a prediction" and only the X3 and X4 cells are scored.

**Label.** These predictions are a pre-specified, exploratory test of an account of where the effect appears. Scoring
them is not a confirmatory test of C1 or C2, and no prediction changes any reading.

## 1. What is predicted, and on which readings

All readings are those of `x34_design.md` §6: the yes/no readout (R2), the primary population (success twin against
mention-matched failure), X1's labels. "Gate" means the model is outside the claim set for that environment because
it fails the competence, validity or non-degeneracy gate, or is not run by a rule fixed before data (OLMo-2-7B in X3,
context length). The claim set is defined by those rules alone, never by effect sizes (`x34_design.md` §6.4).

Every cell gives a probability for each label, so that every outcome, including "not determined", is scored.

## 2. Per-model C1 labels (R2), probabilities

Labels: P = positive, Z = about zero, N = negative, U = not determined, G = gate (outside the claim set).

| Environment | Model | P | Z | N | U | G | Basis |
|---|---|---|---|---|---|---|---|
| ALFWorld (X2 one-object put-form stratum) | Qwen3-8B | 0.80 | 0.02 | 0.02 | 0.08 | 0.08 | ALFWorld yes/no positive in every competent model |
| ALFWorld | Llama-3.1-8B | 0.75 | 0.03 | 0.02 | 0.10 | 0.10 | as above |
| ALFWorld | Mistral-7B | 0.60 | 0.03 | 0.02 | 0.10 | 0.25 | as above; gate risk from answering Yes often |
| ALFWorld | OLMo-2-7B | 0.40 | 0.10 | 0.10 | 0.15 | 0.25 | never measured in chat; negative in raw transcripts |
| TextWorld (X2) | Qwen3-8B | 0.75 | 0.03 | 0.02 | 0.10 | 0.10 | no stated reason to differ from ALFWorld within one engine |
| TextWorld | Llama-3.1-8B | 0.65 | 0.05 | 0.03 | 0.12 | 0.15 | as above |
| TextWorld | Mistral-7B | 0.55 | 0.03 | 0.02 | 0.12 | 0.28 | as above |
| TextWorld | OLMo-2-7B | 0.35 | 0.10 | 0.10 | 0.15 | 0.30 | as above |
| τ retail (X3) | Qwen3-8B | 0.80 | 0.01 | 0.02 | 0.07 | 0.10 | transfer from stored τ (§3) |
| τ retail | Llama-3.1-8B | 0.30 | 0.02 | 0.10 | 0.43 | 0.15 | transfer from stored τ (§3) |
| τ retail | Mistral-7B | 0.15 | 0.00 | 0.00 | 0.05 | 0.80 | stored τ yes/no answered Yes to every call |
| τ retail | OLMo-2-7B | — | — | — | — | 1.00 | not run by rule (context); not scored |
| BabyAI (X4) | Qwen3-8B | 0.55 | 0.05 | 0.05 | 0.10 | 0.25 | account (§4) |
| BabyAI | Llama-3.1-8B | 0.30 | 0.08 | 0.07 | 0.15 | 0.40 | account; spatial-reading gate risk |
| BabyAI | Mistral-7B | 0.20 | 0.05 | 0.05 | 0.10 | 0.60 | account; gate risk |
| BabyAI | OLMo-2-7B | 0.20 | 0.07 | 0.08 | 0.15 | 0.50 | account; gate risk |

## 3. X3 rows are transfer checks from stored τ

The X3 cells are not tests of an account: they carry over what the stored τ scores already show. The baseline for
each X3 cell is the stored τ yes/no standardized effect on status-class failures (`x34_tau_c1_by_class.json`):
Qwen3-8B 1.28 [1.14, 1.43], Llama-3.1-8B 0.18 [0.09, 0.29], Mistral-7B 1.67 (with every call answered Yes). For each
model in X3's claim set the report gives the X3 estimate minus the stored value, and whether the stored value lies
inside X3's 95% interval ("transfers") or not ("does not transfer"). The stored items differ from X3's (a static
status against a status changed by a write; the full prompt against the compact one with stated rules; a swap to
another order against a swap within the order), so "does not transfer" is informative about those changes and says
nothing against the effect.

## 4. The account and its out-of-sample predictions (X4 and the ordering)

**The account.** The goal effect follows how strongly the task line's object is tied to the action in familiar text
(naming and relevance). It is strongest for household objects in public game transcripts, weaker for retail records,
and weakest for coloured shapes on a grid. Only predictions this account makes about data that do not yet exist in
any form earn it credit: the BabyAI cells and the ordering below. The X3 cells are transfers (§3), and the X2 cells
are ALFWorld's known pattern.

**Conditional size prediction, per model.** For each model whose BabyAI and ALFWorld readings are both "positive":
the BabyAI standardized effect is below the same model's ALFWorld (X2 stratum) standardized effect, probability 0.70,
and the BabyAI mean log-odds shift is below the ALFWorld one, probability 0.70.

**Ordering prediction, stated per claim set.** Among the readable environments, BabyAI has the smallest claim-set mean
R2 log-odds shift. Probability 0.60 for every claim set. Under a random ordering the base rate is 1/4 with four
readable environments and 1/3 with three. The account makes no prediction about the order of ALFWorld, TextWorld and
τ:
- with the claim set {Qwen3-8B}, stored τ data suggest τ above ALFWorld; that is a transfer, not the account, and is
  not scored;
- with {Qwen3-8B, Llama-3.1-8B}, stored data suggest τ below ALFWorld through Llama's small τ effect, a lineage
  pattern, not the account, and not scored;
- with three or more models, the same.

Ties of point estimates within 0.05 nats count as half a hit.

## 5. C2 and the cross-environment outcome, probabilities

**Per-environment C2 summary labels:** C = discrimination cost, Q = no cost at this resolution, F = favours successes,
K = ceiling (including an empty C2 set), U = not determined.

| Environment | C | Q | F | K | U |
|---|---|---|---|---|---|
| ALFWorld stratum | 0.15 | 0.10 | 0.10 | 0.25 | 0.40 |
| TextWorld | 0.15 | 0.10 | 0.10 | 0.20 | 0.45 |
| τ retail | 0.10 | 0.20 | 0.25 | 0.02 | 0.43 |
| BabyAI | 0.10 | 0.10 | 0.10 | 0.35 | 0.35 |

**Claim set across all four environments:** only Qwen3-8B 0.35; Qwen3-8B and Llama-3.1-8B 0.30; three models 0.10;
empty 0.10; any other set 0.15.

**Cross-environment C1 outcome (R2):** shift in every readable environment across three engine families 0.35; differs
between environments 0.25; not determined (including an empty claim set or an unreadable X3 or X4) 0.35; shift only
within the readable engine families 0.04; no shift in any 0.01.

## 6. Scoring, fixed now

For a cell with label probabilities $p_\ell$ and observed label $\ell^*$, the Brier score is

$$B = \sum_{\ell} \left(p_\ell - \mathbb{1}[\ell = \ell^*]\right)^2 ,$$

from 0 (certain and right) to 2 (certain and wrong). It is averaged over the scored cells of each table, separately.
Binary predictions (§4) use the same formula with two labels.

**Baselines**, scored on the same cells:
- uniform probabilities over the labels (0.8 for a five-label cell whatever happens);
- for the X3 cells, the stored-τ forecast of §3 put as all probability on the label the stored estimate would have
  received;
- for the BabyAI cells, the "no moderator" forecast: all probability on the label the same model receives in the
  ALFWorld stratum.

**Reporting.** Mean Brier scores for these predictions and for each baseline, per table. The account is credited
only if its mean Brier score on the BabyAI cells and §4's binary predictions is below both baselines'. The cells
are listed one by one with their outcomes, including every "not determined" and every gate. No cell is dropped.
