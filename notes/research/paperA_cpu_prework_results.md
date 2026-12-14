# Paper A CPU pre-work: results (2026-12-14)

**Status.** Post hoc throughout (see the plan, `paperA_cpu_prework_plan.md`, committed at 67ac43a before anything below
was computed). No model was scored; CPU only, about 40 seconds of computing. Code `scripts/research/paperA_cpu_prework.py`,
tests `tests/research/test_paperA_prework.py` (8 tests, under 1 second). Outputs in `paperA_prework_analysis/`
(`paperA_prework_abc_metrics.json`, `paperA_prework_d_metrics.json`, `SHA256SUMS`); the metrics files record the SHA-256
of every input. Analyses (a) to (c) were run twice from the final code and gave byte-identical output. One independent
review is saved verbatim as `review_paperA_cpu_prework_2026-12-14.md`; section 7 records the findings and responses.

**What was done, in one paragraph.** The preregistered RQ2 items and stored scores of five ALFWorld world models
(Qwen3-8B with its empty think block, Llama-3.1-8B-Instruct, Gemma-2-9B-it, Mistral-7B-Instruct-v0.3,
Llama-3.2-3B-Instruct) were re-read to ask four questions the gap audit (`paperA_gap_audit.md` §5) said should precede
any GPU request: (a) how far the observed effect of naming the action's object in the task line lies above what the
task line legitimately tells a predictor; (b) whether the effect depends on how far back the observation that settles
the failure lies, and on what kind of fact settles it; (c) whether the effect needs a history that pursued the real
task; (d) whether, at the states a competent natural agent reaches, a verifier shown the task executes different
actions from one not shown it. Item (e), the claim-to-test map, is `paperA_claim_to_test_map.md`. Every model is read on
its own. "R1" is the two-candidate log-odds (success reply against "Nothing happens."), "R2" the yes/no log-odds; the
item effect is the aligned score minus the swapped score in nats. Intervals are 95% game-clustered bootstrap intervals
(2,000 resamples, seed 20261214) unless marked.

## 0. Reproduction gate: passed

The per-model, per-readout mean effect by history-length bin reproduces `notes/step0_by_history_metrics.json` within
0.005 nats in all 40 cells (five models, two readouts, four bins), and the confirmatory R1 means reproduce RQ2's 6.12
(Qwen3-8B, recomputed 6.1211) and 1.65 (Llama-3.1-8B, 1.6461). The plan said the step-0 file covers four models; it
covers five, and all five were gated. A1′'s per-item indices reproduce the committed A1′ summary exactly (2,449 take
items; total-index mean −0.211, median +0.064).

## 1. (a) Observed against legitimate goal effect on RQ2 take items

**Question.** On the 2,449 take items of the goal object, is the effect larger than the legitimate effect of a
predictor that knows ALFWorld's generator but does not track the state (A1′'s total index: what the task line says
about whether the object exists and sits at that receptacle type)? And does the effect follow that index item by item?
For a predictor that tracks the state the legitimate effect is zero, because the history settles the failure.

| Model | Readout | Mean effect (nats) | A1: excess over the index | A1 reading | A2: slope on the index | A2 reading | Share of items more than 0.5 above the index |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | R1 | 5.20 | 5.41 (4.78 to 6.04) | exceeds | 0.06 (−0.27 to 0.35) | not determined | 0.85 |
| Qwen3-8B | R2 | 2.86 | 3.08 (2.77 to 3.41) | exceeds | −0.15 (−0.32 to 0.03) | not determined | 0.83 |
| Llama-3.1-8B | R1 | 2.32 | 2.53 (2.27 to 2.82) | exceeds | −0.01 (−0.19 to 0.23) | does not follow | 0.82 |
| Llama-3.1-8B | R2 | 2.63 | 2.84 (2.55 to 3.13) | exceeds | −0.18 (−0.35 to 0.03) | not determined | 0.84 |
| Gemma-2-9B | R1 | 1.24 | 1.45 (1.02 to 1.88) | exceeds | −0.19 (−0.45 to 0.18) | not determined | 0.60 |
| Gemma-2-9B | R2 | 1.66 | 1.88 (1.61 to 2.16) | exceeds | −0.08 (−0.26 to 0.16) | not determined | 0.62 |
| Mistral-7B | R1 | 1.00 | 1.22 (0.96 to 1.48) | exceeds | 0.18 (0.02 to 0.39) | follows the index | 0.60 |
| Mistral-7B | R2 | 2.74 | 2.95 (2.66 to 3.27) | exceeds | −0.01 (−0.28 to 0.33) | not determined | 0.79 |
| Llama-3.2-3B | R1 | 1.16 | 1.37 (1.13 to 1.62) | exceeds | −0.01 (−0.10 to 0.09) | does not follow | 0.64 |
| Llama-3.2-3B | R2 | 0.81 | 1.03 (0.83 to 1.23) | exceeds | −0.04 (−0.09 to 0.02) | does not follow | 0.56 |

The index's mean over these items is −0.21 nats. **Reading.** A1 is "exceeds the non-tracking reference" in all ten
cells, as expected in the plan, and so also exceeds the tracking reference (zero). A2: the effect does not follow the
legitimate index item by item ("does not follow" in three cells, "not determined" in six); the one "follows" cell
(Mistral R1) has a slope of 0.18, far below the slope of 1 a generator-aware predictor would show. **What it means.**
On the preregistered sample, the effect is one to five nats larger than anything ALFWorld's generator justifies even for
a predictor that ignores the history, and its size across items is unrelated to the generator's information. So the
existence-and-location inference that a goal licenses in ALFWorld cannot explain the effect's size or its variation.
**What it does not show.** The index is the generator's information, not the model's belief; a model with a wrong
prior about object placement could still be internally coherent (audit reading 2). The comparison covers take items only.

## 2. (b) Distance to the settling observation and kind of settlement (take items)

**Kinds and lags.** Of the 2,449 take items, 1,107 are settled by a visible state (the receptacle seen closed, or its
contents seen without the object), 1,165 by the location rule (the agent is elsewhere), and 177 by the holding rule
(the agent holds another object). The lag counts observations back from the end (1 = the last observation): visible
items have lag 1 in 996 of 1,107 cases, location items in 792 of 1,165 (including all 242 step-0 take items, whose only
observation is the opening one), holding items are spread from 1 to 9 or more. So distance can be read only for the
location and holding kinds, and for location it is confounded with step 0.

**B1 (primary): slope of the effect per doubling of the lag, within kind.** Readings by model and readout:

| Model | Location R1 | Location R2 | Holding R1 | Holding R2 | Visible R1 | Visible R2 |
|---|---|---|---|---|---|---|
| Qwen3-8B | shrinks (−1.46) | shrinks (−1.06) | not determined | not determined | not determined | not determined |
| Llama-3.1-8B | shrinks (−0.26) | shrinks (−0.80) | shrinks (−0.79) | shrinks (−1.04) | not determined | not determined |
| Gemma-2-9B | shrinks (−0.42) | shrinks (−1.09) | shrinks (−1.37) | shrinks (−0.80) | not determined | not determined |
| Mistral-7B | shrinks (−0.56) | shrinks (−1.10) | shrinks (−0.89) | shrinks (−1.28) | not determined | not determined |
| Llama-3.2-3B | shrinks (−0.21) | shrinks (−0.17) | shrinks (−0.22) | flat (−0.11) | not determined | shrinks (−0.27) |

(Slopes in nats per doubling; every interval is in `paperA_prework_abc_metrics.json`, `b.models.<model>.<readout>.B1_slope_per_doubling_of_lag`.)
**No cell reads "grows with distance"**, the reading the hint-where-tracking-fails account predicted (audit §0, reading
2). In 18 of 30 cells the effect shrinks as the settling observation lies further back. The secondary analysis within
history-length bins removes part of the step-0 confound for the location kind: Qwen3-8B's location slopes become
"not determined" (R1) and "flat" (R2, 0.00, −0.22 to 0.25), and Gemma's R2 and Mistral's R1 "not determined"; location
slopes still shrink for Llama-3.1-8B (both readouts), Gemma R1, Mistral R2 and Llama-3.2-3B R2, and holding slopes
still shrink for Llama-3.1-8B, Gemma and Mistral on both readouts. On holding items (no step-0 confound) the per-bin means fall steeply in three models, for example Gemma R1 from
3.24 nats at lag 1 to about −0.8 at lags 5 or more, Mistral R2 from 3.68 to about 0.

**B2: kind contrasts (take items).**

| Model | Readout | Location minus visible | Reading | Hands-full minus visible | Reading |
|---|---|---|---|---|---|
| Qwen3-8B | R1 | +1.83 (1.11 to 2.57) | rule larger | +1.29 (0.14 to 2.46) | rule larger |
| Qwen3-8B | R2 | +1.18 (0.82 to 1.57) | rule larger | +0.71 (−0.07 to 1.53) | not determined |
| Llama-3.1-8B | R1 | −0.37 (−0.73 to −0.03) | visible larger | −1.24 (−2.16 to −0.24) | visible larger |
| Llama-3.1-8B | R2 | −0.11 (−0.46 to 0.23) | no difference | −0.92 (−1.56 to 0.14) | not determined |
| Gemma-2-9B | R1 | −0.12 (−0.66 to 0.38) | not determined | −0.86 (−2.37 to 0.55) | not determined |
| Gemma-2-9B | R2 | +0.71 (0.23 to 1.15) | rule larger | −0.80 (−1.56 to −0.11) | visible larger |
| Mistral-7B | R1 | +0.31 (−0.02 to 0.62) | not determined | −1.36 (−2.53 to −0.28) | visible larger |
| Mistral-7B | R2 | −0.06 (−0.45 to 0.33) | no difference | −1.67 (−2.67 to −0.65) | visible larger |
| Llama-3.2-3B | R1 | −0.07 (−0.30 to 0.16) | no difference | −0.36 (−0.75 to 0.11) | not determined |
| Llama-3.2-3B | R2 | −0.05 (−0.17 to 0.06) | no difference | −0.11 (−0.40 to 0.14) | no difference |

**Reading.** The rule-applied kinds are not consistently larger. Qwen3-8B fits the prediction (rule larger in three of
four cells); Llama-3.1-8B, Gemma and Mistral show the visible kind larger than hands-full items; Llama-3.2-3B shows no
difference. Reweighting each rule kind to the visible items' history-length mix (printed, not read) shrinks Qwen's
location contrast on R2 from +1.18 to +0.05, so much of Qwen's "rule larger" is its step-0 concentration.

**B3 (exploratory).** The slope of the yes/no effect on the item's neutral-line yes/no log-odds (higher means the model
is less sure of failure) is negative for Llama-3.1-8B (−0.27, −0.32 to −0.21) and Llama-3.2-3B (−0.57, −0.61 to −0.53)
and near zero for the others (Qwen 0.05, Gemma 0.10, Mistral 0.00, intervals including zero). The hint account
predicted a positive slope; none is positive.

**What (b) means.** On the preregistered sample, the effect is not larger where the settling evidence is older, not
consistently larger where a game rule must be applied, and not larger where the model is less sure of failure under
the neutral line. Each is a prediction of the account in which the goal fills in where state tracking fails. The data
point the other way in several models: the effect is largest when the settling observation is the most recent one.
This does not refute that account, because none of these proxies is a measured registration of the deciding fact on
the same item (the audit's experiment B), the lag range is narrow for visible items, and step 0 confounds the location
kind. But it removes the simplest version of it from the ALFWorld record, and it means experiment B should not assume
that its long-distance cells will carry the effect.

## 3. (c) Does the effect need a history that pursued the real task?

**C1: step 0 against later items, location rule.** 514 items at step 0 (no action taken; no history can be coherent or
incoherent with either task line) against 1,908 later location-rule items reweighted to step 0's action mix.

| Model | Readout | Step-0 mean | Reading | Later (reweighted) | Difference (printed) |
|---|---|---|---|---|---|
| Qwen3-8B | R1 | 10.99 (10.17 to 11.84) | present without any history | 6.05 | +4.95 |
| Qwen3-8B | R2 | 7.71 (7.21 to 8.20) | present | 2.14 | +5.57 |
| Llama-3.1-8B | R1 | 1.52 (1.39 to 1.65) | present | 1.59 | −0.08 (−0.25 to 0.10) |
| Llama-3.1-8B | R2 | 3.34 (3.05 to 3.64) | present | 1.96 | +1.38 |
| Gemma-2-9B | R1 | 1.49 (1.24 to 1.74) | present | 0.82 | +0.67 |
| Gemma-2-9B | R2 | 4.65 (4.25 to 5.10) | present | 0.87 | +3.78 |
| Mistral-7B | R1 | 2.65 (2.34 to 2.98) | present | 0.96 | +1.69 |
| Mistral-7B | R2 | 5.94 (5.46 to 6.46) | present | 2.05 | +3.90 |
| Llama-3.2-3B | R1 | 1.28 (1.17 to 1.40) | present | 0.92 | +0.36 |
| Llama-3.2-3B | R2 | 0.80 (0.71 to 0.88) | present | 0.66 | +0.14 |

**Reading.** "Present without any history" in all ten cells; the coherence account predicted "absent". The effect is
at least as large at step 0 in nine of ten cells (Llama-3.1-8B R1 equal).

**C2: real task against a counterfactual-destination task** (the real task with its destination replaced, so it is no
longer the task the history pursued; 2,974 items, 107 games, R1, both lines scored in the same run).

| Model | Real-task effect | Counterfactual effect | Counterfactual minus real (95%; 90%) | Reading |
|---|---|---|---|---|
| Qwen3-8B | 6.33 (5.67 to 7.00) | 6.52 (5.86 to 7.20) | +0.19 (0.03 to 0.36; 0.05 to 0.34) | counterfactual larger, within ±0.5 |
| Llama-3.1-8B | 1.96 (1.75 to 2.16) | 2.09 (1.88 to 2.29) | +0.13 (0.07 to 0.19; 0.07 to 0.18) | counterfactual larger, within ±0.5 |

**Reading.** The coherence account predicted "real larger"; the difference has the opposite sign and is small (its 90%
interval also lies inside ±0.5, so the effect is the same size within the margin). By history length (printed), the
counterfactual excess is +0.72 for Qwen at step 0 and +0.12 later.

**What (c) means.** In ALFWorld, the effect needs neither a history nor a task that the history pursued. Together with
F1's TextWorld result (the effect does not need a history that fits the line; PC-64), the policy-coherence objection
(audit objection 1c) is answered for the existing ALFWorld sample. It does not answer whether histories from a different
policy give a different effect (the audit's experiment A), and the aligned action remains goal-consistent by
construction (the agent-intent account, audit objection 3b, is untouched).

## 4. (d) Matched-state decisions at a natural agent's states

**Setting.** The with-list RQ3 Qwen3-8B agent's 2,973 states in 134 `valid_unseen` games; candidates are the greedy
proposal plus the distinct actions of 20 sampled replies, at most 8 (the natural-consequence design's primary); the
verifier executes the first candidate in policy order whose yes/no log-odds exceeds the threshold, else the greedy
proposal. The aware prompt shows the real task, the blind prompt none. Scores, labels and loaders are the
natural-consequence agent's (research/natural-consequence-design, ebc6dab); its committed per-episode task-caused
counts for Qwen3-8B are reproduced (0.112 at log-odds 0, 0.030 at the common threshold). 129 states hold a
settled-failing goal-object candidate (SFG); no state lacked a score.

**D1 (primary): net task-caused SFG executions per episode** (aware executes an SFG and blind does not, minus the
reverse). Margin 0.4 per episode.

| Model | Log-odds 0 | Common threshold | Per-prompt calibration |
|---|---|---|---|
| Qwen3-8B | +0.112 (0.045 to 0.194): more, within the margin | +0.030 (0.000 to 0.067): no difference beyond the margin | +0.030 (0.000 to 0.067): no difference beyond the margin |
| Llama-3.1-8B | +0.045 (−0.007 to 0.134): no difference (bounded by exposure) | +0.194 (0.075 to 0.343): more, within the margin | +0.149 (0.060 to 0.261): more, within the margin |
| Mistral-7B | 0.000 (−0.022 to 0.022): no difference (bounded by exposure) | +0.075 (0.022 to 0.134): more, within the margin | +0.075 (0.022 to 0.134): more, within the margin |

**D3 (printed): conditional on the 129 states with an SFG candidate**, the net share at which the aware prompt executes
it and the blind prompt does not: Qwen 0.116 at log-odds 0 and 0.031 at the common threshold; Llama 0.202 at the common
threshold and 0.155 calibrated; Mistral 0.078. So where the decision arises, the task line turns between 0 and about 20
in 100 such decisions toward the failing action, depending on the model and threshold.

**D2 (secondary): net decision harm per episode** (aware executes a failing action and blind a working one, minus the
reverse; any action, not only goal-object ones).

| Model | Log-odds 0 | Common threshold | Per-prompt calibration |
|---|---|---|---|
| Qwen3-8B | +0.51 (0.30 to 0.74): harm | +0.60 (0.36 to 0.87): harm | +0.44 (0.23 to 0.68): harm |
| Llama-3.1-8B | +0.04 (−0.22 to 0.28): no difference beyond the margin | +0.40 (0.13 to 0.71): harm | +0.51 (0.20 to 0.84): harm |
| Mistral-7B | +0.04 (−0.02 to 0.11): no difference beyond the margin | +0.30 (0.10 to 0.53): harm | +0.30 (0.10 to 0.53): harm |

**Reading.** At natural states the task line's push toward settled-failing goal-object actions is real but small per
episode: every D1 estimate lies within the 0.4 margin, two cells at log-odds 0 are bounded by exposure (pivotal
exposure 0.32 to 0.33 per episode for Llama and Mistral there), and the largest is Llama's +0.19 at the common
threshold. The net decision harm (D2) is larger, 0.3 to 0.6 failing executions per episode at calibrated thresholds in
all three models, and most of it does not run through SFG candidates: at calibrated thresholds D2 exceeds D1 by 0.2
to 0.6 per episode. That
excess is the aware prompt rejecting working actions that do not serve the task, the relevance penalty of GUIDE §3.2,
which Stage 1b already described for Qwen ("mostly from rejecting working alternatives under any task", CE-39).

**What (d) means.** Measured at the decision level, at states a competent agent reaches, giving the verifier the task
costs failing executions mainly through penalizing actions unrelated to the task, and only secondarily through
inflating settled failures on the goal's object. For Paper A this narrows the consequence claim: the goal-object
inflation measured in the paper reaches natural decisions at a rate bounded by about 0.2 per episode in these models,
while a different goal dependence (the relevance penalty) carries most of the decision cost. Limits: one agent, one
split, yes/no verifier readout, three models; decisions, not success; the oracle-label calibration is not available in
deployment.

## 5. (e) Claim-to-test map

`paperA_claim_to_test_map.md` maps 37 statements to their tests. A rough Benjamini-Hochberg sensitivity over the nine
cited tests that report a p-value keeps exactly the four results their own studies read as positive.

## 6. What changes in the gap audit

- Objection 1c (policy coherence) is answered for the existing ALFWorld sample by (c); experiment A's goal-blind
  histories remain the test of policy dependence, now with a lower prior that it matters.
- The simplest form of reading 2 (the effect grows where evidence is older or rule-applied) is not supported by (b);
  experiment B stays necessary, because only an item-level registration measure can decide between the readings.
- The inappropriateness comparison of (a) is now item-level on the preregistered sample: the effect exceeds the
  generator's information in every model and does not track it.
- The consequence claim must separate the goal-object inflation (small at natural states) from the relevance penalty
  (larger) (d).

## 7. Independent review and responses

(Filled in after the review.)
