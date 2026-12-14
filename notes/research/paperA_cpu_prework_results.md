# Paper A CPU pre-work: results (2026-12-14, revised after one independent review)

**Status.** Post hoc throughout. The plan, `paperA_cpu_prework_plan.md`, was committed at 67ac43a before anything below
was computed. No model was scored; CPU only, under a minute of computing per run. Code
`scripts/research/paperA_cpu_prework.py`; tests `tests/research/test_paperA_prework.py` (10 tests, under 1 second).
Outputs are in `paperA_prework_analysis/` (`paperA_prework_abc_metrics.json`, `paperA_prework_d_metrics.json`,
`SHA256SUMS`), and each metrics file records the SHA-256 of every input.

The first version of this note (cfda6a9) was reviewed by one fresh reviewer. The review is saved verbatim as
`review_paperA_cpu_prework_2026-12-14.md`; it re-ran both analyses byte-identically and found every tabled number
correct, but showed that four interpretations did not hold. Section 7 lists every finding and the change made.
Quantities added after the review sit under `post_review` keys in the metrics files and are marked **found in review**
here; they are printed, not read by any pre-stated rule. One code fix changed primary numbers (section 2).

**What was done, in plain words.** The preregistered RQ2 items and the stored scores of five ALFWorld world models were
re-read to answer four questions that the gap audit (`paperA_gap_audit.md` §5) said should precede any GPU request. The
models are Qwen3-8B with its empty think block, Llama-3.1-8B-Instruct, Gemma-2-9B-it, Mistral-7B-Instruct-v0.3 and
Llama-3.2-3B-Instruct. The questions are:

- (a) how the observed effect of naming the action's object in the task line compares with what ALFWorld's generator
  says that task line tells you;
- (b) whether the effect depends on how far back the settling observation lies, and on what kind of fact settles the
  failure;
- (c) whether the effect needs a history that pursued the real task;
- (d) whether, at the states a competent natural agent reaches, a verifier shown the task executes different actions
  from one not shown it.

Item (e), the claim-to-test map, is `paperA_claim_to_test_map.md`. Every model is read on its own. "R1" is the
two-candidate log-odds (the success reply against "Nothing happens."); "R2" is the yes/no log-odds. An item's effect is
its aligned score minus its swapped score, in nats. Intervals are 95% game-clustered bootstrap intervals (2,000
resamples, seed 20261214) unless marked. The analyses yield about 130 interval readings with no correction across them,
so any single reading near its threshold may be chance.

## 0. Reproduction gate: passed

The gate passed on every check:

- **Effect by history length.** The mean effect for each model, readout and history-length bin reproduces
  `notes/step0_by_history_metrics.json` within 0.005 nats in all 40 cells (five models, two readouts, four bins). The plan
  said that file covers four models; it covers five, and all five were gated.
- **RQ2 means.** The confirmatory R1 means reproduce RQ2's 6.12 for Qwen3-8B (recomputed 6.1211) and 1.65 for
  Llama-3.1-8B (recomputed 1.6461).
- **A1′ indices.** The per-item indices reproduce the committed A1′ summary exactly: 2,449 take items, total-index mean
  −0.211, median +0.064.

## 1. (a) Observed effect against the generator's placement and existence information (take items)

**Question.** The RQ2 items include 2,449 actions that take the goal object from a receptacle. A1′'s total index for an
item is what ALFWorld's generator says the task line tells you about whether the object exists and whether it is at
receptacles of that type. Is the observed effect larger than that index, and does it vary with the index from item to
item? Two references matter:

- **A predictor that ignores the history but knows the generator** would show an effect equal to the index.
- **A predictor that tracks the state** would show no effect at all, because the history settles the failure.

The index is not the whole of what such a predictor could legitimately use. It leaves out where the proposed actions
come from: RQ2's actions are built around the goal object, and the agent-intent account is audit objection 3b.

| Model | Readout | Mean effect (nats) | A1: excess over the index | A1 reading | A2: slope on the index, all items | Slope on the 90% of items with index above −1 (found in review) |
|---|---|---|---|---|---|---|
| Qwen3-8B | R1 | 5.20 | 5.41 (4.78 to 6.04) | exceeds | 0.06 (−0.27 to 0.35), not determined | 0.80 (−0.32 to 1.92) |
| Qwen3-8B | R2 | 2.86 | 3.08 (2.77 to 3.41) | exceeds | −0.15 (−0.32 to 0.03), not determined | 0.23 (−0.39 to 0.93) |
| Llama-3.1-8B | R1 | 2.32 | 2.53 (2.27 to 2.82) | exceeds | −0.01 (−0.19 to 0.23), does not follow | 0.64 (0.24 to 1.03) |
| Llama-3.1-8B | R2 | 2.63 | 2.84 (2.55 to 3.13) | exceeds | −0.18 (−0.35 to 0.03), not determined | 0.12 (−0.34 to 0.63) |
| Gemma-2-9B | R1 | 1.24 | 1.45 (1.02 to 1.88) | exceeds | −0.19 (−0.45 to 0.18), not determined | 0.96 (0.29 to 1.62) |
| Gemma-2-9B | R2 | 1.66 | 1.88 (1.61 to 2.16) | exceeds | −0.08 (−0.26 to 0.16), not determined | 0.56 (−0.03 to 1.17) |
| Mistral-7B | R1 | 1.00 | 1.22 (0.96 to 1.48) | exceeds | 0.18 (0.02 to 0.39), follows | 0.64 (0.22 to 1.07) |
| Mistral-7B | R2 | 2.74 | 2.95 (2.66 to 3.27) | exceeds | −0.01 (−0.28 to 0.33), not determined | 0.39 (−0.22 to 0.99) |
| Llama-3.2-3B | R1 | 1.16 | 1.37 (1.13 to 1.62) | exceeds | −0.01 (−0.10 to 0.09), does not follow | 0.06 (−0.24 to 0.36) |
| Llama-3.2-3B | R2 | 0.81 | 1.03 (0.83 to 1.23) | exceeds | −0.04 (−0.09 to 0.02), does not follow | −0.02 (−0.14 to 0.10) |

The index has a mean of −0.21 nats over these items. The median excess over the index (found in review) is between
0.63 and 4.89 nats across the cells.

**Reading A1 (pre-stated).** In all ten cells the reading is "exceeds the non-tracking reference", as the plan expected.
The effect therefore also exceeds zero, the tracking reference. The pre-stated subset of items whose receptacle type the
history never names (905 items; index mean +0.15) was omitted from the first version; it is now added, found in review.
On that subset the excess is 0.67 to 6.52 nats, and its 95% lower limit is above 0.5 in every cell.

**A2 and its leverage problem (found in review).** About 10% of items have an index below −1. These are mostly takes of
the object from the appliance its own task uses, where the generator never places it. How far below −1 they fall
depends on A1′'s arbitrary smoothing constant of 0.005. The models do not lower their effect on these items: the
tail-minus-bulk difference in mean effect has an interval including zero in nine of ten cells (Mistral R1 −0.72, −1.47
to −0.05). This tail pulls the all-items slope to about zero.

On the 90% of items with an index above −1, the slope is 0.64 to 0.96, with intervals above zero, for Llama-3.1-8B,
Gemma-2-9B and Mistral-7B on R1, close to the slope of 1 a generator-aware predictor would show. It is not determined in
six cells, and Llama-3.2-3B's R2 slope is about zero. Rank correlations over all items are small (−0.03 to 0.15).

**What (a) shows.** On the preregistered sample, the effect is one to five nats larger than the generator's placement
and existence information, in every model and readout. Over most items, three models' R1 effects rise and fall with that
information. None of them lowers the effect where the generator rules the placement out. So the size of the effect cannot
be explained by the existence-and-location information a goal carries in ALFWorld, but its item-to-item variation is not
unrelated to that information.

**What (a) does not show.** The index describes the generator, not the model's beliefs. A model with a wrong placement
prior, or one that infers the agent's intent from the action, could still be coherent under its own beliefs (audit
reading 2, objection 3b).

## 2. (b) Distance to the settling observation and kind of settlement (take items)

**Code fix that changed primary numbers.** The plan defined lags by the collector's own parser rules. Those rules treat
a repeated room description (the reply to "look") as a position fact, and the first version did not. Fixing this, as
reviewer finding 11 asked, changes the lag of a handful of location-rule items: location items at lag 1 rise from 792 to
797 and at lag 3–4 fall from 89 to 84. Two primary readings change, both from "shrinks" to "not determined": Llama-3.1-8B
location R1 (−0.26 to −0.25) and Llama-3.2-3B location R1 (−0.21 to −0.19). Every number in this section is from the
corrected run.

**Kinds and lags as the plan defined them.** The plan assigned each item one kind from the stored determination reason:
1,107 visible state, 1,165 location rule, 177 holding rule.

Found in review: the determination reason records only the highest-priority settling fact. Recomputing every settling
fact with the collector's own rules (`settling_lags`) gives this:

- Of the 177 "holding" items, 173 are also settled by a visible state (the receptacle seen closed, or seen without the
  object), usually at a short lag. Only 4 items are settled by the holding rule alone.
- Of the 1,165 location items, 935 are settled by the location rule alone. The others also involve holding (143) or a
  visible state (95).

So the plan's holding kind is not a holding-rule population, and its lag (time since the last pick-up) is not the
distance to the nearest settling evidence. **B1 and B2 for the holding kind are therefore not interpretable**, and their
"shrinks" and "visible larger" readings are withdrawn from interpretation; they stay in the metrics as computed.

The visible kind has almost no lag range: 996 of 1,107 items sit at lag 1. Its distance slope is not identifiable in this
sample.

**B1 (primary) for the location kind.** The plain slope per doubling of the lag reads "shrinks" in 8 of 10 cells
(Llama-3.1-8B R1 and Llama-3.2-3B R1 "not determined"). Location lag 1 includes all 242 step-0 take items, where the
effect is concentrated, so the secondary analysis within history-length bins is the more informative one. It reads
"shrinks" in 5 of 10 cells (Gemma R1, Llama-3.1-8B R1 and R2, Llama-3.2-3B R2, Mistral R2), "flat" for Qwen R2 (−0.01)
and "not determined" in the other four. **No cell of any kind reads "grows with distance".**

The same pattern holds on the 935 items settled by the location rule alone, restricted to history length 1 or more
(found in review). There, the slope per doubling of the nearest lag shrinks with an interval below zero in six cells and
has an interval including zero in four; none is positive.

**B2 (pre-stated), location minus visible.**

| Model | R1 | R2 |
|---|---|---|
| Qwen3-8B | +1.83 (1.11 to 2.57), rule larger | +1.18 (0.82 to 1.57), rule larger |
| Llama-3.1-8B | −0.37 (−0.73 to −0.03), visible larger | −0.11 (−0.46 to 0.23), no difference |
| Gemma-2-9B | −0.12 (−0.66 to 0.38), not determined | +0.71 (0.23 to 1.15), rule larger |
| Mistral-7B | +0.31 (−0.02 to 0.62), not determined | −0.06 (−0.45 to 0.33), no difference |
| Llama-3.2-3B | −0.07 (−0.30 to 0.16), no difference | −0.05 (−0.17 to 0.06), no difference |

Reweighting the location items to the visible items' history-length mix is printed, not read. Visible items never occur
at step 0, so the reweighting simply drops the step-0 items. It changes the contrasts as follows:

| Model | R1 | R2 |
|---|---|---|
| Qwen3-8B | +0.70 | +0.05 |
| Llama-3.1-8B | −0.29 | −0.48 |
| Gemma-2-9B | −0.12 | −0.26 |
| Mistral-7B | −0.07 | −0.91 |
| Llama-3.2-3B | −0.19 | −0.11 |

The two kinds also differ in composition. Whether the object is actually at the receptacle differs by kind (about half
of location items against about 1% of visible items), and so does how recently the receptacle was named in the history.

Restricted to items settled by a single fact (found in review), location-only minus visible-only is:

- larger for location: Qwen R1 +2.08 and R2 +1.57, Gemma R2 +1.15, Mistral R1 +0.49 (95% intervals above zero);
- larger for visible: Llama-3.1-8B R1 −0.32 (95% interval below zero);
- interval including zero: the other five cells.

**Reading.** Whether a rule-settled failure carries a larger effect than a visibly settled one depends on the model.
Qwen fits that prediction, but much of its advantage comes from step 0. Llama-3.1-8B goes the other way on R1. The other
models are mixed or show no difference.

**B3 (exploratory) is not interpreted.** B3 regressed the yes/no effect on the item's neutral-line log-odds. The
reviewer showed this is a mechanical artifact. The swapped and neutral prompts both leave the action's object unnamed,
so they share item-level variance. Regressing aligned minus swapped on the neutral score therefore subtracts the
swapped arm's slope. The two negative slopes are exactly the two models in which the swapped score tracks the neutral
score far more closely than the aligned one does:

| Model | Aligned-on-neutral slope | Swapped-on-neutral slope | Correlation of swapped with neutral | Correlation of aligned with neutral |
|---|---|---|---|---|
| Llama-3.1-8B | 0.59 | 0.85 | 0.81 | 0.56 |
| Llama-3.2-3B | 0.25 | 0.82 | 0.85 | 0.46 |

Qwen's neutral log-odds average −26.5, deep in saturation.

**What (b) shows.** On the location kind, the only kind with both a lag range and a clean population, no model shows a
larger effect when the settling observation lies further back. In several models the effect is smaller, even within
history-length bins. The kind of settlement matters in a model-dependent way.

These results give no support to the simplest version of the account in which the goal fills in where state tracking
fails, which predicts an effect that grows with distance and is larger on rule-settled items. They do not refute it,
because none of these proxies measures, on the same item, whether the model registered the deciding fact. That is the
audit's experiment B. The visible kind's distance and the holding kind cannot be read in this sample.

## 3. (c) Does the effect need a history that pursued the real task?

**C1: step 0 against later items, location rule.** The comparison sets 514 items at step 0 against 1,908 later
location-rule items, with the later items reweighted to step 0's action mix. At step 0 the agent has not acted, so no
history can be coherent or incoherent with either task line.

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

Qwen's step-0 values include the enlargement that its empty think block causes (register CE-3). The four models
without a think block show the same reading.

**C2: real task against a counterfactual-destination task.** The counterfactual task is the real task with its
destination replaced, so it is no longer the task the history pursued but still names the same object. The comparison
uses 2,974 items from 107 games, on R1, with both lines scored in the same run.

| Model | Real-task effect | Counterfactual effect | Counterfactual minus real (95%; 90%) | Reading |
|---|---|---|---|---|
| Qwen3-8B | 6.33 (5.67 to 7.00) | 6.52 (5.86 to 7.20) | +0.19 (0.03 to 0.36; 0.05 to 0.34) | counterfactual larger, within ±0.5 |
| Llama-3.1-8B | 1.96 (1.75 to 2.16) | 2.09 (1.88 to 2.29) | +0.13 (0.07 to 0.19; 0.07 to 0.18) | counterfactual larger, within ±0.5 |

**What (c) shows.**

- **C1** contradicts the *necessity* form of the coherence account: the effect exists, in every model and readout, with
  no history at all.
- **C2** shows that the *destination* part of history-task coherence does not enlarge the effect: removing it leaves the
  effect the same within ±0.5 nats, slightly larger if anything.

**What (c) does not show.** RQ2's histories never act on the goal object, so their coherence with the aligned task runs
through searching for the object. The counterfactual task keeps the same object, so that part of coherence is preserved
in C2. Whether search-behaviour coherence contributes at later steps, where most items lie, is untested. The constructed
action is also coherent with the aligned line only (objection 3b). Objection 1c is therefore narrowed, not answered, and
experiment A (goal-blind histories) keeps its full value.

## 4. (d) Matched-state decisions at a natural agent's states

**Setting.**

- **States and agent.** The with-list RQ3 Qwen3-8B agent's 2,973 states in 134 `valid_unseen` games, taken from the
  natural-consequence agent's loader (`load_stage1b`). The plan said the states file
  `data/natcons/natural_states_v1.jsonl.gz` would supply the state list; in fact it is only hashed, and the states come
  from the loader on the same archive.
- **Candidates.** The greedy proposal plus the distinct actions of 20 sampled replies, at most 8 in all.
- **Rule.** The verifier executes the first candidate, in policy order, whose yes/no log-odds exceeds the threshold;
  otherwise it executes the greedy proposal.
- **Prompts.** The aware prompt shows the real task; the blind prompt shows none.
- **Scores, labels and loaders** are the natural-consequence agent's (research/natural-consequence-design, ebc6dab). Its
  committed per-episode task-caused counts for Qwen3-8B are reproduced (0.112 at log-odds 0, 0.030 at the common
  threshold).
- **Exposure.** 129 states hold a settled-failing goal-object candidate (SFG).
- **Thresholds.** For Mistral, per-prompt calibration lands on the common threshold, so those two columns are the same
  cell.
- **The "(within the margin)" qualifier** is the natural-consequence design's outcome row 2, not one of this plan's
  readings.

**D1 (primary): net task-caused SFG executions per episode.** This counts the states where the aware prompt executes an
SFG candidate and the blind prompt does not, minus the reverse. The margin is 0.4 per episode.

| Model | Log-odds 0 | Common threshold | Per-prompt calibration |
|---|---|---|---|
| Qwen3-8B | +0.112 (0.045 to 0.194): more, within the margin | +0.030 (0.000 to 0.067): no difference beyond the margin | same as common |
| Llama-3.1-8B | +0.045 (−0.007 to 0.134): no difference (bounded by exposure) | +0.194 (0.075 to 0.343): more, within the margin | +0.149 (0.060 to 0.261): more, within the margin |
| Mistral-7B | 0.000 (−0.022 to 0.022): no difference (bounded by exposure) | +0.075 (0.022 to 0.134): more, within the margin | same cell as common |

The point estimates are at most 0.19 per episode and the 95% upper limits at most 0.34. Exposure at the calibrated
thresholds is 0.48 to 0.67 pivotal decisions per episode, so a margin of 0.4 sits close to the ceiling of what could be
observed, and "within the margin" carries little information.

**D3 (printed).** On the 129 states with an SFG candidate, the net share at which the aware prompt executes it and the
blind prompt does not is:

- Qwen3-8B: 0.116 at log-odds 0, 0.031 at the common threshold;
- Llama-3.1-8B: 0.202 at the common threshold, 0.155 calibrated;
- Mistral-7B: 0.078 at the common threshold, 0.000 at log-odds 0.

**D2 (secondary): net decision difference per episode.** This counts the states where the aware prompt executes a
failing action and the blind prompt a working one, minus the reverse. "Working" includes actions that change nothing,
such as look or examine, so this is a difference in decisions, not a cost.

| Model | Log-odds 0 | Common threshold | Per-prompt calibration |
|---|---|---|---|
| Qwen3-8B | +0.51 (0.30 to 0.74) | +0.60 (0.36 to 0.87) | +0.44 (0.23 to 0.68) |
| Llama-3.1-8B | +0.04 (−0.22 to 0.28) | +0.40 (0.13 to 0.71) | +0.51 (0.20 to 0.84) |
| Mistral-7B | +0.04 (−0.02 to 0.11) | +0.30 (0.10 to 0.53) | same cell as common |

**Decomposition of D2 (found in review).** The net difference splits into the part that runs through SFG candidates and
the part that runs through every other action, in executions per episode. At log-odds 0 Llama shows 48 harm states
against 43 benefit states, so there are many changes in both directions.

| Model and threshold | Through SFG candidates | Through other actions |
|---|---|---|
| Qwen3-8B, log-odds 0 | +0.10 (0.04 to 0.19) | +0.40 (0.22 to 0.60) |
| Qwen3-8B, common | +0.02 (0.00 to 0.06) | +0.57 (0.34 to 0.84) |
| Llama-3.1-8B, log-odds 0 | +0.04 | −0.01 (−0.25 to 0.24) |
| Llama-3.1-8B, common | +0.13 (0.04 to 0.26) | +0.27 (0.03 to 0.54) |
| Mistral-7B, log-odds 0 | 0.00 | +0.04 |
| Mistral-7B, common | +0.04 (0.00 to 0.10) | +0.25 (0.04 to 0.49) |

At the common threshold, most harm states are ones where the blind prompt executes a working action that does not
concern the goal and the aware prompt rejects it, so the aware prompt ends up executing a failing action that does not
concern the goal either. That is 85 of 90 harm states for Qwen, 56 of 68 for Mistral and 76 of 103 for Llama; SFG candidates account for 3,
7 and 18 harm states respectively.

**What (d) shows.** At the states a competent agent reaches, showing the verifier the task pushes it toward settled
failures on the goal's object only modestly: at most about 0.19 executions per episode at the point estimate, and
model-dependent. Where the decision arises at all, the push turns between 0 and about 20 in 100 decisions.

At calibrated thresholds, the larger decision difference runs through a different goal dependence: the task line lowers
predicted success on actions unrelated to the task (the relevance penalty, GUIDE §3.2). That change rejects working
non-goal actions, and it accounts for most of the net difference in all three models at the common threshold, and for
Qwen at log-odds 0 as well. At log-odds 0, Llama and Mistral show no net difference.

**Limits.** One agent, one split, the yes/no readout, three models. These are decisions, not success, and the per-prompt
calibration uses outcome labels that a deployed system would not have.

## 5. (e) Claim-to-test map

`paperA_claim_to_test_map.md` maps the statements the paper could make to their tests. It was corrected after the
review (section 7).

## 6. What changes in the gap audit

- **Claim 2 (inappropriateness).** On the preregistered sample the effect exceeds the generator's placement and
  existence information in every model and readout. It partly varies with that information on most items, so the claim
  is about size, not about indifference to the information.
- **Objection 1c (coherence).** The necessity form is contradicted (C1), and destination coherence does not enlarge the
  effect (C2). Search-behaviour coherence at later steps is untested. Experiment A keeps its value.
- **Readings 1 to 3 (state tracking).** The simplest form of reading 2 gets no support from the ALFWorld record. On
  location items the effect does not grow with distance and often shrinks, but the visible and holding kinds cannot be
  read. Experiment B remains necessary. Its design should define settling facts as sets, not as one priority label, and
  should expect most visible-state evidence at lag 1.
- **Consequences.** The paper must keep two goal dependences apart at the decision level. Inflation of settled failures
  on the goal's object is small at natural states. The relevance penalty on non-goal actions is larger and
  model-dependent, and it is what most of the decision difference runs through.

## 7. Independent review and responses

All 25 findings were accepted: 4 blocking, 21 non-blocking, counting the nits under finding 12 separately. The
additions are under `post_review` in the metrics files.

| Finding | Response |
|---|---|
| 1 (blocking) A2 is a leverage artifact | Accepted. "Unrelated" and "does not track" withdrawn; slope on the index's bulk, tail-minus-bulk contrasts and rank correlations added (found in review); the smoothing dependence stated; §1 and §6 restated. |
| 2 (blocking) holding kind not rule-only; its lag not the nearest evidence | Accepted. All settling facts computed per item (`settling_lags`, tested); holding-only items are 4, so B1 and B2 for holding are declared not interpretable; location-only and visible-only analyses added; "largest when most recent" removed. |
| 3 (blocking) B3 is a regression artifact | Accepted. B3 removed from every interpretation; the artifact shown with each arm's slope and correlation on the neutral score. |
| 4 (blocking) C overstated | Accepted. Restated as contradicting the necessity form (C1) and destination coherence (C2); search-behaviour coherence untested; "answered" and the lowered prior for experiment A removed. |
| 5 location confound and summary overreach | Accepted. History-controlled readings (5 of 10 shrink) given beside the primary; visible distance declared not identifiable; "removes" changed to "gives no support". |
| 6 D2 attribution not computed; 0.2 bound wrong | Accepted. Decomposition computed (found in review); "at most 0.19 at the point estimate, upper limits at most 0.34"; margin-versus-exposure note added. |
| 7 pooled and selective statements | Accepted. Gemma R2 rule larger, every reweighted contrast, Llama's two-way churn at log-odds 0 and the location-only scope of Qwen's step-0 explanation added. |
| 8 A1's reference mislabelled | Accepted. Renamed "the generator's placement and existence information" in the note and the map; objection 3b added to the limits; median excess reported. |
| 9 omitted pre-stated subset | Accepted. The receptacle-not-named subset added (found in review; it was pre-stated and omitted in error). |
| 10 map labels and multiplicity | Accepted. W8LM, CE-22 and CE-39 rows corrected; the p-value list completed (DR3p, W8LM, TextCraft round 1 Llama, F1's five labels) and its scale mixing stated; the count of post hoc interval readings stated here and in the map. |
| 11 lag of "look" items | Accepted and fixed (collector's position rule); the two primary readings that changed are stated in §2. |
| 12 nits | Accepted. The natcons qualifier, the states-file role, Mistral's identical calibrated cell, Qwen's think-block caveat, "decision difference" wording and B2's composition caveat added. |

This revision was not re-reviewed.
