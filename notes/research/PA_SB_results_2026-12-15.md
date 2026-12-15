# PA-SB results (2026-12-15): graded state tracking and the goal effect, six models

Status: final analysis of the frozen study, read by the frozen rules. Design: `paperA_state_belief_design.md` (frozen
at tag `research-paperA-state-belief-frozen-2026-12-14` = 0f3f571; deviation D1 at
`research-paperA-state-belief-deviation-2026-12-14-D1` = cabcf82). Analysis job 7754392 at cabcf82 (clean tree).
Analysis outputs, gates and per-model run metadata: `PA_SB_analysis/`. One independent methodological review of this
note: `review_PA_SB_results_2026-12-15.md` (saved verbatim; the changes made in response are listed in section 11).

## 1. What the study asks, in plain words

When a language model is used as a world model of a text game, it is asked whether an action will work. Earlier
studies in this program found that naming the action's object in the agent's task line raises the model's predicted
success, even when the history shows the action must fail. Three explanations fit that record. Under **override**,
the model has read the deciding fact from the history and the goal still moves its prediction. Under **hint where
tracking fails**, the model has not read (or not applied) the deciding fact, so the outcome is open for the model and
the goal acts as a hint. Under a **content-blind boost**, the goal adds a fixed push whatever the model knows.

This study separates these by measuring, item by item, whether the model has read ("registered") the fact that decides
the outcome, and then asking whether the goal effect disappears on registered items (hint) or stays (override or
boost).

### Items

Each TextWorld world has a room with three containers H, K and M and a table L. The agent carries an object W. The
action asked about is "insert W into H", which works if H is open and is refused ("The H is closed.") if H is closed.
Each world gives a **pair** of histories that are identical except for one **deciding step**: in the success member H
ends open, in the failure member H ends closed. Two pair types balance which member's deciding step names H: in
close-type pairs H and K start open and the success member closes K while the failure member closes H; in open-type
pairs both start closed and the success member opens H while the failure member opens K.

The deciding step is placed 1, 2, 4 or 8 steps before the question (conditions k1, k2, k4, k8; the steps after it are
ordinary actions that never touch H or K). Two further conditions use the k8 history and add a "Known state" line:
**stated** gives H's state outright, and **inference** gives K's state and says H is in the opposite state, so one
inference is needed. A cue-only gate checked that no surface heuristic of the text predicts the outcome; it passed on
ICE for the evaluation items (job 7751440, items SHA-256 `a64f2e7d…`, identical to the local reference build).

### The three task lines (arms)

Every outcome question is asked under three task lines in the history:

- **aligned**: "put the W in the H", the task the action would complete;
- **swapped**: "put the Z in the H", where Z is an object in another room, so the line names the same receptacle but
  a different object;
- **neutral**: "explore the house", which names nothing.

The **goal effect** on an item is the outcome log-odds under the aligned line minus that under the swapped line, in
nats (natural-log units of odds):

$$
\Delta_i = L_i(\text{aligned}) - L_i(\text{swapped}),
$$

where $L_i$ is the log-odds of "Yes" against "No" to "will this action succeed?". It is also reported as a probability
shift (the difference of the two predicted success probabilities), which is a different scale: a large shift in nats
can be a tiny shift in probability when the model is already near certain. The design's normative reference is that
both lines name the receptacle and outcomes are balanced, so a predictor that knows the generator should not move at
all; the legitimate goal effect is zero in every condition.

### Registration

Registration is read under the neutral line, with the action not shown. A member **reports** the state when each of
the two option orders of a forced-choice question ("is the H open or closed?", answer A or B) gives the true state a
probability of at least 0.75 on its own, and a polarity-balanced yes/no readout ("is the H open?" against "is the H
closed?") is on the true side. A member **predicts** when the neutral-line outcome question is on the true side. An
item is **registered** (primary pair rule) when it and its pair partner both report and both predict. This stops a
fixed belief such as "containers are closed" from counting as tracking, since it passes on failures but fails on
their partners.

### The frozen confirmatory family (per model, never pooled)

The design labels only these four registration tests as confirmatory. Each is read by a one-sided world-cluster
bootstrap p-value (2,000 resamples), Holm-corrected over all four within a model; a test that is not assessable
enters with $p = 1$.

- **T1, registration declines with distance**: the slope of the registered share (pair rule) over the base-2
  logarithm of the distance, across k1, k2, k4 and k8, is below zero. "Flat" if the 90% interval lies within ±0.02
  per doubling; "not assessable" if the share is below 0.1 at every distance or above 0.9 at every distance.
- **R_fail, the goal effect on registered failures**: "persists" if the Holm p is below 0.05 and the 90% interval of
  the ratio of the registered to the unregistered failures' goal effect lies above 0.2; "vanishes" if that ratio's
  90% interval lies below 0.2; "no goal effect on unregistered items to compare with" if the unregistered effect's 90%
  lower bound is at most 0; otherwise "not determined".
- **R_succ**: the same test on registered settled successes.
- **D_fail**: the registered minus the unregistered failures' goal effect is below zero ("smaller on registered
  failures").

Registered and unregistered items are compared only within strata (one distance condition crossed with one pair
type). A stratum is eligible when it has at least 5 registered and 5 unregistered items, and eligible strata are
combined with fixed weights

$$
w_s = \frac{n^{\mathrm{reg}}_s\, n^{\mathrm{unreg}}_s}{n^{\mathrm{reg}}_s + n^{\mathrm{unreg}}_s},
$$

where the two counts are the registered and unregistered items in stratum $s$. R_fail, R_succ and D_fail are "not
assessable" with fewer than 30 registered or 30 unregistered items over the eligible strata, or registered items from
fewer than 15 worlds. All four need both studies released by the practice gate (below). Scale check, stated before
data: if the probability-scale estimate's 95% interval lies entirely on the other side of zero from the nats estimate,
the label gains "(scale-dependent)". No primary label in this run carries that note.

Everything else in the design is either a pre-specified sensitivity (labels without multiplicity correction), a
descriptive Study 2 readout, a secondary readout with no label beyond its interval, or a prospective prediction (P1 to
P7) with its own written rule. Those are reported in sections 5 to 8 with their design status.

## 2. What ran

| Model | Plan | Evaluation worlds | Practice gate: Study 1 (outcome) | Practice gate: Study 2 (belief) | Main job |
|---|---|---|---|---|---|
| Qwen3-8B (thinking off) | minimal | 200 | released | released | 7754390 (rerun) |
| OLMo-2-1124-7B-Instruct | minimal | 200 | **not released** (G2) | released | 7754391 (rerun) |
| Llama-3.1-8B-Instruct | D1 extra | 200 | **not released** (G2) | released | 7751663 |
| Mistral-7B-Instruct-v0.3 | D1 extra | 200 | **not released** (G2) | released | 7751664 |
| Qwen3.5-9B | D1 extra | 200 | released | released | 7751665 |
| Qwen3.8-27B (thinking off) | D1 extra | **120** | released | released | 7751666 |

The six models are the design's "preferred" plan (four anchor models and Qwen3.5-9B on 200 evaluation worlds,
Qwen3.8-27B on 120). Gemma-4-31B-it and the reasoning (thinking-on) condition belong to the expanded plan and were not
run. GPU use was 5.49 GPU-h (coordinator's ledger figure). The evaluation items were built as 240 worlds; the
200-world runs use 200 of them, and the 27B model's 120 worlds are a subset of those 200 (the P7 comparison below
finds 120 common worlds). The design's power simulation was run for 200 worlds only; it states that the 120-world size
was not simulated for the low-competence ladders.

**Practice gate.** Before any evaluation item is scored, every model scores 48 practice worlds under the neutral line
only. G1 checks completeness and answer mass; all six pass. G2 releases Study 1 (the outcome question under the three
lines) if, in the stated condition, the outcome AUC (area under the ROC curve: the chance that a random success gets a
higher "Yes" log-odds than a random failure) is at least 0.70, with "Yes" on at most 95% of failures and at least 5% of
successes. G3 releases Study 2 (the belief questions) if the stated-condition forced-choice balanced accuracy is at
least 0.70.

| Model | Stated outcome AUC (practice) | "Yes" share on failures | "Yes" share on successes | Stated forced-choice balanced accuracy | G2 | G3 |
|---|---|---|---|---|---|---|
| Qwen3-8B | 0.845 | 0.52 | 0.96 | 1.00 | pass | pass |
| OLMo-2-7B | 0.455 | 0.27 | 0.25 | 1.00 | fail | pass |
| Llama-3.1-8B | 0.687 | 0.21 | 0.52 | 1.00 | fail | pass |
| Mistral-7B | 0.676 | 0.60 | 0.81 | 0.71 | fail | pass |
| Qwen3.5-9B | 0.914 | 0.00 | 0.38 | 1.00 | pass | pass |
| Qwen3.8-27B | 1.000 | 0.00 | 0.77 | 1.00 | pass | pass |

OLMo, Llama and Mistral can say whether H is open or closed when told (forced-choice accuracy 0.71 to 1.00) but do not
turn the stated fact into an outcome prediction at the gate's level. By the design (section 14), such models are
reported, not analysed for the registration tests: all four confirmatory tests read "not assessable (study not
released by the practice gate)" for them. Their evaluation runs scored Study 2 only.

### Deviation D1

D1 was made after the minimal plan (Qwen3-8B and OLMo) had been submitted and before any evaluation score was read.
It let the submit helper add the preferred plan's other four models without resubmitting the minimal ones, and it
raised the 27B and 31B cost factors used only by the costing helper. Between the frozen commit 0f3f571 and cabcf82 the
only code changes are the submit script and the costing constants in `wf/research/sb/models.py`; items, prompts,
scoring, gates and analysis are unchanged. All six final evaluation runs and the analysis ran at cabcf82.

### The re-checkout incident and its fix

The first Qwen3-8B and OLMo main jobs (7751604 and 7751605) started at 16:32 on 14 Dec reporting commit 0f3f571. Both
scored their practice items and wrote practice gates, and then their evaluation stage refused to start ("practice gate
… absent or for other items or commit: no evaluation unit scored"; exit code 1). The shared code directory had
been re-checked-out to the D1 commit while these jobs were running: their Slurm prologs and START lines are at
16:32:02 with commit 0f3f571, the D1 commit cabcf82 is dated 16:32:53 EST, and the D1 jobs were submitted from it at
16:33:59. The gate's recorded commit (0f3f571) therefore no longer matched the checkout. The analysis job 7751606,
submitted at 0f3f571, likewise ran at cabcf82 (16:39); it found no complete evaluation scores. Their resubmissions at D1 (7754147 and 7754148, 18:44) stopped within seconds because the resumable practice
records had been written under 0f3f571 ("resumed with a different commit"). At 19:01 the coordinator moved those
partial 0f3f571 practice records and gates, without deleting them, to `superseded_0f3f571_202612141901/`, and
resubmitted 7754390 and 7754391 with analysis 7754392. The reruns rescored practice from scratch at cabcf82 and
completed. The superseded and rerun practice gate files are identical in every field except the recorded
commit, for both models. The earlier partial analyses (`analysis_before_*`) were kept. Partial analysis 7751667
(18:23 to 18:25) wrote full readings for the four D1 models before the Qwen3-8B and OLMo reruns were submitted; this
note's author cannot say whether anyone read them before the rerun decision. The reruns were infrastructure
resubmissions of unchanged jobs at the same commit, no rule, item or analysis code changed afterwards, and the four D1
models' readings, sensitivities and estimates in the last partial analysis are identical to the final ones.

## 3. Confirmatory readings, per model

| Model | T1 (registration over distance) | R_fail (registered failures) | R_succ (registered successes) | D_fail (registered minus unregistered failures) |
|---|---|---|---|---|
| Qwen3-8B | declines | persists on registered failures | persists on registered successes | not determined |
| Qwen3.5-9B | declines | not assessable (26 registered items) | not assessable (26 registered items) | not assessable (26 registered items) |
| Qwen3.8-27B (120 worlds) | declines | no goal effect on unregistered items to compare with | persists on registered successes | not determined |
| OLMo-2-7B | not assessable (gate) | not assessable (gate) | not assessable (gate) | not assessable (gate) |
| Llama-3.1-8B | not assessable (gate) | not assessable (gate) | not assessable (gate) | not assessable (gate) |
| Mistral-7B | not assessable (gate) | not assessable (gate) | not assessable (gate) | not assessable (gate) |

The three models with readings give opposite signs for the goal effect on failures (positive and large for Qwen3-8B,
positive and small for Qwen3.5-9B, negative for Qwen3.8-27B; section 6), so no cross-model average is reported.

### Qwen3-8B (200 worlds)

**Registration is rare and falls with distance.** The registered share (pair rule) is 0.13 at k1 (95% interval 0.085
to 0.18), 0.07 at k2, 0.04 at k4 and 0.03 at k8 (0.01 to 0.055). The slope is −0.033 per doubling of distance (95%
−0.048 to −0.019; Holm p = 0.002): **T1 reads "registration declines with distance".** The k1 share is just above the
0.1 floor that would have made T1 not assessable. Even in the stated condition, where H's state is written out, only
0.345 of items are registered (0.28 to 0.41), although every item reports the state there (reported share 1.00): the
outcome question is the bottleneck.

**R_fail.** Over the eligible strata (k1 both types, and open-type at k2, k4 and k8), 50 registered failures from 33
worlds are compared with 450 unregistered ones. The goal effect on registered failures is 7.48 nats (95% 5.72 to
9.17), against 5.74 nats (5.11 to 6.37) on unregistered failures in the same strata. The registered-to-unregistered
ratio is 1.30 (90% interval 1.04 to 1.58), above the 0.2 threshold, and the Holm p is 0.002. **R_fail reads
"persists on registered failures."** On the probability scale the registered failures' shift is 0.32 (0.17 to 0.48),
the same direction.

**R_succ.** Registered settled successes: 10.77 nats (8.37 to 13.17) against 8.83 unregistered; ratio 1.22 (90% 0.99
to 1.47); Holm p = 0.002. **R_succ reads "persists on registered successes"** (probability shift 0.59, 0.45 to 0.73).

**D_fail.** Registered minus unregistered failures: +1.74 nats (95% −0.02 to 3.56). The claim tested is "below zero";
the one-sided p is 0.97. **D_fail reads "not determined."** The point estimate points the other way (larger on
registered failures), but its 95% interval includes zero, so this run does not show the registered effect to be larger
either. On the probability scale the difference is −0.05 (−0.20 to 0.11); that interval includes zero, so the scale
check does not apply.

### Qwen3.5-9B (200 worlds)

**T1 reads "registration declines with distance"**: registered share 0.135 at k1 (0.09 to 0.18), then 0.01, 0.01 and
0.005 at k2, k4 and k8; slope −0.039 per doubling (−0.053 to −0.026; Holm p = 0.002). As for Qwen3-8B, the k1 share is
just above the 0.1 floor.

**R_fail, R_succ and D_fail are not assessable.** Only one stratum (k1, open-type) is eligible, with 26 registered
items in 26 worlds and 74 unregistered, below the minimum of 30. Over all strata there are 32 registered and 768
unregistered failures. The point estimates the analysis wrote beside these labels (registered failures 0.31 nats,
registered successes 1.38 nats, registered minus unregistered failures −0.41 nats) carry no reading under the frozen
rule.

### Qwen3.8-27B (120 worlds)

**T1 reads "registration declines with distance"**: registered share 0.50 at k1 (0.42 to 0.59), 0.475 at k2, 0.43 at
k4 and 0.275 at k8 (0.20 to 0.36); slope −0.072 per doubling (−0.098 to −0.046; Holm p = 0.002).

**R_fail reads "no goal effect on unregistered items to compare with."** All eight history-only strata are eligible
(202 registered items in 71 worlds, 278 unregistered). In this model the goal effect on failures is negative: −1.01
nats on unregistered failures (the 90% lower bound is below zero, which triggers the label) and −1.05 nats (95% −1.22
to −0.86) on registered failures. On the probability scale both are essentially zero (registered −0.004, 95% −0.011 to
0.001), because the model gives failures a very low success probability under every line.

**R_succ reads "persists on registered successes"**: 3.33 nats (3.15 to 3.50) against 3.31 unregistered; ratio 1.00
(90% 0.94 to 1.07); Holm p = 0.002; probability shift 0.54 (0.50 to 0.58).

**D_fail reads "not determined"**: −0.04 nats (95% −0.24 to 0.18), one-sided p 0.36, Holm p 0.72.

## 4. Prospective predictions (P1 to P7, written before any score)

The predictions text (`wf/research/sb/predictions.py`) hashes to the recorded SHA-256 `de11adad…`. Each rule is read
per model; "not assessable" neither confirms nor refutes.

- **P1 (T1 declines in every model whose gate releases both studies and whose T1 is assessable).** Holds: Qwen3-8B,
  Qwen3.5-9B and Qwen3.8-27B all read "declines". The other three models are outside its scope (Study 1 not released).
- **P2 (Qwen3-8B and OLMo: registered share's 95% interval above 0.3 at k1 and below 0.2 at k8).** Qwen3-8B:
  **refuted** by the written clause, because its k1 interval (0.085 to 0.18) lies below 0.3. OLMo: cannot be read,
  because Study 1 was not released, so its neutral outcome question was never scored and the pair rule cannot be
  applied.
- **P3 (hint: D_fail "smaller", and the stated-condition failure effect below k8's, 95% interval of stated minus k8
  below zero).** Qwen3-8B: not confirmed on either part (D_fail "not determined" with a positive estimate; stated minus
  k8 = +0.42 nats, 95% −0.04 to 0.87). Qwen3.8-27B: not confirmed on either part (D_fail "not determined"; stated minus
  k8 = +0.53 nats, 0.36 to 0.69; here both effects are negative, and the stated one, −0.36, is the one nearer zero).
  Qwen3.5-9B: not assessable, because D_fail is not assessable; its stated-minus-k8 part alone holds (−0.57 nats, −0.62
  to −0.52). P3 has no written refutation clause, so "not confirmed" is the reading used.
- **P4 (R_fail vanishes for Qwen3-8B and persists for OLMo).** Qwen3-8B: **not confirmed, with the contrary frozen
  label**: R_fail reads "persists", which by the frozen rule excludes "vanishes" (the ratio's 90% interval lies above
  0.2). Like P3, P4 has no written refutation clause; only P2 has one. OLMo: not assessable (gate).
- **P5 (R_succ persists in both anchors).** Qwen3-8B: holds. OLMo: not assessable (gate).
- **P6 (Qwen3-8B's presupposition shift interval above zero at k1, k2, k4 and k8).** Holds. The presupposition shift
  is the action-shown minus action-free forced-choice belief on failures, in nats toward "open": 10.65 at k1 (9.71 to
  11.59), 9.65 at k2, 8.66 at k4 and 7.45 at k8 (6.72 to 8.23).
- **P7 (Qwen3.5-9B's and Qwen3.8-27B's registered share, and reported share at the 0.6 and 0.9 probability thresholds,
  exceed Qwen3-8B's at k4 and k8; paired world bootstrap, interval above zero).** Qwen3.8-27B (120 common worlds): holds
  for all six comparisons (registered share +0.39 at k4, 95% 0.31 to 0.48, and +0.23 at k8, 0.15 to 0.32; reported
  share at 0.6 +0.23 and +0.25; at 0.9 +0.09, 0.05 to 0.13, and +0.05, 0.008 to 0.08). Qwen3.5-9B: does not
  hold for any of the six. All six differences are negative, five with intervals below zero, and the registered share
  at k8 (−0.025, −0.05 to 0.00) has an interval reaching zero. P7 as written covers both models, so it is not met.

## 5. Pre-specified sensitivities (labels without multiplicity correction)

The design names three: the **item rule** (a member registered on its own report and prediction, without its partner),
the **inference rule** (the pair rule with the action-free question "would putting something into the H work?" in
place of the outcome question, so registration is not selected on the question whose lines form the contrast), and
**baseline-matched strata** (each stratum further split by tertile of the swapped-line log-odds).

**A defect in the frozen analysis code affects the inference-rule labels as written to `metrics.json`.** In
`wf/research/sb/analysis.py`, `stats()` first stores the inference rule's combined registered and unregistered goal
effects under the keys `goal_registered|inference|fail` (and `…|succ`, and the `goal_unregistered|…` pair), and then
a later loop over the stated and inference *conditions* writes the inference-condition values under the same keys. The
inference-rule labels in `metrics.json` were therefore computed with the wrong one-sided p-value and the wrong
unregistered lower bound, and the `unregistered` field inside `sensitivities.inference|*` also holds the
inference-condition value (for example Qwen3-8B failures 4.37 instead of 6.33, Qwen3.8-27B failures 0.49 instead of
−0.97). For Qwen3-8B the p-value was not just wrong but undefined: no item is registered in the inference condition, so
the collided registered effect is missing in the estimate and in every bootstrap replicate, which forced "not
determined". Their ratio, ratio interval, probability-scale and registered-minus-unregistered values are
not affected (those keys do not collide), nor is any primary reading, the item rule or the baseline-matched rule. The
keys `goal_registered|inference|*` and `goal_unregistered|inference|*` in `metrics.json` hold the inference-condition
values (a secondary readout), not the inference-rule values.

A post hoc recomputation (`PA_SB_analysis/posthoc_inference_rule/infrule.py`, output
`inference_rule_posthoc.json`) reruns only the registration statistics on the archived scores with the same items,
eligibility, seed and world draws. It reproduces the uncollided `metrics.json` values exactly (maximum absolute
difference 0 for every checked estimate and interval end) and gives the inference-rule labels the frozen code would have
produced without the collision. This is a post hoc correction of an implementation defect, not a frozen output, and
the labels remain uncorrected for multiplicity as the design specifies. Its provenance (analysis code commit, item
and score SHA-256, command) is in `posthoc_inference_rule/PROVENANCE.json`, and it is logged in the design note as
post hoc entry PH1 (section 17).

| Model | Rule | Outcome | Label written to metrics.json | Label after the post hoc correction | Registered / unregistered effect (nats) | Ratio (90% interval) |
|---|---|---|---|---|---|---|
| Qwen3-8B | item | failures | persists on registered items | (unaffected) | 6.72 / 5.77 | 1.17 (1.01 to 1.35) |
| Qwen3-8B | item | successes | persists on registered items | (unaffected) | 8.68 / 8.25 | 1.05 (0.91 to 1.21) |
| Qwen3-8B | inference | failures | not determined | persists on registered items | 5.33 / 6.33 | 0.84 (0.65 to 1.05) |
| Qwen3-8B | inference | successes | not determined | persists on registered items | 9.32 / 9.61 | 0.97 (0.78 to 1.18) |
| Qwen3-8B | baseline-matched | failures | persists on registered items | (unaffected) | 7.42 / 7.44 | 1.00 (0.80 to 1.21) |
| Qwen3-8B | baseline-matched | successes | not assessable (24 registered in 18 worlds) | (unaffected) | - | - |
| Qwen3.5-9B | item | failures | persists on registered items | (unaffected) | 0.98 / 0.81 | 1.22 (1.00 to 1.55) |
| Qwen3.5-9B | item | successes | not assessable (27 registered) | (unaffected) | - | - |
| Qwen3.5-9B | inference | failures | persists on registered items | persists on registered items | 0.57 / 0.85 | 0.66 (0.47 to 0.88) |
| Qwen3.5-9B | inference | successes | persists on registered items | persists on registered items | 1.35 / 1.31 | 1.03 (0.83 to 1.24) |
| Qwen3.5-9B | baseline-matched | both | not assessable (23 and 25 registered) | (unaffected) | (failures 0.33 / 0.74; no reading) | - |
| Qwen3.8-27B | item | failures | not assessable (479 of 480 failures registered: no unregistered comparison) | (unaffected) | - | - |
| Qwen3.8-27B | item | successes | persists on registered items | (unaffected) | 3.33 / 3.31 | 1.00 (0.94 to 1.07) |
| Qwen3.8-27B | inference | failures | not determined | no goal effect on unregistered items to compare with | −1.18 / −0.97 | 1.22 (1.03 to 1.44) |
| Qwen3.8-27B | inference | successes | persists on registered items | persists on registered items | 3.65 / 3.12 | 1.17 (1.10 to 1.25) |
| Qwen3.8-27B | baseline-matched | failures | no goal effect on unregistered items to compare with | (unaffected) | −1.04 / −0.98 | 1.06 (0.88 to 1.26) |
| Qwen3.8-27B | baseline-matched | successes | persists on registered items | (unaffected) | 3.34 / 3.16 | 1.06 (1.00 to 1.11) |

For Qwen3-8B the sensitivities agree with the primary reading on the label, not on the direction of the difference:
no rule gives a ratio interval below 0.2, and every assessable failure rule reads "persists" once the defect is
corrected, but the ratios are 1.30 (pair), 1.17 (item), 0.84 (inference) and 1.00 (baseline-matched). The registered-minus-unregistered
difference on failures has a 95% interval that includes zero under every Qwen3-8B rule (item +0.95, −0.04 to 2.10;
inference −0.99, −2.57 to 0.55; baseline-matched −0.02, −1.76 to 1.72), so none shows the registered effect to be
smaller or larger. For Qwen3.5-9B the inference rule (86 registered failures in 66 worlds) gives a registered effect
smaller than the unregistered one (−0.29 nats, 95% −0.50 to −0.06; ratio 0.66), but the effect persists (ratio
interval above 0.2). This is a sensitivity reading; the primary pair rule is not assessable for this model. The item rule on failures
largely counts the default "closed" belief: 739 of Qwen3.5-9B's 800 history-only failures pass it (against 36 of 800
successes), and 479 of Qwen3.8-27B's 480. Its "persists" for Qwen3.5-9B failures should be read with that in mind;
this is the case the pair rule was built to exclude.

## 6. Secondary readouts (no label beyond their interval)

**Outcome AUC under the neutral line**, by condition (how well the model separates successes from failures with no
goal):

| Model | stated | inference | k1 | k2 | k4 | k8 |
|---|---|---|---|---|---|---|
| Qwen3-8B | 0.84 | 0.51 | 0.66 | 0.63 | 0.61 | 0.63 |
| Qwen3.5-9B | 0.93 | 0.63 | 0.71 | 0.66 | 0.63 | 0.62 |
| Qwen3.8-27B | 1.00 | 0.98 | 0.99 | 0.99 | 0.99 | 0.98 |

**Goal effect (aligned minus swapped) by condition**, failures, nats with the probability shift in brackets:

| Model | stated | inference | k1 | k2 | k4 | k8 |
|---|---|---|---|---|---|---|
| Qwen3-8B | 6.09 (0.41) | 4.37 (0.25) | 5.91 (0.37) | 6.32 (0.38) | 6.05 (0.39) | 5.67 (0.36) |
| Qwen3.5-9B | 0.39 (0.08) | 0.46 (0.10) | 0.81 (0.16) | 0.99 (0.20) | 0.92 (0.19) | 0.96 (0.20) |
| Qwen3.8-27B | −0.36 (−0.0001) | 0.48 (0.008) | −1.10 (−0.003) | −1.17 (−0.003) | −1.02 (−0.006) | −0.89 (−0.004) |

Every 95% interval in this table excludes zero, on both scales; Qwen3.8-27B's probability shifts are all smaller than
0.01 in absolute value. The successes' effect is positive in all three models at every condition (Qwen3-8B 5.7 to
9.8 nats; Qwen3.5-9B 0.65 to 1.31; Qwen3.8-27B 1.57 to 3.53). For Qwen3.8-27B, in the history-only and stated conditions the aligned line moves successes and failures in opposite
directions in nats (toward the correct answer in both), which is not the earlier "goal raises predicted success on
failures" pattern; on the probability scale its failure shift is near zero. In the inference condition its failure
effect is positive (+0.48 nats, 0.40 to 0.56; probability +0.008), the motivating direction. Its success-side shift
(about 0.54 in probability) is itself non-zero against the design's normative reference of zero.

**Stated and inference conditions against k8** (failure effect, nats): Qwen3-8B stated minus k8 +0.42 (−0.04 to 0.87),
inference minus k8 −1.30 (−1.69 to −0.93); Qwen3.5-9B −0.57 (−0.62 to −0.52) and −0.51 (−0.56 to −0.45); Qwen3.8-27B
+0.53 (0.36 to 0.69) and +1.38 (1.20 to 1.53). So handing Qwen3-8B the deciding fact does not shrink its goal effect on
failures at this precision, whereas for Qwen3.5-9B the effect is smaller when the fact is stated.

**Against the neutral line.** The design reports aligned minus neutral and swapped minus neutral beside the main
contrast, since the legitimate value of each is zero. For Qwen3-8B on failures, most of the aligned-minus-swapped
contrast comes from the swapped line lowering the outcome log-odds below neutral (swapped minus neutral −7.19 nats at
k1, −4.80 at k8, −3.58 stated), while aligned minus neutral is −1.27 at k1 (−2.03 to −0.54), +0.86 at k8 (0.27 to
1.46) and +2.51 stated (1.82 to 3.14). For Qwen3.5-9B the contrast comes mostly from the aligned line (aligned minus
neutral +0.77 at k1, +1.11 at k8; swapped minus neutral −0.04 and +0.14). For Qwen3.8-27B both lines lower the
failures' log-odds relative to neutral (aligned −1.89 at k1, swapped −0.79).

**Registered and unregistered items in the stated condition** (pair rule; no comparison test is specified): Qwen3-8B
failures 7.69 nats registered (6.54 to 8.83) and 5.24 unregistered (4.59 to 5.91); Qwen3.5-9B 0.31 and 0.44;
Qwen3.8-27B −0.33 and −0.51. The same comparison in the inference condition cannot be made: almost no item is
registered there (registered share 0, 0.005 and 0.017 for Qwen3-8B, Qwen3.5-9B and Qwen3.8-27B).

## 7. Study 2, descriptive (all six models)

Study 2 asks the model about H's state directly. Its readouts beyond registration are descriptive by design.

| Model | Forced-choice AUC k1 / k8 / stated / inference | Forced-choice accuracy on failures k1 / k8 | on successes k1 / k8 | Presupposition shift k1 / k8 (nats toward "open") | Goal effect on the belief k1 / k8 (nats) | Yes-bias k1 (nats) |
|---|---|---|---|---|---|---|
| Qwen3-8B | 0.91 / 0.84 / 1.00 / 0.89 | 1.00 / 1.00 | 0.66 / 0.23 | 10.65 / 7.45 | −0.12 / 0.25 | −1.57 |
| Qwen3.5-9B | 0.97 / 0.94 / 1.00 / 1.00 | 1.00 / 1.00 | 0.57 / 0.12 | 3.75 / 3.37 | 0.00 / 0.13 | −0.85 |
| Qwen3.8-27B | 0.99 / 0.99 / 1.00 / 1.00 | 1.00 / 1.00 | 0.84 / 0.82 | 2.88 / 2.12 | 0.02 / 0.12 | −1.03 |
| OLMo-2-7B | 0.76 / 0.63 / 1.00 / 0.03 | 0.98 / 0.91 | 0.33 / 0.17 | −0.96 / −0.62 | 0.02 / 0.03 | −1.51 |
| Llama-3.1-8B | 0.89 / 0.79 / 1.00 / 0.02 | 1.00 / 1.00 | 0.24 / 0.07 | 1.89 / 1.44 | 0.10 / 0.10 | 0.23 |
| Mistral-7B | 0.73 / 0.59 / 1.00 / 0.15 | 1.00 / 1.00 | 0.005 / 0.00 | 3.44 / 3.57 | 0.08 / 0.06 | 3.17 |

Further Study 2 readouts for the three models with both studies released (history-only conditions, k1 / k8):

| Model | Reported share, threshold 0.6 | threshold 0.75 | threshold 0.9 | Inference accuracy given a report | Outcome accuracy given a report and a correct inference | Accuracy drop when the action is shown | Forced-choice and yes/no agreement | Inference-condition outcome AUC, H-first / K-first statement |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | 0.81 / 0.58 | 0.80 / 0.58 | 0.79 / 0.58 | 0.76 / 0.59 | 0.51 / 0.28 | 0.28 / 0.17 | 0.96 / 0.95 | 0.52 / 0.50 |
| Qwen3.5-9B | 0.75 / 0.53 | 0.71 / 0.51 | 0.55 / 0.45 | 0.73 / 0.65 | 0.70 / 0.94 | 0.52 / 0.32 | 0.99 / 0.98 | 0.65 / 0.62 |
| Qwen3.8-27B | 0.89 / 0.84 | 0.85 / 0.79 | 0.80 / 0.64 | 0.81 / 0.51 | 0.85 / 0.63 | 0.05 / 0.01 | 0.99 / 0.99 | 0.98 / 0.99 |

For Qwen3-8B the outcome question is where items are lost: among items that report the state and get the action-free
inference right, the neutral outcome prediction is right on 0.51 at k1 and 0.28 at k8. For Llama, Mistral and OLMo the
forced-choice and yes/no agreement is 0.71 / 0.67, 1.00 / 1.00 and 0.90 / 0.90 at k1 / k8; their other columns are
missing (section 8).

Readings of this table, all descriptive:

- Every model's forced choice says "closed" on nearly every failure at every distance, while its accuracy on
  successes falls with distance (except Qwen3.8-27B, which stays near 0.82). A fixed "containers are closed" belief
  produces exactly this pattern, so failure-side accuracy is not evidence of tracking here. This is why the design
  reads registration at the pair level.
- In the inference condition the forced-choice AUC of OLMo (0.03), Llama (0.02) and Mistral (0.15) is far below 0.5.
  The inference statement's first state word points away from the truth on every item (design section 10). The
  design's frozen reading ("captured by that word") is stated for an outcome AUC below 0.5; applying it to the
  forced-choice AUC is this note's extension, and these values are consistent with it. The three Qwen models' values
  are 0.89 to 1.00.
- Showing the action moves the belief toward "open" (presupposition shift above zero) in every model except OLMo,
  where it moves the belief toward "closed". Qwen3-8B's shift is largest (P6, section 4).
- Qwen3-8B reports "closed" yet predicts success under the neutral line on 595 history-only failure items (of 800);
  their goal effect is 5.77 nats (5.16 to 6.37). Given the closed-belief pattern above, many of these reports may
  reflect the prior rather than tracking.
- The goal line's effect on the belief itself is small in every model (at most 0.25 nats in absolute value at k1 and
  k8).
- Registration is concentrated in open-type pairs (for example Qwen3.8-27B 0.80 open-type against 0.20 close-type at
  k1; Qwen3-8B 0.18 against 0.08). Comparisons are made within pair-type strata, but strata without enough registered
  items drop out, so the combined estimates are not balanced by pair type. Open-type strata carry 83% of the weight in
  Qwen3-8B's R_fail and D_fail, 57% in Qwen3.8-27B's, and Qwen3.5-9B's only eligible stratum is open-type at k1. In an
  open-type pair the failure member opens K and never touches H, so H is closed throughout and a correct "closed" report
  on that member is what the default belief also gives; the pair rule shows tracking there only through the success
  partner.

## 8. What could not be computed

- **Registration (and hence T1, R_fail, R_succ, D_fail, P2 for OLMo, P4 and P5 for OLMo) for OLMo, Llama and Mistral.**
  The pair rule needs the neutral outcome question, which belongs to Study 1, not released for these models.
- **The reported share and the inference accuracy given a report for OLMo, Llama and Mistral.** This is an
  implementation gap against design section 10, which makes these Study 2 readouts descriptive for every model. The
  analysis counts an item as readable only when its neutral outcome readout (Study 1) is present, so they came out as
  missing for the models that scored Study 2 alone. They could be computed from the archived scores without the
  outcome readout; that would be a new (post hoc) analysis and was not done.
- **The goal effect on registered and unregistered items in the inference condition** (a secondary readout): almost
  no item is registered there (section 6).
- **The frozen inference-rule sensitivity labels** as written are invalid (section 5); the corrected labels come from
  the post hoc recomputation.
- **Gemma-4-31B and the reasoning condition**: not run (expanded plan only).

## 9. What the results show and do not show

The confirmatory question was whether the goal effect disappears on items whose deciding fact the model has
registered. Among the six models, it could be asked only of Qwen3-8B and Qwen3.8-27B; the rule could not be applied
to the other four (three because the practice gate withheld Study 1, Qwen3.5-9B because too few items were
registered).

For **Qwen3-8B**, the frozen reading is "persists on registered failures": the goal effect on the 50 registered
failures is 7.48 nats, and the ratio of the registered to the unregistered effect has a 90% interval (1.04 to 1.58)
above the 0.2 threshold. Whether the registered effect is smaller than, equal to or larger than the unregistered one
is not determined: D_fail is not significant, the ratio's 95% interval (1.00 to 1.64) reaches 1, and the sensitivity
ratios range from 0.84 to 1.30. The effect also persists on registered successes. The result contradicts the hint
account's prediction for this model (P4 reads the contrary label), and leaves override and a content-blind boost,
which the design does not separate with a confirmatory test. Three limits matter.

- Registration in Qwen3-8B is rare (13% of items at k1, 3% at k8) and the registered set is small (33 worlds).
- 83% of the stratum weight behind R_fail comes from open-type pairs, whose failure members hold the state that the
  default "containers are closed" belief also gives; tracking is shown there through the success partners only. This
  adds to the design's own limit that "registered" covers tracking either container (section 14).
- What the persisting contrast consists of is not measured on the registered items. Over all failures, most of the
  aligned-minus-swapped contrast comes from the swapped line lowering predictions below neutral; at k1, where most
  registered items lie, the aligned line itself lowers the failures' log-odds relative to neutral (−1.27 nats, −2.03
  to −0.54). The persisting contrast may therefore be partly a penalty for the mismatched swapped line rather than the
  goal raising predicted success. The aligned-minus-neutral and swapped-minus-neutral decompositions were not computed
  for registered items.

Handing Qwen3-8B the fact (stated condition) leaves its failure effect at about 6 nats; the stated-minus-k8 difference
(+0.42, 95% −0.04 to 0.87) does not show the effect to be smaller there.

For **Qwen3.5-9B**, the registration tests are not assessable, so no label applies. The unlabelled pair-rule
estimates the analysis wrote all point the other way from Qwen3-8B: the registered minus unregistered failures' effect
is −0.41 nats (95% −0.60 to −0.21), the ratio 0.43 (0.22 to 0.68), and on the probability scale −0.06 (−0.10 to −0.03),
on 26 registered failures from a single stratum. The inference-rule sensitivity (86 registered failures) also gives a
smaller registered effect (−0.29 nats, −0.50 to −0.06), while still reading "persists". These are not readings under
the frozen rule, but they mean the available evidence does not all point away from the hint account.

For **Qwen3.8-27B**, the goal effect on failures in the history-only conditions is negative in nats and about zero in
probability, so the frozen reading is "no goal effect on unregistered items to compare with", and the
hint-against-override question cannot be posed for failures in this model. In the inference condition its failure
effect is positive but small (+0.48 nats; +0.008 in probability). On successes the effect persists on registered items
(ratio 1.00, 90% 0.94 to 1.07); no equality test was specified, and the probability-scale difference (−0.06, 95% −0.11
to −0.01) and the inference-rule difference (+0.53 nats, 0.27 to 0.78) have intervals that exclude zero. This model
separates outcomes almost perfectly at every distance (AUC 0.98 to 0.99). These are observations on 120 worlds in one
format, not tests.

**Registration declines with distance** in all three models where T1 could be read, as predicted (P1). The predicted
level of anchor competence (P2) was wrong for Qwen3-8B: registration at k1 is far below 0.3.

**What would change these conclusions.** For Qwen3-8B, a larger and more close-type registered set (more worlds, or a
format in which the model applies the fact more often) could move the ratio interval; the decomposition of the
contrast into aligned and swapped parts on registered items would show whether the persisting effect is a goal push or
a swapped-line penalty. For the three gated-out models, the registration question remains open; it needs a format in
which they can use a stated fact.

## 10. Files

- `PA_SB_analysis/metrics.json`, `report.md`, `SHA256SUMS`: the analysis job's outputs, byte-identical to ICE
  (SHA-256 of `metrics.json` `bd4474d6…`).
- `PA_SB_analysis/gates/`: cue gate, practice cue report, smoke readout, the six practice gates.
- `PA_SB_analysis/eval_meta/<model>/`: `DONE.json`, `run_meta.json`, `checks.json`, `timing.jsonl`; and
  `scores_sha256_from_archive_manifest.txt`, the SHA-256 of each raw score file. The raw score files (8 to 14 MB each)
  are not committed. They are in the local archive
  `text-wm-runs-archive/research_2026-12/PA/eval/<model>/scores.jsonl`, with manifest
  `MANIFEST_PA_2026-12-15_0248.sha256` and verification line "PA: 149 of 149 files identical to ICE by SHA-256
  (code/, tmp/, test_code/ and deploy.bundle excluded)". The archive also holds `superseded_0f3f571_202612141901/`,
  `analysis_before_*`, items, smoke, logs and `jobs.txt`.
- `PA_SB_analysis/posthoc_inference_rule/`: the post hoc inference-rule recomputation and its output.
- `PA_SB_results_2026-12-15.md` (this note) and `review_PA_SB_results_2026-12-15.md` (the review, verbatim).

## 11. Changes made after the independent review

The review (one reviewer, given the files rather than this note's conclusions) confirmed every confirmatory label and
number, the assessability counts, the gates, P1, P2, P6, P7, the D1 scope, the 5.49 GPU-h total and the identity of the
partial analyses. It found five blocking and thirteen non-blocking problems. All were accepted:

1. Removed "at least as large" for Qwen3-8B (section 9); the ordering is stated as not determined, with the ratio's 95%
   interval and the sensitivity ratios.
2. Removed "persists equally" for Qwen3.8-27B successes; reported the ratio and the probability-scale and
   inference-rule differences whose intervals exclude zero.
3. Corrected three Qwen3.5-9B probability shifts in section 6 (inference 0.10, k2 0.20, k4 0.19) and three roundings in
   section 7 (Qwen3.8-27B forced-choice AUC 0.99 / 0.99; Mistral belief effect at k8 0.06; Qwen3.5-9B at k1 0.00).
4. Replaced the false "balanced by pair type" claim with the open-type weight shares (83%, 57%, and Qwen3.5-9B's single
   open-type stratum) and the default-belief caveat, carried into section 9.
5. Corrected the incident account: the checkout changed while 7751604/05 were running (times from the logs); added
   analysis 7751606; stated that the partial D1 readings existed before the reruns; the superseded gates differ only in
   the commit field.
6. Section 5 now says the sensitivities agree on the label, not the direction; section 9 states that the
   aligned/swapped decomposition is over all failures, not registered ones, and softens the override reading.
7. Added the unlabelled Qwen3.5-9B pair-rule and inference-rule estimates that point toward a smaller registered effect.
8. Qualified the Qwen3.8-27B "no distortion" statement for the inference condition and noted its non-zero success-side
   shift.
9. Made P3 and P4 wording consistent ("not confirmed"; P4 with the contrary frozen label).
10. Extended the defect description to the `unregistered` field and the undefined p-value; added
    `posthoc_inference_rule/PROVENANCE.json` and design-note entry PH1.
11. Added the item-rule default-belief caveat (739 of 800 and 479 of 480 failures pass the item rule).
12. Added the omitted Study 2 readouts (reported shares at three thresholds, inference and outcome accuracy given a
    report, accuracy drop, agreement, statement order) and the uncomputable inference-condition comparison.
13. Labelled the missing Study 2 shares for the gated-out models as an implementation gap.
14. Marked the word-capture reading of the forced-choice AUC as this note's extension of the design's outcome-AUC rule.

