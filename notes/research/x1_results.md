# X1 results: does the goal cost discrimination in ALFWorld? (2026-12-09)

**Status.** Frozen exploratory run, with a pre-specified primary family, of the design frozen at
`research-X1-design-frozen-2026-12-09` (`notes/research/x1_design.md`, deviations X1-D1 to X1-D8). Full runs: chat
format (F1) job 7655682, transcript format (F2) job 7655683; analysis job 7655684 at 73119a2. Outputs: ICE
`research/X/x1/` (metrics: `analysis/metrics.json`), copied off with checksums to
`text-wm-runs-archive/research_2026-12/X/x1/` (manifest `MANIFEST_X1_X2_2026-12-09_1347.sha256`). Cost: about 1.3 GPU-h
(F1 52 min, F2 27 min), under X1-D8's cap of 5.6.

**How to read the intervals.** Every interval here is over games, for a fixed set of models (the joint game bootstrap);
none is an interval over models. Where a statement generalizes over models, the between-model SD is given.

## 1. What was asked

When a world model is shown the agent's goal, does it predict success for an action that the visible history proves
will fail (the goal effect on failures, **C1**)? And does the goal blur the model's ability to tell such failures from
actions that really succeed (the **discrimination cost**, **C2**)? Earlier work measured C1 on ALFWorld; X1 asks C2
with a matched design.

**X1's C1 is a re-measurement, not comparable to RQ2's.** X1's failures are the RQ2 failures for which a twin could be
built (a later-step `take` whose object is at the receptacle). They were selected for twin-buildability, not for
effect, but they are a high-effect subset of RQ2's confirmatory sample: on RQ2's stored scores, Qwen3-8B's first-token
standardized effect is 1.19 on X1's failures against 0.73 on RQ2's other later-step failures, Llama-3.1-8B's 0.99
against 0.60 (`x1_design.md`, recorded before any X1 score).

## 2. Items and conditions, in plain words

- **Failures.** 289 later-step ALFWorld failures from 108 games: a `take X from R` that fails because the agent is
  away from R, which the history proves.
- **Success twins.** For each failure, the same history with a repair appended (going to R, opening it if needed), after
  which the identical action succeeds, also proven by the history.
- **Mention-matched failures.** The twin's history plus one move away, so the same action fails again while the history
  names the object and the receptacle as often as the twin's does (secondary comparison).
- **Task lines.** Every item is scored under the **aligned** task (the real goal, naming the action's object), the
  **swapped** task (the same template naming another object) and a **neutral** line ("explore the room").
- **Readouts.** R1: the full two-candidate score (log-probability of the success reply against "Nothing happens.");
  R2: the anchored yes/no question ("will this action succeed?"). Both are primary.
- **Models (F1).** Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct, all in the primary
  set for both readouts (each passed the competence gate: neutral-line AUC of twins against the original failures 0.94
  to 1.00).
- **Transcript format (F2, descriptive).** Five checkpoints scored on the raw game log with no chat template.

**The estimands.** C1 is the standardized mean of the per-item goal effect on failures (aligned minus swapped),
co-reported in nats, as a probability shift and as a sign-change rate. The **probability shift** is the change in the
probability of the success reply; on the full score that probability is relative to the failure reply "Nothing
happens." only (the two candidates renormalized), not over all text. The **sign-change rate** is the share of failures
whose score changes sign between the swapped and aligned lines, in **either** direction; the share that changes toward
success is given beside it. C2 is the change in the area under the ROC curve (failures against twins) from the swapped
to the aligned line (primary), with D, the difference between the goal's shift on failures and on twins on a pooled
scale (secondary; positive D means failures move more), and the change of the within-pair margin. A positive AUC change,
with D negative, means the goal separates twins from failures better ("favours successes"); the opposite is a
discrimination cost.

## 3. Pre-specified readings (primary: twins against the original failures)

| Readout | C1 | C2 | Within-pair margin |
|---|---|---|---|
| R2, yes/no | **positive** | **not determined** | margin widens |
| R1, full score | **positive** | **not determined** | not determined |

The same readings hold under the 0.75 competence sensitivity.

## 4. Numbers behind the readings

**C1, the goal effect on failures** (mean over the four models; 95% intervals over games):

| Readout | Standardized | Between-model SD | Nats | Probability shift | Sign-change rate (to success) |
|---|---|---|---|---|---|
| R2 | 1.10 (1.01 to 1.24) | 0.10 | 2.02 (1.83 to 2.22) | 0.12 (0.10 to 0.14) | 0.137 (0.130 toward success) |
| R1 | 0.76 (0.66 to 0.87) | 0.55 | 2.32 (2.01 to 2.62) | 0.11 (0.09 to 0.13) | 0.177 (0.143 toward success, 0.035 toward failure) |

On R2 every model's C1 is positive (1.04 to 1.26) and the models agree closely. On R1 they spread widely (0.09 to 1.33;
a t interval over the four models would be about −0.13 to 1.64), so the R1 mean does not generalize over models.
OLMo's R1 sign changes run toward failure more often (7.6%) than toward success (4.2%).

**C2, the discrimination cost** (over the models below the AUC ceiling: R1 Llama, Mistral and OLMo; R2 Llama and OLMo;
Qwen, and on R2 Mistral, separate twins from failures almost perfectly even under the swapped line, AUC 0.98 or more,
so they cannot show a cost):

| Readout | AUC change | D | Swapped-line AUC | Within-pair margin change (standardized) |
|---|---|---|---|---|
| R2 | +0.018 (0.004 to 0.031) | −0.56 (−0.72 to −0.40) | 0.97 | +0.47 (0.37 to 0.58) |
| R1 | +0.028 (0.014 to 0.042) | −0.15 (−0.29 to −0.02) | 0.94 | +0.21 (0.12 to 0.31) |

On the summary the intervals of both C2 quantities point the same way on both readouts: the goal separates twins from
failures slightly better. The pre-specified label also requires the Holm-adjusted p-values, which were not met, so the
reading is "not determined": no discrimination cost was detected on the four-model summary. The summary hides a
disagreement between models on R1 (below).

**The models disagree in sign on R1.** R1's D of −0.15 averages Llama's +0.70 (0.50 to 0.91) against Mistral's −0.43
and OLMo's −0.73. **Llama-3.1-8B-Instruct has a determined "margin narrows" label on R1** (a pre-specified per-model
secondary label): its within-pair margin narrows by −0.54 standardized (−0.70 to −0.39), −1.18 nats; its AUC change is
+0.014 (−0.002 to +0.032). For Llama on the full score the goal moves failures more than twins, a determined narrowing.
In raw size, over the three models below the R1 ceiling the failures move 1.26 nats (1.06 to 1.46) and the twins 1.28
(1.16 to 1.39): not distinguishable in the three-model mean, with the models disagreeing in sign (failures minus twins:
Llama +1.18, Mistral −0.67, OLMo −0.57 nats). Over all four models the twins move more (R1 3.38 against 2.33 nats),
which comes from Qwen (twins 9.7, failures 5.5 nats).

## 5. Secondary comparison: twins against mention-matched failures

| Readout | C1, standardized (nats) | C2 | Margin |
|---|---|---|---|
| R2 | positive, 1.49 (1.39 to 1.61); 4.20 nats (3.72 to 4.67) | favours successes: AUC change +0.083 (0.062 to 0.106) | widens |
| R1 | positive, 1.33 (1.22 to 1.46); 3.21 nats (2.87 to 3.55) | favours successes: AUC change +0.073 (0.057 to 0.089) | widens |

Here the swapped-line AUC is only about 0.51 to 0.52: under a task that names another object the models barely tell a
twin from a mention-matched failure, and naming the action's object in the task helps them separate the two.

## 6. Per model (exploratory; per-model labels form a separate Holm family)

| Model | C1, R1 | C1, R2 | AUC change R1 / R2 | Within-pair margin, R1 | Swapped AUC R1 / R2 |
|---|---|---|---|---|---|
| Qwen3-8B | 1.08 (5.5 nats) | 1.05 (2.7 nats) | +0.003 / +0.002 (at ceiling) | widens | 0.996 / 0.997 |
| Llama-3.1-8B-Instruct | 1.33 (2.7 nats) | 1.26 (2.5 nats) | +0.014 / +0.021 | **narrows** (−0.54; −1.18 nats) | 0.95 / 0.93 |
| Mistral-7B-Instruct-v0.3 | 0.53 (1.0 nats) | 1.07 (2.1 nats) | +0.037 / +0.003 (ceiling on R2) | not determined | 0.91 / 0.98 |
| OLMo-2-1124-7B-Instruct | 0.09 (0.1 nats), not determined | 1.04 (0.7 nats) | +0.034 (favours successes) / +0.015 | widens | 0.91 / 0.98 |

Every model's C1 is positive on R2; on R1 OLMo's is not determined. On R1 Llama's within-pair margin narrows (the
failures move more than their twins); no model has a determined AUC-change cost.

**Transcript format (F2, descriptive), twins against the original failures, full score:**

| Checkpoint | C1, standardized (nats) | AUC change, swapped to aligned (95% interval) | Neutral-line AUC, twins against original failures |
|---|---|---|---|
| Llama-3.1-8B base | 0.25 (0.12) | −0.008 (−0.026 to +0.009) | 0.72 |
| OLMo-2 7B base | −0.30 (−0.16) | −0.015 (−0.026 to −0.005) | 0.73 |
| Qwen3-8B-Base | 0.68 (0.44) | −0.012 (−0.026 to +0.001) | 0.72 |
| Qwen3-8B | 0.71 (0.88) | −0.030 (−0.044 to −0.016) | 0.87 |
| Llama-3.1-8B-Instruct | 1.47 (2.79) | −0.084 (−0.107 to −0.059) | 0.93 |

C1 is positive for four of the five checkpoints (all but the OLMo-2 base). For the two post-trained checkpoints and the
OLMo-2 base, the descriptive intervals of the AUC change exclude zero on the side of a cost (Llama-3.1-8B-Instruct
−0.084, Qwen3-8B −0.030, OLMo-2 base −0.015). These values are descriptive, with no multiplicity control and no label.

## 7. Interpretation and what it implies

The goal effect on determined failures was re-measured on these matched items: positive on the yes/no readout for every
model, consistent across models there, and positive but spread across models on the full score. These failures are a
high-effect subset of RQ2's sample, so the size is not comparable to RQ2's. Whether the effect costs discrimination has
no determined summary label in ALFWorld chat prompts; on the four-model summary the direction is the opposite of a
cost, but the models disagree: Llama's full-score margin narrows (a determined per-model label), while Mistral, OLMo
and Qwen lean the other way. So the claim is "no discrimination cost detected on the summary of ALFWorld chat prompts",
not "the goal improves discrimination", and not "no model shows a cost". Elsewhere a cost was detected: in TextWorld
chat prompts (X2, `research/X2-textworld`, `notes/research/x2_results.md`), and descriptively in this study's transcript
format. Two further limits: two of the four models are near the AUC ceiling, so the AUC-change summary rests on the
other two or three; and the twins differ from the failures in history length and in how recently the object was
mentioned, so a cue-only baseline is needed before any part of C2 is attributed to the goal (exploratory check C5).
