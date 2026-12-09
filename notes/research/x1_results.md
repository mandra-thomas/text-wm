# X1 results: does the goal cost discrimination in ALFWorld? (2026-12-09)

**Status.** Frozen exploratory run, with a pre-specified primary family, of the design frozen at `research-X1-design-frozen-2026-12-09` (`notes/research/x1_design.md`,
deviations X1-D1 to X1-D8). Full runs: chat format (F1) job 7655682, transcript format (F2) job 7655683; analysis job
7655684 at 73119a2. Outputs: ICE `research/X/x1/` (metrics: `analysis/metrics.json`), copied off with checksums to
`text-wm-runs-archive/research_2026-12/X/x1/` (manifest `MANIFEST_X1_X2_2026-12-09_1347.sha256`). Cost: about 1.3 GPU-h
(F1 52 min, F2 27 min), under X1-D8's cap of 5.6.

## 1. What was asked

When a world model is shown the agent's goal, does it predict success for an action that the visible history proves
will fail (the goal effect on failures, **C1**)? And does the goal blur the model's ability to tell such failures from
actions that really succeed (the **discrimination cost**, **C2**)? Earlier work established C1 on ALFWorld; X1 asks C2
with a matched design.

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
  set for both readouts (each passed the competence gate: neutral-line AUC of twins against failures 0.94 to 1.00).
- **Transcript format (F2, descriptive).** Five checkpoints scored on the raw game log with no chat template.

**The estimands.** C1 is the standardized mean of the per-item goal effect on failures (aligned minus swapped),
co-reported in nats, as a probability shift and as the share of failures whose answer flips toward success. C2 is the
change in the area under the ROC curve (failures against twins) from the swapped to the aligned line (primary), with
D, the difference between the goal's shift on twins and on failures on a pooled scale (secondary), and the change of
the within-pair margin. A positive AUC change, with D negative, means the goal separates twins from failures better
("favours successes"); a negative one means a discrimination cost.

## 3. Pre-specified readings (primary: twins against the original failures)

| Readout | C1 | C2 | Within-pair margin |
|---|---|---|---|
| R1, full score | **positive** | **not determined** | not determined |
| R2, yes/no | **positive** | **not determined** | margin widens |

The same readings hold under the 0.75 competence sensitivity.

## 4. Numbers behind the readings

**C1, the goal effect on failures** (mean over the four models; 95% intervals from the joint game bootstrap):

| Readout | Standardized | Nats | Probability shift | Share flipped |
|---|---|---|---|---|
| R1 | 0.76 (0.66 to 0.87) | 2.33 (2.02 to 2.62) | 0.11 (0.09 to 0.13) | 0.18 (0.15 to 0.20) |
| R2 | 1.10 (1.01 to 1.24) | 2.02 (1.83 to 2.22) | 0.12 (0.10 to 0.14) | 0.14 (0.11 to 0.16) |

**C2, the discrimination cost** (over the models below the AUC ceiling: R1 Llama, Mistral and OLMo; R2 Llama and OLMo;
Qwen, and on R2 Mistral, separate twins from failures almost perfectly even under the swapped line, AUC 0.98 or more,
so they cannot show a cost):

| Readout | AUC change | D | Swapped-line AUC | Within-pair margin change (standardized) |
|---|---|---|---|---|
| R1 | +0.028 (0.014 to 0.042) | −0.15 (−0.29 to −0.02) | 0.94 | +0.21 (0.12 to 0.31) |
| R2 | +0.018 (0.004 to 0.031) | −0.56 (−0.72 to −0.40) | 0.97 | +0.47 (0.37 to 0.58) |

The intervals of both C2 quantities point the same way on both readouts: the goal separates twins from failures
slightly **better**, not worse. The pre-specified label also requires the Holm-adjusted p-values, which were not met, so
the reading is "not determined". **No discrimination cost was detected**; the direction is the opposite of a cost.

**Where the "twins move more than failures" pattern comes from.** Over all four models the goal moves twins more than
failures in raw size (R1: 3.38 against 2.33 nats; R2: 4.08 against 2.02). That pattern comes from Qwen, whose twins
move 9.7 nats against its failures' 5.5 on R1 (8.3 against 2.7 on R2). For the three models below the AUC ceiling on R1
(Llama, Mistral, OLMo), the raw sizes are equal: failures 1.26 nats (1.06 to 1.46), twins 1.28 (1.16 to 1.39),
difference −0.02 (−0.23 to +0.18).

## 5. Secondary comparison: twins against mention-matched failures

| Readout | C1 | C2 | Margin |
|---|---|---|---|
| R1 | positive, 1.33 (1.23 to 1.46) | favours successes: AUC change +0.073 (0.057 to 0.089) | widens |
| R2 | positive, 1.49 (1.39 to 1.61) | favours successes: AUC change +0.083 (0.062 to 0.106) | widens |

Here the swapped-line AUC is only about 0.51 to 0.52: under a task that names another object the models barely tell a
twin from a mention-matched failure, and naming the action's object in the task helps them separate the two.

## 6. Per model (exploratory; per-model labels form a separate Holm family)

| Model | C1, R1 | C1, R2 | AUC change R1 / R2 | Swapped AUC R1 / R2 |
|---|---|---|---|---|
| Qwen3-8B | 1.08 (5.5 nats) | 1.05 (2.7 nats) | +0.003 / +0.002 (at ceiling) | 0.996 / 0.997 |
| Llama-3.1-8B-Instruct | 1.33 (2.7 nats) | 1.26 (2.5 nats) | +0.014 / +0.021 | 0.95 / 0.93 |
| Mistral-7B-Instruct-v0.3 | 0.53 (1.0 nats) | 1.07 (2.1 nats) | +0.037 / +0.003 (ceiling on R2) | 0.91 / 0.98 |
| OLMo-2-1124-7B-Instruct | 0.09, not determined | 1.04 (0.7 nats) | +0.034 / +0.015, favours successes | 0.91 / 0.98 |

Every model's C1 is positive on R2; on R1 OLMo's is not determined. No model shows a discrimination cost on either
readout.

**Transcript format (F2, descriptive), twins against the original failures, full score:**

| Checkpoint | C1, standardized (nats) | AUC change, swapped to aligned (95% interval) | Neutral-line AUC |
|---|---|---|---|
| Llama-3.1-8B base | 0.25 (0.12) | −0.008 (−0.026 to +0.009) | 0.72 |
| OLMo-2 7B base | −0.30 (−0.16) | −0.015 (−0.026 to −0.005) | 0.73 |
| Qwen3-8B-Base | 0.68 (0.44) | −0.012 (−0.026 to +0.001) | 0.72 |
| Qwen3-8B | 0.71 (0.88) | −0.030 (−0.044 to −0.016) | 0.87 |
| Llama-3.1-8B-Instruct | 1.47 (2.79) | −0.084 (−0.107 to −0.059) | 0.93 |

Unlike the chat format, the transcript format shows a discrimination cost for the two post-trained checkpoints:
Llama-3.1-8B-Instruct (−0.084) and Qwen3-8B (−0.030). These values are descriptive and carry no label.

## 7. Interpretation and what it implies

The goal effect on determined failures replicates on these matched items, in both readouts and every model's yes/no
answers. The new question, whether that effect comes with a loss of discrimination, has a clear direction and no
determined label: if anything the goal sharpens the separation between failures and their working twins. Two limits
matter for reading this. Two of the four models are near the AUC ceiling, so C2 rests on the other two or three. And
the label was not reached, so "no cost detected" is the claim, not "the goal improves discrimination". X2 asks the same
question across two world generators (`research/X2-textworld`, `notes/research/x2_results.md`).
