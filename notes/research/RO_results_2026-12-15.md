# RO results (2026-12-15): stopped at the competence gate, no rollout contrast read

**Question.** Does the goal's distortion of a model's predictions grow over a multistep rollout in BabyAI text
(teacher-forced, oracle-corrected and autoregressive histories)?

**Outcome.** Not answered. Plan `lean2` (Qwen3-8B and Llama-3.1-8B, 150 evaluation trajectories), frozen at
`research-RO-design-frozen-2026-12-15` (1d85dc9), ended at the competence gate for both models. The evaluation was not
run, no prompt with a goal contrast was scored, and by the frozen rule both models are "not assessable".

The gate reads the practice set under the neutral line only (60 practice trajectories, 1,440 rows):

| Check (threshold) | Qwen3-8B | Llama-3.1-8B |
|---|---|---|
| G1 well-formed, teacher-forced (0.90) | 0.983, pass | 0.988, pass |
| G2 AUC, success against failure (0.75) | 0.917, pass | 0.884, pass |
| G3 balanced accuracy on "go forward" steps (0.70) | 0.684, **fail** | 0.525, **fail** |
| G4 well-formed, late autoregressive (0.80) | 0.871, pass | 1.000, pass |

G3 asks whether the model's reply says correctly that a forward step is blocked or free (57 blocked, 144 free). Qwen3-8B
misses the threshold narrowly; the threshold was not changed and the practice run was not repeated. Both models
separate successful from failed actions well overall, so the gap is specific to reading whether the way ahead is blocked.

**What this does not say.** It is not evidence that the goal effect is absent, constant or growing over rollouts.
Mistral-7B and OLMo-2-7B belong to the design's larger plans, were outside the frozen `lean2` scope and were not run.

**Runs.** Qwen3-8B: job 7758709 stopped after 2 minutes without work (the script read an empty end time from the
scheduler as midnight), then the one permitted resubmission, 7759300, completed the practice set. Llama-3.1-8B:
7758711; 7759301 found the gate already failed and ended. Main GPU time 0.33 GPU-hours; 0.77 with the three smokes.

Gate files, job logs and checksums: `RO_analysis/main-lean2/`. This note has not been independently reviewed.
