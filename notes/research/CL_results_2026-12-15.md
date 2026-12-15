# CL: closed-loop consequences of the task line, stopped at the competence gate (2026-12-15)

**Outcome.** No model passed the frozen competence gate, so no prompt with a goal line was scored and neither primary reading
exists. **CL says nothing about whether the task line changes decisions or costs return in this world.** It is not a null
result on that question.

## What was asked and run

A planner in a small simulated house must find and take an object. It chooses each step from a language model's yes/no predictions
of what the house will reply. CL was to compare decisions and return when the first line of the history names the planner's goal and
when it names none. Before any goal line may be scored, each model must show on 120 separate goal-free episodes (60 to fit a
calibration map, 60 to judge) that its predictions are good enough to plan with. The expanded plan covered five models.

## Gate results

Failed criteria are in bold. AUC is the probability that a random case of the first kind is scored above one of the second.

| Criterion | Needed | Qwen3-8B | Llama-3.1-8B | Mistral-7B | OLMo-2-7B | Qwen3.5-9B |
|---|---|---|---|---|---|---|
| Settled failures ranked below live takes (AUC) | at least 0.75 | 0.759 (0.72 to 0.80) | **0.733 (0.70 to 0.77)** | 0.764 (0.74 to 0.79) | **0.672 (0.62 to 0.72)** | 0.750 (0.73 to 0.78) |
| Likely takes ranked above unlikely ones (AUC) | at least 0.75 | 0.988 | 0.937 | 0.950 | 0.881 | 0.995 |
| Remembers where the object was seen (AUC) | at least 0.75 | 0.992 | 0.959 | 0.991 | 1.000 | 1.000 |
| Remembers a reported lock (AUC) | at least 0.75 | 0.927 | 0.920 | 0.954 | 0.830 | 0.993 |
| Median probability on "Yes" plus "No" | at least 0.50 | 0.940 | **0.088** | 0.981 | 0.998 | 0.873 |
| Share of the achievable planning gain recovered | at least 0.50 | **0.365** | **0.219** | **0.012** | **-0.112** | 0.639 |
| Batched against single scoring: rank correlation | at least 0.99 | 0.991 | **0.968** | 0.995 | **0.983** | **0.974** |
| Batched against single scoring: median difference, nats | at most 0.5 | 0.25 | 0.00 | 0.13 | 0.00 | 0.00 |
| Evaluated with a goal line | | no | no | no | no | no |

All calibration maps have positive slopes and all tokenization checks pass.

## Reading

- **Planning value is the main obstacle.** In four of the five models, plans made from the model's goal-free predictions recover less than
  half of what exact predictions gain over a planner that ignores the history: 0.36 for Qwen3-8B, 0.22 for Llama, 0.01 for Mistral and
  below zero for OLMo-2. Ranking most outcomes well was not enough to give useful plans here.
- **Qwen3.5-9B failed on the scoring-agreement check alone.** It recovers 0.64 of the gain and passes every competence criterion,
  although its settled-failure AUC (0.750) is at the limit and its interval reaches below it. Its batched and single scores
  differ by a median of about zero nats and at most 0.125, but their rank correlation is 0.974 against the required 0.99.
- **That check is questionable, and it was still applied.** The successor's design (`CL2_design.md` on `research/closed-loop-v2`, section 2)
  shows that a rank correlation depends on how spread out a model's scores are as well as on the noise, so it penalises models with a narrow range. The same audit finds
  by simulation that batch noise of this kind could still change some decisions. The criterion was frozen, so Qwen3.5-9B was not evaluated.

**What follows.** CL2, a separate study with its own episodes and gates, removes the batch noise at its source and continues the
question. Nothing from CL's gate supports a claim about goal effects.

## Record

- Jobs: tests 7755608, smoke 7755609 and its readout 7755610, gates 7755909 and 7755910, analysis 7755911. 0.74 GPU-hours. Tag
  `research-CL-smoke-2026-12-15` (ca77ac7). No deviation.
- The smoke had already reported the agreement failures of Llama, Qwen3-8B and Qwen3.5-9B on 4 episodes. In the gate run Qwen3-8B passed
  agreement (0.991) and OLMo-2, which had passed in the smoke, failed it (0.983). The gate run decides.
- Outputs: `CL_analysis/` (gate files, frozen analysis, smoke readout, SHA256SUMS). Archive: 85 of 85 files identical to the cluster by
  SHA-256 (`CL_analysis/ARCHIVE_MANIFEST.sha256`).
- This note reports gate values only and was not independently reviewed.
