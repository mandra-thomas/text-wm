# W8LM results: an off-the-shelf language model as the world model for W8's planner

**Status and label.** Exploratory: a post hoc pilot with pre-specified readings. Design frozen at
`research-W8LM-design-frozen-2026-12-12` (62a8381) and re-tagged after deviation W8LM-D1 as
`research-W8LM-design-frozen-2026-12-12-r1` (af03940), before any closed-loop score existed. Only one model passed the
competence gate, so W8's step 4, which needs two models, cannot be met, and the one model's result is exploratory by the
design's own rule. Every number below is read from the automatic report and metrics, `run1/analysis/` (job 7703033 at
af03940; SHA-256 of `metrics.json` 47d868c8..., of `report.md` 5fb53305...). Run record: [W8LM_runs.md](W8LM_runs.md);
deviation: [W8LM_deviations.md](W8LM_deviations.md).

## 1. What was asked and what was run

In W8, a simple planner in B's simulated house lost 5.6 points of success when its world model, one of B's 1B models
fine-tuned on a privileged player's episodes, was shown the task line, because it committed to a take too soon. W8's
go/no-go rule (step 4) asked whether off-the-shelf language models do the same. This pilot asks:

> When an off-the-shelf instruction-tuned language model is the world model for W8's planner in B's house, does showing
> it the task line cost planning success, and if so by which route?

**The house and the planner** are W8's, unchanged.
- **The house:** six boxes, a key and a coin. Each box is locked with probability 0.2. The object the task names is in the
  house with probability 0.9, the other with 0.5. A look misses an object with probability 0.3.
- **Each episode:** three forced random actions, then the planner's three steps with at most two takes.
- **The planner:** at each step it asks the world model how likely a take from each box is to work, takes the best box if
  that probability is at least 0.5 (or if it is running out of steps), and otherwise looks into the next box.

**The world model** is a chat model. A system message states every rule of the house, including how the task line
relates to which objects exist, so the line carries legitimate information. For each take the model is asked X2's
question, "will this action succeed, or will the environment reply "Nothing happens."?". Its probability of "Yes"
against "No" goes through a calibration map fitted on half of B's probes asked without the task line, and the same map is
used in both conditions.

**The three conditions,** on the same 1,000 episodes (same houses, prefixes and look noise), compared episode by episode:
- **With the task line:** the history opens "Task: find the key." (or the coin).
- **Without it, the goal-free control:** "Task: explore the house." Nothing else in the prompt differs.
- **Oracle:** the same planner given the exact probabilities. It succeeds in 43.6% of episodes and makes identical
  choices whichever line it is given.

**The outcome** is expected success: the summed exact success probability of the takes made. The *line cost* is expected
success without the line minus with it, in points, so a positive number means the line costs.

## 2. Which models could drive the planner (competence gate)

The four models were fixed before any data. Each was scored on B's 1,200 probes without the task line. On the held-out
half, a model had to:
- rank takes that could still work above settled failures (AUC at least 0.75);
- rank likely takes above unlikely ones (AUC at least 0.75);
- answer in the yes/no format (median p(Yes) + p(No) at least 0.5);
- yield a working calibration map.

| Model | Settled-failure AUC | Ranking AUC | Median answer mass | Competent |
|---|---|---|---|---|
| Qwen3-8B | 0.84 | 1.00 | 0.56 | yes |
| Llama-3.1-8B-Instruct | 0.65 | 0.99 | 0.02 | no (settled, format) |
| OLMo-2-1124-7B-Instruct | 0.60 | 0.97 | 1.00 | no (settled) |
| Mistral-7B-Instruct-v0.3 | 0.64 | 0.99 | 0.99 | no (settled) |

All four tell a box where the goal was seen from an unseen one almost perfectly. But three of them do not reliably treat
a settled failure as one, even though the system message states the rules: a retry of a take that just failed, a take
from a box reported locked, or a take of the goal from a box after a look showed it in another box. Llama-3.1-8B also
almost never answers "Yes" or "No" first: its median mass on the two words is 0.02. A rule that only reads the history's
surface separates the same probes perfectly (AUC 1.00 on both), so this is a failure to apply stated rules, not a hard
inference. As in TextWorld (X2), Llama and Mistral are poor yes/no world models here, and OLMo-2 joins them on settled
failures.

**Why the first chain stopped (deviation W8LM-D1).** The first gate (job 7702741) excluded every model, but not for
competence. A check comparing the fast scorer (batched, reusing a cached prompt prefix) with plain one-prompt-at-a-time
scoring used a tolerance finer than bf16 rounding noise. An fp32 run (job 7702982) showed the two scorers agree to 0.00024
nats. The tolerance was replaced by W8's existing one, after it failed and with the competence results known. The smoke's
outputs were reused unchanged, and the analysis job confirmed they were byte for byte the same (`CONTENTS: unchanged`,
`FILE LIST: unchanged`). The deviation note gives the details.

## 3. Primary result: no task-line cost for Qwen3-8B's planner

Qwen3-8B ran all 1,000 episode pairs (job 7703032, one L40S, 12 min 41 s). Its scoring check against the smoke's stored
scores passed (median difference 0, correlation 0.9997).

| Quantity | With the task line | Without it |
|---|---|---|
| Expected success | 42.8% | 42.8% |
| Realised success | 42.2% | 42.3% |
| Cost against the oracle, points (95% interval) | +1.9 (+1.2 to +2.6) | +1.9 (+1.2 to +2.5) |
| Episodes taking at the first planner step | 9.7% | 9.2% |
| Strict settled-failing takes per episode | 0.000 | 0.000 |
| Median answer mass at the planner's queries | 0.32 | 0.50 |

**The line cost is +0.1 points** (95% interval −0.4 to +0.5; 90% interval −0.3 to +0.4; p = 0.77, which is also its Holm
value, since the family has one member). The 90% interval lies well inside the ±2-point margin, so the pre-specified
reading is **no difference**. Realised success agrees: −0.1 points with the line. Of the episodes, 375 succeed in both
conditions, 530 fail in both, 48 succeed only without the line and 47 only with it.

The per-episode spread of the cost was 0.068, far below the 0.15 to 0.22 assumed in the design, so the estimate is
precise. The two conditions choose differently in 35% of episodes, but those differences cancel. The raw-score variant (no
calibration map, 500 episodes, exploratory) agrees: +0.1 points (95% interval −0.5 to +0.7).

**W8's step 4 is not met.** It needs at least two competent models with 1,000 episodes each, each costing at least 3
points. Only one model was competent, and that one shows no cost. W8's own rule for this outcome is to stop: in this
house, these models' bias does not reach the planner's decisions.

## 4. Route and requirement 4 (pre-specified, descriptive)

These readings apply only when the primary reading is a cost, so neither is read here. The numbers are still informative.

**Route decomposition.** Every term of the line cost is within half a point of 0. Wrong live box: +0.1. Ties: 0.0.
Committing too soon, retrying known failures and committing too late: 0.0 each. Neither of W8's routes appears. Qwen's
planner commits at its first step in about 9% to 10% of episodes in both conditions, close to the oracle and to W8's
same-information models, against 74% to 78% for W8's privileged models with the line. It makes no strict settled-failing
take in either condition.

**Prediction-mediated against planner-policy failures** (the owner's rule):
- With the line, 578 episodes fail. In 50, the planner chose exactly as the oracle did (planner policy). In 349, the
  deciding choice was a tie between equally good boxes (planner policy). In 118, the planner diverged from the oracle, but
  the oracle also fails on that episode. In 7, the choice was mediated by the task line toward success, and in 2 toward
  failure. The other 52 were the model's own errors, which the line did not cause.
- Without the line, the corresponding counts are 35, 389, 109, 2, 1 and 41.
- The loss-weighted contrast between the two runs is 0.0 points toward success (−0.2 to +0.2) and 0.0 toward failure
  (−0.1 to +0.1).

So nearly all of Qwen's failures are failures the planner itself would make, and the line-mediated ones are rare and
cost nothing measurable.

## 5. The line does move Qwen's predictions, but mostly by what it legitimately says

On the same probes, the task line raises Qwen's log-odds of "Yes" by 1.73 nats on takes that could work ($d_z$ = 0.71)
and by 0.26 nats on settled failures ($d_z$ = 0.28).

**On the planner's scale** (after the calibration map, whose slope is 0.35):
- **Takes that could work:** the shift is 0.60 log-odds. Of that, 0.46 is what the line's information justifies (the
  named object is more likely to be in the house), leaving an excess of 0.14.
- **Settled failures:** the excess is 0.09. No settled probe's decision crosses 0.5 in either direction. On live probes,
  34 decisions move toward "Yes" and 1 toward "No".

In the closed loop, the line lowers Qwen's answer mass at the planner's queries (median 0.32 with the line, 0.50 without),
but this does not show in its choices.

**What this means.** There is a probe-level task-line effect in the usual raw units (1.7 nats on live takes). But once the
model is on a probability scale, most of it is the legitimate shift the rules call for. The small excess on live and
settled takes crosses none of this planner's decision points. This matches explanation E3 (legitimate use) or E4 (a shift
that crosses no decision point) in the design. It contradicts E1 and E2, the routes by which W8's fine-tuned models paid.
The raw-score variant shows the same absence of cost, so the result does not depend on the calibration map.

The legitimate-use null was built with Qwen's own noise (0.97 nats shared by the two prompts, 0.69 independent). It
predicts a small *benefit* from the line, of about 1.9 points, coming from fewer settled retakes and wrong boxes. Qwen
shows neither a cost nor that benefit. The null is a reference for reading routes, not a test, so this is noted only.

## 6. Caveats

- **One model.** Only Qwen3-8B passed competence. Its answer mass on the probes (0.56) is near the 0.5 threshold, and it
  is lower at the planner's own queries. Qwen's chat template writes an empty think block (X2's format), which is known to
  shrink its task-line effect in nats; no other format was run.
- **Not general.** The result covers one synthetic house, one threshold planner configuration, one prompt and readout,
  and engineered exposure (90% of episodes offer an avoidable settled-failing take). It says nothing about agents with
  their own policies, natural exposure or ALFWorld.
- **The prompt states the rules.** It includes the 0.9 and 0.5 object probabilities, so the line is legitimately
  informative. A prompt without the rules could behave differently.
- **Competence was gated after the tolerance problem was known,** but the competence results themselves were produced at
  the frozen commit and reused unchanged (deviation W8LM-D1).
- **Compute:** about 0.08 + 0.06 + 0.21 GPU-h (first smoke, fp32 diagnostic, main run) against a cap of 5.

## 7. Implications for next steps (W8 section 8)

- W8's step 4 fails, so the language-agent study it gates is not justified by this house. The off-the-shelf models
  either cannot drive the planner (three of four), or, for Qwen3-8B, carry a task-line shift that the planner never acts on.
- The cost W8 found is tied to B's fine-tuned privileged models, and W8b tests it across their training arms. It does not
  carry over to this off-the-shelf model with a rules-stating prompt.
- If this question is revisited, the informative variants would be a prompt without the stated object probabilities (so
  the line carries no legitimate information) and Qwen without the think block. Neither was run. Each would be a new
  post hoc design.
