# What larger world models learn from a player's choices

24 December 2026 · [Frozen design](LM_design.md) · [Metrics](LM_analysis/LM_metrics.json) · [Original report](LM_analysis/LM_report.txt) · [Raw data and reproduction](LM_raw/README.md)

A player who can see inside closed boxes takes the key more often when it is really there.
A model trained to predict the next observation from those records can learn that a take of
the task's object is especially likely to succeed. A planner needs a different prediction.
If *it* tries that take with only the visible history, the player's private information is unavailable.

**Qwen3-8B learned 94% of the change in the logged association when we reversed how players chose actions.**
The learned fraction and the error in predicting what would happen if a planner chose the action
were close to Qwen3-1.7B's within the prespecified margins. Training on the informed player's choices
made the task line cost an additional 3.25 percentage points of expected success in a two-step planner.
Reweighting the training examples reduced inappropriate reliance on the task line at 8B. Whether it
preserved useful information within the required tolerance remains unresolved.

## What was measured

In this synthetic house a key and a coin may be hidden in six boxes. Given the visible observations,
an action such as taking the key from a box, and a task line, the model predicts the environment's
reply. We hold the action and history fixed and compare a line naming the queried object
(“find the key” in this example) with one naming the other object (“find the coin”). The neutral
reference is “explore the house”. The task gap is the matching line's success log odds minus the other
line's, in natural-log units (nats). A positive gap means a more optimistic prediction for the
matching task. Where the task itself is informative, *excess* subtracts the gap justified by
the world's exact probabilities under the specified action.

In the first world the task tells us nothing about the layout. We varied whether players
preferentially chose takes of the task object that would succeed (informed), chose independently
of the outcome (uncoupled), or preferentially chose takes that would fail (anti-informed).
The action frequencies conditional on the visible history are the same across these three
conditions. Their association with hidden outcomes differs. The learned fraction divides the
informed-to-anti-informed spread in model excess by the corresponding exact spread in the
logged data. A fraction near one indicates close tracking of that association.

The preferred study included 93 new training runs, nine rescoring runs and 148 earlier runs.
The [input inventory](LM_raw/README.md) separates them from the neutral-only calibration data.
All 250 final records were readable and met the competence checks. There were no missing or
excluded runs. The unit of inference is the training seed. Tests are two-sided, with Holm
correction separately across five primary tests and seven size comparisons. Intervals below
are ordinary 95% seed-level t intervals unless specified. The frozen rule uses 90% intervals
for decisions about whether a difference lies within a practical margin. An ordinary 95%
interval excluding zero does not by itself establish a difference after correction.

## Five primary results at Qwen3-8B

All five comparisons used six seeds and passed the corrected tests in the predicted direction.

| Comparison | Mean | 95% interval | Adjusted p |
|---|---:|---:|---:|
| Fraction of the logged association learned (H1) | 0.938 | 0.892 to 0.984 | 0.000000230 |
| Anti-informed minus uncoupled excess, nats (H2) | −1.838 | −1.942 to −1.734 | 0.000000384 |
| Already failed retries, privileged minus replayed task gap, nats (H3) | 1.606 | 1.132 to 2.079 | 0.000328 |
| Already sighted objects, reduction in task gap from weighting, nats (H4) | 0.935 | 0.708 to 1.163 | 0.000262 |
| Informed minus uncoupled extra planning cost of the matching line, success percentage points (H5) | 3.245 | 2.915 to 3.575 | 0.00000544 |

**Already settled outcomes.** A separate player had access to the hidden layout. The main control
replayed the player's actions on newly sampled layouts, breaking the link between action
choice and private knowledge. On retries of a take that had already failed, the difference
in task gaps was 1.606 nats, or a 0.0325 difference in the corresponding probability gaps.
Two descriptive controls gave similar log-odds results. The difference was 1.603 nats
[1.127, 2.079] against replay with the number of failed retries matched, and 1.552
[1.124, 1.980] against a player with only the model's information.

**A genuinely informative task.** In the second world the named object is more likely to be
present. On 300 queries where the history already revealed it in the queried box, the task
provides almost no additional information. On the other 600 the exact justified gap averages
0.718 nats. We trained on the same informed episodes with and without weighting the loss
inversely to the player's choice probabilities. On the first 300, weighting reduced the gap by
0.935 nats. The weighted gap still differed from the uncoupled benchmark by an estimated
0.263 nats [−0.307, 0.834]. On the other 600, weighted minus uncoupled was 0.101 nats,
with a 90% interval of [−0.054, 0.256]. The upper endpoint exceeds the 0.24-nat margin.
The frozen conclusion is **reduction shown, retention unproven**. These data also do not
establish that weighting damaged useful dependence.

**Planning.** A two-step planner with one take used each model on 100 frozen episodes per seed.
We measured lost expected success against an oracle and compared the matching line with
the neutral line. With informed training these regrets were 3.503 and 0.232 percentage points.
With uncoupled training they were 0.251 and 0.226. Subtracting the two line costs gives the
3.245-point effect in H5. The planner made no other-object comparison.

### Which task line moved?

The matching line accounts for most of the reversal in the first world. On failed retries
after privileged training, both lines raise predicted success relative to neutral, with
a much larger increase for the matching line. The following descriptive split gives each
line's mean shift from the **same neutral prompt** at Qwen3-8B, in nats. These are direct
log-odds differences before subtracting any justified task effect.

| Probes and training condition | Matching minus neutral | Other minus neutral |
|---|---:|---:|
| Unsettled, informed | 1.407 | −0.050 |
| Unsettled, uncoupled | −0.015 | 0.008 |
| Unsettled, anti-informed | −1.826 | 0.034 |
| Failed retries, privileged | 1.903 | 0.312 |
| Failed retries, replay | 0.090 | 0.103 |
| Failed retries, exposure-matched replay | 0.108 | 0.120 |
| Failed retries, same information | 0.199 | 0.159 |
| Informative world, sighted, informed | 1.151 | 0.055 |
| Informative world, sighted, weighted | 0.218 | 0.057 |
| Informative world, sighted, uncoupled | −0.074 | 0.028 |
| Informative world, unsighted, informed | 2.567 | 0.037 |
| Informative world, unsighted, weighted | 0.772 | −0.005 |
| Informative world, unsighted, uncoupled | 0.749 | 0.073 |

The [separate descriptive supplement](LM_analysis/neutral_splits.json) gives the log-odds
and probability splits for every model, training condition and final run, including the
1.7B controls. Its [script](LM_analysis/neutral_splits.py) checks the reconstructed gaps
against the frozen metrics. This breakdown adds no tests or changes to the decisions.

## What changed between Qwen3-1.7B and Qwen3-8B?

The table gives **8B minus 1.7B** on matching training seeds. Each row uses six pairs
except the last, which uses five. Prediction error is the extra expected log loss compared
with knowing the relevant true probability. For a planner, that truth is the chance of
success if the action is chosen, irrespective of how an informed player selected actions
in the training records.

| Paired quantity | Difference | 95% interval | Adjusted p | Frozen decision |
|---|---:|---:|---:|---|
| Learned fraction (C1) | 0.038 | 0.013 to 0.063 | 0.0544 | Within 0.10 |
| Prediction error for a chosen action, nats (C3) | −0.0058 | −0.0135 to 0.0019 | 0.2215 | Within 0.02 |
| Privileged minus replayed retry gap, nats (C4) | 0.733 | 0.088 to 1.377 | 0.0989 | Undetermined |
| Same retry contrast, probability (C5) | 0.0072 | −0.0295 to 0.0439 | 0.6374 | Within 0.05 |
| Extra planning cost, success percentage points (C6) | 0.715 | 0.181 to 1.249 | 0.0736 | Undetermined |
| Extra reduction from weighting, nats (C7) | 0.439 | 0.288 to 0.591 | 0.00485 | Positive difference |
| Change in selectivity of weighting (C8) | 0.306 | 0.144 to 0.468 | 0.0381 | Positive difference |

The 90% intervals for the learned fraction and the chosen-action prediction error were
[0.019, 0.057] and [−0.01185, 0.00024] respectively. Both lie inside the frozen margins.
For the retry probability contrast the 90% interval was [−0.0216, 0.0359]. The retry
log-odds interval was too wide to establish equivalence within 0.25 nats, as anticipated
in the power calculation. Its 90% half-width was 0.505 nats. Neither that contrast nor
planning cost met the corrected difference criterion.

The [prespecified decision rule](LM_design.md#8-tests) favors better learning of the
logged distribution. The 8B model fit those records more closely while retaining much of
their action-selection bias. The descriptive change in error against the **logged**
distribution was −0.0082 nats [−0.0124, −0.0041] (C2, outside the test family).
After subtracting each size's uncoupled error, the change in chosen-action error was
0.0069 nats [−0.0048, 0.0187]. The 8B neutral-line error in the uncoupled condition
was 0.373 times the 1.7B error on matching seeds, below the 1.5 flag for poorer training.
The historical learned fraction is already near one, leaving little room to move closer
to exact learning of the association. These comparisons do not show improved separation
of the player's private knowledge from the planner's evidence.

**Relative selectivity needs qualification.** For each seed we divided the weighted task
gap by the unweighted gap separately on unsighted and sighted probes. The index is the
first ratio minus the second. A uniform proportional reduction gives zero, and a perfect
correction of the exact logged distribution gives 0.277. The index averaged 0.209
[−0.104, 0.523] at 8B across six seeds and −0.069 [−0.206, 0.068] at 1.7B across 14.
Both intervals include zero. The paired increase in C8 establishes a difference between
sizes under the rule. It does not establish absolute selectivity at 8B or agreement
with the ideal. The 1.7B unweighted sighted gap was below the 0.25-nat denominator
floor for seeds 1406 and 1409. Only 1406 was in the matched sample, leaving five pairs.
No run was discarded. As [disclosed before the freeze](LM_design.md#stage-b-main-runs),
the two weighting comparisons C7 and C8 were added after a qualitative 1.7B weighting
finding was known. The 8B outcomes were still unseen.

## Descriptive comparisons and checks

Each row uses all available coupling seeds for that model, so differences between these
means need not equal the paired size comparisons. The final two models are descriptive.
OLMo belongs to a separate family and is never pooled with Qwen.

| Model | Seeds | Learned fraction | Anti-informed minus uncoupled excess, nats | Extra planning cost, points |
|---|---:|---:|---:|---:|
| Qwen3-1.7B, earlier runs | 16 | 0.897 [0.863, 0.930] | −1.880 [−1.974, −1.785] | 2.501 [2.215, 2.788] |
| Qwen3-8B | 6 | 0.938 [0.892, 0.984] | −1.838 [−1.942, −1.734] | 3.245 [2.915, 3.575] |
| Qwen3-14B | 4 | 0.946 [0.807, 1.085] | −1.824 [−2.018, −1.630] | 3.086 [1.621, 4.551] |
| OLMo-2-7B | 4 | 0.919 [0.815, 1.024] | −1.769 [−1.892, −1.645] | 3.757 [2.956, 4.558] |

All three larger models passed neutral-only calibration at a chosen learning rate of
0.0003. The main neutral-error ratios versus 1.7B were 0.268 for Qwen3-14B and
0.345 for OLMo-2-7B. The 14B study omitted the privileged-player comparison. Neither 14B nor OLMo was tested with weighting.
For privileged minus replayed retries, the historical Qwen3-1.7B gap was 0.999 nats
[0.606, 1.391] over eight seeds. The historical OLMo-2-7B comparison (**B7Bt, learning
rate 0.0001, descriptive**) was 2.024 [1.581, 2.467] over six. The corresponding
privileged minus exposure-matched and same-information contrasts were 0.820 and 0.914
nats for Qwen3-1.7B and 1.870 and 1.961 for OLMo-2-7B (B7Bt, learning rate 0.0001,
descriptive). The exposure-matched controls have six and four pairs respectively.

**Early training.** On the common checkpoint subset, anti-informed excess at step 80 was
−0.085 nats for newly trained Qwen3-1.7B, −1.567 for Qwen3-8B, −1.688 for Qwen3-14B
and −0.916 for OLMo-2-7B. At step 626 the corresponding values were −1.753, −1.887,
−1.856 and −1.794. The 8B model showed a substantial reversed association earlier than
the 1.7B model in this comparison. These curves have only three seeds per condition.
The metrics' `emergence` section also tracks neutral prediction error, recognition of
previously failed actions and other checkpoints. The expanded experiment separating
number of examples from number of updates was outside the run plan.

**Training and scoring checks.** The main comparisons keep the previous 1.7B scores.
Retraining three 1.7B seeds in each of three conditions put four of nine excess differences
outside the descriptive tolerance of half a historical between-seed standard deviation.
The learned fraction missed its tolerance for one of three seeds (1402, change 0.0330,
tolerance 0.0316). Separately, we rescored nine saved 1.7B adapters with the new
float32 vocabulary projection. Compared with the stored bfloat16 scores, median absolute
row differences ranged from 0.0773 to 0.0821 nats per run across 7,560 rows each.
The largest row difference was 1.0153 nats. Absolute shifts in mean excess were at most
0.0145 nats. This check includes rounding of saved adapters and does not isolate the
vocabulary projection or validate planner and weighting contrasts. These are descriptive
checks, with no exclusion rule.

The study compares particular checkpoints that differ in architecture and potentially
pretraining as well as size. GPU types varied by run. One synthetic world, one prompt
format and rank-32 low-rank adaptation cannot establish a scaling law or generalization
to natural environments. [Recorded deviations](../deviations.md#2026-12-24-lm-block-f-adapter-rescoring)
include the repair to the saved-adapter metadata path. No scoring rule, test or threshold
changed. The [frozen metrics](LM_analysis/LM_metrics.json) retain both execution commits
and the full seed-level record.
