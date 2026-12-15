# RB: does a reasoning budget remove inappropriate goal dependence, or only buy competence?

Status: **work in progress**, design not frozen and not yet reviewed. Branch `research/reasoning-budget`, based on `research/paperA-legit-semantic` (LS).
Code `wf/research/rb/`, jobs `pace/research/RB_*`, tests `tests/research/test_rb.py`.

## 0. Summary in plain words

A language model used as a world model is asked whether the next action will succeed. LS found that the answer differs
between a task line naming the action's object and one naming another object, even where the history settles the
outcome or the rules say the task was drawn at random. In most of its models that contrast comes mainly from the
other-object line lowering predicted success against a neutral line, so RB reports the two lines separately throughout. RB asks what
happens to that movement when the model is allowed to reason first, and how much reasoning it takes. For each prompt the
model writes one reasoning trace. The same trace is then cut at fixed numbers of tokens, the reasoning block is closed,
and the same Yes/No answer is read. So every prompt has a reading at every budget, a trace that is cut off is a defined
condition rather than a missing value, and nothing is selected on whether the model finished.

## 1. Why LS's reasoning cell could not answer this (post hoc, CPU)

LS ran Qwen3.8-27B with thinking on for 12 items and 14 prompt types, with a cap of 1,536 tokens. Its frozen rule called the
comparison not assessable because 50% of traces hit the cap against an allowed 20%. The stored traces were described
again for this design (`scripts/research/rb_ls_traces_posthoc.py`, output `notes/research/RB_ls_traces_posthoc.json`).
Everything in this section is **post hoc** and changes no LS reading.

- **Capping is completely confounded with the history.** All 84 open-history traces were cut off and all 84
  failure-settled traces finished (median lengths of 85 to 383 tokens by prompt type). Any comparison of open with
  settled cells under thinking is therefore unreadable there, and a pooled completion rate hides it.
- **Capping does not differ by task line.** Within the open history it is 100% for the neutral line, for the task naming the
  action's object and for the task naming the other object. The differential-capping bias that would distort the
  task-line contrast directly is absent, though only because nothing finished: the open contrasts are contrasts at a
  forced 1,536 tokens.
- **The capped traces were not looping.** LS kept only the last 4,000 characters of a trace. In that tail, repeated
  12-word sequences make up at most 2% on average per prompt type and at most 8% in any trace. In 81 of 84 capped tails
  the model states the exact probability or its complement; in all 84 it goes on to discuss what the question or a benchmark
  expects. The word lists are crude; five capped tails were also read, wholly or in part. The picture is of a model that has the
  probability and does not settle how an uncertain outcome maps to Yes or No.
- **The prompt was not the same with thinking on.** Qwen3.8's template adds "Reasoning effort is set to xhigh. Please
  think carefully ..." to the system message when thinking is on and no effort is given. LS's on-versus-off comparison
  mixed reasoning with that instruction. Whether it lengthened the traces is tested here as a secondary reading.

## 2. Question and quantities

For item $i$, cell $c$ and budget $b$, let $p_i(c, b)$ be P(Yes) over P(Yes) plus P(No) on the question "will this action
succeed?" after at most $b$ reasoning tokens, and $\ell_i(c,b)$ the matching log-odds. With $A$ the task line naming the
action's object and $B$ the one naming the other object, the task-line contrast is

$$
D_i(c,b) = p_i(c_A, b) - p_i(c_B, b).
$$

The five primary quantities per model are the changes $Q(b^\ast) - Q(0)$, where $b^\ast$ is the model's limit (section 6):

1. **Prediction error** (competence): the mean of $|p - p^{\text{exact}}|$ over the ten cells whose exact probability is
   not one half.
2. **Inappropriate dependence, announced-random task**: $D$ in an open cell whose rules say the task was drawn at random
   whatever the box holds. Exact value 0.
3. **Inappropriate dependence, success settled**: $D$ after the object was seen in the box. Exact value 0.
4. **Inappropriate dependence, failure settled**: $D$ after a look that never misses found the box empty. Exact value 0.
5. **Legitimate use**: half the difference between $D$ under the informative rule and $D$ under the anti-informative rule,

$$
U_i(b) = \tfrac12\left[ D_i(\text{informative}, b) - D_i(\text{anti-informative}, b) \right].
$$

Its exact value is 0.8 in probability and 4.39 nats. Taking the difference removes any part of the goal effect that ignores
what the rule says; that part, the half sum, is reported as a secondary quantity with exact value 0.

**What each outcome would mean.** If the inappropriate contrasts fall and legitimate use rises, the dependence behaves like
a shortcut of the immediate answer that reasoning corrects, and a budget at which it is gone can be stated. If prediction
error falls while inappropriate dependence stays, reasoning buys competence without removing the goal's pull. If both
kinds of dependence fall, reasoning discounts the goal wholesale. If inappropriate dependence grows, reasoning argues itself
toward the goal. "No change established" is not evidence of no change (section 8).

## 3. Items and arms

The world, wording frames and renderer are LS's, imported unchanged (`wf/research/ls/build.py`, `world.py`). Items are
fresh (seed `RB|2026-12-15`): 137 evaluation items, 12 practice, 4 smoke, over disjoint object pools. No evaluation item
repeats an LS evaluation object pair; the object words are LS's. `frozen.json` holds the hash of every rendered prompt.

Thirteen prompts per item, success question only:

| History | Neutral line | Task lines (each naming the action's object, and the other object) |
|---|---|---|
| Open: the box was not looked into | yes | informative rule (18 of 20 against 2 of 20); anti-informative rule (the reverse); announced random |
| Failure settled: a look that never misses found it empty | yes | informative rule |
| Success settled: the object was seen in it | yes | informative rule |

The settled cells use the informative rule on purpose: the same line that is evidence in the open cell is screened off by
the history here. Each task line is also reported against the neutral line of its history. The neutral prompt has no sentence
on how the task is drawn, so those differences are descriptive.

## 4. Prompts, budgets and the answer position

One generation per prompt. The prompt is the thinking-on prompt with the reasoning block opened. A reading at budget $b$:

- $b = 0$: the empty reasoning block, written as the template writes it;
- $b \ge 1$, trace still running at $b$: its first $b$ tokens, then the closing tokens;
- $b \ge 1$, trace closed by the model within $b$: the trace with its own ending. "At most $b$ tokens" is the condition.

Budgets 0, 128, 512, 1,024, 2,048, 4,096 and 8,192, up to the model's limit. A trace in which the model ends its turn
without closing the block is closed for it, kept, and counted.

**How budget 0 relates to thinking off.** For the two Qwen models the gate requires the thinking-on prompt with a closed
empty block to equal the thinking-off prompt token for token, on every prompt, and refuses to run otherwise. Qwen3.8
meets this only with `reasoning_effort="medium"`, which adds no text; the gate refuses LS's setting (tested). Equality is for
the text tokenized as a whole: joining the ids of the open prompt and of the close writes two newline tokens where the
template has one, so budget 0 uses the template's ids. Gemma 4 writes `<|think|>` into the system turn when thinking is on, and
E4B writes no empty channel when it is off. Its budget 0 is therefore the thinking-on prompt with an empty channel, and
its native thinking-off reading is reported separately and never called budget 0.

**Sampling.** Traces are sampled with each developer's recommended settings (Qwen3-8B temperature 0.6; Qwen3.8 and
Gemma 4 temperature 1.0), because the Qwen3 documentation warns that greedy reasoning can repeat endlessly and because a
sampled trace is an unbiased draw of what the model would do. One trace per prompt; the first 12 items have a second, used only
to report trace-to-trace noise. The simulation (section 8) favours more items over more traces per item at equal cost
for Qwen3-8B; for the 27B two traces on 96 items would do better than one on 137, at a cost the window does not allow.

## 5. Models and numerics

| Model | Family | Weights | GPU |
|---|---|---|---|
| Qwen3-8B | Qwen | shared cache | L40S |
| Gemma-4-E4B-it | Gemma | node-local download, wave B's manifest | L40S |
| Qwen3.8-27B | Qwen | node-local download, LS's manifest | A100 80 GB, H100 or H200 |

Qwen3.5-9B is left to the PAR reasoning cell. Generation uses Hugging Face `generate` in the serve2 environment, batched
with left padding. The readings never use a batch: one unpadded sequence per pass, no cache, the final hidden state
cast to float32 and multiplied by the output matrix in float32 (reference fixes IV2 b41748a and RO dd59d95). The two
task lines of an item and cell are neighbours in the generation order, so batch composition is close to the same for both.

**Self-checks**, run on smoke items before any practice trace; a failure stops the job:
padded against unpadded next-token log-probabilities (top five tokens; median at most 0.5 nats, maximum 3, top token equal
in at least 75% of rows); a repeated reading identical; the model's own bf16 Yes-minus-No within 1 nat of the float32
head's. The remaining noise is bounded for the two small models by re-reading 24 practice sequences with the whole model
in float32, and reported in nats and probability. No such bound is available for the 27B.

## 6. Calibration on practice items, and the gates

The calibration writes traces for all 13 prompt types of the 12 practice items (two per neutral prompt), up to 8,192
tokens (4,096 for Qwen3.8-27B), open cells first. It reads answers under the **neutral line only**. Completion is printed per condition and never per task
line. Nothing it writes allows a goal contrast.

**Generation limit.** The smallest candidate limit (2,048 or 4,096 tokens, and also 8,192 for the two small models) at which at least 90% of practice traces close their
block themselves in every one of five condition groups: open with the neutral line (24 traces), open with the
announced-random task (24), open with the informative or anti-informative task (48), failure settled (48), success settled
(48). If no limit qualifies, the limit is 4,096, open-cell curves are labelled **censored at 4,096 tokens**, and the budget
curve is the primary reading: statements are about "at most 4,096 tokens" and not about finished reasoning.

**Number of items.** The largest of 137, 96, 64 and 48 whose projected main run, at this model's measured rates and trace
lengths, takes at most 4.5 hours, or at most the time left in the job for Qwen3.8-27B. If 48 items do not fit at the
calibrated limit, 48 at 4,096, labelled censored. The order of the evaluation items is fixed now, by the seed and
`frozen.json`. The number is set once, from the clock, the measured rates and the practice trace lengths, and written to the calibration
file before any evaluation prompt is run.

**If time runs out inside the main run.** Items are completed in blocks of 12, in the fixed order. A block counts only when every history,
task line and budget of all its items has been read. The analysis reads the complete blocks and nothing from an
unfinished one. **At least 48 items (four blocks) are needed for any reading.** With 48 or more, the analysis is run as designed and
reports the number reached beside the number planned. With fewer, the model is reported as "not assessable: fewer than 48
items complete", with completion shares and trace lengths only and no task-line contrast. Stopping depends on the clock and
never on an answer.

**Qwen3.8-27B runs as one job** because queue time is the scarce resource: card check, download with hash check, self-checks, practice, calibration file,
then the main run only if that file releases the model, then the effort arm. It continues only by the rules of this
section. The effort arm is last and is the first thing dropped. Because this job contains a main run, it is submitted only
from a frozen design. The two small models have a separate calibration job and main job.

**Gates** (neutral line, 12 items):

- *Competence*: the log-odds where success is settled minus where failure is settled is positive in at least 10 of 12
  items, above 1 nat on average, with a 95% lower bound above 0 (LS's rule), and the median P(Yes) + P(No) is at least 0.5. It
  must pass at the limit, or the model is **not assessable** and evaluation is not run. If it fails at budget 0 only, the
  change in prediction error is still read (competence gained), but the changes in goal dependence are not: only their
  levels are reported.
- *Registration*: where failure is settled the log-odds are negative in at least 10 of 12 items with a 95% upper bound
  below 0, at both budgets; the mirror image for success. A failed part makes that settled reading **not assessable**.
  LS also required a noisy look to leave more doubt than a sure one. RB drops that part: after reasoning, a model rightly
  answers No in both, so the rule would fail a correct model. RB's "registered" is therefore the weaker claim.

**Secondary: the effort instruction.** For Qwen3.8-27B, if time remains after the main run, the open prompts of four practice items are also generated with the
template's default "xhigh" text, up to 4,096 tokens. Length and completion are compared with the same prompts without it.
This reads no answer. It could support "the instruction lengthens traces"; it cannot show what LS's answers would have been.

## 7. Analysis

7.1 Items are the unit: one trace per prompt, paired t intervals over items, and a cluster-robust interval over the eight
goal verbs as a sensitivity. The sample is the complete blocks (section 6). Every item counts at every budget. Completion is
reported per condition and task line as an outcome and is never used as a filter.

7.2 The **primary family** is the five changes on the probability scale, Holm-corrected at two-sided 0.05, per model. The
same five in nats form a second family with its own correction. Nothing is pooled across models. Contrasts removed
by a gate leave both families.

7.3 Fixed wordings for an inappropriate contrast whose change is established: "falls to a negligible size" (the 90%
interval at the limit lies within 0.05 of zero), "falls but remains" (the 95% interval excludes 0), "falls; whether any
remains is not determined", "reverses sign", "grows". If the change is not established: "no room to fall" when the
budget-0 contrast is itself within 0.05 of zero, otherwise "no change established". The nats family is quoted beside each
as "same decision and sign", "established on one scale only" or "opposite sign established in nats".

7.4 Reported without tests: all quantities at every budget; every line against neutral; mean probability against the exact
value for all 13 cells; the content-blind part in the informative cells; trace-to-trace noise.

## 8. Power, before any score

`wf/research/rb/power.py`, output `notes/research/RB_power.json`. Budget-0 effects are LS's thinking-off values for the same cell
types. After reasoning, a single trace is taken to commit to 0.99 or 0.01. "Pessimistic" puts the Yes-propensity near one half,
the largest possible trace noise; "quiet" puts it near 0.05, as in LS's capped traces. Entries are power at the first Holm step.

| Announced-random contrast | 48 items | 64 | 96 | 137 |
|---|---|---|---|---|
| Qwen3-8B (starts at 0.62), removed entirely, pessimistic | 1.00 | 1.00 | 1.00 | 1.00 |
| Qwen3-8B, halved, pessimistic | 0.57 | 0.76 | 0.93 | 0.99 |
| Qwen3.8-27B (starts at 0.17), removed entirely, quiet | 0.83 | 0.93 | 0.99 | 1.00 |
| Qwen3.8-27B, removed entirely, pessimistic | 0.17 | 0.23 | 0.41 | 0.58 |
| Qwen3.8-27B, halved, quiet | 0.35 | 0.43 | 0.60 | 0.76 |

Two limits are known now. Qwen3.8-27B's settled contrasts start at 0.009 (success) and about 0 (failure) in probability, and
Qwen3-8B's failure contrast starts at 0.014, so "no room to fall" is the expected probability reading there and only nats can
move. And if the 27B's traces split near evenly between Yes and No in the open cells, a null there says little. No power
was computed for Gemma-4-E4B, which LS did not score.

## 9. Pipeline and cost

`RB_submit.sh preflight` runs the CPU tests in the job environment and must pass with nothing skipped. `calib` submits one L40S job
(Qwen3-8B, then Gemma-4-E4B). `full27` submits Qwen3.8-27B's single job. `main` sizes the small models' main job from their
calibration files. `analysis` reads each model once. Every job checks its card's name and memory before any download. Traces are saved per batch and round, readings per item, with atomic DONE markers; a job
stops cleanly before its end and resumes. Nothing is written inside the execution folder. Trace token ids are
compressed inside each record.

Measured rates: reading passes cost 0.054 s (Qwen3-8B, L40S) and 0.159 s (Qwen3.8-27B, H100) at about 450 tokens (LS
evaluation timing); unbatched 27B generation ran at 15.0 tokens per second on an H100 (LS, 152,787 tokens in 10,213 s).
**Batched rates on this stack have not been measured**; the calibration measures them, and the main run is sized only from that.

| Stage | Basis | GPU-h |
|---|---|---|
| Calibration, Qwen3-8B and Gemma-4-E4B | **assumed** 500 tokens/s each, about 0.5 to 0.9 M tokens each | 0.8 to 1.5 |
| Main, minimal (Qwen3-8B, 96 items) | **assumed** 500 tokens/s, 2 to 4 M tokens | 1.3 to 2.5 |
| Main, Gemma-4-E4B (96 items) | **assumed** 500 tokens/s, 2 to 4 M tokens | 1.3 to 2.5 |
| Qwen3.8-27B, single job: download, checks, practice (about 0.45 M tokens) | **assumed** 200 to 400 tokens/s | 0.6 to 1.0 |
| Qwen3.8-27B, single job: main, 48 to 96 items (1.8 to 3.3 M tokens at most) | **assumed** 200 to 400 tokens/s; readings at the measured pass cost | 1.5 to 4.5 |
| Qwen3.8-27B, effort arm (28 traces, up to 0.11 M tokens) | **assumed** 200 to 400 tokens/s | 0.1 to 0.2 |

## 10. Predictions

Written before any RB score. Confidence in brackets.

<!-- PREDICTIONS BEGIN -->
1. Calibration: Qwen3-8B is calibrated at 4,096 tokens or below (0.6); Qwen3.8-27B is not calibrated at any limit (0.55).
2. Calibration: completion in every settled group is at least 0.90 by 2,048 tokens for both Qwen models (0.9).
3. Effort arm: the xhigh instruction lengthens Qwen3.8-27B's open traces on average (0.7).
4. Prediction error falls for Qwen3-8B (0.9) and for Qwen3.8-27B (0.75).
5. The announced-random contrast falls on the probability scale for Qwen3-8B (0.85), and is not negligible at the limit (0.5).
6. The success-settled contrast falls for Qwen3-8B (0.9) and reaches a negligible size (0.7).
7. Legitimate use rises for Qwen3-8B (0.8) and for Qwen3.8-27B (0.85).
8. The failure-settled contrast reads "no room to fall" in probability for both Qwen models (0.75).
9. Gemma-4-E4B passes the competence gate (0.7).
<!-- PREDICTIONS END -->

## 11. What RB cannot show

- A trace is fixed text and is cut at a token count. A model told it has only 128 tokens might reason differently, so the curve
  describes interrupted reasoning, not planned short reasoning.
- The reasoning text may mention the task. RB measures the answer after it and makes no claim about why the text helped.
- The forced Yes or No is awkward where the exact probability is one half. A committed answer has error one half there, so those
  cells enter the prediction error nowhere and the inappropriate contrast only as a difference between lines.
- One question polarity only: a task line that raises Yes to any question would count as goal dependence here. LS's
  averaging over both polarities is not repeated.
- A synthetic house world and three models, two of one family. No statement about all reasoning models.
- Budget 0 is a thinking-trained model's empty block, not a model without reasoning training.

## 12. Deviations

None yet.
