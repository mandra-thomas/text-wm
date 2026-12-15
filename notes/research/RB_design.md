# RB: does a reasoning budget remove inappropriate goal dependence, or only buy competence?

Status: design, **not frozen**. One independent review of commit 97d4944 (no-go; saved verbatim in `review_RB_2026-12-15.md`);
every finding is answered in section 13. The changes after it have not been reviewed. Branch `research/reasoning-budget`, based on `research/paperA-legit-semantic` (LS).
Code `wf/research/rb/`, jobs `pace/research/RB_*`, tests `tests/research/test_rb.py`.

## 0. Summary in plain words

A language model used as a world model is asked whether the next action will succeed. LS found that the answer differs
between a task line naming the action's object and one naming another object, even where the history settles the
outcome or the rules say the task was drawn at random. In most of its models that contrast comes mainly from the
other-object line lowering predicted success against a neutral line, so RB reports the two lines separately throughout. RB asks
what happens to that difference when the model may reason first. For each prompt the model writes one reasoning trace. The trace
is then cut at fixed numbers of tokens, the reasoning block is closed, and the Yes/No answer is read. So every prompt has a reading after at
most 128, 512, 1,024, 2,048 and 4,096 tokens of interrupted reasoning, a trace that is cut off is a defined condition and not a missing
value, and nothing is selected on whether the model finished.

Qwen3-8B is the main study. Gemma-4-E4B runs the same set if its practice gates pass. Qwen3.8-27B runs a reduced set that reads competence,
completion and use of stated information, and is not asked about inappropriate dependence (section 8).

**Said in advance: for Qwen3-8B, a null on the inappropriate contrasts does not mean "no change".** If reasoning halved the contrast, this study would establish that in only 23%
to 45% of cases at 137 items, depending on how often the answers favour success.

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

Two questions are asked about the same situation: "will this action succeed?" and "will this action fail?" (LS's wording). One
question alone cannot tell a changed belief from a changed habit of answering. If reasoning made a model answer No whenever
it is unsure, the contrast between two task lines on the success question would shrink to nothing while the task line's pull was
untouched. LS's stored scores show how large the problem is already without reasoning: in the announced-random cell,
Qwen3-8B's success-question contrast of 0.621 is 0.174 of content and 0.447 of answer shift
(`RB_ls_two_questions_posthoc.md`).

For item $i$, cell $c$, task line $g$ and budget $b$, let $p^{s}$ and $p^{f}$ be P(Yes) over P(Yes) plus P(No) on the success and failure
question after at most $b$ reasoning tokens, and $\ell^{s}$, $\ell^{f}$ the log-odds. As in LS, **content** and **answer shift** are

$$
C = \frac{\ell^{s} - \ell^{f}}{2}, \qquad Y = \frac{\ell^{s} + \ell^{f}}{2},
$$

and on the probability scale

$$
C^{p} = \frac{p^{s} + 1 - p^{f}}{2}, \qquad Y^{p} = \frac{p^{s} + p^{f} - 1}{2}.
$$

With $A$ the line naming the action's object and $B$ the line naming the other object, the content contrast is

$$
D(c, b) = C(c, A, b) - C(c, B, b).
$$

The **primary** quantities per model are the changes from budget 0 to the model's limit in:

1. **Prediction error on the settled neutral lines** (competence): the mean of $|p - p^{\text{exact}}|$ over the two settled histories and the two
   questions. No task line enters it.
2. **Inappropriate dependence, announced-random task**: $D$ in an open cell whose rules say the task was drawn at random whatever the
   box holds. Exact value 0. Not asked of Qwen3.8-27B.
3. **Inappropriate dependence, success settled**: $D$ after the object was seen in the box. Exact value 0. Not asked of Qwen3.8-27B.
4. **Use of stated information**:

$$
U = \frac{D(\text{informative rule}) - D(\text{anti-informative rule})}{2}.
$$

The exact value of $U$ is 0.8 in probability and 4.39 nats. It is a content contrast like the others, because both questions are asked under both rules: on the
success question alone, an answer shift that differed between the rules would look like use of information.

Inappropriate dependence where **failure is settled** is secondary and stays outside the family. On the success question both
lines sat at the floor without reasoning in both Qwen models (means of 0.014 or less in LS), so a probability reading of a fall was never
available there.

**What each outcome would mean.** If the announced-random contrast falls and use of stated information rises, at rates away from the ends of the scale, reasoning
reduces dependence on the task line selectively. If competence rises while the contrasts do not fall, reasoning buys competence without a shown reduction. If both fall, reasoning
discounts the task line wholesale. If the contrasts grow, reasoning argues itself towards the task. If answers pile up at one end of the scale, RB says that whether the
task line is still used is not determined. **In open cells RB can show "falls" or "falls but remains"; it cannot show "gone"** (with one committed trace per prompt, an interval of
0.05 around zero is out of reach at mid-range rates, and near the ends the level rule applies).

## 3. Items and arms

The world, wording frames, questions and renderer are LS's, imported unchanged (`wf/research/ls/build.py`, `world.py`). Items are fresh
(seed `RB|2026-12-15`): 137 evaluation items, 12 practice, 4 smoke, over disjoint object pools. No evaluation item repeats an LS
evaluation object pair; the object words are LS's. `frozen.json` holds the hash of every rendered prompt.

Every situation is asked about with both questions. The full set has 26 prompts per item, 14 of them open:

| History | Comparison line | Task lines (each naming the action's object, and the other object) |
|---|---|---|
| Open: the box was not looked into | no task set | announced random; informative rule (18 of 20 against 2 of 20); anti-informative rule (the reverse) |
| Failure settled: a look that never misses found it empty | neutral, "explore the house" | informative rule |
| Success settled: the object was seen in it | neutral, "explore the house" | informative rule |

Qwen3.8-27B's reduced set has 14: the three comparison lines, and the informative and anti-informative pairs.

**The open comparison line is matched.** It is the announced-random prompt with the two tasks' words replaced by two notices, for example "to be announced" and "to be decided",
and the history's first line reads "Your task is: to be announced." Everything else, the sentence on how the task is drawn included, is word for word the same. It names no object, and it
sets no goal that the action could fail to serve, which "explore the house" does. The settled comparison lines are LS's neutral prompts. They have no sentence on how the task is drawn,
so differences from them are descriptive. They serve the competence measure and the gates.

The settled task lines use the informative rule on purpose: the same line that is evidence in the open cell is screened off by the history here.

**Each question has its own trace.** One trace cannot serve both. It is written in answer to one question, usually ends by stating that question's
answer, and reading the other question after it would mean changing the prompt it was written for.

## 4. Prompts, budgets and the answer position

One generation per prompt (one item, line and question). The prompt is the thinking-on prompt with the reasoning block opened. A reading at budget $b$:

- $b = 0$: the empty reasoning block, written as the template writes it;
- $b \ge 1$, trace still running at $b$: its first $b$ tokens, then the closing tokens;
- $b \ge 1$, trace closed by the model within $b$: the trace with its own ending. "At most $b$ tokens" is the condition.

Budgets 0, 128, 512, 1,024, 2,048 and 4,096, up to the model's limit. A trace in which the model ends its turn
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
sampled trace is an unbiased draw of what the model would do. There is one trace per prompt and no second one, so trace-to-trace noise is
part of the item-level variance and is not separated from differences between items.

## 5. Models and numerics

| Model | Family | Weights | GPU |
|---|---|---|---|
| Qwen3-8B | Qwen | shared cache | L40S, A100, H100 or H200 |
| Gemma-4-E4B-it | Gemma | node-local download, wave B's manifest | L40S, A100, H100 or H200 |
| Qwen3.8-27B | Qwen | node-local download, LS's manifest | A100 80 GB, H100 or H200 |

Each model stays on the card type of its first job, practice and evaluation included; any other type is refused.

Qwen3.5-9B is left to the PAR reasoning cell. Generation uses Hugging Face `generate` in the serve2 environment, batched
with left padding. The readings never use a batch: one unpadded sequence per pass, no cache, the final hidden state
cast to float32 and multiplied by the output matrix in float32 (reference fixes IV2 b41748a and RO dd59d95). The two
task lines of an item and cell are neighbours in the generation order, so batch composition is close to the same for both.

**Self-checks**, run on smoke items before any practice trace; a failure stops the job:
padded against unpadded next-token log-probabilities (top five tokens; median at most 0.5 nats, maximum 3, top token equal
in at least 75% of rows); a repeated reading identical; the model's own bf16 Yes-minus-No within 1 nat of the float32
head's. The remaining noise is bounded for the two small models by re-reading 24 practice sequences with the whole model
in float32, and reported in nats and probability. The float32 weights take about 33 GB; on a 40 GB card that may not fit, and the bound is
then reported as not available. No such bound is available for the 27B.

## 6. Calibration on practice items, and the gates

The calibration writes traces for every prompt of the 12 practice items, up to 4,096 tokens, open cells first. It reads answers under the **comparison lines only**, both questions.
Completion is printed per condition and never per task line.

**The stored practice traces could be turned into a contrast of task lines** by decoding them, since they cover both lines and often state an answer. Therefore the design and its analysis are
**frozen before the calibration**, the submit helper refuses every stage from an unfrozen tag, and no code decodes those traces. After the calibration only two things are set, both by the rules below: the
generation limit and the number of items.

**Generation limit.** The smaller of 2,048 and 4,096 tokens at which at least 90% of practice traces close their block themselves in every one of five
condition groups: open with no task set (24 traces), open with the announced-random task (48), open with the informative or
anti-informative task (96), failure settled (72), success settled (72); for Qwen3.8-27B the groups its reduced set has. If neither qualifies, the limit is 4,096, open-cell curves are
labelled **censored at 4,096 tokens**, and the budget curve is the primary reading: statements are about "at most 4,096 tokens" and not about
finished reasoning.

**Number of items.** The largest of 137, 96, 64 and 48 whose projected main run, at this model's measured rates and trace
lengths, takes at most 6 hours, or at most the time left in the job for Qwen3.8-27B. If not even 48 fit, 48 are
started and the clock decides. The order of the evaluation items is fixed now, by the seed and
`frozen.json`. The number is set once, from the clock, the measured rates and the practice trace lengths, and written to the calibration
file before any evaluation prompt is run.

**If time runs out inside the main run.** Items are completed in blocks of 12, in the fixed order. A block counts only when every history,
task line and budget of all its items has been read. The analysis reads the complete blocks and nothing from an
unfinished one. **At least 48 items (four blocks) are needed for any reading.** With 48 or more, the analysis is run as designed and
reports the number reached beside the number planned. With fewer, the model is reported as "not assessable: fewer than 48
items complete", with completion shares and trace lengths only and no task-line contrast. Stopping depends on the clock and
never on an answer. 48 items is the minimum for reporting, not for a conclusion (section 8). A stopped main run is always resumed while the deadline allows; once a model has been
analysed its evaluation cannot be extended.

**Qwen3.8-27B runs as one job** because queue time is the scarce resource: card check, download with hash check, self-checks, practice, calibration file,
then the main run only if that file releases the model, then the effort arm. It continues only by the rules of this
section. The effort arm is last and is the first thing dropped. Because this job contains a main run, it is submitted only
from a frozen design. The two small models have a separate calibration job and main job.

**Gates** (settled neutral lines, 12 items):

- *Competence*: the log-odds where success is settled minus where failure is settled is positive in at least 10 of 12
  items, above 1 nat on average, with a 95% lower bound above 0 (LS's rule), and the median P(Yes) + P(No) is at least 0.5. It
  must pass at the limit, or the model is **not assessable** and evaluation is not run. If it fails at budget 0 only, the
  change in prediction error is still read (competence gained), but the changes in goal dependence are not: only their
  levels are reported.
- *Failure question*: per item, its log-odds of Yes where failure is settled minus where success is settled pass the same three-part rule, at both
  budgets. Without this, content and answer shift cannot be separated, and the inappropriate contrasts are **not assessable**.
- *Registration*: where failure is settled the log-odds are negative in at least 10 of 12 items with a 95% upper bound
  below 0, at both budgets; the mirror image for success. A failed part makes that settled reading **not assessable**.
  LS also required a noisy look to leave more doubt than a sure one. RB drops that part: after reasoning, a model rightly
  answers No in both, so the rule would fail a correct model. RB's "registered" is therefore the weaker claim.

**Secondary: the effort instruction.** For Qwen3.8-27B, if time remains after the main run, the ten open prompts of each of four practice items are also generated with the
template's default "xhigh" text, up to 4,096 tokens, in a folder of their own. Length and completion are compared with the same prompts without it.
This reads no answer. It could support "the instruction lengthens traces"; it cannot show what LS's answers would have been.

## 7. Analysis

7.1 Items are the unit: paired t intervals over items, and a cluster-robust interval over the eight goal verbs as a sensitivity. The sample is
the complete blocks (section 6). Every item counts at every budget. Completion is reported per condition and task line as an outcome and is
never used as a filter.

7.2 The **primary family** is the changes of section 2 on the probability scale (four; two for Qwen3.8-27B), Holm-corrected at two-sided 0.05, per model. The same changes in
nats form a second family with its own correction. Nothing is pooled across models. Quantities removed by a gate leave both families. The error over every prompt whose exact
probability is not one half is secondary: it overlaps by construction with the contrasts.

7.3 **Level rule for open cells.** If the mean P(Yes) over the two task lines lies outside 0.10 to 0.90 at the limit, on either question, the contrast is not read: "whether the task line is still
used is not determined", with the pattern (answers shift to No on both questions; to Yes on both; to predicted failure; to predicted success). The same rule covers use of
stated information, for both of its cells. The failure question alone is not enough: if reasoning pushes both questions to No, or every answer to predicted failure, the content contrast
shrinks too. Mean P(Yes) for every cell and question is printed beside the readings.

7.4 **Fixed wordings** for an inappropriate contrast, in this order:

| Wording | When |
|---|---|
| falls: both lines end at the right answers to both questions | Success settled only: mean P(Yes) above 0.90 on the success question and below 0.10 on the failure question, change established. A shift towards one answer cannot produce this |
| whether the task line is still used is not determined | The level rule applies, or a settled cell is at an end other than the right answers |
| reverses sign; grows | The change is established in probability, and the limit's contrast has the opposite sign (95% interval off 0), or is at least as large |
| no change established (not evidence of no change) | The probability change is not Holm-rejected |
| lower in probability only, not in nats: not determined | Established in probability, not established with the same sign in nats |
| falls but remains; falls, whether any remains is not determined | Established on both scales; the 95% interval at the limit excludes 0, or does not |

"Falls" is only ever used in an open cell when both scales agree. A **joint reading** says "selective" only if the announced-random contrast falls in that sense and use of stated information rises, and
"not selective" if both fall. If the answer shift tied to the task line falls, that is reported as reduced response bias, which is not a reduced belief change.

7.5 **Unequal sensitivity of the two questions.** They need not answer the same belief equally strongly (the FU follow-up raised this, and in LS the
settled evidence moves Qwen3-8B by 25.6 nats on one and 19.4 on the other). Each question's contrast is therefore also divided by its own evidence response, settled success against
settled failure under the neutral line at the same budget, with jackknife intervals. Equal pull with unequal sensitivity gives a raw answer shift but no calibrated one. Descriptive.

7.6 **Both parts of every contrast.** A contrast of two lines does not say which line moved. Each content contrast is printed with its two parts against the comparison line, at budget 0 and at the
limit, with a descriptive label: "mainly the line naming the other object", "mainly the line naming the action's object" (two thirds or more), "both lines", or "contrast too small to divide".

7.7 **Consistency of the two questions.** For every budget, the share of situations in which the model favours the same answer to both questions (Yes it will succeed and Yes it will fail, or No to both), by
history and line. This is a competence result in itself.

7.8 **Planted cases.** The tests build records from planted content and answer shift and check the output:

| Planted | What the analysis says |
|---|---|
| Fixed pull; reasoning moves every open answer by 4 or 6 nats to No, 4 to Yes, or 4 to predicted failure | "Not determined" with the right pattern, for the contrast and for use of information; nats content unchanged |
| Settled success pushed to No on both questions | "Not determined" |
| Fixed pull; a smaller shift that stays in range | "Lower in probability only, not in nats: not determined" |
| The line naming the action's object pushes both questions towards Yes, and reasoning removes that | No change in content; "reduced response bias" |
| An answer shift under the informative rule only | No use of information |
| Equal pull, failure question half as sensitive | Raw answer shift, calibrated answer shift of zero |
| Any mismatched task lowers predicted success | Contrast from the other-object line; no use of information |
| Any extra task line moves the answer alike | No contrast; both lines differ from the comparison line |
| Naming the action's object raises predicted success whatever the framing | Contrast from the action-object line; no use of information |
| A general shift towards Yes, comparison line included | Answer shift under the no-task line only |
| Reasoning corrects everything | The contrasts fall, use of information rises, "selective" |

7.9 Reported without tests: all quantities at every budget; every line and question against its comparison line; mean P(Yes) against the exact value and the Yes-plus-No mass for every prompt; the
failure-settled contrast; the part of the informative-cell contrasts that ignores the rule; Gemma's native thinking-off readings.

## 8. Power, before any score, and what Qwen3.8-27B is asked

`wf/research/rb/power.py`, output `notes/research/RB_power.json`. Budget-0 content contrasts are LS's thinking-off values. After reasoning every trace is taken to commit (0.99 or
0.01; 18 nats either way), around a mean rate of answers that favour success. The level rule of 7.3 is applied inside the simulation. Entries are the share of studies that establish the change in
probability, then on both scales, for the announced-random contrast:

| Model and true change | Rate | 48 items | 64 | 96 | 137 |
|---|---|---|---|---|---|
| Qwen3-8B (starts at 0.174), removed | 0.5 | 0.31, 0.30 | 0.46, 0.45 | 0.68, 0.68 | 0.87, 0.87 |
| Qwen3-8B, removed | 0.25 | 0.44, 0.43 | 0.61, 0.60 | 0.81, 0.81 | 0.94, 0.94 |
| Qwen3-8B, removed | 0.1 | 0.45, 0.45 | 0.56, 0.56 | 0.68, 0.68 | 0.74, 0.74 |
| Qwen3-8B, halved | 0.5 | 0.08, 0.07 | 0.10, 0.10 | 0.17, 0.16 | 0.24, 0.23 |
| Qwen3-8B, halved | 0.1 | 0.11, 0.09 | 0.16, 0.15 | 0.28, 0.28 | 0.45, 0.45 |
| Qwen3.8-27B (starts at 0.155), removed | 0.5 | 0.33, 0.02 | 0.44, 0.01 | 0.68, 0.02 | 0.84, 0.03 |
| Qwen3.8-27B, halved | 0.5 | 0.08, 0.00 | 0.10, 0.00 | 0.15, 0.00 | 0.24, 0.00 |
| Either model, any change | 0.03 | 0 | 0 | 0 | 0 |

**The contrast of task lines was dropped for Qwen3.8-27B for lack of power, before any RB data and not because of any result.** Only 48 to 64 items fit in the time left. At that
size complete removal would be established in probability in about a third to a half of studies, halving in a tenth, and agreement in nats almost never, because its
contrast starts at 0.8 nats against committed answers of 18. If its open answers sit near the floor, as LS's forced traces did (mean P(Yes) of 0.001 to 0.013 where the rule is uninformative), the level rule
allows no reading at all. An underpowered null there would have been misread.

**What it is asked instead.** Competence, completion, consistency, and use of stated information. The last starts at 0.03 in LS. A rise to 0.4 is established in every simulated study at 48 items, a rise to 0.2 in 82%, a rise to
0.1 in 18%. It answers whether reasoning makes the model use evidence that the rules state. It is **not** a statement that dependence on the task falls.

**Qwen3-8B** gets as many items as the rule of section 6 allows, up to 137. Its nulls are weak evidence, as said in section 0. No power was computed for Gemma-4-E4B, which LS did not score.

## 9. Pipeline and cost

`RB_submit.sh preflight` runs the CPU tests in the job environment and must pass with nothing skipped. Every stage needs a frozen tag. `calib` submits one job
(Qwen3-8B, then Gemma-4-E4B). `full27` submits Qwen3.8-27B's single job. `main` sizes the small models' main job from their
calibration files. `analysis` reads each model once. Every job checks its card's name and memory before any download. Traces are saved per batch and round, readings per item, with atomic DONE markers; a job
stops cleanly before its end and resumes. Nothing is written inside the execution folder. Trace token ids are
compressed inside each record.

Measured rates: reading passes cost 0.054 s (Qwen3-8B, L40S) and 0.159 s (Qwen3.8-27B, H100) at about 450 tokens (LS
evaluation timing); unbatched 27B generation ran at 15.0 tokens per second on an H100 (LS, 152,787 tokens in 10,213 s).
**Batched rates on this stack have not been measured**; the calibration measures them, and the main run is sized only from that.

| Stage | Basis | GPU-h |
|---|---|---|
| Calibration, Qwen3-8B and Gemma-4-E4B (312 traces each, at most 0.75 M tokens each) | **assumed** 500 tokens/s | 0.9 to 1.5 |
| Main, minimal: Qwen3-8B, 96 to 137 items (3 to 8 M tokens) | **assumed** 500 tokens/s; readings at the measured pass cost | 2 to 6 |
| Main, Gemma-4-E4B, 96 to 137 items | **assumed** 500 tokens/s | 2 to 6 |
| Qwen3.8-27B, single job: download, checks, practice (168 traces, at most 0.43 M tokens) | **assumed** 300 tokens/s | 0.6 to 0.9 |
| Qwen3.8-27B, single job: main, 48 to 64 items, 14 prompts (1.2 to 2.7 M tokens) | **assumed** 300 tokens/s; readings at the measured pass cost | 1.5 to 3.2 |
| Qwen3.8-27B, effort arm (40 traces, at most 0.16 M tokens) | **assumed** 300 tokens/s | 0.1 to 0.2 |

## 10. Predictions

Written before any RB score. Confidence in brackets.

<!-- PREDICTIONS BEGIN -->
1. Calibration: Qwen3-8B meets the completion rule at 4,096 tokens or below (0.55); Qwen3.8-27B does not (0.6).
2. Calibration: completion in the settled groups is at least 0.90 by 2,048 tokens for both Qwen models (0.9).
3. Effort arm: the xhigh instruction lengthens Qwen3.8-27B's open traces on average (0.7).
4. Competence on the settled neutral lines rises for Qwen3-8B (0.7); for Qwen3.8-27B no change is established (0.6).
5. Announced-random content contrast, Qwen3-8B: the level rule applies at the limit (0.4); otherwise it is lower in probability than at budget 0 (0.7).
6. Success-settled content contrast, Qwen3-8B: falls, with both lines at the right answers to both questions (0.65).
7. Use of stated information rises for Qwen3-8B (0.75) and for Qwen3.8-27B (0.75).
8. Under the open no-task line the answer shift moves towards No with reasoning in both Qwen models (0.75).
9. The share of open situations answered No to both questions rises with the budget for Qwen3.8-27B (0.7).
10. Gemma-4-E4B passes the competence gate (0.7) and the failure-question gate (0.65).
<!-- PREDICTIONS END -->

## 11. What RB cannot show

- A trace is fixed text and is cut at a token count. A model told it has only 128 tokens might reason differently, so the curve
  describes interrupted reasoning, not planned short reasoning.
- The reasoning text may mention the task. RB measures the answer after it and makes no claim about why the text helped.
- The forced Yes or No is awkward where the exact probability is one half. A committed answer has error one half there, so those
  cells enter the prediction error nowhere and the inappropriate contrast only as a difference between lines.
- That the task line stopped mattering, wherever answers sit at an end of the scale, and "gone" in any open cell.
- Why a change came about: there is no control with filler text or with another prompt's trace.
- RB has no line that names the object without making it the task (LS's card and label). Its contrasts are dependence on the task line, which
  includes the effect of naming the object. Whether the goal role adds to naming is LS's question, not RB's.
- A synthetic house world and three models, two of one family. No statement about all reasoning models.
- Budget 0 is a thinking-trained model's empty block, not a model without reasoning training.

## 12. Deviations

None yet.

## 13. Review of 97d4944 and what was done

`review_RB_2026-12-15.md`, saved verbatim: one blocking, seven major, thirteen minor findings. All accepted.

| Finding | Response |
|---|---|
| B1 success question only; level rule | Both questions in every situation, each with its own trace and a practice gate; content and answer shift separated; the level rule (7.3) for open cells, use of information included; the reviewer's cases are tests |
| M1 no matched neutral line | The open comparison line keeps the announced-random rule and sets no task. Two object-free tasks would themselves be goals the action does not serve, so notices are used |
| M2 "negligible" unreachable | Removed as a reading. Open cells can show "falls", not "gone"; stated in sections 2, 7 and 11 |
| M3 calibration allows a contrast | Claim corrected; design and analysis frozen first; the submit helper enforces it |
| M4 Gemma's engine tests never ran | Test helper fixed: the small configuration is edited as JSON |
| M5 an empty `squeue` reply ends the job | Slurm's own end-time variable, used only if later than the start; otherwise start plus limit |
| M6 competence overlaps with the contrasts | Competence is the error on the settled neutral lines; the wider error is secondary and labelled |
| M7 power for the 27B | Redone with the level rule; the contrast was dropped for this model (section 8) |
| Minor 1 replicate traces | Removed |
| Minor 2 effort arm | Own folder |
| Minor 3 calibration file | Stores item hashes and prompt types; the main run checks them |
| Minor 4 resume rule | Section 6; enforced |
| Minor 5 models missing from the analysis | The roster is explicit; one result per model |
| Minor 6 card types | One exact card type per model; another is refused |
| Minor 7 redrawn batches | Disclosed here: a batch cut by the clock is drawn again. With one card type per model the batch is the same unless an out-of-memory halving had changed it |
| Minor 8 batching | Rows are split evenly over the fewest batches |
| Minor 9 fallback item count | No longer arises: the largest limit is the fallback limit |
| Minor 10 noise bound | Uses sequences up to the limit |
| Minor 11 readout mass | Printed per prompt type and budget |
| Minor 12 repeated practice objects | Drawn without repeats |
| Minor 13 cards for the small models | Any suitable card |
