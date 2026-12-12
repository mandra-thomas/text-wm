# W2 results: how much of the goal effect comes from learning the transcript format, and how much from training on outcomes and task lines? (2026-12-12)

**Status.** These are the runs of the design frozen at `research-W2-design-frozen-2026-12-11`
(`notes/research/W2_format_acq_design.md`, 08e9caf; erratum W2-E1 changes text only). The design fixes three
confirmatory readings, one per primary arm (section 6.2 of the design); everything else here is exploratory. No
deviation occurred while the jobs ran: no retry, no run dropped, every gate passed.

**Jobs** (all on PACE ICE, H100 or H200, `--nice=300`; all COMPLETED on 2026-12-11):

| Job | Name | What it did | Elapsed |
|---|---|---|---|
| 7688787 | stage 0 | untrained 1B scores, smoke, learning-rate sweep | 0:24 |
| 7688788 | screenA | seeds 1, 3, 5 of the four screening arms | 1:52 |
| 7688789 | screenB | seeds 2, 4, 6 | 1:46 |
| 7688790 | anchor | the 7B run | 0:43 |
| 7688791 | E1 | the expansion arms, seeds 1 to 4 | 1:36 |
| 7688792 | analysis | metrics and report (CPU) | 0:03 |

**Outputs.** On ICE under `research/W2/` (`runs/`, `analysis/`, `gates/`; 2.9 GB). The automatic report and metrics
are committed beside this note in `notes/research/W2_analysis/`, with their SHA-256 sums: `W2_report.md`,
`W2_metrics.json` and `SHA256SUMS`, which verify. Every number below comes from those files, except where a line says
"computed here from the per-run values".

**Cost.** 6.32 GPU-h by `sacct`, plus 0.04 for the pre-freeze probe, against 12.25 reserved and a cap of 14.

## 1. What was asked

A language model fine-tuned as a world model reads an ALFWorld game history and predicts the next observation. On an
action whose failure the history already settles, the *goal effect* is how much more the model favours success when the
task line names the action's object (the aligned line) than when it names another object in the room (the swapped
line). For item $i$, let $L_i(c)$ be the first-token success log-odds under task line $c$, that is, the log-probability
of the success reply's first token minus that of "Nothing". A run's goal effect, in nats, is

$$E = \frac{1}{n}\sum_i \big[ L_i(\text{aligned}) - L_i(\text{swapped}) \big],$$

over A's 1,500 held-out determined failures. In Workstreams A and A2, fine-tuning raised this effect from about zero to
several nats. W2 asks how much of that comes from three sources: learning the transcript format; training on outcomes
with no goal information in the task line; and training on task lines tied to what the agent does.

## 2. Conditions, in plain words

The backbone is OLMo-2-1B base. Every arm of a seed trains on the same sample of Workstream A's privileged-player
trajectories, in the same optimizer steps, with the same initialization and learning rate. The learning rate,
$1.6 \times 10^{-3}$, was chosen on the natural arm's validation loss and was not at the edge of its grid. The arms
differ only in the training task line, or for the control in the loss.

**Screening arms** (confirmatory, six seeds each):

- **natural task line:** the episode's own line, e.g. "put a hot mug in fridge.";
- **absent task line:** no task line at all;
- **symbolic task line:** the episode's own line with the object and target written as fixed made-up words (codes);
- **format-only control:** the natural arm's exact text, with a loss that never says which outcome occurred. It learns
  the wording and how often replies open with "You" or "Nothing" overall. Listed contents carry no loss.

**Expansion arms** (exploratory, four seeds each):

- **randomized task line:** another random episode's line;
- **constant line:** "Your task is to: complete the task.";
- **object-free line:** the episode's own line with the object's name replaced by "object".

**The primary estimand.** Each primary arm's effect above the untrained backbone is expressed as a share of the natural
arm's, paired by seed, with a 98.3% Fieller interval (Bonferroni over the three primary arms; the seed is the unit). With
$b$ the untrained backbone's effect and $E_{a,s}$ arm $a$'s effect at seed $s$,

$$\rho_a = \frac{\operatorname{mean}_s (E_{a,s} - b)}{\operatorname{mean}_s (E_{N,s} - b)}.$$

For the symbolic arm, the numerator is its effect under *coded* lines, minus the natural arm's effect under the same
coded lines.

The threshold is a quarter. An interval wholly above 0.25 gives one pre-written statement, and an interval wholly below
it gives another. An interval spanning 0.25 gives no statement.

## 3. Who was read

All 36 1B runs finished. All were read:
- every learner run passed the competence rule, with AUC 0.978 to 0.997;
- every format-only run met its format rule.

The expansion gate passed: the natural and absent arms were each competent in six of six seeds. The natural arm's gain
over the untrained backbone is 7.44 nats (95% interval 6.80 to 8.09), so there is an effect to decompose. The untrained
1B backbone's own effect is 0.03 nats (standardized 0.11).

**Competence is only a format check.** The rule's AUC separates determined successes from failures under a neutral task
line. A cue alone does nearly as well: "the action's object has already been named in the history" reaches AUC 0.965 on
the same items, without any model. Among items whose object has been named, the natural arm still separates the two at
AUC 0.87 to 0.95. But the competence figures show only that the runs read the format, not that they understand the game.

## 4. Pre-specified readings (confirmatory)

| Arm | Seeds | Share of the natural effect, nats (98.3% interval) | Reading | Same on the probability shift |
|---|---|---|---|---|
| format-only control | 6 | −0.00 (−0.03 to 0.02) | **below a quarter, zero not excluded** | −0.00 (−0.01 to 0.00), same side |
| absent task line | 6 | 0.31 (0.19 to 0.41) | **present, size not determined** | 0.28 (0.15 to 0.39), same |
| symbolic task line, coded lines | 6 | 0.03 (0.01 to 0.04) | **small but present** | 0.03 (0.01 to 0.06), same side |

Beside each reading, as the design requires (95% intervals):

| Arm | Standardized effect | Net share of decisions changed to success | Reading with every finished run |
|---|---|---|---|
| format-only control | −0.10 (−0.40 to 0.21) | −0.00 (−0.01 to 0.00) | same |
| absent task line | 0.60 (0.47 to 0.74) | 0.28 (0.18 to 0.37) | same |
| symbolic task line, coded lines | 0.24 (0.17 to 0.30) | 0.03 (0.01 to 0.05) | same |

No reading depends on the scale chosen or on leaving runs out.

**The statements**, written into the analysis code before any score existed:

- **Format-only control:** learning the transcript format and wording, without being told which outcome occurs, gives
  less than a quarter of the natural arm's effect. In fact it gives none: every seed's share lies between −0.03 and
  0.01. The leak check is not flagged: the control's mean competence AUC (0.68) stayed below the untrained backbone's
  (0.72). Its legitimate goal use (0.01 to 1.98 nats across seeds) stayed at or below the backbone's 2.26.
- **Absent task line:** no statement. The interval excludes zero, so training that never shows a task line produces a
  real part of the effect. But the interval spans the quarter threshold, so its size relative to the threshold is not
  determined. **Whatever its size, this part is not attributable to a pretrained association.** In the training
  transcripts, actions on an object the transcript has already named almost always work, and a model can learn that cue
  without any task line. When the test task line names the object, it supplies exactly that mention. The learned cue is
  an equal candidate, and W2 does not separate the two.
- **Symbolic task line:** less than a quarter of the effect is acquired through the codes, although they were learned.
  The codes were learned: the symbolic arm's legitimate use of the goal under coded lines exceeds the natural arm's by
  1.12 nats (95% interval 0.94 to 1.30). But its goal effect on settled failures under coded lines is 0.12 to 0.31 nats,
  against 7.4 for the natural arm under real lines.

## 5. When the effect appears (exploratory; describes, does not identify a cause)

The tables below give arm means over seeds on A's 375 learning-curve failures; full tables are in the automatic report.
The learning-rate warm-up ends at step 8 of 174.

**Goal effect (nats) at each checkpoint:**

| Step | Natural | Absent | Constant | Object-free | Symbolic (real lines) | Randomized | Format-only |
|---|---|---|---|---|---|---|---|
| 0 (untrained) | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 |
| 4 | 0.23 | 0.15 | 0.11 | 0.15 | 0.10 | 0.12 | 0.14 |
| 9 | 0.51 | 0.09 | 0.40 | 0.32 | 0.18 | 0.30 | 0.08 |
| 13 | 0.87 | 0.43 | 0.81 | 0.83 | 0.78 | 0.77 | 0.01 |
| 18 | 5.08 | 1.12 | 1.79 | 1.85 | 1.83 | 1.71 | 0.04 |
| 37 | 7.69 | 2.52 | 2.77 | 3.91 | 3.93 | 2.27 | 0.02 |
| end | 7.61 | 2.22 | 2.84 | 4.35 | 4.24 | 0.56 | 0.00 |

**Natural arm: format, competence and decisiveness at the same checkpoints:**

| Step | Probability on the two reply tokens | Competence AUC | Success-failure gap (nats) | Standardized effect |
|---|---|---|---|---|
| 0 | 0.87 | 0.72 | 1.5 | 0.17 |
| 4 | 1.00 | 0.68 | 0.7 | 1.22 |
| 13 | 0.99 | 0.93 | 2.4 | 1.69 |
| 18 | 0.99 | 0.97 | 10.2 | 1.58 |
| end | 1.00 | 0.99 | 13.6 | 1.32 |

What the curves show:

- **The format is acquired first, with almost no effect.** By step 4, every arm, the format-only control included,
  puts 0.98 or more of its first-token probability on "You" or "Nothing". At that point the effect is 0.10 to 0.23 nats.
- **The effect appears between steps 13 and 18**, about 8 to 10% of training. It does so in every arm trained on
  outcomes. In the same interval the success-failure gap jumps (natural arm: 2.4 to 10.2 nats) and competence passes
  about 0.95. The natural arm reaches two thirds of its final effect at step 18 and its plateau by step 37. The
  format-only control, whose gap stays near the backbone's (1.4 to 2.1 nats), never shows the effect.
- **The arms separate at the same step.** The natural minus absent difference is 0.4 nats at step 13 and 4.0 nats at
  step 18.
- **The randomized arm rises, then falls.** It reaches 2.3 nats at step 37 and declines to 0.6 by the end, while its
  gap keeps growing. The other arms are flat after step 37.
- **The standardized scale rises early.** At step 4 the natural arm's standardized effect is already 1.22, at 0.23 nats.
  As in T0's correction, the standardized effect is not where the effect appears.

The pre-specified analysis attaches no causal reading to this order. Effect, competence and gap all rise under one
learning-rate schedule.

## 6. The 7B anchor (descriptive, one run)

The format-only control was also run on OLMo-2-7B at seed 1, at A2's learning rate. It trained on exactly the
sequences, step plan and initialization of A2's real-task-line seed 1; only the loss differs. It met its format rule:
its average probability of "Nothing" on held-out replies is 0.178, against a true rate of 0.197.

| Run | Goal effect (nats) | Standardized | Competence AUC |
|---|---|---|---|
| format-only control, seed 1 (W2) | −0.08 | −0.32 | 0.627 |
| untrained OLMo-2-7B (A2) | 0.03 | 0.09 | 0.772 |
| real task lines, A2 seeds 1, 2, 3 | 6.66, 6.46, 5.03 | 1.18, 1.25, 0.92 | 0.995 to 0.997 |
| randomized lines, A2 seeds 1, 2, 3 | 0.90, 1.43, 0.48 | 0.63, 0.74, 0.58 | 0.989 to 0.999 |

At no checkpoint did the 7B control's effect exceed 0.28 nats (step 4). From step 99 it was −0.07 to −0.09. One run
supports no interval; it matches the 1B result.

## 7. Exploratory results

**The arms ordered by their share of the natural effect under real lines** (nats, 95% intervals from the report):

| Arm | Share |
|---|---|
| format-only control | −0.00 (−0.02 to 0.01) |
| randomized line | 0.08 (−0.02 to 0.19) |
| absent line | 0.31 (0.23 to 0.38) |
| constant line | 0.39 (0.33 to 0.47) |
| symbolic line, tested with real lines | 0.58 (per-seed range 0.52 to 0.66; computed here from the per-run values; no interval) |
| object-free line | 0.59 (0.40 to 0.79) |
| natural line | 1 |

Arms whose training lines kept the task's wording show more of the effect under real lines than arms with no line or a
constant one. That covers the object-free line, which drops only the object, and the symbolic line, which codes the
object and target. Training with a random other episode's line leaves less than training with no line at all.

Seed-paired differences in nats (95%; four seeds):
- randomized minus absent: −1.93 (−3.16 to −0.71);
- constant minus absent: +0.42 (−0.62 to 1.47);
- object-free minus absent: +1.88 (0.23 to 3.53);
- natural minus object-free: +3.04 (1.46 to 4.63).

None of this was a pre-specified contrast. The symbolic arm's real-line share was not computed by the frozen script.

**Goal line against a mere mention.** The mention lines are the neutral line plus "There is a mug in this house.", naming
the action's object or the swapped one. In every arm with an effect, naming the object as a goal moves the prediction
more than mentioning it. Means over seeds, in nats (95%):

| Arm | Goal line | Mention | Goal minus mention |
|---|---|---|---|
| natural | 7.47 | 4.29 | 3.18 (2.63 to 3.74) |
| absent | 2.32 | 1.31 | 1.01 (0.74 to 1.29) |
| constant | 2.97 | 1.95 | 1.01 (0.73 to 1.30) |
| format-only | −0.00 | −0.01 | 0.01 (−0.02 to 0.04) |

As the design says, this compares naming as a goal with naming. It does not identify where either comes from, and a
pretrained link could itself act through mention.

**Item groups** (share of the natural effect, nats, 95%):
- *Failures whose history already names the object* (167 items, where the task line adds no new mention): the absent arm
  keeps 0.17 (0.11 to 0.23), less than its 0.31 overall. That fits a mention cue but does not show one.
- *First-step failures* (208 items, with no history): the absent arm keeps 0.52 (0.37 to 0.70) and the constant arm 0.58
  (0.11 to 1.30).

**Real successes.** The aligned-minus-swapped change on determined successes is 1.0 to 1.8 nats for the natural arm,
against 7.0 to 8.5 on failures, and −0.02 to 0.36 for the other arms. The effect is much larger on failures. Successes sit
near their ceiling, so this is not a test of failure-specificity.

**Against A2 (descriptive; different backbone and learning rate).** At 1B the randomized arm keeps 0.08 of the natural
arm's effect in nats. A2's randomized arm kept 0.15 (OLMo-2-7B). The direction is the same.

## 8. What this does and does not show

**Shows, in this setting** (OLMo-2-1B base, LoRA rank 16, A's privileged-player ALFWorld trajectories, A's items and
first-token readout):

- Learning the transcript format, the reply wording and the overall reply frequencies, without outcome information,
  produces none of the goal effect, at 1B (six seeds) and in one 7B run.
- Training on outcomes with no task line at all produces a real part of it: between about a fifth and two fifths of the
  natural arm's effect (98.3% interval 0.19 to 0.41). Whether that is above or below a quarter is not determined.
- Arbitrary codes that the model demonstrably learned carry almost none of the effect on settled failures (0.03).
- The effect appears when the model becomes decisive and competent (steps 13 to 18), well after the format (step 4).

**Does not show:**

- **That the absent-line part comes from pretraining.** The learned "already-named object succeeds" cue is an equal
  candidate, and W2 does not separate them.
- **That the remaining two thirds or so is a learned goal-outcome correlation.** The symbolic arm acquired little
  through codes. Yet real object words in a familiar line structure (symbolic and object-free arms) gave about 0.6.
  This points to an interaction between the training line's structure and pretrained word meaning. That interaction was
  not a pre-specified contrast.
- **Causes of timing.** The curves describe; one learning-rate schedule drives everything.
- **Understanding.** Competence is only a format check (section 3).
- **Generality.** One 1B backbone with one 7B run, one format, one scripted player (whose data tie goal and outcome
  almost perfectly), one environment.
- **Anything about an agent's behaviour, harm, or internal representations.**
- **Effects of item sampling.** The intervals are over training seeds for these 1,500 items, and seeds share about a
  third of their trajectories.

## 9. Deviations and records

- Erratum W2-E1, before any score: the replies per micro-batch are a median of 134, not 180. Text only.
- No deviation after any score existed. No job was retried. The smoke's time plan dropped no run. Its projections held:
  1B runs took about 0.15 GPU-h each against 0.17 projected, and the anchor 0.71 against 0.81.
- Reviews: `review_W2_*_2026-12-11.md` (six, verbatim); run record: `W2_runs.md`.
