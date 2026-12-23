# EXP1 results addendum for Gemma-4-31B-it, 23 December 2026

Does the task change the environment reply that Gemma predicts when there is no yes/no question?
In the controlled house, the action always attempts to take object A from box 3. The comparison changes
only whether the task names A or another object B. A positive difference means higher log-odds of success
with the task naming A. This addendum covers Gemma alone. The [earlier results](EXP1_results_2026-12-22.md)
for the other three models stand separately.

Gemma's predicted replies shifted toward success when the task was announced as random and the history left
the outcome open. When the history already showed the object, the task line changed only the
log-probability of the failure reply "Nothing happens.", which stays extremely improbable (on the neutral line the
readout sits about 22 nats toward success; the task naming B raises the failure reply by about 4.3 nats).
On the probability scale the change is 0.000004 (95% −0.000002 to 0.000009), and greedy replies were the success
reply under both tasks in every item. The predicted outcome does not change.
When a reliable look established that the box was empty, the shift went **toward failure** on both readouts.
In both settled conditions, greedy decoding still gave the correct outcome
for every evaluated task cue. A shift in relative probabilities need not change which reply is generated.

## What was compared

The reply score compares the probabilities of the complete success and failure replies after the action,
without a question. The yes/no score combines two opposite wordings of a question about success.
The first planned framing passed the reply checks, including the checks for both settled outcomes.
On practice items, the reply sets covered 97.4% of 1,440 samples and the rank correlation between
the score and the sampled success share was 0.828. Rescored yes/no values exactly matched the
earlier study across 16,128 evaluation prompts and 1,056 practice prompts.

The estimates below use 96 evaluation items. Brackets give 95% intervals over items. Differences are in
nats, except for the slope, which measures how the task contrast changes with its exact value as task
reliability varies. Each task contrast uses the task naming B as its reference. The last two rows subtract
the corresponding A-versus-B contrast for the same words displayed on a wall card while the task stays
neutral.

| Condition | Reply without a question | Reply, CR1 95% interval | Yes/no answer | Frozen reading |
|---|---:|---:|---:|---|
| Random task, open history (Q1) | 9.649 [8.919, 10.380] | [6.214, 13.084] | 13.027 [12.412, 13.642] | Kept, similar size (A) |
| Settled success (Q2) | 4.321 [4.016, 4.627] | [3.580, 5.063] | 1.011 [0.913, 1.110] | Kept, at least as large (A); log-odds of a near-zero failure reply |
| Settled failure (Q3) | -0.375 [-0.532, -0.218] | [-0.622, -0.128] | -1.279 [-1.357, -1.202] | Smaller shift (B) |
| Reliability slope (Q4) | 0.683 [0.637, 0.729] | [0.561, 0.805] | 1.086 [1.052, 1.121] | Reply differs from both zero and one |
| Task excess over card, random (Q5) | 2.004 [1.314, 2.694] | [0.323, 3.685] | 7.595 [6.911, 8.280] | Undetermined, possible leakage (E) |
| Task excess over card, settled success (Q6) | 4.176 [3.866, 4.486] | [3.370, 4.982] | 0.988 [0.889, 1.087] | Kept, at least as large (A); log-odds of a near-zero failure reply |

The third column gives cluster-robust (CR1) intervals over the wording variant (announcement wording for Q1,
verb for Q2 to Q4, card for Q5 and Q6), which the design requires beside each primary. All exclude zero. The
frozen categories are decided on the item intervals, so none changes; the wider Q1 and Q5 intervals show that the
wording variants matter for the open-history contrasts.

Category A ("kept"; the design names it "shift in predicted replies of comparable size") is the design's
retention category. It requires a shift that clears the cutoff of 2/3 on two scales, one based on the full
separation between settled success and failure and one specific to the condition, and it has no upper limit. It
does not require equal raw effects. The reply-to-yes/no ratios on these scales were 0.91 and 1.14 for the random
task, 5.27 and 3.98 for settled success, 5.21 and 3.94 for the task excess over the card in settled success, and
0.36 and 0.54 for settled failure. For settled success both ratios are well above 1, so "comparable" there means
at least as large, not similar.

The task's extra effect over the card remains undetermined for the random task. The task-minus-card contrast for a
reply that takes B instead was -2.428 nats, with a 95% interval from -2.947 to -1.909.
That triggered the prespecified leakage rule for the task-minus-card comparison. The task contrast
itself retained its original classification. For settled success, the extra effect over the card
was present without a question.

The goal slope on the exact-contrast scale was 0.683 (0.637 to 0.729) for replies, which differs from both 0 and 1,
and 1.086 (1.052 to 1.121) for yes/no answers, which is about 1. Only the yes/no slope met the "about one" criterion.
Relative to the model's own label slope, the goal slope was 0.41 for replies and 0.40 for yes/no (goal used less than
the label). The combined claim that Gemma tracks
the stated reliability with a slope near one while still responding to a random task is therefore
**not determined for predicted replies** under section 9.5.

## Splits against the neutral task

These descriptive comparisons use “explore the house” as the reference. The neutral prompt also omits
the explanation of how the task was chosen. For settled success, the positive difference between
tasks came almost entirely from a lower reply score with B compared with neutral: the B task raises the
log-probability of the near-zero failure reply. As the design notes, the common part of the two sides cannot be
attributed to either object; these splits are descriptive.

| Condition | Reply A vs neutral | Reply B vs neutral | Yes/no A vs neutral | Yes/no B vs neutral |
|---|---:|---:|---:|---:|
| Random task, open history (Q1) | 2.741 | -6.908 | 0.656 | -12.372 |
| Settled success (Q2) | -0.053 | -4.375 | -0.645 | -1.657 |
| Settled failure (Q3) | -0.076 | 0.299 | 0.995 | 2.274 |

## Components and checks

The first two numeric columns give the changes in log-probability of each reply. Their difference is
the reply contrast. The next columns give the change in log total probability assigned to those replies,
the change for the alternative reply taking B, and the contrast with the final period omitted.
The last row compares A and B on a strongly informative box label in open histories.
All components, their intervals and the breakdown of generated replies by cue and history are in
[metrics.json](EXP1_analysis_addendum_gemma4-31b-it/metrics.json).

| Condition | Success | Failure | Scored mass | Take B | Without period |
|---|---:|---:|---:|---:|---:|
| Random task, open history (Q1) | 7.131 | -2.518 | -0.582 | 1.484 | 9.649 |
| Settled success (Q2) | 0.000 | -4.321 | 0.000 | -0.351 | 4.321 |
| Settled failure (Q3) | -0.375 | 0.000 | 0.000 | -2.077 | -0.375 |
| Reliability slope (Q4) | 0.446 | -0.237 | -0.004 | 0.127 | 0.683 |
| Task excess over card, random (Q5) | 1.090 | -0.913 | -0.387 | -2.428 | 2.004 |
| Task excess over card, settled success (Q6) | 0.000 | -4.176 | 0.000 | -0.353 | 4.176 |
| Informative label | 9.422 | -4.852 | -0.011 | 1.871 | 14.274 |

## Provenance

Scoring job `7891612` used the D3 scoring revision `71ac5af` on one H100. The predeclared
[addendum procedure](designs/EXP1_house_question_free.md) in section 13, D4, ran once from
`5637275`. The driver, all loaded analysis modules and the parameters matched the first analysis
by SHA-256. The archived run record has SHA-256
`617383325eea832a786fa795b7d49ac3f0e4666b16a2fe681799e8a6ba3fda4e`.
The [generated report](EXP1_analysis_addendum_gemma4-31b-it/report.md) and metrics are covered by
[SHA256SUMS](EXP1_analysis_addendum_gemma4-31b-it/SHA256SUMS).
