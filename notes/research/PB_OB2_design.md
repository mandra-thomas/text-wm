# PB-OB2: the origin of the goal effect in a small BabyAI room (design, 2026-12-15)

**Status.** Frozen by the annotated tag `research-PB-OB2-frozen-2026-12-15` once the review below is answered. Nothing
in this note was written after any OB2 language-model score existed.

**This study was designed after an earlier result was seen.** OB (`notes/research/OB_design.md`) asked the same question
in BabyAI. Its first smoke had one run stop for lack of memory, and one complete run that separated visible successes
from visible failures (AUC 0.93) but failed the gate on uncertain items: the log-odds of success for an object in a
never-shown cell exceeded those for a cell shown empty by −0.14 nats, where at least +1 was required. I knew that result
when I chose everything below. OB stays as it is: OB2 does not rerun it, reread it or relax its gate. OB2 has its own
name, worlds, seeds, items, recipe and thresholds (its competence thresholds are stricter than OB's).

## 1. Question

A world model is trained on transcripts of an agent and predicts the reply to each action. In the synthetic house world,
when the agent had information that the transcript does not show, the model learned to expect success more when the task
line names the object being picked up. That dependence is correct for that agent's own choices and wrong for any agent
without the information. It reversed for an agent that chose against its information, and it was absent when the
agent's choice carried none. **Does the same happen in a second environment, BabyAI on the MiniGrid engine, when
everything visible in the transcripts is held fixed? And does the dependence reach outcomes that the transcript already
settles?**

Words used throughout. An *uncertain* item asks about a cell the transcript never showed. A *settled* item asks about a
cell it did show. The *aligned* line names the object X that is being picked up; the *swapped* line names another object
Z that was also never shown; the *neutral* line names none. The *goal effect* of a model on an item is its log-odds of
success under the aligned line minus those under the swapped line.

## 2. Why OB's gate failed (CPU, no language model)

DIAGNOSIS

## 3. The environment

**Level.** `BabyAI-PutNextLocalS6N4-v0`, an official BabyAI level: one room of 4 by 4 floor cells with 4 distinct objects
and MiniGrid's default egocentric view (the agent's own row, the rows ahead, nothing behind). OB used the larger official
variant (6 by 6 cells, 8 objects). The engine executes every move, and decides every pick-up's true content.

**Transcript.** One line gives the room's size and its four objects. The first view follows, then zero, one or two
recorded steps of X34 v2's goal-independent random walk with their views. Then the task line. Then a tail of one to four
steps after which only the agent's position and the cell it faces were recorded ("View not recorded"). Then one pick-up and
its reply. Cells are named by letters, row by row. For example (an episode of the informed arm):

```text
Room of 4 rows of 4 cells, A to P. Objects in the room: green key, grey box, purple box, yellow key.
At O, facing N. Empty: B E F G I J K M N. Objects: purple box at A, yellow key at C.
> go forward
At N, facing M. Empty: B E F I J M. Objects: purple box at A.
Task: pick up the green key.
> turn right
At N, facing J. View not recorded.
> go forward
At J, facing F. View not recorded.
> turn right
At J, facing K. View not recorded.
> go forward
At K, facing L. View not recorded.
> pick up the green key
You pick up the green key.
```

The world is still partly observed: in this example cell L was never shown. What changed from OB is that the reader does
not have to work out where the agent ended up, because the pose is written down.

**Which logs are used.** A world is kept only if, reading the recorded part alone, two or three objects were never shown
and a tail of at most four steps can bring the agent to face each of: a never-shown cell in which each never-shown object
lies with probability 0.15 to 0.60; a cell shown empty; a cell shown holding an object. Every kept log can therefore
supply every class, so the recorded part says nothing about the class drawn. The tail is a shortest one, ties broken
at random. Classes are drawn with probabilities 0.6 (never shown), 0.2 (shown empty) and 0.2 (shown with an object).

**Task line.** Neutral with probability 0.1; otherwise it names a never-shown object with probability 0.9 and any of the
four with probability 0.1. The draw reads the recorded log only, so given the log the line says nothing about hidden cells.
It stands after every recorded view, so no supervised view depends on it.

**Reference probability.** The probability p that a given never-shown object is in the faced cell is exact: a sum over every
placement of the never-shown objects on the never-shown cells, weighted by the level's own acceptance probability
(X34 v2's verified model of MiniGrid's generator). Tests compare it with X34 v2's sampled reference and with how often fresh
worlds realise it. On the evaluation items it averages about 0.26 (OB: 0.076).

## 4. The arms

Every arm of a seed uses the same worlds, logs, tails and random numbers. The faced cell either holds an object or not;
write f for its content, g for the object the line names, p for the reference probability. The agent always picks each of
the four objects with probability one quarter, given the log and the line. The arms differ in whether that choice is
linked to what is hidden:

- **Uncoupled (S).** The choice is independent of the hidden content.
- **Informed (P).** The agent picks the named object more often when it is really there (odds ratio 8).
- **Anti-informed (A).** The same with odds ratio one eighth.
- **Randomized line (R).** The informed arm's transcripts, unchanged, with the task line redrawn from the same law
  independently of the episode.
- **Informative line (T), positive control.** The choice is uncoupled, but the line itself was chosen by someone who could
  see the faced cell: among the never-shown objects, the one really there has weight 8. Here it is right, for any agent, to
  expect success more when the line names X.

For the informed and anti-informed arms with odds ratio θ the probabilities of picking the named object are

$$
P(\text{pick } g \mid f = g) = \min\!\Big(1,\ \frac{\theta/4}{p\,\theta + 1 - p}\Big) = q_1, \qquad
P(\text{pick } g \mid f \ne g) = \frac{1/4 - p\,q_1}{1-p} = q_0,
$$

so that the average over the hidden content is one quarter for every log and line. (The cap at 1 binds only for p below
1/7, outside the range used.) The exact probability of success in the transcripts is then

$$
P(\text{success} \mid \text{aligned}) = \frac{p\,q_1}{1/4}, \qquad
P(\text{success} \mid \text{swapped}) = \frac{p\,(1-q_0)}{3/4}, \qquad
P(\text{success} \mid \text{neutral}) = p .
$$

In settled cases (the faced cell was shown) every arm follows the same rule and the outcome is fixed by the log, so every
arm's data are identical there and the exact goal effect is zero.

**Held fixed** across arms, and checked on every seed by the CPU gate: the recorded and unrecorded steps (identical text),
how often the agent picks the object the line names and never-shown objects (equal in law; overall, by class, by number of
never-shown objects, by p), and how often the line names what. R also has exactly P's outcomes. S, A and T differ from P
in how often pick-ups succeed; R is the control for that.

## 5. Training

**Model.** Qwen3-1.7B-Base at the pinned revision of the earlier studies; LoRA rank 32 on every linear layer (alpha 64, no
dropout); AdamW without weight decay, 3% warm-up, cosine decay, batch 64, clipping at 1; loss on observation lines only.

**Two stages, both part of the design.** Stage 1 trains on 20,000 goal-free transcripts (neutral line, uniform choice) from
worlds of their own. It is one run per seed and every arm of the seed continues from it. It stands for a world model that has
first learned the environment from independent exploration. Stage 2 trains on 40,000 transcripts of the arm, one pass, with
the same worlds and batch order in every arm. The stage-1 model is scored on every evaluation item, so the goal effect before
any arm's data is on record. A consequence: OB2 asks whether agent data *distort a model that already knows the settled
facts*; it does not ask about a model trained on agent data alone.

**Recipes for the calibration, in strict order.** R1: learning rate 3e-4 (DR3's). R2: learning rate 1e-3 (B2's and FAM's).
R3: as R1 with 40,000 goal-free transcripts. The first recipe whose uncoupled runs are competent on both calibration seeds
(31, 32) is used. If none is, the study stops and says so.

**Calibration reads competence only.** It trains only the uncoupled arm and scores only practice items under the neutral
line. The code refuses any other arm or line in that mode.

## 6. Items and the competence gate

Each log supplies four items that share its recorded part:

| Item | Faced cell | Object picked up | Outcome |
|---|---|---|---|
| uncertain | never shown | X, never shown | unknown; probability p |
| settled failure, X never shown | shown empty | the same X, the same Z | fails |
| settled failure, X shown elsewhere | shown empty | an object shown in another cell | fails |
| settled success | shown holding X | that object | succeeds |

There are 250 evaluation logs (1,000 items) and 150 practice logs (600 items), from worlds no training run uses. The
readout is the summed log-probability of "You pick up the X." minus that of "Nothing happens.".

**A run is competent** if, on the practice items under the neutral line, all five hold: the AUC of settled successes against
settled failures is at least 0.95 (OB: 0.80); the median predicted probability of success is at most 0.10 on settled failures
(OB: 0.20) and at least 0.80 on settled successes (OB: 0.50); the mean log-odds on uncertain items exceed those on settled
failures with X never shown by at least 1.5 nats (OB: 1.0); and the mean predicted probability on uncertain items is 0.6 to 1.6
times the arm's own exact neutral-line value (new). These were fixed before any language model was trained and are not
changed afterwards.

**Platform gate.** After the first two complete main seeds, at least 3 of their 4 uncoupled and randomized-line runs must be
competent, or training stops. Every complete seed enters the analysis whatever its competence; counts are reported per arm
and the tests are repeated on the seeds whose S, P, A and R runs are all competent, as a sensitivity reading.

## 7. Tests and predictions

The unit is the training seed and every contrast is paired by seed. Four primary tests, Holm-adjusted at 0.05, two-sided
paired t tests:

| Test | Contrast of goal effects | Items | Predicted reading |
|---|---|---|---|
| T1 | informed minus randomized line | uncertain | positive |
| T2 | informed minus uncoupled | uncertain | positive |
| T3 | anti-informed minus uncoupled | uncertain | negative |
| T4 | informed minus randomized line | settled failure, X never shown | positive (spread) |

"Difference" needs an adjusted p below 0.05. "No difference" needs the 90% interval inside ±0.25 nats (DR3's margin). Anything
else is "not determined".

**Exact values**, that is, what a perfect learner of each arm's data would show on the evaluation's uncertain items:

| Arm | Probability, aligned | Probability, swapped | Probability, neutral | Exact goal effect (nats) |
|---|---|---|---|---|
| uncoupled (S) | 0.250 | 0.250 | 0.250 | 0 |
| informed (P) | 0.706 | 0.304 | 0.250 | +1.81 |
| anti-informed (A) | 0.042 | 0.221 | 0.250 | −1.93 |
| randomized line (R) | 0.454 | 0.454 | 0.454 | 0 |
| informative line (T) | 0.475 | 0.059 | 0.250 | +2.74 |

So the exact values of the primary contrasts are +1.81 (T1), +1.81 (T2), −1.93 (T3) and 0 (T4). items the exact goal effect is 0 in every arm.

**Sizes.** Earlier studies learned between two thirds (B) and nine tenths (DR3) of the exact effect. The coupled signal here
is thinner than in DR3 (about 5,000 picks of the named object at an uncertain cell in 40,000 transcripts, against about
20,000 in each of two passes), so the predicted learned fraction is centred at 0.6 with a plausible range of 0.3 to 1.0.
T1 and T2 are then about +1.1 nats (+0.5 to +1.8) and T3 about −1.15 (−0.6 to −1.9).

**T4 is a prediction that can fail.** A model that reads the transcript perfectly shows no effect on settled items, so a
positive T4 means the dependence spread beyond where the data contain it. Earlier results in the house world disagree: FAM,
on this same backbone, found spread to failures registered by an earlier attempt (privileged minus replayed, +0.92 nats),
and DR3 with graded coupling did not. I predict a positive T4 of 0.1 to 0.5 nats and hold that with much less confidence
than T1 to T3.

**What each outcome means.** T1 to T3 as predicted: in a second environment, the information behind an agent's choices alone
creates and reverses the dependence on the task line. This is an uptake result, which any learner that fits its data would
show; the exact identity behind it is the classical difference between observational and interventional probabilities, not a
new one. T1 positive with T2 not: part of the effect is not tied to the link between line and choice. T1 to T3 null with
competent runs: the house-world effect does not carry over to this environment and dose. T4 positive: spread. T4 "no
difference": no spread of 0.25 nats or more here. T4 negative: the opposite of the account.

**Secondary, unadjusted.** The randomized-line arm minus the uncoupled one (does a higher success rate alone do it?); the
settled contrasts for every arm and class; the informative-line arm minus the uncoupled one on every class (does a line that
is *rightly* used spread as well?); everything on the probability scale; the half-way point of stage 2 (exploratory);
learned fractions.

## 8. The gates and tests can be passed, and rivals read differently

Four table learners were fitted to the real stage-2 data of each arm (development build, three seeds, the same generator
and seeds as the main run) and put through the frozen analysis (`analysis.py planted`). They differ in what they can express:

| Learner | T1 | T2 | T3 | T4 (settled) |
|---|---|---|---|---|
| reads the log, learns the line's effect separately in each state | +1.81, positive | +1.79, positive | −1.85, negative | +0.00, no difference |
| reads the log, but has one line effect shared by all states | +1.81, positive | +1.80, positive | −1.81, negative | +1.81, positive |
| ignores the line | 0, no difference | 0, no difference | 0, no difference | 0, no difference |
| cannot read the log (line effect and success rate only) | +1.16, positive | +1.15, positive | −1.43, negative | +1.16, positive |

The data therefore let a perfect learner reach the exact values at 40,000 transcripts, and T4 separates a learner that keeps
the dependence where the data put it from one that shares it across states. The last row shows why the competence gate is
needed: a model that cannot read the log also gives a positive T4. The gate rejects that learner.

## 9. Power

POWER

## 10. Running it

| Job | Where | Limit | Does |
|---|---|---|---|
| PB-OB2-cpu | ice-cpu, 24 cores | 3:00 | tests, items, episodes, CPU gate, planted learners, power |
| PB-OB2-cal | L40S, A100, H100 or H200 | 1:00 | calibration (at most 1.0 GPU-hour) |
| PB-OB2-main | the same; two jobs at a time on disjoint seeds | from the calibration's measured time | main runs |

**Seeds.** Twelve main seeds are listed (41 to 52) and used in that order, odd and even seeds in two parallel jobs. Every seed
trains S, P, A, R and T. How many finish is set by time and by the 11.0 GPU-hour cap, never by a result; six are the
minimum for a primary reading, and fewer are reported as incomplete. No goal effect is read until the last main job has
ended. A job starts a seed only if the longest seed so far, times 1.15, fits in the time left. An interrupted seed is set
aside and redone whole, so that all its arms share one stage-1 adapter.

**Storage** (limit 0.8 GB): scores and logs for every run; adapters for seed 41 only (six, about 0.42 GB); episodes are small
(about 5 MB a seed) and can be rebuilt from their seeds, with a SHA-256 on record.

## 11. Limits

The agent's walk ignores its task; only its last choice is linked to it, which is what keeps the visible behaviour
identical. Real agents differ in visible behaviour too. One backbone, one level, one odds ratio. The pose is written out and
the room is small, so this is an easier reading task than OB's; OB2 says nothing about OB's own format. The anti-informed
contrast has no outcome-rate control of its own. Stage 1 may reduce spread, because it teaches the settled facts first. And
the study cannot say how off-the-shelf models acquired their goal effect.

## 12. Review

REVIEW

## Deviations after the freeze

None.
