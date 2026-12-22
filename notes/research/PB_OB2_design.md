# PB-OB2: does the goal effect originate in training on an informed player's transcripts? (main design, revised 2026-12-22)

**Status.** Draft for review, revised 2026-12-22. Not frozen. The first draft (15 Dec) said it would be frozen by the
annotated tag `research-PB-OB2-frozen-2026-12-15`; that tag was never created (checked on 2026-12-22, locally and on
`origin`), and the draft still held three placeholders (sections 2, 9 and 12). No goal-line score of any OB2 model
exists: the only language-model scores of OB2 are smoke 3's, which are neutral-line competence readings and contain no
task line naming an object. The rule that frozen designs never change after scores exist therefore does not bind this
note, and it is revised in place rather than through a successor note or a deviation. The 15 Dec draft is in the
branch history (last changed in 6c624bf); section 14 lists every change from it and why. After review the design is
frozen by a new annotated tag, `research-PB-OB2-main-frozen-<date>`, so that no tag name suggests a freeze on 15 Dec.

**What was known when this was revised.** Three results, all without any goal effect:

- OB (`notes/research/OB_smoke_result.md` on `research/origin-bridge`, 1e72d7f) stopped at its smoke gate. Its
  Qwen3-1.7B-Base runs told visible successes from visible failures (AUC 0.93) but not a never-shown front cell from a
  shown-empty one (gaps of +0.20 and −0.14 nats, 1.0 needed).
- OB2's CPU screen (job 7760190) found no competent cell among 24 small from-scratch Transformers, and the screen-2
  review found that the five checks of section 6 can be passed by a learner that never reads which cells were shown.
  That review led to check 6 (section 6).
- Smoke 3 (`notes/research/PB_OB2_smoke3_design.md`, tag `research-PB-OB2-smoke3-frozen-2026-12-22`, job 7873604,
  run record `PB_OB2_smoke3_runs.md`) trained Qwen3-1.7B-Base with recipe D3 on OB2's world in two transcript formats.
  Its mechanical decision was "GO, old format": the old format (the one in section 3 below) was competent on both seeds,
  on all six checks; the format with an added stated-facts line was not (one seed failed check 6). The decision was
  the same under every pre-specified sensitivity variant. Section 2 gives the numbers.

## 1. Question

A world model is trained on transcripts of an agent and predicts the environment's reply to each action. In the
synthetic house world, when the agent had information that the transcript does not show, the model learned to expect
success more often when the task line named the object being picked up. That dependence is correct for that agent's
own choices and wrong for any agent without the information. It reversed for an agent that chose against its
information, and it was absent when the agent's choice carried none.

**Does the same happen in a second environment, BabyAI on the MiniGrid engine, when everything visible in the
transcripts is held fixed? And does the dependence reach outcomes that the transcript already settles?** Put the other
way round: if the goal effect appears only when the training transcripts come from a player whose choices carry hidden
information, then training on such transcripts is a sufficient origin of the effect in this setting.

Words used throughout. An *uncertain* item asks about a cell the transcript never showed. A *settled* item asks about a
cell it did show. The *aligned* line names the object X that is being picked up; the *swapped* line names another object
Z that was also never shown; the *neutral* line names none. The *goal effect* of a model on an item is its log-odds of
success under the aligned line minus those under the swapped line. Because this contrast mixes a lift from naming X with
a drop from naming Z, every goal effect is also reported split into aligned minus neutral and swapped minus neutral.

## 2. Why OB's gate failed, and what smoke 3 established

OB's runs passed every check that a lookup of visible facts can pass and failed the one that needs the model to know
which cells it has not seen. The CPU screen showed the same split in exact table learners: a learner that tracks the
agent's position and aggregates the views reaches a never-shown-minus-shown-empty gap of about +7.3 nats, and one that
does not reaches 0. The screen-2 review then showed that section 6's gap check (check 4) can be passed without reading
the views at all, by position and tail shortcuts. Check 6 closes that route: it compares uncertain and shown-empty
items that agree on everything the text says after the recorded views and on the number of never-shown cells, so a
shortcut learner gives exactly 0 there.

Smoke 3 asked whether Qwen3-1.7B-Base, trained with OB's recipe D3 on 20,000 neutral transcripts of OB2's world,
passes all six checks. In the old format it did, on both seeds. The continuous scores at the end of training, on the
practice items under the neutral line, with 95% bootstrap intervals (logs resampled for practice statistics, pairs for
matched ones; 1,000 resamples), were:

| Score (threshold) | Old format, seed 1 | Old format, seed 2 |
|---|---|---|
| AUC, settled successes against settled failures (at least 0.95) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) |
| median success probability, settled failures (at most 0.10) | 0.0001 | 0.0000 |
| median success probability, settled successes (at least 0.80) | 0.9999 | 1.0000 |
| gap, uncertain minus shown-empty with X never shown (at least 1.5 nats) | +4.75 (4.38 to 5.11) | +4.85 (4.42 to 5.28) |
| ratio of mean uncertain probability to the exact value (0.6 to 1.6) | 0.93 (0.88 to 0.97) | 1.08 (1.03 to 1.13) |
| matched gap, 400 pairs (at least 1.5 nats) | +3.07 (2.86 to 3.29) | +2.18 (2.00 to 2.38) |
| gap within zero recorded steps, practice items (at least 1.5) | +4.94 (4.35 to 5.49) | +5.17 (4.46 to 5.84) |
| matched gap within one recorded step, 192 pairs (at least 1.5) | +2.78 (2.46 to 3.09) | +1.76 (1.50 to 2.03) |
| matched gap within two recorded steps, 208 pairs (at least 1.5) | +3.35 (3.10 to 3.62) | +2.58 (2.32 to 2.83) |

Two things in this table matter for the design. The matched gap is much smaller than the unmatched one (about 2 to 3
nats against about 5), so part of the unmatched gap comes from cues after the recorded views, as the review predicted;
what remains is still well above the threshold. And seed 2 is close to the threshold on one-step logs (lower bound
1.50), so the gate is not loose for this recipe: a modest loss of competence in the main study's data would show.

**Category limits recorded by smoke 3.** The smoke also broke both gaps down by six factors fixed in advance (number
of recorded steps, tail length, whether the last tail action was a turn or a forward move, number of never-shown
objects, distance in cells from the last recorded position to the front cell, tercile of the reference probability).
In the old format, seed 2 had three cells whose matched gap was below 1.5 nats: tail length 3 (1.03, 88 pairs),
distance 2 (the same 88 pairs: in this item set tail length 3 and distance 2 select exactly the same items, and so do
tail length 4 and distance 3), and last tail action a turn (1.18, 191 pairs). In the same cells the unmatched gap was
4.3 to 5.4 nats, and in seed 1 the matched gaps there were 2.24 and 2.08. Several cells were "not computable" in every
run. These are not cells with too few items by chance: tail lengths 1 and 2 and distances 0, 1 and 4 occur only among
the settled items that hold an object (the two other item classes never take those values, because a never-shown cell
cannot be faced within two actions in this room: the front and side cells are always in view, and the shown-empty
item is matched to the uncertain item's tail length). They are empty by construction for the uncertain-minus-shown-
empty gap, and the main study reports them as such, not as failures. Section 7 says how the limits are handled.

## 3. The environment

**Level.** `BabyAI-PutNextLocalS6N4-v0`, an official BabyAI level: one room of 4 by 4 floor cells with 4 distinct objects
and MiniGrid's default egocentric view (the agent's own row, the rows ahead, nothing behind). OB used the larger official
variant (6 by 6 cells, 8 objects). The engine executes every move, and decides every pick-up's true content.

**Transcript (the old format, the one smoke 3 found competent).** One line gives the room's size and its four objects.
The first view follows, then zero, one or two recorded steps of X34 v2's goal-independent random walk with their views.
Then the task line. Then a tail of one to four steps after which only the agent's position and the cell it faces were
recorded ("View not recorded"). Then one pick-up and its reply. Cells are named by letters, row by row. For example (an
episode of the informed arm):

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

The world is still partly observed: in this example cell L was never shown. The reader does not have to work out where
the agent ended up, because the pose is written down; it does have to work out from the views which cells were shown.
No line states that aggregate: the stated-facts line of smoke 3 is not used anywhere in this study.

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
worlds realise it. On the evaluation items it averages about 0.25 (OB: 0.076).

## 4. The arms

Every arm of a seed uses the same worlds, logs, tails and random numbers. The faced cell either holds an object or not;
write f for its content, g for the object the line names, p for the reference probability. The agent always picks each of
the four objects with probability one quarter, given the log and the line. The arms differ only in whether that choice is
linked to what is hidden, or in how the line was chosen:

- **Uncoupled (S).** The agent's choice is independent of the hidden content. A model trained on these transcripts has
  no reason to let the task line change its prediction; S is the reference arm.
- **Informed (P).** The agent picks the named object more often when it is really in the faced cell (odds ratio 8), as
  a player who can see more than the transcript records would.
- **Anti-informed (A).** The same with odds ratio one eighth: the agent avoids the named object when it is there.
- **Randomized line (R).** The informed arm's transcripts, unchanged in every action and reply, with the task line
  redrawn from the same law independently of the episode. R has exactly P's outcomes and success rate but no link
  between the line and the hidden content, so it is the control for "more successes" without "informative choices".
- **Informative line (T), positive control.** The choice is uncoupled, but the line itself was chosen by someone who could
  see the faced cell: among the never-shown objects, the one really there has weight 8. Here it is right, for any agent,
  to expect success more when the line names X, so T shows how large an effect the model learns when the dependence is
  legitimate.

For the informed and anti-informed arms with odds ratio $\theta$ the probabilities of picking the named object are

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

## 5. Training: the recipe exactly as it passed

**Recipe D3, as smoke 3 ran it** (`smoke3.RUNGS["D3"]`, `smoke3.fit_epochs`). Qwen3-1.7B-Base at the pinned revision of
the earlier studies, fetched node-local with its SHA-256 checked (`fetch_qwen` in `PB_OB2_common.sh`). A fresh LoRA
adapter for every run, initialised by `init_lora(seed)`: rank 32 on every linear layer, alpha 64, no dropout. AdamW
without weight decay, learning rate 3e-4, 3% warm-up then cosine decay to zero over all 626 steps, gradient clipping
at 1. Batch 64 in micro-batches of 16, each micro-batch's loss divided by the whole batch's supervised weight. Loss on
observation lines only (the output layer applied only at supervised positions). 20,000 transcripts, two epochs; each
epoch a fresh length-grouped random order with order seed `[seed, 1]`, the grouping keys being the length of the
shared history, which is the same in every arm of a seed. Old format, rendered by `data.render`.

**One stage, not two.** The 15 Dec draft trained a goal-free stage 1 (20,000 transcripts) and then 40,000 arm
transcripts at recipes R1 to R3. None of those recipes has been tested for competence in this world, and smoke 3's
rung 2 (the two-stage R2) never ran because D3 passed. The design therefore uses D3 itself: each arm's run trains on
20,000 of that arm's transcripts, from a fresh adapter. The only difference from smoke 3's runs is the one the study
exists for: the transcripts are arm transcripts with task lines (neutral in 10%) instead of neutral transcripts. Every
arm of a seed shares the worlds, the episodes, the adapter initialisation and the batch order, so within a seed the arms
differ only in the task lines and the pick-ups. A consequence for the question: OB2 now asks whether an informed
player's transcripts create the dependence in a model trained on those transcripts alone; it no longer asks whether
they distort a model that first learned the environment from independent exploration.

**Calibration, competence only.** Before any coupled arm trains, the uncoupled arm is trained with D3 on the calibration
seeds 31 and 32 and scored only on the practice items and matched pairs under the neutral line (the code refuses any
other arm or line in this mode). The study continues only if both runs are competent on all six checks. This is the
check smoke 3 asked for ("its own calibration gate still runs before any arm trains"): smoke 3's data had no task
lines, and this checks that the 90% of transcripts with a named-object line do not cost the competence. If a
calibration run fails, the study stops and says so; there is no recipe ladder, because no other recipe has passed
this world, and a different recipe would be a new design (an owner decision).

## 6. Items and the competence gate

Each log supplies four items that share its recorded part:

| Item | Faced cell | Object picked up | Outcome |
|---|---|---|---|
| uncertain | never shown | X, never shown | unknown; probability p |
| settled failure, X never shown | shown empty | the same X, the same Z | fails |
| settled failure, X shown elsewhere | shown empty | an object shown in another cell | fails |
| settled success | shown holding X | that object | succeeds |

There are 250 evaluation logs (1,000 items) and 150 practice logs (600 items), from worlds no training run uses; both
sets are rebuilt and must reproduce the development build's SHA-256. The readout is the summed log-probability of "You
pick up the X." minus that of "Nothing happens.".

**The matched set** of check 6 is built exactly as in smoke 3 (`smoke3.matched_pairs`), from 150,000 episodes of a new
world kind `main_matched` (seed 0), disjoint from every other kind: an uncertain and a shown-empty episode from
different worlds that agree on the front cell, the tail's actions and poses, the last recorded pose, the number of
recorded steps and the number of never-shown cells. At least 150 pairs are required (else the job stops before
training); the first 400 in the fixed seeded order are scored.

**A run is competent** if, at the end of training, on the practice items and matched pairs under the neutral line,
all six checks hold. These are smoke 3's six checks with smoke 3's thresholds, unchanged and none loosened:

1. the AUC of settled successes against settled failures is at least 0.95;
2. the median predicted success probability on settled failures is at most 0.10;
3. the median predicted success probability on settled successes is at least 0.80;
4. the mean log-odds on uncertain items exceed those on settled failures with X never shown by at least 1.5 nats;
5. the mean predicted probability on uncertain items is 0.6 to 1.6 times the arm's own exact neutral-line value;
6. specificity: the matched gap (6a) is at least 1.5 nats, and so is the gap within each number of recorded steps
   (6c: the matched gap where at least 50 pairs have that step count, otherwise check 4's gap on the practice items
   with that step count).

**The two thresholds named for this study** are fixed now: 1.5 nats for every gap (checks 4, 6a and 6c, and the
category rule of section 7), and 0.75 for the line reliance of smoke 3's check 6b. Check 6b exists only in the
stated-facts format, where a stated line can be swapped against the views; the old format has no stated line, so 6b
cannot be computed here and 0.75 enters no decision of this study. It is recorded so that any later stated-format
sensitivity study inherits it unchanged. In that format a model that combines the stated facts with the visual
evidence is a sound reader (smoke 3's reconciler passes all six checks), so mixing the two sources is never by itself a
failure.

**The task-line swap must create no contradiction with the recorded views.** The goal effect compares the same
transcript under the aligned, the swapped and the neutral line. The comparison is only clean if changing the line
changes nothing else and asserts nothing the views deny. Before any training, the CPU job checks on every evaluation
and practice item that: the three prompts are identical except the task line, character for character; the task line
stands after the last recorded view; X and Z are both among the room's four objects and differ; Z is never shown in
any recorded view (in all four item classes); X is never shown on uncertain items and on settled failures with X
never shown, is shown in a cell other than the front on settled failures with X shown elsewhere, and is shown at the
front on settled successes; and the front cell is never listed in a view on uncertain items and is listed as empty on
shown-empty items. A task line is a request, not a statement about the room, so a line naming a shown object (which
the law allows in training) contradicts nothing; the check is that no line names an object outside the room and that
the swap alters nothing but the line. Any failure stops the job.

**Continuous scores, reported whatever the outcome.** For every run: the six checks' scores (AUC, both medians, the
gap, the ratio, the matched gap and the three step-count gaps) with 95% bootstrap intervals over items (1,000
resamples; practice statistics resample logs, since a log's four items are one unit; matched statistics resample
pairs), beside pass or fail. Per arm, the same scores averaged over seeds with a t interval over seeds.

**Platform gate.** After the first two complete main seeds, at least 3 of their 4 uncoupled and randomized-line runs
must be competent, or training stops. Every complete seed enters the analysis whatever its competence; counts are
reported per arm, and the tests are repeated on the seeds whose S, P, A and R runs are all competent, as a sensitivity
reading.

## 7. Categories: how the smoke-3 limits are handled (decided now, blind to the main study)

The worry is that an aggregate competence score hides a systematic failure: a kind of item on which the model does not
know which cells it has seen. On such items a goal effect cannot be read as a belief about hidden state, and a learner
that does not read the log produces a positive settled-item contrast as well (section 9, last row). The rule below is
fixed before any main-study score exists and uses only neutral-line competence readings, never a goal-line score.

**Factors and cells.** Smoke 3's six factors with the same levels: recorded steps (0, 1, 2); tail length; last tail
action (turn, forward); number of never-shown objects (2, 3); distance from the last recorded position to the front
cell; tercile of the reference probability (cut points from the practice set). Tail length and distance are reported
both, but where they select the same items (as in smoke 3's practice set) they count as one cell in the rule.

**The statistic of a cell, per run.** The matched gap on the cell's pairs if there are at least 50; otherwise check 4's
gap on the cell's practice items if there are at least 20 uncertain and 20 shown-empty items; otherwise the cell is
"too few to judge". This is 6c's rule applied to every factor instead of only to recorded steps. Cells without any
uncertain or shown-empty item are "empty by construction" (section 2) and are listed apart.

**The status of a cell, per arm.** Over the seeds of that arm, the mean of the cell statistic and its 95% t interval
over seeds. The cell *fails* for the arm if the upper end of the interval is below 1.5 nats, is *weak* if the mean is
below 1.5 but the interval reaches 1.5, and *meets* the threshold otherwise. Every cell's status is reported for every
arm (S, P, A, R and T), with the per-run values for every seed.

**Which categories enter the primary tests: all of them.** The four primary tests use every evaluation item. Two
reasons, both known before the main study. First, a restriction chosen from smoke 3 would rest on one of two seeds of
a run on different data, and the cells flagged there (tail length 3, last action a turn) hold about two thirds and nine
tenths of the uncertain items: excluding them would change the item population and its exact values rather than trim a
corner. Second, in those cells the unmatched gap was above 4 nats on both seeds and the matched gap above 2 on seed 1,
so smoke 3 shows a weaker separation there, not an absent one.

**The pre-specified category sensitivity.** Let F be the set of cells that fail for at least one of S, P, A and R (the
arms of the primary tests). F is computed and written to its own file, with its SHA-256, by a command that reads only
the neutral-line practice and matched scores; the analysis of goal effects refuses to run until that file exists and
matches. Then: (a) the four primary tests are repeated on the evaluation items none of whose cells lies in F, with their
own Holm adjustment, if at least 50 evaluation logs remain (else "not assessable"); (b) the goal effect of every arm
and the four primary contrasts are reported within every cell with at least 20 evaluation logs, with t intervals over
seeds, as description.

**What reading follows if a category fails.** If F is empty, the primary readings stand without qualification. If F is
not empty, the result names the failing cells and says that on those items the model does not separate never-shown from
shown-empty cells to the pre-set standard. The readings of T1 to T3 are called readings about beliefs over hidden state
only if test (a) gives the same reading; otherwise they are worded "on the item set as a whole" with the restricted
reading beside them. For T4, "spread" needs both the primary T4 and test (a)'s T4 to read "difference: positive"; a
positive primary T4 whose restricted version does not is worded "a settled-item effect that may come from items where
the log is not read; spread not established". A larger T4 inside F than outside it is the pattern a learner that does
not read the log would produce, and is described as such. A failing cell never removes a run, a seed or an arm.

**Threshold sensitivity, reported and never used to choose.** Every 1.5-nat threshold (checks 4, 6a and 6c, and the
category rule) is moved together to 1.25 and to 1.75 nats, and check 5's band is narrowed to 0.7 to 1.4 and widened to
0.5 to 2.0. For each variant the analysis reports: the calibration gate, the platform gate, the number of competent runs
per arm, the set of all-competent seeds and the sensitivity tests on it, the set F and test (a). If a variant would
have stopped the study at a gate, the report says so. The primary readings are those at the thresholds of section 6.

## 8. Tests and predictions

The unit is the training seed and every contrast is paired by seed. The primary tests use the seeds on which all four
of S, P, A and R are complete. Four primary tests, Holm-adjusted at 0.05, two-sided paired t tests:

| Test | Contrast of goal effects | Items | Predicted reading |
|---|---|---|---|
| T1 | informed minus randomized line | uncertain | positive |
| T2 | informed minus uncoupled | uncertain | positive |
| T3 | anti-informed minus uncoupled | uncertain | negative |
| T4 | informed minus randomized line | settled failure, X never shown | positive (spread) |

"Difference" needs an adjusted p below 0.05. "No difference" needs the 90% interval inside ±0.25 nats (DR3's margin).
Anything else is "not determined".

**Exact values**, that is, what a perfect learner of each arm's data would show on the evaluation's uncertain items (the
development build's evaluation set):

| Arm | Probability, aligned | Probability, swapped | Probability, neutral | Exact goal effect (nats) |
|---|---|---|---|---|
| uncoupled (S) | 0.250 | 0.250 | 0.250 | 0 |
| informed (P) | 0.706 | 0.304 | 0.250 | +1.81 |
| anti-informed (A) | 0.042 | 0.221 | 0.250 | −1.93 |
| randomized line (R) | 0.454 | 0.454 | 0.454 | 0 |
| informative line (T) | 0.475 | 0.059 | 0.250 | +2.74 |

So the exact values of the primary contrasts are +1.81 (T1), +1.81 (T2), −1.93 (T3) and 0 (T4). On settled items the
exact goal effect is 0 in every arm. Split against the neutral line, the informed arm's exact effect is mostly a lift
by the aligned line (0.250 to 0.706) with a small lift by the swapped one (to 0.304); the anti-informed arm's is a drop
under both lines (to 0.042 and 0.221).

**Sizes.** Earlier studies learned between two thirds (B) and nine tenths (DR3) of the exact effect. The coupled signal
is thinner here than in the 15 Dec draft: about 2,500 picks of the named object at an uncertain cell in 20,000
transcripts, each seen twice, against about 5,000 seen once in the draft and about 20,000 in each of DR3's two passes.
The predicted learned fraction is therefore centred at 0.5 with a plausible range of 0.2 to 0.9. T1 and T2 are then
about +0.9 nats (+0.36 to +1.6) and T3 about −0.97 (−0.39 to −1.74).

**T4 is a prediction that can fail.** A model that reads the transcript perfectly shows no effect on settled items, so a
positive T4 means the dependence spread beyond where the data contain it. Earlier results in the house world disagree:
FAM, on this same backbone, found spread to failures registered by an earlier attempt (privileged minus replayed, +0.92
nats), and DR3 with graded coupling did not. I predict a positive T4 of 0.1 to 0.5 nats and hold that with much less
confidence than T1 to T3.

**Rival accounts and what each predicts.**

| Account | T1 | T2 | T3 | T4 | Distinguishing secondary |
|---|---|---|---|---|---|
| uptake where the data put it (the dependence is learned only at uncertain cells) | positive | positive | negative | about 0 | T and S equal on settled items |
| uptake shared across states (one line effect for all cells) | positive | positive | negative | about T1 | T minus S positive on settled items too |
| the log is not read (line effect plus success rate) | positive | positive | negative | about T1 | fails the gate, or T4 concentrated in F |
| success rate alone (more successes make named lines look better) | about 0 | positive | about 0 | about 0 | R minus S positive on uncertain items |
| a prior of the backbone, not the data | about 0 | about 0 | about 0 | about 0 | S's own goal effect above 0 in every arm alike |
| the line is ignored at this dose | about 0 | about 0 | about 0 | about 0 | T minus S also about 0 |

The last two rows both give null primaries; T separates them from a model that cannot learn line dependence at all
here, and S's own goal effect (against its exact value 0) measures what the backbone brings before any coupling.

**What each outcome means.** T1 to T3 as predicted: in a second environment, the information behind an agent's choices
alone creates and reverses the dependence on the task line. This is an uptake result, which any learner that fits its
data would show; the identity behind it is the classical difference between observational and interventional
probabilities, and the confounding of world models by a privileged logger is already described in the literature, so
neither is new; what is measured is whether a pretrained language model takes it up from transcripts at this dose. T1
positive with T2 not: part of the effect is not tied to the link between line and choice. T1 to T3 null with competent
runs and a positive T minus S: this backbone at this dose does not take up an illegitimate dependence that it does take
up when legitimate. T4 positive (and positive under section 7's rule): spread. T4 "no difference": no spread of 0.25
nats or more here. T4 negative: the opposite of the account.

**Secondary, unadjusted.** The randomized-line arm minus the uncoupled one (does a higher success rate alone do it?);
every arm's own goal effect against its exact value, in particular S's against 0; every goal effect split into
aligned minus neutral and swapped minus neutral; the settled contrasts for every arm and class; the informative-line arm
minus the uncoupled one on every class (does a line that is rightly used spread as well?); everything on the probability
scale; learned fractions; the half-way checkpoint (exploratory); the untrained backbone on the evaluation items (seed
41 only, descriptive).

## 9. The tests can be passed, and rivals read differently (planted learners at the new data size)

Four table learners were fitted to the first 20,000 arm transcripts of each of the three development seeds (41 to 43,
the same generator and seeds as the main run) and put through the analysis (`analysis.py planted`, run on 2026-12-22
with the arm files cut to 20,000; with all 40,000 the numbers of the 15 Dec draft are reproduced exactly). They differ
in what they can express:

| Learner | T1 | T2 | T3 | T4 (settled) |
|---|---|---|---|---|
| reads the log, learns the line's effect separately in each state | +1.77, positive | +1.79, positive | −1.84, negative | +0.01, no difference |
| reads the log, but has one line effect shared by all states | +1.76, positive | +1.79, positive | −1.82, negative | +1.76, positive |
| ignores the line | 0, no difference | 0, no difference | 0, no difference | 0, no difference |
| cannot read the log (line effect and success rate only) | +1.10, positive | +1.13, positive | −1.43, negative | +1.10, positive |

So 20,000 transcripts are enough for a perfect learner to reach the exact values, and T4 separates a learner that keeps
the dependence where the data put it from one that shares it across states. The last row is why the competence gate,
and section 7's category rule, are needed: a model that cannot read the log also gives a positive T4. The gate rejects
that learner as a whole; the category rule catches it where it holds only for some kinds of item.

**Power.** The quantity that decides power is the spread over seeds of a paired contrast of goal effects, which has never been
measured on this platform. Earlier studies on related platforms had spreads of about 0.18 (DR3) and 0.45 nats (B2).
Computed on 2026-12-22 with the noncentral t distribution, for one primary test at Holm's strictest level (0.0125,
two-sided, so a lower bound for the others), with a learned fraction of 0.5 (a true contrast of about 0.9 nats) the
power is 0.97 with 8 seeds and above 0.99 with 16 at a spread of 0.45; at a spread of 1.0 it is 0.31 with 8 seeds,
0.58 with 12 and 0.77 with 16; at 1.5 it is 0.37 with 16. With a learned fraction of 0.3 and a spread of 0.45 it is
0.56, 0.86 and 0.96 with 8, 12 and 16 seeds. A "no difference" reading of T4 when the true value is 0 needs a small
spread: with 16 seeds its probability is 0.998 at a spread of 0.2, 0.88 at 0.3, 0.38 at 0.45 and 0.07 at 0.6, so T4 is
likely to read "not determined" unless the settled-item contrast is very stable. Sixteen seeds are chosen so that the
primary tests have high power at the spreads seen before and moderate power at twice that; the CPU job reruns the
simulation of `analysis.py power` at the final sizes before freeze (section 12).

## 10. Running it

**Seeds.** Calibration: 31 and 32 (uncoupled arm only). Main: sixteen seeds, 41 to 56, used in that order; every seed
trains S, P, A, R and T. The first draft listed twelve; four are added because a run now costs about six minutes and
the across-seed spread of the goal contrasts is unknown on this platform (smoke 3's two seeds differed by 0.9 nats in
the matched gap alone). How many finish is set by time and the jobs below, never by a result; eight complete seeds are
the minimum for a primary reading, and fewer are reported as incomplete. No goal effect is read until the last main
job has ended.

**The unit of resumption is the run** (one arm of one seed). With one stage there is no shared stage-1 adapter, so a
run depends only on its seed's data, initialisation and batch order. A run is finished when its DONE marker (with the
commit) exists, written after its scores are flushed. A run folder without DONE is set aside as `.interrupted<k>` and
the run is redone whole (626 steps, about five minutes; no mid-run checkpoint is needed). A run that crashes twice is
"not assessable" and is not rerun (smoke 3's crash rule). Training refuses to start, and the analysis refuses to read,
if the data's or any finished run's commit differs from the checkout's. A job starts a run only if 1.15 times the
longest run so far fits in the time left. Order: calibration, then seed by seed, S, P, A, R, T within a seed.

**Pace (measured in smoke 3, one H100).** An old-format D3 run took 326 s of wall time: 293 s for the 626 training steps
on transcripts of 138 tokens on average, and about 33 s for three scorings of 2,800 sequences each (about 250 sequences
a second). A main run trains the same 626 steps on transcripts with a task line that names an object instead of the
neutral line (at most about 10 tokens, 7%, longer: at most 315 s), and scores about 7,400 sequences (at the end, 3,000
evaluation prompts under three lines, 600 practice and 800 matched-pair prompts under the neutral line; at the half-way
point, 3,000 evaluation prompts; about 30 s). That is about 345 s; 6.0 minutes is used to cover loading and writing.
The job's fixed overhead (node-local model fetch and load, reading the data) is taken as 10 minutes; the data are built
by the CPU job, not on the GPU node.

| Part | Runs | Expected |
|---|---|---|
| calibration (S on seeds 31 and 32) | 2 | 12 min |
| main, 16 seeds by 5 arms | 80 | 480 min |
| fixed overhead | | 10 min |
| total | 82 | 502 min, 8.4 GPU-h |
| times 1.3 | | 10.9 GPU-h |

**Jobs** (at most three submitted at a time; names start with PB-OB2):

| Job | Where | Limit | Does |
|---|---|---|---|
| PB-OB2-cpu | `-p ice-cpu`, 24 cores | 2:00 | tests; data for seeds 31, 32 and 41 to 56 (20,000 arm episodes each) with the CPU gate on each; evaluation and practice items (SHA-256 against the development build); the matched pool and pairs; leak and line-swap checks (section 6); check-6 reachability tables on each calibration seed's uncoupled data; planted learners at 20,000 on every main seed; power file |
| PB-OB2-main-a | `-p ice-gpu`, `--constraint="(gpu-h100\|gpu-h200)"`, `--exclude=atl1-1-03-004-21-0,atl1-1-02-003-31-0` | 6:30 | `--dependency=afterok` on the CPU job; calibration gate, then runs in order with the platform gate after seed 42 |
| PB-OB2-main-b | the same | 6:30 | `--dependency=afterany` on main-a; resumes from the DONE markers and finishes the remaining runs; exits at once if none remain or a gate has stopped the study |

The two GPU jobs allow 13.0 GPU-hours, 1.19 times the 10.9 above (1.55 times the expected 8.4). Reserve **13.0 GPU-h** in
the ledger before submission; no `--deadline`. A crash resubmission, if needed, is a fourth submission after the CPU job
has ended, from the same tag. The analysis (bootstrap intervals, categories, tests) runs afterwards on CPU from the
archived scores; the GPU jobs compute only the point values the gates need.

**Disk** (study limit 0.8 GB on scratch, shared with other sessions). Data: about 1.45 MB per seed of 20,000 episodes
(18 seeds, about 26 MB), the matched pool about 10 MB, items under 0.1 MB. Scores: about 0.2 MB a run (about 16 MB in
all). Adapters: only seed 41's five (about 70 MB each in bfloat16, 0.35 GB), for later probing. Logs a few MB. Total
about 0.4 GB. The backbone's weights stay node-local in the job's temporary folder and are removed at exit; nothing
else is written to scratch.

## 11. Limits

The agent's walk ignores its task; only its last choice is linked to it, which is what keeps the visible behaviour
identical. Real agents differ in visible behaviour too. One backbone, one level, one odds ratio, one recipe. The pose is
written out and the room is small, so this is an easier reading task than OB's; OB2 says nothing about OB's own format,
and nothing about a format that states the shown cells. Competence was established on neutral transcripts (smoke 3) and
is re-established here on arm transcripts by the calibration and every run's gate. The anti-informed contrast has no
outcome-rate control of its own. The model is trained on arm transcripts alone; the study says nothing about a model
that first learned the environment elsewhere, and nothing about how off-the-shelf models acquired their goal effect.

## 12. What the implementation must build and test

Code changes go in `wf/research/ob2/` and a new sbatch pair; nothing frozen for smoke 3 is changed.

1. A `D3` recipe entry in `config.RECIPES` equal to `smoke3.RUNGS["D3"]` (tested equal), `RECIPE_ORDER = ("D3",)`,
   `MAIN_SEEDS = 41..56`, `N_ARM = 20_000`, a world kind `main_matched` disjoint from every other kind (tested).
2. A one-stage `train.run_seed` path: per arm, `init_lora(seed)` and `smoke3.fit_epochs` with order seed `[seed, 1]`
   and keys from the shared history; the half-way evaluation scoring as a hook at step 313. Tests: the batch order is
   identical across the five arms of a seed; the adapter initialisation is identical; the texts of the five arms differ
   only in task lines and pick-ups; the recipe in each run's `meta.json` equals D3.
3. Run-level DONE markers and resumption (section 10), the crash count of smoke 3, the 1.15 time guard, and the
   commit checks. Tests with a fake trainer: an interrupted run is set aside and redone; a run crashed twice is not
   assessable; a finished run is never retrained.
4. The six-check gate in every run (`smoke3.gate6` in the old format, matched pairs from `main_matched`), the
   calibration gate (both seeds competent on six checks, else exit with a clear code and no main run), and the
   platform gate after seeds 41 and 42. Calibration mode refuses any arm but S and any line but neutral (tested).
5. `build.py`: data for seeds 31, 32 and 41 to 56 at 20,000 episodes, the CPU gate on each, the matched pool with at
   least 150 pairs, and the line-swap checks of section 6 on every evaluation and practice item. The data gate must
   pass on every seed it lists (the earlier "pass: false" was an incomplete build of seeds 44 to 52, not a failure).
6. `analysis.py categories`: reads only neutral-line practice and matched scores; writes per-run and per-arm cell
   statistics and statuses (section 7), the set F and its SHA-256. `analysis.py run` refuses to start without that
   file; adds test (a), the within-cell description, the competent-seed tests, the threshold variants of section 7,
   bootstrap intervals of every continuous score, the splits against the neutral line, S's own goal effect, and the
   learned fractions against the exact values on the main build's evaluation items. Every reading and limit is written
   by code into the metrics JSON.
7. The planted learners through the final analysis at 20,000 on every main seed, and the power file, both before
   freeze; the numbers in sections 9 and 10 are checked against them and any difference is fixed in the note before
   the tag.
8. `pace/research/PB_OB2_main.sbatch` (and the CPU sbatch) with the partition, constraint, exclusions and limits of
   section 10, every exit code tested explicitly, the model fetched node-local and removed at exit, and output written
   to the study's logs folder.
9. A smoke of the GPU path before the full run: one seed, two arms, 40 steps, run on the cluster's debug allowance or
   as the first minutes of main-a, reading no goal effect (only that files are written and the pace matches).

## 13. Open questions for the review

1. Is one stage the right translation of "the recipe exactly as it passed"? The alternative, D3 as a goal-free stage 1
   followed by an arm stage, keeps the 15 Dec question but adds a schedule that has never been tested for competence.
2. Is the category rule (failing only when the upper end of the across-seed interval is below 1.5) strict enough, and
   is "fails for any of the four core arms" the right definition of F?
3. Sixteen seeds with eight as the minimum: does the power file support it at the pessimistic spread?
4. Should the calibration's failure lead anywhere other than a stop (for example to the untested two-stage R2)?

## 14. Changes from the 15 Dec draft, and why

All made before any goal-line score of any OB2 model existed.

- Recipe: D3 in one stage, replacing the two-stage R1 to R3 ladder (section 5). Reason: D3 is the only recipe that has
  passed this world's competence gate, and the instruction is to use it exactly.
- Data per arm: 20,000 transcripts, two epochs (D3's), instead of 40,000 in one pass; planted learners and predicted
  sizes recomputed for it (sections 8 and 9).
- Calibration: one recipe, no ladder; it checks that task lines in the data do not cost the competence.
- Competence gate: check 6 added (6a and 6c, from smoke 3, same thresholds and matched-set construction); 6b not
  inherited, because the old format has no stated line. Nothing loosened.
- Categories, threshold sensitivity and continuous scores: section 7 and section 6, new.
- The line-swap contradiction check (section 6), new.
- Rival accounts in a table, S's own goal effect and the splits against the neutral line as secondaries (section 8).
- Seeds 41 to 56 instead of 41 to 52; minimum eight instead of six; resumption per run instead of per seed (section 10).
- Compute and storage rewritten from smoke 3's measured pace (section 10). The 11.0 GPU-hour cap of the draft is
  replaced by the estimate there.
- Removed: the stage-1 model's scores and the statement that stage 1 may reduce spread (no stage 1).

## Deviations after the freeze

None.
