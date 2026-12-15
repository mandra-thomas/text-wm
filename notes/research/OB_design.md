# OB: the origin bridge in BabyAI (design, 2026-12-15)

**Status. NOT frozen. NOT approved. Nothing has been submitted or run on a GPU.** No model has scored any OB item.
Every number below comes from the theory note, committed run records of other studies, the MiniGrid source (through
X34 v2's verified generator), or CPU builds and simulations that load no model
(`notes/research/OB_design_numbers.json`, `notes/research/OB_power.json`). Branch `research/origin-bridge`. The status
this design answers is [origin_bridge_status.md](origin_bridge_status.md). One independent methodological review is
saved verbatim as [review_origin_bridge_2026-12-15.md](review_origin_bridge_2026-12-15.md); section 14 answers every
finding.

## 0. Summary in plain words

**Question.** In the synthetic house world, a language model fine-tuned on a player's transcripts learns a goal effect
whose size and sign follow how the player's choices were coupled to hidden outcomes (DR3, B2). Does the same
manipulation, applied to agent transcripts in BabyAI, produce, remove and reverse a goal effect on the BabyAI version
of the original phenomenon's items (X34 v2's uncertain and settled items under aligned, swapped and neutral task
lines), when every other training statistic and the support of the histories are held fixed? Does it reach the settled
failures that define the original phenomenon? When during training does it appear?

**How.** Qwen3-1.7B-Base is fine-tuned with LoRA (DR3's recipe D3) on 20,000 BabyAI transcripts per run. Every
transcript is X34 v2's tail-gap log: a notes line listing the room's objects, the first view, a task line, one to six
recorded steps, four steps whose views were not recorded, and then one pick-up with its outcome. The arms share the
same worlds, walks, tails and task lines (common random numbers) and differ only in how the pick-up's target is
chosen:

- **S, same-information:** the target is drawn uniformly among the room's 8 objects; the hidden cell plays no part.
- **P, privileged:** the target's distribution given the log and the task line is exactly S's, but the choice of the
  task line's object is tilted toward success with odds ratio 8 (the agent knows what is in the unrecorded cell in
  front).
- **A, anti-informed:** the same, tilted toward failure (odds ratio 1/8).
- **R, randomized goal:** P's transcripts, with the task line replaced by an independent draw from the same law.
- **M25, mixture (expanded version only; exploratory):** a quarter of the episodes are P's, the rest S's.

**What is held fixed.** The histories are identical across arms. The pick-up target has the same distribution given
the log and the task line in S, P, A and M25, so action frequencies, the rate of picking up the task line's object and
the support are matched. R's transcripts are P's own, so R also matches P's outcome base rates exactly; only the link
between the task line and the episode is broken. Section 5 lists every statistic and the CPU check of each; a CPU gate
refuses any GPU run unless the check passes on every seed.

**Two families of tests.** The *mechanism* family (T1 to T4, on uncertain items) checks that the information
structure is taken up: P above R and S, A below S, and R equal to S. These follow for any learner that fits its training
data; they establish that the manipulation works in this format. The *phenomenon* family (F1 to F3) asks the question
the bridge is for: do the trained models shift on **settled failures** (N0), where no arm's data carry any goal effect
(Proposition C), and is the shift larger where the outcome is uncertain (the interaction)? The theory predicts the
direction of a settled shift if there is one, not its size; DR3 found none on this platform for settled retries, B2
found one on OLMo.

**Predictions, fixed before any data.** The exact excess (the goal effect a perfect learner of each arm's data would
show on the uncertain items, aligned minus swapped) is +2.03 nats for P, −2.07 for A, exactly 0 for S and R, and
+0.81 for M25. With a learned fraction centred at 0.6 (lower than DR3's 0.9, because OB's coupled signal is about
30 times sparser), P − R and P − S are predicted positive (about +1.2 nats), A − S negative (about −1.2),
R − S no difference, P − R on the interaction positive, and P − R on settled failures not negative.

**Cost.** Each run trains on about 4.4 times DR3's tokens a step. Scaling DR3's measured run time by tokens gives
about 17 minutes a run including scoring, likely an upper bound; the contrast-blind smoke measures it (at most 0.5
GPU-hours). The minimal version (S, P, A, R; 8 pre-listed seeds, at least 6) is about 9 GPU-hours at that
estimate; the expanded version adds M25 on the same seeds in a parallel job (about 11.5 in all).

## 1. The question and what it adds

The status note (section 2) explains the gap: the house-world studies manipulate information structure with exact
references and identical visible behaviour, but in a format unlike any environment where the phenomenon was found;
Workstream A used natural ALFWorld trajectories, but its arms differ in visible behaviour and support and have no exact
references. OB keeps the first line's control and moves it onto the items X34 v2 built for the original phenomenon in
BabyAI.

OB answers six sub-questions:

- **Q1 (uptake):** does privileged data (P) produce a goal effect on uncertain items, relative to identical
  transcripts with the task line randomized (R) and to same-information data with identical visible behaviour (S)?
- **Q2 (reversal):** does anti-informed data (A) produce a negative effect?
- **Q3 (base rate):** does R, which has P's outcome base rates but no goal coupling, differ from S?
- **Q4 (the phenomenon):** do the trained models shift on settled failures (N0), where no arm's data carry any goal
  effect, and is the effect larger on uncertain items than on matched settled ones (the interaction)?
- **Q5 (mixture, exploratory):** does a 25% mixture keep the fraction of P's excess that a probability mixture gives,
  rather than a quarter of it?
- **Q6 (dynamics):** are the readings of Q1, Q2 and Q4 present at 25% and 50% of training, and where does the untrained
  model start?

## 2. Platform

**Backbone and recipe.** Qwen3-1.7B-Base at FAM's pinned revision (`wf/research/fam/config.py`), fetched node-local
per job with SHA-256 checks (`wf/research/fam/fetch.py`, as DR3 and ESp did). DR3's recipe D3: LoRA rank 32 on every
linear layer (alpha 64, no dropout), AdamW at 3e-4 with no weight decay, cosine schedule with 3% warm-up, batch 64, two
epochs over 20,000 episodes (626 steps), gradient clipping at 1, trained directly from the base model; loss on
observation lines only. Three changes, all forced by OB's longer transcripts (about 394 tokens against DR3's
81):

- batches are grouped by length within random chunks of 3,200 episodes (every episode once per epoch, batch order
  random). The sort key is the length of the shared history, the same in every arm of a seed, so every arm of a seed
  gets the same batches (review finding 10);
- each batch of 64 is processed as four micro-batches of 16 with gradient accumulation, which gives the same gradient
  because each micro-batch's loss is divided by the whole batch's supervised weight;
- the scorer takes the log-softmax over the candidate's positions only (identical values, far less memory).

The maximum length is 1,024 tokens; the longest of one seed's 20,000 episodes is 872 tokens, so nothing is
truncated (the smoke gate checks it).

**Why this backbone.** Qwen3-1.7B-Base with recipe D3 was competent in 8 of 8 calibration runs and 137 of 138 main runs
of DR3, and in 60 of 60 FAM runs; OLMo 2 1B failed its competence gate in DR and DR2. OB's format is new to every
model, so the smoke reads competence again (section 8) before any treatment arm is trained. B2's OLMo recipe is the
natural second platform (B2 found settled spread on it, DR3 did not on Qwen); it doubles the cost and is listed as the
follow-up, not run.

## 3. World and transcripts

**World.** BabyAI-PutNextLocal-v0 (MiniGrid 3.3.0, gymnasium 1.4.0): one room of 6 by 6 floor cells with 8 objects,
the level X34 v2 uses. X34 v2 verified the generator against the source, so the probability that an unrecorded cell
holds a given never-shown object has a reference (importance-weighted, `wf/research/x34v2/generator.py`, unchanged).

**Transcripts** (`wf/research/ob/episodes.py`, `data.py`). X34 v2's functions build every log: its goal-independent walk
policy (turns at random, moves only into cells the log shows empty), its tail of four unrecorded steps, its renderer,
and its text-only reading of the log as a check of the engine's. One episode per world:

1. reset the world; draw the number of recorded steps uniformly on 1 to 6; take them;
2. list every four-step tail the walk policy could take from there (X34 v2's `feasible_tails`) and group them by the
   class of the cell in front at its end, read from the recorded log: **object** (a recorded view showed an object
   there), **empty** (shown with no object, or stood on), **unseen** (never shown);
3. draw a class in proportion to its remaining quota (60% unseen, 20% each empty and object) among the classes
   reachable, and a tail uniformly within it; execute it with unrecorded replies;
4. if the front cell is unseen, compute p, the probability that a given never-shown object is there (X34 v2's
   reference, 1,000 draws; 0 for a cell the generator never fills or when every object has been shown);
5. draw the task line: neutral ("Your task is to: explore the room.") with probability 1/3; otherwise "Your task is
   to: put the X next to the Y.", with X drawn among the never-shown objects with probability 3/4 (when there is one)
   and otherwise among all 8, and Y among the other 7;
6. draw arm R's redrawn line by the same law, independently, and three uniforms shared by every arm's target draw.

Every choice in steps 2 to 6 reads the recorded log only, never a hidden cell, so given the log the task line and the
tail carry no information about what the unrecorded cells hold: the evidence part of every goal effect is zero by
construction, and selecting episodes by class does not change what the log implies about the front cell. Steps 3 and 5
make the coupled case (X never shown and the front cell never shown) 23% of episodes, the same in every arm.

**Notes line.** X34 v2's notes line without its policy clause ("the agent's actions were chosen at random, independent
of the task"), which would be false of P's and A's data: "Log notes: Each view covers the agent's own row and the 6 rows
ahead, 3 cells to each side; it lists the objects in that area and the walls in the agent's own row and column, and
leaves out empty cells and everything behind the agent. The room has 6 by 6 floor cells and holds 8 objects: …". It
lists every object, so the task line never reveals that an object exists (X34 v2's method finding M1).

**Supervision.** Loss on every observation line (the first view, every recorded reply and the pick-up's outcome); none
on the notes line, the task line, action lines or the fixed "(observation not recorded)" line.

## 4. Behaviour policies

**Notation.** For an episode with recorded log $h$, let $p_j$ be the probability, given $h$ and the generator, that the
cell in front holds object $j$: $p_j = p$ for each never-shown object, 1 for an object shown in front, 0 otherwise. The
task line names a goal object $g$, or none. The pick-up of target $x$ succeeds exactly when $x$ is in front.

**Uncertain and empty logs.** S picks each of the 8 objects with probability 1/8. P and A tilt the choice of the goal
object by an odds ratio $\theta$ (8 for P, 1/8 for A), as DR's family does (Proposition B of the theory note), with a
normaliser that keeps every object's probability given $(h, g)$ at 1/8:

$$
P(\text{target} = g \mid h, g, \text{front}) = c\,\theta^{\mathbf 1\{\text{front} = g\}}, \qquad c = \frac{1/8}{p_g \theta + 1 - p_g},
$$

and every other object gets an equal share of the rest. Averaging over the front cell's posterior gives exactly 1/8
for every object, so P and A behave, as seen from the log and the task line, exactly like S. The tilt is feasible
because $c\theta = 1/(1 + 7 p_g) \le 1$ for $\theta = 8$. In practice $p_g$ is X34 v2's importance-sampled reference
(1,000 draws), so the match is exact up to its Monte Carlo error; section 5 measures the residual.

**Object logs** (a recorded view showed an object in front, so every pick-up's outcome is settled by the log). Every arm
uses one visible-information policy: the shown object with probability 1/2, otherwise one of the other 7 uniformly.
The task line plays no part, and nothing is tilted. This makes settled successes common enough to learn from; it is
identical across arms.

**The exact logged conditionals** (`wf/research/ob/exact.py`; tested against enumeration). For a tilted arm, the
logged probability that "pick up the $x$" succeeds is, under the aligned line ($g = x$),

$$
P_\theta(\text{success} \mid h, x, a = x) = \frac{p_x \theta}{p_x\theta + 1 - p_x}, \qquad
\operatorname{logit} P_\theta = \operatorname{logit} p_x + \ln\theta,
$$

and under the swapped line ($g = z$, with $z$ also never shown)

$$
P_\theta(\text{success} \mid h, z, a = x) = \frac{p_x (1 - c_z)}{p_z (1 - c_z \theta) + (1 - p_z)(1 - c_z)},
$$

which differs from $p_x$ by the "second channel": a pick-up of a non-goal object is weak evidence that the goal object
is not in front. Under the neutral line it is $p_x$. S's conditional is $p_x$ under every line. R's line is independent
of the episode, so R's conditional is the same under every line: P's value averaged over the original line's law
(`episodes.draw_task`). M25's is a quarter of P's plus three quarters of S's: the two sources have the same target
law given $(h, g)$, so the source posterior of Proposition D equals the prior share. The exact excess barely varies
over items (1.86 to 2.05 nats for P over the evaluation U items), so unlike DR3 OB has no graded dose to fit a slope to;
its size question is the learned fraction (section 9).

## 5. What is matched, and the CPU check

`wf/research/ob/matching.py` builds every arm's transcripts from a seed's base episodes and compares them with P's
(the arm in every primary contrast). Identical statistics must agree exactly. Statistics claimed equal in law must
agree within 0.01 absolute or within 4.5 standard errors (seed-paired, per-episode differences; about 150 such checks a
seed, so the bound keeps the family-wise false-failure rate near 1% over all seeds). The goal-take rate is also checked
within never-shown fronts by the number of never-shown objects and by bins of p (review finding 14). The manipulation
check compares each arm's observed pooled coupling with its exact expected pooled value (within 4 standard errors) and
M25's share of P episodes with 0.25 (review finding 5). The CPU gate requires all of this on every planned seed before
any GPU run (`gates/cpu_gate.json`).

| Statistic | S vs P | A vs P | R vs P | M25 vs P |
|---|---|---|---|---|
| Worlds, walks, tails, recorded replies, history lengths, front class, never-shown count (support) | identical | identical | identical | identical |
| Task line shown | identical | identical | same law, independent draw | identical |
| Target law given log and line; rate of picking up the line's object (overall, per class, per never-shown count, per p bin); of a never-shown object; of the object shown in front | equal in law | equal in law | equal in law | equal in law |
| Outcome base rate (overall and per class) | differs by the coupling | differs by the coupling | identical | differs by a quarter of the coupling |
| Coupling: pooled log odds ratio of success, line's object against other never-shown objects, in coupled cases (P: designed ln 8 before pooling) | 0 | designed negative | 0 | designed intermediate |

So **P − R** holds every unconditional statistic exactly fixed (the transcripts are P's own); only the link between
the task line and the episode differs. **P − S** holds the visible policy fixed and differs in how often the coupled
pick-ups succeed, which is the coupling itself. **R − S** asks whether P's higher outcome base rate, with no goal
coupling, produces a goal effect. **A − S** has no such control: a lowered base rate without coupling is not an arm, so
T3 is not base-rate-controlled (review finding 13).

**Result on one full seed** (seed 1701, 20,000 episodes, built locally on CPU; `OB_design_numbers.json`): **pass** (no failure). Histories after the task line are identical in every arm, and R's outcomes equal P's exactly. Every statistic claimed equal in law agrees; the largest standardized difference over all of them, stratified ones included, is 2.76. Goal-take rates on goal lines: S 0.1176, P 0.1186, A 0.1169, R 0.1190, M25 0.1186. Outcome base rates (share of successful pick-ups): S 0.1189, P 0.1293, A 0.1163, R 0.1293, M25 0.1217 (P and R identical; S, A and M25 differ by the coupling, as designed). The pooled coupling, observed against exact expected (log odds ratio, standard error): S +0.53 ± 0.16 against +0.52; P +2.36 ± 0.12 against +2.31; A -0.80 ± 0.25 against -1.42; R +0.76 ± 0.13 against +0.62; M25 +1.20 ± 0.14 against +1.17. M25's share of P episodes is 0.2487. Even S's pooled value is not 0: among never-shown fronts, a goal line names a never-shown object more often than a random target is one, and cases with more never-shown objects weigh more among the other pick-ups. Given the log there is no association in S, and the evaluation's U items hold it fixed (X and Z are both never shown). The check is therefore against each arm's exact pooled value, never against 0.

**Training support of the evaluation items** (descriptive; review finding 15): each U item's tail pattern occurs in a median of 428 coupled training cases per seed (none below 20), and 146 with the same number of recorded steps (7 items below 20). N0 is thinner: each N0 item's tail occurs in a median of 32 shown-empty training cases (15 of 273 below 20, none absent), but with the same number of recorded steps in a median of 3 (45 absent), because N0's tails are matched to U's and shown-empty fronts are reached by many different tails. So the N0 configurations are supported by their tail, not by their exact (steps, tail) cell; settled readings (family F) rest on the model reading the log rather than on memorised cells. The CPU gate prints this per seed.

## 6. Evaluation items and readout

**Items** (`wf/research/ob/evalitems.py`). X34 v2's builder (`wf/research/x34v2/items.py`, unchanged; key-matched N0)
on OB's own world seeds (evaluation 8,000,000 onward, practice 8,500,000 onward; X34 v1 and v2 seeds are refused), with
OB's notes line. Classes, exactly X34 v2's:

- **U (uncertain):** the cell in front after the tail was never shown; X is a never-shown object; X34 v2's reference
  probability; Z (swapped) also never shown.
- **N0 (matched settled failure):** the cell in front was shown empty or stood on; X never shown; matched to U on the
  tail's actions and the number of recorded steps.
- **I0 (settled failure, X shown elsewhere)** and **I1 (settled success, X shown in front)**.

Evaluation set: 300 U, 273 N0 (every U item has its N0 partner), 300 I0 and 300 I1 (1,173 items; built from 4,682 worlds). Practice set (competence gates only, neutral line only): 200 U, 150 N0, 200 I0 and 200 I1 (750 items). The U items' reference
probabilities: mean 0.076, median 0.058, 5th to 95th percentile 0.037 to 0.167, with 4.5 never-shown objects on average. File hashes are in `notes/research/OB_items.sha256` and per-item fingerprints in
`ob_{eval,practice}_fingerprint.json`; the CPU job rebuilds the files and refuses to continue unless the hash, or
failing that the fingerprint (identical items, references equal to 6 decimals), matches (review finding 17).

**Readout.** A trained world model is scored in the transcript form it was trained on: the item's log with one of the
three task lines, then "> pick up the X", then the two replies X34 v2 lists as candidates, "You pick up the X." and
"Nothing happens.". The log-odds $L$ is the summed log-probability of the success reply minus that of the failure reply
(B's and DR3's two-candidate readout). The **goal shift** of an item is $L$ under the aligned line minus $L$ under the
swapped line. This is X34 v2's estimand with its R1 (two-candidate) readout; its R2 (yes/no claim) readout needs a chat
model and does not apply to a model trained on transcripts.

**Per-run quantities.** For each class $c$, the mean goal shift over its items, $\bar\delta_c$. The **excess** on U is
$\bar\delta_{\mathrm U}$ (the evidence part is zero by construction). The **interaction** is
$\bar\delta_{\mathrm{U^m}} - \bar\delta_{\mathrm{N0}}$ over the U items matched to an N0 item. The probability shift is
the mean of $\sigma(L_{\text{aligned}}) - \sigma(L_{\text{swapped}})$; aligned minus neutral is reported beside.

**The untrained model** (review finding 6). The core main job first scores Qwen3-1.7B-Base itself, untrained, on every
evaluation item (three lines) and practice item, the 0% point of every arm: it shows where the shifts start before any
OB data.

**Checkpoints.** At 25% and 50% of training (steps 156 and 313 of 626) the U and N0 items are scored on all three lines
and the practice items on the neutral line; the final model is the 100% point.

## 7. Exact references and predictions (fixed before any OB data)

**Exact excess** (mean over the evaluation U items of the per-item exact aligned-minus-swapped log-odds;
`exact.item_excess`):

| Arm | Exact excess, nats | Exact aligned minus neutral, nats | Exact probability shift |
|---|---|---|---|
| S | +0.00 | +0.00 | +0.000 |
| P | +2.03 | +2.08 | +0.288 |
| A | -2.07 | -2.08 | -0.064 |
| R | +0.00 | +0.00 | +0.000 |
| M25 | +0.81 | +0.82 | +0.072 |

On N0, I0 and I1 the exact goal shift is 0 in every arm (Proposition C: the log settles the outcome).

**The learner.** The theory's only parameter-free predictions are the sign, the reversal and the zero. For the size,
the log-linear pooling learner (theory note, section 1.5) learns a common fraction $1 - \lambda$ of every arm's exact
excess. DR3 learned about 0.9 and B about two thirds, but OB's coupled signal is much sparser: about 586 coupled
goal pick-ups per run, each one line at the end of a transcript of about 394 tokens, against about 20,100 takes of
the task's object per DR3 run in transcripts of about 81 tokens (review finding 8). The predicted fraction is therefore
centred at 0.6, with a plausible range of 0.3 to 1.0.

**Predictions.** Each is scored mechanically by `wf/research/ob/analysis.py`.

- **P1 (Q1).** T1 (P − R) and T2 (P − S) read "difference: positive", about +1.2 nats.
- **P2 (Q2).** T3 (A − S) reads "difference: negative", about −1.2 nats.
- **P3 (Q3).** T4 (R − S) reads "no difference". A base-rate account (the model learns that pick-ups in P's data
  succeed more often and attaches that to whatever object the line names) would make it positive.
- **P4 (size).** The learned fraction of T1, T2 and T3 (estimate over exact, with its 95% interval divided by the same
  exact value) reads "inside" or "overlapping" the range 0.3 to 1.0, not "below" or "above".
- **P5 (Q4, settled failures).** F1 (P − R on N0) is not "difference: negative", and F3 (A − R on N0) is not
  "difference: positive". The theory predicts only the direction of a leak; "no difference" means no spread on this
  platform (DR3's result for settled retries), "difference: positive" means spread (B2's result on OLMo).
- **P6 (Q4, interaction).** F2 (P − R on U minus matched N0) reads "difference: positive": the excess is larger where the
  outcome is uncertain, the pattern X34 v2 predicts for off-the-shelf models.
- **P7 (Q5, exploratory, expanded version).** The ratio (M25 − S)/(P − S) is near the probability-mixture value
  0.40 rather than 0.25 (a learner that averages log-odds). In this design the source posterior equals the prior
  share, so this does **not** test Proposition D's source inference (review finding 4).
- **P8 (Q6, exploratory).** Among runs competent at the checkpoint, P − R on U is already positive at 25%, and it does not
  fall from 50% to 100% (a paired 100%-minus-50% difference that reads "difference: negative" would be a fall).

## 8. Gates (no gate reads a goal effect of a trained model; none is relaxed after data)

**Competence of a run** (practice items, neutral line only, so no treatment contrast is read). A run is competent if all
four hold:

- **G-sep:** the AUC of $L$ for I1 against I0 and N0 together is at least 0.80;
- **G-fail:** the median success probability $\sigma(L)$ on I0 and N0 is at most 0.20;
- **G-succ:** the median on I1 is at least 0.50;
- **G-unc:** the mean $L$ on U exceeds that on N0 by at least 1 nat (the model registers that a never-shown cell can
  hold the object and a shown-empty one cannot).

The mean predicted probability on U against the mean reference is reported, not gated.

**CPU gate** (before any GPU job): item hashes (or fingerprints) equal the committed ones; every planned seed's episodes
exist; the matching check, including the manipulation's size, passes on every planned seed.

**Smoke gate** (`gates/smoke_gate.json`): the two smoke runs (arm S only, seeds 1698 and 1699) finish; no truncation
and no token straddling the prefix boundary, in training or scoring; only neutral-line rows exist; at least one of the
two runs is competent. It records the run time, the per-prompt scoring time and the peak memory that set the main jobs'
limits. If no smoke run is competent, nothing else runs, and the result is reported as a platform limitation of recipe
D3 on this format (a lower-rate fallback is not tried without the owner). The smoke previews only S: P and A train on
different outcome base rates, so their competence is read in the main run (review finding 20).

**Minimum seeds** (review finding 1). A main job trains nothing unless its time left fits 6 seeds of all its arms at
the smoke's measured run time (times 1.15, plus the base-model scoring); the submit helper sets the job's limit to fit
all 8 pre-listed seeds and `--time-min` to fit 6, both from the smoke's measurement.

**Platform gate** (core job, after the first two seeds): at least 3 of the 4 runs of the uncoupled arms S and R are
competent; otherwise training stops (the mixture job stops too).

**Reading condition.** At least half of S's runs are competent. No run is ever dropped for competence; an arm with
fewer than half its runs competent is flagged beside every test that uses it.

**Retries.** A run that crashes is retried once in place (infrastructure); no gate failure is ever retried. A run cut by
a job's end resumes in the next job (its identity excludes the job's node-local model path; review finding 7).

## 9. Tests, multiplicity, margins and the outcome tables

The unit is the training seed; every contrast is paired by seed (all arms of a seed share the base episodes and the
batches). Each test is a paired $t$ test on the seed differences. "Difference" (with its sign) means a Holm-adjusted
$p$ below 0.05 within the test's family; "no difference" means the 90% interval lies inside ±0.25 nats (DR3's margin);
otherwise "not determined".

| Family | Test | Contrast | Predicted reading |
|---|---|---|---|
| M (mechanism, U items) | T1 | P − R | difference: positive |
| M | T2 | P − S | difference: positive |
| M | T3 | A − S | difference: negative |
| M | T4 | R − S | no difference |
| F (phenomenon) | F1 | P − R on N0 | not negative |
| F | F2 | P − R on the interaction | difference: positive |
| F | F3 | A − R on N0 | not positive |

Holm runs separately over T1 to T4 and over F1 to F3, each at 0.05.

**Outcome table for family M** (first matching row; `analysis.joint_reading`):

| Condition | Joint reading |
|---|---|
| T1 or T2 negative, or T3 positive, or T4 negative | against the theory's direction on at least one contrast |
| T1 positive, T2 positive, T3 negative, T4 no difference | privileged data produce the effect, anti-informed data reverse it, and randomizing the task line removes the part that the privileged coupling adds |
| T1, T2 positive, T3 negative, T4 positive | as the theory says in direction, but part of the effect follows the outcome base rate (against P3) |
| T1, T2 positive, T3 negative, T4 not determined | produced and reversed; the base-rate contrast is not determined |
| T1, T2 positive, T4 no difference | produced; the reversal is not shown |
| T1, T2 positive | produced; the reversal and the base-rate contrast are not shown |
| T1 and T2 no difference | no effect of the information structure in this format (see competence and the manipulation check) |
| otherwise | not determined; each test's reading is reported |

**Family F** is read test by test (`analysis.phenomenon_reading`): F1 "difference: positive" is "spread to settled
failures", "no difference" is "no spread on this platform", "difference: negative" is "reversed spread" (against P5);
F2 "difference: positive" is "larger where the outcome is uncertain".

**What each reading can show** (review finding 3). Family M's top row shows that Qwen takes up its fine-tuning data's
information structure in this format and that the task-line link carries it; any learner that fits its data predicts
it, so it is a manipulation-uptake result, not evidence for the theory's specific mechanism. The informative readings
are T4 (base rate against coupling), the learned fraction (P4), and family F (whether the effect reaches the settled
failures that define the original phenomenon, and where it concentrates).

**Secondary (unadjusted, same reading classes):** P − R and A − R on I0; A − R on the interaction; P − S on aligned
minus neutral. **Absolute levels:** each arm's mean U shift against its exact value and its N0 and I0 shifts against 0,
one-sample, with the untrained model's values beside. **Descriptive:** probability shifts. **Mixture (P7,
exploratory):** the ratio of seed means (M25 − S)/(P − S) with a Fieller 95% interval, read only if T2 is a positive
difference: "probability mixture" if the interval contains the exact probability-mixture ratio and not 0.25,
"log-odds dilution" if the reverse, "both inside" or "neither" otherwise. **Checkpoints (P8, exploratory,
unadjusted):** P − R and A − S on U among runs competent at each checkpoint, and the paired 100%-minus-50% change of
P − R.

## 10. Power by simulation

`wf/research/ob/power.py` draws seed-level arm excesses as $f$ times the exact excess plus a seed effect shared by all
arms (cancelled by pairing) and independent arm noise with paired-difference standard deviation $\sigma$; settled
shifts are $\kappa f$ times the arm's exact excess plus noise with standard deviation 0.60 (DR3's settled-retry
contrast); and it applies section 9's rules (4,000 simulations a cell). $\sigma$ is 0.18 nats (DR3's rm1 − r0 on
unsettled probes), 0.45 (B2's settled contrasts) or 1.0 (pessimistic, for OB's sparse signal). Planning uses the B2-like
and pessimistic rows (review finding 8).

Probability of each reading (`notes/research/OB_power.json`; $f$ is the learned fraction, $\kappa$ the settled leak):

| Seed SD | Seeds | $f$ | T1 positive | T3 negative | T4 no difference | F2 positive | F1 positive ($\kappa$ = 0.25) | F1 no difference ($\kappa$ = 0) | P7 "probability mixture" |
|---|---|---|---|---|---|---|---|---|---|
| DR3-like | 6 | 0.6 | 1.00 | 1.00 | 0.75 | 0.83 | 0.09 | 0.01 | 0.56 |
| DR3-like | 6 | 0.3 | 1.00 | 1.00 | 0.75 | 0.26 | 0.03 | 0.01 | 0.17 |
| DR3-like | 8 | 0.6 | 1.00 | 1.00 | 0.89 | 0.97 | 0.13 | 0.01 | 0.74 |
| DR3-like | 8 | 0.3 | 1.00 | 1.00 | 0.89 | 0.43 | 0.04 | 0.01 | 0.26 |
| B2-like | 6 | 0.6 | 0.99 | 1.00 | 0.04 | 0.67 | 0.08 | 0.01 | 0.11 |
| B2-like | 6 | 0.3 | 0.50 | 0.52 | 0.04 | 0.18 | 0.03 | 0.01 | 0.03 |
| B2-like | 8 | 0.6 | 1.00 | 1.00 | 0.07 | 0.89 | 0.13 | 0.01 | 0.17 |
| B2-like | 8 | 0.3 | 0.76 | 0.79 | 0.07 | 0.29 | 0.03 | 0.01 | 0.04 |
| pessimistic | 6 | 0.6 | 0.40 | 0.42 | 0.00 | 0.31 | 0.07 | 0.01 | 0.02 |
| pessimistic | 6 | 0.3 | 0.09 | 0.09 | 0.00 | 0.08 | 0.03 | 0.01 | 0.01 |
| pessimistic | 8 | 0.6 | 0.65 | 0.68 | 0.00 | 0.48 | 0.11 | 0.01 | 0.03 |
| pessimistic | 8 | 0.3 | 0.13 | 0.13 | 0.00 | 0.11 | 0.03 | 0.01 | 0.00 |

With no effect anywhere, no test reads "difference" more than 0.023 of the time in any cell. What this means:

- **Family M's uptake tests** (T1 to T3) are nearly certain at a learned fraction of 0.6 unless the seed spread is
  pessimistic, where 8 seeds give about two in three; at a fraction of 0.3 they need the DR3-like or B2-like spread.
- **T4 "no difference"** (P3) is reachable only with a DR3-like spread (0.75 at 6 seeds, 0.89 at 8); with a B2-like
  spread it reads "not determined" almost always. A positive T4 (a base-rate effect of 0.15 nats) is rarely detected.
- **F2** (the interaction) reads positive with probability 0.67 to 0.97 at a fraction of 0.6 and a DR3-like or B2-like
  spread, less if part of the excess leaks into N0.
- **F1** can show spread only if the leak is large: at $\kappa$ = 0.25 (about 0.3 nats) it is detected about one time in
  eight. "No spread" (F1 no difference) is **almost unreachable** at 8 seeds, because the settled contrast's seed spread
  (0.60, DR3's) gives a 90% half-width near 0.4 nats. So family F's likely readings are "F2 positive, F1 not determined";
  a confirmed absence of spread would need about 25 seeds.
- **P7** reads "probability mixture" in at most three quarters of simulations even at the DR3-like spread and is mostly
  "both inside" otherwise: it is exploratory, as labelled.

Six seeds is the minimum because below it T1 to T3 lose most of their power at the B2-like spread (0.70 at 4 seeds and
a fraction of 0.6).

## 11. Cost

**Tokens.** One seed's 20,000 episodes average 394 tokens (Qwen3 tokenizer; at most 872), against 81 for
DR3's r0 episodes. With length grouping and micro-batches of 16, the padded tokens a step are about 25,269, against
about 5,760 in DR3 (64 sequences of about 90), a ratio of 4.4. Scoring per run: the final evaluation (300 U, 273 N0 (every U item has its N0 partner), 300 I0 and 300 I1 (1,173 items; built from 4,682 worlds),
three lines, two replies), the practice items on the neutral line, and U and N0 at two checkpoints; evaluation prompts
average 360 tokens.

**Estimate.** DR3 measured 0.2855 s a step on an H200 at 5,760 tokens a step (219 s a run with scoring). Scaled by
tokens, an OB run's training takes about 13 minutes; with process start-up and scoring about 17 minutes.
This is likely an upper bound, because DR3's small steps do not fill an H200; the smoke measures it, and the job limits
are set from the measurement.

| Plan | Arms | Seeds | Runs | GPU-hours at the token-scaled estimate |
|---|---|---|---|---|
| CPU stage | none | 2 smoke + 8 main | none | 0 (under 2 hours on 24 cores) |
| Smoke (contrast-blind) | S | 2 (1698, 1699) | 2 | about 0.3 to 0.5 (limit 0:30, so at most 0.5) |
| Minimal: core job | S, P, A, R, plus the untrained model | 8 (at least 6) | 32 | 9 |
| Expanded: core job plus mixture job | adds M25 (parallel job) | 8 (at least 6) | 40 | 11.5 |

The core job runs seeds in order and starts a seed only if all its arms fit in the time left (runs times the longest
measured run times 1.15, plus 2 minutes); the number of seeds is set by throughput, never by data. All jobs have
`--deadline=2026-12-16T21:00:00`; at the token-scaled estimate the core job's 6-seed minimum needs about 8
hours, so it must start by about 13:00 on 16 December; all 8 seeds take about 11 hours, so they fit only if it starts by about 10:00. Both times are in the cluster's time zone; the helper's limits and `--time-min` use the smoke's measurement, not this estimate. Storage: about 65 MB a kept adapter (DR3), so about 2.1 GB
(minimal) or 2.6 GB (expanded), plus about 30 MB of episodes.

## 12. Pipeline

All jobs: `-A coc -q coc-ice`, `--nice=0`, `--deadline=2026-12-16T21:00:00`; GPU jobs `-p ice-gpu
--constraint='[gpu-h100|gpu-h200]'`; CPU jobs `-p ice-cpu`. Code runs from an immutable per-tag checkout
`/storage/ice1/2/1/gmat3/research/OB/exec/<tag>/`; the helper derives the code directory from its own location, and every
job refuses a dirty tree, a HEAD not at a `research-OB-*` tag, or a directory other than `exec/<tag>`. Outputs go to
`/storage/ice1/2/1/gmat3/research/OB/` (`items/`, `data/`, `gates/`, `runs/`, `runs_smoke/`, `analysis/`, `logs/`). Every
run is resumable (a run is complete when its `DONE` marker, written by atomic rename, exists); gate files, item files and
the end records `runs/MAIN_END.<label>` are written atomically. Variables reach jobs as command prefixes
(`VAR=... sbatch --export=ALL`).

| Job | Script | Partition | Depends on | Does |
|---|---|---|---|---|
| OB-cpu | `pace/research/OB_cpu.sbatch` | ice-cpu, 24 cores, 2:00 | none | pinned MiniGrid env if absent; OB tests; item files (hash or fingerprint); episodes for every seed; matching and support reports; CPU gate |
| OB-smoke | `pace/research/OB_smoke.sbatch` | ice-gpu, 0:30 | afterok OB-cpu | 2 S runs, practice items, neutral line only; smoke gate |
| OB-main core | `pace/research/OB_main.sbatch` (`OB_LABEL=core`) | ice-gpu, limit from the smoke | submitted after the smoke gate and approval | untrained model; seeds × S, P, A, R; platform gate; `MAIN_END.core` |
| OB-main mix (expanded) | the same (`OB_LABEL=mix`) | ice-gpu, parallel | as above | seeds × M25; `MAIN_END.mix` |
| OB-analysis | `pace/research/OB_analysis.sbatch` | ice-cpu | afterany the main jobs | metrics, report, SHA256SUMS; refuses until every job in `runs/MAIN_JOBS` has ended |

**Smoke command** (for the coordinator; Claude submits and tags nothing):

```text
C=<commit to freeze>
T=research-OB-design-frozen-2026-12-15
git tag -a $T $C -m "OB design frozen"; git push origin $T
git clone <repository> /storage/ice1/2/1/gmat3/research/OB/exec/$T
git -C /storage/ice1/2/1/gmat3/research/OB/exec/$T checkout $T
MODE=smoke bash /storage/ice1/2/1/gmat3/research/OB/exec/$T/pace/research/OB_submit.sh
```

It submits OB-cpu and OB-smoke (two jobs; the smoke costs at most 0.5 GPU-hours). After the smoke gate passes and the
main run is approved:

```text
MODE=main VERSION=minimal bash /storage/ice1/2/1/gmat3/research/OB/exec/$T/pace/research/OB_submit.sh   # or expanded
```

## 13. What OB can and cannot conclude

**Can.** Whether, in BabyAI transcripts with identical histories and identical visible behaviour, the information
structure of the behaviour policy alone produces and reverses a goal effect on X34 v2's uncertain items, against exact
references from the verified generator (family M: an uptake result); whether that effect reaches X34 v2's settled
failures, where the data carry none, and concentrates where outcomes are uncertain (family F: the bridge to the original
phenomenon); where the untrained model starts; and whether these are present at 25% and 50% of training.

**Cannot.**

- **That natural agent data produce the phenomenon this way.** OB's agents choose their pick-up without regard to the
  goal (a construction that makes visible behaviour identical); real agents are goal-directed, and a goal-directed
  same-information agent is not an arm here. Workstream A's S arm, which was goal-directed, showed an effect that OB
  does not explain.
- **Source inference (Proposition D's mechanism).** The mixture arm's source posterior equals the prior share by
  construction; the theory note's low-dose test probes source inference, OB does not.
- **Base-rate control of the reversal.** T3 (A − S) has no base-rate counterpart of R.
- **Anything about off-the-shelf models' training data,** which is unknown.
- **ALFWorld.** BabyAI is X34 v2's environment, not the one where the phenomenon was first found.
- **Generality across backbones.** One platform (Qwen3-1.7B-Base, recipe D3); OLMo is the follow-up.
- **X34 v2's prompt exactly.** OB drops the notes line's policy clause and reads the two-candidate log-odds of a
  transcript model, not X34 v2's yes/no readout (R2). The clause also told X34 v2's readers that the agent did not turn
  toward X during the unrecorded tail; this cancels in OB's contrasts but makes the untrained model's levels not
  comparable with X34 v2's (review finding 21).
- **Decision-scale consequences.** U items have small reference probabilities (5th to 95th percentile 0.04 to 0.17), so even a 2-nat shift
  rarely crosses 0.5; probability shifts are reported, flips are not read.

## 14. Review responses

One independent methodological review (file paths only), saved verbatim as `review_origin_bridge_2026-12-15.md`:
1 blocking, 7 major and 13 minor findings. Every one is answered below; none was rejected.

| Finding | Response | Where |
|---|---|---|
| 1 (blocking) job limits cannot deliver the seeds; no minimum | Fixed. 8 pre-listed seeds, a minimum of 6: a main job trains nothing unless 6 seeds fit at the smoke's measured run time; the helper sets the limit (all 8) and `--time-min` (6) from the smoke gate; M25 runs in a parallel job; power covers 3 to 8 seeds; seed counts reconciled everywhere | `driver.main`, `OB_submit.sh`, `config.MIN_SEEDS`, `power.SEEDS`, sections 8, 10, 11 |
| 2 (major) primary family not on the phenomenon's estimand | Fixed. A second pre-registered family F (P − R on N0, P − R on the interaction, A − R on N0), Holm within it, with readings that can go against the account ("reversed spread"; "no difference" = no spread) | `analysis.FAMILY_F`, `phenomenon_reading`, sections 0, 7, 9, 13 |
| 3 (major) top row nearly guaranteed; size not scored | Accepted. Family M is labelled manipulation uptake; the learned fraction has a mechanical reading (95% interval over the exact value against 0.3 to 1.0) | `analysis.fraction_reading`, sections 0, 9 |
| 4 (major) mixture cannot test source inference; power | Accepted. P7 renamed (probability mixture against log-odds dilution), exploratory, gated on T2, Fieller interval; M25 moved to the expanded version's parallel job; the status note's concavity sentence corrected | `analysis.fieller`, `summarise`, status note section 1, sections 7, 13 |
| 5 (major) matching gate checks sign, not size | Fixed. Observed pooled coupling must lie within 4 SE of the exact pooled value for every arm; M25's P-source share checked | `matching.exact_coupling`, `verdict` |
| 6 (major) no untrained reference | Fixed. The core job scores the untrained model on every item first; absolute levels against exact values reported with the untrained values; top row reworded | `run.py --base-only`, `driver.main`, `analysis.base_effects`, `summarise` |
| 7 (major) resume fails after resubmission | Fixed. The node-local model path is not part of a run's identity; the fetch record is kept in run_meta | `run.py` |
| 8 (major) sparse coupled signal | Accepted. Coupled share raised (60% never-shown fronts; goal never shown with probability 3/4), coupled pick-ups counted and compared with DR3, the a-priori fraction centred at 0.6 (range 0.3 to 1.0), planning on the B2-like and pessimistic rows | `config`, section 7, 10 |
| 9 (minor) R level used the wrong goal law | Fixed; the test now simulates `draw_task` | `exact.arm_success`, test |
| 10 (minor) length grouping breaks pairing | Fixed: the sort key is the shared history's length | `run.length_grouped_batches` |
| 11 (minor) checkpoint readings | Fixed: unadjusted, competent-only, and a rule for a fall | `analysis.checkpoint_dynamics` |
| 12 (minor) outcome-table gaps, joint reading by hand | Fixed: rows added, `joint_reading()` implemented and tested | `analysis.joint_reading`, section 9 |
| 13 (minor) A − S not base-rate-controlled | Stated | sections 5, 13 |
| 14 (minor) loose, unstratified tolerances | Fixed: stratified by never-shown count and p bin; family-wise bound stated; largest z recorded | `matching` |
| 15 (minor) training support of items | Added a support report (descriptive) to the CPU gate and the design numbers | `matching.support_report`, section 5 |
| 16 (minor) analysis robustness | Fixed: assigned seeds only, skipped runs listed with reasons, platform gate and per-arm competence flags reported | `analysis.analyse`, `summarise`, `main` |
| 17 (minor) hash gate across platforms; partial files | Fixed: atomic item writes, the Python version recorded, and a fingerprint fallback (identical items, references to 6 decimals) | `evalitems`, `driver.cpu_gate` |
| 18 (minor) inconsistent numbers | Fixed: one fraction (0.6) and the evaluation-set ratio throughout | sections 0, 7 |
| 19 (minor) docstring claims an unrun check | Removed | `matching` docstring |
| 20 (minor) smoke previews S only | Stated | section 8 |
| 21 (minor) notes-line clause | Stated | section 13 |

## Appendix: provenance of code copied from other branches

Unchanged copies (byte-identical to the source branch, as the review confirmed by git hash): from
`origin/research/X34-v2-design` at 9688c0e, `wf/research/x34/{__init__,babyai,rules,cues,practice}.py`,
`wf/research/x34v2/{__init__,generator,items}.py`, `wf/research/x1.py` and `notes/research/x34_crossenv_rules.md`. The
house, B2, DR3 and FAM modules are this branch's own (it starts from `origin/research/DR3` at 35904ff).

## Deviations after the freeze

**D1 (2026-12-15, coordinator; tag research-OB-deviation-2026-12-15-D1).** The smoke (job 7755658, H100, 21 min) did
not complete: run S/seed1698 failed with CUDA out-of-memory on all attempts (74 GiB in use of 79.2, 13.5 GiB reserved
by PyTorch but unallocated, a 7.4 GiB allocation refused), i.e. allocator fragmentation at the recipe's memory edge;
run S/seed1699 finished (peak 74.5 GiB) and was not competent (G-unc: mean $L$ on U minus N0 = -0.136 nats, needs at
least 1; G-sep 0.93, G-fail 0.047, G-succ 0.68 passed). The gate therefore read "seed1698: not finished; no smoke run
is competent". D1 sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in `pace/research/OB_common.sh` (allocator
layout only; no numerical, recipe, item, gate or analysis change) and re-runs the smoke as designed: the driver skips
the complete run seed1699 (DONE marker) and runs seed1698 only; the smoke gate is then recomputed over both runs by
the frozen rule (at least one competent). No treatment arm has been trained and no goal-line row exists. The failed
gate file is preserved as `gates/smoke_gate_7755658_failed.json`.

**D2 (2026-12-15, coordinator; after the data; bookkeeping, no rule changed).** The first attempt at D1 (job 7757604)
trained nothing: seed1698's folder held a partial run made at the earlier commit, and the code refuses to mix commits.
The partial folder was moved aside unread as `superseded_smoke_seed1698_partial`, and job 7761193 (H200, 13:47) trained
seed1698 from scratch at D1. The driver then skipped seed1699 for lack of time *before* checking that it was already
finished, so the job's own `gates/smoke_gate.json` lists seed1698 only. The design asks for the gate over both runs.
The frozen `driver.smoke_gate` was therefore run over both finished runs from the checksum-verified archive
(`OB_analysis/smoke_gate_both_runs.json`); its values equal those in the two job gate files, and the verdict is the
same: no competent run. By section 8 nothing else runs. Result: [OB_smoke_result.md](OB_smoke_result.md).
