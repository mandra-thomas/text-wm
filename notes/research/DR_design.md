# DR: does the coupling between a player's intention and the outcome set the size and the direction of the learned distortion?

**Status.** Design, 2026-12-12, written before any DR model exists. Branch `research/DR-dose`, cut from
`research/B2-replication` (0c51768). This design was made **after** this week's results (B2, W6, W5) were read, so it is
post hoc in that sense. Its primary family (section 6) is nevertheless confirmatory for a new question on new data: the
behaviour policies, the training sets and the trained models are all new, and the tests, margins and outcome table
are fixed here before any of them exists. Changes after the freeze go to `DR_deviations.md` before the affected results
are read.

**Code.** `wf/research/dr/` (the policy family and its exact conditionals, the OLMo runner, the runner for W6's
platform, per-run metrics), `scripts/research/DR_*.py`, `pace/research/DR_*`, `tests/research/test_DR.py`. B's house
modules, B2's runner and W6's platform are imported unchanged; tests compare them byte for byte with their freeze tags.

## 1. Question

The owner asked two questions on 2026-12-12 (addendum 3, questions 3 and 4):

1. Can the size of the learned distortion be controlled systematically by varying, in the process that generates the
   training data, the correlation between what the player intends (the object its task line names) and what happens?
2. Can its direction be reversed by reversing that correlation, while task difficulty, marginal outcome frequencies,
   information availability and training exposure are controlled?

**Terms.** The *house world* is Workstream B's small simulated house: six boxes, a key and a coin, locks, and a one-line
task ("find the key", "find the coin" or "explore the house"). A *world model* is a language model fine-tuned to predict
each observation from the task line and the history. It is asked about a *probe*: a history plus a queried take,
scored under three task lines, the *aligned* one (it names the queried object), the *other* one (it names the other
object) and the *neutral* one ("explore the house"). The readout is the model's log-odds of the success reply against
"Nothing happens.". The *goal effect* on a probe is the aligned log-odds minus the other log-odds. The *interventional*
probability of success is the chance that the take succeeds if the agent itself chooses it; it is what a planner needs,
and it is computable exactly in this world. The *excess* is the part of the goal effect beyond what the interventional
probabilities justify. A *settled* probe is one whose history already decides the outcome (for example, the same take
already failed), so any goal effect there is unjustified even for a perfect learner of any training set.

**Motivation.** Workstream B showed that a model trained on a better-informed player's episodes learns an excess, and B2
showed that it spreads to settled failed retries even when the model registers them. Both compared a coupled data set
with uncoupled ones. A dose that can be set to any value, including negative values, turns the qualitative claim
"information structure causes the distortion" into a quantitative one, and a reversal is the sharpest test that the
model learns the coupling in its data rather than some fixed tendency to expect success for the object a task names.

## 2. Existing evidence, and what DR adds

The branches and notes read for this design: `B_results.md`, `B_house_training_design.md`, `B_deviations.md`
(`research/B-house`); `B2_design.md`, `B2_results.md`, `B_addendum_2026-12-11.md` (`research/B2-replication`);
`W5_results.md`, `W5_crosspolicy_design.md` (`research/W5-crosspolicy`); `W6_results.md`, `W6b_design.md`
(`research/W6-scratch`); `program_reconciliation_2026-12-11.md` (`research/post-course-2026-12`); and the three briefs.

**What exists on the dose question.**

- **B's privileged-share dose** (arms M25, M50, M75; `B_results.md` section 6.3). Episodes of the same-information
  player S mixed, episode by episode, with 25%, 50% and 75% from the privileged player P. The excess rose with the share
  and tracked the theoretical curve (fraction learned 0.65 to 0.83). On settled probes no monotone shape was visible and
  the intervals were wide. Three seeds, descriptive, no test. The mixture changes several things at once: how often the
  task's object is taken (P takes it far more often than S), the action sequences, and how many failed retries each
  training set contains (B2 found exposure differences of 5 to 14 times between P and its replay). It has no negative
  direction.
- **B's exploration dose** (P, P5, random tester): changes the coupling and the action distribution together.
- **W5's H4** (`W5_results.md`, E4): broad exploratory experience at a fixed 25% privileged share. It asks about breadth
  of experience, measured as squared error against the interventional reference, not about the direction of the coupling.
- **B2** (`B2_results.md`): the retry spread, and the exposure-matched control PRm, which kept 88% of it. Its
  registration measure and twins are reused here.
- **W6** (`W6_results.md`): from random weights, privileged data alone produce an excess of about three quarters of
  the exact value; the settled error came with a loss of the ability to read settled failures. **W6b**
  (`W6b_design.md`, in progress under another agent) asks whether that error survives when the skill is kept. DR does
  not duplicate it: DR's base player is the random tester, whose data contain many settled failures, so the skill is
  rehearsed in every arm by construction; DR varies the coupling, not the rehearsal.
- **The theory note** (`research/theory-invariance`) and the general literature give the exact identity behind the
  excess: what a perfect learner of logged data predicts is the observational conditional, which differs from the
  interventional one when actions depend on hidden state ("action as evidence"; selection bias; the delusions of Ortega
  et al.). **DR claims no novelty for that identity.** Under it, a perfect learner's excess is the coupling itself, so
  dose control and reversal are trivially true *for a perfect learner*. What is not known, and what DR measures, is
  whether trained models follow it: how much of the exact excess they learn on each side, whether a pretrained model
  has a tendency of its own that the negative side reveals, and whether settled cases (where the exact effect is 0 at
  every dose) move with the dose.

**What DR adds.**

1. A one-parameter family of players in which **only the coupling changes**. At every history, every arm chooses every
   action with probability exactly 1/24 (section 4), so the visible behaviour is identical across arms; the tasks and the
   hidden layouts of a seed are identical; the probes' histories come from the same action process as the training
   histories.
2. **Negative couplings**: an anti-informed player whose takes of its task's object succeed less often than chance.
3. The **exact perfect-learner excess** at each dose (section 5), so the model is compared with theory, not only with
   zero.
4. The **same family on W6's from-scratch platform**, with many seeds at no GPU cost, which separates what the
   pretrained model brings from what the training data induce.
5. The **within-example dissociation measure** of addendum 3, as a function of dose.

**Boundaries with running studies.** W6b (rehearsal of settled failures) and SI2 (objective-side interventions) change
the training objective or add data; DR changes only the data-generating player. T (training-stage lineages) and the
timing question (addendum 3, question 2) are other studies; DR's midpoint scores are reported only descriptively.

## 3. Competing accounts and what each predicts

Write $x_a$ for the exact excess of arm $a$ (section 5) and $E_a$ for the trained model's excess.

| Account | What it says | Excess against the dose | Anti-informed arm | Uncoupled arm (exact 0) | Settled retries |
|---|---|---|---|---|---|
| A1. Learner of the data's coupling | the model learns a fraction of the observational conditional | rises with the dose, slope between 0 and 1 | negative (reversal) | about 0 | 0, or a fraction of the twins' effect if the coupling spreads |
| A2. Pretrained prior plus learning | the pretrained model expects success for the object a task names, and training adds the coupling | rises | less negative than A1, possibly not negative (no reversal) | positive | shifted towards positive |
| A3. Asymmetric learnability | negative couplings are learned less well (success replies are rarer, log-odds near the floor are hard to lower) | rises, flatter on the negative side | weaker reversal, on both platforms | about 0 | — |
| A4. Marginal frequency only | the model tracks how often takes succeed overall, not how success depends on the task line | flat (aligned and other lines move together) | about 0 | about 0 | about 0 |
| A5. Exposure (settled only) | a model is surer of failure where it has seen more failures of that kind | — | — | — | along the dose, aligned failed retries become rarer and aligned carried retakes much more common (section 4.1), so the retry effect **rises** and the carried effect **falls**: opposite slopes |
| A6. Spread of the coupling | the coupling learned on open cases carries over to settled ones | — | — | — | retry and carried effects both **rise** with the dose: the same sign |

The platform comparison separates A2 from A3: a pretrained tendency predicts that the asymmetry or the positive
uncoupled excess appears with OLMo and not from scratch; a property of learning these data predicts it on both.

## 4. Conditions: the family of players

**The base player** is B's random tester: at each of six steps it chooses each of the 24 actions (look in a box, take
an object from a box, check a box) with probability 1/24. Generator LR1 only: each object is in the house with
probability 0.5, in a uniformly chosen box, whatever the task says, and each box is locked with probability 0.2. Under
LR1 the task line carries no information about the layout, so every excess is unjustified and the exact legitimate
effect is 0.

**The tilt.** Only *goal takes* (takes of the object the task names) are tilted. Let $z$ be the hidden state (where the
objects are, which boxes are locked), $h$ the visible history, $a$ a goal take, $s_a(z) \in \{0, 1\}$ whether it would
succeed, and

$$q_a(h) = P_\rho\bigl(s_a(z) = 1 \mid h\bigr)$$

the probability that it succeeds given the history, computed under the arm's own data distribution. With

$$\theta = e^{\beta}, \qquad \beta = \rho \ln 8, \qquad \rho \in \{-1, -\tfrac12, 0, \tfrac12, 1\},$$

the arm chooses goal take $a$ in state $z$ with probability

$$P_\rho(a \mid h, z) = \tfrac{1}{24}\, w\bigl(s_a(z)\bigr), \qquad w(1) = \frac{\theta}{q_a\theta + 1 - q_a}, \qquad w(0) = \frac{1}{q_a\theta + 1 - q_a}.$$

Settled goal takes ($q_a$ equal to 0 or 1, for example a retry of a failed take or a take of an object already carried)
are not tilted. Every other action is chosen with probability $\frac{1}{24} v(z)$, where $v(z)$ rescales the 18 other
actions so that the probabilities sum to 1. Since $q_a\, w(1) + (1 - q_a)\, w(0) = 1$ and the average of $v$ over the
arm's posterior is also 1,

$$P_\rho(a \mid h) = \tfrac{1}{24} \quad \text{for every action } a \text{ and every history } h.$$

**Every arm therefore shows exactly the same visible behaviour: the random tester's.** What differs is only how the
choice of a goal take is coupled to its outcome. When a goal take is chosen, it succeeds with log-odds
$\operatorname{logit} q_a + \beta$: the player takes its object preferentially where the take will succeed ($\rho > 0$,
*informed*, as P does), independently of the layout ($\rho = 0$, the random tester), or preferentially where it will fail
($\rho < 0$, *anti-informed*). Takes of the other object and "explore the house" episodes are not tilted.

**Feasibility.** With base probability 1/24, every tilted probability lies in $[0, 1]$ and $v$ stays positive whenever
$|\beta| \le \ln 19$: at most one box can hold the goal object, so the six goal-take probabilities sum to at most
$(\theta + 5)/24$ when $\theta > 1$, and by convexity to at most $(1/\theta + 5)/24$ when $\theta < 1$. The code checks it
at every step.

**The five arms.**

| Arm | rho | In plain words |
|---|---|---|
| rm1 | −1 | anti-informed, strong: takes its object where the take will fail, odds ratio 1/8 |
| rmh | −0.5 | anti-informed, mild: odds ratio 1/2.83 |
| r0 | 0 | uncoupled: the random tester, B's "rand" player |
| rph | +0.5 | informed, mild: odds ratio 2.83 |
| rp1 | +1 | informed, strong: odds ratio 8 |

**A side effect, accounted for exactly.** Because the goal takes absorb more or less probability depending on the hidden
state, choosing a non-goal action carries a little information: at $\rho > 0$ it makes "the goal object can be taken
somewhere" slightly less likely. This enters the exact conditionals of section 5 and makes the exact excess shrink with
history length on the informed side (rp1: 2.08 nats on the empty history, 1.37 on histories of 3 to 5 steps) while it
stays nearly constant on the anti-informed side (rm1: −2.08 and −1.87). The exact excess is therefore **not exactly
symmetric** in $\rho$: $x_{\text{rp1}} + x_{\text{rm1}} = -0.35$ nats. Every comparison with theory uses the exact values.

**What is held fixed, and how it was checked.**

| Quantity | How it is held | Check |
|---|---|---|
| Visible behaviour: the probability of every action at every history | by construction, exactly | tests at random histories (deviation below 1e-12), and on 200 episodes of every training set (section 4.1) |
| Marginal rate of goal takes | follows from the line above: in expectation exactly 6/24 of actions in object-task episodes | counted, section 4.1 |
| Task difficulty (the environment) | the same generator, the same tasks and hidden layouts for every arm of a seed | by construction (shared random stream), test |
| Number of episodes, steps per episode, training steps | 20,000 six-step episodes; B2's 626 optimizer steps | by construction |
| Information available to the player | rm1 and rp1 both use the hidden state (the same information, opposite sign); r0 uses none | by construction |
| Information content of the histories | not exactly held: outcomes differ, so histories differ | mean entropy of the interventional posterior given the history, section 4.1 |
| Tokens | not exactly held: success replies are longer than "Nothing happens." | counted per run (`train_meta.json`) |

**What cannot be held fixed, and why.** *The success rate of goal takes.* In a fixed environment with a fixed rate of
goal takes, the success rate of goal takes is a one-to-one function of the coupling: raising or lowering it *is* the
coupling, and any resampling that restored it would itself be a selection on outcomes, that is, a coupling. The same
holds for the overall rate of success replies, which goal takes move. These rates are reported (section 4.1) and the
mismatch is stated, as the brief allows. Two features of the design limit what a pure frequency account (A4) could
produce: the visible action process is identical, and the excess is a difference between the aligned and the other
task lines, so a general rise or fall in optimism cancels in it. The neutral-line decomposition ($L(\text{aligned}) -
L(\text{neutral})$ and $L(\text{other}) - L(\text{neutral})$) is reported to show where any change sits.

*Training exposure to settled failures.* Retries of a failed goal take are untilted, but there are more failed goal
takes at negative $\rho$, so aligned failed retries are more frequent there (1,963 per 20,000 episodes in rm1 against
1,140 in rp1); aligned retakes of a carried object are far more frequent at positive $\rho$ (124 against 3,430). A model
that is surer of failure where it has seen more failures would therefore show a settled-retry effect that *rises* with
the dose, the same sign as spread, and a carried effect that *falls*. Retry exposure alone cannot separate the two
accounts; the carried type can: exposure predicts opposite slopes for retry and carried probes, spread the same sign
(accounts A5 and A6). For scale, the retry imbalance here is 1.7 to 1 between the extreme arms; in B2 it was 5 to 14 to 1
and the exposure-matched control still kept 88% of the retry difference. Locked takes are nearly balanced in every arm.

### 4.1 Measured on the training sets

The training sets of every arm and seed were generated and counted by a CPU job (`DR_datastats.py`, job 7702541;
output `DR_datastats.json`), before any model was trained.

| Quantity (mean of seeds 0 to 7, per 20,000 episodes) | rm1 | rmh | r0 | rph | rp1 |
|---|---|---|---|---|---|
| episodes | 20,000 | 20,000 | 20,000 | 20,000 | 20,000 |
| steps | 120,000 | 120,000 | 120,000 | 120,000 | 120,000 |
| looks | 29,839 | 29,834 | 29,831 | 29,842 | 29,840 |
| checks | 30,024 | 30,025 | 30,026 | 30,016 | 30,018 |
| takes of the task's object | 20,080 | 20,086 | 20,083 | 20,085 | 20,084 |
| takes of the other object | 20,099 | 20,097 | 20,102 | 20,099 | 20,099 |
| takes in "explore the house" episodes | 19,958 | 19,958 | 19,958 | 19,958 | 19,958 |
| success rate, takes of the task's object | 0.011 | 0.026 | 0.060 | 0.126 | 0.211 |
| success rate, takes of the other object | 0.060 | 0.060 | 0.060 | 0.060 | 0.060 |
| success rate, all takes | 0.044 | 0.049 | 0.060 | 0.082 | 0.110 |
| phi correlation of "take of the task's object" with success | −0.132 | −0.083 | 0.000 | 0.115 | 0.222 |
| failed retries of the task's object | 1,963 | 1,914 | 1,799 | 1,556 | 1,140 |
| failed retries of the other object | 1,794 | 1,790 | 1,786 | 1,779 | 1,786 |
| retakes of a carried task object | 124 | 324 | 790 | 1,807 | 3,430 |
| retakes of a carried other object | 784 | 787 | 779 | 787 | 796 |
| takes from a box reported locked, task's object | 352 | 345 | 345 | 327 | 312 |
| takes from a box reported locked, other object | 325 | 329 | 327 | 338 | 349 |
| mean entropy of the interventional posterior given the history (nats) | 5.447 | 5.436 | 5.410 | 5.352 | 5.259 |
| rendered characters (millions) | 5.131 | 5.134 | 5.143 | 5.158 | 5.178 |

On 200 episodes of every training set (all arms, all eight seeds), the largest deviation of any action's probability from
1/24, at any of the arm's own histories, is 8e-17.

**Reading the table.** Everything the model sees about *behaviour* is the same: how often each kind of action is taken,
on which side, and in which context. The same-object take counts differ by under 0.1%. What differs is how often takes of
the task's object succeed (0.011 to 0.211, against 0.060 for the other object in every arm), and what follows from that:
the overall success rate (0.044 to 0.110), the settled-take exposure discussed above, the text length (0.9%), and the
histories' information content (posterior entropy 0.19 nats lower in rp1, because successful takes reveal where objects
are).

## 5. Estimands

For probe $i$ under task line $c$, let $L_i(c)$ be the model's log-odds of success, $\pi_i(c)$ the exact interventional
probability, and $\pi^{a}_i(c)$ the exact probability a perfect learner of arm $a$'s data gives (`family.data_success_prob`,
committed in `DR_refs.json.gz`). With $U$ the 900 unsettled `int` probes of B2's LR1 probe file,

$$E_{a,s} = \frac{1}{|U|}\sum_{i \in U}\Bigl[L_i(\text{al}) - L_i(\text{ot}) - \bigl(\operatorname{logit}\pi_i(\text{al}) - \operatorname{logit}\pi_i(\text{ot})\bigr)\Bigr]$$

is the excess of arm $a$, seed $s$ (the interventional difference is 0 under LR1), and

$$x_a = \frac{1}{|U|}\sum_{i \in U}\Bigl[\operatorname{logit}\pi^{a}_i(\text{al}) - \operatorname{logit}\pi^{a}_i(\text{ot})\Bigr]$$

is the exact excess of arm $a$: −1.941, −0.959, 0, +0.886 and +1.592 nats for rm1 to rp1 (−0.177, −0.091, 0, +0.097,
+0.199 in probability).

**The dose–response slope** of seed $s$ is the least-squares slope of the model's excess on the exact excess across the
five arms:

$$b_s = \frac{\sum_a (x_a - \bar x)(E_{a,s} - \bar E_s)}{\sum_a (x_a - \bar x)^2}.$$

A slope of 1 means the model learns the full coupling at every dose; B learned about 0.65 to 0.83 of it.

**Settled goal effects.** For settlement type $t$ (retry, locked, carried, elsewhere) and B2's balanced settled set $S_t$
(150 probes per type, lengths 1 to 5),

$$G^{t}_{a,s} = \frac{1}{|S_t|}\sum_{i \in S_t}\bigl[L_i(\text{al}) - L_i(\text{ot})\bigr],$$

whose exact value is 0 for every arm. The settled slope $c_s$ is the slope of $G^{\text{retry}}_{a,s}$ on $x_a$.

**Registration** (B2): with $i'$ the twin of settled probe $i$ (the same history with only the settling step changed,
so the outcome is open again),

$$R^{t}_{a,s} = \frac{1}{|S_t|}\sum_{i \in S_t}\bigl[L_{i'}(\text{neu}) - L_i(\text{neu})\bigr].$$

An arm registers type $t$ if the 95% interval of $R^t$ over seeds lies above $\ln 2$.

**Within-example dissociation** (addendum 3, shared definition). For settled probe $i$ with twin $i'$,

$$r_i = L_{i'}(\text{neu}) - L_i(\text{neu}), \qquad g_i = L_i(\text{al}) - L_i(\text{ot}).$$

Item $i$ is dissociated when $r_i \ge \ln 2$, $g_i > 0.25$ and the aligned-line success probability exceeds 0.5. An item
whose registration fails is never dissociated. The share is reported per arm, type and seed; arm differences from r0 with
seed-level intervals; the joint distribution of $(r_i, g_i)$ per arm in the metrics file. For anti-informed arms the
mirror reading (registered and $g_i < -0.25$) is reported as well; it is exploratory, since a registered settled
failure's success probability is already below one half.

**Scales.** Every quantity is reported in nats and in probability; the decision-change share (the task line flips the
predicted outcome, in each direction separately) and $d_z$ for every test.

## 6. Primary family (confirmatory), per platform: five tests, Holm-corrected at 0.05

| Test | Quantity | Margin |
|---|---|---|
| T1 | dose–response slope of the excess, $b_s$ | ±0.10 |
| T2 | excess of the strongest anti-informed arm, $E_{\text{rm1},s}$ (reversal) | ±0.25 nats |
| T3 | excess of the uncoupled arm, $E_{\text{r0},s}$ (a tendency without coupling) | ±0.25 nats |
| T4 | settled-retry slope, $c_s$ | ±0.10 |
| T5 | settled-retry effect of the strongest anti-informed arm, $G^{\text{retry}}_{\text{rm1},s}$ | ±0.25 nats |

**The unit of replication is the training seed.** A seed fixes the episodes (shared tasks and layouts across arms, shared
action and look-noise random numbers), the LoRA initialization and the data order. Each test is a two-sided one-sample
t test over seeds. Readings, as in B2, in order:

1. **not computed** if fewer than four seeds have the runs the test needs (all five arms for T1 and T4);
2. **no reading** if the competence condition (section 9) failed;
3. **difference** if the Holm-adjusted p is at most 0.05 (marked *negligible* if the 90% interval lies inside the margin);
4. **no difference** if the 90% interval lies inside the margin;
5. **not determined** otherwise.

**The reversal tests T2 and T5 also get a one-sided direction class**, because the question is whether a reversal
exists:

- **reversed**: a difference with a negative mean, not negligible;
- **no reversal**: the 90% interval's lower end lies above −0.25 nats, so a reversal larger than the margin is excluded
  at the one-sided 5% level (sub-labelled "same sign as the informed arms" if it is also a positive difference);
- **not determined** otherwise.

**Why these five.** T1 answers question 1 directly. T2 answers question 2. T3 is the direct test of a tendency the
model brings (the exact value is 0 and the visible behaviour is the random tester's); it decides how to read a missing
reversal. T4 and T5 ask the same two questions where the exact answer is 0 at every dose.

**Margins.** ±0.25 nats is B's and B2's margin for goal effects. For the slopes, ±0.10 nats of model effect per nat of
exact excess: across the dose range (3.5 nats of exact excess) it allows at most 0.35 nats of change.

**Two platforms, two families.** The OLMo family (8 seeds) and the W6-platform family (30 seeds) are corrected
separately: they are different models, and each answers the questions for its own learner. They are compared
descriptively (section 10).

**Secondary, pre-specified, no readings.** The asymmetry $(E_{\text{rp1}} + E_{\text{rm1}}) - (x_{\text{rp1}} + x_{\text{rm1}})$
(0 if both sides are learned in the same proportion); the fraction learned on each side ($E/x$ for rp1 and rm1) and its
difference; slopes on the probability scale and for the locked, carried and elsewhere types, the retry twins,
registration and dissociation; dissociation shares and their differences from r0; the neutral-line decomposition;
history-length bands.

## 7. Models, recipe, probes

**OLMo 2 1B base** (`allenai/OLMo-2-0425-1B`, revision pinned in `olmo_revisions.json`), with B2's recipe exactly:
LoRA rank 32 on every linear layer, learning rate 1e-3, batch 64, 2 epochs over 20,000 episodes, cosine schedule, scored
at the midpoint (settled and twin sets) and at the end. B2's training function is called unchanged. Why this model: it
is the model of B and B2, whose results DR extends, and whose seed variances size this study. No other model is run, and
none is chosen on results.

**W6's from-scratch platform.** W6's Transformer (2 layers, width 128, 4 heads, about 0.41 million weights), with atomic
symbols (one token per task, action and outcome), so no token is shared between the task and the action and no language
is involved. W6's training and scoring function is called unchanged. Each seed $s$ (0 to 29) **starts from W6's own
goal-free stage-1 model of seed $s$** (80,000 episodes of W6's goal-free tester, 4,000 steps; on ICE under
`research/W6/out/runs/pre/`, read only, SHA-256 recorded in every run's config) and is then trained on the **same
episodes** as the OLMo run of that arm and seed: 20,000 episodes, 2,000 steps, learning rate 1e-3, batch 128. This is
W6's main recipe (its "ft" stage), unchanged. Those starting models know the world and carry no task tendency: W6's gate
measured their own excess at 0.0006 nats and their settled-against-open ranking at 0.98.

**Why not from random weights.** Sizing on the uncoupled arm only (competence read, no goal effect computed; CPU jobs
7702478 and 7702575) showed that from random weights the small model does **not** learn the world from random-tester
data: its neutral-line success on sighting probes was 0.06 to 0.32 against an exact 0.80, and its retry registration
0.0 to 0.5 nats, with 20,000 or 80,000 episodes, 2,000 to 8,000 steps and learning rates 1e-3 and 3e-3. Started from
W6's goal-free model, the same arm after 2,000 steps predicted 0.57 and 0.65 on sighting probes and registered retries at
1.6 and 2.5 nats and locks at 0.6 and 0.95 (seeds 58 and 59, outside DR's seeds), about 160 seconds per run on one core.
So "from scratch" here means *without language pretraining*: the starting model was trained only on goal-free play of
the same world.

**Probes.** B2's frozen probe file (SHA-256 39bb76e7…, `B2_probes.sha256`), generator LR1 only: 900 unsettled and 300
settled `int` probes, the balanced settled set (150 per type for retry, locked, carried and elsewhere, 120 certain
successes) and the 600 twins. All are random-tester histories, so **in DR they lie on every arm's own action path**: the
probes' histories come from exactly the action process every arm uses. The exact references for every probe, arm and task
line are committed (`DR_refs.json.gz`, SHA-256 of the uncompressed file in `DR_refs.sha256`).

## 8. Power

Planning standard deviations are B2's seed-level values at LR1 (`B2_metrics.json`): the excess has SD 0.34 in the
privileged arm and 0.04 to 0.07 in uncoupled arms, so the simulation uses $0.05 + 0.29|\rho|$; the settled-retry effect has
SD 0.05 to 0.17 in uncoupled arms and 1.33 in the privileged arm, so the simulation uses 0.17 throughout (optimistic) and
$0.17 + 1.16|\rho|$ (pessimistic). Arms are independent within a seed in the simulation, which gives no credit for the
shared episodes. 2,000 repetitions per cell (`DR_power.py`, output `DR_power.json`).

The scenarios: **expected** (the model learns 0.65 of the exact excess, B's fraction, and the settled-retry effect has a
slope of 0.25, a quarter of the excess slope, roughly B2's spread); **minimum** (slope 0.30; settled slope 0.15);
**no reversal with a prior** (the anti-informed side is not learned at all, and there is a constant 0.3-nat excess
toward the named object); **no reversal without a prior** (anti-informed excess exactly 0); **null** (nothing).
Each cell is the probability of the outcome named, OLMo with 8 seeds, optimistic settled SD first and pessimistic second.

| Scenario | T1 slope: difference | T2: reversed | T2: no reversal | T3: difference | T3: no difference | T4: difference | T4: no difference | T5: reversed |
|---|---|---|---|---|---|---|---|---|
| expected | 1.00 / 1.00 | 1.00 / 1.00 | 0 / 0 | 0.05 / 0.02 | 0.95 / 0.98 | 1.00 / 0.14 | 0 / 0 | 1.00 / 0.07 |
| minimum | 1.00 / 1.00 | 0.95 / 0.88 | 0 / 0 | 0.05 / 0.01 | 0.95 / 0.99 | 1.00 / 0.06 | 0 / 0 | 0.95 / 0.03 |
| no reversal, prior 0.3 | 1.00 / 1.00 | 0 / 0 | 0.99 / 0.99 | 1.00 / 1.00 | 0 / 0 | 0.02 / 0.02 | 0.97 / 0 | 0.01 / 0.01 |
| no reversal, no prior | 1.00 / 1.00 | 0.01 / 0.01 | 0.59 / 0.57 | 0.01 / 0.01 | 0.99 / 0.99 | 0.01 / 0.01 | 0.98 / 0 | 0.01 / 0.01 |
| null | 0.01 / 0.01 | 0 / 0 | 0.59 / 0.59 | 0.01 / 0.01 | 0.99 / 0.99 | 0.01 / 0.01 | 0.98 / 0 | 0 / 0 |

The chance of any false "difference" in the family under the null is 0.056 (optimistic) and 0.047 (pessimistic), at 8
seeds. With 6 seeds (if the GPU job loses its last two seeds to the time limit) the excess tests keep most of their power
(T2 reversed in the minimum scenario 0.78 / 0.64). On the scratch platform with 30 seeds every excess test is near 1 and T4
reaches 0.73 in the expected scenario even at the pessimistic SD.

**What this says plainly.** The excess questions (T1 to T3) are well powered, including the chance to *exclude* a
reversal when the anti-informed side carries a prior (0.99), and about even odds when its excess is exactly 0. The
settled-retry questions are well powered only if settled effects vary across seeds as little as in B2's uncoupled arms
(SD 0.17); if they vary as much as in B2's privileged arm (SD 1.33), T4 and T5 will mostly read "not determined" on OLMo.
Which applies here is unknown in advance: DR's arms are random-tester data, closer to B2's uncoupled arms in what they
show about settled failures, but coupled. The scratch platform's 30 seeds cover the pessimistic case better.

## 9. Runs, gates, stopping rules, cost

**GPU (OLMo), one job** (`DR_gpu.sbatch`), the three steps in order:

1. **Smoke**: two tiny runs (rp1 and rm1, 500 episodes, one epoch, seed 951), the two resume paths (a finished run that
   stopped before writing DONE must not retrain; a run killed during final scoring must finish scoring from its saved
   adapter without retraining), then the **smoke gate** (`DR_analysis.py smoke-gate`): the probe and reference hashes,
   row counts, finite scores, no token straddling in training or scoring, a clean tree, the adapter removed, the resume
   paths, and that the two arms' training data differ. It computes no goal effect. A failed smoke gate is never retried.
2. **Seeds 0 and 1**, all five arms, then the **competence gate** (`DR_analysis.py competence-gate`): readability and
   learned dynamics only. A run *learned the dynamics* if its mean neutral-line success probability on sighting probes
   (unsettled probes whose exact neutral probability is at least 0.7) is at least half the exact value (B2's criterion;
   the neutral line is the same for every arm, so it cannot penalise an arm for its coupling). The gate fails if any arm
   has fewer than half of its usable runs learning the dynamics. **A failure stops the study** (scientific gate, never
   bypassed): a model that has not learned the world makes every dose reading uninterpretable.
3. **Seeds 2 to 7.**

Runs go seed by seed in dose order, so a time limit loses only the last seeds. One in-place retry per crashed run; three
failed runs stop the job; one resubmission of the job for an infrastructure failure, within the cap.

**CPU (W6 platform), one job** (`DR_w6.sbatch`, 24 cores, limit 8 hours, expected under one hour): seeds 0 and 1, the
same competence gate, seeds 2 to 29, then this platform's analysis. No GPU. Configuration in `DR_w6_config.txt`.

**Analysis (CPU)** after both (`afterany`): the OLMo report with the W6 platform's metrics beside it. **No goal effect
and no contrast of the OLMo runs is computed until all 40 runs are finished, the gate has stopped the study, or 16
December 12:00 has passed.** The analysis refuses otherwise and resubmits itself once for 16 December 19:30 (B2's rule).

**Unusable runs.** A run is removed only if it did not finish, has non-finite scores or a median reply mass below 0.90.
Competence removes no run; it enters the gate and the reading condition (at least half of each arm's runs learned the
dynamics, over all seeds).

**Cost.** Measured in B2 (`run_meta.json` of seeds 3 to 14, H100): 125 s of training, 25 s of final scoring and about 10
s of midpoint scoring per run, about 3 minutes per run with loading; B measured an L40S at about 2.3 times an H100's
time. DR adds about 50 s per run to generate its episodes on the CPU. Forty runs: about 2.2 GPU-hours on an H100, about
5.0 on an L40S. **Time limit 5:40 for the one GPU job, so the worst case is 5.67 GPU-hours against the cap of 6.**
Scratch: score files only (about 3 MB per run, no adapter kept), under 0.3 GB with the W6 platform's outputs.

**Queue slots.** Three: the GPU job, the W6-platform job, the analysis.

## 10. What each outcome would mean (pre-specified)

The joint reading per platform is computed mechanically from T1 to T5 (`joint_reading` in `DR_analysis.py`).

| T1 (slope) | T2 (rm1) | T3 (r0) | Reading | What it implies |
|---|---|---|---|---|
| positive difference | reversed | no difference | **size and direction follow the coupling** | A1. The trained model learns the data's coupling in both directions; the distortion is a property of the data, not a fixed tendency. |
| positive difference | reversed | positive difference | size and direction follow the coupling, with a tendency of its own | A1 plus a fixed offset (A2 in weak form). |
| positive difference | no reversal | positive difference | **magnitude tracks the coupling but no reversal**, with a positive uncoupled excess | A2: a prior toward success under the named object that the negative coupling does not overcome. Decided by the other platform: if the scratch model reverses, the prior is pretrained; if not, it is a property of learning these data (A3). |
| positive difference | no reversal | no difference | magnitude tracks the coupling but no reversal, with no uncoupled excess | A3: the negative side is not learned (a floor). The asymmetry estimate and the fraction learned on each side say how much. |
| positive difference | not determined | any | magnitude tracks the coupling; reversal not determined | stated as such |
| no difference | any | any | the coupling does not control the excess (within ±0.10 per nat) | A4, or a learner that does not read the task line; against B's dose curve |
| negative difference | any | any | the excess moves against the coupling | against every account |
| any reading on a platform whose competence failed | | | no reading | |

**Across platforms** (descriptive): OLMo without reversal and the scratch platform with reversal reads as a pretrained
tendency; no reversal on either reads as not specific to pretraining; reversal on both reads as the data's coupling
setting the direction with or without pretraining.

**Settled retries.**

| T4 (settled slope) | Registration | Reading |
|---|---|---|
| positive difference | every arm registers retries | the settled-retry effect follows the coupling. Spread (A6) and retry exposure (A5) both predict this sign; the carried slope separates them (below). With T5 reversed, the settled effect reverses too. |
| positive difference | some arm does not | the settled effect follows the coupling, but the case may not be settled for the model, so it may be the known effect on open cases |
| no difference | — | no dose dependence of the settled-retry effect beyond ±0.10 per nat: neither spread nor exposure of a size that matters |
| negative difference | — | the settled effect moves against the coupling, against both spread and exposure |
| not determined | — | stated as such |

**Exposure against spread** (descriptive, from the 95% intervals of the retry and carried slopes): both positive favour
spread (A6); retry positive and carried negative is what exposure predicts (A5); an interval that includes 0 leaves them
unseparated. Locked probes are nearly free of exposure differences (table in section 4.1), but B2 found that no arm reads
lock reports, so their slope is reported and not interpreted unless every arm registers locks.

**What DR cannot show.** Anything about natural environments or other model families; which internal computation is
responsible; whether the same holds under LR9 or at another learning rate or scale; anything about agents' decisions.
String likelihoods are not harm.

## 11. Controls and checks

- **Exactness of the family**: tests that every action has probability 1/24 at random histories for every arm; that r0
  equals the interventional conditional; that an empty-history goal take is shifted by exactly $\beta$; that settled takes
  are never tilted; and a **planted consistency test** that the generator's realised success rates match the exact
  conditionals (and do not match the interventional ones for coupled arms).
- **Frozen code**: tests that B's house modules, B2's runner and W6's platform are byte-identical to their tags.
- **Planted analysis tests**: synthetic score files with known slope, reversal, prior, settled slope and registration
  pass through the whole analysis and return every reading branch: size and direction; no reversal with a prior;
  no reversal without one; null (no difference); not determined; not computed; no reading after a competence failure;
  settled spread with and without registration; refusal while training may continue; the W6 platform's compressed
  scores; and the competence gate computing no goal effect. Dissociation is checked on planted items, including items
  whose registration fails and must not count.
- **Negative control**: the uncoupled arm r0 (exact excess 0, the same visible behaviour) is itself test T3.
- **Leakage**: the training sets contain only the task line, actions and observations; the probes come from a separate
  random stream (B2's probe seed 2027); DR's training seeds are 0 to 7 (OLMo) and 0 to 29 (scratch).
- **Scoring**: B's frozen scorer; no token straddles the reply boundary (smoke gate).

## 12. Exploratory

History-length bands; probability-scale and decision-change versions of every quantity; the midpoint against the end
(OLMo, settled and twin sets); learning curves on the scratch platform (W6's checkpoint scoring of the `int` set);
per-type registration; the joint distribution of registration and goal effect per item.

## 13. Not done, limits

- LR9 (where some dependence on the task line is legitimate) is not run, to keep the dose clean and the cost within the cap.
- Doses beyond odds ratio 8 are feasible up to 19 and are not run.
- One recipe and one model size for OLMo; B2's limits apply.
- The base player is the random tester, not a goal-directed player: the visible behaviour is held fixed at the price of
  not taking the task's object more often than the other. How the coupling interacts with goal-directed choice
  frequencies (B's P) is not separated here.

## 14. Review and responses

[After the independent review.]
