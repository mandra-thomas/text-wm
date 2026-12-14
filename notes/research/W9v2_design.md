# W9 v2: iterated learning in the multistep house, regime classification, and a neural feedback loop

**Status (2026-12-15: CPU results in section 6.4; deviation D1 in section 11).** Exploratory, workstream 6. Nothing here is
confirmatory, and the near-term publication does not depend on it. CPU code, tests, CPU experiments and a GPU pipeline that has not been run on the cluster. No job was
submitted; the coordinator submits, after the owner's approval, with the commands of section 8.

**Branch.** `research/W9-iterated-v2`, cut from `research/theory-agent-experience` at 8c51b4a (the reduced theory,
`iterated_learning_dynamics.md` sections 1 to 6, and its exact house port `wf/research/theory_ae/house_loop.py`), with
`research/W9-iterated` merged (W9's infrastructure `wf/research/iterated/`, identical on both branches). W6's
from-scratch model (`wf/research/w6/`) is copied unchanged from `research/DR3p`.

## 0. Summary in plain words

A world model predicts whether an action will succeed. An agent plans with it, the agent's experience trains the next
world model, and so on. W9 asks what this loop does to the model's errors over many rounds. Earlier work answered it in
a reduced world of independent decision situations (the theory note) and in the house with an exact, infinitely
data-rich learner (theory note, section 6). This version moves the question into the multistep house with the parts
that the reduced world left out:

- **Policy-dependent visitation.** In the house the planner decides whether to look into a box or take from it, so the
  situations the agent reaches, and therefore the situations it collects data on, depend on the current model.
- **Endogenous collection.** Each round's data come from the agent driven by the previous round's model.
- **Finite samples.** A learner that counts outcomes in a finite number of episodes per round, beside the exact
  (population) learner.
- **A neural feedback loop.** A small learned world model (W6's from-scratch transformer, or OLMo-2 1B with LoRA as in
  B and B2) retrained each round on its own planner's experience. Code and cluster scripts only; not yet run.

It also fixes what the dynamical words mean. **Correction**, **amplification**, **lock-in**, **preservation**,
**oscillation**, **bistability** and **drift** are given operational definitions on a trajectory of errors (section 5),
and a classifier implements them. The classifier was checked on trajectories built to show each regime, and on the
reduced theory's own scenarios, before it was applied to any house run.

## 1. Setup

### 1.1 The house

B's house (`wf/research/house/world.py`): six boxes, a key and a coin, each hidden with probability 0.5 under the
generator **LR1** (the task line carries no information about where things are), boxes locked with probability 0.2,
looks miss an object with probability 0.3. Twenty-four actions: look into, take an object from, or check a box. A task
line names the key, the coin, or neither ("explore the house"). Episodes have six steps. Every exact probability is
computable by enumerating the 3,136 hidden states.

### 1.2 The loop

Round $k$ has a collector $\pi_k$, data $D_k$ and a predictor $q_k$. The start predictor $q_{-1}$ is the exact
interventional predictor, possibly with a **planted error**: the log-odds of every take of the task-named object
shifted by $c$ nats (settled takes, whose exact probability is 0 or 1, are left exact). Then, for $k = 0, 1, \dots$,

$$\pi_k = \Pi(q_{k-1}), \qquad D_k \sim \pi_k \text{ in the real house}, \qquad q_k = \mathcal{A}(D_0, \dots, D_k).$$

The **frozen** control keeps $\pi_k = \Pi(q_{-1})$ in every round: the predictor is retrained but nothing feeds back.
Its round-to-round spread is the noise floor of a configuration (W9 specification, section 5.5).

## 2. What is new relative to W9 and the theory note

W9's version-2 specification and infrastructure stay valid and are reused: its round loop is not used for the CPU
experiments (they need no per-round pickles), but its exact references, collectors, probes, evaluation functions and
learners are. The theory note's exact house port used one learner (exact, fresh data), one planner (W9's soft rule),
and mixed collectors only. Version 2 adds the planners, collectors and learners below, a measure of decision-relevant
error, a measure of support (how much data the collector puts where it matters), a deployment value, the regime
classifier and the neural loop.

## 3. Planners and collectors (`wf/research/iterated/planners.py`)

**Planners** turn a predictor into decisions. Both read only the history and the predictor.

- **Soft** (W9's rule): for a task naming an object not yet carried, choose among the six takes of that object with
  weight $\exp(\hat p / 0.05)$ each and looking into an unopened box with weight $\exp(0.2 / 0.05)$ in total. A small
  prediction error changes behaviour a little.
- **Threshold** (W8's commit rule without the step budget): take from the box with the highest $\hat p$ if it is at
  least 0.5 (ties: lowest box); otherwise look into the lowest-numbered unopened box; if all have been opened, take
  from the best box. A pessimistic predictor can stop this planner from ever trying a take, which is the lock-in channel
  of the theory note.

Otherwise (explore task, object carried) both act as B's same-information player.

**Collectors** add exploration and, optionally, a privileged component that sees the hidden layout. With probability
$\varepsilon$ (exploration) the action is uniformly random. Otherwise, with probability $\lambda$, the privileged
component chooses, and otherwise the planner. The privileged component is either **informed** (B's privileged player:
it takes where it knows the object can be taken) or **anti-informed** (it takes the object from a box where the take
would fail; defined in `house_loop.py`). So $\lambda = 0$ is the **same-information** collector, $\lambda = 1$ the
**privileged** collector (its choices then do not depend on the predictor at all), and $\lambda = 0.5$ the **mixed**
collector. Every collector reports its exact action probabilities, so the exact logged conditional of its data and the
expected number of times it visits any history are computable.

## 4. Learners (`wf/research/iterated/learners.py`)

A **cell** is a task line, a history and a queried take. Both learners implement the reduced theory's update cell by
cell. With $n_r$ the number of times round $r$'s data contain the cell, $s_r$ the share of those takes that succeeded,
$\rho$ the retention, $A$ a prior pseudo-count and $q_{-1}$ the start predictor (the prior's centre),

$$C_k = \sum_{r \le k} \rho^{\,k-r}\, n_r, \qquad S_k = \sum_{r \le k} \rho^{\,k-r}\, n_r s_r, \qquad q_k = \frac{S_k + A\, q_{-1}}{C_k + A}.$$

Retention $\rho = 0$ trains each round on its own data only (**fresh**); $\rho = 1$ keeps all data (**kept**). Where a
cell has neither data nor prior ($C_k + A = 0$), the previous prediction is kept, as in the theory note ("not
retrained").

The prior's centre is the start predictor unless a configuration names a fixed centre (`prior_shift`; block B uses a
centre 3 nats pessimistic for every start, as the theory's prior-induced bistability requires a centre that does not
move with the start; review finding 3).

- The **population learner** uses the exact expectations: $n_r$ is $N$ times the probability that round $r$'s collector
  produces that history and chooses that take, and $s_r$ the exact logged success. It has no sampling noise. With
  $\rho = 0$ and $A = 0$ it equals W9's exact learner wherever the history has positive probability (tested). It keys on
  the full history, so with a prior its long-history cells hold few expected observations; it is used without a prior.
- The **sample learner** counts the takes in the sampled episodes. Keyed on the full history it is degenerate in the
  house (almost every history of three or more steps is new, so almost every cell falls back to the start predictor);
  the experiments use the **summary** key (`world._know_key`: boxes looked into, where objects were seen, failed takes,
  checked boxes, carried objects). That learner pools histories with the same summary: it generalises, and it can be
  biased where pooled histories differ (for example in how often a box was looked into).

## 5. Regimes: operational definitions and classifier (`wf/research/iterated/regimes.py`)

Version 2. Version 1 (commit 7b9f2e8) was revised after the independent review (findings 3 to 8 and 15) before any
house run was classified; section 10 lists the changes.

### 5.1 In plain words

A run gives a sequence of signed errors: the start predictor's error $x_0$, the error after one round $x_1$, and so on.
Every judgement compares the late rounds with $x_1$, the error after one update, because the question is what repeated
updating adds to a single update (W9's "keeps updating against updated once"). What happened between $x_0$ and $x_1$ is
reported separately as the first-update change.

- **Correction:** repeated updating removes the error, or shrinks it below its one-update size by more than the noise
  allows; also the case where the first update removed the planted error and later rounds keep it removed ("first
  update").
- **Amplification:** the error ends larger than its one-update size by more than the noise allows. "Regrowth" if it
  grows back after the first update without exceeding the start.
- **Lock-in:** the error stays at its one-update value, and the collector no longer produces data where the error is
  (support at most 0.25 of what a correct loop would collect).
- **Preservation:** the error stays at its one-update value while data keep arriving (the error is in the data, as
  with a privileged collector).
- **Oscillation:** the late values repeat with period 2 or 3, with a swing above twice the margin that does not die
  out within the window (a damped alternation is not an oscillation).
- **Accurate:** no error beyond the margin at the start, after one update, late, or in between.
- **Drift:** replicate runs of one configuration and start, differing only in their sampled data, end far apart
  (their spread is more than three times what the noise of a late mean allows). A single run cannot show drift.
- **Bistability:** a property of a configuration run from several starts. The late values form two or more groups,
  and at least two of the groups are attracting: each collects runs from starts that were far apart. One attracting
  group beside start-anchored values (a planner that never explores, started on both sides of its threshold) is not
  bistability.

### 5.2 Definitions

Two noise scales come from the configuration's frozen-policy runs (both 0 for the exact learner): $\sigma$, the
standard deviation of the error over rounds 1 to the end within a frozen run (the noise of a late value), and
$\sigma_1$, the noise of the one-update value $x_1$, which is a fit to one round's data. Because round 0 has no earlier
data, $x_1$ is the same kind of fit with or without retention, so $\sigma_1$ is taken from the fresh-data frozen runs of
the same collector, planner and exploration (review finding 6). With $L$ the mean of the last four values, the two
thresholds are

$$\delta = \max(0.25,\ 2.5\,\sigma), \qquad \delta_c = \max\!\left(0.25,\ 2.5\sqrt{\sigma_1^2 + \sigma^2/4}\right),$$

where 0.25 nats is B's equivalence margin; $\delta$ judges single values and $\delta_c$ judges the change from $x_1$ to
$L$. A run is **settled** if its last four values span at most $2\delta$ and their least-squares slope times three is
at most $1.5\,\delta$. Oscillation is checked first, on the last six values (all but $x_0$ when the run is shorter):
they span more than $2\delta$; for period $p = 2$ or $3$ the root mean square of $x_{t+p} - x_t$ is at most half that
of $x_{t+1} - x_t$; and the mean absolute step in the second half of the window is above $\delta$ and at least that of
the first half minus $\delta$. For a settled run (sizes are absolute values):

| Label | Condition |
|---|---|
| accurate | start, one-update value and late mean within δ, and every later value within 2δ |
| correction, full | late mean within δ, one-update value outside δ |
| correction, first update | late mean and one-update value within δ, start outside δ |
| correction, partial | late mean outside δ and smaller than the one-update value by more than δ_c |
| amplification | late mean larger than the one-update value by more than δ_c ("regrowth" if not larger than the start plus δ) |
| lock-in | late mean outside δ and within δ_c of the one-update value; late support at most 0.25 |
| preservation | as lock-in, but late support above 0.25 or not available |
| drift (sign change) | anything else: the late mean has the one-update value's size but the other sign |

An unsettled, non-oscillating run is an ongoing amplification (or correction) if its size at the end exceeds (or falls
below) the one-update size by more than $\delta_c$, and the size is monotone over the last six values (Spearman
correlation with time, average ranks, at least 0.85; for amplification the late mean must also exceed the one-update
size by $\delta_c$); otherwise drift. A run needs at least seven values ($x_0$ and six rounds); a shorter one is
undetermined (review finding 1; the LoRA plans have six rounds, the CPU blocks ten, the tiny plans eight).

For a configuration, the late means of settled, non-oscillating runs are sorted and split where consecutive values
differ by more than $2\delta$. A group is attracting if it holds runs from two or more starts whose $x_0$ differ by more
than $2\delta$. Two or more attracting groups make the configuration **bistable** ("noise-switched" if one start's seeds
fall in different groups). Otherwise, if at least half of the starts with three or more replicate seeds have late
means whose standard deviation exceeds $\max(0.25, 1.5\,\sigma)$, the configuration **drifts**. Otherwise its label is
the one shared by at least 60% of its runs, else "mixed". All thresholds are the `Params` defaults.

### 5.3 Validation: planted dynamics, near misses, the reduced theory

`scripts/research/W9v2_validate_classifier.py` (output `W9v2_analysis/W9v2_classifier_validation.json`, 200 random
seeds per cell). **Planted regimes** (`regimes.planted_runs`): contraction toward zero from four starts (correction),
geometric growth to a bound (amplification), a constant error with no data and zero support (lock-in), a constant bias
in the data from two starts (preservation), period-2 and period-3 cycles (oscillation), a two-basin map that halves the
distance to its basin's stable point each round, started twice in each basin (bistability), zero error (accurate) and
six random walks whose step equals the frozen-control noise (drift). Retraining noise of standard deviation 0, 0.1 and
0.2 nats is added to every retrained value and passed to the classifier as both noise scales. The share of runs
(configurations for bistability and drift) given the planted label, at the run lengths actually used:

| Values per run, noise | correction | amplification | lock-in | preservation | oscillation | accurate | bistability | drift |
|---|---|---|---|---|---|---|---|---|
| 7, none | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.74 |
| 7, 0.1 | 0.94 | 0.96 | 1.00 | 0.99 | 0.93 | 0.99 | 0.78 | 0.70 |
| 7, 0.2 | 0.98 | 0.91 | 1.00 | 0.99 | 0.88 | 0.98 | 0.90 | 0.70 |
| 9, none | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.90 |
| 9, 0.1 | 0.97 | 0.96 | 1.00 | 1.00 | 0.96 | 0.98 | 0.94 | 0.86 |
| 9, 0.2 | 0.98 | 0.97 | 1.00 | 0.98 | 0.91 | 0.99 | 0.98 | 0.86 |
| 11, none | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.95 |
| 11, 0.1 | 0.99 | 0.99 | 1.00 | 0.99 | 0.91 | 0.99 | 0.93 | 0.92 |
| 11, 0.2 | 0.99 | 0.97 | 1.00 | 0.99 | 0.88 | 0.96 | 0.93 | 0.94 |

The false-positive rate of every label (the share of runs of the other planted regimes given that label) is at most
0.033; the largest are "drift" (up to 0.033) and "accurate" (up to 0.02, almost all from undetected drift sets). No
planted run of another regime was called oscillation, amplification, lock-in or bistability at a rate above 0.01.

**Near misses** (`regimes.near_misses`), each with the labels it must or must not receive: an alternation damping by a
factor 0.8 per round (must not be oscillation), a correction completed by the first update (must be correction), a
first-update correction followed by regrowth to +2 nats (must be amplification), a slow contraction by 0.85 per round
(must be correction), a one-update error that changes sign and stays (must not be preservation, lock-in or accurate),
and a never-exploring planner started on both sides of its threshold (must not be bistability). The share respecting
its constraint is at least 0.96 in every cell except the damped alternation under noise 0.2 at 9 and 11 values (0.82
and 0.75; the noise then makes the decaying swing look sustained) and under noise 0.1 at 11 values (0.94).

**The reduced theory's scenarios** (`regimes.theory_runs`, from `wf/research/theory_ae/iterated.py`, from round 0 with
no warm-up) are recovered at 6, 8 and 10 rounds: S1 without exploration (lock-in), S1 with exploration and replay
(correction; at 6 rounds one of the two runs still reads as lock-in, because below the threshold it corrects at a rate of
0.947 per round, and the configuration is "mixed"), S2 (preservation of the one-round logged bias), the coarse-learner
cycle S3 and the sharp informed cycle S7s (oscillation), S6 (amplification), and prior-induced bistability with the
S4/S5 mechanism. The last uses values chosen so that the two fixed points are far apart in nats (true success 0.8,
threshold 0.5, prior 100 pseudo-counts at 0.3, exploration 0.01, fixed points 0.345 and 0.755); the theory note's own
S4 values put its fixed points 0.33 nats apart, less than twice the margin, so by these definitions S4 itself would not
count. S3 with retention 2000 cycles with period 3 but an amplitude of 0.34 nats, below twice the margin, and is not
counted as oscillation by design. S1 without exploration started on both sides of the threshold is correctly not
called bistable. Tests: `tests/research/test_W9v2.py`.

**What the validation does not show.** The planted maps are simple and the noise is Gaussian and independent across
rounds; a learner's real noise is neither. Drift is the weakest label (0.70 to 0.95 recall), and short runs (7 values)
lose some bistability (0.78 at noise 0.1). A label is a description of a run against these thresholds, not a test.

## 6. CPU experiments in the house (`scripts/research/W9v2_house_cpu.py`)

### 6.1 Measures

All on fixed sets built once (`house_dynamics.Fixed`, generator LR1):

- **Error on seen cells** (primary): the mean log-odds error of the predictor, against the exact interventional
  probability, over the goal takes at 40 decision points where the goal object has been seen in a box and not yet
  tried there (only the take from that box counts as a seen cell). These are the decisions where a correct planner
  takes; the panel's decision points come from a reference collector (soft planner on the exact predictor, exploration
  0.2), so the panel does not change with the configuration. Probabilities are clipped to $[10^{-4}, 1-10^{-4}]$.
- **Error on all panel cells**: the same over every goal take at those 40 and at 40 other decision points.
- **Excess on probes**: W9's task-effect excess on 120 fixed probes (the quantity of W9 and of the theory note's
  section 6).
- **Support** (revised after review finding 9): for the sample and neural learners, the number of seen-situation takes
  in round $k$'s episodes (takes of the task-named object from a box in which a look reported it, from which it has not
  been tried and which no check reported locked), divided by the number in $N$ fixed episodes of the same collector
  driven by the exact predictor. It counts situations, not exact histories, so it is defined for every collector,
  including planners that never explore. For the exact learner, the exact expected mass on the seen cells over the
  reference mass. Missing (not a number) when the reference has none.
- **Deployment value and regret**: the share of 300 fixed goal episodes in which a same-information agent with no
  exploration, planning on $q_k$, obtains the goal, and its shortfall against the exact predictor.
- **Collector behaviour**: goal obtained, goal takes per episode, the same-information share of goal takes, boxes
  looked into before the first goal take, logged success of goal takes.

### 6.2 Blocks

All with $N = 1{,}000$ episodes per round unless stated, the summary-key sample learner unless stated, ten rounds.

| Block | What varies | Runs |
|---|---|---|
| A, factorial | collector (same-information, privileged, mixed informed, mixed anti-informed) × planner (soft, threshold) × exploration (0, 0.2) × retention (fresh, kept) × start (exact, pessimistic by 3 nats) × 2 seeds; plus a frozen control per configuration for 2 seeds | 128 + 64 |
| B, prior | same-information collector, exploration 0.05, prior of 20 pseudo-counts centred on a fixed predictor 3 nats pessimistic (the same for every start), planner × retention × start (−3, −1.5, 0, +1.5) × 2 seeds; plus frozen controls for 2 seeds | 32 + 8 |
| C, sample size | soft planner, exploration 0.2, fresh, exact start; collector (same-information, mixed informed, mixed anti-informed) × N 200 × 3 seeds; plus frozen controls | 9 + 9 |
| D, exact learner | the population learner, six rounds (seven values, the minimum): threshold same-information without exploration from −3 and −1.5, with exploration 0.05 from −3; soft with mixed anti-informed, mixed informed and privileged collectors from the exact start | 6 |

**Scope cut before the grid ran (2026-12-14, evening).** The machine was shared with other sessions' jobs and ran
about ten times slower than when the code was timed. Before any run of the revised commit was read, the frozen controls
of blocks A and B were cut from three seeds to two (the noise of the one-update value now comes from within-run spread
of the fresh-data frozen runs, nine values per run, so the third seed was not needed for it), and block C's
N = 5,000 arm was dropped (it is still in the script's history at faf04a8 and costs about five times a block A run).
Two performance changes were made at the same time, neither changing what is computed: actions are drawn by inverse
cumulative probability instead of `Generator.choice` (the random streams therefore differ from earlier timing runs),
and a learner with all data kept goes straight to the start predictor for a cell that has never had data. Seven runs
made at faf04a8 before the cut were deleted unread.

### 6.3 Predictions

**Version 1** was committed with the code at 7b9f2e8 (pushed) before any configuration was run. A first grid run was
started at that commit and stopped by hand after 94 of its 274 runs, when the review arrived; its outputs were moved
aside (`runs_mock/W9v2_cpu_aborted_7b9f2e8/`, not committed) without being read, and every run was repeated at the
revised commit. Only its progress lines (run times) were seen.

**Version 2**, written after the review and before any result: the code is `analysis.predicted()` and
`analysis.predicted_family()`. Each prediction is the set of labels the reduced theory allows for the primary measure.

1. **Privileged collector:** preservation, from any start. Its choices do not depend on the predictor, so every
   round's data carry the same logged bias (theory S2). Unchanged.
2. **Mixed anti-informed collector:** amplification from the exact start (theory S6, and the post hoc soft-rule start
   of the house port). From the pessimistic start the first round already lands near the most biased point, so
   preservation or lock-in; version 2 also allows amplification there, because the error is now judged against the
   one-update value, which may still lie above the most biased point.
3. **Mixed informed collector:** oscillation with the threshold planner and fresh data (the sharp-rule cycle S7s);
   preservation with the soft planner (damped to a biased fixed point, S7) or with kept data (retention stabilises,
   S7r). Unchanged.
4. **Same-information collector, no prior:** from the exact start, accurate or preservation (an exact learner has no
   error; a pooling learner may keep a bias, which the theory bounds and does not grow); drift is also allowed at
   $N = 200$. From the pessimistic start, correction (now including "first update"), except lock-in for the threshold
   planner without exploration (theory S1). Unchanged.
5. **Same-information collector with a fixed pessimistic prior** (block B, revised with the block): with the threshold
   planner and fresh data, the pessimistic starts lock in and the others end near the truth (accurate, preservation of
   a small prior-induced bias, or correction), so the configuration is **bistable** (S4/S5). With kept data the
   explored data accumulate and outweigh the prior, so the pessimistic starts may correct slowly (lock-in or
   correction), and no bistability is predicted. The soft planner keeps taking, so its pessimistic starts correct and
   it is not bistable.
6. **Exact learner** (block D): lock-in for the threshold planner without exploration, correction with exploration
   0.05, amplification for the mixed anti-informed collector, preservation for the mixed informed and the privileged
   collectors. Unchanged.

**Disclosed before the predictions were written.** Two timing runs of three rounds were read while the code was being
written. In the same-information, soft, exploration 0.2 configuration with the summary learner and the exact start, the
error on seen cells was +0.59, +0.78 and +0.98 nats in rounds 0 to 2. In the same configuration with the mixed
anti-informed collector it was 0.00, 0.00 and +0.59. Prediction 4 was nevertheless written from the theory (no
growth), and is tested as written.

### 6.4 Results

All runs at a4b31ea (blocks A to C; 250 runs) and 8e45bce (block D, rerun after the support fix of section 6.1; the six
earlier block D outputs were set aside and are not used). Outputs: `W9v2_analysis/W9v2_cpu_metrics.json` (every run's
trajectories and labels) and `W9v2_analysis/W9v2_cpu_report.md` (one row per configuration and start); SHA256SUMS in
the same folder. Reproduce with `python scripts/research/W9v2_house_cpu.py run` then `analyse`.

**In plain words.** The predictions written before the runs held where the mechanism is simple: a planner that never
tries an action, or a prior it never gets data against, keeps a planted pessimistic error (lock-in), and the exact
learner with any exploration removes it in one update (correction). For the sampled learner a planted error was often
kept even with exploration. The predictions failed where the theory's one-dimensional picture leaves out what the
house adds: the pooling learner's own optimism on seen cells tends to grow instead of staying put (not established at
these thresholds); the mixed informed collector did not oscillate but swung pessimistic in some seeds; the privileged
collector without exploration never takes in the seen situations; and the fixed pessimistic prior overwhelmed the
data, so there was no bistability. The deployed agent's regret moved little except with the mixed informed collector.
A fifth of the configuration-and-start rows are "mixed" because their two seeds disagree: two seeds are too few to
label noisy sample-learner dynamics.

**Agreement with the predictions.** Per configuration and start, the label fell inside the predicted set in 35 of 89
rows (block A 22 of 64, block B 8 of 16, block C 1 of 3, block D 4 of 6). The labels of the 89 rows were preservation
24, lock-in 21, mixed (seeds disagreeing) 21, accurate 19, correction 2 and drift 2; of the 175 individual runs,
preservation 63, accurate 52, lock-in 41, correction 9, amplification 6 and drift 4. No configuration was oscillating or
bistable.

**Where the predictions held** (error on seen cells, nats; start, one update, last round, first seed):

| Configuration | Observed | Trajectory | Support, last round |
|---|---|---|---|
| exact learner, same-information threshold planner, no exploration, starts −3 and −1.5 | lock-in (both) | −3.00, −3.00, −3.00 and −1.50, −1.50, −1.50 | 0.00 |
| sampled learner, same configuration, fresh or kept data, start −3 | lock-in | −3.00, −3.00, −3.00 | 0.00 |
| the same from the exact start | accurate | 0.00, −0.01, +0.01 | about 1.0 |
| exact learner, threshold planner, exploration 0.05, start −3 | correction (first update) | −3.00, 0.00, 0.00 | 0.97 |
| exact learner, privileged collector | preservation | 0.00, −3.33, −3.33 | 2.50 |
| block B, threshold planner, fresh data, pessimistic starts | lock-in | −1.50, −3.00, −3.00 | 0.02 |
| same-information soft planner, exploration 0.2, kept data, start −3 | correction (partial) | −3.00, −1.92, −0.80 | 0.68 |

On W9's probe excess, the quantity of the theory note's exact house port, the exact learner reproduces that port's
pattern: amplification with the mixed anti-informed collector (0.00, −0.84 after one update, then −1.06, −1.09 and
−1.10 nats; the port's soft-rule start gave −0.86 to −1.115), a damped alternation with the mixed informed collector
(+1.32, −0.15, +0.52, +0.04, +0.53, +0.06; labelled correction) and preservation with the privileged collector (+2.35
in every round).

**Where they failed.**

1. *Same-information collector, sampled learner, exact start.* The theory allows a pooling bias but not its growth.
   The error on seen cells grew from +0.59 after one update to +0.97 (fresh) and +1.42 (kept) with the soft planner
   at exploration 0.2, and from +0.73 to +1.64 without exploration. Against the frozen controls' noise (0.22 to 0.75
   nats), these runs read as "mixed", "preservation" or "accurate", not as amplification; the growth is visible in
   most seeds (not in the second seed without exploration and fresh data, −0.21 to +0.03) and is not established by
   these thresholds. One run at N 200 (seed 2) was labelled amplification (−0.07 to +0.91). (The growth had been seen
   in a timing run before the predictions were written; section 6.3.)
2. *Mixed anti-informed collector, exact start* (predicted amplification). On seen cells the sampled learner moved
   optimistic, not pessimistic: +1.03 (soft, fresh) and +0.45 (threshold, fresh) in the first seed. Two runs were
   labelled amplification (+1.03 and +0.71), but the other seed of each configuration was not, so the rows read
   "mixed"; the exact learner stays at −0.08. The anti-informed coupling acts on the probes (above), not on the seen
   cells, where the anti-informed component takes the object only from a locked box.
3. *Mixed informed collector* (predicted oscillation with the threshold planner, preservation otherwise). No run was
   labelled oscillation. Seen-cell errors went strongly pessimistic in some seeds (three runs labelled amplification,
   among them the threshold planner without exploration, 0.00 to −3.44) and stayed small in others. The exact learner
   alternated with a decaying swing (−1.41, −4.42, −0.76, −3.33, −1.56, −3.10): a damped period-2 pattern that the
   sustained-swing rule keeps out of "oscillation"; it is labelled drift.
4. *Privileged collector with the sampled learner.* Without exploration it reads "accurate" from the exact start and
   "preservation" from −3 only because it never takes in a seen situation (support undefined). With exploration 0.2
   (support 1.50) its rows are "mixed". Its bias shows on the probes instead: with exploration 0.2 and fresh data the
   probe excess is +4.08 and +3.18 after one update and +3.79 and +4.66 in the last round (seeds 0 and 1), and +2.00
   and +1.07, then +1.88 and +2.85, from the −3 start; with kept data the last values are lower (+2.61 and +3.16 from
   the exact start, +0.70 and +1.36 from −3). Large and persistent, but neither clearly growing nor shrinking.
5. *Block B, fixed prior of 20 pseudo-counts at −3* (predicted bistability for the threshold planner). Every start,
   including +1.5, ends near −3: lock-in under the threshold planner (support 0.02) and preservation under the soft
   planner although it keeps collecting (support 0.88 to 1.02). The prior outweighs the data on each summary cell at
   1,000 episodes per round, so only the lower basin exists here; the theory's second condition (the data outweighing
   the prior above the threshold) fails at this sample size.
6. *Sample size 200* (block C): mostly "accurate" against larger noise scales; the same-information configuration
   reads drift (one of the two drift rows; the other is the exact learner of item 3).
7. *Same-information collector from the −3 start, sampled learner.* Correction was predicted wherever the collector
   explores or the planner is soft, but with the threshold planner at exploration 0.2 the error stays at −3.00 (lock-in
   with fresh data, preservation with kept data), and the soft planner without exploration and with kept data ends at
   −1.86 (preservation). Exploration at 0.2 puts too few takes on the seen summary cells to undo the planted value.

**Regret.** The deployed agent's regret (goal obtained by the exact-predictor agent minus by the agent planning on the
learned predictor, 300 fixed episodes) changed little between the first and the last round in most families (for
example +0.055 and +0.054 for the same-information soft planner; +0.30 throughout for the lock-in of the
never-exploring threshold planner, which never takes the goal). The exceptions are the mixed informed families
(threshold planner without exploration, fresh: +0.115 to −0.072; soft planner, kept: +0.048 to −0.017; exact learner:
−0.17 to −0.083; a negative regret means the learned predictor's agent did better than the exact predictor's on these
episodes) and the same-information threshold planner at exploration 0.2 with kept data (+0.127 to +0.077).

**What this does and does not show.** These are exploratory CPU dynamics of two learners in one small house. Lock-in,
one-update correction and the exact learner's probe-excess pattern are reproduced as the theory says. The growth of
the pooling learner's bias and the absence of oscillation and bistability are departures that the reduced theory does
not cover; two seeds cannot settle whether the growth is amplification. A third and fourth seed for the
same-information soft families, and block B at a weaker prior or at 5,000 episodes, are the cheapest next checks; none
was run.

## 7. The neural feedback loop (`wf/research/iterated/neural.py`, `neural_run.py`)

### 7.1 What a round does

1. **Collect.** $N$ real house episodes, all advanced in lockstep. Before each step every take any episode's planner may
   need is scored in one batch by the previous round's model (round 0: the start predictor). The collector and planner
   are the CPU loop's; the random streams are per episode (world and actions separately), so every configuration of a
   seed and round sees the same tasks and layouts.
2. **Support** is computed from the collected episodes alone (seen-situation takes), so it never depends on which
   model is loaded (review finding 2).
3. **Train** a new model from scratch (cold start) on this round's episodes (fresh) or on all rounds' (kept).
4. **Evaluate** with the CPU loop's measures (section 6.1), W9's competence gate (Kullback–Leibler divergence to the
   exact interventional at most half a history-blind constant's, and unsettled-against-settled area under the ROC curve
   of at least 0.9), and the held-out loss on 500 fixed reference episodes.
5. **Save** the episodes, the model and the metrics into `round_KK.tmp/`, write `DONE`, and rename to `round_KK/`.

A rerun skips complete rounds, reloads the last model and continues. The competence gate stops a run only when the
first fit (round 0) or a frozen control fails it: those runs are uninterpretable (W9 specification, section 4.3) and
are listed as excluded. A later failure is an outcome of the loop, not a reason to drop the run (review finding 10): it
is recorded per round and counted in the report. A job stops starting rounds when the next round would not finish
before its stop time (the job's limit minus ten minutes, and never after 2026-12-16 21:00 EST).

### 7.2 Backends

| Backend | Model | Rendering | Training per round | Hardware |
|---|---|---|---|---|
| tiny | W6's TinyGPT, configuration "ref" (2 layers, width 128, 4 heads, about 0.4M parameters) | W6's symbolic tokens | 3,000 steps, batch 128, lr 1e-3, W6's schedule | CPU (or GPU) |
| lora | OLMo-2-0425-1B, a fresh LoRA adapter per round, named after the run and round | B's text | ceil(training episodes / 64) × 4 steps (316 per round at N 5,000 fresh), batch 64, lr 1e-3, r 32 on all linear layers, B2's recipe otherwise | GPU (H100 or H200) |

Both read a take as the two-way softmax of the log-probabilities of its success and failure replies.

### 7.3 What is checked locally

The tiny backend ran its whole smoke path locally on CPU in the tests (`test_tiny_backend_round_trip_and_resume`: one
plan line, two rounds, 60 episodes, 10 steps): both calls, the resume check (a round reloaded, not redone), the
batched-against-single scoring check, the contrast-blind metrics file and the gate. The LoRA backend could not be run
locally (no `peft`); it mirrors `wf/research/house/run.py` and `wf/research/b2/run.py` and is exercised only by the
cluster smoke.

### 7.4 Plans (`scripts/research/W9v2_make_plans.py`, `pace/research/W9v2_plans/`)

Seven families, chosen from the predictions of section 6.3 (one per predicted regime), not from CPU results. Soft
planner and exploration 0.2 unless stated; LR1; fresh data unless stated.

| Family | Collector and planner | Starts | Prediction |
|---|---|---|---|
| F1 | same-information | exact, −3 nats | accurate or preservation; correction |
| F2 | same-information, threshold planner, exploration 0.05 | exact, −3 | accurate or preservation; correction |
| F3 | mixed informed | exact | preservation |
| F4 | mixed anti-informed | exact | amplification |
| F5 | privileged | exact | preservation |
| F6 | as F2, data kept | −3 | correction |
| F7 | as F4, data kept | exact | amplification |

Every family has a frozen control (exact start). Plan lines are in seed-major order, so a job stopped early still covers
every family.

| Plan | Backend | Families × seeds | Runs | Episodes per round | Rounds |
|---|---|---|---|---|---|
| smoke_tiny | tiny, 600 steps | two lines (fresh soft; kept threshold with mixed anti-informed) | 2 | 2,000 | 2 |
| smoke_lora | LoRA, 2 epochs | the same two lines | 2 | 1,000 | 2 |
| main_tiny | tiny | F1 to F7 × 3 seeds, with controls | 48 | 10,000 | 8 |
| main_lora_minimal | LoRA | F1 and F4 × 2 seeds, with controls | 10 | 5,000 | 6 |
| main_lora_full | LoRA | F1 to F5 × 3 seeds, with controls | 36 | 5,000 | 6 |

## 8. Cluster pipeline (not submitted)

Files: `pace/research/W9v2_env.sh`, `pace/research/W9v2_neural.sbatch`, `pace/research/W9v2_submit.sh`, plans in
`pace/research/W9v2_plans/`. The submit helper follows `research/W2s2`'s: a frozen checkout at a `research-W9v2-*` tag
(created by the coordinator), a clean tree, the pinned environment check, `--deadline=2026-12-16T21:00:00` and
`--nice` on every job, a jobs file that blocks double submission of the same stage and plan, and a chain that cancels
what it submitted if a later submission fails. Each main plan runs as a job array, one task per plan line; a task
resumes its run from the last complete round if resubmitted.

### 8.1 Commands (coordinator, on the ICE login node, after the owner's approval)

    mkdir -p /storage/ice1/2/1/gmat3/research/W9v2
    git clone <repo> /storage/ice1/2/1/gmat3/research/W9v2/code
    cd /storage/ice1/2/1/gmat3/research/W9v2/code && git checkout research-W9v2-<tag>
    pace/research/W9v2_submit.sh smoke-lora          # GPU, limit 0:30, contrast-blind timing smoke
    pace/research/W9v2_submit.sh smoke-tiny          # CPU, limit 0:30
    # after gates/smoke_<backend>.json reads "pass": true
    pace/research/W9v2_submit.sh main-tiny           # CPU array of 48 tasks, 4 cores each, limit 4:00, at most 24 at once
    pace/research/W9v2_submit.sh main-lora main_lora_minimal   # GPU array of 10 tasks, limit 1:30 each, 4 at once
    pace/research/W9v2_submit.sh analyse-tiny        # after the tiny array (the LoRA analysis is chained)

The smoke writes no error, excess or regret value (its `metrics.json` keeps only timing, sizes and pass/fail checks),
and its two plan lines are the only runs it makes; it is contrast-blind. Its gate needs: the batched-against-single
scoring check, finite losses and probabilities, no errors, a round reloaded on the second call (resume), and every
line finished.

### 8.2 Costs, from committed run records

Measured rates used (all on ICE, OLMo-2 1B, from committed notes):

- training: about 0.33 s per optimiser step on an H200 (`research/DR3p:notes/research/B_runs.md`, B smoke), and 126 to
  129 s for 626 steps on an H100 (same file, gate runs; about 0.2 s per step);
- scoring: about 1,440 sequences per second on an H100 with the untrained base model
  (`research/W8e:notes/research/W8c_runs.md`, job 7703994);
- model loading and start-up: "about 2 min of loading and scoring" per B run (B_runs.md); 45 s start-up per DR3 run
  (`research/DR3p:notes/research/DR3_runs.md`, Qwen3-1.7B);
- the tiny model on CPU: 1,440 W6 runs (4,000 steps each) in 4 h 23 min on 24 cores, about 4.4 core-minutes per run
  (`research/W6-scratch:notes/research/W6_runs.md`).

Query counts per round were counted locally with the exact predictor in the same lockstep collector (each query is two
scored sequences): about 13,000 unique queries at 1,000 episodes, 52,500 to 57,000 at 5,000 and 97,000 at 10,000;
evaluation needs about 6,300 (300 deployment episodes, 263 panel cells, 120 probes under three task lines).

| Item | Estimate per round | Per run | Plan total |
|---|---|---|---|
| LoRA, N 5,000, 316 steps | collection about 80 s (110,000 sequences), training about 105 s at 0.33 s per step, evaluation and saving about 25 s: about 3.5 min, 0.06 GPU-h | 6 rounds plus about 1 min loading: 0.36 GPU-h | minimal (10 runs): about 3.6 GPU-h; full (36 runs): about 13 GPU-h |
| LoRA smoke | 4 rounds of N 1,000 (about 1 min each), two model loads, the scoring check | about 8 min | at most 0.5 GPU-h (limit 0:30); expected about 0.15 |
| tiny, N 10,000, 3,000 steps, CPU | training about 3.3 core-minutes (from 4.4 per 4,000 steps), collection and evaluation about 1 min | 8 rounds: about 30 min on 4 cores | 48 runs: about 24 node-hours of 4 cores (about 100 core-hours), no GPU |

These are estimates; the smoke's gate file records the measured seconds per round (collection, training, evaluation)
and the number of scored queries, from which the coordinator scales the main plans before reserving GPU hours. The
LoRA array limit (1:30 per task) is about four times the estimate for one run; `W9V2_LORA_TIME` overrides it.

**Gating under W9's specification (section 8).** The LoRA plans are a language-model pilot, which W9's specification
releases only after the from-scratch model (step 2) has read "amplification" or "correction" in some setting, plus a
frozen design and reviews. The tiny plan is that step 2 (CPU, no GPU hours). The LoRA smoke is contrast-blind and
needs no such release.

## 9. Files

- Code: `wf/research/iterated/{planners,learners,regimes,house_dynamics,analysis,neural,neural_run}.py`; W6's modules
  copied unchanged from `research/DR3p`.
- Tests: `tests/research/test_W9v2.py` (27 tests, about 20 s, one process).
- Scripts: `scripts/research/W9v2_house_cpu.py` (CPU blocks), `scripts/research/W9v2_validate_classifier.py`,
  `scripts/research/W9v2_make_plans.py`.
- Outputs: `notes/research/W9v2_analysis/` (classifier validation, CPU metrics JSON and report, fixed-set hashes,
  SHA256SUMS).
- Review: `notes/research/review_W9v2_2026-12-14.md` (verbatim, with the response table).

## 10. Changes after the review

The review (verbatim, with a response for every finding: `review_W9v2_2026-12-14.md`) found two blocking and nine major
problems. All were fixed before any house result was read; section 6.3 gives the prediction changes.

## 11. Deviation D1 (2026-12-15): main_tiny packed into four CPU jobs

**Why.** `main-tiny` (a 48-task CPU array) was refused by ICE at submission (QOSMaxSubmitJobPerUserLimit: each array
task counts as a submitted job, and about 30 jobs were already queued). Nothing of main_tiny ran. The smokes
(smoke-lora 7752730, smoke-tiny 7752731) had completed at the frozen tag research-W9v2-design-frozen-2026-12-14
(8e45bce).

**What changes.** Only how the 48 plan lines are scheduled; the plan file, the code that trains, collects and
evaluates, and every analysis rule are unchanged.

- New stage `pack` in `W9v2_neural.sbatch` and command `main-tiny-packed` in `W9v2_submit.sh`: four CPU jobs (24
  cores, 96 GB, limit 6:00 each, the deadline unchanged). Job i takes plan lines i, i + 4, i + 8, ... (12 runs, seed-major
  order, so each job holds every family) and runs them 12 at a time, each as its own `neural_run --only NAME` process
  with 2 threads. Each run stays resumable per round with atomic round directories; each process's exit status is
  written to a file and checked after all have ended, and a failed run fails the job.
- The submit helper takes the code directory from its own location, so it runs from an immutable per-tag execution
  directory, `/storage/ice1/2/1/gmat3/research/W9v2/exec/<tag>/`. Jobs already queued from
  `/storage/ice1/2/1/gmat3/research/W9v2/code` keep using that checkout, which is never re-checked-out. Run outputs,
  gates and logs stay under `/storage/ice1/2/1/gmat3/research/W9v2/`.
- `neural_run` names its job record with the process id as well, because several processes of one job now write one.

**Command** (coordinator, ICE login node):

    T=research-W9v2-deviation-2026-12-14-D1
    git clone --branch $T <repo> /storage/ice1/2/1/gmat3/research/W9v2/exec/$T
    /storage/ice1/2/1/gmat3/research/W9v2/exec/$T/pace/research/W9v2_submit.sh main-tiny-packed
    # after all four have ended:
    /storage/ice1/2/1/gmat3/research/W9v2/exec/$T/pace/research/W9v2_submit.sh analyse-tiny

**Cost.** No GPU. At most 4 jobs × 24 cores × 6 h = 576 core-hours reserved; the estimate in section 8.2 (about 100
core-hours) is unchanged.

## 12. Smoke results on ICE (2026-12-15, contrast-blind)

- **smoke-tiny** (job 7752731, 3 min 52 s, CPU): gate passed. Every check passed, including batched-against-single
  scoring (largest difference 4.8e-7 nats).
- **smoke-lora** (job 7752730, 3 min 51 s on one H200, about 0.064 GPU-h): gate **not passed**. Every check passed
  except batched-against-single scoring: the largest difference was 0.132 nats against the frozen tolerance of 0.05,
  which is bf16 noise from the composition of a batch. Measured rates: model load 6 to 17 s; about 2.0 ms per scored
  query in collection (13,170 queries in 26.6 s); 0.17 to 0.18 s per optimiser step; about 14 s of evaluation per
  round. Scaled to N = 5,000 (about 55,000 queries, 316 steps), a round takes about 3.1 min (0.05 GPU-h) and a 6-round
  run about 17 min (about 0.30 GPU-h). main_lora_minimal comes to about 3.0 GPU-h and main_lora_full to about 10.8.
- **Decision (coordinator, 2026-12-15).** The 0.05 tolerance stays frozen. The LoRA main is gated in any case by W9's
  specification (section 8): step 2, main_tiny reading amplification or correction somewhere, has not run yet, and
  step 3 needs a precision simulation, two reviews and a passing smoke. If step 2 releases step 3, a deviation D2
  adopting W8's rescoring rule (median at most 0.25 nats, 95th percentile at most 1.0, Pearson at least 0.99) is to
  be prepared before any LoRA main data exist, with this reason recorded, and put to the owner.

## 13. Follow-up F1 (post hoc, 2026-12-15): more seeds, and a weaker prior

**Status.** A POST HOC follow-up to the frozen CPU grid. It was designed after the grid's results (section 6.4) were
read, at the coordinator's request, as the two cheapest checks named there. Its readings are fixed here, before any
F1 run. Nothing in it changes a reading of the frozen grid; it adds information. Code:
`scripts/research/W9v2_followup.py` (every run is the frozen `house_dynamics.run_config`, unchanged). The job runs on
ICE, one CPU job.

### 13.1 What runs

- **F1a, more seeds.** These are the same-information collector's soft-planner families of block A: exploration 0 or
  0.2, fresh or kept data, exact and −3 starts. Each gets eight seeds (0 to 7) and four frozen controls (seeds 0 to 3),
  making 64 runs plus 16 controls. Seeds 0 and 1 repeat the frozen grid's runs, so F1a is not independent of the grid.
  It extends the grid.
- **F1b, weaker prior and more data.** This repeats block B with the prior weakened from 20 pseudo-counts to 5, still
  centred 3 nats pessimistic. The rest is as in block B: same-information collector, exploration 0.05, planner (soft,
  threshold) × retention (fresh, kept) × starts (−3, −1.5, 0, +1.5) × seeds 0 and 1. Two sizes are run, N = 1,000 and
  N = 5,000 episodes per round, each with frozen controls for seeds 0 and 1. That makes 64 runs plus 16 controls.

### 13.2 Readings for F1a (the rows the grid left "mixed")

- **Label.** Each family and start is classified over its eight seeds, with the same `Params` as the grid. A label
  needs at least 60% of the seeds, so five of eight. A row that read "mixed" in the grid is **settled** if the
  eight-seed label is not "mixed", and that label is its reading. If the eight-seed label is still "mixed", the row is
  **not determined** at eight seeds.
- **Growth of the pooling learner's optimism** (section 6.4, failure 1). This is read for the exact-start rows. Per
  seed, take the size change from the one-update value to the late mean,
  $\Delta = |L| - |x_1|$, and form the two-sided 90% $t$ interval of its mean over the eight seeds
  (`seed_summary`). The reading is **growth** if the interval lies above 0, **shrinkage** if below, and **not
  determined** otherwise. The regime label and this interval are reported side by side. "Amplification" in the
  classifier's sense additionally needs the late mean to exceed the one-update value by more than $\delta_c$ in a
  majority of seeds.

### 13.3 Readings for F1b (does bistability appear once the prior no longer dominates?)

- **Prior dominance.** For each planner, retention and N, the prior dominates if every run from the starts 0 and +1.5
  ends with a late error within 0.5 nats of the prior's −3. Otherwise the upper basin is reached.
- **Bistability** is read separately at each N. It is the classifier's configuration label "bistability": at least
  two attracting groups, each holding runs from two or more starts far apart. The prediction is version 2's prediction
  5, unchanged (`analysis.predicted` and `predicted_family`):
  - with the threshold planner and fresh data, the pessimistic starts lock in and the others end near the truth, so
    the configuration is bistable;
  - with kept data the pessimistic starts may correct slowly, so no bistability is predicted;
  - the soft planner corrects from every start and is not bistable.

  If the prior still dominates at both sizes, bistability is **not testable** here, as in block B. If the upper basin
  is reached and the threshold-fresh configuration reads bistable, the prediction **holds**. If the upper basin is
  reached but every start ends in it, the reading is **no bistability: the lower basin does not exist at this prior**.

### 13.4 Running it (coordinator, ICE login node)

    T=research-W9v2-followup-2026-12-15-F1
    git clone --branch $T <repo> /storage/ice1/2/1/gmat3/research/W9v2/exec/$T
    /storage/ice1/2/1/gmat3/research/W9v2/exec/$T/pace/research/W9v2_submit.sh followup-f1

This is one CPU job: 24 cores, 64 GB, a 3-hour limit and the deadline 2026-12-16T21:00. It runs 160 runs over 24
workers, resumable per run with an atomic JSON per run, then the analysis in the same job. Outputs go to
`/storage/ice1/2/1/gmat3/research/W9v2/followup_F1/` (runs in `runs/`, analysis in `analysis/`, with SHA256SUMS).
Expected time: about 30 to 40 core-minutes for the N = 1,000 runs and 70 to 100 for N = 5,000, roughly 2 to 3
core-hours in all. That is about 10 to 20 minutes of wall time on 24 cores. No GPU. A local check of the code path
(three short runs per part, N 100, six rounds, then the analysis) ran without error. Its outputs were not kept.
