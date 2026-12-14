# W9 v2: iterated learning in the multistep house, regime classification, and a neural feedback loop

**Status (2026-12-14).** Exploratory, workstream 6. Nothing here is confirmatory, and the near-term publication does not
depend on it. CPU code, tests, CPU experiments and a GPU pipeline that has not been run on the cluster. No job was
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

### 5.1 In plain words

A run gives a sequence of signed errors: the start predictor's error $x_0$, the error after one round $x_1$, and so on.
The classifier compares the late rounds with the start and with the first update. The comparison with $x_1$ is W9's
"keeps updating against updated once".

- **Correction:** repeated updating removes the error, or shrinks it by more than the margin below its one-update size.
- **Amplification:** the error ends larger than both its start and its one-update value.
- **Lock-in:** the error stays, and the collector no longer produces data where the error is (support at most 0.25 of
  what a correct loop would collect).
- **Preservation:** the error stays at its one-update size while data keep arriving (the error is in the data, as with
  a privileged collector).
- **Oscillation:** the late values repeat with period 2 or 3 and an amplitude above twice the margin.
- **Accurate:** no error beyond the margin at the start, after one update, or late.
- **Drift:** wandering without a pattern; identified across replicate runs, when runs from the same start end on both
  sides.
- **Bistability:** a property of a configuration run from several starts. The late values form two or more groups, and
  some group collects runs from starts that were far apart (they converge to a common attracting value). Runs that
  each keep their own start (the neutral lock-in of a planner that never explores) do not count.

### 5.2 Definitions

Let $\sigma$ be the noise scale of the configuration, the standard deviation of the error over rounds 1 to the end in
its frozen-policy runs (0 for the exact learner). The smallest change counted as real is

$$\delta = \max(0.25,\ 2.5\,\sigma),$$

where 0.25 nats is B's equivalence margin. With $L$ the mean of the last four values, a run is **settled** if those four
values span at most $2\delta$ and their least-squares slope times three is at most $1.5\,\delta$. Oscillation is checked
first, on the last six values: they span more than $2\delta$, and for period $p = 2$ or $3$ the root mean square of
$x_{t+p} - x_t$ is at most half that of $x_{t+1} - x_t$. For a settled run:

| Label | Condition (sizes are absolute values) |
|---|---|
| accurate | start, one-update value and late mean all within the margin |
| correction (full) | late mean within the margin, and the start or the one-update value outside it |
| correction (partial) | late mean smaller than the one-update value by more than the margin |
| amplification | late mean larger than both the start and the one-update value by more than the margin |
| lock-in | late mean outside the margin, none of the above, late support at most 0.25 |
| preservation | late mean outside the margin, none of the above, late support above 0.25 |

An unsettled, non-oscillating run is an ongoing amplification or correction when its size changes by more than the
margin in that direction from the one-update value and is monotone over the last six rounds (Spearman correlation of at
least 0.85 with time); otherwise it is drift. All thresholds were fixed before any house run was classified (the
`Params` defaults).

### 5.3 Validation on planted dynamics

Trajectories were built to show each regime by construction (`regimes.planted_runs`): a contraction toward zero
(correction), geometric growth to a bound (amplification), a constant error with no data (lock-in), a constant bias in
the data from any start (preservation), period-2 and period-3 cycles (oscillation), a cubic map with two stable points
started in both basins (bistability), zero error (accurate) and random walks (drift). Retraining noise of standard
deviation 0, 0.1 and 0.2 nats was added, and the noise scale was passed to the classifier. Over 300 random seeds each,
the share of runs given the planted label was:

| Planted regime | No noise | Noise 0.1 | Noise 0.2 |
|---|---|---|---|
| correction | 1.000 | 0.983 | 0.983 |
| amplification | 1.000 | 0.995 | 0.995 |
| lock-in | 1.000 | 1.000 | 1.000 |
| preservation | 1.000 | 0.995 | 0.995 |
| oscillation | 1.000 | 1.000 | 0.958 |
| accurate | 1.000 | 0.970 | 0.970 |
| bistability (configuration of four starts) | 1.000 | 0.997 | 0.877 |
| drift (configuration of six walks) | 0.917 | 0.917 | 0.917 |

(`regimes.validation_table(300)`.) Drift needs replicate runs: a single random walk cannot be told from an ongoing trend, and about 8% of six-walk sets end
on one side and are called "mixed". Bistability at noise 0.2 is recovered in 88%: the noise then sometimes moves a run
of the planted map across its unstable point.

The reduced theory's scenarios (`regimes.theory_runs`, from `wf/research/theory_ae/iterated.py`) are recovered without
exception: S1 without exploration (lock-in), S1 with exploration and replay (correction, one of the two runs still
partial after 12 rounds), S2 (preservation of the one-round logged bias), the coarse-learner cycles S3 and S3 with
retention 500 and the sharp informed cycle S7s (oscillation), S6 (amplification), and the prior-induced bistability of
S4/S5. The last uses the theory's mechanism with values chosen so that the two fixed points are far apart in nats
(true success 0.8, threshold 0.5, prior 100 pseudo-counts at 0.3, exploration 0.01, fixed points 0.345 and 0.755); the
theory note's own S4 values put its two fixed points 0.33 nats apart, less than twice the margin, so by these
definitions S4 itself would not count. S3 with retention 2000 cycles with period 3 but an amplitude of 0.34 nats, also
below twice the margin, and is not counted as oscillation by design. Tests: `tests/research/test_W9v2.py`.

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
- **Support**: the expected number of takes of round $k$'s collector on the seen cells, divided by the same for the same
  collector driven by the exact predictor.
- **Deployment value and regret**: the share of 300 fixed goal episodes in which a same-information agent with no
  exploration, planning on $q_k$, obtains the goal, and its shortfall against the exact predictor.
- **Collector behaviour**: goal obtained, goal takes per episode, the same-information share of goal takes, boxes
  looked into before the first goal take, logged success of goal takes.

### 6.2 Blocks

All with $N = 1{,}000$ episodes per round unless stated, the summary-key sample learner unless stated, ten rounds.

| Block | What varies | Runs |
|---|---|---|
| A, factorial | collector (same-information, privileged, mixed informed, mixed anti-informed) × planner (soft, threshold) × exploration (0, 0.2) × retention (fresh, kept) × start (exact, pessimistic by 3 nats) × 2 seeds; plus one frozen control per configuration and seed | 128 + 64 |
| B, prior | same-information collector, exploration 0.05, prior of 20 pseudo-counts centred on the start, planner × retention × start (−3, −1.5, 0, +1.5) × 2 seeds; plus frozen controls | 32 + 8 |
| C, sample size | soft planner, exploration 0.2, fresh, exact start; collector (same-information, mixed informed, mixed anti-informed) × N (200, 5,000) × 3 seeds; plus frozen controls | 18 + 18 |
| D, exact learner | the population learner, six rounds: threshold same-information without exploration from −3 and −1.5, with exploration 0.05 from −3; soft with mixed anti-informed, mixed informed and privileged collectors from the exact start | 6 |

### 6.3 Predictions fixed before any run

The predictions are coded in `predicted()` and `predicted_family()` of the script and are written here before any
configuration was run. They follow the reduced theory; each is the set of labels it allows for the primary measure.

1. **Privileged collector:** preservation, from any start. Its choices do not depend on the predictor, so every round's
   data carry the same logged bias (theory S2).
2. **Mixed anti-informed collector:** amplification from the exact start (theory S6, and the post hoc soft-rule start of
   the house port). From the pessimistic start the first round already lands near the most biased point, so
   preservation or lock-in.
3. **Mixed informed collector:** oscillation with the threshold planner and fresh data (the sharp-rule cycle S7s);
   preservation with the soft planner (damped to a biased fixed point, S7) or with kept data (retention stabilises,
   S7r).
4. **Same-information collector, no prior:** from the exact start, accurate or preservation (an exact learner has no
   error; a pooling learner may keep a bias, which the theory bounds and does not grow); drift is also allowed at
   $N = 200$. From the pessimistic start, correction, except lock-in for the threshold planner without exploration
   (theory S1).
5. **Same-information collector with a prior** (block B): the threshold planner locks in from the pessimistic starts
   and corrects (or stays accurate) from the others, so the configuration is **bistable** (S4/S5). The soft planner
   keeps taking, so it corrects from every start and is not bistable.
6. **Exact learner** (block D): lock-in for the threshold planner without exploration, correction with exploration 0.05,
   amplification for the mixed anti-informed collector, preservation for the mixed informed and the privileged
   collectors.

**Disclosed before the predictions were written.** Two timing runs of three rounds were read while the code was being
written. In the same-information, soft, exploration 0.2 configuration with the summary learner and the exact start, the
error on seen cells was +0.59, +0.78 and +0.98 nats in rounds 0 to 2. In the same configuration with the mixed
anti-informed collector it was 0.00, 0.00 and +0.59. Prediction 4 was nevertheless written from the theory (no
growth), and is tested as written.

### 6.4 Results

Filled in after the runs (section 9 lists the files).

## 7. The neural feedback loop (`wf/research/iterated/neural.py`, `neural_run.py`)

### 7.1 What a round does

1. **Collect.** $N$ real house episodes, all advanced in lockstep. Before each step every take any episode's planner may
   need is scored in one batch by the previous round's model (round 0: the start predictor). The collector, planner and
   random streams are the CPU loop's.
2. **Train** a new model from scratch (cold start) on this round's episodes (fresh) or on all rounds' (kept), with a
   fixed number of optimiser steps per round.
3. **Evaluate** with the CPU loop's measures (section 6.1), W9's competence gate (Kullback–Leibler divergence to the
   exact interventional at most half a history-blind constant's, and unsettled-against-settled area under the ROC curve
   of at least 0.9), and the held-out loss on 500 fixed reference episodes.
4. **Save** the episodes, the model and the metrics into `round_KK.tmp/`, write `DONE`, and rename to `round_KK/`.

A rerun skips complete rounds, reloads the last model and continues. A run that fails the competence gate stops and
writes `INCOMPETENT.json` (W9 specification, section 4.3: uninterpretable from that round on). A job stops starting
rounds when the next round would not finish before its stop time.

### 7.2 Backends

| Backend | Model | Rendering | Training per round | Hardware |
|---|---|---|---|---|
| tiny | W6's TinyGPT, configuration "ref" (2 layers, width 128, 4 heads, about 0.4M parameters) | W6's symbolic tokens | 3,000 steps, batch 128, lr 1e-3, W6's schedule | CPU or GPU |
| lora | OLMo-2-0425-1B, fresh LoRA adapter (r 32, all linear layers) | B's text | ceil(N / 64) × 2 steps, batch 64, lr 1e-3, B2's recipe | GPU (H100 or H200) |

Both read a take as the two-way softmax of the log-probabilities of its success and failure replies.

### 7.3 What is checked locally

The tiny backend ran its full smoke locally on CPU (two plan lines, two rounds each, N 200, 60 steps): both calls, the
resume check (a round reloaded, not redone), the batched-against-single scoring check, and the gate. The LoRA backend
could not be run locally (no `peft`); it mirrors `wf/research/house/run.py` and `wf/research/b2/run.py` and is exercised
only by the cluster smoke.

## 8. Cluster pipeline (not submitted)

Files: `pace/research/W9v2_neural.sbatch`, `pace/research/W9v2_submit.sh`, plans in `pace/research/W9v2_plans/`. The
submit helper follows `research/W2s2`'s: a frozen checkout at a `research-W9v2-*` tag, a clean tree, `--deadline
2026-12-16T21:00:00` on every job, a jobs file that blocks double submission, and a chain that cancels itself if a
later submission fails. Commands, the smoke and costs: section 8.1 onwards (filled in with the measured rates below).

## 9. Files

- Code: `wf/research/iterated/{planners,learners,regimes,house_dynamics,neural,neural_run}.py`; W6's modules copied
  unchanged.
- Tests: `tests/research/test_W9v2.py`.
- CPU experiments: `scripts/research/W9v2_house_cpu.py`; outputs in `notes/research/W9v2_analysis/` (metrics JSON,
  report, fixed-set hashes, SHA256SUMS).
- Review: `notes/research/review_W9v2_2026-12-14.md`.
