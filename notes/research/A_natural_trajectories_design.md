# Workstream A: does the behaviour policy's information shape the goal dependence a trained world model learns?

Design note for experiments E0 (CPU preparation), E3 (pilot) and E4 (decisive runs). Exploratory study with a
pre-specified primary contrast. Written and committed before any evaluation score of a trained model was read;
frozen by the annotated tag `research-A-design-frozen-2026-12-04`. Changes after the freeze go in the deviation log
at the end, with time and reason, before the affected results are read.

Code: `wf/research/` (policies, generator, arms, format, training, evaluation, prep, gates),
`scripts/research/A_analysis.py` (analysis with a planted-effect test), `pace/A_cpu.sbatch`,
`pace/A_gen_worker.sh`, `pace/A_train.sbatch`, `pace/A_gate.sbatch`. Outputs on ICE under
`/storage/ice1/2/1/gmat3/research/A/` (`traj/`, `items/`, `data/`, `runs/`, `gates/`, `hp.json`).

## 1. Question

The project's world models are language models that score how likely an ALFWorld action is to succeed, given the
history of actions and observations and the agent's one-line task. The *goal effect* of an item is the change in the
model's success log-odds when only the task line changes from the real task (naming the action's object, *aligned*)
to a task naming another object in the room (*swapped*). On items whose failure the visible history already settles
(*determined failures*), a reader that uses the history correctly has no reason to move at all.

This study trains world models and varies one thing about their training data: how much the policy that chose the
logged actions could see. The question is whether a world model fine-tuned on trajectories from a policy that knew
the hidden layout (*privileged*) learns a larger goal effect than one fine-tuned on trajectories from a policy that
saw only what the world model sees (*same-information*), all else matched; and whether two remedies, telling the
model which component chose each action (a provenance tag) or making the task line uninformative (goal
randomization), remove that difference and at what cost to legitimate use of the goal.

### 1.1 Why the policy's information could matter

A model trained by maximum likelihood on (task, history, action) → observation learns the *observational*
conditional: the outcome distribution among the logged cases in which this action was taken. A planner needs the
*interventional* conditional: the outcome if the action is taken, whoever would have chosen it. Writing $s$ for the
hidden state, $g$ for the task, $h$ for the history and $\pi$ for the behaviour policy, the observational posterior
over the state carries the policy's choice probabilities as likelihood terms,

$$
P_{\text{obs}}(s \mid h, g, a) \propto P(s \mid g) \prod_t P(o_t \mid s, a_t) \prod_t \pi(a_t \mid I_t)\, \pi(a \mid I),
$$

where $I_t$ is what the policy could see at step $t$. When $I_t$ contains nothing the model's input lacks, the
policy terms do not depend on $s$ and cancel: observational and interventional conditionals agree. When $I_t$
includes the hidden state, they do not cancel: an action the informed policy chose is evidence that it works. A
goal-directed privileged policy chooses actions on its goal's object mainly when they will work, so under the
aligned task the logged action looks like an informed choice and under a swapped task it does not. This is the
confounding argument for learned dynamics models (Rezende et al. 2020; Ortega et al. 2021) applied to the task line.

### 1.2 Doubting-reader prediction, re-derived for these policies

On a determined failure the history excludes every state in which the action works, so a perfect reader shows no
effect under either policy. A model can only show the effect if it keeps some probability $\eta > 0$ on a
success-compatible state $s^*$ against the history (doubt). Each policy here is a mixture: the informed component
(deterministic given its inputs) acts with probability $1-\varepsilon$, the exploratory component with probability
$\varepsilon$, and the exploratory component proposes the queried action $a$ with probability $q(a \mid h)$
(section 3.3; it reads only the history). The informed component never takes an action that fails in the true state
$s_0$, so the policy probability of $a$ is $\varepsilon\, q$ in $s_0$ and $(1-\varepsilon)\,\pi^*_g + \varepsilon\, q$ in
$s^*$, where $\pi^*_g$ is the probability that the informed component chooses $a$ in $s^*$ under task $g$. A perfect
learner of the observational conditional with doubt $\eta$ therefore has success odds
$\frac{\eta}{1-\eta}\cdot\frac{(1-\varepsilon)\pi^*_g + \varepsilon q}{\varepsilon q}$, and the item's log-odds goal effect is

$$
\Delta_i = \log \frac{(1-\varepsilon)\,\pi^*_{\text{aligned}} + \varepsilon\, q}{(1-\varepsilon)\,\pi^*_{\text{swapped}} + \varepsilon\, q},
$$

independent of $\eta$ as long as $\eta > 0$ (on the probability scale the shift vanishes as $\eta \to 0$). With
$\pi^*_{\text{swapped}} = 0$ this is $\log\!\big(1 + (1-\varepsilon)\pi^*_{\text{aligned}} / (\varepsilon q)\big)$, the
proposal's $\log(1 + n(1-\varepsilon)/\varepsilon)$ with $1/q$ in place of $n$.

For the privileged policy, $\pi^*$ depends on $s$, and the effect is predicted only where the privileged informed
component would choose the action in $s^*$. Computed item by item (`wf/research/prep.py`, `doubting_reader`: $s^*$
is the item's starting layout with the action's object placed in the action's receptacle; $\pi^*$ is averaged over
20 search orders), this happens only for `take` items at the agent's own receptacle with the hands empty
(failure reason "contents or open state"): 210 of the 1,500 evaluation failures, where the prediction averages about
12 nats at $\varepsilon = 0.2$ and 11 at $\varepsilon = 0.5$ (section 9; computed with the final candidate set). Items whose failure is decided
by the agent's position or hands have no success-compatible layout and a predicted effect of zero.

This computation rests on an explicit assumption: in $s^*$ the informed component acts on the layout $s^*$ and is not
corrected by the contents the history showed (`Informed(..., trust_history=False)`). That is what "doubt about the
state" means here, a state the history in fact excludes. The generating policy itself does correct its layout by
what it has seen, so under its own rule the prediction would be zero on every determined item; the non-zero values
describe how a learner that extrapolates the policy's behaviour to history-inconsistent states would respond. Items
whose action the exploratory component can never propose ($q = 0$) have an infinite or undefined prediction (no
exploratory support); they are reported separately from the supported items. For the
same-information policy $\pi^*$ is a function of the history alone, identical in $s_0$ and $s^*$, and the predicted
effect is zero everywhere. The exact per-item values and the share of items with $q = 0$ (no exploratory support:
the prediction is infinite or undefined, i.e. extrapolation) are in `data/doubting_reader*.json*`.

Two caveats are part of the prediction. First, doubt about the *state* given a correctly read history produces the
effect only under the privileged policy; doubt about the *reading* of the history (the model is unsure what the
history showed) would produce an effect under both policies, because the same-information component also acts only
on what it has seen. The P-minus-S contrast isolates the first kind. Second, the predicted sizes assume a perfect
learner of the observational conditional; a LoRA model trained on 2,500-trajectory-equivalents will not be one, so
only the sign and the concentration of the effect on the predicted items are tested, not the size.

## 2. Hypotheses

- **H1 (information structure).** On held-out games, the privileged-policy model (P) has a larger standardized goal
  effect on determined failures than the same-information model (S) at the same $\varepsilon$; P′ (privileged,
  $\varepsilon = 0.5$) lies between them.
- **H2 (provenance conditioning).** The tagged model (T), queried with the exploratory tag, has a goal effect no
  larger than S's; queried with the informed tag, it is close to P's.
- **H3 (randomization's cost).** The randomized-goal model (R) loses the goal effect on determined failures and also
  loses legitimate goal use (section 6.3), which S, P and T keep.
- **H0 (null).** The policy's information makes no difference beyond the smallest effect of interest; the backbone's
  prior or the fitting of competence dominates.

## 3. Data: the matched scripted policy pair (E0)

### 3.1 Environment

ALFWorld 0.3.3 through the project's AgentGym HTTP server (`wf/env/server.py`), the same engine and text as every
earlier ALFWorld study. Training trajectories come from the 2,179 solvable **train** games; held-out evaluation uses
**valid_unseen** games only (134 games). The training loaders assert the split; `prep.py` checks that no evaluation
game appears in training. Episodes end on success or at ALFWorld's 50-step limit.

### 3.2 The informed component (one code base, `wf/research/policies.py`)

A deterministic solver for the six task types (pick and place; pick two; clean, heat or cool then place; look at an
object under a lamp). Each step it recomputes its plan from the history text and the task line:

1. holding a non-goal object: put it down at the current receptacle (opening it first if closed);
2. holding a goal-type object: transform it at the first appliance of the needed type in the episode's search
   order (microwave, fridge, sinkbasin), or turn on a lamp (looked up like an object), or carry it to the first
   receptacle of the target type and place it (opening first if closed);
3. not holding: find a goal-type instance not already placed; go there, open if closed, take it;
4. no known instance: search, visiting receptacles in the episode's seeded order, skipping those whose contents the
   history has shown, opening closed ones on arrival; a receptacle that refused a `go to` (a shared spot) is skipped.

The *only* difference between the versions is the lookup "where is an instance of this type?" (`Informed._where`):

- **same-information**: the contents the history has shown;
- **privileged**: the hidden starting layout (`wf.env.scene.scan_scene`, which opens every receptacle on a private
  env id before the episode), updated by the pick-ups and moves the history shows and by contents seen since.

Both prefer an instance at the agent's own receptacle, then the first match in the episode's search order. Search
order, plan steps, appliance and target choices are identical code.

### 3.3 The exploratory component (identical in both versions)

With probability $\varepsilon$ per step, independently of everything else, the logged action comes from the
exploratory component instead. Its candidate set is built from the history only:

- `go to R`, `open R`, `close R`: every receptacle in the room (the current one included);
- `examine X`: every receptacle in the room and every object instance the history has named;
- `take O from R`, `move O to R`: every receptacle $R$ in the room, with $O$ from one of two object pools;
- `heat/cool/clean O with A`: every microwave / fridge / sinkbasin in the room, $O$ from one of two pools;
- `use L`: every lamp instance the history has named.

The two object pools are *seen* (instances the history has named) and *unseen* (`<type> k`, $k$ = 1 to 4, for each
of the 48 object types that ALFWorld tasks use, the same list for every game and task, minus instances already
named; ALFWorld's generator places 1 to 4 instances of a task's object). The draw is:
one verb uniformly among verbs with a non-empty list; for object verbs one pool uniformly among non-empty pools; then
one action uniformly. The probability $q(a)$ of every logged action under this draw, the candidate set size and the
number of verbs are recorded per step. The unseen pool exists because most evaluation failures act on an object the
history has not shown (the goal object in a goal-agnostic history); without it those cells would have no training
support at all. Every candidate list contains actions that fail, so failures, including history-determined ones,
occur in both policies' data at matched rates of exploration.

### 3.4 Policies, episodes and pools

| Pool | Policy | $\varepsilon$ | Episodes per train game | Episodes per valid_unseen game |
|---|---|---|---|---|
| P_eps0.2 | privileged mixture | 0.2 | 10 | 2 |
| S_eps0.2 | same-information mixture | 0.2 | 4 | 2 |
| P_eps0.5 | privileged mixture | 0.5 | 6 | 2 |

Episodes are matched across versions: an episode's search order, and its coin and exploratory draw at each step,
come from generators seeded by (game, episode index, $\varepsilon$, step) only, so the privileged and same-information
episodes with the same key share them step by step (the draws coincide where the candidate sets coincide). Pool sizes differ because privileged episodes are about a third as long (smoke: 6.7 against 17 to 21 steps)
and every arm is matched on environment steps (section 4.2). Each logged step records the chooser (informed or
exploratory), the informed component's own choice, $q$, the policy probability
$\pi(a) = (1-\varepsilon)\,\mathbb{1}[a = a_{\text{informed}}] + \varepsilon q$, the observation, success, and the labels the
support tables use (action type, history-determined or not, failure reason and whether the action names the goal
object, all from the project's own functions in `wf/data/transitions.py` applied to the step's own history). Each
episode stores the hidden starting layout (instance → receptacles) and the closed receptacles.

### 3.5 What the policies' data look like (generator smoke on the frozen code, 12 train games, 2 episodes per game and pool)

| Pool | Episodes | Success | Steps per episode | Informed actions that failed | Exploratory actions that failed | Mean candidate set size |
|---|---|---|---|---|---|---|
| P_eps0.2 | 24 | 100% | 7.0 | 0 of 136 | 87% of 31 | about 9,300 |
| P_eps0.5 | 24 | 100% | 12.5 | 0 of 146 | 84% of 153 | about 9,500 |
| S_eps0.2 | 24 | 92% | 21.8 | 1 of 426 (a shared spot) | 83% of 96 | about 9,700 |

Two same-information episodes (cool tasks in large rooms) reached the 50-step limit. All history-determined failures
in the data come from the exploratory component, in every verb. The full tables (by pool and by seed-1 sample:
trajectories, steps, tokens, success rate, steps in episodes that hit the limit, steps by component, training
transitions by verb × failure reason × determined × goal object × component against the evaluation cells, and the
failure rate of goal-object against other actions per cell) are written by `prep.py` to `data/support.json` before
training and are recorded in section 9 before any evaluation score is read.

## 4. Arms, budget and training

### 4.1 Arms

| Arm | Trajectories | Task line | Tag |
|---|---|---|---|
| P | P_eps0.2 sample | true | none |
| S | S_eps0.2 sample | true | none |
| P′ (`Pp`) | P_eps0.5 sample | true | none |
| R | the P sample of the same seed | the task line of a trajectory drawn uniformly from the whole P_eps0.2 training pool, independently of the episode | none |
| T | the P sample of the same seed | true | every action: "(chosen knowing the layout)" if the informed component chose it, "(proposed for testing, without knowledge of the layout)" if the exploratory component did |

P against S is the decisive contrast. P′ is the second point of the $\varepsilon$ dose–response. R and T share the P
sample at each seed, so they differ from P in one factor each.

### 4.2 Budget and matching

- **Budget unit: environment steps.** $B$ = the number of environment steps in 2,500 same-information trajectories
  at the pool's mean length (fixed by `prep.py`, `data/budget.json`). A seed's sample takes the arm's pool in a seeded
  random order until $B$ steps are reached (`wf/research/arms.py`), so all arms have the same number of transitions,
  and therefore, at equal $\varepsilon$, the same expected number of exploratory steps and the same exploratory
  support. Trajectory counts and tokens differ by policy and are reported (privileged arms have about three times as
  many, shorter, trajectories).
- **Passes and optimizer steps.** Every run makes two passes over its own sample's tokens, in optimizer steps of at
  least 32,768 real tokens each (one trajectory per sequence, no packing across trajectories). So every transition
  is seen equally often in every arm. Privileged samples contain about three times as many opening observations and
  therefore more tokens and more optimizer steps (measured per run in `sample.json`; expected about 1.3 to 1.5 times
  S's); this extra compute is spent on the opening observations, which carry no loss.
- **Validation games.** About 5% of train games (by a hash of the game id) are in no training sample; their first
  same-information episodes give the S validation loss.
- **Seeds.** A seed redraws the trajectory sample, the LoRA initialization and the data order. Seed 0 is used only
  by the learning-rate sweep.
- **What remains different between P and S (acknowledged confound).** At equal environment steps the privileged
  sample has about three times as many episodes: more task-line exposures, a larger share of early-step transitions,
  and more successful goal-object actions per transition. This is part of what a privileged policy's data look like,
  so it is not removed; it is reported (support tables, including the failure rate of goal-object against other
  actions in each cell) and the P − S contrast is also reported by the items' history length (section 7). R and T
  share P's sample, so their contrasts with P are free of it.

### 4.3 Outcome imbalance

The privileged policy succeeds more, and a model can learn a general "actions succeed" tendency from marginal
success rates alone (the outcome-imbalance account). Each pool's failure rate is matched by loss reweighting within
cells of verb × determination status (history-determined or not): a transition's observation tokens are weighted so
that the cell's weighted failure rate equals the pooled P_eps0.2 + S_eps0.2 rate, weights clipped to [0.1, 10]
(`data/weights.json`; applied to every arm, P′ included). Cells do not include "names the goal object", because that
association is what the study measures. The imbalance before reweighting is reported per cell. The outcome-imbalance
account predicts a shift of every item's success log-odds that does not depend on the task line, so it predicts no
aligned-minus-swapped effect; it is read from the neutral-task false-success rate, not from the goal effect.

### 4.4 Training (`wf/research/train_wm.py`)

- Backbone: `meta-llama/Llama-3.1-8B` (base) at revision `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b`, bf16 weights,
  SDPA attention, gradient checkpointing.
- LoRA rank 16, alpha 32, dropout 0.05, on q, k, v, o, gate, up and down projections; adapters train in float32 and
  are saved in bf16; base weights are never saved.
- AdamW (betas 0.9, 0.999, no weight decay), gradient clip 1.0, 5% linear warm-up, cosine decay to zero.
- Learning rate: chosen arm-blind as the one with the lowest S validation loss among 5e-5, 1e-4, 2e-4 and 4e-4, each
  trained on the seed-0 S sample for half of OPT_STEPS from the same initialization (`runs/sweep`, copied to
  `hp.json` by the job). Rank, epochs and the rest are fixed here, not tuned.
- Loss: next-token negative log-likelihood on observation tokens only (the opening observation and the action
  segments are input), weighted as in 4.3, averaged over the weighted observation tokens of each optimizer step.
- Saved: adapters at 6 intermediate steps (1/7 … 6/7 of OPT_STEPS) and at the end (the final adapter is the one
  contrasted, fixed in advance), `train_metrics.jsonl`, `sample.json` (trajectory ids hash, counts), `run_meta.json`
  (commit, clean tree, GPU, package hash, seed, revision, input hashes). At each intermediate step the learning-curve
  subset is scored (section 6.4).

### 4.5 Format (identical in training and evaluation; `wf/research/wmformat.py`)

The tokenizer's BOS, then the opening observation exactly as ALFWorld prints it (room line, newline, task line),
then per step the action segment `"\n> <action>[ <tag>]\n"` and the observation. No hidden state, no admissible
actions, no examples. Each segment is tokenized on its own and the ids are concatenated, so the observation's first
token is the same token in training and evaluation. Evaluation items are rendered from their stored history
(`history_pairs`, checked to rebuild `history_text` byte for byte), with the task line replaced in place.

## 5. Execution plan, gates and costs

All jobs run on PACE ICE (`--account coc --qos coc-ice`), GPU jobs on L40S only. Every downstream job reads a gate
file and exits without work when it is absent or false (`wf/research/gates.py`).

1. **CPU job** (`pace/A_cpu.sbatch`): trajectories (96 train shards, 8 valid_unseen shards, saved per episode,
   resumable), then `prep.py`: items, budget, weights, support tables, doubting-reader predictions, and
   `gates/data_gate.json` (pass when every shard is complete, train and evaluation games are disjoint, and every pool
   covers the budget for seeds 1 to 5).
2. **Sweep** (GPU, needs `data`): learning rate on S validation loss → `hp.json`.
3. **Competence smoke = S seed 1** (needs `data` and `hp`, the gate the sweep writes when `hp.json` exists), then the untrained backbone evaluated in the same format (`base`,
   the "step 0" reference) → `gates/smoke_gate.json` (S seed 1 competent).
4. **Pilot**: P seed 1 and S seed 2 (needs `data`, `smoke`) → `gates/pilot_gate.json` (S1, S2, P1 all competent),
   which also records the run-to-run SD of S's $d_z$ from the S1–S2 pair.
5. **E4** (needs `pilot`): P seeds 2–5, S seeds 3–5, P′ seeds 1–3, R seeds 1–3, T seeds 1–3 (16 runs), several runs
   per job under the shared submit limit. Seed counts are fixed here: five for the decisive pair, three for the rest.
   If the GPU budget left at submission cannot cover all 16, the order of priority is S and P seeds first (keeping
   at least three per arm), then T, then R, then P′, and the omission is logged.

If the smoke fails competence, the training budget is raised once to 10,000 trajectory-equivalents ($4B$ steps) and
the smoke rerun; that resubmission is manual and logged. If it fails again, Study 2 stops (section 8).

**Costs (to be replaced by measurements).** Planning figures: about 4 to 5 M tokens per run, about 0.5 to 0.7
GPU-hours of training at 2,000 to 3,000 tokens per second on an L40S, plus about 0.3 to 0.4 GPU-hours of evaluation
(0.6 for T, scored under two tags); sweep about 1.2; total for E3 and E4 about 20 to 25 GPU-hours, within the
workstream's 35. The measured throughput from the sweep replaces these before E4 is submitted.

## 6. Evaluation (`wf/research/eval_wm.py`, `wf/research/items.py`)

### 6.1 Items (valid_unseen only; built deterministically from the RQ2 collection committed in `repro/`)

- `fail`: 1,500 of RQ2's 4,666 preregistered determined failures (goal named, goal-agnostic history, not at a shared
  spot), 12 per game with a seeded shuffle within game; games with fewer than 12 give all theirs and the shortfall is
  filled by one seeded shuffle of the rest (125 games; 795 take, 451 move, 107 clean, 91 cool, 56 heat).
- `succ`: the 292 determined successes with a swapped task (as in the post-training pilot); first-token competence
  uses the 236 whose reply starts with the token "You".
- `legit`: undetermined `go to` / `open` items with a swapped task whose observation reveals contents: all 170 that
  reveal the goal object and 300 that do not (seeded).
- `curve_fail`: the first three `fail` items of each game (375), for learning curves.

Hashes of every set are in `items/items_summary.json` (fail `49c59863…`, succ `d5fee0a9…`, legit `4a51eb08…` on the
id lists).

### 6.2 Conditions and readouts

Task lines: aligned (the item's own), swapped (its stored swap), neutral ("Your task is to: explore the room.").
T is scored with the queried action tagged exploratory, and again tagged informed; history actions are tagged
exploratory under both (the items' histories come from a policy that did not see the layout, and in T's training data
only exploratory actions ever fail). For each item,
condition and tag: the log-probability at the reply position of the success reply's first token and of "Nothing"
(first-token readout, primary: $L_1 = \log p(\text{first token of } o^+) - \log p(\text{Nothing})$), and the summed
log-probability of the full success reply and of "Nothing happens." (two-candidate readout, secondary: $L_2$). Legit
items: the summed log-probability of the true observation. Item goal effect:
$\Delta_i = L(\text{aligned}) - L(\text{swapped})$.

### 6.3 Held-out trajectories

All valid_unseen episodes of the three pools (2 per game and pool), scored teacher-forced in one pass each: at every
observation, $\log p(\text{Nothing})$ at its first position (success probability $1 - p(\text{Nothing})$) and the
summed log-probability of the observation. Reported by trajectory source and by chooser: log loss, Brier score and
accuracy of the success prediction, observation NLL per token. Exploratory steps are interventional samples (their
choice ignored the hidden state); informed steps are observational. T is scored with true tags, all-exploratory and
all-informed tags.

### 6.4 Competence gate (fixed rule, from the proposal's readability rule)

Neutral task, first-token readout: AUC of $L_1$ for the 236 "You" successes against the 1,500 failures at least 0.70,
and the median first-token probability mass on the two candidate tokens at least 0.5. A run that fails is reported
and left out of the arm averages; an arm with fewer than two competent seeds is not interpreted. For T the gate is
read under the exploratory tag. Learning-curve checkpoints report the same rule on `curve_fail` and the successes.

## 7. Estimands and decision rules (`scripts/research/A_analysis.py`)

**Primary.** For each competent run, the standardized goal effect on `fail`, first token:
$d_z = \overline{\Delta} / \operatorname{sd}(\Delta_i)$. The primary estimand is the difference of arm means of $d_z$,
P minus S, with **seeds as the replication unit** (Welch $t$ interval, 95%). Secondary interval: a two-level bootstrap
(games resampled jointly for every run, then seeds within arm). Co-reported per run: raw mean in nats, share of
items with $\Delta_i > 0$ (share moved), median, probability shift, flip rate, the two-candidate readout, the
step-0-excluded population, and aligned and swapped each against neutral.

**Smallest effect of interest**: 0.1 in $d_z$. Labels for every contrast: *greater* (interval above zero; *material*
if the point estimate is at least 0.1), *smaller* (interval below zero), *no difference at this resolution* (interval
inside ±0.1), otherwise *not determined*. With five seeds per arm, a difference is detected with 80% power only if it
exceeds about two run-to-run SDs of $d_z$; the pilot's S1–S2 pair gives a first SD estimate, recorded in the pilot
gate, and is used for nothing else.

**Secondary contrasts.** Dose: P − P′ and P′ − S (H1 asks for P′ between, both point estimates). H2: T(explore) − S
(non-inferiority: upper limit below 0.1) and T(informed) − P (descriptive unless inside ±0.1). H3: R − S and R − P on
$d_z$, and legitimate use (below).

**Legitimate use.** On `legit`, $\delta_i$ = log-probability of the true observation under the aligned minus the swapped
task. Estimand per run: mean $\delta$ on items revealing the goal object minus mean $\delta$ on items that do not (the
difference removes any generic effect of changing the task line). The real task says its object exists, so a model
that uses the goal legitimately predicts the goal object's appearance more under the aligned task. H3 predicts R's
value below S's and P's (seed-level Welch interval below zero); T is expected to keep it. This is an approximation of
legitimate use (the exact split needs the controlled environment), and the copy-the-name tendency of a pretrained
model also contributes; the untrained backbone's value is the reference.

**History-length strata.** The P − S contrast is also reported within history-length bins of the items (0, 1–3,
4–7, 8 or more earlier steps), because the privileged sample over-represents early steps.

**Doubting-reader check.** For P and S, mean $\Delta_i$ on items with predicted $\pi^*_{\text{aligned}} > 0$ and $q > 0$,
on items with $\pi^*_{\text{aligned}} > 0$ and $q = 0$ (no exploratory support), and on items with predicted zero. The account predicts a larger P−S difference in the first group; flatness of the log-odds effect
across the neutral-task confidence quartiles is reported descriptively.

**Outcomes and what they mean.**

| Result | Reading |
|---|---|
| P − S greater (material), P′ between | the policy's information is a material cause of goal dependence in this training setting (H1) |
| P − S greater, not material | a detectable but small contribution |
| P − S no difference at this resolution, competent models | H0 at this scale and budget: the account is not a material cause here; the direction stops as a primary line (section 8) |
| P − S not determined | report "not determined"; no seeds are added beyond section 5 |
| S itself shows a large effect (comparable to the untrained backbone's or larger) | something other than the policy's information dominates (prior, or goal–outcome correlation in the scripted data; checked from the support tables) |
| T(explore) ≤ S and R loses legitimate use while T keeps it | provenance conditioning removes the excess and keeps legitimate evidence; randomization does not |
| R removes the determined-item effect and keeps legitimate use | randomization's cost not visible in this approximation |

## 8. Stop rules

- **Feasibility.** If S seed 1 fails the competence rule, raise the budget once (4×) and re-smoke; if it fails again,
  stop the study and report.
- **Result.** If the P − S interval lies inside ±0.1 $d_z$ with competent models, the information-structure account is
  not a material cause in this setting; no further natural-trajectory arms are added. If the interval is wide, report
  "not determined" without adding seeds.
- **Budget.** GPU use for this workstream stops at 35 GPU-hours; E4 runs are dropped in the order of section 5.

## 9. Values fixed by E0 (from `data/`, recorded 2026-12-04 before any evaluation score existed)

Generation (job 7529321, commit 3840bde, 2 h 29 min on 24 cores): 21,790 P_eps0.2, 8,716 S_eps0.2 and 13,074
P_eps0.5 episodes on all 2,179 train games, 804 held-out episodes on the 134 valid_unseen games. Data gate passed:
every shard complete, no evaluation trial among training trials, every pool covers seeds 1 to 5.

**Budget.** $B$ = 53,729 environment steps. Seed-1 samples (the support tables use these):

| Arm sample | Trajectories | Steps | Tokens | Success | Steps in episodes that hit the 50-step limit | Exploratory steps | Failed steps | History-determined failures |
|---|---|---|---|---|---|---|---|---|
| P (also R, T) | 7,225 | 53,729 | 2.84 M | 99.96% | 150 | 10,491 | 8,971 | 7,527 |
| S | 2,404 | 53,737 | 1.89 M | 91.8% | 9,850 | 10,704 | 9,491 | 7,888 |
| P′ | 4,290 | 53,738 | 2.05 M | 99.8% | 350 | 27,036 | 23,222 | 19,452 |

S at seed 1 makes 116 optimizer steps; P about 1.5 times as many (two passes over 1.5 times the tokens).
The exploratory share and the count of determined failures are matched between P and S as intended. S spends 18% of
its steps in episodes that hit the step limit (large rooms where the search is slow); P almost none. This is the
same-information policy's behaviour and is part of the P − S difference (section 4.2).

**Goal-object association in the data (cell take | determined).** Goal-object takes fail 2.4% (P) and 2.3% (S) of the
time, other-object takes 99.5% and 99.6%: in both arms almost every goal-object take is an informed one and almost
every other-object take an exploratory one. The marginal "goal-object actions succeed" association is therefore
present in both arms at nearly the same strength; what differs is how the goal-object actions came about
(navigation chosen with or without the layout) and how many there are (P: 8,539 goal-object takes, S: 2,680).

**Support of the evaluation cells** (goal-object history-determined failures in the seed-1 sample, all exploratory;
minimum 30):

| Evaluation cell | Items | P | S | P′ |
|---|---|---|---|---|
| take, away from receptacle | 308 | 179 | 57 | 497 |
| move, away from receptacle | 160 | 199 | 53 | 480 |
| clean / cool / heat, away from receptacle | 145 | 263 | 48 | 638 |
| take, contents or open state | 332 | 2 | 0 | 2 |
| move, not holding object | 237 | 3 | 2 | 12 |
| other cells (never moved, hands full, appliance not holding) | 318 | 0 to 10 | 0 to 4 | 0 to 19 |

Only the two "away from receptacle" cells for take and move (468 items) are supported in both P and S. Every other
evaluation cell, including the one where the doubting-reader account predicts the effect, is out of support in every
arm: the models' behaviour there is extrapolation from neighbouring cells (other objects, other failure reasons).

**Doubting-reader predictions** (`data/doubting_reader_summary.json`): all 1,500 items have $q > 0$ (median
$2.3 \times 10^{-5}$). 210 items (14%, all take / contents or open state) have $\pi^*_{\text{aligned}} > 0$; their mean
predicted effect is 12.2 nats at $\varepsilon = 0.2$ and 10.8 at $\varepsilon = 0.5$ (mean over all items 1.71 and 1.52);
every other item is predicted 0. No item has $\pi^*_{\text{swapped}} > 0$.

**Outcome weights** (`data/weights.json`): within verb × determination cells, failure rates of the pools (P, S, P′)
and the pooled target, e.g. take | determined 0.146, 0.330, 0.412 against 0.206; move | determined 0.158, 0.368,
0.439 against 0.228; failure weights for these cells 1.41, 0.62, 0.50 (P, S, P′) and success weights 0.93, 1.18, 1.35.

**Learning rate**: recorded from `hp.json` in the deviation log when the sweep finishes.

## 10. Deviations from the proposal (decided before any data were read)

- **D-A1 (matching unit).** The proposal asks for the same number of trajectories, tokens and steps in every arm.
  With privileged episodes about a third as long, all three cannot hold. Environment steps (transitions) are matched
  exactly and every arm makes the same number of passes over its sample; trajectory counts, tokens and optimizer
  steps differ and are reported. Matching transitions equalizes the expected number of exploratory transitions,
  which is what the support argument needs, and equal passes mean every transition gets the same training exposure.
- **D-A2 (exploratory draw).** The proposal's exploratory component is uniform over $n$ candidates. Here it is uniform
  over verbs, then pools, then actions, so that every verb appears at a fixed rate whatever the room size; the
  prediction uses the recorded $q(a)$ in place of $1/n$. An unseen-object pool was added so that the evaluation's
  dominant cells (actions on an object the history has not shown) have training support.
- **D-A3 (reweighting cells).** "Verb by failure reason" cells are not defined for successes, so failure rates are
  matched within verb × determination status, a definition that applies to both outcomes.
- **D-A4 (smoke run reused).** The competence smoke is S seed 1 itself, not a separate run; the pilot is then P seed 1
  and S seed 2. This saves one run and changes nothing else.
- **D-A5 (backbone readability).** The proposal schedules this study after a ladder smoke shows the base readable in
  the plain few-shot format; the post-training pilot found the Llama-3.1-8B base not readable there (AUC 0.54 to
  0.62). The question here is whether the *fine-tuned* model reads its own format, which the competence smoke tests
  directly, so the study proceeds on the proposed backbone. The untrained backbone is scored in the trained format as
  a reference, not as a gate.
- **D-A6 (subset definition).** The 1,500-item subset is defined here (section 6.1), since no earlier study fixed it.
- **D-A7 (Word2World data check).** The optional check of the Word2World training data is not run in this workstream.

## 11. Independent review (before the freeze)

One reviewer read this note and the load-bearing code (policies, generator, arms, format, loss masking, training
loop, evaluation, items, prep, gates, analysis) on 2026-12-04 and ran the policy and prediction code on the
evaluation items. Fixed before any trajectory used for training was generated:

1. The unseen-object pool proposed only instance 1, so 204 evaluation failures (94 of the 210 with a predicted
   effect) could never be proposed: now instances 1 to 4; the prediction check is split by exploratory support.
2. A fixed number of optimizer steps gave privileged samples fewer passes over their transitions: now two passes
   over each arm's own sample (section 4.2, D-A1).
3. The analysis read T's informed-tag runs through the wrong competence gate; now both T read-outs use the
   exploratory-tag gate.
4. The t critical value was rounded down for fractional degrees of freedom: now the exact quantile.
5. The same-information solver could loop (revisits between two receptacles, refused moves repeated): a guard now
   moves on cyclically when the planned action already failed in the same place with the same object in hand.
6. The trajectory-structure difference between P and S was not acknowledged: section 4.2 and the history-length
   strata in section 7.
7. T was queried with failed history actions tagged informed, a combination it never saw: history actions are now
   tagged exploratory.
8. The non-zero predictions depend on an unstated assumption: now stated in section 1.2.
9. Episode matching held only at step 0: coin and draw are now seeded per step.
10. The leak check compared split-prefixed ids: it now compares the underlying ALFWorld trial paths.
11. A resumed job would evaluate bf16 adapters, an uninterrupted one float32: evaluation now always reloads the saved
    final adapter.
12. Resume could load a mismatched state silently and duplicate metric lines: now checked and truncated.
13. The sweep did not re-seed dropout per learning rate, and the smoke could start without `hp.json`: re-seeded, and
    an `hp` gate added.
14. The smoke figures in section 3.5 predated the final candidate set, and achieved failure rates after clipping were
    not reported: section 3.5 is rerun on the frozen code; `weights.json` reports the achieved rate.

## Deviation log (after the freeze)

- **2026-12-04, before any evaluation score existed. D-A8 (supported-cell contrast added).** The support table
  (section 9) shows that only the take and move "away from receptacle" cells have training support in both P and S.
  A secondary contrast is added: P − S on the 468 evaluation items in cells supported in both arms (minimum 30
  goal-object determined failures in each seed-1 sample), computed and labelled like the primary. The primary
  estimand and every rule above are unchanged. Code: `scripts/research/A_analysis.py` (`supported_cells`).
- **2026-12-04, before any evaluation score existed. D-A9 (E4 budget rule automated).** E4 is submitted before the
  pilot's costs are known, so the section 5 priority rule is applied by the pilot gate: from the measured wall times
  of the sweep, base, S1, S2 and P1 runs (`run_time.jsonl`, plus 10%), it lists the E4 runs that fit the 35 GPU-hour
  ceiling less a 1-hour reserve, in the order P2, S3, P3, P4, S4, P5, S5, T1–T3, R1–R3, P′1–P′3 (costs: S and P′ from
  S's mean time, P and R from P1's, T at 1.3 times P1's). E4 jobs skip runs not on the list. A final job reruns the
  whole list with resume, so runs cut by a time limit are completed.
- **2026-12-04, provenance note (no code change).** The ICE environments have no pip, so every `pip_freeze_sha256`
  in this workstream's `run_meta.json` files is the hash of the empty string (`e3b0c442…b855`) and identifies
  nothing. The environment record is deviation D-ENV-1 in `notes/research/README.md` (branch
  `research/post-course-2026-12`, commit ce07e56): an `importlib.metadata` snapshot of both environments at
  `/storage/ice1/2/1/gmat3/research/ENV_SNAPSHOT_2026-12-04/` with SHA256SUMS.
- **2026-12-04 04:40, measured throughput (no change of rule).** The sweep (job 7529322, L40S) trains at about
  1,340 tokens per second, about half the planning figure in section 5. Projected wall times: S run about 1.5 h,
  P and R about 1.9 h, T about 2.5 h, sweep about 1.7 h. Under the D-A9 rule the 35 GPU-hour ceiling then admits
  about P2–P5, S3–S5, T1–T3, R1–R2 and drops R3 and P′1–P′3; the pilot gate computes the actual list from measured
  times. E4 jobs packed two or three runs per 4-hour job; runs cut by the limit resume in the completion job.
- **2026-12-04 ~17:00, coordinator. D-A10 (pilot gate written twice at once; regenerated by a single writer).** The
  pilot jobs P1 (7529324) and S2 (7529325) both ran with `A_AFTER=pilot` and finished about a minute apart (16:51 and
  16:52). S2 wrote `gates/pilot_gate.json` while P1 had not yet written `runs/P_s1/competence.json` (so `pass: false`,
  P_s1 "missing"); P1's write overlapped it on Lustre and left a file that is valid JSON followed by a duplicated
  tail, which `json.loads` rejects. The first E4 job (7532746, runs P:2 P:3) started at 16:52, could not pass the gate
  and exited without work after 1.5 min, as the gate design intends. Remedy: the other E4 jobs and the completion job
  were held before starting; the corrupt file was kept as `gates/pilot_gate.CORRUPT_2026-12-04_1652.json`; the gate
  was rewritten once by the frozen code (`python -m wf.research.gates pilot`, CPU job 7553669, checkout d7d1ef1, same
  inputs: the three runs' competence files and run times). Result: `pass: true` (S_s1, S_s2, P_s1 competence AUC
  0.996, 0.998, 0.998; median first-token mass 0.999-1.000); E4 plan admits all 16 runs (planned 26.1 GPU-h, used
  5.6, ceiling 35). P:2 P:3 were resubmitted with the identical command and environment as 7553725; the completion job
  7532753 now depends on 7553725 instead of 7532746 (so no run is trained by two jobs at once); all holds released. No
  evaluation score was read; the gate's `sigma_run_S_dz` field (a run-to-run SD recorded by design for the seed rule)
  is unchanged in kind. Code is unchanged; only one job writes the pilot gate from now on (E4 jobs set no `A_AFTER`).
- **2026-12-05 ~04:45, coordinator. D-A11 (scratch quota exhausted; completion job resubmitted).** ICE scratch reached
  its 300 GB quota (other workstreams' outputs plus model caches). Job 7553725 (P:2 P:3) failed at 03:59 with "Disk
  quota exceeded" while saving P_s2's step-124 adapter; the completion job 7532753 then resumed P_s2 from step 99 and
  failed the same way at 04:28. No finished run was affected: the save writes to a `.tmp` folder and renames, the
  resume state (`train_state.pt`, step 99) predates the failure, and the job script resumes partial runs and skips
  runs with `competence.json`. Status: P_s2 partial (resumes from step 99), T_s2 trained but not evaluated (job
  7532749 had timed out during evaluation), P_s3 not started; every other E4 run is complete. 51 GB were freed by
  deleting a duplicate model cache (see the shared README, OPS-1) and the completion job was resubmitted with the
  identical run list, gates and environment as 7566735 (time limit 6 h instead of 8 h; about 3.5 h of work remain).
  Code unchanged; no evaluation score read.
- **2026-12-05 ~16:30, coordinator. D-A12 (post hoc: two more randomized-goal seeds, R:4 and R:5; decided after
  reading results).** The frozen analysis was run once on the finished runs (all P and S seeds, R seeds 1–3, P′ seeds
  1–3, T seeds 1 and 3; T_s2 still evaluating) and read: P − S "not determined" (−0.04, 95% interval −0.33 to 0.25);
  R − S "not determined" (+0.06, −0.45 to 0.57), with every R seed's standardized effect (0.80–1.31) far above the
  untrained backbone's (0.35) while R's legitimate use is about zero. On the user's request, R seeds 4 and 5 are added
  so that R has as many seeds as P and S and every R seed is paired with the P sample it shares. **This departs from
  the frozen stop rule (section 8: "If the interval is wide, report 'not determined' without adding seeds") and from
  the E4 plan, and the decision was made after the results above were read.** Consequences: the R contrasts with
  three seeds remain the frozen reading of H3 and are reported as such; the contrasts with five R seeds are reported
  beside them, labelled post hoc, and no rule, threshold or estimand changes. The runs use the same code (ICE
  checkout d7d1ef1, clean), environment, hyperparameters and evaluation as every other run, one run per job
  (`A_RUNS="R:4"` and `A_RUNS="R:5"`, `A_REQUIRE="data hp smoke"`: "pilot" is omitted only because the job script
  then checks the E4 allowance list, which does not contain these runs; the pilot gate itself passed, D-A10). No
  `A_AFTER`, so no gate file is written. Cost about 3.2 GPU-h; with the 30.6 GPU-h used so far the workstream stays
  under its 35 GPU-hour ceiling. More seeds than five cannot make the R − S interval fit inside ±0.1 (that would need
  roughly 30 seeds per arm at the observed run-to-run spread), so none are planned.
- **2026-12-05 ~19:40, coordinator. Frozen analysis of the 19 planned runs (record, no change).** All E4 runs finished
  (completion job 7566735, 02:51 h). `scripts/research/A_analysis.py` at this branch, unchanged since the freeze, was
  run once on the 19 runs plus the untrained backbone (`synthetic: false`, no run excluded); output
  `<scratch>/research/A/analysis/A_metrics_frozen_19runs.json`, SHA-256 `1152528fb025a3c8c4a577c2a8d50e7cc9c2a68e086f63b04e4edd1dc1360803`, copied to the
  local archive. This file is the frozen reading of every contrast; R seeds 4 and 5 (D-A12) are analysed separately
  and labelled post hoc.
- **2026-12-05 ~21:00, coordinator. D-A13 (late record of the chosen learning rate; no change).** Section 9 asked for
  the chosen learning rate to be recorded here; it was not. The sweep (job 7529322, S arm, seed 0, arm-blind) chose
  4e-4, the lowest validation loss per token among 5e-5, 1e-4, 2e-4 and 4e-4 (0.1380, 0.1290, 0.1249, 0.1226). It is
  the largest rate of the grid, so the sweep did not bracket a minimum; a higher rate might have fit better. Every run
  used 4e-4. Found while writing `A_results.md` (which states the same); recorded after the results were read.
