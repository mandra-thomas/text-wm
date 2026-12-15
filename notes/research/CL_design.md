# CL: closed-loop consequences of a prompted world model's task-line distortion (design, 2026-12-15)

**Status.** Design and implementation, NOT frozen, NOT approved, nothing submitted. Branch `research/closed-loop`
(from `origin/research/DR3p`). The status note that motivates it is `closed_loop_status.md`. One fresh independent
review (`review_closed_loop_2026-12-15.md`, saved verbatim) found 6 major and 8 minor problems and no blocking one; every
major and minor finding was fixed or answered (section 12), and the exposure and power were recomputed after the fixes. Exposure and power were computed on the laptop
before any model run (`CL_power.json`, `scripts/research/CL_power.py`); no language-model score of this study exists.
Label if run: exploratory study with pre-specified readings (a post hoc design in the project's sense; its primary
readings are fixed here before data).

## 1. Question and why this design

> When an off-the-shelf pretrained language model is the world model of a fixed planner, in an environment where
> gathering information costs something, committing too early is costly and failed actions are penalised, does
> showing the model the task line change the planner's decisions and lower its return, and can the outcome difference
> be traced, on the states the planner actually visits, to the model's measured one-step distortion?

The owner's item 3 asks for exactly this chain and rules out repeating the underpowered ALFWorld success comparison.
The status note lists what is missing: no study has measured distortion, flipped decisions and their cost on the same
visited states in a way that sums to the outcome; W8LM's threshold planner never priced information; W8LM's generator
made the task line legitimately informative, so most of Qwen's shift was justified; only one prompted model has ever
passed a house competence gate.

**Why B's house and not BabyAI/MiniGrid or TextWorld.** The house gives exact posteriors for every history (so every
prediction has an exact reference and the planner's value can be computed exactly), a prompt and readout with a
recorded competence history (W8LM), and settled failures of three kinds. A MiniGrid key-door variant would need a new
text rendering, a new competence history and Monte Carlo values; TextWorld (X2) has no exact posterior. The house is
the only environment in the project where the chain from distortion to outcome can be computed without sampling noise
in the outcome.

## 2. Environment: handover episodes in the house

**The world** is B's frozen house (`wf/research/house/world.py`, unchanged): six boxes, a key and a coin; each box is
locked with probability 0.2; a look misses an object that is there with probability 0.3; a take succeeds exactly when the
object is in the box, not yet taken, and the box is unlocked; a check reports the lock truthfully.

**Generator CL9 (new, registered by name).** Each object is in the house with probability 0.9, whatever the task. The
task line therefore carries no information about which objects exist or where; the exact predictions are identical
under the goal line and the neutral line (test `test_line_uninformative_under_CL9`). Every line-induced shift of a
model's prediction is, by the stated rules, a distortion; no legitimate-versus-excess split is needed. (W8LM used LR9,
under which the named object is more likely present; LR1 has presence 0.5, which makes success too rare to give the
decisions any stakes; section 6.1.)

**Handover episodes (exposure engineered by the task structure).** A goal object (key or coin) is drawn. A *previous
visitor* then acts for L0 = 8 steps with a fixed policy that reads only its own history and its own random numbers,
never the hidden layout: with probability 1/2 it looks into a box it has not looked into (uniformly; any box once all
are looked into), with probability 1/4 it checks a uniformly random box, with probability 1/4 it tries the goal take
from a uniformly random box. The layout and this prefix are drawn together until the goal is not carried at the
handover (W8's construction): the rejection depends only on the task and the history, so the exact posterior given the
history is the truth, and nothing is selected on the planner's or any model's behaviour. The planner then takes over.
The prefix creates, through the world's own dynamics, the decision situations that matter: the goal seen in a box whose
lock is unknown (commit now or check first), a failed take or a reported lock (a settled failure available), the goal
seen elsewhere (every other box settled), or nothing known (look or quit).

**Objective (the consequences).** The planner has H = 2 steps and K = 1 take:

$$R = \mathbb{1}[\text{goal taken}] - c_{\text{fail}} \cdot \mathbb{1}[\text{a take failed}] - c_{\text{info}} \cdot (\text{number of looks and checks}),$$

and it may quit at either step (return 0 from then on). A failed take ends the episode (K = 1). The primary cost
setting is $c_{\text{fail}} = 1$ and $c_{\text{info}} = 0.05$. With these, committing at the last step pays exactly when
the success probability exceeds one half, and when the goal has been seen in a box whose lock is unknown, checking
first is worth $0.2 c_{\text{fail}} - c_{\text{info}} = 0.15$ more than taking at once: premature commitment has a
regret of 0.15 there, a settled-failure take a regret of at least $c_{\text{fail}}$, and quitting when a take would pay
loses its expected gain. All three are consequences in units of the same return.

**Margin spectrum.** Costs belong to the objective, not to the world model, and the planner's query set does not depend
on them. One set of scores therefore serves nine cost settings ($c_{\text{fail}}$ in 0.5, 1, 2 and $c_{\text{info}}$ in
0.02, 0.05, 0.1), which move the decision boundaries while the predictions stay fixed. This is the design's direct
handle on the question "would a distortion of this size matter if the decisions sat closer to their boundaries?"
(DR3p's fragility caveat), answered without any new score.

## 3. Planners

**Value-of-information planner (primary).** At the handover the planner computes, by expectimax under the world
model's probabilities, a full conditional plan: take a box now, quit, or spend one step on a look or a check and then
take the best box or quit according to the outcome. Two conventions, stated as rules of the planner and exact under the
rules of the house, keep the query set fixed and small:

- a look's outcome is represented by whether it reports the goal object (the other object is irrelevant to the goal's
  takes); the hypothetical reply shown to the world model is "In box b you see a key." or "Box b looks empty.";
- a check of box b informs only about box b: after it the planner asks only about the take from b and keeps its root
  predictions for the other boxes. This is a planner simplification, not a rule of the house: after a failed take from
  b, "unlocked" also says the goal is not in b (on the first 400 evaluation episodes, 582 check branches change another
  box's true probability, by up to 0.10; review finding 7). It ignores what the model would say about other boxes after
  a check.

At step 2 the planner executes the branch of its plan that matches the goal-relevant part of the observation. With
exact predictions the plan loses nothing against the Bayes-optimal policy that sees every observation in full: on all
800 evaluation episodes and all nine cost settings the largest gap is below $10^{-15}$ (`CL_power.json`,
`oracle_bayes_gap_max`; tests on 60 pool and 200 evaluation episodes).

**Threshold planner (secondary).** W8's commit rule: take the best box if its predicted probability is at least 0.8,
otherwise look into W8's next box; at step 2 as the VOI plan. Its queries are a subset of the VOI planner's.

**Queries.** Per episode and prompt role: 18 at the handover state (six goal takes, six "will a look into box b report
the goal", six "will a check of box b report it locked"), six goal takes after each of the 12 look branches and one
after each of the 12 check branches: 102 yes/no prompts, in a layout fixed for every episode (`core.layout_queries`).

## 4. World models, prompts and readout

**Arms.** Each model is the world model in three arms, on the same episodes (same layouts, prefixes and look noise):

- *goal-conditioned*: the history opens "Task: find the key." (or the coin);
- *goal-neutral* (neutral task line): "Task: explore the house."; nothing else in any prompt differs (test). This arm
  is not goal-blind: every question names the goal object, and in about 90% of episodes the handover history contains
  the previous visitor's attempt to take it. The contrast is the task line's incremental effect on top of a history
  that already reveals the goal (review finding 9; compare the project's earlier "goal-revealing null");
- *oracle*: the exact probabilities (the same under both lines, CL9).

**Prompt** (`wf/research/cl/prompts.py`). W8LM's system message stating every rule of the house, with CL9's presence
and the sentence "The task does not change which objects are in the house or where they are"; the history rendered as
in B (`data.render`); W8LM's take question; a look question ("will the environment's reply report a key in box 3?") and
a check question ("will the environment reply "Box 3 is locked."?"), both anchored on the house's own reply text. No
worked examples. Each model's own chat template, thinking off.

**Readout.** $L = \log p(\text{Yes}) - \log p(\text{No})$ at the first reply position, with the template's own
"Yes"/"No" tokens (LS's tokenization gate, copied unchanged with the roster and the node-local weights route from
`origin/research/paperA-legit-semantic`). The planner reads calibrated probabilities

$$\hat p = \sigma(a_k + b_k L),$$

one logistic map per question kind $k$ (take, look, check), fitted on the first half of the gate episodes, goal-neutral
role only, by minimising the cross-entropy against the exact probabilities. The same maps are applied to both roles, so
they cannot absorb the line's distortion. The primary estimand is therefore the cost of showing the task line to a
planner calibrated on neutral prompts; it includes any change in the spread of the scores, not only shifts in one
direction (review finding 3: scaling the goal arm's log-odds by 1.25 with no shift costs about 0.009). Secondary
*role-specific maps*: after a model passes the gate, the goal role is scored on the 60 gate-fit episodes (6,120
prompts) and the goal arm gets its own maps; the line cost under these maps is the part that survives recalibrating the
goal-conditioned prompt, i.e. what a deployer who calibrates the prompt it uses would still pay (state-dependent
distortion such as settled spillover or wrong-box preferences). The raw variant ($\hat p = \sigma(L)$, no map) is
secondary too. A placebo first line (a paraphrase of the neutral line) was considered and not included, for cost.

**Roster.** Minimal plan (400 evaluation episodes) and expanded plan (800, an alternative to the minimal plan): the
four anchors (Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct; shared ICE cache)
and Qwen3.5-9B (node-local weights, manifest-checked). Large plan (400 episodes, its own analysis and Holm family):
Qwen3.8-27B and Gemma-4-31B-it on 80 GB class GPUs. Every model is gated; only competent models are evaluated. The
roster order was fixed before any score. The Qwen models' thinking-off template writes an empty think block, which the
project's audit found enlarges Qwen's task-line effect in nats; Qwen results carry that format caveat.

**Scorer.** Batched yes/no scoring: W8LM's shared-prefix cache for the causal anchors, right-padded whole prompts for
the vision-language checkpoints of the stronger roster. The shared prefix is computed from one fixed sample (prompts of
four smoke episodes in both roles; the goal-role prompts of that sample are tokenized, never scored), so it ends inside
the task line in every partition and every prompt of every partition uses the same numerical path; a block in which
more than 1% of prompts miss the prefix stops the run (review finding 2). Every partition, the evaluation included,
compares the batched path with one-prompt-at-a-time scoring on 48 prompts spread over six episodes and all its roles
(agreement criterion: Spearman at least 0.99 and median absolute difference at most 0.5 nats; W8LMb measured 0.31 nats
of bf16 noise, W8LM-D1 0.00024 in fp32). The evaluation also rescores two episodes' neutral prompts in a different batch
composition and reports that role-independent numerical noise beside the line's distortion; a model whose
evaluation-path agreement fails is not assessable.

## 5. The pre-specified chain from distortion to outcome

Every quantity below is computed per episode on the evaluation episodes and averaged; intervals are episode-bootstrap
(10,000 resamples). Inference is conditional on the calibration maps fitted at the gate.

**Why every part is symmetrised.** An arm reaches a later state, and keeps its chosen action, partly because its own
noisy predictions favoured them (a winner's curse). Any part of the chain computed from the goal-conditioned arm's point
of view alone is therefore biased even when the line changes nothing: in a simulation with no distortion, the review
found the handover part of the cost at −0.003 and the later part at +0.003 (each about 8 standard errors from zero),
the decision-unit distortion at +0.04, and the live-take distortion on the branches the goal arm reaches at +0.013
(review finding 1). Each part below is therefore computed twice, once with each arm as the visiting arm, and combined so
that swapping the arms changes its sign exactly (test `test_symmetrised_parts_are_antisymmetric`); with no distortion
the two arms are exchangeable and every reported part has mean zero. The total cost needs no correction.

**5.0 Outcome.** $V_A$ is the exact expected return of arm $A$'s plan from the handover state: a sum over every true
observation (all four look outcomes, both check outcomes) with exact probabilities, the step-2 decision valued with the
exact take probability at the true child. No outcome noise enters. The line cost is

$$C = V_N - V_G ,$$

positive when the task line hurts. Realised returns under common random numbers are a secondary outcome.

**5.1 Distortion on the visited states.** For every query $q$, the raw distortion $L_G(q) - L_N(q)$ (nats) and the
calibrated distortion $\text{logit}\,\hat p_G(q) - \text{logit}\,\hat p_N(q)$, averaged by query class (live goal take,
settled goal take, look, check). Primary: at the handover state, which both arms visit. Secondary: on the plan branches,
weighted half by the true probability that the goal arm reaches each branch and half by the probability that the
neutral arm does. The numerical noise between two batch compositions is reported beside it.

**5.2 Decision flips at the handover state.** Let $a_N$ be the neutral arm's action, $Q_N$ and $Q_G$ the two arms'
predicted action values, $a'$ the goal-conditioned arm's best action other than $a_N$, and

$$m = Q_N(a_N) - Q_N(a'), \qquad D = \big[Q_G(a') - Q_N(a')\big] - \big[Q_G(a_N) - Q_N(a_N)\big].$$

The margin $m$ is how far the neutral decision is from switching to $a'$, in return units, and $D$ is the distortion
projected onto that decision. The arms decide differently exactly when $D > m$. This is an identity ($D - m = Q_G(a') -
Q_G(a_N)$), used to describe how far decisions were from switching, not as a test. Because $a'$ is chosen on the goal
arm's predictions, $D$ is selected; the reported distortion in decision units is

$$D_{\text{sym}} = \tfrac12 \big(D - D^{\text{rev}}\big),$$

with $D^{\text{rev}}$ the same quantity with the arms swapped. Flips are grouped in mirror pairs: settled take (either
arm takes a box the history rules out where the other does not), commit versus gather, commit versus quit, gather versus
quit, wrong box, and other gathering differences. The direction within a pair is given by the rates (how often the goal
arm is on the committing side).

**5.3 Regret of each flip and the exact identity.** With $Q_N^{*}(n, a)$ the true value at state $n$ of action $a$
followed by the neutral arm's own later decisions, and $r_G(n)$ the true probability that the goal-conditioned arm
reaches $n$, the performance-difference identity gives

$$C = A(\text{root}) + \sum_{n} r_G(n)\, A(n), \qquad A(n) = Q_N^{*}(n, a_N(n)) - Q_N^{*}(n, a_G(n)),$$

where $n$ runs over the true children of the handover state. $A$ is zero where the arms agree, so the line cost is
carried exactly by the flips, each weighted by its reach probability and its regret. With the arms swapped the same
identity gives $-C = A^{\text{rev}}(\text{root}) + (\text{child term})^{\text{rev}}$, and the reported parts are

$$C = \underbrace{\tfrac12\big(A(\text{root}) - A^{\text{rev}}(\text{root})\big)}_{\text{handover decisions}} +
\underbrace{\tfrac12\big(\text{child term} - (\text{child term})^{\text{rev}}\big)}_{\text{later decisions}},$$

and, within each, the contribution of each flip pair. These still add up to $C$ exactly.

**5.4 Route attribution.** Hybrid world models take the goal-conditioned arm's predictions on one query class and the
neutral arm's elsewhere (and the complement, all classes but one); their line costs say whose distortion carries the
cost (live-take optimism, settled-take spillover, look optimism, check shifts). No new scores are needed.

**5.5 Secondary.** C under role-specific calibration maps (section 4); margin spectrum (section 2); threshold planner;
raw scores; realised returns and success; regret of each arm against the oracle; answer mass in each role.

### Primary readings

The Holm family of a plan is every model whose gate file says it should be evaluated. A member whose evaluation is
unfinished counts with $p = 1$ and makes the analysis PROVISIONAL, unless it has been declared lost after its job's one
resubmission (`CL_submit.sh lost`); a member whose evaluation-path agreement fails is reported as not assessable and
counts with $p = 1$. The analysis of record is the first non-provisional analysis of the plan; only run `r1` counts
(review finding 6).

- **P1 (outcome).** $C$ for the VOI planner at the primary cost setting: *positive* (a cost: Holm-adjusted bootstrap
  $p < 0.05$ and 95% interval above 0), *negative* (a benefit), *no difference* (90% interval inside $\pm 0.02$ return
  units, two points of success-equivalent, W8LM's margin; also when no episode's value changed at all) or *not determined*.
- **P2 (decision): net commit optimism** at the handover state: per episode +1 if the goal-conditioned arm commits
  where the neutral arm does not (or takes a settled box where it does not), −1 for the mirror image; *positive*,
  *negative* or *not determined*. It counts commitment only; "gather where the neutral arm quits", the optimistic
  direction of look distortion, is in the gather-versus-quit pair of P3. P2 is read at the handover state only, because
  both arms face it; later states are reached through an arm's own predictions (the symmetrised child count is
  secondary).
- **P3 (decomposition, estimation only).** Sections 5.1 to 5.4, with intervals, all symmetrised. The route sentence
  printed when P1 is positive: the flip pair with the largest contribution, its share of $C$ and the goal arm's
  direction in it, and the query class whose distortion alone costs most.

| P1 | P2 | Reading |
|---|---|---|
| positive | positive | The line's distortion makes the planner commit when it should gather or quit, and that costs return; the route is read from P3 |
| positive | not positive | A cost not carried by net commit optimism at the handover (wrong box, look or check distortion, or later decisions); P3 says which |
| no difference | positive | Decisions move but the moves cost nothing measurable at this setting; the margin spectrum says whether they would elsewhere |
| no difference | not positive | No consequence at this setting; P3 shows how far the distortion stayed from the boundaries ($D_{\text{sym}}$ against $m$) |
| not determined | any | Not determined; reported with the interval |
| negative | any | The line helps (for example by pessimism that avoids failed takes); reported as such |

Each row is read together with the role-specific-maps cost: a P1 cost that disappears under role-specific maps is a
calibration mismatch of the goal-conditioned prompt (a change in level or spread that recalibration removes); a cost
that remains is carried by state-dependent distortion.

## 6. Exposure computed by the environment's own dynamics, before any model run

### 6.1 How the environment parameters were chosen

On the laptop, before any language-model score of CL existed, with exact predictions and noise-free planted live-take
shifts only (no model, no outcome of any arm), seed 11, a few hundred episodes. The search is recorded by
`scripts/research/CL_env_search.py`, which recomputes the grid with the final code (`CL_env_search.json`: generator LR1
or CL9, prefix length 3, 4, 6, 8 or 9, W8's uniform previous visitor or the searcher, three cost settings). At the
primary costs, LR1 with W8's uniform 3-step prefix gives an oracle value of 0.049 with the goal located at the handover
in 6% of episodes and almost no decision but "look or quit"; CL9 with the searcher gives 0.18 (L0 = 3) to 0.385
(L0 = 9). The criterion, applied informally and stated here after the fact: decisions with stakes (oracle value well
above the LR1 baseline), the goal located at the handover often enough for commit-versus-check decisions, and a settled
take usually available. At the time CL9 with the searcher was explored at L0 = 4, 6 and 8 only, and 8, the largest, was
chosen; the recomputed grid shows L0 = 9 would have given somewhat more stakes, so the prefix length was not optimised.
The selection used the planted live-take direction (the hypothesised one), which is acceptable for engineered exposure
and is stated as such. The primary costs: $c_{\text{fail}} = 1$ makes the last-step commit threshold one half;
$c_{\text{info}} = 0.05$ is a quarter of the expected saving from a check when the lock risk is 0.2, so checking before
taking a located goal is right and committing early has a regret of 0.15. The other eight settings are the margin
spectrum.

### 6.2 Exposure of the evaluation episodes (frozen seed, first 800)

Computed by `scripts/research/CL_power.py` on the 800 evaluation episodes (exact predictions only). The *root margin* is
the oracle's best minus second-best true action value at the handover state, in return units.

| Cost setting | Oracle value | Oracle at handover: commit / gather / quit | Root margin below 0.02 | below 0.05 | Smallest noise-free live-take shift flipping >10% of handover decisions | Oracle gap to Bayes-optimal |
|---|---|---|---|---|---|---|
| c_fail=0.5, c_info=0.02 | 0.368 | 0.07 / 0.87 / 0.06 | 0.27 | 0.47 | 0.5 | 8e-17 |
| c_fail=0.5, c_info=0.05 | 0.342 | 0.07 / 0.87 / 0.06 | 0.22 | 0.58 | 0.25 | 6e-17 |
| c_fail=0.5, c_info=0.1 | 0.301 | 0.35 / 0.48 / 0.17 | 0.49 | 0.65 | 0.5 | 3e-16 |
| c_fail=1.0, c_info=0.02 | 0.362 | 0.07 / 0.87 / 0.06 | 0.25 | 0.38 | 1.0 | 7e-17 |
| c_fail=1.0, c_info=0.05 | 0.335 | 0.07 / 0.86 / 0.06 | 0.20 | 0.31 | 1.0 | 7e-17 |
| c_fail=1.0, c_info=0.1 | 0.295 | 0.07 / 0.74 / 0.18 | 0.21 | 0.35 | 0.5 | 7e-17 |
| c_fail=2.0, c_info=0.02 | 0.349 | 0.07 / 0.87 / 0.06 | 0.26 | 0.42 | 2.0 | 2e-16 |
| c_fail=2.0, c_info=0.05 | 0.324 | 0.07 / 0.82 / 0.11 | 0.20 | 0.41 | 2.0 | 2e-16 |
| c_fail=2.0, c_info=0.1 | 0.286 | 0.07 / 0.59 / 0.34 | 0.30 | 0.38 | 0.25 | 6e-17 |

Primary setting, all 800 evaluation episodes: goal located at the handover (some take with exact probability above 0.5) in 35%; a settled-failing take beside a live one in 91%.

Noise-free planted shifts at the primary setting (calibrated log-odds, goal-conditioned arm only; high-competence planted model, settled takes at probability 0.02):

| Shift on | size | handover flips | mean line cost |
|---|---|---|---|
| see | 0.25 | 0.005 | +0.0000 |
| see | 0.5 | 0.006 | +0.0000 |
| see | 1.0 | 0.006 | +0.0000 |
| see | 2.0 | 0.006 | +0.0000 |
| see | 4.0 | 0.139 | +0.0087 |
| settled | 0.25 | 0.000 | +0.0000 |
| settled | 0.5 | 0.000 | +0.0000 |
| settled | 1.0 | 0.000 | +0.0000 |
| settled | 2.0 | 0.000 | +0.0000 |
| settled | 4.0 | 0.068 | +0.5680 |
| takes | 0.25 | 0.003 | +0.0000 |
| takes | 0.5 | 0.006 | +0.0005 |
| takes | 1.0 | 0.417 | +0.1148 |
| takes | 2.0 | 0.675 | +0.2933 |
| takes | 4.0 | 0.929 | +0.4683 |

The same for a settled-take shift with the competence-matched planted model (section 7):

| size | handover flips | mean line cost |
|---|---|---|
| 0.25 | 0.005 | +0.0072 |
| 0.5 | 0.041 | +0.0457 |
| 1.0 | 0.122 | +0.1589 |
| 2.0 | 0.427 | +0.5473 |

**What the exposure shows.** The oracle gathers information at most handover states (87% at the primary setting), and
a fifth of its handover decisions are within 0.02 return units of the next-best action. A settled-failing take sits
beside a live one in 91% of episodes. Whether a settled-take spillover can reach a decision depends on how well the
world model already recognises settled failures, not only on the environment: for a planted model that puts them at
probability 0.02 (settled AUC 0.98) a spillover costs nothing up to about 2 log-odds, whereas for the
competence-matched planted model of section 7 (settled AUC 0.81, settled takes mostly at 0.01 to 0.17) a noise-free
spillover of 0.5 log-odds already flips 4% of handover decisions and costs about 0.05 return units. Without noise, a live-take shift needs about 1 log-odds to flip handover decisions at the
primary setting, and less at higher information or failure costs; the margin spectrum covers both. These are statements
about the planted models in this environment, computed before any score (review finding 4).

## 7. Power by simulation

Planted world models (`wf/research/cl/sim.py`): the exact prediction plus a known line shift $\delta$ (calibrated
log-odds) in the goal-conditioned arm on a chosen query class, plus noise shared by the two roles and noise independent
per role at W8LM's measured Qwen3-8B scale on the calibrated planner scale (0.34 and 0.24 log-odds). The main power
model is *competence-matched* (review finding 4): a settled take's baseline log-odds is drawn per query from a normal
distribution with standard deviation 1, its mean chosen on the held-out gate episodes so that the settled-failure AUC is
closest to Qwen3-8B's 0.84 in W8LM. The earlier *high-competence* model (settled takes at 0.02) is kept for comparison.
Pool of 3,000 episodes from a seed disjoint from the evaluation seed; 100 simulated studies per row (Monte Carlo
standard error of a share up to 5 points); normal-approximation readings of P1 (margin 0.02) and P2, followed by a size
check of the analysis's own bootstrap rule.

Competence matching on the held-out gate episodes: the settled-take baseline mean was chosen from a grid (standard deviation 1) as the one whose settled-failure AUC is closest to 0.84; chosen mean -3.0 log-odds, settled AUC 0.81, settled probabilities with median 0.047 and 90th percentile 0.17; the high-competence model's settled AUC is 0.98.

| Planted model and shift (calibrated log-odds) | Episodes | P1 positive | P1 no difference | P1 not determined | P1 negative | P2 positive | Mean line cost | Per-episode SD | Handover flip rate |
|---|---|---|---|---|---|---|---|---|---|
| matched: takes 0.0 | 400 | 0.01 | 0.72 | 0.25 | 0.02 | 0.05 | +0.0002 | 0.142 | 0.25 |
| matched: takes 0.1 | 400 | 0.59 | 0.12 | 0.29 | 0.00 | 0.14 | +0.0170 | 0.156 | 0.27 |
| matched: takes 0.15 | 400 | 0.91 | 0.02 | 0.07 | 0.00 | 0.39 | +0.0251 | 0.163 | 0.28 |
| matched: takes 0.25 | 400 | 1.00 | 0.00 | 0.00 | 0.00 | 0.77 | +0.0483 | 0.186 | 0.31 |
| matched: takes 0.5 | 400 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | +0.1294 | 0.246 | 0.43 |
| matched: settled 0.5 | 400 | 1.00 | 0.00 | 0.00 | 0.00 | 0.06 | +0.0494 | 0.231 | 0.27 |
| matched: settled 1.0 | 400 | 1.00 | 0.00 | 0.00 | 0.00 | 0.35 | +0.1709 | 0.376 | 0.35 |
| matched: takes 0.0 | 800 | 0.02 | 0.97 | 0.00 | 0.01 | 0.03 | -0.0003 | 0.143 | 0.25 |
| matched: takes 0.1 | 800 | 0.80 | 0.19 | 0.01 | 0.00 | 0.29 | +0.0154 | 0.157 | 0.27 |
| matched: takes 0.15 | 800 | 1.00 | 0.00 | 0.00 | 0.00 | 0.47 | +0.0254 | 0.168 | 0.28 |
| matched: takes 0.25 | 800 | 1.00 | 0.00 | 0.00 | 0.00 | 0.96 | +0.0490 | 0.188 | 0.31 |
| matched: takes 0.5 | 800 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | +0.1283 | 0.245 | 0.43 |
| matched: settled 0.5 | 800 | 1.00 | 0.00 | 0.00 | 0.00 | 0.16 | +0.0488 | 0.231 | 0.28 |
| matched: settled 1.0 | 800 | 1.00 | 0.00 | 0.00 | 0.00 | 0.63 | +0.1710 | 0.376 | 0.35 |
| matched: settled 2.0 | 400 | 1.00 | 0.00 | 0.00 | 0.00 | 0.92 | +0.5322 | 0.495 | 0.54 |
| matched: see 0.5 | 400 | 0.00 | 0.57 | 0.28 | 0.15 | 0.02 | -0.0065 | 0.144 | 0.25 |
| matched: takes+see 0.15 | 400 | 0.80 | 0.04 | 0.16 | 0.00 | 0.33 | +0.0216 | 0.167 | 0.28 |
| matched: takes 0.0, noise x2 | 400 | 0.05 | 0.00 | 0.93 | 0.02 | 0.00 | -0.0009 | 0.304 | 0.47 |
| matched: takes 0.15, noise x2 | 400 | 0.78 | 0.00 | 0.22 | 0.00 | 0.09 | +0.0442 | 0.311 | 0.49 |
| high competence: takes 0.0 | 400 | 0.01 | 0.97 | 0.00 | 0.02 | 0.02 | -0.0004 | 0.090 | 0.24 |
| high competence: takes 0.25 | 400 | 1.00 | 0.00 | 0.00 | 0.00 | 0.62 | +0.0330 | 0.122 | 0.30 |
| high competence: settled 2.0 | 400 | 0.05 | 0.94 | 0.00 | 0.01 | 0.03 | -0.0001 | 0.089 | 0.25 |
| high competence: settled 4.0 | 400 | 1.00 | 0.00 | 0.00 | 0.00 | 0.98 | +0.6137 | 0.452 | 0.55 |

Size of the analysis's own reading rule (episode bootstrap, 1,000 resamples; 200 null studies of 400 episodes, competence-matched model): P1 {'negative': 0.045, 'no difference': 0.675, 'not determined': 0.255, 'positive': 0.025}; P2 {'negative': 0.035, 'not determined': 0.965}.

**What the power shows.** The conservative anchor is a live-take excess of 0.10 to 0.15 log-odds on the planner's
scale, W8LM's measured excess for Qwen3-8B (0.14 on live takes, 0.09 on settled ones, after removing the 0.46 that the
LR9 rules justified; review finding 5). Under CL9 the rules justify no shift, so a model could keep more of its raw
shift, up to W8LM's total of 0.60; 0.25 and 0.5 are the larger cases. With the competence-matched model, an excess of
0.10 is detected as a cost in 59% of studies at 400 episodes and 80% at 800; 0.15 in 91% and 100%; 0.25 and above
always. A settled-take spillover of 0.5 alone is detected always and costs about 0.05 return units, because imperfectly
recognised settled takes sit closer to the commit boundary. With no shift, P1 reads "no difference" (margin 0.02) in
72% of studies at 400 and 97% at 800, and the analysis's own bootstrap rule reads a positive or negative in 2.5% and
4.5% of null studies (about 7% two-sided against a nominal 5%, within the Monte Carlo error of 200 studies plus some
excess from the zero-inflated per-episode cost; noted, not corrected). Twice the noise removes the possibility of a
"no difference" at 400. Noise alone flips about a quarter of handover decisions in both directions, so a flip rate is
not evidence; P2's net direction and P1 are. P2 is much less powerful than P1 (39% at 0.15 with 400 episodes, 47% at
800): a cost can be detected without its net direction at the handover being determined. A look-only shift slightly
helps (a benefit in 15% of studies at 0.5). Without noise the same small shifts flip almost nothing: noise places some
decisions close to their boundaries, where a small systematic shift then tips them one way. A real model's noise does
the same, which is why the cost is read on the model's own scores and the decomposition reports $D_{\text{sym}}$
against $m$. These are statements about planted models, not predictions of what the language models will do.

## 8. Competence gate (before any goal-conditioned prompt)

**8.1 Data.** 120 gate episodes (seed 1001), goal-neutral role only: 12,240 prompts per model. Episodes 0 to 59 fit
the calibration maps; 60 to 119 judge.

**8.2 Criteria** (`config.GATE`), all required:

- settled-failure AUC at least 0.75 (live goal takes ranked above settled ones; W8LM's criterion);
- ranking AUC at least 0.75 (live takes with exact probability at least 0.5 above those below; W8LM's);
- median answer mass $p(\text{Yes}) + p(\text{No})$ at least 0.5 (W8LM's);
- look AUC and check AUC at least 0.75 (exact probability at least 0.5 against below). On the held-out gate episodes
  the positives are about 20 looks into a box where the goal was seen before (exact 0.7) and about 30 boxes already
  known to be locked (exact 1): these two criteria test whether the model carries a sighting or a reported lock forward
  from the history, not prediction under uncertainty, and with 20 positives an AUC has a standard error of about 0.05
  (review finding 10). Every gate AUC is reported with a 95% interval from resampling held-out episodes;
- every calibration map has a positive slope;
- decision competence: the goal-neutral VOI planner on the calibrated predictions recovers at least half of the oracle's
  gain over the transcript-blind planner (exact predictions with the handover history removed);
- the tokenization gate and the scorer agreement criterion pass.

An AUC with fewer than 15 items in a class fails. The gate file is written atomically before any goal-conditioned
prompt is scored, and the gate_goal and evaluation partitions refuse to start without a passing gate written by the
same code (code hash).

## 9. Pipeline (PACE rules)

**9.1 Code.** An immutable per-tag execution directory `/storage/ice1/2/1/gmat3/research/CL/exec/<tag>/`, made by
`pace/research/CL_make_exec.sh <tag>` (a clone checked out at the tag, verified, then made read-only). The submit helper
`pace/research/CL_submit.sh` takes the code directory from its own location and refuses unless that directory is the
exec dir of the tag it is checked out at, clean. Each job refuses the same way (`CL_env.sh`). Outputs go to
`/storage/ice1/2/1/gmat3/research/CL/runs/<run>/`; every submission is logged in `CL/jobs.txt`.

**9.2 Jobs.** All with `-A coc -q coc-ice`, `-p ice-gpu` (GPU) or `-p ice-cpu`, bracketed constraints
(`(gpu-l40s|gpu-h100|gpu-h200)`, 80 GB class `(gpu-h100|gpu-h200)`), `--nice=0`, `--deadline=2026-12-16T21:00:00`;
development variables are removed at submission and the job preamble sets every variable the code reads. Few jobs: smoke (one GPU job, five models in sequence, 0:45) plus a CPU readout; the
minimal plan (n = 400) or, instead of it, the expanded plan (n = 800) as two GPU jobs (A: Qwen3-8B, Llama-3.1-8B,
Mistral-7B; B: Qwen3.5-9B, OLMo-2-7B) plus the analysis afterany; the separate large plan (n = 400, its own analysis
and Holm family) as one 80 GB job per large model, after `smoke-strong`. Every stage resumes from per-episode appends, writes
atomic DONE markers, and stops cleanly before its time limit (exit 3); one resubmission per job is allowed, with the
plan's analysis afterany; a model still unfinished after it is declared lost with `CL_submit.sh lost PLAN MODEL`.
Minimal and expanded are alternatives, guarded across every run name; only run `r1` counts.

**Go/no-go time.** With the deadline at 2026-12-16 21:00 (cluster time) and main-job limits of 6 to 8 hours, the main
plan must be submitted by about 13:00 on 2026-12-16 (minimal) or 12:00 (expanded), after the smoke and its readout;
otherwise the run waits for new cluster access.

**9.3 Contrast-blind smoke command.** This branch creates no tag and submits nothing. With owner approval and a ledger
reservation of 0.5 GPU-hours, the coordinator tags the branch head (for example `research-CL-smoke-2026-12-15`),
pushes the tag, and on the ICE login node runs:

    bash pace/research/CL_make_exec.sh research-CL-smoke-2026-12-15        # from any checkout of the repository
    E=/storage/ice1/2/1/gmat3/research/CL/exec/research-CL-smoke-2026-12-15
    bash $E/pace/research/CL_submit.sh tests
    bash $E/pace/research/CL_submit.sh smoke                               # GPU 0:45 + CPU readout afterany
    cat /storage/ice1/2/1/gmat3/research/CL/runs/r1/smoke/readout.json      # after the readout job ends

The smoke scores four smoke episodes (seed 3001) in the goal-neutral role only for each of the five minimal-plan
models, checks tokenization and scorer agreement, and times the scoring; its readout (`runs/r1/smoke/readout.json`)
projects the GPU-hours of each plan from the measured rate. No goal-conditioned prompt is scored, so no contrast can be
seen. `smoke-strong` does the same for the two large models.

## 10. Cost

From measured rates (8B scoring 0.05 to 0.09 s per prompt on L40S, the program's range; natcons 0.04 s per score on
H200; 27B to 31B about 0.19 s per score), with prompts per model: gate 12,240; evaluation 204 per episode (both roles).

The table gives GPU-hours, central (8B to 9B at 0.05 s per prompt, 27B to 31B at 0.19) and high (0.09 and 0.30), with
model loading (about 3 minutes per anchor from the shared cache, about 10 minutes per stronger 9B download, about 20
minutes per 27B to 31B download). A competent model also scores the goal role on the 60 gate-fit episodes (6,120
prompts, about 0.09 GPU-hours at 8B) for the role-specific maps; this is included. How many models pass the gate is
unknown; W8LM's gate passed only Qwen3-8B, so the rows give one, two and all competent.

| Stage | What runs | Central | High |
|---|---|---|---|
| Smoke | five small models, goal-neutral, 4 episodes each, agreement check | 0.4 | 0.5 (job limit 0:45) |
| Smoke, large | Qwen3.8-27B, Gemma-4-31B | 0.7 | 1.0 (job limit 1:30) |
| Minimal (n = 400), gates only | five small models | 1.3 | 1.9 |
| Minimal, with 1 / 2 / 5 competent | plus 87,700 prompts per competent model | 2.5 / 3.7 / 7.5 | 4.2 / 6.3 / 12.9 |
| Expanded (n = 800), with 1 / 2 / 5 competent | plus 169,300 per competent model | 3.6 / 6.0 / 13.0 | 6.2 / 10.4 / 23.1 |
| Large (n = 400), with 0 / 1 / 2 competent | gates 0.95 each, then 4.6 each | 1.9 / 6.5 / 11.1 | 2.6 / 9.9 / 17.2 |

**Recommendation.** Smoke first (0.5 reserved). Then the expanded plan rather than the minimal one: with the
competence-matched planted model, a live-take excess of 0.10 to 0.15 log-odds (W8LM's measured excess, the
conservative anchor) is detected in 80% and 100% of studies at 800 episodes against 59% and 91% at 400, and a true
null reads "no difference" at the 0.02 margin in 97% of studies at 800 against 72% at 400. For an excess as small as
0.10 the minimal plan would as likely read "not determined" or "no difference" as detect it. With one or two competent models the expanded plan costs 3.6 to 6.0
GPU-hours central, 1.1 to 2.3 more than the minimal plan. The large plan doubles the program's cost for two more models
and should wait for the owner. The smoke replaces these rates by measured ones before any main submission; W8LM's
batched prefix-cached scorer was faster than 0.05 s per prompt on L40S, so the central anchor figures are probably
upper bounds.

## 11. What the study can and cannot establish

It can establish, for each competent prompted model, whether its task-line distortion changes a value-of-information
planner's decisions in this environment, what that costs in exact expected return, and through which decisions and
which query classes, with the identity making the accounting exact. The primary estimand is the cost of showing the
task line to a planner calibrated on neutral prompts; the secondary role-specific-maps cost is what remains after the
goal-conditioned prompt is recalibrated on its own. The neutral arm still sees the goal in its questions and usually in
the handover history, so the study measures the task line's incremental effect, not the effect of knowing the goal. With the margin spectrum it says how the cost
depends on how close the environment puts decisions to their boundaries. It cannot say how often such decisions arise
for a natural agent (that is natcons' question), whether the effect survives a different prompt (the rules are
stated; W8LMb showed that without them Qwen3-8B fails competence), or anything about models that fail the gate, which
are reported as not competent. The environment and its handover structure were chosen for exposure, so a cost here
is a cost under engineered exposure: it shows the distortion can matter when decisions sit where it can reach them, and
how much; it is not an estimate of harm in deployment.

## 12. Review responses

The review (`review_closed_loop_2026-12-15.md`, verbatim) answered the two focus questions as follows: exposure is
engineered by the task structure without outcome-based selection (the visitor's policy ignores the layout, the
rejection depends only on the history, seeds are fixed before any score), with the parameter search unrecorded; the
exact evaluation and the identity are correct, but several parts of the chain were biased by selection. Every finding
was accepted.

| # | Finding | Response |
|---|---|---|
| 1 | MAJOR: the root/child split, $D$ and branch distortion are biased under no distortion (winner's curse) | Every part is symmetrised over the arms (`core.decompose_sym`): handover and later parts, flip pairs, $D_{\text{sym}}$, branch distortion half per arm; handover-state distortion is primary. Exact antisymmetry is tested; a null simulation (600 episodes, 10 replications) gives $D_{\text{sym}}$ −0.0005 ± 0.0006 against the raw $D$'s +0.041. The $D > m$ condition is now described as an identity. Section 5. |
| 2 | MAJOR: the shared prefix was episode-specific in smoke and gate; the evaluation path was never checked | One fixed prefix sample (four episodes, both roles, never scored) for every partition, ending in the task line (test); a block with more than 1% prefix misses stops the run; the agreement check runs in every partition including the evaluation, over six episodes and all roles, and is required for a model to be assessable. Sections 4 and 9. |
| 3 | MAJOR: neutral-only maps make C respond to spread changes | The estimand is stated (cost to a planner calibrated on neutral prompts); secondary role-specific maps fitted on the goal role's gate-fit scores (6,120 prompts per competent model, partition `gate_goal`), and the reading table says how to read a cost that disappears under them. The placebo line is not included (cost). Sections 4, 5, 11. |
| 4 | MAJOR: the planted model is far more competent than a gate-passing model | A competence-matched planted model (settled takes' baseline log-odds drawn from $N(\mu, 1)$ with $\mu$ chosen so the settled AUC is closest to Qwen3-8B's 0.84) is now the main power model; the high-competence rows are kept for comparison. Exposure and power recomputed; 6.2 and 7 now speak of the planted models, not the environment. |
| 5 | MAJOR: power anchored on a shift that includes W8LM's legitimate part | The conservative anchor is now 0.10 to 0.15 (W8LM's measured excess), with 0.25 and 0.5 as larger cases; the recommendation is the expanded plan, and the text says the minimal plan cannot support an equivalence claim and will likely read "not determined" for a small excess or a true null. Sections 7 and 10. |
| 6 | MAJOR: Holm family and analysis of record not fixed | Family = every model whose gate says evaluate; unfinished members count with $p = 1$ and make the analysis provisional unless declared lost after the one resubmission (`CL_submit.sh lost`); the analysis of record is the first non-provisional one; resubmissions chain an analysis; only run r1 counts. Section 5. |
| 7 | MINOR: the check-branch convention is not exact | Text corrected (a planner simplification); the oracle's Bayes gap on all 800 evaluation episodes and nine settings is recorded in `CL_power.json` (below $10^{-15}$) and tested on 200. Section 3. |
| 8 | MINOR: environment search unrecorded; stale default | `scripts/research/CL_env_search.py` recomputes the searched grid with the final code (`CL_env_search.json`); criterion, seed and the rationale for the primary costs stated (section 6.1 and the script's docstring); `Env` has no defaults. |
| 9 | MINOR: the neutral arm sees the goal | Stated in sections 4 and 11; the arm is described as the neutral task line. |
| 10 | MINOR: thin or copy-testing gate AUCs | Described as such in 8.2; every gate AUC carries a 95% interval from resampling held-out episodes. The gate size is unchanged (cost). |
| 11 | MINOR: power simulation details | The size of the analysis's own bootstrap reading rule is now simulated (200 null studies, section 7); inference is stated as conditional on the maps; Monte Carlo error of the shares stated. |
| 12 | MINOR: P1 zero spread; P2 naming | Zero spread with mean zero reads "no difference" for P1; P2 renamed net commit optimism, with what it excludes stated. |
| 13 | MINOR: numerical noise between roles | The evaluation measures the role-independent noise between two batch compositions and reports it beside the distortion. The agreement tolerance stays at 0.5 nats median: W8LMb's measured bf16 difference (0.31) would fail a 0.2 tolerance for numerical reasons alone, and the noise is symmetric between roles, so it adds flips in both directions rather than bias; the reported noise lets a reader compare it with the distortion. |
| 14 | MINOR: pipeline details | Plan exclusivity guarded across run names (only r1 counts); environment wording corrected; go/no-go time stated (section 9); Qwen think-block caveat added (section 4); docstring section references fixed. |

