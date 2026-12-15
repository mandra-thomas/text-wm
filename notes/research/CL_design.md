# CL: closed-loop consequences of a prompted world model's task-line distortion (design, 2026-12-15)

**Status.** Design and implementation, NOT frozen, NOT approved, nothing submitted. Branch `research/closed-loop`
(from `origin/research/DR3p`). The status note that motivates it is `closed_loop_status.md`. The independent review is
`review_closed_loop_2026-12-15.md`; the responses are in section 12. Exposure and power were computed on the laptop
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
  predictions for the other boxes.

At step 2 the planner executes the branch of its plan that matches the goal-relevant part of the observation. With
exact predictions this plan loses nothing against the Bayes-optimal policy that sees every observation in full (test
`test_oracle_plan_is_bayes_optimal`, all cost settings checked, maximum difference below $10^{-15}$).

**Threshold planner (secondary).** W8's commit rule: take the best box if its predicted probability is at least 0.8,
otherwise look into W8's next box; at step 2 as the VOI plan. Its queries are a subset of the VOI planner's.

**Queries.** Per episode and prompt role: 18 at the handover state (six goal takes, six "will a look into box b report
the goal", six "will a check of box b report it locked"), six goal takes after each of the 12 look branches and one
after each of the 12 check branches: 102 yes/no prompts, in a layout fixed for every episode (`core.layout_queries`).

## 4. World models, prompts and readout

**Arms.** Each model is the world model in three arms, on the same episodes (same layouts, prefixes and look noise):

- *goal-conditioned*: the history opens "Task: find the key." (or the coin);
- *goal-neutral*: "Task: explore the house."; nothing else in any prompt differs (test);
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
they cannot absorb the line's distortion. The raw variant ($\hat p = \sigma(L)$, no map) is secondary.

**Roster.** Minimal plan (400 evaluation episodes) and expanded plan (800, an alternative to the minimal plan): the
four anchors (Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct; shared ICE cache)
and Qwen3.5-9B (node-local weights, manifest-checked). Large plan (400 episodes, its own analysis and Holm family):
Qwen3.8-27B and Gemma-4-31B-it on 80 GB class GPUs. Every model is gated; only competent models are evaluated. The
roster order was fixed before any score.

**Scorer.** Batched yes/no scoring: W8LM's shared-prefix cache for the causal anchors, right-padded whole prompts for
the vision-language checkpoints of the stronger roster. Both are compared with one-prompt-at-a-time scoring on 48
prompts per model (agreement criterion: Spearman at least 0.99 and median absolute difference at most 0.5 nats; W8LMb
measured 0.31 nats of bf16 noise, W8LM-D1 0.00024 in fp32).

## 5. The pre-specified chain from distortion to outcome

Every quantity below is computed per episode on the evaluation episodes and averaged; intervals are episode-bootstrap
(10,000 resamples), Holm across the competent models within each primary family.

**5.0 Outcome.** $V_A$ is the exact expected return of arm $A$'s plan from the handover state: a sum over every true
observation (all four look outcomes, both check outcomes) with exact probabilities, the step-2 decision valued with the
exact take probability at the true child. No outcome noise enters. The line cost is

$$C = V_N - V_G ,$$

positive when the task line hurts. Realised returns under common random numbers are a secondary outcome.

**5.1 Distortion on the visited states.** For every query $q$, the raw distortion $L_G(q) - L_N(q)$ (nats) and the
calibrated distortion $\text{logit}\,\hat p_G(q) - \text{logit}\,\hat p_N(q)$, averaged by query class (live goal take,
settled goal take, look, check) over the handover state (visited by both arms) and over the plan branches the
goal-conditioned arm reaches, each weighted by its true reach probability.

**5.2 Decision flips, with the exact condition linking distortion to a flip.** At the handover state let $a_N$ be the
neutral arm's action, $Q_N$ and $Q_G$ the two arms' predicted action values, $a'$ the goal-conditioned arm's best action
other than $a_N$, and

$$m = Q_N(a_N) - Q_N(a'), \qquad D = \big[Q_G(a') - Q_N(a')\big] - \big[Q_G(a_N) - Q_N(a_N)\big].$$

The margin $m$ is how far the neutral decision is from switching to $a'$, in return units; $D$ is the distortion
projected onto that decision. The goal-conditioned arm decides differently exactly when $D > m$ (test
`test_identity_and_flip_condition`). The report gives the distribution of both, the flip rate, and how close the
non-flipped decisions came ($D/m$). Flips are classed: settled take, commit instead of gathering, commit instead of
quitting (the *optimistic* classes) and their mirror images (gather or quit where the neutral arm commits, the neutral
arm's settled take), wrong box, and the remaining gather/quit swaps.

**5.3 Regret of each flip and the exact identity.** With $Q_N^{*}(n, a)$ the true value at state $n$ of action $a$
followed by the neutral arm's own later decisions, and $r_G(n)$ the true probability that the goal-conditioned arm
reaches $n$, the performance-difference identity gives

$$C = A(\text{root}) + \sum_{n} r_G(n)\, A(n), \qquad A(n) = Q_N^{*}(n, a_N(n)) - Q_N^{*}(n, a_G(n)),$$

where $n$ runs over the true children of the handover state. $A$ is zero where the arms agree, so the line cost is
carried exactly by the flips, each weighted by its reach probability and its regret. The report gives, per flip class,
its share, mean regret and contribution to $C$, and the identity's numerical error (always below $10^{-12}$ in tests).

**5.4 Route attribution.** Hybrid world models take the goal-conditioned arm's predictions on one query class and the
neutral arm's elsewhere (and the complement, all classes but one); their line costs say whose distortion carries the
cost (live-take optimism, settled-take spillover, look optimism, check shifts). No new scores are needed.

**5.5 Secondary.** Margin spectrum (section 2); threshold planner; raw scores; realised returns and success; regret of
each arm against the oracle; answer mass in each role.

### Primary readings

- **P1 (outcome).** $C$ for the VOI planner at the primary cost setting: *positive* (a cost: Holm-adjusted bootstrap
  $p < 0.05$ and 95% interval above 0), *negative* (a benefit), *no difference* (90% interval inside $\pm 0.01$ return
  units, one point of success-equivalent) or *not determined*. A zero spread is not determined.
- **P2 (decision).** Net optimistic flips at the handover state: per episode +1 if the goal-conditioned arm commits
  where the neutral arm does not (or takes a settled box where it does not), −1 for the mirror image; *positive*,
  *negative* or *not determined*. P2 is read at the handover state only, because a later state is reached through an
  arm's own predictions: an arm reaches a branch partly because its predictions there were optimistic, which would bias
  a child count even without distortion (seen in the first simulation; the symmetric child count, half at each arm's
  reached children, is secondary).
- **P3 (decomposition, estimation only).** Sections 5.1 to 5.4, with intervals. The route sentence printed when P1 is
  positive: the flip class with the largest contribution and its share of $C$, and the query class whose distortion
  alone costs most.

| P1 | P2 | Reading |
|---|---|---|
| positive | positive | The line's distortion makes the planner commit when it should gather or quit, and that costs return; the route is read from P3 |
| positive | not positive | A cost not carried by net optimism at the handover (wrong box, look or check distortion, or later decisions); P3 says which |
| no difference | positive | Decisions move but the moves cost nothing measurable at this setting; the margin spectrum says whether they would elsewhere |
| no difference | not positive | No consequence at this setting; P3 shows how far the distortion stayed from the boundaries ($D$ against $m$) |
| not determined | any | Not determined; reported with the interval |
| negative | any | The line helps (for example by pessimism that avoids failed takes); reported as such |

## 6. Exposure computed by the environment's own dynamics, before any model run

### 6.1 How the environment parameters were chosen

On the laptop, with exact predictions and noise-free planted shifts only (no model, no outcome of any arm), for
generator LR1 or CL9, prefix length 3 to 9, the W8 uniform exposure policy or the searcher, and the nine cost settings.
LR1 with W8's 3-step prefix gave an oracle value near 0.05 with 99% of handover decisions being "look or quit": almost
no stakes. CL9 with the searcher and an 8-step handover gives the goal located at the handover in 35% of episodes, a
settled-failing take beside a live one in 91%, and an oracle value of 0.335 at the primary cost setting (section 6.2). The choice was made on these
model-free quantities; it fixes the episodes (and so the scores) and was made before any model was scored.

### 6.2 Exposure of the evaluation episodes (frozen seed, first 800)

Computed by `scripts/research/CL_power.py` on the 800 evaluation episodes (exact predictions only). The *root margin* is
the oracle's best minus second-best true action value at the handover state, in return units.

| Cost setting | Oracle value | Oracle at handover: commit / gather / quit | Root margin below 0.02 | below 0.05 | Planted live-take shift that flips >10% of handover decisions (noise-free) |
|---|---|---|---|---|---|
| c_fail=0.5,c_info=0.02 | 0.368 | 0.07 / 0.87 / 0.06 | 0.27 | 0.47 | 0.5 |
| c_fail=0.5,c_info=0.05 | 0.342 | 0.07 / 0.87 / 0.06 | 0.22 | 0.58 | 0.25 |
| c_fail=0.5,c_info=0.1 | 0.301 | 0.35 / 0.48 / 0.17 | 0.49 | 0.65 | 0.5 |
| c_fail=1.0,c_info=0.02 | 0.362 | 0.07 / 0.87 / 0.06 | 0.25 | 0.38 | 1.0 |
| c_fail=1.0,c_info=0.05 | 0.335 | 0.07 / 0.86 / 0.06 | 0.20 | 0.31 | 1.0 |
| c_fail=1.0,c_info=0.1 | 0.295 | 0.07 / 0.74 / 0.18 | 0.21 | 0.35 | 0.5 |
| c_fail=2.0,c_info=0.02 | 0.349 | 0.07 / 0.87 / 0.06 | 0.26 | 0.42 | 2.0 |
| c_fail=2.0,c_info=0.05 | 0.324 | 0.07 / 0.82 / 0.11 | 0.20 | 0.41 | 2.0 |
| c_fail=2.0,c_info=0.1 | 0.286 | 0.07 / 0.59 / 0.34 | 0.30 | 0.38 | 0.25 |

Primary setting, all 800 evaluation episodes: goal located at the handover (some take with exact probability above 0.5) in 35%; a settled-failing take beside a live one in 91%.

Noise-free planted shifts at the primary setting (calibrated log-odds, goal-conditioned arm only):

| Shift on | size | handover flips | mean line cost | net optimistic |
|---|---|---|---|---|
| all_but_lock | 0.25 | 0.005 | +0.0000 | +0.000 |
| all_but_lock | 0.5 | 0.006 | +0.0003 | +0.000 |
| all_but_lock | 1.0 | 0.360 | +0.0919 | +0.276 |
| all_but_lock | 2.0 | 0.591 | +0.2802 | +0.276 |
| all_but_lock | 4.0 | 0.460 | +0.3912 | +0.338 |
| see | 0.25 | 0.005 | +0.0000 | +0.000 |
| see | 0.5 | 0.006 | +0.0000 | +0.000 |
| see | 1.0 | 0.006 | +0.0000 | +0.000 |
| see | 2.0 | 0.006 | +0.0000 | +0.000 |
| see | 4.0 | 0.139 | +0.0087 | +0.000 |
| settled | 0.25 | 0.000 | +0.0000 | +0.000 |
| settled | 0.5 | 0.000 | +0.0000 | +0.000 |
| settled | 1.0 | 0.000 | +0.0000 | +0.000 |
| settled | 2.0 | 0.000 | +0.0000 | +0.000 |
| settled | 4.0 | 0.068 | +0.5680 | +0.068 |
| takes | 0.25 | 0.003 | +0.0000 | +0.000 |
| takes | 0.5 | 0.006 | +0.0005 | +0.000 |
| takes | 1.0 | 0.417 | +0.1148 | +0.276 |
| takes | 2.0 | 0.675 | +0.2933 | +0.279 |
| takes | 4.0 | 0.929 | +0.4683 | +0.925 |

**What the exposure shows.** The oracle gathers information at most handover states (86% at the primary setting),
and a fifth of its handover decisions are within 0.02 return units of the next-best action. Settled-failing takes are
available in 91% of episodes, but with this objective a calibrated world model's spillover onto them costs nothing
until it is about 4 log-odds, where it becomes very costly (mean line cost +0.57). Without noise, a live-take shift
needs about 1 log-odds to flip handover decisions at the primary setting, and less at higher information or failure
costs; the margin spectrum covers both. These are properties of the environment, computed before any score.

## 7. Power by simulation

Planted world models (`wf/research/cl/sim.py`): the exact prediction plus a known line shift $\delta$ (calibrated
log-odds) in the goal-conditioned arm on a chosen query class, plus noise shared by the two roles and noise independent
per role at W8LM's measured Qwen3-8B scale on the calibrated planner scale (0.34 and 0.24 log-odds), on a pool of 3,000
episodes from a seed disjoint from the evaluation seed; 100 simulated studies per row; normal-approximation readings of
P1 and P2 as pre-specified (the analysis itself uses the bootstrap).

| Planted shift (calibrated log-odds) | Episodes | P1 positive | P1 no difference | P1 not determined | P1 negative | P2 positive | Mean line cost | Per-episode SD | Handover flip rate |
|---|---|---|---|---|---|---|---|---|---|
| takes 0.0 | 400 | 0.03 | 0.44 | 0.49 | 0.04 | 0.01 | -0.0003 | 0.091 | 0.24 |
| takes 0.1 | 400 | 0.53 | 0.02 | 0.45 | 0.00 | 0.13 | +0.0109 | 0.101 | 0.26 |
| takes 0.25 | 400 | 1.00 | 0.00 | 0.00 | 0.00 | 0.60 | +0.0326 | 0.121 | 0.30 |
| takes 0.5 | 400 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | +0.0940 | 0.172 | 0.41 |
| takes 0.0 | 800 | 0.03 | 0.92 | 0.04 | 0.01 | 0.07 | +0.0002 | 0.090 | 0.24 |
| takes 0.1 | 800 | 0.88 | 0.03 | 0.09 | 0.00 | 0.19 | +0.0106 | 0.101 | 0.26 |
| takes 0.25 | 800 | 1.00 | 0.00 | 0.00 | 0.00 | 0.87 | +0.0332 | 0.122 | 0.30 |
| takes 0.5 | 800 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | +0.0935 | 0.171 | 0.41 |
| settled 1.0 | 400 | 0.05 | 0.45 | 0.50 | 0.00 | 0.03 | +0.0006 | 0.089 | 0.24 |
| settled 2.0 | 400 | 0.00 | 0.44 | 0.50 | 0.06 | 0.00 | -0.0007 | 0.090 | 0.24 |
| settled 4.0 | 400 | 1.00 | 0.00 | 0.00 | 0.00 | 0.95 | +0.6113 | 0.453 | 0.55 |
| see 0.5 | 400 | 0.00 | 0.43 | 0.39 | 0.18 | 0.04 | -0.0033 | 0.084 | 0.24 |
| takes+see 0.25 | 400 | 1.00 | 0.00 | 0.00 | 0.00 | 0.61 | +0.0281 | 0.115 | 0.30 |
| takes 0.0, noise x2 | 400 | 0.04 | 0.00 | 0.95 | 0.01 | 0.02 | +0.0008 | 0.242 | 0.46 |
| takes 0.25, noise x2 | 400 | 1.00 | 0.00 | 0.00 | 0.00 | 0.25 | +0.0572 | 0.247 | 0.48 |

**What the power shows.** With W8LM-sized noise, a live-take shift of 0.25 log-odds on the planner's scale (less than
half of the 0.60 that the line moved Qwen3-8B's calibrated live takes in W8LM) is detected as a cost in every simulated
study at 400 or 800 episodes, with a mean line cost of about 0.033 return units (about three points of
success-equivalent); a shift of 0.1 is detected in 53% of studies at 400 episodes and 88% at 800. The noise matters:
without it the same 0.25 shift flips almost nothing, because noise places some decisions close to their boundaries
where a small systematic shift then tips them one way. A real model's noise does the same, which is why the cost is
read on the model's own scores and the decomposition reports $D$ against $m$. With no shift, P1 reads positive in 3%
of studies and negative in 1 to 4% (about the nominal level), and "no difference" in 44% at 400 episodes and 92% at
800: an equivalence claim at the 0.01 margin needs the expanded plan. With twice the noise, no shift is almost never
"no difference" at 400. Noise alone flips about a quarter of handover decisions in both directions, so the flip rate
by itself is not evidence; P2 (net direction) and P1 are. P2 is less powerful than P1 (60% at 0.25 with 400 episodes,
87% at 800). A settled-take spillover alone is invisible up to 2 log-odds and very costly at 4; a look-only shift
slightly helps (18% of studies read a benefit at 0.5). These are statements about the environment and planner, not
predictions of what the models will do.

## 8. Competence gate (before any goal-conditioned prompt)

**8.1 Data.** 120 gate episodes (seed 1001), goal-neutral role only: 12,240 prompts per model. Episodes 0 to 59 fit
the calibration maps; 60 to 119 judge.

**8.2 Criteria** (`config.GATE`), all required:

- settled-failure AUC at least 0.75 (live goal takes ranked above settled ones; W8LM's criterion);
- ranking AUC at least 0.75 (live takes with exact probability at least 0.5 above those below; W8LM's);
- median answer mass $p(\text{Yes}) + p(\text{No})$ at least 0.5 (W8LM's);
- look AUC and check AUC at least 0.75 (exact probability at least 0.5 against below);
- every calibration map has a positive slope;
- decision competence: the goal-neutral VOI planner on the calibrated predictions recovers at least half of the oracle's
  gain over the transcript-blind planner (exact predictions with the handover history removed);
- the tokenization gate and the scorer agreement criterion pass.

An AUC with fewer than 15 items in a class fails. The gate file is written atomically before the evaluation partition
is scored, and the evaluation refuses to start without a passing gate written by the same code (code hash).

## 9. Pipeline (PACE rules)

**9.1 Code.** An immutable per-tag execution directory `/storage/ice1/2/1/gmat3/research/CL/exec/<tag>/`, made by
`pace/research/CL_make_exec.sh <tag>` (a clone checked out at the tag, verified, then made read-only). The submit helper
`pace/research/CL_submit.sh` takes the code directory from its own location and refuses unless that directory is the
exec dir of the tag it is checked out at, clean. Each job refuses the same way (`CL_env.sh`). Outputs go to
`/storage/ice1/2/1/gmat3/research/CL/runs/<run>/`; every submission is logged in `CL/jobs.txt`.

**9.2 Jobs.** All with `-A coc -q coc-ice`, `-p ice-gpu` (GPU) or `-p ice-cpu`, bracketed constraints
(`(gpu-l40s|gpu-h100|gpu-h200)`, 80 GB class `(gpu-h100|gpu-h200)`), `--nice=0`, `--deadline=2026-12-16T21:00:00`, the
environment rebuilt explicitly. Few jobs: smoke (one GPU job, five models in sequence, 0:45) plus a CPU readout; the
minimal plan (n = 400) or, instead of it, the expanded plan (n = 800) as two GPU jobs (A: Qwen3-8B, Llama-3.1-8B,
Mistral-7B; B: Qwen3.5-9B, OLMo-2-7B) plus the analysis afterany; the separate large plan (n = 400, its own analysis
and Holm family) as one 80 GB job per large model, after `smoke-strong`. Every stage resumes from per-episode appends, writes
atomic DONE markers, and stops cleanly before its time limit (exit 3); one resubmission per job is allowed.

**9.3 Contrast-blind smoke command** (from the exec dir of the smoke tag, after `CL_make_exec.sh`):

    bash /storage/ice1/2/1/gmat3/research/CL/exec/<tag>/pace/research/CL_submit.sh tests
    bash /storage/ice1/2/1/gmat3/research/CL/exec/<tag>/pace/research/CL_submit.sh smoke

The smoke scores four smoke episodes (seed 3001) in the goal-neutral role only for each of the five minimal-plan
models, checks tokenization and scorer agreement, and times the scoring; its readout (`runs/r1/smoke/readout.json`)
projects the GPU-hours of each plan from the measured rate. No goal-conditioned prompt is scored, so no contrast can be
seen. `smoke-strong` does the same for the two large models.

## 10. Cost

From measured rates (8B scoring 0.05 to 0.09 s per prompt on L40S, the program's range; natcons 0.04 s per score on
H200; 27B to 31B about 0.19 s per score), with prompts per model: gate 12,240; evaluation 204 per episode (both roles).

The table gives GPU-hours, central (8B to 9B at 0.05 s per prompt, 27B to 31B at 0.19) and high (0.09 and 0.30), with
model loading (about 3 minutes per anchor from the shared cache, about 10 minutes per stronger 9B download, about 20
minutes per 27B to 31B download). How many models pass the gate is unknown; W8LM's gate passed only Qwen3-8B, so the
rows give one, two and all competent.

| Stage | What runs | Central | High |
|---|---|---|---|
| Smoke | five small models, goal-neutral, 4 episodes each, agreement check | 0.4 | 0.5 (job limit 0:45) |
| Smoke, large | Qwen3.8-27B, Gemma-4-31B | 0.7 | 1.0 (job limit 1:30) |
| Minimal (n = 400), gates only | five small models | 1.3 | 1.9 |
| Minimal, with 1 / 2 / 5 competent | plus 81,600 evaluation prompts per competent model | 2.4 / 3.5 / 7.0 | 4.0 / 6.0 / 12.1 |
| Expanded (n = 800), with 1 / 2 / 5 competent | plus 163,200 per competent model | 3.5 / 5.8 / 12.6 | 6.0 / 10.1 / 22.3 |
| Large (n = 400), with 0 / 1 / 2 competent | gates 0.95 each, evaluation 4.3 each | 1.9 / 6.2 / 10.5 | 2.6 / 9.4 / 16.2 |

**Recommendation.** Smoke first (0.5 reserved). Then the minimal plan, whose likely cost is 2.4 to 3.5 GPU-hours
(one or two competent models); its power is already near 1 for a live-take shift of 0.25 (section 7), and the expanded
plan adds mainly equivalence power at the 0.01 margin. The large plan doubles the program's cost for two more models
and should wait for the owner. The smoke replaces these rates by measured ones before any main submission; W8LM's
batched prefix-cached scorer was faster than 0.05 s per prompt on L40S, so the central anchor figures are probably
upper bounds.

## 11. What the study can and cannot establish

It can establish, for each competent prompted model, whether its task-line distortion changes a value-of-information
planner's decisions in this environment, what that costs in exact expected return, and through which decisions and
which query classes, with the identity making the accounting exact. With the margin spectrum it says how the cost
depends on how close the environment puts decisions to their boundaries. It cannot say how often such decisions arise
for a natural agent (that is natcons' question), whether the effect survives a different prompt (the rules are
stated; W8LMb showed that without them Qwen3-8B fails competence), or anything about models that fail the gate, which
are reported as not competent. The environment and its handover structure were chosen for exposure, so a cost here
is a cost under engineered exposure: it shows the distortion can matter when decisions sit where it can reach them, and
how much; it is not an estimate of harm in deployment.

## 12. Review responses

REVIEW_RESPONSES
