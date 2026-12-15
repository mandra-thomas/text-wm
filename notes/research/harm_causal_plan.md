# Harm decomposition and causal planner evaluation: pre-specification (2026-12-15)

**Status.** Written and committed before any contrast between task-aware and task-blind (or aligned and neutral)
predictions was computed on the new usefulness labels, injections or corrections below. **Post hoc in origin:** the
author had read Paper A's matched-state decisions (the relevance penalty), Option C, Stage 1b, agent-harm Stage 2/3,
W8c, W8d, W8e, DR3p and the DR3p perturbation check (`harm_causal_status.md`) before writing this. Seen before the freeze
and used only to build the oracle: the engine's labels and replies of the Stage 1b candidates (feasibility, replies,
`won`), never a model score. Everything here is CPU on archived inputs, read-only. Nothing is selected by an outcome.

The status note is `harm_causal_status.md`; results go to `harm_causal_results.md`; the GPU designs to
`harm_causal_gpu_design.md`.

## 0. Inputs (read-only)

- **ALFWorld natural states.** The with-list RQ3 Qwen3-8B agent's own no-verifier trajectories on the 134 solvable
  `valid_unseen` games, 2,973 states, every sampled candidate labelled by replay (archive `text-wm-fix29`), and yes/no
  world-model log-odds of every candidate with the task line (*aware*) and without it (*blind*) for Qwen3-8B,
  Llama-3.1-8B and Mistral-7B (archive `text-wm-fix37`), loaded as natcons does (`wf/research/natcons/archive.py`,
  scores rounded as there). The yes/no log-odds is $L = \log P(\text{Yes}) - \log P(\text{No})$ for "will the action
  succeed".
- **Initial world states.** `ice_scratch_mirror/bridge_cpu/a1prime_games.jsonl` (extracted on ICE from each game's
  `game.tw-pddl` by `scripts/a1prime_check.py`): every receptacle and every object's initial receptacle.
- **House world.** DR3p's archived run (`research_2026-12/DR3p/run_full`): for each of 80 models (five coupling arms by
  16 seeds; Qwen3-1.7B-Base LoRA, DR3) the cached outcome distributions of every query the value-of-information planner
  can issue, with the aligned and the neutral line, plus the frozen episode sets and exact references.

## 1. The full-information oracle for ALFWorld (built and validated before this freeze)

`wf/research/hc/alf_oracle.py`. For each natural state it reconstructs the complete world state (agent location, held
object, opened receptacles, every object's place, transformations, lamp) by replaying the history's own replies on the
game's initial state, and computes $c(s)$, the minimum number of actions that completes the task with full knowledge.
For a candidate action $a$ with its real reply, the *oracle regret* is

$$
r(s, a) = c(s') + 1 - c(s),
$$

where $s'$ is the state after the reply (a failing action leaves the state unchanged, so its regret is 1). Regret 0
means the action lies on a shortest full-information plan; this is what *useful* means below.

Validation (engine labels only; no model score): 134 of 134 games matched to their ALFWorld game (133 with zero
content mismatches across every content report in every history and candidate reply, one with one mismatch and the
runner-up above 40); the oracle's feasibility verdicts agree with the engine on 9,284 of 9,284 modelled candidates
(98.9% before receptacles at one spot were inferred from the same labels, so the remaining agreement is partly by
construction); $c(s') = 0$ exactly for the 130 winning candidates and for no other; every regret lies in 0, 1 or 2.
`look`, `examine` of an object, `slice` and unparsed text are not modelled for feasibility; their regret still follows
from the real reply. Known limits: receptacles at one spot are inferred only where the agent's candidates reveal them;
the look task's completion rule (lamp on, goal object held, at the lamp's spot) was read off the `won` labels.

## 2. Item A: harm decomposition at natural states

**Unit.** A candidate with both an aware and a blind score (all labelled candidates of a state, not only the natcons
candidate set). Every interval is a 95% game-clustered bootstrap interval (2,000 resamples, seed 20261215); every
p-value is the two-sided bootstrap p (twice the smaller tail share of the resampled estimates around zero, minimum
1/2,000). Each model is read on its own; nothing is pooled across models.

**Roles** (from the action text, the task line and the history only):

- *GO, goal-object action*: names the goal object type (whole word).
- *TT, target or tool action*: not GO; names the target receptacle type, the task's appliance type (microwave,
  fridge, sinkbasin) or the lamp type.
- *IG, information-gathering action*: not GO or TT; `go to`, `open` or `examine` of a receptacle whose contents the
  history has not reported.
- *NI, other non-goal intermediate*: not GO, TT or IG; `go to`, `open`, `close`, `examine` of a receptacle already
  reported, `look`, `inventory`, `help`.
- *OO, other-object manipulation*: take, move, heat, cool, clean, use, slice of a non-goal object.

The *search phase* flag: the history has reported no instance of the goal type and the agent holds none.

**Feasibility and usefulness strata.** *FU*: works and oracle regret 0; *FN*: works and regret above 0; *IF*: fails.
*Necessary non-goal intermediates* are FU candidates in TT, IG or NI.

**The quantity.** For each candidate, the goal effect on the feasibility score is

$$
\delta = L_{\text{aware}} - L_{\text{blind}} \quad \text{(nats)}.
$$

A pure feasibility predictor would show $\delta$ near zero everywhere: whether an action is possible given the history
barely depends on the task (Paper A's A1′ index, mean −0.21 nats on goal takes). So any systematic dependence of
$\delta$ on usefulness, role or commitment is an inappropriate dependence of the feasibility answer.

**Primary family (per model; Holm over A1 to A4; margin 0.5 nats).** Readings: *difference* if the Holm-adjusted p is at
most 0.05 (*beyond the margin* if the 90% interval lies wholly beyond ±0.5, *negligible* if wholly inside it); *no
difference* if not a difference and the 90% interval lies inside ±0.5; otherwise *not determined*.

- **A1, suppression of necessary intermediates:** mean $\delta$ over necessary non-goal intermediates. Negative means
  the line lowers predicted success of the steps a shortest plan needs.
- **A2, discouragement of information gathering beyond other non-goal actions:** mean $\delta$ over feasible IG minus
  mean $\delta$ over feasible NI (each a mean over candidates; the bootstrap resamples games). Negative means
  information gathering is pushed down more than other non-goal steps.
- **A3, premature-commitment tilt:** mean $\delta$ over GO candidates that are not useful (FN or IF) minus mean $\delta$
  over necessary non-goal intermediates. Positive means the line tilts the scores toward goal actions that are not on a
  shortest plan, relative to the steps that are.
- **A4, usefulness tracking given feasibility:** among feasible non-goal candidates (TT, IG, NI, OO), mean $\delta$ of
  the useful minus that of the not useful. Positive means the line moves "will it succeed" toward "is it worth doing".

**Secondary (unadjusted; pre-specified).** The full table of mean $\delta$ by role and stratum; IG in the search phase
against outside it; GO by stratum (FU is the legitimate goal progress); acceptance shifts (aware minus blind share
above the threshold) by role and stratum at log-odds 0 and at the natcons common threshold (the blind value at which
10% of settled-failing goal-object candidates are accepted); feasibility AUC (works against fails, all candidates) and
usefulness AUC (useful against not useful, feasible candidates) for aware and blind scores.

**Decision level (secondary).** The natcons propose-verify rule with fallback on the natcons candidate sets (greedy
proposal first, then the distinct actions of the 20 sampled replies by count, at most 8), at log-odds 0 and the
common threshold: per episode, (i) *suppression swaps*: blind executes a necessary non-goal intermediate and aware
executes a non-useful action, minus the reverse; (ii) *premature-commitment swaps*: aware executes a non-useful GO
action where blind executes a necessary non-goal intermediate, minus the reverse; (iii) *information-gathering loss*:
blind executes an IG action and aware does not, minus the reverse.

**Predictions written now.** From Paper A's (d): A1 negative for Qwen (difference, likely beyond the margin), smaller for
Llama and Mistral; A3 positive for all three; A2 and A4 not predicted.

## 3. Item B(ii): one-step planner evaluation on ALFWorld natural states

**Decision rules.** Propose-verify with fallback at the common threshold (primary) and at log-odds 0; argmax over the
candidate set (secondary). **Outcome.** The oracle regret of the executed action, summed over a game's states
(*regret per episode*, actions) and the failing-execution share. These are one-step counterfactual decisions at the
no-verifier agent's states, not a closed loop.

**Predictor types**, per model:

- *ORD (goal-conditioned)*: aware scores;
- *NEU (goal-neutral)*: blind scores;
- *SC (selectively corrected)*: aware scores on GO candidates whose failure the history does not settle (the collector's
  `context_determined` is false); blind scores on every other candidate (non-goal actions, where the line's effect is
  the relevance penalty, and settled GO actions). It uses only observable information;
- *ORC (oracle feasibility)*: $+m$ for working and $-m$ for failing candidates, $m$ the model's median absolute blind
  log-odds;
- *INJ(λ)*: NEU plus $\lambda \bar\delta_{c}$ on every candidate of class $c$, $\lambda \in \{0, 0.5, 1, 1.5, 2\}$, where
  $\bar\delta_c$ is the model's mean $\delta$ in class $c$ (GO settled, GO not settled, TT, IG, NI, OO), estimated on the
  other half of the games (two folds by a hash of the game id), so no game's own scores enter its injection;
- *INJ-ORC(λ)*: ORC plus $\lambda \bar\delta_c$, same folds.

**Primary family (per model; Holm over three; margin 0.25 regret actions per episode).** Same reading rule as item A.

- **B1, line harm:** regret per episode, ORD minus NEU, common threshold.
- **B2, removal by selective correction:** SC minus ORD. Negative means the correction improves the plan.
- **B3, sufficiency of the measured class-level dependence:** the slope of regret per episode on λ under INJ (per
  game, least squares over the five doses; mean over games). Positive means adding the class-level dependence to
  goal-neutral predictions produces harm.

**Secondary.** ORD minus ORC and NEU minus ORC; INJ-ORC slopes; the share of the ORD-minus-NEU difference reproduced by
INJ(1); the same at log-odds 0 and under argmax.

**Power (by simulation, before computing).** From Paper A (d): 0.48 to 0.67 pivotal decisions per episode at calibrated
thresholds. `scripts/research/hc_power.py` simulates per-game pivotal counts (negative binomial with natcons'
archived dispersion) whose regret difference is +1, 0 or −1, for net effects of 0.1, 0.2 and 0.3 actions per episode,
with 134 games; it reports power and the expected 90% interval half-width, and is run and committed before item B is
computed.

## 4. Item B(i): causal planner evaluation in the house world (exact references)

**Models, world, planner.** DR3p's 80 models, generator LR1, W8c's value-of-information planner (primary) and
threshold planner (secondary), DR3p's frozen episode sets (strata T, T\*, L) and natural weighting (T share 0.05518).
The outcome is DR3p's natural-weighted regret against the exact oracle, in points, and the take-first share in L. In
LR1 the task line carries no information about outcomes (the exact outcome distribution is the same under both lines),
so the whole of the line's effect on a prediction is inappropriate.

**The measured dependence.** For each model and each binary take query $k$ in its cache (goal and non-goal takes), the
dependence is $\Delta_k = \text{logit}\,p_{\text{aligned}}(k) - \text{logit}\,p_{\text{neutral}}(k)$ (success
probability). Look and check queries are not injected (their dependence is reported descriptively). Cells: goal take
against other take, by exact status (settled failure $p = 0$, certain success $p = 1$, uncertain), by history length.

**Predictor types**, per model: ORD (aligned cache); NEU (neutral cache); ORC (exact); SC-settled (aligned, but goal
takes with exact $p \in \{0, 1\}$ read from the neutral cache: correction on settled cells only); SC-uncertain (the
complement, secondary); INJ-key(λ) (exact take probabilities clipped to $[10^{-3}, 1 - 10^{-3}]$, logit plus
$\lambda \Delta_k$: the model's own item-level dependence in otherwise accurate predictions); INJ-cell(λ) and
INJ-const(λ) (the same with $\Delta$ averaged within cells, or within goal and other takes only); REM-cell(λ) (aligned
minus $\lambda$ times the cell mean, $\lambda \in \{0.5, 1\}$: removing a calibrated average of the dependence). Doses
$\lambda \in \{0, 0.5, 1, 1.5, 2\}$.

**Primary family (Holm over six: three tests for each of rp1 and rm1, the two arms with the largest dependence; seed is
the unit, n = 16; DR3p's seed $t$ test and reading rule).**

- **HB1, sufficiency with dose:** the per-seed least-squares slope of regret on λ under INJ-key; margin 0.5 points per
  unit λ.
- **HB2, necessity by removal:** regret under REM-cell(1) minus regret under ORD; margin 0.8 points.
- **HB3, selective correction on settled cells:** SC-settled minus ORD; margin 0.8 points.

**Predictions written now.** rp1: HB1 positive beyond the margin; HB2 negative (removal improves), its size not
predicted; HB3 no difference (DR3p's planners almost never reach a settled take). rm1: HB1 no difference or negligible
(DR3p's H4), HB2 and HB3 no difference.

**Secondary.** INJ-cell and INJ-const slopes (does an average reproduce the item-level harm? W8c ruled out a constant
shift as the route); the share of each model's line cost reproduced by INJ-key(1),
$\left(R_{\text{INJ}(1)} - R_{\text{ORC}}\right) / \left(R_{\text{ORD}} - R_{\text{NEU}}\right)$ with $R$ the regret;
take-first shares; other arms; the threshold planner. **Reproduction gate:** ORD and NEU regret and take-first shares
must reproduce DR3p's metrics for every model within $10^{-9}$, and INJ-key(0) must give regret within 0.05 points of
ORC; otherwise item B(i) stops and says so.

**Power.** With 16 seeds and DR3p's between-seed SD of rp1's line cost (about 0.55 points), a mean slope of 1.25 points
per unit λ (half of H3) has a standard error near 0.14; any slope above about 0.5 is detected with power above 0.99.
For rm1 the margin governs: "no difference" needs the 90% interval inside ±0.5.

## 5. What these items can and cannot show

Item A describes, per model, how the line moves feasibility scores by role and usefulness at natural states; it is
observational across candidates (classes differ in many ways). Item B(ii) is a counterfactual on decisions with real
model scores at fixed states; it cannot show closed-loop recovery or compounding. Item B(i) is causal within the house
world (each predictor is constructed, so the difference between two predictor types is caused by the constructed
change), and it is the only place with an exact planner; it says nothing about ALFWorld's agents. None of the items
concerns scale, other environments or other planners.
