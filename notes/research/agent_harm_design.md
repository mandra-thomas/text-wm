# Does the goal bias harm an agent that relies on its world model? (design, revision 2, 2026-12-05)

**Status: revised design, not frozen, nothing submitted.** Revision 1 (`ad24682`) was reviewed independently by a
reviewer for planning and agents (`review_agent_harm_agents_2026-12-05.md`, `51887ec`, 3 blocking findings) and by a
statistician (`review_agent_harm_stats_2026-12-05.md`, `3d717d2`, 4 blocking findings). This revision answers every
blocking and should-fix finding; section 13 lists each finding and the response. Exploratory study with a frozen
procedure: after the user decides the budget (section 10), the note is frozen at an annotated tag before any GPU job;
later changes go in the deviation log with time and reason, before the affected results are read. Shared rules:
`notes/research/README.md` on branch `research/post-course-2026-12` (commit `1116e8a`).

Data from this study's population used so far: none. Two exploratory computations on *archived* scores and states
were made before this revision, each with its plan committed first: the model-free exposure dry run (revision 1;
section 4.7 here) and the offline discrimination analysis on Stage 1b and Option C scores
(`agent_harm_offline_archived_plan.md`, plan `3bbe29a`, results appended there). No world-model score of any arm below
exists.

## 1. The question, and how the study is framed

The project's central finding concerns a language model used as a world model: it reads an agent's history and
predicts what the environment will reply. For an action whose failure the history already settles, the model's
predicted success rises when the agent's task line names the action's object (*aware* prompt) rather than when the
task line is removed (*blind*) or names another object (*swapped*). It is present in every competent model tested in
ALFWorld and lowers the model's discrimination between working and failing actions.

> When an agent's decisions depend on its world model's predictions of whether actions will work, does giving the
> world model the agent's task make the agent execute more failing actions, or succeed less often, than giving it no
> task line?

The study has two tiers, and their claims differ.

- **Tier R (representative; primary).** Planners in the form published work uses: SayCan's product of usefulness and
  affordance (R1), and a one-step imagination lookahead in the style of WebDreamer (R2). The world model's predictions
  are used as those systems use them, both as published (uncalibrated) and with each arm's predictions calibrated on
  held-out games. A harm here generalises to agents built this way.
- **Tier S (stress test; secondary).** A planner that asks the world model, at every receptacle, whether the next step
  of the task can be done there, and does it if the answer is yes, ahead of the policy. It gives the bias every
  opportunity. A null here is strong evidence that the bias does not matter for this agent; a harm here generalises
  only to planners that act on a task-conditioned world model's answer ahead of their policy.

Within each tier, two contrasts are kept apart, because the evidence shows that they can come apart:

- **as deployed** (each arm's raw predictions at the published operating point): the total harm, part of which a
  practitioner could remove by tuning;
- **calibrated** (each arm's predictions recalibrated, or its threshold set, on held-out games to the same operating
  point): the harm that no tuning removes, which is the discrimination loss.

If the task's effect were a constant shift of all goal-object scores, it would act as a change of threshold and the
calibrated contrast would be zero (review finding B1). The archived scores say that this depends on the population.
On history-determined goal-object failures under the yes/no readout, the task cuts AUC by 0.12 to 0.17 in all three
models scored (Llama-3.1-8B, Mistral-7B, Qwen3-8B, at the Stage 1b states), and at a matched false-acceptance rate of
10% the aware verifier accepts 13 to 20 points fewer working goal-object actions. On the with-list agent's own
goal-object proposals in Option C (Qwen3-8B, think block, both readouts), the effect is close to a uniform shift (AUC
change within ±0.03). The study's offline stage (section 6, Stage 2) measures this on the planners' own candidates at
the no-list agent's states before any loop arm runs.

## 2. Audit: why the existing agent tests were null or narrow

### 2.1 What was run

| Study | How the world model entered decisions | Who chose the candidates | What the regime count measures | Cost of a wrong call | Outcome |
|---|---|---|---|---|---|
| RQ3 (confirmatory) | predicted outcome shown to a ReAct agent before it acts | the agent, with ALFWorld's admissible-action list | errors **injected** by a schedule, not the model's | one step; corrected by the next observation | H3 not supported; kept predictions hurt even when perfect |
| Stage 1a | yes/no verifier; on rejection, best-scored alternative from a fixed menu | our generators; menus rich in failing goal-object actions | high by construction, mostly at step 0 | not executed | Qwen3-8B +19.5 points of chosen failures, via fallback ranking and any-task rejection |
| Stage 1b | yes/no verifier over the agent's own sampled candidates; abstain returns rank 1 | the agent, with the list | states where the **policy proposed** a determined goal-object failure: 4.3%, never at step 0 | not executed | no reliable difference (Llama, Mistral); Qwen's harm through abstention |
| Option C (closed loop) | verifier screens each proposal; accept-only | the agent, with the list | low; aware and blind identical in 84% of episode pairs | one step | success: no reliable difference (3 of 134 games differ); yes/no: +1.12 failing actions per episode via any-task over-rejection |
| D (exposure without the list) | none (gate) | the agent **without** the list | states where the **policy proposed** one: 4.5% (10% needed) | not reached | gate failed |
| realwm_50 (exploratory, 50 games) | the agent's Qwen3-8B *generated* the next observation (task-aware), shown to the agent | the agent, with the list | every step | one step | 84.3% of true failures predicted as successes, 0.4% false failures; no blind arm |

Sources: `notes/rq3_results.md`, `notes/decisionsim_results.md`, `notes/decisionsim_agent_results.md`,
`notes/optionc_results.md` (branch `optionc-results-update`), `notes/realwm_50_results.md`,
`notes/research/D_exposure_design.md` (branch `research/D-exposure`).

### 2.2 Explanations, against that evidence

**(a) Exposure: a competent policy rarely proposes the actions the bias acts on.** Supported (4.3% and 4.5% of states,
never at step 0). These figures count what the *policy proposes*. A planner that scores a fixed set of skills at every
step, as SayCan does, meets such actions whatever the policy proposes; that is a property of the planner and a
different quantity (section 4.7).

**(b) The world model was a one-step filter for an agent that already filters, and failures were cheap.** Supported.
The world model could only veto or re-rank, abstention returned the policy's choice, and an ALFWorld failure costs one
reversible step.

**(c) The world model was never the planner's objective.** Untested. A planner that selects the action with the
highest predicted progress selects the transitions on which the model is wrongly optimistic (Smith and Winkler, 2006,
the optimizer's curse; Janner et al., 2019, model exploitation in MBPO). Here the error is correlated with the
objective, not noise.

**(d) RQ3 tested injected errors, not the model's own.** Supported by construction.

**(e) Calibration converts nats into decisions.** Qwen3-8B changes 0.2% of yes/no answers, Llama-3.1-8B 16.5%,
Mistral 37.5%. A threshold is moved only by crossings, a ranking by relative shifts, and a calibrated rule only by the
discrimination loss.

**(f) The effect is two-sided in a loop.** In Option C the task raised acceptance of both failing and working
goal-object proposals.

**(g) Some measured harm was not the goal-object effect.** Qwen's yes/no harms ran through any task line making it
reject working actions.

**(h) Generated predictions may be far more optimistic than scored ones.** realwm_50 is not comparable with this
study (different agent, candidates and format; no blind arm; review finding E4). It is used only to motivate testing
the generative readout with a blind arm, and to expect that its blind arm may fail the competence gate.

## 3. Planner families, and whether published systems give the world model the task

| System | How the world model or affordance is used | Does that call receive the task? | Checked against |
|---|---|---|---|
| SayCan (Ahn et al., 2022, arXiv 2204.01691) | executes the skill maximising usefulness (LLM, sees the instruction) × affordance (learned value function of skill and observation) | affordance: **no** (task-free by construction); usefulness: yes | paper text |
| WebDreamer (Gu et al., arXiv 2411.06559) | simulates each candidate action's outcome with an LLM, scores imagined outcomes, acts on the best | **to be verified** from the released prompts before the freeze | pending |
| World-model-augmented web agent (Chae et al., ICLR 2025, arXiv 2410.13232) | trained world model predicts each candidate's state change; a value model scores it | **to be verified** | pending |
| RAP (Hao et al., EMNLP 2023); LLM-MCTS (Zhao, Lee and Hsu, NeurIPS 2023) | search over LLM-predicted states | **to be verified** | pending |
| DreamGym (Chen et al., ICLR 2026, arXiv 2511.03773) | synthesises training transitions with an experience model | **to be verified** | pending |

This table decides how the aware arm is described. Until it is filled from released code, the study does not call the
aware arm "the deployed configuration". It compares a task-conditioned world model (what a system that passes the
agent's full context does) with a task-free one (SayCan's factorisation). Other citations used: Qian et al. (ACL 2026,
arXiv 2601.03905), who report that agents rarely invoke world-model tools; CALICO (arXiv 2612.03945, abstract only),
which argues that search selects the plans whose failure risk is most underestimated. All citations are to be verified
from full text before external use.

## 4. Common elements

### 4.1 Environment, policy, games

ALFWorld through the project's AgentGym server, with 30 steps per episode. The policy is the RQ3 Qwen3-8B ReAct agent
with thinking off, greedy, served by vLLM, **without the admissible-action list** (D's `admissible=None` flag). The list
is a free feasibility oracle that removes the need for a world model, and almost no environment outside ALFWorld has
one. The policy's prompt does not show the step count or the cap (asserted in Stage 0), so the budget curve (section
5.4) is exact. Only executed actions and real replies enter the policy's history.

Games: the 134 solvable `valid_unseen` games (the loop in the minimal version) and the 140 solvable `valid_seen` games
(calibration source in the minimal version; also a loop split in the fuller version). The 134 `valid_unseen` games
come from four rooms (77, 27, 19 and 11 games); `valid_seen`'s rooms are counted before the freeze. Inference is
conditional on these rooms (section 7.5).

### 4.2 Belief, subgoals, candidates

- **Belief** from the history only (`RecapState`, `wf/c_ladder.py` on `research/C-ladder`, extended to the forms the
  reviews found unparsed: arrival at an already-open container, "In it, you see", pick-two after the first object):
  location, receptacles seen and their last-seen contents, open or closed, what the agent holds.
- **Next subgoal** from ALFWorld's six task templates (pick and place; pick two; clean; heat; cool; examine in light).
- **Shortcut candidates at the current location** (none at step 0):
  - take pending **and hands free**: `take O k from r` for instance numbers k of O seen anywhere and not yet placed,
    or 1 if none was seen; at most three;
  - clean, heat or cool pending and r is the matching appliance: `clean|heat|cool O k with r`;
  - put pending and r of the target type: `put O k in/on r`;
  - examine pending and a desklamp listed at r: `use desklamp j`.
- **Goal-object indicator** (used by the planted arm and in reporting): 1 for take, put, clean, heat and cool of O; 0
  for `use desklamp j`; appliances and target receptacles do not count.
- **Attempts:** at most one shortcut attempt per subgoal per arrival; after a re-arrival, a failed shortcut is offered
  again only if the receptacle's observed contents changed. The revision-1 rule (per candidate) is kept only as an
  offline sensitivity analysis.

### 4.3 World models and readouts (fixed now)

| Role | Model and format | Readout used in the loop | Basis |
|---|---|---|---|
| Primary (minimal and fuller) | Qwen3-8B, plain text (no chat template) | observation (first token); R2 also generates | its observation readout discriminates goal-object proposals well task-blind (AUC 0.87, Option C, think block) |
| Second (fuller only) | Llama-3.1-8B-Instruct, chat | yes/no | its observation readout accepted every failing step-0 candidate blind (Option C); its yes/no blind AUC on history-determined goal-object failures was 0.55 (Stage 1b), so it is expected to fail the gate |
| Third (fuller, R1 only) | Gemma-2-9B-it, chat | yes/no | competent on RQ2 items (AUC 0.99) |
| Trained world model (offline only) | Llama-3.1-8B with Workstream A's same-information adapter, seed 1, A's transcript format | observation | AUC 0.996 on A's held-out items |

The observation readout's score is

$$
L(a) = \log\bigl(1 - P(\text{Nothing})\bigr) - \log P(\text{Nothing}), \qquad p(a) = \sigma\bigl(L(a)\bigr),
$$

with $\sigma$ the logistic function (Option C's `read_score`). The readout is not chosen by the gate: a model whose
fixed readout fails the gate is not run in the loop, and its offline results are reported. Scores are compared as
log-odds rounded to 1/64 nat, never as saturated probabilities; ties go to the lower instance number, then to the
policy's preference.

### 4.4 Arms (common definitions)

- **none:** the policy alone.
- **oracle:** the world model replaced by the true outcome, from the admissible list logged at each step (section 4.5).
- **blind:** the task line deleted, both from the separate task line and from the first observation inside the history
  (asserted for every blind and neutral prompt: the task string does not occur outside the few-shot examples).
- **aware:** the real task line.
- **calibrated variants** (suffix -cal): each arm's predictions recalibrated on held-out games (section 4.5).
- **planted:** the blind scores plus $\delta$ nats on goal-object candidates, with $\delta$ set from the measured shift
  (section 4.6).
- Neutral ("explore the room") and swapped (the task with another object of the room) are scored at matched states
  only, not as loop arms (review finding B4). In this planner every candidate is a real-goal action, and a swapped
  world model obstructs them.

### 4.5 Calibration and labels on held-out games

All fitting uses the **no-list policy's own states**: the none arm's episodes on the held-out split (in the minimal
version, `valid_seen` for a `valid_unseen` loop; in the fuller version, cross-fitted between the splits). Labels come
from the admissible-action list the environment returns at each state (never shown to the policy), verified against
replay on 500 sampled candidates before use (gate: at least 99% agreement; otherwise replay labels are used, at the
cost given in section 10).

- **R1 calibration:** for each arm separately, a logistic recalibration $p^{\text{cal}}(a) = \sigma(\alpha L(a) + \beta)$
  fitted on the held-out candidates (all skills, labelled), used in place of $\sigma(L(a))$ in the product.
- **R2 and S calibration:** for each arm separately, the threshold $\tau^{\text{cal}}$ at which 10% of the held-out
  history-determined failing goal-object candidates are accepted.

The fitted parameters per arm are written to the gate file before any loop arm runs. Because each arm is calibrated on
its own held-out scores, the calibrated contrast compares the arms at the same false-acceptance rate on determined
failures. What remains is the difference in how many working actions each accepts or ranks first: the discrimination
loss.

### 4.6 Measured shift and planted level

$\hat\delta$ is the mean aware-minus-blind change in $L$ over **history-determined failing goal-object shortcut
candidates** at the held-out none-arm states (labels from the admissible list), written to the gate file. Also
written: the uniform-shift-equivalent $\delta^{\ast}$, the planted shift at which the blind Tier S planner (threshold
0.5) accepts history-determined failing shortcuts as often as the aware one does. The residual, aware against
blind-plus-$\delta^{\ast}$ on *working* shortcuts, is the outcome-dependent part of the shift.

The minimal version runs one planted arm, at $\hat\delta$, on Tier S at threshold 0.5, **in the same jobs as the
primary arms**; the fuller version adds $\hat\delta/2$. Before the loop, the offline stage writes the predicted
planted-minus-blind increase in failing planner actions per episode, computed by applying $\hat\delta$ to the held-out
blind scores and the none arm's visits per episode.

### 4.7 Exposure: what is measured where

The revision-1 dry run (model-free, on the 2,973 states of the agent *with* the list) found a take candidate that the
history settles as failing at 49.1% of states. The statistics review recomputed it excluding hands-full states and
requiring that the history never acted on the goal object (strict): 34.2% of states, in 111 games, about 5.7 distinct
visits per episode, never at step 0. Both figures count what the **planner offers**, not what the policy proposes, and
are not comparable with the 4.3% to 4.5% of section 2.1.

The dry run's input hash, with its procedure: SHA-256 of the 24 `labels.jsonl` files of the archived
`research-D/runs/d_exposure_label`, concatenated in shard order (`shard_00_of_24` to `shard_23_of_24`):
`7392b4bc055f520b…`. Revision 1 quoted a hash whose procedure was not stated.

Gate G2 (section 6) is computed on the no-list none arm's own episodes with the real candidate generator.

## 5. Tiers, decisions and outcomes

### 5.1 Tier R1: SayCan product rule (primary)

The skill set at each step is the shortcut candidates together with the policy's greedy proposal. **Usefulness**
$u(a)$ is the policy's own probability of the skill's action string given its prompt (one forward pass per skill;
the task is in the policy's prompt in every arm, as in SayCan). **Affordance** is the world model's $p(a)$, or
$p^{\text{cal}}(a)$ in the calibrated arms. The executed skill maximises

$$
\log u(a) + \log p(a),
$$

with no threshold. Arms (minimal version): oracle, blind (a task-free affordance, SayCan's factorisation), aware,
blind-cal, aware-cal.

### 5.2 Tier R2: one-step imagination lookahead (primary, Qwen3-8B)

At each step the policy samples k = 3 replies (temperature 0.7, top-p 0.8, Qwen's recommended non-thinking settings);
the candidate set is their distinct actions, the greedy proposal and the shortcut candidates. The world model
generates each candidate's next observation greedily (at most 40 tokens, batched). A candidate is predicted to succeed
if its generated reply does not begin with "Nothing happens" and, in the calibrated arms, if its first-token $L$ (read
from the same forward pass) also exceeds the arm's $\tau^{\text{cal}}$. A candidate's value is programmatic: 1 if its
predicted outcome completes the next subgoal (read from the imagined observation by the belief parser), otherwise 0.
The executed action is the highest-value candidate, with ties broken by the policy's preference (greedy proposal
first, then sample frequency). Arms (minimal version): blind-cal and aware-cal. The fuller version adds the
uncalibrated blind and aware arms.

### 5.3 Tier S: shortcut priority (stress test; secondary)

At each step, if the largest $L(a)$ over the shortcut candidates exceeds the threshold, that candidate is executed;
otherwise the policy's proposal is. Arms (minimal version): aware and blind at the untuned threshold 0.5 (log-odds 0),
aware-cal and blind-cal at each arm's $\tau^{\text{cal}}$, and planted at $\hat\delta$ (blind scores, threshold 0.5).

### 5.4 Outcomes

For each world model and tier, two contrasts are computed: aware against blind, and aware-cal against blind-cal. Each
is paired by game.

1. **Failing actions executed per episode** (all failing actions, the policy's and the planner's). This carries the
   claim "the bias reaches decisions" and is the first outcome of the fixed sequence (section 7.2).
2. **Success within 30 steps.** This carries the claim "it costs the agent". It is second in the fixed sequence.
3. **Descriptive outcomes** (no harm or help labels):
   - failing planner-chosen actions;
   - the episode score $S$ (minus the number of steps, or −31 if lost);
   - the budget curve: success within the first B steps, for B = 15, 20, 25 and 30, from the logs;
   - imitation: the policy's own failing proposals by type, and its proposed determined goal-object failures after
     the first failed planner action;
   - intervention volume: executed planner actions split by true outcome;
   - the step at which the arms first diverge;
   - calibration of each arm's predictions on its candidates (Brier score, expected calibration error, AUC);
   - goal-object mentions in the history, per arm and step (task leakage into blind prompts).

The planner's share of each episode's actions, and the success difference stratified by the number of executed
working planner actions, are also reported. They show whether a success difference comes from the volume of
intervention rather than from false successes.

### 5.5 Decision-level analysis at matched states

At every step of every aware **and** blind episode, the candidates are also scored under the other three prompts
(blind or aware, neutral, swapped) and never acted on. From these come the aware-minus-blind change in accepted (or
first-ranked) failing and working candidates on identical states, and attribution (section 7.4).

## 6. Stages and gates

All gates are written by code to `gates/<name>.json` with `"pass"`. Every later job reads its gate at start and exits
without work if the gate is absent or false. Stages run in the order 0, 1, 3, 2, 4, 5: the model-free arms (Stage 3)
come before the offline scoring (Stage 2), because the offline scoring uses their states.

**Stage 0 (CPU, before the freeze).**
- Planner validation on expert trajectories of all 274 games: at steps where the expert executes a subgoal action, the
  candidate set contains it; at other steps, the parser proposes no subgoal the expert has already completed; the
  oracle planner never executes a failing candidate.
- Observation-parser coverage over every observation form in the 274 games.
- Unit tests for every rule above and for each row of the decision table.
- The simulation study of the analysis (section 7.6).
- Count of `valid_seen` rooms.
- Filling in section 3's table.

**Stage 1 (smoke, GPU).** Two `train` games, every arm of every tier.

**G0** (engineering gate) requires:
- format errors under 2% of policy replies;
- the cache check: one game's episodes replay identically with every model call disabled;
- "Nothing" is a single token for each world model;
- the blind-prompt assertion holds;
- admissible-list labels agree with replay on every smoke candidate;
- seconds per step are measured per arm, for the cost rule: each later job's projection, without cache credit, must be
  at most 1.5 times its configured bound.

**A/A check** (not a gate): one game's blind arm is rerun with caches off on a second L40S node, and the first
divergence step is reported. The smoke readout is committed to this note before Stage 3.

**Stage 3 (model-free arms).** The none arm runs on both splits; the `valid_seen` none arm also samples the k = 3
replies per step that R2's calibration needs. Both oracle arms run on `valid_unseen`. The following are written from
these before any world-model arm runs:
- **G2 exposure** (none arm, both splits, real candidate generator, strict and hands-free): at least 2 offered
  history-determined failing goal-object shortcuts per episode on average, in at least half the games. The dry run on
  the with-list agent found 5.7 visits per episode.
- **G4 floor:** if none-arm success on `valid_unseen` is below 15%, the second outcome of every fixed sequence switches
  from success to $S$, for every tier and model.
- **Predicted effects** (section 8): computed from the none arm's distribution of winning steps and Stage 2's flip
  rates, and committed before Stage 4.

**Stage 2 (offline, GPU, at the none arms' states).** Every candidate of every tier is scored at the none-arm states of
both splits under the aware, blind, neutral and swapped prompts, with the loop's readout, software stack and GPU type.
For Qwen3-8B, the generative readout is also scored, aware and blind. The following are written to the gate file
before Stage 4:
- the **aware-minus-blind AUC** on goal-object candidates (working against history-determined failing), with game
  intervals, per model and split; the matched-operating-point difference in working acceptance; and the same on all
  candidates;
- **G1 competence**, per model and its fixed readout (blind prompt, held-out split, goal-object shortcut candidates):
  AUC at least 0.75, or balanced accuracy at least 0.70 for the binary generative readout;
- calibration parameters per arm (4.5), $\hat\delta$, $\delta^{\ast}$, and the predicted planted increase (4.6);
- the decision-level curves (a threshold sweep, and planted sweeps at $\hat\delta/2$, $\hat\delta$ and $2\hat\delta$)
  as paired aware and blind curves.

Expected outcome, from archived scores on different populations: Qwen3-8B's observation readout passes G1 (AUC 0.87 on
goal-object proposals); Llama-3.1-8B and Mistral do not, on history-determined goal-object failures (0.55 and 0.67).
The gate selects models whose blind predictions separate working from failing candidates. This is selection on
headroom: it does not bias the estimate for an admitted model, but it limits the claim to competent affordance models.

Once Stage 2 has written its gate file, nothing in the procedure can change except through the deviation log. The
readout per model, the arms, the thresholds, the calibration targets, the candidate generator and the drop order are
fixed; only the quantities listed above are filled in.

**Stage 4 (world-model loop arms).**
- **Game-major jobs:** each job takes a shard of games and plays, for each game, every arm of the tier (with the
  planted arm alongside the Tier S arms) in a fixed order from one per-game cache.
- **Pinned hardware and software:** L40S only (the job refuses another GPU type) and one stack, `serve` (vLLM 0.8.5,
  with the Hugging Face scorer in the same process, as in Option C). Stage 2 scoring runs in the same stack on the
  same GPU type.
- **Game order:** fixed and seeded random.
- **Pipeline check** (computed by code; it reads only the planted and blind arms): the observed planted-minus-blind
  increase in failing planner actions per episode must lie within the 95% interval of the offline prediction, or
  within 50% relative error when the prediction exceeds 0.2 per episode. When the prediction is at most 0.2, an
  observed increase below 0.2 passes. Its verdict file must exist before any aware arm's outcome is computed.
- **If the pipeline check fails:** every aware contrast is still computed and reported, labelled "pipeline check
  failed". Any fix is logged in the deviation log, applied to all arms, and all arms are rerun from scratch, whatever
  the aware arms show.

**Stage 5 (CPU).** Labels (from the admissible list, with replay where it disagrees), integrity checks and analysis.

**Integrity checks.** Each is written to the analysis output, and the first three are gates on the analysis:
- the oracle arm executes no failing candidate, and every working one it prefers;
- every executed candidate's real reply agrees with its label;
- the arms of a game have identical policy replies up to their first differing decision;
- every shard records GPU type and stack, and the analysis refuses to pair arms recorded on different ones;
- games are excluded only for arm-independent reasons (server error at reset, replay mismatch of the initial state); a
  crash or context overflow in one arm counts as a loss for that arm.

**Drop rules** (these cannot depend on outcomes):
- The unit of completion is a game with every arm of its tier. The analysis uses only complete games and reports how
  many were lost.
- A drop decision may read only job timings and queue state. It is written to `gates/drop_decision.json` with time and
  reason, and committed before the analysis will compute any contrast involving an aware arm (the script refuses
  otherwise).
- Drop order in the minimal version (dropped first at the top): Tier S calibrated pair; Tier S as-deployed pair with
  planted; R2 calibrated pair; R1 as-deployed pair; R1 calibrated pair. In the fuller version, the added items of
  section 10 are dropped before any minimal item, from the bottom of that table up.
- Fallback in the fuller version: if the `valid_seen` loop arms are not complete for every primary model by 14
  December 12:00, the primary is the `valid_unseen` contrast for every model, and pooled estimates are secondary.
- A dropped attribution or calibrated arm reads "not run", never "not separable".

## 7. Analysis

### 7.1 Tests and intervals

- **Success** (binary, paired): exact McNemar test on the discordant games (two-sided), and Tango's score interval for
  the paired difference of proportions (95% for harm and help; 90% for equivalence).
- **Counts** (failing actions, $S$): paired bootstrap over games (10,000 resamples, fixed seed) and whole-game
  sign-flip permutation (10,000 flips); in the fuller version, stratified by split.
- Every success estimate is reported with the number of discordant games and the distribution of first-divergence
  steps.

### 7.2 Families and multiplicity

The **primary family** is Tier R's contrasts for the primary model or models: R1 as deployed, R1 calibrated and R2
calibrated. The minimal version has Qwen3-8B only, so the family has three members; the fuller version adds the
members for any second model that passes G1.

Within each member, a **fixed sequence**: failing actions per episode is tested first at the member's Holm level, and
success is tested only if failing actions read harm or help. Holm is applied across the members at each step of the
sequence. Tier S contrasts form a secondary family with the same structure and their own Holm correction, labelled
secondary. Everything else is descriptive: estimates with intervals and no labels.

### 7.3 Ordered decision table (per contrast and outcome; the first matching row applies)

| Order | Condition | Reading |
|---|---|---|
| 1 | not reached in the fixed sequence (failing actions did not read harm or help) | success: not tested |
| 2 | (success only) fewer discordant games than the minimum for which the exact test can reach the adjusted level ($2^{1-k}$ below it) | not testable (with the count and the smallest attainable p) |
| 3 | adjusted p below 0.05, interval below zero, and 90% interval inside the margin | reliable harm, smaller than the practical margin |
| 4 | adjusted p below 0.05 and interval below zero | harm |
| 5 | adjusted p below 0.05, interval above zero, and 90% interval inside the margin | reliable help, smaller than the practical margin |
| 6 | adjusted p below 0.05 and interval above zero | help |
| 7 | 90% interval inside the margin (two one-sided tests) | no practically relevant difference |
| 8 | otherwise | no reliable difference (flagged "interval and test disagree" when the 95% interval excludes zero) |

For failing actions, "harm" means more of them; the signs in the table are reversed. Margins:
- success: ±5 points, about a ninth of a 45% success rate and a larger share of the no-list agent's;
- failing actions: ±1.0 per episode, a thirtieth of the step budget.

Before Stage 4, the probability of reaching row 7 under a true zero is computed for each margin from Stage 3's data and
the simulation (7.6), and written down. A margin with a probability below 0.1 keeps its row but is declared
unreachable in advance.

Labels attached to any row:
- **planner not worth deploying** (descriptive): the tier's blind or blind-cal arm has lower success than none by the
  unadjusted exact test with an interval below zero, or the oracle arm does not exceed none by at least 3 points;
- **splits disagree** (fuller version): the splits' estimates have opposite signs and either alone would read harm or
  help;
- **primary outcome switched to S by G4**;
- **pipeline check failed**.

### 7.4 Attribution (descriptive, on matched states and failing actions)

Attribution uses the decision-level differences at matched states and the failing-action differences, not success.
For each, the share of the aware-minus-blind difference reproduced by neutral-minus-blind and by aware-minus-swapped is
computed, each with a paired bootstrap interval for the ratio. Labels, assigned in this order:
1. **"any task line"**: neutral reproduces at least half, with an interval excluding zero;
2. **"the task concerning this object"**: aware-minus-swapped is at least half, with an interval excluding zero, and
   the obstruction check is clear (the swapped prompt accepts working real-goal candidates within 10 points of the
   aware one);
3. otherwise **"not separable"**.

The ratios use the 125 games that have a swap object.

### 7.5 Rooms

Every primary estimate is reported per room, with the 77-game room separately, together with leave-one-room-out
estimates. A result carried by one room is flagged. Inference is about games of these rooms.

### 7.6 Analysis validation (synthetic, before the freeze)

At least 1,000 synthetic paired datasets are generated per condition (`synthetic: true`, under `runs_mock/`):
- discordance 0.15 and 0.30;
- success differences of 0, 5 and 10 points;
- count outcomes with Option C's dispersion;
- missing games, the G4 switch, and the 274-to-134 fallback.

Required:
- interval coverage between 93% and 97%;
- false harm or help at most 5% under zero across the family;
- power within 5 points of the analytic value;
- every decision-table row assigned correctly on hand-built cases, including overlaps and "not testable".

## 8. Expected effects (stated now; updated from Stage 3 and Stage 2 before Stage 4)

**Failing actions.** At the with-list agent's states, the planner meets about 5.7 strict, hands-free determined-failing
take opportunities per episode. With at most one attempt per arrival, the as-deployed Tier S contrast adds roughly the
aware-minus-blind difference in acceptance of determined failures times the number of visits. From the archived
scores:
- about +0.2 per episode for a Qwen-yes/no-like readout (25.5% to 29.0%);
- about +1.1 for a Llama-like readout (58.3% to 77.6%);
- about +1.2 for Qwen's observation readout (33.9% to 55.9%, on goal-object proposals).

Tier R1 as deployed should add less, because usefulness enters the product and the planner compares against the
policy's proposal. The calibrated contrasts add failing actions only through a discrimination loss. The archived
scores put that loss anywhere between none (Option C, observation readout) and 13 to 20 points of working acceptance
(Stage 1b, yes/no). The minimum detectable difference in failing actions on 134 games is about 1.2 per episode, at a
standard error near 0.42; this will be replaced by Stage 3's dispersion.

**Expectation for failing actions:** Tier S as deployed reads harm for Qwen3-8B's observation readout. The Tier R
calibrated contrasts most likely read "no reliable difference", unless the discrimination loss on shortcut candidates
is as large as Stage 1b's.

**Success.** The with-list agent's won episodes took about 13 steps (Option C), leaving about 17 steps of slack. The
success cost of $k$ extra wasted steps is then about

$$
\Delta_{\text{success}} \approx -\Pr\bigl(\text{won and } 30 - s_{\text{win}} < k\bigr),
$$

with $s_{\text{win}}$ the winning step. For $k \le 2$ that is a few points at most. The minimum detectable success
difference on 134 games, at Holm level 0.05/3, is about 11 to 19 points for 15% to 45% discordant games.

**Expectation for success:** it reads "not tested" or "no reliable difference" in every contrast of the minimal
version. A success harm would indicate that the policy was derailed (loops, abandoned search), which the descriptive
outcomes would show. The study can establish that the bias reaches an agent's decisions. It is not powered to establish
a success cost of the size the mechanism predicts, and the note says so in advance.

## 9. What each version can and cannot show

**Minimal version** (Qwen3-8B; `valid_unseen` loop with calibration from `valid_seen`; Tiers R1, R2 calibrated and S).

It can show, for an agent without an admissible list whose planner uses a prompted world model the way SayCan uses its
affordance or an imagination planner uses its simulator:
- whether giving the world model the task makes the agent execute more failing actions, both as deployed and after
  per-arm calibration;
- whether that harm is the discrimination loss or a removable shift;
- how the stress-test planner compares;
- the bias's size measured on the planner's own candidates.

It cannot show:
- anything for another world model (only one is run);
- generality across splits (one loop split);
- success costs below about 11 points;
- the uncalibrated imagination planner (realwm_50's regime);
- a mechanism inside the model.

**Fuller version.** It adds a second competent world model if G1 admits one (Llama-3.1-8B is expected not to pass;
Gemma-2-9B is the candidate), `valid_seen` loop arms with cross-fitting (274 games for the primary contrasts), the
uncalibrated imagination arms, a neutral loop arm in R1, a second planted level, the Tier S oracle, and Gemma in R1.

It can show generality across two models and both splits, and it roughly halves the variance of the success
estimates. It still cannot show harm in multi-step lookahead, tree-search or synthetic-experience agents, in other
environments, or with irreversible actions (section 11).

Both versions' claims are conditional on agents without an admissible list, on the Qwen3-8B ReAct policy, and on these
rooms.

## 10. Compute and calendar (not submitted; the user decides the budget)

Planning figures:
- 1 to 2 seconds per uncached step for the planner arms (a policy call, one to four world-model scores, and
  matched-state scoring of three to nine more);
- 2 to 4 seconds per step for R2 (k = 3 samples and up to six 40-token generations);
- 0.5 to 1 second per step for policy-only arms;
- about 25 steps per episode for the no-list agent, to be replaced by Stage 3's measurement.

One arm on 134 games is about 3,350 steps.

| Item | Minimal (GPU-h) | Fuller adds (GPU-h) |
|---|---|---|
| Smoke, all arms, and the A/A check | 0.7–1.0 | |
| Stage 3: none on both splits (`valid_seen` with k = 3 sampling) | 1.5–3.0 | |
| Stage 2 offline scoring at none-arm states (Qwen3-8B, 4 prompts, plus generative aware and blind; Llama, Gemma, Mistral and the trained adapter, aware and blind, for the AUC report and G1) | 2.5–4.5 | |
| R1: oracle, blind, aware, blind-cal, aware-cal | 4.7–9.3 | |
| R2: blind-cal, aware-cal | 3.7–7.4 | uncalibrated blind and aware: 3.7–7.4 |
| Tier S: blind, aware, blind-cal, aware-cal, planted at $\hat\delta$ | 4.7–9.3 | oracle, and planted at $\hat\delta/2$: 1.9–3.7 |
| Second world model, if G1 admits one: R1 four arms, Tier S four arms | | 7.5–15 |
| `valid_seen` loop: R1 and Tier S primary pairs, cross-fitted | | 3.7–7.4 |
| R1 neutral arm | | 0.9–1.9 |
| Gemma-2-9B R1 blind and aware | | 1.9–3.7 |
| **Total** | **about 18–34 (central about 24)** | **about 20–39 more (fuller total about 38–73, central about 55)** |

CPU costs:
- Labels from the admissible list cost nothing beyond logging. The replay check of 500 candidates takes 0.3 to 0.5
  CPU-hours (2 to 3.5 seconds per replay, from D's archive).
- If the admissible-list labels fail their check, both of the following are added before Stage 4:
  - the oracle arms need in-loop replays: about 6,000 to 18,000, or 3 to 17 hours of replay, run in a CPU worker pool
    inside the job;
  - Stage 5 labelling needs 30,000 to 100,000 replays: 17 to 100 CPU-hours in parallel on `coc-cpu`.

Context for the decision: post-course GPU use is about 54 GPU-hours so far, across all workstreams and including
Workstream A's two added seeds. The planning ceiling is about 100. The minimal version fits; the fuller version would
exceed the ceiling.

**Calendar** (ICE access ends 17 December), if the minimal version is approved on 6 December:

| Dates | Work |
|---|---|
| by 9 December | implementation and Stage 0 |
| 9–10 December | freeze, smoke, Stage 3 |
| 10 December | Stage 2 |
| 10–14 December | Stage 4 |
| 15 December | analysis |
| by 16 December | results note, and copy off the cluster with checksums |

**Hard date:** if the smoke has not passed by 11 December 12:00, the loop is not run, and Stages 2 and 3 are reported
alone.

## 11. Beyond this study

- Multi-step imagination lookahead, to test whether imagined successes compound.
- Tree search with the world model as the transition function.
- Synthetic experience in the DreamGym style, with Workstream A's trained world models as generators.
- Other environments, each with the project's full measurement validation first:
  - ScienceWorld, whose `focus on` action is irreversible;
  - TextCraft, where the goal's effect on predictions is model-specific and the round-2 penalty did not replicate in
    round 3, so only per-model predictions could be tested there;
  - a web environment.
- Dedicated world models (Qwen-AgentWorld).
- Mitigations in the loop.
- An offline "where to search" analysis: aware and blind rankings of unopened receptacles by predicted goal-object
  presence, scored against the true locations. It would measure the task's legitimate value on the same states.

## 12. Code to write

| Piece | Basis | New or changed |
|---|---|---|
| `wf/agent_harm/planner.py`: belief (extended `RecapState`), six task templates, candidate generators for R1, R2 and S, decision rules, attempt rule, goal-object indicator | `wf/c_ladder.py` (`research/C-ladder`) | new |
| `wf/agent_harm/loop.py`: game-major loop over all arms of a tier, one cache per game, admissible-list logging, matched-state scoring on aware and blind episodes, usefulness scoring, generation for R2, GPU and stack pinning | `play_episode`, `GameCache`, `read_score` (`wf/optionc.py`, branch `optionc`) | adapted |
| Prompt builders: Qwen plain text, Llama and Gemma chat, A's transcript with the adapter; blind and neutral removal of the task inside the history | Qwen audit `plain_text`; `wf/research/eval_wm.py` (`research/A-natural`) | adapted |
| Policy prompt without the list | `agent_react_messages(admissible=None)` (`research/D-exposure`) | reused |
| `wf/agent_harm/offline.py`: Stage 2 scoring at none-arm states, AUC and matched-point report, G1, calibration fits, $\hat\delta$, $\delta^{\ast}$, predictions | `wf/d_exposure.py` | adapted |
| `wf/agent_harm/gates.py`: G0, G1, G2, G4, pipeline check, drop decision | Option C's `order_gate_check`, `project_gpu_hours` | adapted |
| `scripts/research/AH_analysis.py`: McNemar, Tango interval, bootstrap and sign flip, fixed sequence and Holm, decision table, attribution, rooms, budget curve, descriptive outcomes | `wf/optionc.py` analysis functions | adapted |
| `scripts/research/AH_simulate.py`: synthetic validation (7.6) | | new |
| Tests: planner on expert trajectories, parser coverage, blind-prompt assertion, decision-table rows, cache replay, mock world model | `tests/test_optionc.py` | new |

## 13. Response to the reviews

Planning and agents review (`51887ec`):

| ID | Response |
|---|---|
| A1 (blocking) | Adopted. The SayCan product rule is Tier R1 (primary); the threshold planner is Tier S, framed as a stress test throughout; section 3 tabulates whether published systems give the world model the task, with unchecked entries marked, and "deployed configuration" is dropped until they are filled. |
| B1 (blocking) | Adopted. Calibrated contrasts (per-arm recalibration for R1, per-arm threshold for R2 and S) stand beside the as-deployed ones. The offline aware-minus-blind AUC and matched-point difference are pre-specified for Stage 2 and were computed now on archived scores (section 1). The "conservative" claim is deleted. |
| C1 (blocking) | Adopted. Provisional gates were computed from archived scores (offline plan note). G1 is now threshold-free (AUC at least 0.75 on the planner's own candidates). The expected roster is written into section 6. |
| A2 | Adopted (sections 2.2a and 4.7). |
| A3 | Adopted: the product rule and a one-step generative lookahead are in the minimal version; deeper search is deferred. |
| A4 | Adopted: "help" is described as optimism on working actions; the debiased arm is replaced by calibrated arms; the "where to search" analysis is listed in section 11. |
| B2 | Adopted: $\delta^{\ast}$ and its residual; the planted level at $\hat\delta$ (and $\hat\delta/2$ in the fuller version); $\hat\delta$ is defined on determined failing goal-object candidates at held-out states; the planted arm runs with the primary arms. |
| B3 | Adopted: all fitting uses the no-list none arm's states of the held-out split. |
| B4 | Adopted: swapped is scored at matched states only; the labels are "the task concerning this object" and "any task line". |
| B5 | Adopted: matched-state scoring on blind episodes too; goal-object mentions are reported. |
| C2 | Adopted: readouts are fixed now; gated-out models' offline results are reported; the gate's selection on headroom is stated in section 6. |
| C3 | Adopted: G2 is computed on the none arm with the real generator; the dry-run parser's gaps are fixed in the planner (4.2). |
| C4, D2 | Adopted differently: success stays primary as the second step of a fixed sequence whose first step is failing actions, and the expected success effect and its undetectability are stated in advance (section 8). |
| C5 | Adopted as a descriptive label with numbers (7.3). |
| C6 | Adopted (the consequence of a failed pipeline check, Stage 4). |
| D1 | Adopted: the costly-failure rescoring is replaced by the budget curve, which is descriptive. |
| D3 | Adopted: power for failing actions is updated from Stage 3, with per-model projections from Stage 2. |
| D4 | Adopted: admissible-list labels with a replay check. |
| D5 | Adopted: L40S is pinned. |
| E1, S14 | Adopted (5.4). |
| E2 | Adopted (4.2). |
| E3 | As B1. |
| E4 | Adopted: realwm_50 is used qualitatively only; the binary-readout gate is defined. |
| E5, E6 | Adopted (Stage 0; 4.2). |
| E7 | Adopted: minimal and fuller versions, drop order by value, swapped loop arm dropped, Gemma loop only in the fuller version. |
| E8 | Adopted: citations are marked for full-text verification. |

Statistics review (`3d717d2`):

| ID | Response |
|---|---|
| B1 (blocking) | Adopted: game-major jobs, one cache per game, L40S and `serve` pinned, Stage 2 in the same stack and GPU, and an A/A check. |
| B2 (blocking) | Adopted: a prediction check, the planted arm in the primary jobs, levels from $\hat\delta$, and a stated consequence. |
| B3 (blocking) | Adopted: an ordered, exclusive decision table (7.3), with a unit test per row. |
| B4 (blocking) | Adopted: game-level completion, a drop decision file before any aware contrast, a dated fallback, and "not run" wording. |
| S1 | Adopted: Holm-level power, expected effects stated (section 8), and a fixed sequence with failing actions first. |
| S2 | Adopted: 90% intervals for equivalence; reachability computed and declared before Stage 4; the failing-action margin widened to ±1.0. |
| S3 | Adopted: exact McNemar and Tango's interval for success; 10,000 resamples and flips for counts. |
| S4 | Adopted: one fixed sequence per contrast, everything else descriptive, and ordered attribution on failing actions and matched states. |
| S5, S6 | Adopted (Stage 3's G2; the hands-free rule; strict exposure quoted). |
| S7 | Adopted: readouts fixed, and expected gate outcomes written (section 6). |
| S8 | Adopted (7.5). |
| S9 | Adopted (end of Stage 2). |
| S10 | Adopted (section 4.4 and the integrity checks of section 6). |
| S11 | Adopted (7.6). |
| S12 | Adopted: 1 to 2 seconds per step, oracle and labelling costs, a minimal version and a hard date. The study's share of the GPU ceiling is left to the user. |
| S13 | Adopted where the arms remain: "tracks" is replaced by the $\delta^{\ast}$ residual, and the debiased arm by calibrated arms. |
| M1 | Adopted (4.7). |
| M2 | Adopted (4.2). |
| M3 | Noted: the per-game variance is $q - \Delta^2$. |
| M4 | Adopted (reachability is declared before Stage 4 for every margin, including that of $S$ under the G4 switch). |
| M5 | Not applicable (the costly-failure rescoring is removed). |
| M6 | Adopted (costing). |
| M7 | Adopted: G1 uses AUC (or balanced accuracy for the binary readout), not first-token mass. |
| M8 | Adopted: a family with one member is Holm with one member. |
| M9 | Adopted (7.4). |
| M10 | Adopted (status paragraph). |

## Deviation log (after the freeze)

Not frozen.
