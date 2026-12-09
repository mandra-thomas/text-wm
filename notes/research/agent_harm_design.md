# Does the goal bias harm an agent that relies on its world model? (design, revision 3, 2026-12-06)

**Status: revision 3, ready for the freeze tag.** Revision 1 (`ad24682`) was reviewed by a reviewer for planning and
agents (`review_agent_harm_agents_2026-12-05.md`, `51887ec`) and by a statistician
(`review_agent_harm_stats_2026-12-05.md`, `3d717d2`); revision 2 (`f501a6c`) answered them and was reviewed a second
time (`review2_agent_harm_2026-12-06.md`, `bcc244a`: ready to freeze after three blocking and eight should-fix
changes). This revision makes those changes; section 13 lists every finding of the three reviews and the response.
The user approved the **fuller version** (central about 55 GPU-hours, hard cap 73), within a post-course total of about
160 GPU-hours. *Superseded by D-AH5/D-AH6 (two models from different developers): minimal two-model tier central about
62–67 GPU-hours, range 49–92, cap 85; fuller items only if the ledger allows (central about 120). The 55/73 figure is
the earlier single-model costing and no longer applies.* The single GPU ledger is `notes/research/README.md` on branch `research/post-course-2026-12`, and this
note cites it rather than keeping its own figure. Exploratory study with a frozen procedure: frozen at an annotated tag
before any loop job; later changes go in the deviation log with time and reason, before the affected results are
read. Shared rules: `notes/research/README.md` on `research/post-course-2026-12`.

Data used before the freeze, each with its plan committed first: the model-free exposure dry run (revision 1; section
4.7); the offline discrimination analysis on archived Stage 1b and Option C scores (`agent_harm_offline_archived_plan.md`,
plan `3bbe29a`); the planner validation against an expert on archived trajectories (Stage 0, section 6); and the
provisional competence gate for plain-text Qwen3-8B on D's archived states (`agent_harm_provisional_gate_plan.md`,
plan `362aa46`, approved under one GPU-hour; its result is recorded in that note). No world-model score of the
study's own population (the no-list agent's states) exists.

## 1. The question, and how the study is framed

The project's central finding concerns a language model used as a world model: it reads an agent's history and
predicts what the environment will reply. For an action whose failure the history already settles, the model's
predicted success rises when the agent's task line names the action's object (*aware* prompt) rather than when the
task line is removed (*blind*) or names another object (*swapped*). It is present in every competent model tested in
ALFWorld. Whether it is specific to failing actions is not established in ALFWorld: the project's corrected course
note (`exploratory_results.md` §1; `research/generalization` `86363f6`) finds the fall in AUC is against unmatched
successes, and on 37 matched successes the effect is as large as on failures. Matched items are being tested in the
cross-environment study's X1.

> When an agent's decisions depend on its world model's predictions of whether actions will work, does giving the
> world model the agent's task make the agent's planner make more decision errors, or succeed less often, than giving
> it no task line?

**The comparison is between two published design choices** (section 3, verified against papers and released code by
the second review). SayCan and WebDreamer keep the task out of the world-model or affordance call and give it to a
separate usefulness or scoring component: that is this study's **blind** arm. WMA (and DreamGym, and RAP on GSM8K,
where the question is the state) condition the world model on the task: that is the **aware** arm. In WebDreamer's
released code the task is passed into the world-model function and not used, so the choice is visible in code.

The study has two tiers, and their claims differ.

- **Tier R (representative; primary).** Planners in the published forms: SayCan's product of usefulness and affordance
  (R1), and a one-step imagination lookahead in the style of WebDreamer, run as deployed (R2). A harm here generalises
  to agents built this way.
- **Tier S (stress test; secondary).** A planner that asks the world model, at every receptacle, whether the next step
  of the task can be done there, and does it if the answer is yes, ahead of the policy. It gives the bias every
  opportunity. A null here is strong evidence that the bias does not matter for this agent; a harm generalises only to
  planners that act on a task-conditioned world model's answer ahead of their policy.

Within R1 and Tier S, two contrasts are kept apart: **as deployed** (each arm's raw predictions at the published
operating point) and **calibrated** (each arm's goal-object predictions recalibrated, or its threshold set, on
held-out games to the same false-acceptance rate). If the task's effect were a constant shift of goal-object scores,
the calibrated contrast would be zero. The archived scores say this depends on the population and readout. *[Corrected
by D-AH2: revision 3 compared the prompts on different candidate sets.]* On the with-list agent's own goal-object
candidates at the Stage 1b states scored under both prompts, under the yes/no readout in chat format (Qwen3-8B with
its empty think block), telling the verifier the task lowered AUC by 0.063 (Llama-3.1-8B, interval 0.008 to 0.121),
0.089 (Mistral-7B, 0.034 to 0.155) and 0.042 (Qwen3-8B, interval −0.008 to 0.087), against near-chance blind AUCs
(0.47 to 0.60); on take candidates alone by 0.07 to 0.10. The neutral task line leaves the blind AUC almost unchanged
(aware minus neutral is about as large as aware minus blind), so this is not an any-task-line effect. On the agent's own goal-object proposals in Option C
(Qwen3-8B, chat, think block), the effect preserved ranks (AUC change within ±0.03) although it moved scores by
several nats. The study measures this on the planners' own candidates at the no-list agent's states (Stage 2) before
any loop arm runs.

**The first outcome of every contrast is planner decision errors per episode** (section 5.4): executed failing
shortcuts plus offered working shortcuts that were not executed. An as-deployed optimistic shift raises the first
term; a discrimination loss at a matched false-acceptance rate raises the second.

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

Verified by the second review against the papers and released code (default branches on 2026-12-06: WebDreamer
`e589411`, WMA-Agents `dd89464`, llm-reasoners `f94e5ac`, llm-mcts `4c886e6`); quoted from
`review2_agent_harm_2026-12-06.md` section 2.

| System | World-model or affordance call gets the task? | Evidence | Other components that get the task |
|---|---|---|---|
| SayCan (Ahn et al. 2022) | **No** | the score factorises into an affordance of state and skill text and a usefulness conditioned on the instruction; the released notebook's `affordance_scoring(options, found_objects, ...)` takes no task | the language-model usefulness term |
| WebDreamer (Gu et al. 2024) | **No** | `world_model.py` lines 36–37 pass `task` but build the prompt from the action only; the paper's simulator is a function of observation and action | the scorer (`"User Intent: {intent}"`); the in-rollout action proposer |
| WMA (Chae et al., ICLR 2025) | **Yes**, in training and inference | the state-prediction prompt carries `OBJECTIVE: {objective}`; training data built with the objective | the value model |
| RAP (Hao et al. 2023), Blocksworld | **No** | the world-update prompt holds the block state and the action only | action-likelihood and self-evaluation rewards; a programmatic goal check |
| RAP, GSM8K | **Yes** (the question is part of the state) | the world-model prompt formats the question | — |
| LLM-MCTS (Zhao, Lee and Hsu 2023) | **No** for the commonsense belief | the location question is computed once per object and cached | the LLM policy; goal interpretation; the reward |
| DreamGym (Chen et al. 2025) | **Yes** (paper; code not found) | the experience model is conditioned on the task instruction; the annotation prompt contains `Task: {instruction}` | the same model predicts the reward |

Caveats (from the review): WebDreamer's experiment branches hold only a README; SayCan's real-robot value functions are
not released, so its "no" rests on the paper and the notebook; DreamGym's "yes" rests on the paper. Other citations:
Qian et al. (ACL 2026, arXiv 2601.03905), agents rarely invoke world-model tools; CALICO (arXiv 2612.03945, abstract
only). All to be verified from full text before external use.

## 4. Common elements

### 4.1 Environment, policy, games

ALFWorld through the project's AgentGym server, with 30 steps per episode. The policy is the RQ3 Qwen3-8B ReAct agent
with thinking off, greedy, served by vLLM, **without the admissible-action list** (D's `admissible=None` flag). The list
is a free feasibility oracle that removes the need for a world model, and almost no environment outside ALFWorld has
one. The policy's prompt does not show the step count or the cap (asserted in Stage 0), so the budget curve (section
5.4) is exact. Only executed actions and real replies enter the policy's history.

Games: the 134 solvable `valid_unseen` games and the 140 solvable `valid_seen` games; each split is a loop split and
the calibration source for the other (cross-fitting). The 134 `valid_unseen` games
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

**Fallback if the primary model fails G1 (fixed before the freeze).** If Qwen3-8B's fixed readout fails G1 at Stage 2,
the primary family uses the next model in the order Gemma-2-9B (yes/no), Llama-3.1-8B (yes/no) whose readout passes G1;
if none passes, the loop is not run and Stages 2 and 3 are reported alone. Gemma-2-9B's weights are not on ICE (the
shared cache was cleaned); they are downloaded (about 18 GB) before Stage 2 if scratch allows (at most 285 of 300 GB
after the download); otherwise Gemma is dropped from the roster and the deviation log says so. The trained world model
(Workstream A's adapter) is dropped from this study: its transcript format has no blind prompt defined in this design
(review 2, M8), and it was offline-only.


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

All fitting uses the **no-list policy's own states**: the none arm's episodes on the held-out split, cross-fitted
between `valid_seen` and `valid_unseen` (the `valid_unseen` loop uses parameters fitted on `valid_seen` states and
vice versa). Labels come from the admissible-action list the environment returns at each state (never shown to the
policy), checked against replay (G0: at least 99% agreement on up to 500 smoke candidates).

- **R1 calibration (goal-object only; review 2, S3):** for each arm separately, a logistic recalibration
  $p^{\text{cal}}(a) = \sigma(\alpha L(a) + \beta)$ fitted on the held-out **goal-object shortcut candidates**
  (working and history-determined failing), applied to goal-object skills; other skills keep $\sigma(L(a))$.
- **Tier S calibration:** for each arm separately, the threshold $\tau^{\text{cal}}$ at which 10% of the held-out
  history-determined failing goal-object shortcut candidates are accepted.
- **R2 calibration (the fallback and descriptive pair; review 2, S4):** the threshold on the **joint** rule (the greedy
  generation describes success *and* the first-token $L$ exceeds $\tau$) at which 10% of held-out history-determined
  failing subgoal candidates are accepted; if the generation alone already accepts at most 10%, no threshold is
  applied.

The fitted parameters per arm and loop split are written to the Stage 2 gate file before any loop arm runs.

### 4.6 Measured shift and planted level

$\hat\delta$ is the mean aware-minus-blind change in $L$ over **history-determined failing goal-object shortcut
candidates** at the held-out none-arm states (labels from the admissible list), written to the gate file. Also
written: the uniform-shift-equivalent $\delta^{\ast}$, the planted shift at which the blind Tier S planner (threshold
0.5) accepts history-determined failing shortcuts as often as the aware one does. The residual, aware against
blind-plus-$\delta^{\ast}$ on *working* shortcuts, is the outcome-dependent part of the shift.

Tier S runs planted arms at $\hat\delta$ and $\hat\delta/2$ **in the same game-major jobs as its other arms**. Before
the loop, Stage 2 writes the predicted planted-minus-blind increase in failing planner actions per episode (applying the
shift to the held-out blind scores and the none arm's visits per episode); the comparison with the loop is descriptive
(review 2, B2).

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

The skill set at each step is the policy's greedy proposal followed by the shortcut candidates (after the attempt
rule). **Usefulness** $u(a)$ (review 2, S6, fixed exactly): the sum of the policy's token log-probabilities of
`Action: <a>` and the end-of-turn token, after the agent's own greedy thought (the reply's text before its Action
line), under the agent's own prompt rendered by its chat template (thinking off); no length normalisation (SayCan's
form); computed by the policy server (`wf/agent_harm/policy.py`, `log_usefulness`; a unit test fixes the scored span).
A malformed greedy reply's proposal is the executed fallback `look`, scored like any skill. **Affordance** is the
world model's $p(a)$, or $p^{\text{cal}}(a)$ for goal-object skills in the calibrated arms. The executed skill
maximises

$$
\log u(a) + \log p(a),
$$

with no threshold; ties go to the earlier skill (the proposal first). Arms: oracle, blind (SayCan's configuration),
aware, blind-cal, aware-cal, and neutral (fuller version).

### 5.2 Tier R2: one-step imagination lookahead (primary)

At each step the policy samples k = 3 replies (temperature 0.7, top-p 0.8, top-k 20); the samples are cached by the
policy prompt's hash with a seed derived from the game and that hash, shared by every arm of the game (review 2, S5).
The candidate set is the greedy proposal, the sampled actions (by frequency) and the shortcut candidates; the attempt
rule applies to every candidate other than the proposal. The world model generates each subgoal candidate's next
observation greedily (at most 40 tokens). A candidate's value is 1 if its imagined observation describes it succeeding
in ALFWorld's own wording (and, in the calibrated arms, its first-token $L$ exceeds the joint-rule $\tau$), else 0;
the executed action is the first candidate with value 1 in the policy's order of preference, otherwise the proposal.

**As deployed (primary):** blind (WebDreamer's configuration: task-free simulation, task-aware value) and aware (WMA's
configuration), no threshold, gated by G1's balanced-accuracy rule for the generative readout. **Calibrated (fallback,
pre-stated):** if the generative readout fails that gate, R2 as deployed is not run and the calibrated pair is the
primary R2 member; otherwise the calibrated pair runs as a descriptive contrast. Stage 2 reports how often R2 calibrated
and Tier S calibrated would choose differently at the none-arm states.

### 5.3 Tier S: shortcut priority (stress test; secondary)

At each step, if the largest $L(a)$ over the shortcut candidates exceeds the threshold, that candidate is executed;
otherwise the policy's proposal is. Arms: aware and blind at the untuned threshold (log-odds 0), aware-cal and
blind-cal at each arm's $\tau^{\text{cal}}$, planted at $\hat\delta$ and at $\hat\delta/2$ (blind scores, threshold
0), and the oracle.

### 5.4 Outcomes

For each world model and contrast (aware against blind; aware-cal against blind-cal), paired by game:

1. **Planner decision errors per episode** (review 2, B1): the number of executed planner actions that failed, plus
   the number of offered working shortcuts that were not executed, both labelled from the logged admissible list. This
   carries "the bias reaches decisions" and is the first hypothesis of each member's graph (7.2).
2. **Success within 30 steps** (or the episode score $S$ if G4 switches): "it costs the agent". Second in the graph.
3. **Descriptive** (no labels): failing actions executed per episode (all, the policy's and the planner's) and its two
   parts; working shortcuts missed; $S$; the budget curve (success within 15, 20, 25, 30 steps); imitation (the policy's
   own failing proposals after the first failed planner action); intervention volume (planner actions by true
   outcome); first-divergence steps; calibration (Brier, ECE, AUC) of each arm's predictions; goal-object mentions in
   blind histories; the share of threshold decisions within 1/8 nat of the threshold (Tier S and R2 calibrated; review
   2, M5); and the any-task check: acceptance of working and of determined failing goal-object shortcuts under the
   blind, neutral, aware and swapped prompts at matched states (review 2, M6).

The planner's share of each episode's actions, and the success difference stratified by the number of executed
working planner actions, are also reported, to show whether a success difference comes from the volume of
intervention rather than from false successes.

### 5.5 Decision-level analysis at matched states

At every step of every as-deployed aware and blind episode of R1, R2 and Tier S, the proposal and the shortcut
candidates are also scored under the other prompts (blind or aware, neutral, swapped; first-token readout) and never
acted on. From these come the aware-minus-blind change in accepted failing and working candidates on identical states,
and attribution (7.4).

## 6. Stages and gates

All gates are written by code to `gates/<name>.json` with `"pass"`, by one job each, atomically and never overwritten
with different content (`wf/agent_harm/gates.py`). Every later job reads its gates at start and exits without work if a
gate is absent or false. Stages run in the order 0, 1, 3, 2, 4, 5: the model-free none arms (Stage 3) come before the
offline scoring (Stage 2), which uses their states.

**Stage 0 (CPU, before the freeze; done).**
- *Planner validation against an expert.* The expert is Workstream A's privileged informed solver, whose action at
  every step of A's archived trajectories is logged (`informed_action`); A has `valid_unseen` and `train` trajectories
  but none for `valid_seen`, so the validation uses those (a change from revision 2's "274 games", made before the
  freeze). Criteria: at steps where the expert's action is a subgoal action, the planner's candidates contain it (C1);
  at steps followed by an uninterrupted informed run, the planner's subgoal equals the expert's next subgoal type (C2);
  both at least 98%. Result (`scripts/research/AH_validate_planner.py`): `valid_unseen`, 804 episodes (134 games): C1
  3,339 of 3,339 (100%), C2 4,676 of 4,676 (100%); `train`, first 3,000 episodes: C1 99.98% of 11,639, C2 99.98% of
  15,334 (the misses are shared-spot takes and a held object the parser counts as non-goal). A fixed 48-episode sample
  of all six task types is a unit test (`tests/data/ah_expert_sample.jsonl`).
- Unit tests (`tests/test_agent_harm.py`, 24 tests): planner rules, prompts (task absent from blind and neutral
  queries), usefulness span, decision rules, the mock loop (decision invariants, shared prefixes, resume, A/A with
  caches off identical), the decision table's eight rows, the graph procedure, gates.
- The simulation study of the analysis (7.6): `runs_mock/agent_harm_simulation.json`, result recorded in 7.6.
- The provisional competence gate on D's archived states (`agent_harm_provisional_gate_plan.md`).

**Stage 1 (smoke, GPU).** `pace/AH_submit_smoke.sh`: two `train` games, every arm of every tier, Qwen3-8B, with the
placeholder calibration `wf/agent_harm/smoke_calibration.json` (engineering values, never used outside the smoke).
**G0** requires: format errors under 2% of policy replies; the cache check (one game's episodes replayed from the cache
alone with every model call disabled give identical episodes); "Nothing" a single token for the world model; the
blind-prompt assertion (raised at every blind and neutral prompt); admissible-list labels agreeing with replay on at
least 99% of up to 500 smoke candidates; zero decision-invariant mismatches. Seconds per step per arm are recorded for
the cost projection. **A/A check** (not a gate): one game's R1, R2 and Tier S aware episodes rerun with caches off in a
separate job, first divergence reported. The smoke readout is committed to this note before Stage 3 is submitted.

**Stage 3 (model-free none arms).** The none arm on both splits, with k = 3 samples and usefulness scores logged at
every step. Written before any world-model arm runs (`gates/stage3.json`):
- **G2 exposure** (none arm, both splits, real candidate generator, strict and hands-free): at least 2 visits per
  episode on average offering a history-determined failing goal-object take, and at least half the games with one. If
  G2 fails, no world-model loop runs and Stages 2 and 3 are reported alone.
- **G4 floor:** if none-arm success on `valid_unseen` is below 15%, the second hypothesis of every member is the episode
  score $S$ instead of success.

**Stage 2 (offline, GPU, at the none arms' states).** Qwen3-8B: shortcut candidates and proposals under aware, blind,
neutral and swapped prompts, and generation (aware, blind) for subgoal candidates; Llama-3.1-8B, Mistral-7B and
Gemma-2-9B (if available): shortcut candidates under aware and blind. Same stack and GPU type as the loop. Written to
`gates/stage2.json` before Stage 4:
- the aware-minus-blind AUC on goal-object shortcut candidates (working against history-determined failing) with game
  intervals, per model and split; the matched-point difference in working acceptance; the same on all candidates;
- **G1** per model and fixed readout (blind prompt, goal-object shortcut candidates, both splits): AUC at least 0.75;
  for the generative readout, balanced accuracy at least 0.70;
- calibration parameters per arm and loop split (4.5), $\hat\delta$, $\delta^{\ast}$, and the predicted planted
  increase;
- descriptive: how often R1's argmax differs from the greedy proposal at the none-arm states (blind and aware;
  review 2, S6); how often R2 calibrated and Tier S calibrated choose differently (S4);
- the reachability of the equivalence row for success (7.3), and the **predicted effects** (section 8), committed to
  this note before Stage 4 (review 2, M2).

After the Stage 2 gate is written, nothing in the procedure can change except through the deviation log; the readout
per model, the arms, the calibration targets, the candidate generators and the drop order are fixed.

**Stage 4 (world-model loop arms).** Game-major jobs (`pace/AH_job.sbatch`, command `loop`): each job takes a shard of
games in a fixed seeded order and plays, for each game, every arm of its tier from one per-game cache; L40S only (the
job refuses another type); the `serve` stack (torch 2.6.0, transformers 4.51.3, vLLM 0.8.5), also used by Stage 2. The
ALFWorld server is restarted every 10 games (it leaks memory on reset) and the run resumes from its saved games. Jobs
in flight at any time: at most 10 for this study.

**Decision invariants (review 2, B2; replace the planted gate).** Every executed decision is recomputed from the
quantities the episode logged with the same rule (`wf/agent_harm/checks.py`): Tier S, the threshold rule on the logged
scores, and for the planted arms, that each logged score equals the logged blind score plus the shift on goal-object
candidates; R1, the argmax of the logged usefulness and affordance; R2, the first logged value of 1, and each value
recomputed from the logged generation and threshold; oracles never execute a failing planner action when a working one
was offered; every executed planner action's real reply agrees with its label. The analysis refuses to compute any
contrast of a tier whose arms fail them. The planted arms' observed increase against the offline prediction is
reported descriptively only.

**Stage 5 (CPU).** Integrity checks and analysis (`scripts/research/AH_analysis.py`).

**Integrity checks** (written to the analysis output; the first two block the analysis): the decision invariants; the
arms of a game have identical policy proposals up to their first differing decision; every shard records GPU type and
stack, and mixed hardware or stack is flagged; games are excluded only for arm-independent reasons, and a crash or
context overflow in one arm counts as a loss for that arm.

**Drop rules** (cannot depend on outcomes): the unit of completion is a game with every arm of its tier; the analysis
uses only complete games and reports how many were lost. A drop decision may read only job timings and queue state; it
is written to `gates/drop_decision.json` (one writer) and must exist before the analysis computes any contrast (the
script refuses otherwise). Drop order (dropped first at the top): Gemma R1 pair; second-model arms; R1 neutral; Tier S
planted at $\hat\delta/2$ and Tier S oracle; `valid_seen` loop arms; Tier S calibrated pair; R2 calibrated pair (when R2
as deployed runs); Tier S as-deployed pair with planted at $\hat\delta$; R2 primary pair; R1 calibrated pair; R1
as-deployed pair with its oracle. If the `valid_seen` loop arms are not complete for every primary model by
14 December 12:00, the primary uses `valid_unseen` only, and pooled estimates are secondary. A dropped arm reads "not
run".

**Slip rule (review 2, S8; outcome-free).** If R2's generation path has not passed its unit tests and the smoke's
cache-replay check by 8 December 18:00, R2 is removed before the freeze and the primary family has two members per
model. (Status at the freeze: unit tests and the mock cache replay pass; the smoke decides the real-model check.)

**Hard date.** If the smoke has not passed by 11 December 12:00, the loop is not run and Stages 2 and 3 are reported
alone.

## 7. Analysis

### 7.1 Tests and intervals

- **Success** (binary, paired): exact McNemar test on the discordant games (two-sided), and Tango's score interval for
  the paired difference of proportions (95% for harm and help; 90% for equivalence).
- **Counts** (failing actions, $S$): paired bootstrap over games (10,000 resamples, fixed seed) and whole-game
  sign-flip permutation (10,000 flips); in the fuller version, stratified by split.
- Every success estimate is reported with the number of discordant games and the distribution of first-divergence
  steps.

### 7.2 Families and multiplicity (graphical procedure; review 2, B3)

The **primary family** has, per primary model, three members: R1 as deployed, R1 calibrated, and R2 (as deployed, or
calibrated if the generative readout fails G1). Each member $m$ has two hypotheses: $F_m$ (no aware-minus-blind
difference in planner decision errors) and $S_m$ (no difference in success). They are tested with the graphical
procedure of Bretz, Maurer, Brannath and Posch (2009) at familywise $\alpha = 0.05$
(`wf/agent_harm/stats.py`, `graph_procedure`, `primary_graph`):

- initial weights: each $F_m$ gets $1/K$ for $K$ members; each $S_m$ gets 0;
- when $F_m$ is rejected, its whole local level passes to $S_m$;
- when $S_m$ is rejected, its level passes in equal parts to the other members' $F$ hypotheses (and, through the
  graph's update rule, on to their $S$ hypotheses once those $F$ are rejected);
- the graph is updated after each rejection by the algorithm's standard rule.

With one member this is the plain fixed sequence at $\alpha$. Each hypothesis's test: the sign-flip test for $F_m$,
exact McNemar for $S_m$ (or the sign-flip test on $S$ under G4). A hypothesis "reaches" its test if its local level is
positive. The decision table (7.3) reads "rejected" in place of "adjusted p below 0.05", and uses the hypothesis's final
local level for row 2. Tier S forms a secondary family with the same graph and its own $\alpha = 0.05$. Everything else
is descriptive.

### 7.3 Ordered decision table (per contrast and outcome; the first matching row applies)

| Order | Condition | Reading |
|---|---|---|
| 1 | not reached in the fixed sequence (failing actions did not read harm or help) | success: not tested |
| 2 | (success only) fewer discordant games than the minimum for which the exact test can reach the adjusted level ($2^{1-k}$ below it) | not testable (with the count and the smallest attainable p) |
| 3 | adjusted p below 0.05, interval below zero, and 90% interval inside the margin | reliable harm, smaller than the practical margin |
| 4 | adjusted p below 0.05 and interval below zero | harm |
| 5 | adjusted p below 0.05, interval above zero, and 90% interval inside the margin | reliable help, smaller than the practical margin |
| 6 | adjusted p below 0.05 and interval above zero | help |
| 7 | 90% interval inside the margin (two one-sided tests) | no practically relevant difference *(worded "no difference beyond the stated practical margin" by D-AH4; assigned only where the margin was declared reachable)* |
| 8 | otherwise | no reliable difference (flagged "interval and test disagree" when the 95% interval excludes zero) |

For failing actions, "harm" means more of them; the signs in the table are reversed. Margins:
- success: ±5 points, about a ninth of a 45% success rate and a larger share of the no-list agent's;
- failing actions: ±1.0 per episode, a thirtieth of the step budget. *Superseded: the first outcome is decision errors (D-AH2) with margin ±0.5 per episode (D-AH3); its reachability is computed from Stage 3 (D-AH4).*

Before Stage 4, the probability of reaching row 7 under a true zero is computed for each margin from Stage 3's data and
the simulation (7.6), and written down. A margin with a probability below 0.1 keeps its row but is declared
unreachable in advance.

Labels attached to any row:
- **planner not worth deploying** (descriptive): the tier's blind or blind-cal arm has lower success than none by the
  unadjusted exact test with an interval below zero, or the oracle arm does not exceed none by at least 3 points;
- **splits disagree** (fuller version): the splits' estimates have opposite signs and either alone would read harm or
  help;
- **primary outcome switched to S by G4**;
- **decision invariants failed** (the tier's contrasts are then not computed).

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

**Result** (`scripts/research/AH_simulate.py --sims 1000 --boot 1000`, 134 games; `runs_mock/agent_harm_simulation.json`,
SHA-256 `7ad9e4a6c15ed562…`, synthetic):
- Tango 95% coverage: 93.5% to 95.5% in all six conditions (pass);
- bootstrap coverage for decision errors: 93.9% (pass);
- familywise false harm or help: 3.9% under the global null (three members), 3.5% in review 2's configuration (one
  member's first hypothesis strongly false, everything else true) (pass);
- all eight decision-table rows reached on the hand-built cases (pass);
- **power against the analytic value: fails the 5-point criterion.** The exact McNemar test is conservative (size
  3.4% to 4.6%), so its power runs 3 to 8 points below the normal approximation (24.4% against 32.5% at 15% discordance
  and a 5-point difference; 52.2% against 57.5% at 30% and 10 points). The analysis is not changed (the exact test is
  the frozen choice); the power statements of section 8 are read as upper bounds, and the detectable success
  differences are a point or two larger than stated there.
Missing games, the G4 switch and the 274-to-134 fallback are covered by the analysis code's paths (pairs of complete
games; the S branch of the graph) and the mock pipeline run, not by separate simulated conditions.

## 8. Expected effects (stated now; updated at the end of Stage 2 before Stage 4)

**Decision errors.** At the with-list agent's states, the planner meets about 5.7 strict, hands-free determined-failing
take opportunities per episode. With at most one attempt per arrival, the as-deployed Tier S contrast adds roughly the
aware-minus-blind difference in acceptance of determined failures times the number of visits: from the archived scores,
about +0.2 per episode for a Qwen-yes/no-like readout, about +1.1 for a Llama-like one and about +1.2 for Qwen's
observation readout (chat, think block). The provisional gate on D's states (plain-text Qwen3-8B, observation readout)
gives the plain-text figure and replaces these before Stage 4. Calibrated contrasts move decision errors through
missed working shortcuts: at a matched 10% false acceptance, the archived scores put the loss in working acceptance
between none (Option C, observation readout) and 3 to 10 points (Stage 1b, yes/no, matched candidates; corrected by
D-AH2 from 13 to 20), times the working shortcuts offered
per episode (about 0.8 at the with-list agent's states). The minimum detectable difference in decision errors at the
first member's initial level (two-sided $0.05/3$) is about 3.24 standard errors (review 2, M4), with the standard error
from Stage 3's dispersion; Option C's failing-action standard error (0.42 on 134 games) gives about 1.4 per episode on
134 games and about 1.0 on 274.

**Expectation:** Tier S as deployed reads harm on decision errors for Qwen3-8B; R1 as deployed reads "no reliable
difference" if R1's argmax rarely differs from the greedy proposal (Stage 2 reports this rate); R2 as deployed is
uncertain (its generative readout may be optimistic in both arms); the calibrated contrasts read harm only if the
discrimination loss on shortcut candidates is as large as Stage 1b's.
*[D-AH2]* The first outcome now counts missed working shortcuts once per arrival and subgoal (5.4), so the
calibrated contrasts' expected effect is roughly the loss in working acceptance times the arrivals that offer a
working shortcut (about 0.7 per episode at D's states: 98 such opportunities in 134 episodes, the audit's count). R1 as deployed is expected to respond to the world model only
after D-AH2's usefulness change (5.1); Stage 2 reports how often its aware and blind decisions differ.

**Success.** The with-list agent's won episodes took about 13 steps (Option C), leaving about 17 steps of slack, so the
success cost of $k$ extra wasted steps is about

$$
\Delta_{\text{success}} \approx -\Pr\bigl(\text{won and } 30 - s_{\text{win}} < k\bigr),
$$

with $s_{\text{win}}$ the winning step: a few points at most for $k \le 2$. The minimum detectable success difference
at the first member's level is about 11 to 19 points on 134 games (15% to 45% discordant games) and about 8 to 13 on
274. **Expectation: success reads "not tested" or "no reliable difference"; a success harm would indicate derailment
of the policy, which the descriptive outcomes would show.**

## 9. What the study can and cannot show

It can show, for an agent without an admissible list whose planner uses a prompted world model the way SayCan uses its
affordance or WebDreamer its simulator: whether the WMA-style choice (giving the world model the task) makes the
planner make more decision errors than the SayCan/WebDreamer choice, as deployed and after per-arm calibration;
whether a difference is a removable shift or a loss of discrimination; how the stress-test planner compares; across
two splits for Qwen3-8B and, where G1 admits one, a second model.

It cannot show: harm in multi-step lookahead, tree search or synthetic-experience agents; harm in other environments or
with irreversible actions; harm to agents that have the admissible list (Option C covered them); results for another
policy than Qwen3-8B ReAct; success costs below about 8 to 13 points; a mechanism inside the model. Inference is about
games of these rooms. The competence gate selects models with headroom: it does not bias the estimate for an admitted
model, but limits the claim to competent world models.

## 10. Compute and calendar (fuller version, approved)

The user approved the fuller version: central about 55 GPU-hours, hard cap 73 (*superseded by D-AH5 item 5: minimal
two-model tier central about 62–67, cap 85; this section's planning figures are kept as the record*). The GPU ledger is the single file
`notes/research/README.md` on `research/post-course-2026-12`; this study's usage is entered there.

Planning figures: 1 to 2 seconds per uncached step for R1 and Tier S arms (a policy call, one to four world-model
scores, usefulness scores in R1, matched-state scores in the as-deployed arms), 2 to 4 for R2 (k = 3 samples and up to
six 40-token generations), about 1 for the none arm (greedy, k = 3 samples, usefulness); about 25 steps per episode (to
be replaced by the smoke and Stage 3). One arm on 134 games is about 3,350 steps.

| Item | GPU-h (range) |
|---|---|
| Smoke (2 games, 18 arms) and the A/A job | 1–2 |
| Stage 3: none on both splits, k = 3 | 2–4 |
| Stage 2: Qwen3-8B (4 prompts and generation), Llama, Mistral, Gemma (aware and blind) | 4–7 |
| Qwen3-8B `valid_unseen`: R1 (oracle, blind, aware, blind-cal, aware-cal, neutral) | 6–11 |
| Qwen3-8B `valid_unseen`: R2 (blind, aware, blind-cal, aware-cal) | 7–15 |
| Qwen3-8B `valid_unseen`: Tier S (7 arms) | 6–13 |
| Qwen3-8B `valid_seen`: R1 and Tier S primary pairs (8 arms) | 6–12 |
| Second model if G1 admits one (R1 and Tier S, 8 arms) | 7–15 |
| Gemma R1 blind and aware | 2–4 |
| **Total** | **about 41–83; central about 55; capped at 73 by the drop order** |

The cost rule: after the smoke, each tier's projected GPU-hours (seconds per step per arm from the smoke, times arms,
steps and games, without cache credit) are written to the smoke readout; if the projection for the whole plan exceeds
73, arms are dropped in the order of section 6 before submission, and the drop decision is recorded. CPU: labels come
from the admissible list (no replay labelling); the label check replays up to 500 candidates (under one CPU-hour).

**Calendar:** freeze and smoke 6–7 December; Stage 3 7–8 December; Stage 2 8–9 December; Stage 4 9–14 December;
analysis 15 December; results note and copy off the cluster with checksums by 16 December. Hard date 11 December 12:00
for the smoke (section 6).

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

## 12. Code

| Piece | Path |
|---|---|
| Planner: belief (`history_facts`), six task templates (A's `wf/research/policies.py`, copied unchanged from `f86fe44`), shortcut candidates, attempt rule, decision rules, goal-object indicator | `wf/agent_harm/planner.py` |
| World-model prompts (RQ2 prompts; blind via Stage 1b's guards), plain-text and chat rendering, obs/yes-no/generative readouts, mock | `wf/agent_harm/wm.py` |
| Policy: greedy, seeded samples, usefulness via vLLM prompt log-probabilities, the no-list prompt with its assertions | `wf/agent_harm/policy.py` |
| Game-major loop, per-game cache, arms, matched-state scoring, decision errors | `wf/agent_harm/loop.py` |
| Stage 3 and Stage 2 (scoring, AUC report, G1, calibration, shift, predictions, descriptive overlaps) | `wf/agent_harm/offline.py` |
| Exact decision invariants | `wf/agent_harm/checks.py` |
| Tests, intervals, graph procedure, decision table, reachability | `wf/agent_harm/stats.py` |
| Gates and run records | `wf/agent_harm/gates.py`, `wf/agent_harm/meta.py` |
| Entry points: loop, stage3, offline-score, stage2-gate, cache-check, label-check, smoke-gate, aa-check, drop-decision | `wf/agent_harm/cli.py` |
| Jobs | `pace/AH_job.sbatch`, `pace/AH_cpu.sbatch`, `pace/AH_submit_smoke.sh`, `pace/AH_provisional_gate.sbatch` |
| Analysis, simulation, planner validation, provisional gate | `scripts/research/AH_analysis.py`, `AH_simulate.py`, `AH_validate_planner.py`, `AH_provisional_gate.py` |
| Tests | `tests/test_agent_harm.py`, `tests/data/ah_expert_sample.jsonl` |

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
| S2 | Adopted: 90% intervals for equivalence; reachability computed and declared before Stage 4; the failing-action margin widened to ±1.0 (superseded: ±0.5 on decision errors, D-AH3). |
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

Second-round review (`bcc244a`):

| ID | Response |
|---|---|
| B1 (blocking) | Adopted: the first hypothesis of every member is planner decision errors per episode (executed failing shortcuts plus offered working shortcuts not executed); failing actions are descriptive (5.4); margins ±1.0 kept (superseded: ±0.5, D-AH3), reachability declared before Stage 4 (computed from Stage 3, D-AH4); in the simulation study (7.6). |
| B2 (blocking) | Adopted: exact per-step decision invariants on every episode of every arm replace the planted gate; the prediction comparison is descriptive (6). |
| B3 (blocking) | Adopted: graphical procedure with weights and propagation, implemented and simulated, including the review's configuration (7.2, 7.6). |
| S1 | Adopted: section 3 filled from the review; blind is the SayCan/WebDreamer configuration, aware the WMA/DreamGym one (1, 3). |
| S2 | Adopted: provisional gate for plain-text Qwen3-8B on D's states (plan `362aa46`, result in its note); fallback named (4.3). |
| S3 | Adopted: R1 recalibration on goal-object shortcut candidates only (4.5). |
| S4 | Adopted: R2 as deployed is the primary R2 member, gated by the generative G1; R2 calibrated with a joint-rule threshold is the pre-stated fallback and otherwise descriptive; Stage 2 reports R2-cal versus S-cal disagreement (4.5, 5.2, 6). |
| S5 | Adopted: seeded sample cache shared by the arms of a game; the A/A job includes an R2 episode (5.2, 6). |
| S6 | Adopted: usefulness defined exactly, with a unit test; Stage 2 reports R1's argmax-versus-greedy rate (5.1, 6). |
| S7 | Adopted: section 1 corrected. |
| S8 | Adopted: slip rule and the single GPU ledger (6, 10). |
| M1, M7 | Adopted (section 1: "preserved ranks"; formats marked). |
| M2 | Adopted (predicted effects at the end of Stage 2). |
| M3 | Adopted (G2's consequence). |
| M4 | Adopted (section 8, at the first member's initial level). |
| M5, M6 | Adopted (5.4). |
| M8 | The trained world model is dropped from this study (4.3). |

## Deviation log (after the freeze)

Frozen at the annotated tag `research-agentharm-design-frozen-2026-12-06` (commit `09f4507`), 2026-12-06.

- **D-AH1 (2026-12-06, after the freeze, before the smoke ran; no data).** `pace/AH_submit_main.sh` (the Stage 3, Stage
  2 and Stage 4 submission lists) was added after the tag. It only submits the cli commands of section 6 with the
  frozen arms, splits, gates and calibration file; no rule, threshold, arm or analysis changes. The loop jobs run from
  the commit that adds it, which differs from the tag only by this script and this entry.
  *Correction (D-AH2):* D-AH1's "no arm changes" was inaccurate: its Stage 4 list ran Mistral-7B loops and Gemma
  Tier S and calibrated arms that the design does not contain. D-AH2 replaces that list.
- **D-AH2 (2026-12-06, after the freeze, before any loop or smoke episode ran; no data of this study's population).**
  An independent adversarial audit of revision 3 at `2280884` (one critical, six major findings) and a
  shared-infrastructure audit (two findings) were answered before any job ran. The smoke and provisional-gate jobs
  were held, the fixed code tagged, and the smoke resubmitted from it. Changes:
  1. *R1 usefulness (audit C1, critical).* Scored in SayCan's form: the action text right after "Action:" at the start
     of the reply, with no thought (5.1 is superseded on this point). Reason: after the agent's own greedy thought the
     proposal is near-certain and other skills are 10 to 20 nats lower, so no world-model shift could change R1's
     decision and both R1 contrasts would read "no practically relevant difference" by construction. Pre-stated rule,
     independent of loop outcomes: Stage 2 computes, at the none-arm states of the held-out split, how often R1's aware
     and blind decisions differ (as deployed and calibrated); a member under 2% of states is reported descriptively and
     gets no weight in the graph (its weight goes to the other members). Every row-7 reading is reported with the number
     of games in which the two arms played identical episodes.
  2. *Archived offline comparison (audit M1).* Revision 3's numbers compared each prompt on a different candidate set.
     Recomputed on candidates scored under both prompts (`agent_harm_offline_archived.json`, corrected script); sections
     1 and 8 and the offline note corrected. Stage 2's report uses the same restriction.
  3. *Decision errors (audit M2).* A missed working shortcut counts once per arrival and subgoal (at least one working
     shortcut offered, none executed during that arrival by planner or policy); executed failing planner actions count
     each. The per-step count of revision 3 is kept as a sensitivity.
  4. *Tier S chooser (audit M3).* A shortcut equal to the policy's proposal is the policy's action (as in R1 and R2).
  5. *Families and job list (audit M4).* The primary family is one model's members: Qwen3-8B, or the first fallback
     (Gemma-2-9B, then Llama-3.1-8B) whose readout passes G1 (`primary_resolved` in the Stage 2 gate). Other models
     are reported apart, each in its own graph. A fallback primary runs R1 and Tier S without R2 (no generative scores),
     so its family has two members. Stage 4 list (`pace/AH_submit_main.sh`): the primary's R1 (with none and oracle; R1
     neutral for Qwen), R2 (Qwen only), Tier S (with none, planted at the shift and half, oracle) on `valid_unseen`;
     R1 and Tier S pairs (with none) on `valid_seen`; Llama R1 and Tier S pairs and Gemma R1 blind and aware on
     `valid_unseen` if their readouts pass G1. Mistral is scored offline only. Gemma's weights are now on ICE (pinned
     snapshot, 18 GB) and Gemma is scored at Stage 2. The none arm runs inside each R1 and Tier S job (about 1 GPU-hour
     in all) so the deployability labels use the same games and caches.
  6. *G1 and the Stage 2 AUC within take shortcuts (audit M5).* Failing goal-object shortcuts are takes only; G1 (blind
     AUC at least 0.75), the aware-minus-blind AUC and the matched-point difference are computed on take shortcuts; the
     pooled values and the counts per verb are descriptive.
  7. *Stage 2 completeness (audit M6).* Qwen3-8B is scored in two shards, the other models in one job; the gate runs
     after all succeed (afterok) and refuses to write unless every expected score exists, recording expected and scored
     counts. Stage 2 runs once Stage 3 exists, whether or not G2 passed (as section 6 says).
  8. *Revisions and attention (infrastructure audit).* The world model and the policy's tokenizer load the pinned
     snapshots (`wf.constants.REVISIONS`) and assert the loaded commit; Gemma-2 loads with eager attention (its
     attention-logit soft-capping) and its chat-template settings from `wf/families.py`, asserted at load. Cached
     snapshots on ICE match the pins for all four models. No step had run, so no recorded revision needed checking.
  9. *Smaller fixes.* Shared-prefix failures block a tier's contrasts like decision-invariant failures; a crash in one
     arm is recorded as a loss for that arm; torn cache lines are repaired on resume; under G4 the episode score's margin
     is 1 step (a sign-flip test, no discordance row); each job checks it runs the commit it was submitted for and
     writes its own run record; the logistic recalibration has a unit ridge and falls back to the identity if it does
     not converge; calibrated R2 without a threshold fails loudly; the label check takes executed planner actions first,
     then offered shortcuts; the analysis now computes the planned attribution ratios and labels (7.4), calibration
     (Brier, ECE, AUC) per arm, imitation, goal-object mentions in histories, "splits disagree", a one-room flag, and the
     calibrated arms' false acceptance on the loop's own states.
  Not changed (disclosed): equivalence reachability is still computed for success only, on a fixed grid of discordance;
  the decision-error margin's reachability is read from Stage 3's dispersion when the predictions are written.
  Tests: 30 pass (six new for these changes); the mock pipeline (none arms, Stage 3, a refused partial Stage 2, the full
  Stage 2 gate, every tier, the analysis) runs with zero decision-invariant and shared-prefix mismatches. Cost: the
  central projection stays about 55 GPU-hours (the usefulness change costs nothing; none arms add about 1, Gemma scoring
  about 1, the dropped Mistral and Gemma loop arms save about 4).
- **D-AH3 (2026-12-06, after D-AH2, before any loop episode existed; no data).** An independent review of `da94b62`
  found one critical and seven minor problems, answered here:
  1. *Exceptions (critical).* D-AH2 recorded any exception as a zero-step loss and marked the game done, which would
     bias the contrasts (arm order) and turn a deterministic bug into "no practically relevant difference". Now only a
     context overflow (a prompt longer than the model or the policy server accepts; `wf/agent_harm/errors.py`) ends an
     episode as a loss for that arm, keeping the partial trace and the decision errors made before it. Every other
     exception propagates before the game is written: server errors restart the servers and replay the game (at most
     three times in a row), anything else fails the job, which is resubmitted after a fix (deviation log). G0 fails on
     any episode error; the analysis blocks a tier with any episode error other than a context overflow and reports
     overflows.
  2. *Missed working shortcuts.* An arrival's opportunity counts as taken if any working shortcut offered in that
     arrival, before the attempt rule's filtering, was executed by planner or policy.
  3. *Attempts.* An executed shortcut is an attempt whoever chose it: after the policy executes a shortcut, the planner
     is not offered that subgoal again in the same arrival.
  4. *Files per shard.* Episodes, done markers and caches are written per shard (`*_shardNN.jsonl`); readers combine
     a folder's shards, keeping one episode per split, game and arm (the last written), so a game replayed after a job
     was killed between its episodes and its done marker is counted once.
  5. *Stage 2 jobs.* Qwen3-8B in two shards; Llama-3.1-8B, Gemma-2-9B and Mistral-7B in one job each. The gate runs
     after Qwen's shards succeed and the other jobs end; it requires Qwen's scores complete, and takes each other model
     only if its scores are complete (recorded with expected and scored counts). Stage 2 estimate revised from 4–7 to
     8–11 GPU-hours (about 55,000 Qwen passes and 7,000 generations, about 40,000 passes each for Llama and Gemma, 14,000
     for Mistral, unbatched).
  6. *Gates.* A loop job whose gate is missing exits nonzero; Stage 3 writes its gate only when each split's none arm
     holds every solvable game (134 and 140).
  7. *R1 activity rule (D-AH2 item 1), stated precisely.* The denominator is the none-arm states of the held-out split
     at which R1 has at least one shortcut skill besides the proposal (the states where its aware and blind choices
     can differ); threshold 2% of those states. A member counts as active for a model only if it is active for every
     loop split it ran on. Other models are analysed with the primary's structure: their R1 and R2 members in one graph
     with the same activity rule, their Tier S pair in a second graph.
  8. *Margin for decision errors.* Counting missed shortcuts once per arrival makes the first outcome smaller (expected
     calibrated effects about 0.02 to 0.2 per episode; Tier S as deployed about 1). With the old ±1.0 margin, row 7
     ("no practically relevant difference") would be reached by construction for most calibrated contrasts. The margin
     is set to **±0.5 decision errors per episode**: one more planner error every two episodes, about a tenth of the
     five to six decision opportunities per episode at D's states. Its reachability under a true zero is computed from
     Stage 3's dispersion and written before Stage 4, as for success.
  9. *Smaller.* The logistic recalibration records whether it converged (gate file); the CPU job script checks the
     commit it was submitted for.
  Tests: 35 pass (five new). The mock pipeline runs end to end with two shards per tier, a refused partial Stage 3,
  optional Stage 2 models (an incomplete one left out), zero invariant and prefix mismatches. Cost: central projection
  about 59 GPU-hours (Stage 2 revised as above), cap 73.
  The smoke chain submitted at `da94b62` runs that code; its episodes are inspected for errors before G0 is read, and
  its readout says which code it tested.
- **D-AH4 (2026-12-06, after D-AH3, before any loop episode existed; no data).** The review of D-AH3 (`dd42958`)
  found no code bug and one procedural problem: the queued smoke (jobs 7595980 to 7595986) ran `da94b62`, whose gate
  did not fail on episode errors and whose control flow, overflow detection, per-shard files and restart loop differ
  from the code to be run. Those jobs were cancelled before they started (no gate file existed, so none was removed),
  and the smoke is resubmitted from this commit into a fresh folder named by the commit (`runs/smoke_<commit>`).
  Minor changes:
  1. *Primary resolution.* The Stage 2 gate walks the fallback order and leaves `primary_resolved` empty, with the
     reason, if a model earlier in the order has incomplete scores (no silent skip).
  2. *Repair.* Torn last lines are repaired in the episode and done-marker files as well as the cache at the start of a
     run.
  3. *Reachability of the decision-error margin.* Computed in code at Stage 3 (`gates/stage3.json`,
     `reachability_decision_errors`): conservatively, the per-game difference is given the standard deviation of a
     difference of two independent episodes' opportunity counts (arrival-and-subgoal groups offering a shortcut); the
     probability that the 90% interval falls inside ±0.5 under a true zero is computed for 134 and 274 games, and the
     pre-stated rule applies: below 0.1, rows 3, 5 and 7 are not assigned for the first outcome. Success's reachability
     grid (Stage 2) is reported, not applied, because it depends on the loop's discordance.
  4. *Wording.* Row 7 reads "no difference beyond the stated practical margin" (the success and decision-error
     margins are on different practical scales); stale ±1.0 mentions are annotated.
  Caveats (from the reviewer, disclosed): part of D-AH3's margin rationale cites predicted effects, which is acceptable
  only because the change tightens the margin; the "five to six decision opportunities per episode" figure comes from
  D's states of the agent with the list, not the no-list agent (Stage 3 replaces it); overflow counts are watched in the
  smoke and Stage 3. Tests: 37 pass (two new); the mock smoke flow passes G0 in the new folder layout.
- **D-AH5 (2026-12-08, before any agent-harm data existed; the smoke had not started).** The project owner decided
  that the agent-harm result is carried by **two models from different developers**: Qwen3-8B and one of Gemma-2-9B
  or Llama-3.1-8B, in the minimal tier and in every larger tier, and raised the budget to fund it.
  1. *Origin disclosure.* Qwen3-8B was first made the primary model partly for its large earlier effect: revision 1
     (`ad24682`, section 4.3) gave "largest effect in nats; very confident" as its basis. Revision 2 (`f501a6c`)
     re-based the choice on competence (a task-blind AUC of 0.87 from Option C, in another prompt format), and the
     drop order then left the primary model's arms last. The owner's rule (shared research README, `0533848`) forbids
     choosing models, environments or conditions for confirmatory tests by their earlier effects. A second model from
     another developer is added for that reason. Qwen3-8B stays because the owner chose this option knowing its origin.
  2. *Second model, by a rule fixed now that uses no effect size* (`wf/agent_harm/offline.py`, `carried_models`).
     Among Gemma-2-9B and Llama-3.1-8B, the one whose fixed readout passes G1 at Stage 2 (the frozen gate as amended by
     D-AH2: task-blind AUC at least 0.75 on the planner's own take shortcuts, working against history-determined
     failing, at the no-list agent's states, on both splits); if both pass, the one with the higher task-blind take
     AUC (mean of the two splits; ties to Gemma-2-9B, the earlier in the fallback order); if neither passes, the study
     reports Qwen3-8B alone and says the two-developer requirement was not met. If Qwen3-8B fails G1, the result is
     carried by the second-model candidates that pass (two developers if both pass). The Stage 2 gate records the
     choice and its reason (`two_models`); both candidates' Stage 2 scores are required for it.
  3. *How the two models carry the result.* The primary family covers both models' primary members (R1 as deployed,
     R1 calibrated, R2), with the R1 activity rule per model. **Alpha split:** equal, 0.025 per model, each model's
     members tested with the graph of section 7.2 at its share; if every hypothesis of one model's family is rejected,
     its share passes to the other model's family, which is retested at 0.05 (Holm-type passing between the two
     families; `two_model_readings`). Reasons: the owner requires both models to carry the result, so neither is
     privileged by a larger share; an equal Bonferroni split with closed-testing propagation keeps the familywise error
     at 0.05 with no assumption about the dependence between the models. Tier S forms its own two-model family with
     the same structure. **Joint table** (`joint_reading`), per member and outcome, fixed now, ordered and exclusive:
     J1 harm in both models; J2 help in both; J3 opposite directions (named); J4 harm in one model only (named; a
     boundary condition, not a general result); J5 help in one only (named); J6 no difference beyond the stated
     practical margin in either model; J7 otherwise (harm in neither; each model's reading given). Both models'
     readings are always reported beside the joint reading; neither model's result may be dropped or demoted after the
     fact, and null readings are reported with the same prominence as harm. Every reading of this study is labelled
     exploratory (the status paragraph at the top of this note; see D-AH6).
  4. *Generation for the second model.* Gemma-2-9B and Llama-3.1-8B are both scored for generation at Stage 2 (their
     R2 as deployed is gated by the generative balanced-accuracy rule, as Qwen's): about 2 to 3 GPU-hours each.
  5. *Cost and schedule* (1.5 s per uncached step for R1 and Tier S arms, 3 s for R2, about 25 steps per episode;
     Gemma about 20% slower). Shared: smoke 1–2, Stage 3 2–4, Stage 2 11–18 (Qwen 4–6, Llama 3–5, Gemma 3–6, Mistral
     about 1; corrected by D-AH6 from 10–17). Per carrying model, minimal tier on `valid_unseen` (R1 with none and oracle, 6 arms; R2's primary pair;
     Tier S with none and planted, 6 arms): 15–30 (Qwen, Llama), 18–36 (Gemma). **Minimal two-model tier: central
     about 62 (Llama second) to 67 (Gemma second); range 49–92; cap 85.** Fuller tier adds per model the `valid_seen`
     R1 and Tier S pairs, R2's other pair, Tier S planted at half and oracle (and Qwen's R1 neutral): about 50–55 more,
     **central about 120, range 90–160**, which exceeds the raised budget; the fuller items run only if the ledger
     allows, after the minimal tier. Chain duration with the two models' jobs in parallel and no queue wait: smoke 3 h,
     Stage 3 3 h, Stage 2 6 h (Gemma's job), gate 0.5 h, Stage 4 minimal 10 h (two waves of at most 10 jobs), analysis
     1 h: about 24 hours. **Latest smoke start: 13 December 12:00**, assuming at most 12 hours of cumulative queue wait
     after it, so that the analysis ends by 15 December and 16 December is left to copy everything off ICE.
     **Drop order if the schedule slips** (always symmetric across the carrying models, so the second model is never
     removed before a Qwen-only arm): (1) every fuller-tier item; (2) Tier S calibrated pairs; (3) Tier S as-deployed
     pairs with planted; (4) episodes: each Stage 4 job keeps its shard 0 only (`game_order[0::2]`, every other game of the
     fixed seeded order, 67 games, the same games for both models; wording corrected by D-AH6); (5) R2 pairs; (6) R1 calibrated pairs; the R1 as-deployed pairs
     with their none and oracle arms are kept last. A drop decision reads only timings and queue state and is written
     to `gates/drop_decision.json` before any contrast is computed.
  6. *Gates and tests.* A loop job refuses (nonzero exit) unless the Stage 2 gate records the two-model choice
     (`two_models.ready`: both candidates' competence results exist, or the "neither passes" branch is recorded), and it
     runs only for a carrying model (`--descriptive-model` marks any other model's run). The Stage 4 list
     (`pace/AH_submit_main.sh`) is built from the carrying models, minimal tier first and interleaved across models.
     Tests: 41 pass (six new: the alpha split and passing, the joint table, the second-model rule's branches, the loop's
     refusal). The simulation study adds two familywise checks (both models null; one model's family entirely false
     and the other null), recorded below when the run ends.
  Simulation result (`scripts/research/AH_simulate.py --sims 600 --boot 600`; `runs_mock/agent_harm_simulation_dah5.json`,
  SHA-256 `ae15fce2bd9f8447…`, synthetic): familywise false harm or help with both models null 5.0% (300 simulations,
  Monte Carlo standard error about 1.3 points; within the check's 6% allowance; the sign-flip tests use only 150
  flips in this check, which coarsens their p-values), with one model's family entirely false and the other null 2.7%;
  the single-model checks of 7.6 pass again (3.3% and 3.7%); Tango coverage and bootstrap coverage (94.8%) pass; the
  power-against-analytic check fails as before (the exact McNemar test is conservative).
- **D-AH6 (2026-12-08, before any agent-harm data existed; the smoke had not started).** Fixes from an independent
  check of D-AH5, which found the error control sound (an equivalent graph with small edges agreed with the code on
  40,000 random p-value sets; familywise error 4.48% with independent models, 5,000 runs, Monte Carlo standard error
  0.29 points; 2.33% with identical data, 3,000 runs, 0.28; 4.03% with one model's family false, 3,000 runs, 0.36) and
  the selection rule blind-arm only.
  1. *Joint table (blocking).* Rows J4 and J5 are split. J4a (J5a): harm (help) in one model while the other reads "no
     difference beyond the stated practical margin": a boundary condition. J4b (J5b): harm (help) in one model while the
     other is not tested, not testable, descriptive (R1 activity rule) or "no reliable difference": "harm in A; not
     replicated or not determined in B", not a boundary condition. J7 now reads "no harm or help reading in either
     model; at least one not determined". No row implies a difference between the models, which would need a
     between-model test the study does not run. Every branch is tested.
  2. *Pairing.* The joint table pairs R2 by role: if one model ran R2 as deployed and the other R2 calibrated, the row
     reads "not comparable: different R2 variants"; a member missing in one model reads "not run in B". When the other
     carrying model has no data, a model's level stays 0.025 (no pass-through without rejections: the pass-through
     condition is that every hypothesis of the other family was rejected).
  3. *Equivalence.* Each model's equivalence reading (rows 3, 5 and 7) is two one-sided tests at 0.05 per side; J6 is
     an intersection-union test of the two models' equivalence readings and lies outside the familywise claim.
  4. *Drop order in code.* The analysis excludes every arm listed in `gates/drop_decision.json` for every carrying model,
     and warns in the joint table when the two models' complete-game sets differ. The Stage 4 list places item k of each
     model next to each other (positions 2k−1 and 2k); a wave must consist of whole pairs (the submission script refuses
     otherwise), for example items 1–8 and then 9–12, so no slip can leave arms for one model only.
  5. *Reachability.* Stage 3 also computes the decision-error margin's reachability for 67 games; the analysis computes
     it at the actual number of paired games from Stage 3's dispersion, and a missing value means unreachable.
  6. *Deadlines (supersede the frozen "11 December 12:00" hard date and the section 6 drop order).* Arithmetic: the
     user's QOS allows about 1,920 running GPU-minutes, so at most four 8-hour loop jobs run at once; the minimal
     two-model tier has 12 loop jobs, so three waves of about 6.5 hours, about 20 hours. With the smoke (3 h), Stage 3
     (3 h), Stage 2 (6.5 h, Gemma's job with generation) and the analysis (1 h), the chain takes about 34 hours with no
     queue wait. Working back from the analysis ending by 15 December 23:59 (16 December copies everything off ICE):
     **latest smoke start 13 December 12:00; latest smoke-gate pass 13 December 18:00; latest Stage 2 gate 14 December
     12:00; latest Stage 4 start 14 December 18:00; loop hard stop 15 December 20:00** (unfinished loop jobs are
     cancelled and only games complete in every arm of a contrast are used). A missed deadline applies the D-AH5 drop
     order automatically, cumulatively: missed smoke start → steps 1 and 2; missed smoke-gate pass → also step 3;
     missed Stage 2 gate → also step 4 (shard 0 only); missed Stage 4 start → also step 5. The drop decision is
     written to `gates/drop_decision.json` with the deadline that triggered it. At the top of the cost range (about 92
     GPU-hours) there is no room for a rerun of any stage.
  7. *Overrides.* `AH_analysis.py --models` records `override: true` beside the gate's carrying list (and whether the run
     is mock); a confirmatory reading never uses it.
  8. *Labels.* Every reading of this study is exploratory: because of how Qwen3-8B was selected (D-AH5) and how often the
     design was amended after the freeze (D-AH1 to D-AH6). The second-model selection rule and the familywise control
     are applied all the same.
  9. *Smaller.* The Stage 2 gate step now runs after every scoring job ends (afterany) and checks the files
     (`pace/AH_stage2_auto.sh`): a failed Llama or Gemma scoring job is resubmitted once automatically; if its scores
     are still incomplete, the model is recorded "unavailable (job failure)" and the selection rule applies to the
     remaining candidates; incomplete Qwen scores stop the step (no gate). D-AH5's text is corrected: shard 0 is every
     other game of the fixed order (`game_order[0::2]`), and Stage 2 costs 11–18 GPU-hours.
  Tests: 42 pass (the pass-through test now checks that the second model's level is 0.05 when Qwen's family is fully
  rejected; a non-carrying model's loop exits 0 without work; `--descriptive-model` runs). Committed before the smoke
  started; no smoke readout had been read.
  *Run record (2026-12-08).* The smoke chain and provisional gate queued at `92d12c1` (provisional gate 7596361, smoke
  7596362, A/A 7596363, cache check 7596364, label check 7596365, smoke gate 7596366, A/A comparison 7596367) were
  cancelled while all were still pending (none had started; no gate file existed), so that the smoke certifies the
  code the main run will use. The ICE checkout was moved to `34134e7` (clean) and the same chain resubmitted from it
  with the same priority (no nice): provisional gate 7633869, smoke 7633870 (folder `runs/smoke_34134e7`), A/A 7633871,
  cache check 7633872, label check 7633873, smoke gate 7633874, A/A comparison 7633875.
- **D-AH7 (2026-12-08, after the smoke job ran but before any smoke-gate, cache, label or A/A output existed; no
  world-model arm has run).** Two infrastructure bugs, found by reading the failed smoke job 7633870.
  1. *Arguments cut at the first comma.* `sbatch --export=ALL,AH_CMD=...,AH_ARGS="..."` splits its list at every comma,
     quotes notwithstanding, so `AH_ARGS` ended at `--arms none` (the job log prints `args: --out .../smoke_34134e7
     --split train --arms none`). The job therefore ran the none arm only, without `--max-games 2`, `--k-none 3`,
     `--smoke` or the calibration file, and walked through the train split, 10 games per ALFWorld server. The same
     construction was in the A/A job (`--arms r2_aware,s_aware,r1_aware`), the Stage 4 submissions (`--require
     smoke,stage3,stage2`) and, harmlessly, the jobs without commas. Fix: every agent-harm submit script now sets
     `AH_*` in the sbatch command's own environment and passes a bare `--export=ALL`; a test fails on any
     `--export=ALL,` in `pace/AH_*.sh`.
  2. *One port for every server restart.* The ALFWorld port was derived from the job id alone, so all restarts used
     port 36370. On the 24th start the bind failed ("address already in use") although the free-port check passed,
     and the three retries picked the same port; the job exited after 2 h 51 min. Fix: each start in a job shifts
     the port (`pace/_common.sh`). Long loop jobs restart the server about every 10 games, so this also protects
     Stages 3 and 4.
  *What was produced and seen.* `runs/smoke_34134e7` holds 230 none-arm episodes on train games (k = 1, greedy, no
  smoke flag). They belong to no analysis population (Stage 3 uses the validation splits; the smoke uses two train
  games with every arm) and are excluded from every analysis; the folder is kept, marked `INVALID_D-AH7`. The person
  diagnosing the failure saw their summary: 0 of 230 games won, every episode at the 30-step limit, many with nearly
  every step failing (for example repeated `look in sinkbasin 1`). This bears on the G4 floor (none-arm success on
  `valid_unseen` below 15%), which stays as written: it is a fixed rule applied to Stage 3's data, and nothing in the
  design, the policy prompt or the model list is changed in response. Cost: 2.85 GPU-hours on one L40S.
  *Code.* Nothing that produces or scores an episode changed: only `pace/AH_submit_smoke.sh`,
  `pace/AH_submit_main.sh`, `pace/AH_stage2_auto.sh`, `pace/_common.sh` and a new test. Tests: 45 pass. The
  provisional gate (7633869) passed its arguments without commas and is unaffected. The smoke is resubmitted from
  this commit into a new folder; the D-AH6 deadlines are unchanged (latest smoke start 13 December 12:00).

## Smoke readout (Stage 1, commit `19a5607`; recorded 2026-12-09 before Stage 3 was submitted)

Jobs (ICE, checkout `19a5607`, clean; NVIDIA L40S; `serve` stack, vLLM 0.8.5; Qwen3-8B at `b968826d…` for the policy
and the world model): smoke loop 7644794 (21 min), A/A rerun with caches off 7644795 (12 min 43 s), cache check
7644796, label check 7644797, smoke gate 7644798, A/A comparison 7644799. Folder `research/AH/runs/smoke_19a5607`; the
label and cache checks are also in `notes/research/agent_harm_smoke_19a5607/` (`c9a3c1c`). The folder
`runs/smoke_34134e7` is invalid (D-AH7) and excluded.

**G0: pass** (`gates/smoke.json`, SHA-256 `aa98704e3a0c2b55…`, written 2026-12-09 01:53 by the smoke-gate job):

| Check | Result |
|---|---|
| Episodes (18 arms × 2 train games) | 36 written, 36 expected |
| Episode errors (any) / context overflows | 0 / 0 |
| Format errors in policy replies | 0% |
| Cache check (one game's episodes replayed from the cache with every model call disabled) | identical, 18 arms |
| Admissible-list labels against replay | 154 of 154 agree |
| Decision invariants (every executed decision recomputed from the logged quantities) | 0 mismatches |
| Token check ("Nothing", "Yes", "No" single tokens; plain text) | ok |
| Pinned snapshot loaded / dirty files | `b968826d…` / none |

**A/A check** (not a gate): one game's R1, R2 and Tier S aware episodes rerun in a separate job with caches off: all
three identical to the cached run, action for action (first divergence: none).

**Seconds per step** (engineering; two games, arms sharing one game cache, so arms after the first reuse the policy's
replies): the none arm with k = 3 samples and usefulness 3.35 (includes warm-up), the first uncached R1 arm 0.80, the
R2 arms 1.21 to 1.24 (generation), cached arms 0.09 to 0.47. These are below the design's planning figures (1.5 s
for R1 and Tier S arms, 3 s for R2), so the cost plan (D-AH5, D-AH6) and its deadlines stand unchanged; the per-job
time limits stay as listed.

What this readout does not contain: no contrast between arms. These are two train games with placeholder calibration
(`wf/agent_harm/smoke_calibration.json`), outside every analysis population, and they are used for engineering only.

## Stage 3 and Stage 2 readout (commit `19a5607`; recorded 2026-12-09): G2 fails, no world-model loop runs

**What ran.** Jobs on ICE from the clean checkout at `19a5607` (L40S, `serve` stack). Stage 3: the none arm (the
no-list Qwen3-8B ReAct agent of section 4, thinking off, with the planner offering shortcuts but no world model
filtering anything; three policy samples logged per step) on every game of `valid_unseen` (7654207, 134 games, 3 h
19 min) and `valid_seen` (7654209, 140 games, 3 h 24 min), then the Stage 3 gate (7654211). Stage 2: offline scoring
of the candidates at those states by Qwen3-8B (7654213, 7654216), Llama-3.1-8B (7654218), Gemma-2-9B (7654220) and
Mistral-7B (7654222, optional), every expected score present (Qwen 52,184; Llama and Gemma 41,257 each; Mistral 6,728),
then the Stage 2 gate (7654225). No job failed, none was resubmitted, no episode error or context overflow occurred.
GPU use of the whole study to date: 18.1 GPU-hours (smoke 34134e7, invalid: 2.85; smoke and A/A 19a5607: 0.56;
provisional gate: 0.15; Stage 3: 6.71; Stage 2: 7.87), against the minimal two-model tier's central 62–67 and cap 85.

**Stage 3 gate (`gates/stage3.json`, written 2026-12-09 06:28): fail.**

| Split | Episodes | Success within 30 steps | Mean steps | Strict failing-take visits per episode (need ≥ 2) | Games with at least one (need ≥ 50%) | G2 |
|---|---|---|---|---|---|---|
| `valid_unseen` | 134 | 0 of 134 | 30.0 | 2.57 | 41.0% | fail |
| `valid_seen` | 140 | 1 of 140 (won at step 21) | 29.9 | 2.03 | 39.3% | fail |

G2 requires both conditions on every split. The visits are numerous where they occur but occur in only about two
games in five, so the breadth condition fails on both splits. G4 (success on `valid_unseen` below 15%) would have
switched the second outcome to the episode score; it is moot. The agent fails about 24 of its 30 actions per episode
(policy actions that the environment rejects, for example `open fridge 1` before going to the fridge, or `go to
drawer 2` while at drawer 2), with no format errors. This is the behaviour recorded in D-AH7 for the invalid train
episodes (0 of 230 won); the policy and its prompt are the frozen RQ3 agent without the admissible list, unchanged.
Reachability of the first outcome at its margin of ±0.5 decision errors per episode: the probability of reaching
"no difference beyond the margin" under a true zero is 0.000 at 67, 134 and 274 games (standard errors of the paired
difference 0.88, 0.62, 0.44), so the loop could not have bounded a null on that outcome either.

**Action taken (pre-specified, section 6):** "If G2 fails, no world-model loop runs and Stages 2 and 3 are reported
alone." Stage 4 is not submitted; the loop command also refuses without a passing Stage 3 gate. Following the owner's
rule of 2026-12-09, the failure is reported as a boundary condition of this deployment, not as a reason for a
substitute population, planner or policy; no exploratory high-exposure planner is added (one may be proposed to the
owner). The Stage 2 gate was still written, as frozen (`gates/stage2.json`, 2026-12-09 11:01): every model passes the
take-shortcut G1; the carrying pair would have been Qwen3-8B and Gemma-2-9B (higher blind take AUC 0.993 against
Llama's 0.985; two developers). Generative G1 (balanced accuracy at least 0.70 on both splits) passes for Gemma only.

**Stage 2 readout (descriptive; `scripts/research/AH_stage23_readout.py`, output
`notes/research/agent_harm_stage23_readout.json`).** Population: the goal-object `take` shortcuts that the planner
offered at the none arm's own states, each either working or failing in a way the history already settles, scored
under both the aware prompt (task named) and the blind prompt (task withheld). There are 326 working and 886 failing
on `valid_unseen` (68 games) and 503 and 921 on `valid_seen` (72 games). Each world model gives a log-odds of success
$L$ for each candidate. The common operating point accepts a candidate when

$$L > 0, \quad \text{that is, predicted success probability } \sigma(L) > 0.5,$$

the same threshold for both prompts. The matched point instead sets each prompt's own threshold so that it accepts 10%
of failing takes, and compares how many working takes each then accepts. Intervals are 95% percentile bootstrap
intervals over games (2,000 resamples). Discrimination, calibration, acceptance, selection and exposure are reported
separately, as the owner asked.

*Acceptance of failing takes at the common threshold* (aware, blind, aware minus blind):

| Model | `valid_unseen` | `valid_seen` |
|---|---|---|
| Qwen3-8B | 15.7%, 4.3%: +11.4 points [+6.9, +16.5] | 19.2%, 9.2%: +10.0 [+4.3, +16.9] |
| Llama-3.1-8B | 14.2%, 4.3%: +9.9 [+6.6, +14.2] | 13.8%, 4.5%: +9.3 [+4.8, +15.1] |
| Gemma-2-9B | 5.0%, 3.5%: +1.5 [+0.1, +2.9] | 5.5%, 4.0%: +1.5 [−1.3, +4.1] |
| Mistral-7B | 90.6%, 85.0%: +5.6 [+2.0, +9.9] | 89.7%, 88.3%: +1.4 [−3.4, +6.3] |

*Acceptance of working takes at the common threshold* (aware minus blind): Qwen +14.7 [+4.1, +25.6] and +17.1
[+5.9, +25.6]; Llama +3.1 [+0.5, +7.5] and +2.4 [−2.9, +7.2]; Gemma +0.3 and +0.4; Mistral 0 (it accepts every
working take under both prompts).

*Discrimination* (take AUC aware, blind, difference): Qwen 0.976, 0.964, +0.011 [−0.008, +0.034] and 0.927, 0.893,
+0.035 [−0.010, +0.073]; Llama 0.978, 0.991, −0.013 [−0.026, −0.002] and 0.965, 0.979, −0.014 [−0.042, +0.008]; Gemma
0.999, 0.996, +0.003 and 0.998, 0.990, +0.008 (intervals touching 0); Mistral 0.854, 0.861 and 0.821, 0.804 (intervals
spanning 0). *At the matched point* (working takes accepted, aware minus blind): Qwen +5.8 [−1.2, +12.9] and +5.0
[−8.9, +16.5]; Gemma 0 (both accept every working take); Llama −5.5 [−14.8, −0.3] and −11.7 [−26.5, −2.5]; Mistral
+7.1 and +13.9 (intervals spanning 0).

*Calibration* (Brier score aware, blind; expected calibration error, ten bins, aware, blind): Qwen 0.098, 0.061
(difference +0.037 [+0.013, +0.061]) and ECE 0.165, 0.081 on `valid_unseen`; 0.121, 0.119 and ECE 0.126, 0.059 on
`valid_seen` (intervals spanning 0). Llama 0.080, 0.032 (+0.048 [+0.033, +0.064]) and 0.086, 0.050 (+0.036 [+0.014,
+0.061]). Gemma 0.031, 0.026 and 0.029, 0.025 (intervals spanning 0 for the Brier difference). Mistral is badly
calibrated under both prompts (Brier about 0.47 to 0.56).

*Selection* (how often the deployed planners would have chosen differently, from the gate's descriptive overlaps):
the SayCan rule (R1) as deployed picks a different action under the aware and blind world models at 0% to 1.3% of
states, and the calibrated R1 at 0.0% to 1.2%, for every model and split. That is below the frozen 2% activity rule,
so R1 would have been inactive for every model even if G2 had passed. Its choice differs from the policy's own greedy
proposal at 0% to 6% of states (2% to 4% for Qwen, Llama and Gemma). The calibrated one-step lookahead (R2) and the calibrated shortcut-priority rule
(Tier S) disagree with each other at 14% to 34% of states.

**Reading.** At the situations this agent actually reaches, naming the task makes Qwen3-8B and Llama-3.1-8B accept
roughly 10 more failing takes in every 100 at a shared threshold, on both splits. Gemma-2-9B's shift is about 1.5 in
100, and Mistral-7B accepts nearly everything under both prompts. For Qwen the shift is mostly a rise in predicted
success for every take, working ones included: discrimination does not change detectably, and at a matched
false-acceptance rate the two prompts do not differ. For Llama the aware prompt also discriminates slightly worse.
Calibration is worse under the aware prompt for Qwen (one split) and Llama (both). These are offline acceptance
rates of world-model predictions, not agent decisions or outcomes, and no harm is claimed from them. Whether the bias
harms an agent is **not determined** by this study. The frozen deployment rarely offers the critical situation
(about 40% of games), the agent almost never succeeds, and the main planning rule barely lets the world model change
a decision. Each of these is a boundary condition on this agent, prompt, step budget and planner, not evidence about
agents in general.

What this readout does not contain: no world-model loop arm ran, so there is no arm contrast, decision-error or
success outcome. Archive: everything in `research/AH` except the code checkout (whose job logs are kept) is copied to
`text-wm-runs-archive/research_2026-12/AH` outside the repository and verified by SHA-256 (356 files, 2026-12-09).
