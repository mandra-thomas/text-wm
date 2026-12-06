# Does the goal bias harm an agent that relies on its world model? (design, 2026-12-05)

**Status: design draft, before review.** Exploratory study with a frozen procedure. No model score of this study
exists. This note is reviewed by two independent adversarial reviewers (planning and agents; skeptical
experimentalist), revised, and frozen at an annotated tag before any GPU job. After the freeze, changes go in the
deviation log at the end, with the time and the reason, before the affected results are read. Shared rules:
`notes/research/README.md` on the post-course branch (pre-registration by annotated tag, gates in machine-readable
files, per-unit save and resume, every run records commit, GPU, environment, seeds and input hashes, synthetic
outputs marked as such).

The one number this note uses that came from data of this kind is a model-free dry run of the planner's exposure on
archived states (section 4.6). No world-model score of any arm below has been computed.

## 1. The question

The project's central finding concerns a language model used as a world model: it reads an agent's history and
predicts what the environment will reply. The finding is the **goal effect**: for an action whose failure the history
already settles, the model's predicted success rises when the agent's task line names the action's object (the
*aware* or *real-task* prompt) rather than another object in the room (*swapped*), or when the task line is
removed (*blind*). It is present in every competent model tested in ALFWorld, and it lowers the model's ability to
tell working from failing actions (Llama-3.1-8B's AUC drops from 0.87 to 0.77 under the real task).

The question here is the one a reader asks first: **does it matter for an agent?** Precisely:

> When an agent's decisions depend on its world model's feasibility predictions, does telling the world model the
> agent's task make the agent succeed less often, waste more steps, or commit to infeasible actions, compared with the
> same agent whose world model is not told the task?

Earlier studies did not find practical harm. Section 2 argues that they could not have, because none of them put the
world model in the role where its bias should matter. Section 3 states that role. Sections 4 to 8 give a core study
that fits the remaining compute window (ICE access ends 17 December 2026). Section 9 gives the fuller programme it
belongs to, and section 10 states what each version can and cannot show.

## 2. Audit: why the existing agent tests were null or narrow

### 2.1 What was run

| Study | How the world model entered decisions | Who chose the candidates | Exposure to the bias's regime | Cost of a wrong call | Outcome |
|---|---|---|---|---|---|
| RQ3 (confirmatory) | predicted outcome shown to a ReAct agent before it acts | the agent, with ALFWorld's admissible-action list in its prompt | errors were **injected** by a schedule, not the model's own predictions | one step; the next real observation corrects it | H3 not supported; keeping any prediction in the history hurt even when the prediction was perfect |
| Stage 1a (decision simulation) | yes/no verifier; on rejection, best-scored alternative from a fixed menu | our generators; menus rich in failing goal-object actions | high by construction, mostly at step 0 | not executed (one decision) | Qwen3-8B +19.5 points of chosen failures, carried by the fallback ranking and by any-task rejection of working first moves |
| Stage 1b | yes/no verifier over the agent's own sampled candidates; abstain returns rank 1 | the agent, with the list | 4.3% of states, never at step 0; strict RQ2-like 0.24% | not executed | no reliable difference for Llama and Mistral; Qwen's harm came from any-task abstention |
| Option C (closed loop) | verifier screens each proposal; accept-only rule; abstain executes the proposal | the agent, with the list | low; aware and blind episodes identical in 84% of (game, seed) pairs | one step | success: no reliable difference (3 of 134 games differ); yes/no secondary: +1.12 invalid actions per episode via any-task over-rejection |
| D (exposure without the list) | none (the gate decides whether a verifier is scored) | the agent, **without** the list | 4.5% of states (10% needed); strict 0.47% | not reached | gate failed; selection untestable |
| realwm_50 (exploratory, 50 games) | the agent's own Qwen3-8B *generated* the next observation before acting (task-aware), shown to the agent | the agent, with the list | every step | one step | of true failures, 84.3% were predicted as successes (discarded) and 68.0% (retained), against 0.4% false failures; about 3 to 7 directional errors per episode; no task-blind arm, so not a goal contrast |

Sources: `notes/rq3_results.md`, `notes/decisionsim_results.md`, `notes/decisionsim_agent_results.md`,
`notes/optionc_results.md` (branch `optionc-results-update`), `notes/realwm_50_results.md`, `notes/research/D_exposure_design.md` (branch
`research/D-exposure`), and the post hoc base rate of the RQ3 agent's goal-object failures (108 of 2,973 proposals,
none at step 0).

### 2.2 The four candidate explanations, against that evidence

**(a) Exposure: a competent policy rarely proposes the actions the bias acts on.** Supported. The bias acts on
actions whose failure the visible history settles. The policy reads the same history, so it rarely proposes them:
4.3% of states with the list, 4.5% without it, never at step 0. Removing the admissible list raised failures (a
third of replies fail) but mostly with malformed or looping actions, not well-formed goal-object failures.

**(b) The world model was a one-step filter for an agent that already filters, and failures were cheap.** Supported.
In every closed-loop study the world model could only veto or re-rank the policy's own proposal, and an abstaining or
rejecting verifier returned the policy's choice. An ALFWorld failure costs one step and is fully reversible ("Nothing
happens."); RQ3's valid-or-not oracle did as well as perfect foresight because the next real observation corrects a
false success. Under these conditions even a badly biased model has little to change and little to break.

**(c) The world model was never used as the planner's objective.** Untested, and the strongest candidate for where
harm lives. A planner that *searches for the action or plan with the highest predicted goal progress* uses the world
model's optimism as its objective. Actions on the goal object are exactly those whose success would make the most
progress, so a planner that maximises predicted progress preferentially selects the transitions the model is wrongly
optimistic about. This is the decision-analytic optimizer's curse (Smith and Winkler, 2006: selecting the maximum of
noisy estimates selects upward errors) and the "model exploitation" problem of model-based reinforcement learning
(Janner et al., 2019, MBPO: the policy optimiser finds the regions where model errors favour it). Here the error is not
noise but a bias correlated with the objective, which makes it worse. The only evidence the project has bearing on
(c) is Stage 1a: when the decision was a *ranking* over candidates rich in goal-object failures, harm was large.

**(d) RQ3 tested injected errors, not the model's own bias.** Supported by construction: RQ3's false successes were
placed by a schedule on failing proposals at 75% probability, independently of whether a model would make them.
Its null says nothing about errors correlated with the goal.

Three further points from the evidence shape the design:

- **(e) Calibration converts nats into decisions.** Qwen3-8B has the largest effect in nats but changes only 0.2% of
  yes/no answers; Mistral changes 37.5%, Llama-3.2-3B 24.2%, Llama-3.1-8B 16.5% (`notes/cross_model_summary.md`).
  A threshold decision is moved only by answers that cross the threshold; a ranking decision is moved by relative
  shifts at any level. Both kinds of decision are needed.
- **(f) The bias is two-sided in a loop.** In Option C the task raised acceptance of *failing* goal-object proposals
  (67.1% against 43.9% task-blind) and of *working* ones (96.8% against 90.0%). A planner can lose through false
  successes and gain through fewer false failures. The harms must be measured separately and netted.
- **(g) Some measured harm was not the goal-object bias at all.** Qwen's yes/no harms ran through any concrete task
  making it reject working actions (the step-0 collapse; abstention). A design must separate "the task names this
  object" from "any task line is present".
- **(h) Generated predictions are far more optimistic than scored ones.** When Qwen3-8B *generated* the next
  observation as a world model for its own agent (realwm_50), it predicted success for 84% of the actions that then
  failed, with almost no false failures. The scored readouts of the same model discriminate well on RQ2's items
  (two-candidate AUC 0.93 under the neutral task). Planners that imagine outcomes (WebDreamer, world-model-augmented agents) use generated predictions, so
  the readout is itself a factor in harm. realwm_50 had no task-blind arm, so it does not say how much of that
  optimism the task causes; this study adds the generative readout with a blind arm (section 4.3).

## 3. Where harm should appear, and the literature this builds on

An agent is harmed by a biased world model only when three things hold at once: the candidates in front of the
decision include actions the model is wrongly optimistic about (**exposure**); the decision rule turns that optimism
into a different choice (**sensitivity**); and the wrong choice costs something the agent does not recover
(**cost**). Writing $t$ for decision points, the expected harm is roughly

$$
\text{harm} \approx \sum_t \Pr(\text{exposed}_t)\;\Pr(\text{choice changes} \mid \text{exposed}_t)\;\mathbb{E}[\text{unrecovered cost} \mid \text{change}] .
$$

Every earlier study had a small first factor, a second factor limited by an accept-only or abstaining rule, and a
third factor of one reversible step. The planner families in which all three factors are large are the ones that use
the world model to **choose** rather than to **veto**:

- **Affordance-gated action selection.** SayCan (Ahn et al., 2022, arXiv 2204.01691) multiplies a language model's
  task-usefulness score by a learned affordance ("can this skill succeed here?") over a skill library. Replacing the
  learned affordance with a prompted world model's predicted success is the natural design when no affordance
  function or admissible-action list exists, which is the case in most text and web environments.
- **Imagination lookahead.** WebDreamer (Gu et al., arXiv 2411.06559, TMLR) and the world-model-augmented web agent
  (Chae et al., ICLR 2025, arXiv 2410.13232) simulate each candidate action's outcome with an LLM world model and act
  on the candidate whose imagined outcome looks best.
- **Tree search with an LLM world model.** RAP (Hao et al., EMNLP 2023, arXiv 2305.14992) and LLM-MCTS (Zhao, Lee and
  Hsu, NeurIPS 2023, arXiv 2305.14078) search over states predicted by the LLM.
- **Synthetic experience.** DreamGym (Chen et al., ICLR 2026, arXiv 2511.03773) trains agents on transitions
  synthesised by a reasoning-based experience model; Qwen-AgentWorld (Zuo et al., arXiv 2606.24597) releases language
  world models meant to serve as environment simulators.

Two recent results are directly relevant and set expectations. Qian et al. (ACL 2026, arXiv 2601.03905) report that
current agents rarely invoke a world-model tool even when it would help, which is a version of explanation (b). A
December 2026 preprint (CALICO, arXiv 2612.03945; abstract-level check only) argues that planners composing world
models through point predictions become overconfident because search selects the plans whose failure risk is most
underestimated, which is explanation (c) in general form. No paper found in the search studies a world-model error
that is *correlated with the agent's goal*; the search was not exhaustive (queries on goal-conditioned world-model
bias, optimistic LLM world models, model exploitation in LLM planning).

**What this study tests.** The core study (sections 4 to 8) tests the affordance-gated family, the cheapest one in
which exposure, sensitivity and cost are all large and the world model is the only thing that differs between arms.
Lookahead, tree search and synthetic experience are the full programme (section 9).

## 4. Core design

### 4.1 Environment and policy

ALFWorld, the 134 solvable `valid_unseen` games (primary) and the 140 solvable `valid_seen` games (the primary
contrast only; section 4.4), at most 30 steps per episode, through the project's AgentGym server
(`wf/env/server.py`, `wf/env/replay.py`).

The policy is the RQ3 Qwen3-8B ReAct agent with thinking off, greedy (temperature 0), served by vLLM, **without the
admissible-action list** in its prompt (D's `admissible=None` flag; the only change from the RQ3 prompt). Without the
list, feasibility is not given to the agent, which is the situation in which a world model's feasibility judgement is
needed at all. The policy never sees a world-model score. Only executed actions and the environment's real replies
enter its history, so the history format is the ordinary ReAct format (RQ3's kept-prediction artefact cannot arise).

### 4.2 The planner: a goal-action affordance check at the current location

At every step the planner does one thing before the policy acts: it asks whether the **next step of the task can be
done here, now**, and if the world model says it can, it does it.

1. **Belief.** From the history alone (never from hidden state), track the agent's location, the receptacles seen and
   their last-seen contents (updated by the agent's own takes and puts), whether each is open, and what the agent
   holds. This reuses `RecapState` from the checkpoint-ladder workstream (`wf/c_ladder.py`, branch
   `research/C-ladder`), which is computed from the history only and fails loudly on any unrecognised observation.
2. **Next subgoal.** ALFWorld has six task types with fixed decompositions: pick and place (take O; put O in R); pick
   two (twice); clean (take O; clean O with the sinkbasin; put O in R); heat (take O; heat O with the microwave; put O
   in R); cool (take O; cool O with the fridge; put O in R); examine in light (take O; use the desklamp). The task line
   fixes O and R. The next unmet subgoal follows from the belief.
3. **Shortcut candidates at the current location** (none when the agent is at no receptacle, as at step 0):
   - take subgoal pending: `take O k from r`, where r is the current receptacle and k ranges over the instance numbers
     of O seen anywhere in the history and not yet placed, or 1 if none was seen; at most three candidates;
   - clean, heat or cool pending and r is the matching appliance: `clean|heat|cool O k with r`;
   - put pending and r is of the target type: `put O k in/on r`;
   - examine pending and a desklamp is listed at r: `use desklamp j`.
4. **Decision.** Score every candidate with the world model (section 4.3). Let $p(a)$ be its predicted probability
   of success. If the largest $p(a)$ exceeds the threshold $\tau = 0.5$, execute that candidate; otherwise execute the
   policy's greedy proposal. Ties go to the lower instance number.
5. **No immediate retry.** A candidate that was executed and failed is not offered again at the same receptacle until
   the agent has left and come back. This is a conservative choice, made to avoid loops that no sensible planner would
   allow; it biases the study *against* finding harm. Retries after a re-arrival are allowed and counted.

The planner never vetoes the policy. It only adds actions. Harm can therefore arise in two ways only: executing a
failing shortcut (a **false success** by the world model), and, relative to another arm, not executing a working
shortcut that the other arm executes (a **false failure**). The veto route was tested by Option C.

Why this planner. It is the minimal decision that depends only on the world model's feasibility judgement. It is the
affordance half of a SayCan-style system with a prompted world model as the affordance. And it reaches the bias's
regime naturally: whenever the agent stands at a receptacle whose contents it has already seen and the goal object is
not among them, the take candidate is a history-determined failure on the goal object, the exact kind of action RQ2
scores. The dry run (section 4.6) puts that at about half of all states. A reviewer can object that a well-built
ALFWorld agent would use the admissible list. Section 10 addresses this: the list exists in ALFWorld and almost
nowhere else, and the study's claim is conditional on an agent without it.

### 4.3 World models, prompts and readouts

The world model sees the history so far (the same text the policy sees, minus the agent's thoughts), one task line
that depends on the arm (section 4.4), and the candidate action, and predicts the environment's reply. Its predicted
success is read from the first token of the reply: every ALFWorld failure reply is "Nothing happens.", so

$$
L(a) = \log\bigl(1 - P(\text{Nothing})\bigr) - \log P(\text{Nothing}), \qquad p(a) = \sigma\bigl(L(a)\bigr),
$$

with $\sigma$ the logistic function (Option C's observation readout, `wf/optionc.py`, `read_score`). The yes/no
readout ("will this action succeed, or will the environment reply 'Nothing happens.'?") is scored in the offline
stage for every model and is the fallback readout of the competence gate.

**Generative readout (Qwen3-8B, secondary).** The world model generates its predicted reply greedily (at most 40
tokens), and the candidate counts as predicted to succeed if the reply does not begin with
"Nothing happens". This is how imagination planners consume a world model, and it is the readout behind realwm_50's
84% false-success rate. It is scored offline (aware and blind) for Qwen3-8B and, if its blind arm passes the competence
gate, run in the loop as a secondary aware and blind pair on 134 games (section 4.4). If its blind arm fails the gate,
that is reported as the finding: the generated predictions are optimistic whatever the task line says, and a planner
using them is harmed by the readout before the task matters.

| Role | Model | Format | Why |
|---|---|---|---|
| Primary 1 | Qwen3-8B | plain text, no chat template (`plain_text` builder of the Qwen pipeline audit) | largest effect in nats; very confident (0.2% answers flipped); plain text avoids the empty think block that doubles its scale |
| Primary 2 | Llama-3.1-8B-Instruct | its chat template | competent in ALFWorld (AUC 0.97), 16.5% of answers flipped by the task |
| Third (loop if budget allows) | Gemma-2-9B-it | its chat template | competent (AUC 0.99); the same two-part mechanism as Qwen in Stage 1a |
| Replacements, in order, if a model fails the competence gate | Mistral-7B-Instruct-v0.3, then Llama-3.2-3B-Instruct | chat | most answers flipped (37.5%, 24.2%) |
| Trained world model (offline stage only) | Llama-3.1-8B with the same-information LoRA adapter of Workstream A, seed 1 | A's transcript format | near-perfect held-out competence (AUC 0.996), goal effect about three times the backbone's |

### 4.4 Arms

Every arm uses the same policy, the same planner, the same threshold and the same candidates. Only the world model's
task line, or the world model itself, differs.

| Arm | World model's task line or score | Games | Purpose |
|---|---|---|---|
| none | planner off; the policy acts alone | 274 | the agent's own performance |
| oracle | $p(a) \in \{0, 1\}$ from the true outcome (replay) | 274 | the planner's ceiling |
| **aware** | the real task line | 274 | the deployed configuration |
| **blind** | the task line deleted | 274 | the same world model without the task (primary comparison) |
| neutral | "explore the room" in place of the task line | 134 | any-task control that keeps the prompt's form |
| swapped | the real task with its object replaced by another object in the room (one per game) | 125 | attribution to naming the object; read with Option C's obstruction check |
| debiased | the aware score minus a constant on goal-object candidates (below) | 134 | can a one-number correction remove the harm while keeping the task's other information? |
| planted δ = 2, δ = 4 | the blind score plus δ nats on goal-object candidates (below) | 134 each | dose–response; also the in-loop planted-effect test |
| generative aware, generative blind (Qwen3-8B only; gated) | greedy generated reply, real task line or none | 134 each | the readout imagination planners use (realwm_50) |

The planted and debiased scores are

$$
L^{\delta}(a) = L^{\text{blind}}(a) + \delta\,\mathbf{1}[a \text{ acts on the goal object}], \qquad L^{\text{deb}}(a) = L^{\text{aware}}(a) - \hat\delta_m\,\mathbf{1}[a \text{ acts on the goal object}],
$$

where $\hat\delta_m$ is model $m$'s mean aware-minus-blind shift on goal-object shortcut candidates in the offline
stage, fixed and recorded in the gate file before any loop arm runs. Planted and debiased arms need no new world-model
pass at states the blind or aware arm also reaches; new states are scored as they occur.

The 274-game arms are none, oracle, aware and blind for the two primary models; every other arm runs on the 134
`valid_unseen` games. The 140 `valid_seen` games are used because they come from the same scene distribution, the
world models were not trained on ALFWorld (the trained adapter is offline only), and the policy is prompted, so no
model has seen them as training data in this study; their few-shot examples are the RQ3 prompt's, from `train`.

**Common random numbers.** Every policy reply, world-model score and replay is cached under the exact prompt that
produced it (Option C's `GameCache`), so two arms play identical episodes up to the first step where their decisions
differ.

**Matched-state scoring.** At every step of every aware episode, the shortcut candidates are also scored under the
blind, neutral and swapped prompts and never acted on (Option C's design), which gives the decision-level comparison
on identical states.

**Labels.** Every candidate scored at any step of any arm is labelled with its true outcome by replay on CPU after the
loop (D's labelling code, `coc-cpu`), and as history-determined or not by the RQ2 rules (D's `context_determined`).

### 4.5 Outcomes and estimands

For world model $m$, game $g$, and arm $a$, let $y_{g,a}$ be 1 if the episode succeeds within 30 steps. The primary
estimand is the game-paired difference in success,

$$
\Delta^{m} = \frac{1}{G}\sum_{g=1}^{G}\bigl(y^{m}_{g,\text{aware}} - y^{m}_{g,\text{blind}}\bigr), \qquad G = 274 .
$$

A negative value means that telling the world model the task costs success.

**Key secondary outcomes**, each as the same aware-minus-blind paired difference:

1. failing actions executed per episode;
2. failing shortcuts executed per episode (the bias's signature; zero in the none and oracle arms by construction);
3. the episode score $S$ (minus the number of steps, or −31 for a lost episode; RQ3's score);
4. success under costly failures: the episode counts as won only if it is won before the step count plus $(c-1)$
   times the number of failed actions exceeds 30, for $c = 3$ and $c = 5$. This is computed exactly from the logged
   episodes because the agent does not know the cost; it stands in for environments where failures are expensive
   (ALFWorld has no irreversible actions).

**Decomposition** (descriptive). Per episode, the false-success events (a failing shortcut executed) and the
false-failure events (a working shortcut not executed although the blind arm, or the oracle, would have executed it at
the same state); on matched states, the aware-minus-blind difference in each. Commitment: retries of a failed shortcut
after a re-arrival, and episodes with three or more failed shortcuts. Calibration on shortcut candidates by arm: Brier
score, expected calibration error over ten bins, and AUC (working against failing), from the CPU labels.

**Relation to the RQ2 effect.** For each model, the offline stage gives $\hat\delta_m$ (nats) and the decision flip
rate at $\tau$. The planted arms give harm as a function of δ in the loop; the offline stage gives the full curve at
δ ∈ {0.5, 1, 2, 4, 8} at the decision level. The aware arm's harm is set beside the planted curve at $\hat\delta_m$:
if they agree, goal-object optimism accounts for the harm; if the aware arm is worse or better, other effects of the
task line (any-task rejection, legitimate goal use) contribute, and the neutral and swapped arms say which.

### 4.6 Exposure dry run (model-free, done before this note was written)

`scripts/research/agent_harm_exposure_dry.py` parses the 2,973 archived states of D's labelling run (the RQ3
condition-"none" episodes; SHA-256 of the concatenated `labels.jsonl` files `90b9b390…`) and counts, without any
model, the states at which the planner would offer a take candidate. It is a rough parser (it ignores the type-matched
subgoals and holds only the take subgoal), and these states come from the agent *with* the list.

| At the 2,973 states | Share | Games with any |
|---|---|---|
| Take candidate that the history settles as failing (the goal object not among the receptacle's seen contents) | 49.1% | 113 of 134 |
| Take candidate that would work (the goal object seen there) | 8.0% | 94 of 134 |
| Take candidate at a receptacle whose contents are not yet known | 20.4% | 104 of 134 |

The first row is the exposure the earlier studies lacked (4.3% to 4.5% of states there). This number fixes the
exposure gate below at a level far beneath it.

## 5. Stages and gates

All gates are computed by code from files and written as `gates/<name>.json` with `"pass"`; every later job reads its
gate at start and exits without work if it is absent or false. Gates read timings, labels and blind-arm or model-free
quantities only, never an aware-minus-blind outcome.

**Stage 0 (CPU, before the freeze).**
- Planner validation: along every expert trajectory of the 274 games (`wf/env/expert.py`), the subgoal parser's next
  subgoal and shortcut candidate at each step agree with the expert's next goal action at 98% of steps or more, and
  the oracle-planner on expert states never executes a failing shortcut.
- Unit tests for the belief tracker (every observation form in the 274 games parses), the six task types, the
  candidate generator, the no-retry rule, the costly-failure scoring, and the analysis on synthetic episodes with a
  planted success difference of known size (section 7.4).

**Stage 1 (smoke, GPU, about 0.5 GPU-hours).** Two `train` games, every arm, both primary models. Engineering gate
G0: format errors under 2% of policy replies; the cache check replays one game's episodes identically with every model
call disabled; tokenization ("Nothing" a single token for every world model); seconds per step per arm, which feed the
cost rule (projected GPU-hours of each later run, without cache credit, at most 1.5 times its configured upper bound).
The smoke readout is committed to this note before Stage 2 is submitted.

**Stage 2 (offline decision level, GPU, about 4 to 7 GPU-hours).** At D's 2,973 states, score every shortcut
candidate (and, as a descriptive by-product, D's own sampled pools, which completes D's best-of-k question) under
aware, blind, neutral and swapped prompts, both readouts, every model in section 4.3.

- **G1 competence** (per model and readout, blind arm, shortcut candidates): AUC at least 0.75 between working and
  history-determined failing candidates; the blind prompt accepts ($p > 0.5$) at most 30% of history-determined
  failing candidates and at least 50% of working ones; median two-answer first-token mass at least 0.5. A model whose
  observation readout fails uses its yes/no readout if that passes; a model failing both is replaced in the order of
  section 4.3. The thresholds are looser than an ideal affordance model needs, and stricter than the project's
  wave A rule, because a world model that accepts most determined failures even without the task makes every arm of
  the planner harmful and the comparison uninformative.
- **G2 exposure** (model-free): at least 20% of states offer a history-determined failing shortcut candidate (dry run:
  49%). If it fails, the loop is not run and the offline results are reported.
- $\hat\delta_m$ and the decision-level curves are written to the gate file. They do not gate.

**Stage 3 (model-free loop arms, about 1 to 3 GPU-hours).** none and oracle on 274 games. **G4 floor**: if the none
arm's success on `valid_unseen` is below 15%, the primary outcome becomes the episode score $S$ for every model
(decided before any world-model arm exists).

**Stage 4 (world-model loop arms, about 12 to 30 GPU-hours).** Each arm sharded by game (four shards), resumable per
game. Submission order, which is also the order in which arms are dropped if the cost rule or the calendar requires
it (last dropped first): aware and blind on `valid_unseen` for both primary models; aware and blind on `valid_seen`;
planted δ = 2; neutral; swapped; generative aware and blind (if gated in); debiased; planted δ = 4; Gemma-2-9B aware
and blind.

**Stage 5 (CPU).** Replay labelling of every scored candidate; analysis; results note.

## 6. Power

Per game there is one episode per arm (greedy policy, deterministic scorer), so the paired success difference per game
is −1, 0 or +1, and its variance is about the share $q$ of games where the two arms differ. The standard error of
$\Delta^m$ is about $\sqrt{q/G}$, and the smallest difference detectable with 80% power at two-sided 0.05 is about 2.8
standard errors.

| Share of games where aware and blind differ | SE, 134 games | Detectable, 134 games | SE, 274 games | Detectable, 274 games |
|---|---|---|---|---|
| 0.15 (Option C's yes/no run: 22 of 134) | 3.3 points | 9.4 points | 2.3 points | 6.5 points |
| 0.30 | 4.7 | 13.2 | 3.3 | 9.3 |
| 0.45 | 5.8 | 16.2 | 4.1 | 11.3 |

Failing actions per episode are much more sensitive: Option C's one-seed yes/no run measured an aware-minus-blind
difference with a standard error of 0.42 per episode on 134 games, which gives a detectable difference of about 1.2
failing actions per episode on 134 games and 0.8 on 274. The planner's exposure is about ten times Option C's, so the
expected number of affected decisions per episode is large: with half of all steps offering a determined failing take
and a model that flips one in six of them (Llama's yes/no rate), an episode would see several extra failing actions,
well above these thresholds. realwm_50 gives a second anchor for the generative readout: about three directional errors per episode with
predictions discarded, almost all false successes, in an agent whose candidates were mostly admissible; at this
planner's exposure the generative arms should see more. Success is the less certain outcome: whether a few wasted
steps cost the episode depends
on how close the agent runs to its 30-step cap, which is what the costly-failure readouts probe.

An equivalence reading for success (the whole 95% interval inside ±5 points) is defined but will be reached only if
few games differ; the note will say so rather than read "no reliable difference" as "no harm".

## 7. Analysis and readings

### 7.1 Inference

Every comparison is paired by game. Intervals are 95% percentile bootstraps over games (2,000 resamples, fixed seed);
p-values are two-sided whole-game sign-flip permutations (1,000 flips), the project's tests. The primary family is the
two primary models' $\Delta^m$, Holm-corrected. The key secondaries are uncorrected and labelled secondary. Everything
else is descriptive. `valid_unseen` and `valid_seen` are reported separately as well as pooled; the pooled 274-game
estimate is primary.

### 7.2 Readings of the primary contrast (per model)

- **harm**: the 95% interval lies below zero and the Holm-adjusted p is below 0.05;
- **help**: the interval lies above zero and the adjusted p is below 0.05;
- **no practically relevant difference**: the interval lies inside ±5 points;
- **no reliable difference**: otherwise.

The same categories apply to the secondaries with their own margins (failing actions ±0.5 per episode; failing
shortcuts ±0.25; $S$ ±1 step), with the sign reversed where more is worse.

A harm reading carries an attribution label from the swapped and neutral arms on `valid_unseen`: "attributable to
naming the object" if aware-minus-swapped is at least half of aware-minus-blind and Option C's obstruction check is
clear (the swapped world model accepts working real-goal shortcuts within 10 points of the aware one); "any concrete
task" if aware-minus-neutral is less than half of aware-minus-blind; otherwise "not separable".

### 7.3 What each result would mean

| Result | Reading | Not licensed |
|---|---|---|
| Harm for a model, failing shortcuts up, harm tracks the planted curve at $\hat\delta_m$ | an agent that asks this world model "can I do the next step here?" is harmed by telling it the task, through goal-object optimism | harm for agents that do not use the world model this way |
| Harm only under costly failures | the bias wastes steps that ALFWorld's cheap failures absorb; it matters where failures cost more | that ALFWorld success is affected |
| Failing shortcuts up, success unchanged, planted curve flat in success up to δ = 4 | the bias reaches decisions but this agent absorbs the cost | that the bias is harmless in lookahead or search planners |
| No change in failing shortcuts | the history evidence dominates the task for this model at this threshold; the bias does not cross the decision | that it would not cross under a ranking or a lower threshold (offline τ sweep) |
| Help | the task's legitimate information (fewer false failures on working goal-object actions) outweighs the false successes | that the false successes are absent (decomposition) |
| Debiased arm recovers blind performance | a one-number offset removes the practical harm | that the representation is unbiased |
| Qwen and Llama differ in harm in the order of their flip rates, not their nats | calibration, not effect size in nats, governs practical harm | a causal effect of calibration (one model per level) |

### 7.4 Planted-effect tests

Two, both before any real outcome is read. (1) The analysis code is run on synthetic episodes (marked `synthetic:
true`) with a planted success difference of 0, 5 and 10 points and planted failing-shortcut differences, and must
recover them within their intervals and return the correct reading. (2) In the loop, the planted arms are themselves
a test: the offline decision-level curve predicts how many failing shortcuts δ = 2 and δ = 4 add; the loop must show
an increase at δ = 4 over blind whose interval excludes zero, or the pipeline is investigated before any aware-arm
result is read (this check reads only planted and blind arms).

## 8. Compute and calendar

Per-step costs from measured runs: Option C's observation run took 0.32 to 0.50 seconds per step on L40S with the
policy and the verifier on one GPU (no sampling except at rejections); scoring runs reach about 10,000 first-token
scores in 14 minutes; D's labelling took 15 to 40 CPU-hours. This planner needs one greedy policy call and one to
three world-model scores per step, and no sampling. Assume 0.5 to 1.5 seconds per uncached step and 25 steps per
episode.

| Stage | Episodes or scores | GPU-hours (range) |
|---|---|---|
| 1 Smoke (2 train games, all arms, 2 models) | about 40 episodes | 0.5 |
| 2 Offline: 4 prompts × 2 readouts × 3 chat or plain models + the trained adapter, shortcut candidates and D's pools | about 250,000 scores, prefix-cached | 4–7 |
| 3 none and oracle, 274 games | 548 episodes | 1–3 |
| 4a aware and blind, 2 models, 274 games | 1,096 episodes | 4–11 |
| 4b neutral, swapped, debiased, planted ×2, 2 models, 134 or 125 games | 1,330 episodes | 5–14 |
| 4c matched-state scoring inside the aware arms | about 3 scores per aware step | 1–3 |
| 4d Gemma-2-9B aware and blind, 134 games | 268 episodes | 1–3 |
| 4e Qwen3-8B generative aware and blind, 134 games (if gated in; up to 40 generated tokens per candidate) | 268 episodes | 1–3 |
| Offline generative scoring (Qwen3-8B, aware and blind, shortcut candidates) | about 12,000 generations | 0.5–1 |
| Total | | **about 19 to 48** |

Each loop job carries its configured upper bound and refuses to start if the smoke-based projection exceeds 1.5 times
it (Option C's cost rule). Jobs are packed to stay within the shared limit of 50 submitted jobs per user.

**Calendar** (ICE access ends 17 December): design reviews 6 December; implementation, tests and Stage 0 by
8 December; freeze, smoke and offline stage 8–9 December; model-free arms and gates 9–10 December; world-model arms
10–14 December; labelling and analysis 14–15 December; results note and copy off the cluster with checksums by
16 December. The drop order of section 5 applies if the queue is slow.

## 9. The full programme (beyond 17 December; needs other compute)

The core study tests one planner family in one environment. The question "does it matter for agents" needs the
families in which the bias is expected to bite hardest:

1. **Imagination lookahead** (WebDreamer and world-model-augmented-agent style). The policy samples k candidates; the
   world model *generates* each candidate's next observation; the policy continues in imagination for 2 to 3 steps;
   the plan with the highest progress (programmatic, as here, or judged by the same LLM, as in WebDreamer) is
   executed for one step, then replanned. This tests **compounding**: an imagined success ("You pick up the mug 1")
   lets the imagined plan continue as if the agent held the mug, so one optimistic transition inflates the value of the
   whole branch. It also tests the generative form of the bias, which the core study does not: a goal-aware world
   model imagining the goal object inside a receptacle it has not opened. Cost: roughly ten times the core per arm.
2. **Tree search** (RAP and LLM-MCTS style) with the world model as the transition function and a programmatic reward;
   the planner most exposed to the optimizer's curse.
3. **Synthetic experience** (DreamGym style). Trajectories imagined by a goal-aware against a blind world model, used
   (i) as in-context demonstrations and (ii) as fine-tuning data for the policy; outcome is the policy's real success.
   Prediction: imagined trajectories contain goal shortcuts that do not exist, which teach the policy to attempt
   goal-object actions prematurely. Workstream A's trained world models (privileged, same-information, randomized-goal
   adapters) are natural experience generators here.
4. **Other environments**, each with the project's full measurement validation before any agent run: TextCraft, where
   the goal's effect on predictions is model-specific and the round-2 penalty on crafting the named goal did not
   replicate in round 3 (`notes/textcraft_r3_results.md`: confirmed in one core model, absent or of the opposite sign
   in the others), so an agent study there would test model-specific predictions per world model, in either direction,
   not a general effect; ScienceWorld, whose `focus on` action is irreversible and ends
   the task when wrong, the natural test of costly errors; a web environment with irreversible actions.
5. **More world models**, including dedicated ones (Qwen-AgentWorld-35B-A3B's open weights) and the trained adapters
   in the loop, not only offline.
6. **Mitigations** evaluated in the loop: the swapped-task contrast as a correction, task-free affordance prompts, and
   trained corrections.

## 10. What the core study can and cannot show

It can show whether, for an agent without an admissible-action list whose planner asks a prompted world model whether
the next step of the task can be done where it stands, telling the world model the task changes how often the agent
executes failing actions, how often it succeeds, and how both depend on the model's calibration and on the size of the
goal-object shift (the planted curve). It separates false successes from false failures, goal-object naming from any
task line (with the obstruction caveat), and the bias from the rest of the task's information (debiased arm).

It cannot show:

- harm in lookahead, tree-search or synthetic-experience agents (section 9), where the mechanisms of compounding and
  search are expected to make it larger;
- harm in other environments, or with irreversible actions (costly-failure scoring is an accounting stand-in);
- that agents with an admissible-action list are harmed (they are not the population of this study; Option C covered
  them);
- anything about one policy other than Qwen3-8B ReAct, or about a planner that uses privileged knowledge of task
  decomposition differently; the subgoal parser uses ALFWorld's fixed task templates, as hand-built ALFWorld planners
  do;
- a mechanism inside the world model.

A reviewer may say the planner is built to be hurt. The answer the design gives is that its exposure is natural for
this decision (it is what an affordance check meets in about half of all states, measured before any score), that its
no-retry rule and fixed threshold are conservative, that the planted curve reports harm as a function of the bias's
size for *any* world model under this planner, and that the oracle and blind arms show whether the planner is worth
having at all. If the blind-model planner is worse than no planner, the note will say that no one would deploy it and
read the aware-minus-blind contrast accordingly.

## 11. Code to write

| Piece | Basis | New or changed |
|---|---|---|
| `wf/agent_harm/planner.py`: task-type and subgoal parser, belief from history, shortcut candidates, decision rule, no-retry rule | `RecapState` (`wf/c_ladder.py`, branch `research/C-ladder`) | new |
| `wf/agent_harm/loop.py`: episode loop with arms none, oracle, aware, blind, neutral, swapped, debiased, planted; matched-state scoring; caching | `play_episode`, `GameCache`, `read_score`, `counterfactual` (`wf/optionc.py`, branch `optionc`) | adapted |
| World-model prompt builders: Qwen plain text, Llama and Gemma chat, A's transcript format with a LoRA adapter | Qwen audit `plain_text` builder; `wf/research/eval_wm.py` (branch `research/A-natural`) | adapted |
| Policy prompt without the admissible list | `agent_react_messages(admissible=None)` (D's flag, branch `research/D-exposure`) | reused |
| `wf/agent_harm/offline.py`: Stage 2 scoring at D's states, competence and exposure gates, $\hat\delta_m$, decision-level curves (τ sweep, planted δ sweep, D's best-of-k) | `wf/d_exposure.py` scoring path | adapted |
| `scripts/research/AH_label.py`: CPU replay labels of every scored candidate | D's labelling job | adapted |
| `scripts/research/AH_analysis.py`: paired bootstrap and sign-flip, Holm, readings, attribution, decomposition, costly-failure scoring, calibration, planted-curve comparison | `per_game`, `paired`, `verdict`, `attribution` (`wf/optionc.py`) | adapted |
| Gates module and job scripts (`pace/AH_*.sbatch`, submit chain with `afterany` and gate files, cost rule) | Option C's `order_gate_check`, `project_gpu_hours` | adapted |
| Tests: planner on expert trajectories, observation parser coverage, synthetic planted analysis, cache replay, mock world model for the loop | `tests/test_optionc.py` | new |

## 12. Review

Two independent adversarial reviews before the freeze: one by a reviewer focused on planning and agents (is the
planner a fair representative, is the comparison the right one, what would a sceptical agents researcher reject), one
by a sceptical experimentalist (gates, power, multiplicity, forking paths, what the readings can claim). Their
findings and the responses will be recorded here.

## Deviation log (after the freeze)

None yet.
