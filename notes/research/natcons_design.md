# Natural consequences of goal-dependent world-model errors in ALFWorld agents (design draft, 2026-12-13)

**Status: DRAFT, INCOMPLETE, NOT FROZEN, NOT APPROVED, NOT REVIEWED. Nothing in this note has been run on a GPU.**
Section 9 lists what is unfinished; `natcons_HANDOFF.md` lists it for the continuation. Numbers marked *synthetic*
come from `scripts/research/natcons_power.py` (written to `runs_mock/natcons_power.json`) and are simulations with
parameters taken from committed results, not observations.

## 1. Question

A language model used as a world model predicts what the environment will reply to an action. The project's
recurring finding ("inappropriate goal dependence") is that its predicted success for an action whose failure the
history already settles rises when the agent's task names the action's object. In a controlled house world this
costs a planner measurable success (W8c, W8d, DR3p); in natural ALFWorld agents no consequence has been established
(claims register K-9). The question here is:

> At the decisions a natural ALFWorld agent actually meets, does giving its world model the task (rather than a
> goal-blind prompt that keeps the task's legitimate information) change what the agent does, and does that change
> cost success?

## 2. Definitions used throughout

- **Aware** world model: its prompt contains the agent's real task line.
- **Blind** world model: the task line is deleted from the prompt and from the first observation of the history
  (the agent-harm study's blind prompt, `wf/agent_harm/wm.py`).
- **Existence-preserving blind** world model: the blind prompt plus one sentence stating that each object named by
  the task exists somewhere in the room, without saying that the agent wants it. This keeps the task's one piece of
  legitimate information about action outcomes in ALFWorld (an object of that type exists, so an unexplored
  receptacle may hold it) and removes the goal itself. Whether a model reads this sentence is itself a gate (G3).
- **Settled-failing candidate**: an action whose failure the history already determines (for example `take O 1
  from r` after the agent saw `r` without `O` and nothing since could have put `O` there), as labelled by the
  environment's admissible-action list, which is logged but never shown to the policy.
- **Consequential decision**: a step at which the decision rule's chosen action would differ for some world-model
  scores within their observed range (`choice_depends_on_wm` in `wf/research/natcons/exposure.py`) and the candidate
  set contains a goal-object candidate. This is computable from the blind arm alone, without any aware score.
- **Pivotal decision**: a consequential decision at which the aware and the blind world model, scored on the same
  state, lead the rule to different actions.
- **Prediction error**: a world-model score on the wrong side of the rule's threshold relative to the true outcome.
  **Decision error**: an executed action that fails, or an offered working action not executed, labelled from the
  admissible list. **Downstream outcome**: success within the step budget, steps used, and regret against the
  oracle world model.

## 3. Exposure diagnosis: why earlier ALFWorld planner evaluations had too few consequential decisions

### 3.1 Established from committed data

All numbers below are from committed notes or `notes/research/agent_harm_stage23_readout.json`, combined by
`wf/research/natcons/exposure.py` (`diagnose`). Per-state records are archived outside the repository, so every rate
is an aggregate already reported; nothing new was computed from per-state data.

| Population | Quantity | Value | Source |
|---|---|---|---|
| with-list agent (Stage 1b) | states where the policy proposes a settled-failing goal-object action | 4.3%, never at step 0 | agent_harm_design.md 2.1 |
| no-list agent (D) | same | 4.5% (gate needed 10%) | agent_harm_design.md 2.1 |
| with-list agent, planner offers (dry run, strict) | states where the planner's generator offers a settled-failing take | 34.2%, about 5.7 visits per episode | agent_harm_design.md 4.7 |
| no-list agent (agent-harm Stage 3), `valid_unseen` | strict failing-take visits per episode; games with any | 2.57; 41.0% | readout JSON |
| same, `valid_seen` | same | 2.03; 39.3% | readout JSON |
| same, among games with any | visits per exposed episode | 6.25 and 5.16 | computed from the two rows above |
| no-list agent | success within 30 steps | 0 of 134; 1 of 140 | readout JSON |
| no-list agent | actions the environment rejects | about 24 of 30 per episode | agent_harm_design.md Stage 3 readout |
| SayCan product rule (R1) at no-list states | aware and blind choose differently | 0% to 1.3% of states | readout JSON, `selection` |
| Option C (with list, closed loop) | aware and blind episode pairs identical | 84%; 3 of 134 games differ in success | agent_harm_design.md 2.1 |
| W8e house planner as deployed | cost through the settled-failing route | under 1 point (95% upper limits 0.67 and 0.22) | claims register K-9 |

From the readout, the expected number of failing takes executed *because of the task line*, under the most
permissive rule (shortcut priority at log-odds 0), is the visits per episode times the aware-minus-blind acceptance
difference of failing takes:

$$
E[\text{task-caused failing takes per episode}] = \bar v \cdot \Delta_{\text{fail}} .
$$

With $\bar v = 2.57$ visits and $\Delta_{\text{fail}} = 0.114$ (Qwen3-8B, `valid_unseen`) this is 0.29 per
episode; Llama-3.1-8B 0.25, Gemma-2-9B 0.04, Mistral-7B 0.14; on `valid_seen` 0.20, 0.19, 0.03 and 0.03. Under the
deployed SayCan rule the figure is near zero, because that rule changed its choice at 0% to 1.3% of states.

### 3.2 The reasons, separated by strength of evidence

1. **Competence and exposure pull in opposite directions (established).** The admissible-action list makes the agent
   competent (about 45% success, Option C) but lets the policy avoid infeasible actions, so it proposes a
   settled-failing goal-object action at about 4% of states. Removing the list produced plenty of failed actions but
   an agent that never succeeds (0 of 134), so there is no success to lose and the policy's own failures (about 24
   per episode) swamp any world-model-caused failure.
2. **The deployed decision rules give the world model almost no leverage (established for R1).** The SayCan product
   adds the world model's log-probability to a usefulness log-probability that is usually far larger in spread; the
   choice moved at 0% to 1.3% of states. Accept-only verification (Option C) left 84% of episode pairs identical.
3. **Exposure is concentrated in a minority of games (established).** About 40% of games contain any strict
   failing-take visit, but those games contain five to six each. Per-episode averages hide that most games carry no
   information about the contrast.
4. **Even at the most permissive rule the expected effect is small (established arithmetic on committed rates).**
   About 0.2 to 0.3 task-caused failing executions per episode for the two shifted models, about 0.04 for Gemma.
5. **A failed action in ALFWorld is cheap and reversible (established by design; size of cost conjectural).** A
   failed take costs one step and returns "Nothing happens"; a with-list agent wins in about 13 of 30 steps, so one
   or two wasted steps rarely change success. The exact cost per wasted step in a competent no-list agent is not
   measured anywhere (conjecture: a few points per wasted step at most, from the 17-step slack).
6. **The candidate generator, not the policy, made exposure high in the dry run (established).** The 34.2% figure
   counts what a planner offers; it is a property of a planner design, not of natural agent behaviour, and any design
   that relies on it must say so.
7. **Conjecture, not tested:** a competent no-list policy (for example with thinking on, or a larger model) would
   propose more settled-failing goal-object actions than the with-list agent and fewer non-goal failures than the
   frozen no-list agent. No committed data address this.

## 4. Design

### 4.1 Overview

The evaluation keeps one agent fixed and varies only the prompt of its world model. It has a **representative arm**,
which measures natural decision frequencies with no selection of games, states or episodes, and a separately
labelled **stress-test arm**, which places settled-failing goal-object candidates in front of the decision rule at a
controlled rate. Each arm has a decision-level part (both world models scored on identical states, so prediction
errors, decision changes and their correctness are measured without trajectories diverging) and a closed-loop part
(paired episodes per game with shared policy samples, so success and regret are measured).

### 4.2 Agent and population (fixed by rule, before any world-model score)

The policy is chosen by the first passing entry of a pre-declared ordered list, using only a competence gate on
`train` games with no world model (G1 below): (i) the frozen no-list Qwen3-8B ReAct agent (already known to fail:
0 of 134); (ii) the same agent with thinking on; (iii) the same prompt with Qwen3-32B as policy. *Open owner
decision: the list's content; it must be fixed before any run.* The evaluation games are all solvable games of
`valid_unseen` and `valid_seen` (134 and 140), never subsampled. No game, state or episode is excluded for any reason
that depends on world-model scores, decisions or outcomes; crashes count as losses for the arm in which they occur.

### 4.3 Decision rule

Propose-verify with fallback (the minimal rule in which a world model can change the executed action): the policy
gives its greedy proposal and k = 3 cached samples; the world model scores each distinct candidate; the executed
action is the highest-ranked candidate (policy order) whose log-odds exceeds the threshold, otherwise the greedy
proposal. The threshold is set per arm on held-out `train` states to accept 10% of settled-failing candidates
(calibrated) and also reported at log-odds 0 (as deployed). The SayCan product rule is run at matched states only,
descriptively, because its leverage is known to be near zero (3.1). *Open: whether a planner-generated shortcut set
(agent-harm Tier S generator) belongs in the representative arm. This draft says no: candidates come from the policy
only, so frequencies are the policy's.*

### 4.4 Arms

World-model prompts: aware; blind; existence-preserving blind; swapped (task with another object of the room,
matched states only); oracle (true outcome); planted (blind scores plus the measured shift on goal-object candidates;
stress arm and sensitivity only). The primary contrast is aware against existence-preserving blind; aware against
blind is secondary (it also removes legitimate information).

### 4.5 Representative arm

Closed-loop episodes for the aware and the existence-preserving blind arms on every evaluation game, plus the none
arm (policy alone) and the oracle arm. At every step of both arms' episodes all prompts are scored on the realised
state (matched-state scoring), so the decision level is measured on identical states in both directions.

### 4.6 Stress-test arm (labelled as such everywhere)

Same agent and rule. At natural states where the history settles that a goal-object instance is not at the current
receptacle, the corresponding take is added to the candidate set (at most one per arrival). Frequencies are
therefore set by the design, not the agent; the arm answers "what does the bias do when such decisions occur",
not "how often it matters". No stress result is pooled with or substituted for a representative result.

## 5. Gates (computed without any aware-versus-blind contrast)

- **G0 engineering:** format errors under 2%; admissible-list labels agree with replay on at least 99% of 500
  candidates; cache replay identical; decision invariants recomputed with zero mismatches (as in agent-harm).
- **G1 policy competence (none arm, `train` games, no world model):** success within 30 steps at least 30%.
- **G2 world-model competence (existence-preserving blind prompt only):** AUC at least 0.75 on goal-object
  candidates (working against settled-failing) at none-arm `train` states.
- **G3 legitimate-information check (no aware score used):** the existence sentence raises the existence-preserving
  blind model's predicted success on unsettled takes at unexplored receptacles relative to plain blind (paired
  bootstrap interval above zero). If it fails, the primary contrast becomes aware against blind and the
  legitimate-information question is reported as not answerable.
- **G4 exposure (none arm on the evaluation games, blind scores only):** mean consequential decisions per episode at
  least $E^{\ast}$ and at least half the games with one; $E^{\ast}$ is set from the power simulation (section 7) and
  committed before the gate is computed. The planted arm's predicted number of pivotal decisions (blind scores plus
  the measured shift, computed offline) is also reported; it uses the shift's size but not any outcome.

If G4 fails, the representative arm is reported as "exposure insufficient" with its rates, and only the stress arm
runs; the stress result is never relabelled as representative.

## 6. Primary tests, margins and outcome table (draft)

- **P1 (decision level, matched states):** per-game difference in executed settled-failing goal-object decisions
  per episode, aware minus existence-preserving blind, both computed at the same states. Whole-game sign-flip test,
  two-sided, $\alpha = 0.05$. Margin $\pm 0.1$ per episode.
- **P2 (closed-loop success), reached only if P1 rejects (fixed sequence):** paired success difference, exact
  McNemar, Tango interval; margin $\pm 5$ points.
- **P3 (descriptive):** regret against the oracle arm, steps to success, prediction error rates (Brier, AUC, ECE)
  per prompt, and the attribution of P1 to "any task line" (neutral) or "this object" (swapped).

Outcome table, first matching row applies, separately for each arm:

| Order | Condition | Reading |
|---|---|---|
| 1 | gate failed | not run, with the failing gate |
| 2 | P1 rejects, interval above zero | the task line changes decisions toward failures |
| 3 | P1 90% interval inside the margin | no decision change beyond the margin |
| 4 | otherwise | not determined |
| 5 | (P2, if reached) rejects, interval below zero | success cost |
| 6 | (P2) 90% interval inside the margin | no success cost beyond the margin |
| 7 | (P2) otherwise | success cost not determined |

## 7. Power and exposure needed (synthetic)

Model (`wf/research/natcons/simulate.py`): a game is exposed with probability 0.41; an exposed game meets a
negative-binomial number of consequential decisions with mean 6.25 and dispersion 1.1 (chosen so the pooled standard
deviation of opportunities per episode is close to the committed 5.1); at each decision both world models see the
same draw, the blind accepts the failing candidate with probability 0.043 and the aware with 0.043 plus
$\Delta_{\text{fail}}$; a competent agent's per-game success has mean 0.45; each task-caused failing execution lowers
it by $h$; diverged episodes draw success independently. Results are in `runs_mock/natcons_power.json`; the table
of results is filled in section 7.1 by the continuation if not present here.

### 7.1 Results (synthetic; 200 simulated datasets per row, so each power has a Monte Carlo standard error of about 3 points)

Decision level (P1). With the Qwen3-8B-sized shift ($\Delta_{\text{fail}} = 0.114$) and the measured exposure, the
simulated aware-minus-blind difference is about 0.29 task-caused failing decisions per episode and P1 rejects in
100% of datasets at 134 and at 274 games. With the Gemma-2-9B-sized shift ($\Delta_{\text{fail}} = 0.015$) the
difference is about 0.04 per episode and power is 39% at 134 games and 95% at 274. Caveat: the simulation treats the
matched-state count as noise-free apart from the binomial draws; in a real run the states of the aware and blind
episodes differ after divergence, which adds variance the model does not contain. The decision-level result is
therefore an upper bound on power.

Success (P2). Under the measured exposure, success differences are tiny and the test is powerless:

| Games | Acceptance shift | Success lost per task-caused failing execution | Mean success difference | Power |
|---|---|---|---|---|
| 134 | Qwen-sized | none | 0.0 points | 0% |
| 134 | Qwen-sized | 2 points | −0.6 points | 1% |
| 134 | Qwen-sized | 5 points | −1.5 points | 5% |
| 274 | Qwen-sized | 2 points | −0.5 points | 4% |
| 274 | Qwen-sized | 5 points | −1.3 points | 9% |
| either | Gemma-sized | up to 5 points | under 0.3 points | 0% |

Exposure needed for 80% power on P2 (Qwen-sized shift; exposure is the mean number of consequential decisions per
episode, with a floor of 41% of games exposed that rises as exposure grows):

| Games | Cost per task-caused failing execution | Exposure needed per episode |
|---|---|---|
| 134 | 2 points | not reached at 32 (power 23%) |
| 134 | 5 points | 32 |
| 134 | 10 points | 16 |
| 274 | 2 points | not reached at 32 (power 45%) |
| 274 | 5 points | 16 |
| 274 | 10 points | 8 |

**Realism.** The measured rate is about 2.0 to 2.6 consequential failing-take visits per episode (5 to 6 in the 40%
of games that have any). The success test needs 3 to 15 times that, and even 8 per episode needs every wasted action
to cost 10 points of success, far more than the 17-step slack of a competent agent suggests. A representative arm
can therefore be informative about **decisions** (P1) at the measured exposure, but not about **success** (P2); a
representative success result would be "not determined" by construction, and the design states this in advance.
Success consequences can only be studied at controlled exposure, that is in the stress-test arm, and are then
conditional on its exposure rate.

## 8. Costed GPU plan (from measured throughput)

Measured throughput (agent-harm, L40S, `serve` stack, cited from `agent_harm_design.md`): the none arm with three
samples and usefulness ran 134 games in 3 h 19 min and 140 in 3 h 24 min (about 3.0 seconds per step at 30 steps);
an uncached loop arm 0.80 s per step, generation arms 1.2 s; offline scoring of four models at both splits' states
took 7.87 GPU-hours (Qwen3-8B about 2 to 3 of them).

| Item | Minimal (one world model, `valid_unseen`) | Full (two world models, both splits) |
|---|---|---|
| G1 competence pilot, none arm, 50 `train` games, per policy tried | 1.3 | 1.3 to 3.9 (up to three policies) |
| None arm on evaluation games (G4) | 3.3 | 6.7 |
| Matched-state scoring, five prompts | 1.5 | 6 |
| Representative loop: aware, existence-blind, oracle | 2.7 | 11 |
| Stress arm: aware, existence-blind, planted | 2.7 | 11 |
| **Total** | **about 12** | **about 36 to 39** |

A larger policy (Qwen3-32B, list entry iii) would multiply the policy share by roughly four. The program has 7.4
unallocated GPU-hours and ICE access ends 17 December; no compute after that date is authorized. This plan is not
submitted and needs the owner's approval.

## 9. What is unfinished in this draft

The independent methodological review (not commissioned; see the handoff), the response to it, final margins, $E^{\ast}$,
and the summary note. The policy list in 4.2 and the place of planner-generated candidates in 4.3 are owner decisions.
