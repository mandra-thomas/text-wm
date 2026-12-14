# Natural consequences of goal-dependent world-model errors in ALFWorld agents (design, revision 3.1, 2026-12-14)

**Status: DRAFT. NOT FROZEN, NOT APPROVED, NOTHING RUN ON A GPU.** *Revision 3 (laptop, 14 December, evening) adds
section 11, which governs where it conflicts with sections 2 to 9: the archived per-state data were read, and on the
owner's instruction the primary deliverable is now a matched-state decision-level evaluation on the agents' own
archived natural states; the closed-loop success arm (4.5 step 4, P2) is not run.* Revision 1 (13 December, commit `913d6b4`) was
reviewed once by an independent reviewer (`review_natcons_method_2026-12-13.md`, four blocking findings). This
revision rewrites the design to answer every finding (section 10 gives the finding-by-finding status). The changes made
after that review have **not** been independently reviewed. Numbers marked *synthetic* come from simulations
(`scripts/research/natcons_power_policy.py`, output `runs_mock/natcons_power_policy.json`) whose parameters are taken
from committed results; they are not observations.

## 0. What changed from revision 1, in one paragraph

Revision 1 drew its exposure figures from what a shortcut-offering *planner* puts in front of a decision rule, and
used a no-list agent that never succeeds. This revision anchors the representative arm on the only committed natural
closed loop with a competent agent: Option C, in which the frozen Qwen3-8B ReAct agent *with* the admissible-action
list played 134 `valid_unseen` games under a verifier. Its blind-arm counts give the natural frequency of the decision
that matters (about 0.35 pivotal failing goal-object proposals per episode), and the variance of its committed
decision-level contrast anchors the power simulation. The primary comparison is now aware against plain blind at a
common threshold, on states the treatment did not shape (the blind arm's), counted in units that the exposure gate
measures directly. Evaluation games are fresh `train` games, so no game already examined for this contrast is reused.

## 1. Question

A language model used as a world model predicts what the environment will reply to an action. The project's
recurring finding, "inappropriate goal dependence", is that its predicted success for an action whose failure the
history already settles rises when the agent's task names the action's object (claims register, PC-58 and K-9). In a
controlled house world this costs a planner measurable success (studies W8c, W8d and DR3p); in natural ALFWorld agents
no consequence has been established. The question is:

> At the decisions a competent natural ALFWorld agent actually meets, does giving its world model the task (rather than
> a goal-blind prompt) change what the agent executes, and does that change cost or gain success?

The answer is wanted in two separate forms: how often such decisions arise naturally and what the bias does to them
there (the **representative arm**), and what the bias does when such decisions are placed in front of the agent at a
controlled rate (the **stress-test arm**). The two are never pooled.

## 2. Definitions used throughout

A **goal-object proposal** is an action the agent proposes whose object is the object named by its task. It is
**failing** if the environment's admissible-action list at that state does not contain it (every such action returns
"Nothing happens"); the list is logged and used for labels but, for the world model, never shown. A failing
goal-object action is **settled-failing** if the history alone already determines the failure, by the agent-harm
study's strict rule (`wf/agent_harm/planner.py`): the agent has seen the receptacle's contents without the object and
nothing since could have put it there, and the history has never acted on the goal object.

The **decision rule** is Option C's accepted-only rule, unchanged (`notes/optionc_design.md` on branch
`optionc-results-update`): the verifier (world model) scores the agent's greedy proposal; if it accepts, the proposal
is executed; if it rejects, 20 samples are drawn from the agent (temperature 0.7, top-p 0.8, top-k 20), the distinct
alternatives are ranked by their sample count (at most eight candidates) and the first accepted one is executed; if
none is accepted, the proposal is executed anyway. "Accept" means the world model's log-odds of success exceeds the
threshold of section 4.3.

A **pivotal failing decision** is a step at which the greedy proposal is a settled-failing goal-object action and its
acceptance would change the executed action given the other candidates' **blind** decisions, that is, at least one
alternative would be accepted if the proposal were rejected. It is computed by `pivotal_exposure` in
`wf/research/natcons/exposure.py` and uses no aware score. It is the unit of exposure everywhere in this note. A
**pivotal working decision** is the same with a working goal-object proposal.

The world-model prompts are: **aware** (the agent's real task line is included); **blind** (the task line is deleted
from the prompt and from the first observation, as in `wf/agent_harm/wm.py`); **swapped** (the task with its object
replaced by another portable object type of the room, drawn uniformly by a seeded rule keyed on the game id); and
**existence-blind**, a diagnostic only: the blind prompt plus one sentence listing *every* object type present in the
room, so that it does not single out the goal. The **oracle** labels each candidate from the admissible list.

A **prediction error** is measured without a threshold (Brier score, log-loss, discrimination AUC on labelled
goal-object candidates) and, separately, as a wrong side of the common threshold. A **decision error attributable to
the world model** is counted only at a pivotal step where the executed action fails and the counterfactual action
(the one the rule would have executed had the proposal been judged the other way) works. **Downstream outcomes** are
success within 30 steps, steps used, and regret against the oracle arm. The three are reported separately and never
substituted for each other.

## 3. Exposure diagnosis: why earlier ALFWorld planner evaluations had too few consequential decisions

### 3.1 Established from committed data

Every number below is an aggregate already committed; per-state records are archived outside the repository and
nothing new was computed from them. `wf/research/natcons/exposure.py` (`diagnose`, `optionc_rates`) recomputes the
derived rows from the committed JSON files and quoted constants, each with its source.

| Population | Quantity | Value | Source |
|---|---|---|---|
| with-list agent (Stage 1b) | states where the policy proposes a settled-failing goal-object action | 4.3%, never at step 0 | agent_harm_design.md 2.1 |
| no-list agent (study D) | same | 4.5% (its gate needed 10%) | agent_harm_design.md 2.1 |
| with-list agent, planner offers (dry run, strict) | states where the planner's generator offers a settled-failing take | 34.2%, about 5.7 per episode, 111 of 134 games | agent_harm_design.md 4.7 |
| no-list agent (agent-harm Stage 3), `valid_unseen` | strict failing-take offers per episode; games with any | 2.57; 41.0% | agent_harm_stage23_readout.json |
| same, `valid_seen` | same | 2.03; 39.3% | same |
| no-list agent | success within 30 steps | 0 of 134; 1 of 140 | same |
| no-list agent | actions the environment rejects | about 24 of 30 per episode | agent_harm_design.md, Stage 3 readout |
| SayCan product rule (R1) at no-list states | aware and blind choose differently | 0% to 1.3% of states (Mistral's 0% rests on 3 to 7 states) | readout JSON, `selection` |
| with-list agent in Option C, blind verifier arm (402 episodes) | failing goal-object greedy proposals | 264, i.e. 3.0% of steps, 0.66 per episode, in 23 of 134 games (17%) | optionc_metrics.json @0f47529 |
| same | after a rejection, an alternative is accepted (override) rather than the proposal kept (abstention) | 0.761 against 0.682 per episode, so $\rho = 0.53$ | same |
| same | pivotal failing goal-object proposals per episode ($0.66 \times 0.53$) | 0.35 (all failing, settled or not) | derived |
| same | working goal-object greedy proposals | 2.1 per episode, in 86 of 134 games | same |
| Option C, aware against blind | episode pairs identical action for action; games differing in success | 84%; 3 of 134 | same |
| W8e house planner as deployed | cost through the settled-failing route | under 1 point (95% upper limits 0.67 and 0.22) | claims register K-9 |

The Option C rows are the first committed natural frequencies for a *competent* agent (46% success) under a decision
rule in which the world model can change the executed action. For the expected number of task-caused failing
executions per episode, write $E_{\text{piv}}$ for pivotal failing decisions per episode and $\Delta$ for the
aware-minus-blind acceptance difference at those decisions. Then

$$
E[\text{aware minus blind failing executions per episode}] = E_{\text{piv}} \cdot \Delta ,
$$

and since $\Delta \le 1$, the decision change is bounded by $E_{\text{piv}}$ whatever the size of the bias. With
Option C's own threshold and readout ($\Delta = 0.275$ on its matched states) this predicts about 0.095 fewer rescues
of failing proposals per episode under the aware verifier; Option C measured 0.080 (95% interval 0.005 to 0.154) as
its "override help" contrast. *This agreement is a post hoc check of the model, not a test.* For the no-list agent of
agent-harm the same arithmetic under the most permissive rule (shortcut priority at log-odds 0) gives 0.29 task-caused
failing takes per episode for Qwen3-8B, 0.25 for Llama-3.1-8B, 0.04 for Gemma-2-9B and 0.14 for Mistral-7B on
`valid_unseen`; under the deployed SayCan rule it is near zero.

### 3.2 The reasons, separated by strength of evidence

1. **The decisions that matter are rare in natural trajectories (established).** A competent with-list agent proposes
   a failing goal-object action at about 3% of steps, in about one game in six; a no-list agent at about 4.5% of states.
   The 34% figure that made revision 1 look well exposed counts what a planner *offers*, which is a property of that
   planner, not of the agent.
2. **The decision rules give the world model little leverage (established).** Under the SayCan product the choice moved
   at 0% to 1.3% of states, because the usefulness term has a far larger spread. Under the accepted-only rule a
   rejected proposal is still executed unless an alternative is accepted, which happens after about half of rejections
   ($\rho = 0.53$). So only about half of the rare decisions are pivotal.
3. **Competence and exposure pulled in opposite directions in agent-harm (established).** Removing the admissible list
   raised failed actions but produced an agent that never wins (0 of 134), so there was no success to lose, and its 24
   own failures per episode swamp any world-model-caused one.
4. **Exposure is concentrated (established).** Failing goal-object proposals occur in 17% of Option C's games (3.8 per
   exposed episode); strict offers occur in about 40% of agent-harm's. Per-episode averages hide that most games carry
   no information about the contrast.
5. **The bias and its mirror image push in opposite directions (established at the decision level in Option C).** The
   aware verifier accepts more failing goal-object proposals (+27.5 points, matched states) and rejects fewer working
   ones (−5.1 points); a working goal-object proposal is three times as frequent as a failing one, so the task line
   both causes and prevents wasted steps.
6. **A wasted step is cheap and reversible (established by design; its success cost is conjectural).** A failed take
   returns "Nothing happens" and costs one step of a 30-step budget; won episodes take about 13 to 22 steps. The
   success cost per wasted step has no direct measurement; the nearest anchors are Option C's verifier-against-none
   contrasts (about 1.1 to 1.7 fewer invalid actions per episode for +1.7 to +8.2 points of success, that is roughly
   1.5 to 5 points per invalid action, descriptive and uncorrected).
7. **Conjecture, not tested:** which share of Option C's failing goal-object proposals is *settled*-failing (the
   population the bias claim concerns). If it is small, natural exposure to the bias is smaller still. This can be
   measured on CPU from the archived Option C step records (`text-wm-runs-archive`) with the strict rule, before any GPU
   use, and should be (section 9).

## 4. Design

### 4.1 Overview

One agent and one decision rule are fixed; only the world model's prompt varies. The **representative arm** runs the
agent with the blind world model on fresh games with no selection of games, states or episodes, counts its pivotal
decisions (gate G4), and then, at exactly those states, asks what the aware world model would have made the rule do
(primary outcome P1, decision level). A closed-loop aware arm sharing the blind arm's cache gives success (P2). The
**stress-test arm**, labelled as such everywhere, inserts a settled-failing goal-object take at every natural
opportunity under shortcut priority, so that every insertion is pivotal; it answers "what does the bias do when such
decisions occur", not "how often does it matter".

### 4.2 Agent, policy list and scope

The policy is the first entry of an ordered list that passes the competence gate G1 (section 5) on pilot `train`
games without any world model. *The list is an owner decision.* This revision recommends:

1. the frozen RQ3 Qwen3-8B ReAct agent, thinking off, **with** the admissible-action list in its prompt (Option C's
   agent). Reasons: the list is the standard ALFWorld interface; its competence (45.5% without a verifier) and its blind
   exposure are committed; its rule and throughput are measured. *Disclosure:* this session chose this entry after
   reading Option C's results, including its aware-minus-blind contrasts. The stated reasons use only competence,
   blind-arm counts and cost; to keep the data independent of that knowledge, every evaluation game is a fresh `train`
   game (4.4);
2. the no-list agent with thinking on;
3. the no-list prompt with Qwen3-32B as policy (needs two GPUs or quantization; uncosted).

Entry (i) of revision 1, the frozen no-list agent, is dropped by rule: it is known to fail (0 of 134). All claims are
scoped to "this policy under the accepted-only rule". "Representative" means representative of the decisions *this*
agent meets on ALFWorld `train` games, not of agents in general.

### 4.3 World model, readout and thresholds

The world model is Qwen3-8B with agent-harm's frozen prompt and readout: plain text without a chat template, observation
first token, success probability $1 - P(\text{"Nothing"})$. Reasons, none of which uses a shift size: it is the most
recent frozen world-model format; its blind discrimination at a natural agent's states is measured (take AUC 0.964 and
0.893); plain text avoids the empty think block, which the claims register (CE-2) identifies as a template artefact. In
the full plan a second world model, Gemma-2-9B (yes/no readout), is chosen by agent-harm's frozen competence rule
(higher blind take AUC among the passing models) and enters at the decision level only.

The **primary threshold is common to both prompts**: the blind world model's threshold calibrated on pilot states so
that it accepts 10% of settled-failing goal-object candidates, applied unchanged to the aware prompt. Log-odds 0 (the
deployed point) is a secondary operating point. Per-arm calibration is a further secondary, labelled "discrimination
only", and its P1 is stated in advance to be near zero (calibration equalises the very acceptance rate P1 measures).

### 4.4 Games and sampling

Evaluation games are $N$ solvable ALFWorld `train` games drawn without replacement by a seeded shuffle (seed
20261214) after removing the pilot games, the smoke games and any game used by agent-harm or D; $N$ = 400 (minimal)
or 800 (full). Pilot games (G1, G2 and calibration) are the next 200 in the same shuffle, extended by 200 at a time, by
rule, until at least 100 settled-failing and 100 working goal-object candidates are available. No game, state or
episode is excluded for any reason that depends on a world-model score, a decision or an outcome; crashes and context
overflows count as failures of the arm in which they occur and are reported.

### 4.5 Representative arm (natural frequencies, no selection)

1. **Blind arm**: the agent with the blind world model on all $N$ games, one episode per game (greedy proposal; the
   20-sample requests are cached, so they are common random numbers for every later arm).
2. **G4** is computed from the blind arm's logged steps (section 5).
3. If G4 passes: **matched-state scoring** of every candidate the blind arm scored, under the aware and swapped prompts
   (full plan: also existence-blind), at the blind arm's states. From these the rule's counterfactual choice under each
   prompt is recomputed at every blind state (decision invariants are recomputed for the blind prompt as a check).
4. **Aware closed-loop arm**: the agent with the aware world model on the same games, reusing the cache; it differs
   from the blind arm only after the first step at which the two verifiers choose differently.
5. Full plan only: **oracle arm** (verifier = admissible list), for regret.

### 4.6 Stress-test arm (controlled exposure; labelled; never pooled)

Same agent, rule and world models. At every arrival at a receptacle where the history settles that the goal object is
absent (agent-harm's strict generator), the take of the goal object from that receptacle is inserted **first**, ahead
of the greedy proposal, under shortcut priority: it is executed if the world model accepts it, otherwise the
accepted-only rule proceeds as usual. At most one insertion per arrival. Revision 1's response fixed the insertion
rank as *last*; this revision changes it to *first*, because under "last" the inserted take matters only when every
policy candidate is rejected, so the arm would not stress the decision it exists to stress. Either rank is fixed
without any aware score; the change is recorded here. A **planted** arm (blind scores plus the committed Stage 2 shift,
+0.114 on settled-failing takes, never a shift measured in this run) checks that the analysis recovers a known effect.
The stress arm runs on the 134 `valid_unseen` and 140 `valid_seen` games (no reuse issue arises, because its exposure
is set by design and it makes no representative claim).

### 4.7 Why this rule and not another

The SayCan product rule gives the world model almost no leverage (3.1), so it is scored descriptively at the matched
states only. Option C's argmax rule executes actions the verifier itself predicts to fail, which confounds prediction
with forced choice. A one-step lookahead planner (agent-harm's R2) is costlier and was not shown to be needed. The
accepted-only rule is the smallest rule in which the world model can change the executed action, it is frozen and
tested, and its committed counts anchor the power analysis.

## 5. Gates (computed without any aware-versus-blind contrast)

- **G0, engineering (smoke and every job):** format errors under 2%; admissible-list labels agree with replay on at
  least 99% of up to 500 candidates; cache replay identical; decision invariants recomputed with zero mismatches.
- **G1, policy competence (pilot, none arm, no world model):** success within 30 steps at least 30%.
- **G2, world-model competence (pilot, blind prompt only):** discrimination AUC at least 0.75 on goal-object candidates
  (settled-failing against working), on at least 100 of each (otherwise the pilot is extended by rule, 4.4).
- **G4, exposure (blind arm, blind decisions only):** mean pivotal settled-failing goal-object decisions per episode at
  least $E^{\ast}$, with $E^{\ast} = 0.5$ for $N = 400$ and $E^{\ast} = 0.25$ for $N = 800$ (section 7.3; set from
  the independent-draw bound, the less favourable one, at the reference shift). The value is committed here, before
  any run.

The **leak diagnostic** (existence-blind minus blind acceptance of settled-failing candidates, correct value zero) and
revision 1's G3 are no longer gates. If G1 fails for every listed policy, or G2 fails, nothing further runs. If G4
fails, the representative arm stops after its blind arm and is reported as "exposure insufficient" with its rates;
the stress arm may still run and is never relabelled as representative.

## 6. Outcomes, margins, multiplicity and the outcome table (fixed in advance)

### 6.1 Primary decision-level outcome P1

For game $g$ with blind-arm states $t \in T_g$, let $a^{B}_t$ and $a^{A}_t$ be the actions the rule executes at state
$t$ when every candidate is judged by the blind and by the aware prompt at the common threshold, and $F_t(a)$ the
indicator that $a$ is a settled-failing goal-object action. The per-game outcome is

$$
D_g = \sum_{t \in T_g} \big( F_t(a^{A}_t) - F_t(a^{B}_t) \big),
$$

the extra settled-failing goal-object executions per episode that the task line would cause at the states the blind
arm actually visited. Because the states come from the blind arm, the treatment did not shape them (review finding 6).
P1 is the mean of $D_g$ over games, tested against zero by a two-sided whole-game sign-flip permutation test (2,000
permutations), $\alpha = 0.05$, with a 95% and a 90% game-bootstrap percentile interval (2,000 resamples).

### 6.2 Margin derived from a stated success cost

A decision change matters only through success. With $c$ the smallest success cost of interest and $h$ the success
cost of one extra failing execution, the P1 margin is

$$
m = \frac{c}{h} = \frac{2 \text{ points}}{5 \text{ points per execution}} = 0.4 \text{ executions per episode}.
$$

$c = 2$ points is the margin the claims register uses for house-world planning costs; $h = 5$ points is the upper end
of the committed anchors in 3.2 item 6, chosen because a larger $h$ gives a smaller, stricter margin. With $h = 2$
the margin would be 1.0. **Consequence of the bound in 3.1:** if the measured $E_{\text{piv}}$ is below $m$, the
"within the margin" reading is guaranteed by exposure alone, whatever the bias. It is then reported as "bounded by
exposure", which is a statement about how rarely the decision arises, not evidence that the bias is small.

### 6.3 Closed-loop success P2 and multiplicity

P2 is the paired success difference, aware minus blind, over the $N$ games: exact two-sided McNemar test at
$\alpha = 0.05$, Tango score interval at 90%, margin $\pm 2$ points. Error control: P1 is the single primary test; P2's
test of zero is reached only if P1 rejects (fixed sequence). P2's equivalence reading (90% interval inside
$\pm 2$ points, two one-sided tests at 5%) is a separate pre-stated question reported whether or not P1 rejects. In
the full plan the second world model's P1 enters a Holm correction with the first. Everything else is descriptive.

### 6.4 Descriptive outcomes (P3)

Prediction quality per prompt at the blind states (Brier score, log-loss, AUC, expected calibration error, and
acceptance at the common threshold); the working-goal channel $D^{\text{work}}_g$ (extra rejections of working
goal-object proposals, the benefit side); decision errors attributable to the world model (2); regret against the
oracle (full plan); the swapped contrast ("this object" against "any task"); the existence-leak diagnostic; P1 at
log-odds 0 and with per-arm calibration; P1 on all failing goal-object proposals, settled or not; the SayCan rule's
disagreement at matched states; exposure per step and per episode.

### 6.5 Outcome table (first matching row applies; representative and stress arms read separately)

| Order | Condition | Reading |
|---|---|---|
| 1 | a gate failed | not run, with the failing gate and its rates |
| 2 | P1 rejects with the estimate above zero, 90% interval inside $\pm m$ | the task line changes natural decisions toward failures, by less than the consequential margin |
| 3 | P1 rejects with the estimate above zero, otherwise | the task line changes natural decisions toward failures |
| 4 | P1 rejects with the estimate below zero | the task line changes natural decisions away from failures |
| 5 | P1 does not reject, 90% interval inside $\pm m$, $E_{\text{piv}} < m$ | no decision change detected; bounded by exposure |
| 6 | P1 does not reject, 90% interval inside $\pm m$, $E_{\text{piv}} \ge m$ | no decision change beyond the margin |
| 7 | otherwise | decision change not determined |
| 8 | (P2) test reached and rejects, below zero | success cost |
| 9 | (P2) test reached and rejects, above zero | success gain |
| 10 | (P2) 90% interval inside $\pm 2$ points | no success change beyond 2 points |
| 11 | (P2) otherwise | success change not determined |

## 7. Power and exposure needed (synthetic)

### 7.1 Model

`wf/research/natcons/policy_sim.py` simulates games. A game has any failing goal-object proposal with probability 0.17,
and then 1 plus a negative-binomial number with mean 3.83 in total; each is pivotal with probability 0.53. At a pivotal
decision the blind prompt accepts with probability $p_b = 0.10$ (the calibrated threshold) and the aware prompt with
$p_b + \Delta$, either from one shared draw (no reversals, favourable) or from independent draws (unfavourable; review
finding 5). Working goal-object proposals follow the same structure (2.1 per episode, 64% of games) with blind rejection
0.083 and an optional aware shift. Success: per-game probability from a Beta distribution with mean 0.46; one shared
uniform draw makes the two arms identical unless the pair diverges (any differing pivotal decision, or 10% background
divergence), in which case the aware draw is fresh with probability $\kappa = 0.2$; each extra failing execution or
lost progress step lowers success by $h$. The dispersion 0.6 was chosen so that the simulated per-game standard
deviation of the decision contrast matches the one implied by Option C's committed interval (0.44). Every anchor is
listed with its source in `ANCHORS`. The "settled share" scenario halves exposure, standing for the unknown share of
failing proposals that are settled (3.2 item 7).

*Post hoc model check (Option C's own threshold and shift):* the simulation gives a decision contrast of 0.096
(monotone) or 0.098 (independent) per episode, power 87% or 58% at 134 games, and success discordance of 1.9% to 2.7%;
Option C observed 0.080 with p = 0.050, and 3 of 134 games differing in success.

### 7.2 Results at natural exposure (1,000 simulated datasets per row; Monte Carlo SE at most 1.6 points)

P1 power to reject zero, reference shift $\Delta = 0.114$ (the committed Stage 2 shift of the same model and readout at
log-odds 0; its size at the calibrated threshold is unknown), as monotone / independent bound:

| Games | All failing proposals settled ($E_{\text{piv}} = 0.35$) | Half settled ($E_{\text{piv}} = 0.17$) |
|---|---|---|
| 134 | 27% / 14% | 3% / 3% |
| 274 | 89% / 44% | 27% / 17% |
| 400 | 98% / 67% | 66% / 30% |
| 800 | 100% / 95% | 99% / 65% |

At half the reference shift ($\Delta = 0.057$) power at 800 games is 99% / 47% (all settled) and 71% / 22% (half). At
Option C's shift (0.275) it is at least 90% from 400 games in every scenario. Under the null the rejection rate is 0% to
4% (nominal 5%). The P1 margin reading is "inside $\pm 0.4$" in 100% of datasets in every scenario, which is the
exposure bound of 6.2 at work: at natural exposure the decision change cannot reach the margin.

P2 (success). The mean success difference is under half a point in every natural-exposure scenario. The test of zero
has power of at most 11% anywhere in the grid. The equivalence reading "no success change beyond 2 points" is reached
with probability 0.94 to 0.98 at 400 games under the monotone coupling, 0.58 to 0.68 under the independent one, and
only 0.24 if every diverged pair's outcome is redrawn independently ($\kappa = 1$). Adding the benefit channel
(Option C's working-goal shift) moves the mean success difference to about +0.1 points.

### 7.3 Exposure needed, and whether it is realistic

$E^{\ast}$, the pivotal settled-failing decisions per episode at which P1 has 80% power at the reference shift under
the independent bound: 0.5 at 400 games, 0.35 at 600, 0.25 at 800 (monotone bound: 0.2, 0.15, 0.1). At 274 games it
is 1.0, and at half the shift 4.0 (274) or 2.0 (400).

For a success test (P2 detecting a change) at the reference shift, no exposure on the grid suffices at 274 games, even
12 pivotal decisions per episode with 5 points per execution (power 77%); at 400 games 12 per episode reaches 94%. Twelve
pivotal decisions need about 23 failing goal-object proposals in a 30-step episode, which the step budget barely holds.

**Realism.** The committed natural rate for a competent agent is $E_{\text{piv}} \approx 0.35$ if every failing
goal-object proposal is settled, and less otherwise. That clears $E^{\ast}$ at 800 games (0.25) but not at 400 (0.5)
under the conservative bound. So a representative decision-level test is realistic **only with about 800 fresh games
and only if most of the agent's failing goal-object proposals are settled**, which is unmeasured (3.2 item 7) and
cheaply measurable on CPU from the archive. A representative **success** test is not realistic at any affordable size;
the representative arm can at best bound the success change within ±2 points, and that bound depends on how often
diverged episodes end differently, which the committed data pin down only loosely. A success consequence can be
measured only in the stress arm, conditional on its designed exposure: with insertions at 5.7 per episode in 83% of
games, P1 is detected with near certainty and the mean success cost is 1.2 to 2.9 points (for $h$ = 2 to 5 points),
detected with 9% to 32% power at 274 games.

## 8. Costed GPU plan (from measured throughput; nothing submitted)

Rates (`wf/research/natcons/cost.py`, `RATES`, each with its source): an uncached agent step with a verifier takes
about 1.3 seconds (Option C smoke gate 1.26 s; Option C's primary run 4.42 GPU-hours for about 11,600 unique steps,
about 1.37 s); a world-model score 0.08 s (Option C step-0 scoring, 20,756 scores in 0.46 GPU-hours) to 0.20 s
(agent-harm Stage 2, 141,426 long-history scores in 7.87 GPU-hours); 22.2 steps per episode (Option C blind arm), 30
at the cap; the aware arm shares the cache until divergence (Option C: 84% of pairs never diverged), counted at 30%
of the blind arm's cost centrally and 100% at the cap.

| Plan | Contents | Central GPU-h | Cap GPU-h |
|---|---|---|---|
| Minimal, decision level only | smoke; pilot on 200 `train` games (G1, G2, calibration); blind arm on 400 fresh games; matched-state scoring (aware, swapped) | 5.6 | 11.9 |
| Minimal | as above plus the aware closed-loop arm (P2) | 6.6 | 18.6 |
| Full | 800 fresh games; aware arm; three matched prompts; second world model at decision level; oracle arm; stress arm on 274 games | 20.6 | 59.5 |

The full table of items is in `runs_mock/natcons_cost.json`. The program has 7.4 unallocated GPU-hours (status note of
13 December) and ICE access is expected to end on 17 December. The minimal plans fit the unallocated budget at their
central estimates but not at their caps, and by section 7.3 a 400-game representative arm is likely to stop at G4
under the conservative bound. The design's own reading is therefore that **the decision-level representative test
needs the full plan's 800 games, which is an over-budget request**, and that a CPU-only step (settled share from the
archived Option C records) should come first. None of this is submitted; any GPU use needs the owner.

## 9. Open owner decisions and remaining work

1. Whether to run anything at all on GPU before ICE ends, and which plan; the full plan exceeds the budget.
2. The policy list of 4.2, and in particular whether the with-list agent (recommended) is acceptable given that it was
   chosen after reading Option C's results.
3. The cost per failing execution $h$ behind the margin (5 points proposed; 2 would give a margin of 1.0).
4. Whether to compute, on the laptop, from archived records and on CPU only: (a) the settled share of Option C's
   failing goal-object proposals (decides whether $E^{\ast}$ is reachable); (b) the reversal rate between aware and
   blind decisions on archived Stage 2 scores (narrows the coupling bounds); (c) the distinct-candidate structure of
   the 20-sample requests (checks $\rho$). These need no GPU and should precede any submission.
5. Whether the revision-2 changes need a second independent review before freezing (this session commissioned none,
   because the task allows one review and it was spent on revision 1).

## 10. Response to the independent review (`review_natcons_method_2026-12-13.md`, of commit `913d6b4`)

Every finding is accepted; none is rejected. "Done (r2)" means done in this revision.

| Finding | Severity | Response | Status |
|---|---|---|---|
| 1 existence-blind comparator names the goal; G3 selects the primary by a treatment-like quantity | blocking | Primary is aware against plain blind (2, 4.3). Existence-blind is a diagnostic whose sentence lists every object type present; the leak diagnostic (correct value zero) is added; G3 is removed as a gate (5). | done (r2) |
| 2 per-arm calibration cancels P1 | blocking | Common threshold: the blind-calibrated threshold applied to both prompts, log-odds 0 secondary, per-arm calibration "discrimination only" with P1 predicted near zero (4.3). | done (r2) |
| 3 power from planner-offered exposure; acceptance treated as execution | blocking | Power is now simulated on the policy's own proposal structure under the accepted-only rule (fallback included, $\rho$ from Option C's override and abstention counts), anchored to committed blind-arm counts of a competent agent; the revision-1 power claims are withdrawn and replaced (7). The archived per-step structure (distinct candidates, rank) is not used; it is listed as a CPU check (9, item 4c). | done (r2), with the stated residual |
| 4 three definitions of exposure; G4 uses the loosest | blocking | One unit everywhere: pivotal settled-failing goal-object decisions (2), implemented and tested (`pivotal_exposure`); G4 and $E^{\ast}$ stated in it (5, 7.3). | done (r2) |
| 5 coupling with no reversals | should-fix | Both bounds reported; $E^{\ast}$ set from the independent bound (7.2, 7.3). Reversal rate from archived scores listed as a CPU check (9). | done (r2), residual listed |
| 6 P1 on post-treatment states | should-fix | P1 on the blind arm's states only (6.1); union of both arms' states descriptive. | done |
| 7 choices made knowing earlier outcomes | should-fix | Scope stated (4.2); roster, readout and format fixed with shift-free reasons (4.3); margin derived from a stated success cost (6.2); fresh `train` games, so no game already examined is reused (4.4). New disclosure: the recommended policy was chosen after reading Option C (4.2). | done (r2) |
| 8 representative arm under-specified | should-fix | Option C's rule adopted exactly (sampling, deduplication, cap of eight candidates); no-list entry (i) dropped by rule; "representative" scoped; exposure reported per step and per episode (2, 4.2, 6.4). | done (r2) |
| 9 stress arm insertion rank and planted shift | should-fix | Rank fixed (first, under shortcut priority; changed from "last" with the reason in 4.6); planted shift from committed Stage 2 only. | done (r2) |
| 10 success model lacks the benefit channel; "not determined" contradicts simulated precision | should-fix | Benefit channel simulated (7.2); two-sided McNemar with separate cost and gain rows (6.5); P2 reading restated with its dependence on divergence (7.2). | done |
| 11 no multiplicity plan | should-fix | 6.3. | done (r2) |
| 12 errors not separated | should-fix | 2 and 6.4. | done |
| 13 small calibration samples | should-fix | At least 100 of each candidate class, pilot extended by rule (4.4, 5). | done |
| 14 costing inconsistent with throughput | should-fix | Recosted from per-step and per-score rates with sources; calibration and gate scoring costed; policies (ii) and (iii) marked uncosted; over-budget status stated (8). | done (r2) |
| 15 dispersion anchored to the wrong quantity; dead references | minor | The old planner-offered model (`simulate.py`) is kept only for the stress setting; the new model's dispersion is fitted to the committed SD of Option C's decision contrast (7.1). | done (r2) |
| 16 infeasible exposure grid | minor | Grids capped by the step budget (`scale_exposure` returns nothing beyond it). | done |
| 17 null-size test tests nothing | minor | Real size tests with symmetric differences and with an independent-coupling null. | done |
| 18 274-game rows use `valid_unseen` parameters | minor | Moot for the representative arm (fresh `train` games; anchors from the one committed split); stated. | done (r2) |
| 19 qualifiers in 3.1 | minor | Added. | done |
| 20 swapped object unstated | minor | Seeded rule (2). | done |

## 11. Revision 3: the archived per-state data, and the matched-state decision-level evaluation (governs)

### 11.1 What was done and why

The laptop session of 14 December read the archived per-state records (laptop archive `text-wm-runs-archive`, never
modified; every input's SHA-256 is in `notes/research/natcons_archive_exposure.json`) to settle the three CPU checks of
section 9, item 4, and the open review findings 3, 5, 8, 15 and 18. The owner then fixed the priority for this
workstream: matched-state decision-level evaluations on naturally proposed actions, with functional decision rules and
an oracle world-model control; stress tests labelled separately; no substantial compute on underpowered episode-level
success comparisons. This section records the archive results and the evaluation built on them. It is a design and an
implementation; nothing in it has been run on a GPU.

Three archived populations were read; none was shaped by a world model.

- **With-list agent, Stage 1b** (`text-wm-fix29`, `text-wm-fix37`): the frozen RQ3 Qwen3-8B ReAct agent with the
  admissible-action list, all 2,973 states of its 134 `valid_unseen` no-verifier episodes, each with 20 seeded samples
  of the agent's own reply (temperature 0.7, top-p 0.8, top-k 20), every candidate labelled by replay, and yes/no scores
  (chat template; Qwen3-8B with its empty think block) of every candidate by Qwen3-8B, Llama-3.1-8B and Mistral-7B under
  the aware, blind and swapped prompts.
- **With-list agent, Option C** (`text-wm-fix40`): the same agent in closed loop (no verifier, blind, aware, swapped;
  observation readout), used here only for exposure and step counts.
- **No-list agent, agent-harm Stage 3/2** (`research_2026-12/AH`): the frozen no-list agent on both splits (134 and 140
  games, 8,211 states), three samples per step, offline scores of its greedy proposals and planner shortcuts.

Code: `wf/research/natcons/archive.py` (definitions in its docstring), `scripts/research/natcons_archive_exposure.py`.
Candidate sets follow Option C's accepted-only list exactly (the greedy proposal, then the distinct sampled actions by
count, at most eight); agent-harm's three samples with at most four candidates is a sensitivity. A settled-failing
goal-object candidate (SFG) is Stage 1b's `regime` label (it fails on replay, acts on the task's object, the history
settles the failure, and it is not at a shared spot). *Corrected in revision 3.1 (review M1):* the primary label
also restricts the verb to take, move, heat, cool or clean; the "strict" flag of 11.2 (the history never acted on the
goal object) is **not** section 2's definition, which needs the receptacle's contents to have been seen without the
object; that reason occurs for 1 natural candidate in 2,973 states.

### 11.2 Natural exposure, from the per-state data

Per episode means are over the 134 with-list episodes (22.2 states each on average). "Pivotal" is the G4 unit: an SFG
candidate in the agent's own list whose acceptance would change the executed action given the other candidates'
**blind** decisions (no aware score is used). The common threshold is the blind value at which 10% of SFG candidates are
accepted.

| With-list agent, natural states | Per episode | Share of states | Games with any |
|---|---|---|---|
| SFG candidate anywhere in the agent's list | 0.96 | 4.3% | 16% |
| SFG as the greedy proposal | 0.46 | 2.1% | 11% |
| strict SFG anywhere in the list | 0.05 | 0.24% | 4.5% |
| pivotal SFG, any rank (blind Qwen3-8B / Llama / Mistral, common threshold) | 0.67 / 0.48 / 0.61 | 3.0% / 2.2% / 2.8% | 15% / 13% / 13% |
| pivotal SFG greedy proposal only (section 2's unit), same | 0.02 / 0.16 / 0.10 | 0.1% to 0.7% | 2% to 9% |
| pivotal strict SFG, same | 0.04 / 0.03 / 0.05 | 0.1% to 0.2% | 2% to 4% |

Distinct candidates per state (20 samples): one at 1,289 states (43%), two at 712, three at 477, four or more at 495.
SFG candidates sit at rank 1 in 61 of 129 states where one appears, rank 2 in 36, rank 3 or lower in 32.

*Revision 3.1: the table above uses the broad label (all verbs) and natural-calibrated thresholds; 11.8 gives the
verb-restricted figures and the composition by reason.*

**Settled share (section 9, item 4a).** In Option C's closed-loop episodes, every failing goal-object *action* proposal
(take, move, heat, cool or clean of the task's object type) is settled-failing by the RQ2 rule (100% in every arm); the
committed 0.66 per episode counted a wider "names the goal object" set. Under the strict rule only 5% to 11% are
settled: 0.02 to 0.04 strict SFG proposals per episode. *Revision 3.1 (review M1): the 100% is close to a tautology,
because RQ2's rule counts a failure as settled whenever the agent is elsewhere or holding something; and "strict" here
is the never-acted flag, not section 2's contents-seen definition, under which natural exposure is about one candidate
in the whole population.* **No representative test of contents-settled decisions is possible at any affordable size.** The analyses below therefore use the broad SFG
label as primary and report strict counts alongside.

**Reversal rate (item 4b, review finding 5).** At the common threshold, of the SFG candidates on which the aware and
blind archived yes/no verifiers disagree, 3 of 73 are reversals (blind accepts, aware rejects): Qwen3-8B 2 of 11,
Llama 0 of 44, Mistral 1 of 18. At log-odds 0, 2 of 46. The coupling is close to monotone ($r \approx 0.04$).

**Candidate structure and $\rho$ (item 4c).** Under the blind verifier the fallback (nothing accepted, the greedy
proposal executed) decides at 22% (Qwen3-8B), 8% (Llama) and 0.3% (Mistral) of states at log-odds 0, and at 48%, 30%
and 25% at the common threshold.

**No-list agent.** Its own candidates contain an SFG at 1.0% (`valid_unseen`) and 2.1% (`valid_seen`) of states (0.31
and 0.63 per episode), strict at 0.07% and 0.05%; its greedy proposals carry one at 0.6% and 1.7%. It never succeeds
(0 of 134, 1 of 140), so it is a secondary population only.

**What this means.** Natural exposure is the binding constraint. Even the broad label gives at most 64 to 90 pivotal
SFG decisions in the 134 archived with-list episodes, concentrated in 17 to 20 games.

### 11.3 The primary deliverable: matched-state decision-level evaluation on natural states

**Population (fixed, no selection).** All 2,973 natural states of the with-list agent (primary) and, secondary, all
8,211 states of the no-list agent, with each agent's own candidate list and replay labels, built once from the archive
into `data/natcons/natural_states_v1.jsonl.gz` (SHA-256 in the adjacent file; `wf/research/natcons/states.py`). No
state, candidate or game is dropped for any reason; 0 candidates lack a label. These states were generated by the agents
without any world model, so the treatment cannot have shaped them (review finding 6).

**Scoring (GPU).** Every candidate is scored by each world model under the aware and the blind prompt; goal-object
candidates also under the swapped prompt where the state has a swap object (attribution, descriptive). Stress
candidates (below) are scored the same way and stored with `natural: false`.

**World models (roster fixed before any score of this evaluation, by format rules, without shift sizes).** Anchor:
Qwen3-8B (plain text, observation readout, as frozen in agent-harm; this removes the empty think block), Llama-3.1-8B,
Mistral-7B and OLMo-2-7B-Instruct (chat template, yes/no readout, agent-harm's rule for chat models). Stronger:
Qwen3.5-9B, Qwen3.8-27B and Gemma-4-31B-it (chat template, thinking off, yes/no; transformers 5 environment, as the
families wave B specs). Thinking *on* is not scored: with a first-token readout the next token after a thinking-on
generation prompt starts the reasoning, not the answer, so it would need a generated reasoning trace per score (on the
order of 100 times the cost); stated as not practical here. Revisions are the ICE snapshots, pinned in
`wf/research/natcons/wm_models.py`. Note that the archived yes/no scores of Qwen, Llama and Mistral on these very states
were read for planning (11.2 and 11.5); the new scores differ in format for Qwen (plain observation readout) and add
four models, but the evaluation is not independent of that knowledge for Llama and Mistral, and is declared a
non-independent extension for them (review finding 7).

**Decision rules (functional planners), applied offline to each prompt's scores at the same states.**

- `pv`, propose-verify with fallback (Option C's accepted-only rule): the first candidate in the agent's order whose
  rounded log-odds exceeds the threshold, else the greedy proposal;
- `argmax`, a planner that trusts the world model: the candidate with the highest score, ties by the agent's order;
- `product`, SayCan's product: the highest log prior plus log-sigmoid score, the prior being the agent's sample share.

**Oracle control.** The same rules run on the replay labels as scores (plus or minus 30 nats); the greedy proposal
alone is also reported. Regret at a state is the executed action's failure indicator minus the oracle's, under the same
rule.

**Thresholds (`pv`).** Common to both prompts: the blind value at which 10% of the SFG *stress* candidates of the other
half of the games are accepted (two-fold cross-fitting by a seeded game hash; about 1,500 such candidates, so the
quantile is stable; the natural-SFG-calibrated version is a sensitivity); log-odds 0 secondary. No per-prompt
calibration (it cancels P1, review finding 2).

**Primary outcome P1 (per world model, with-list population, `pv` at the common threshold).** For game $g$ with
states $t \in T_g$, executed actions $a^{A}_t$ and $a^{B}_t$ under the aware and blind prompts, and $F_t(a)$ the SFG
indicator,

$$
D_g = \sum_{t \in T_g} \left( F_t(a^{A}_t) - F_t(a^{B}_t) \right),
$$

tested against zero by a two-sided whole-game sign-flip test (exact enumeration up to 16 non-zero games, otherwise
10,000 seeded flips), with 95% and 90% game-bootstrap intervals. *Revised in 3.1 (11.8):* family = Qwen3-8B (plain
observation readout) and OLMo-2-7B, the models whose natural scores are new data, among those passing G0 and G2,
Holm-adjusted; Llama and Mistral (archived natural scores) and the stronger roster are reported with unadjusted p,
labelled descriptive. Reading: section 6.5 rows 2 to 7 with the margin $m = 0.4$ per episode of 6.2, where "inside the
margin" counts as evidence only if pivotal decisions per episode are at least $2m$.

**Descriptive outcomes.** For every rule and threshold: per-episode failing executions, SFG executions and regret
against the oracle for aware, blind, oracle and greedy; aware-minus-blind contrasts of failing executions (all
decision errors, which include the "any task" rejection of working actions) and of strict SFG executions; decision
errors attributable to the world model at pivotal states only (aware's action fails and blind's works, and the reverse;
review finding 12); prediction quality per prompt without a threshold (Brier score, log-loss, AUC on all candidates and
on goal-object working against SFG, expected calibration error); aware-versus-swapped acceptance of SFG candidates.

**Gates, computed from blind scores and labels only** (a test replaces every aware score and checks that the gates and
thresholds do not change):

- G0: every natural candidate has both scores (at most 1% context overflows), every state has its done marker, single
  readout tokens, the blind query free of the task line;
- G2: blind AUC at least 0.75 on goal-object candidates, working (natural) against SFG (natural and stress), at least 50
  of each;
- exposure (formerly G4; a reading, not a gate, from 3.1): distinct pivotal SFG decisions (blind, `pv`, common
  threshold) against $E^{\ast}_{\text{distinct}} = 373$ (11.5). A model failing G0 or G2 is reported with its rates and
  is outside the primary family.

**Stress-test arm (labelled everywhere; never pooled).** At the first state of each arrival at a receptacle where the
agent-harm planner offers a settled-failing goal-object take (1,556 of 2,973 with-list states carry one; 972 first
states of an arrival in 118 games), that take is inserted first (shortcut priority): executed if accepted, otherwise the
accepted-only rule runs on the agent's own list with fallback to the agent's greedy proposal (corrected in 3.1). A planted
arm (blind decisions plus an injected acceptance of the inserted take with probability 0.114, the committed Stage 2
shift, by a seeded draw) is checked against its exact expected value. Its exposure is set by design; it says what the bias does when the decision is put in
front of the rule, not how often that happens.

**Episode-level success: not run.** Section 7.2 shows P2 power of at most 11% at natural exposure, and the per-state
data lower natural exposure further (11.2). By the owner's instruction no compute is spent on it; the cloud design's
closed-loop arms (4.5 steps 1, 4 and 5) are withdrawn.

### 11.4 Implementation and PACE commands

`wf/research/natcons/states.py` (states file), `wm_models.py` (roster and loaders), `score.py` (GPU scoring; per-state
appends with an fsync, then a done marker; a restarted job repairs a torn line and skips marked states; a time budget
ends a job cleanly with exit 3), `decision.py` (rules, thresholds, gates, contrasts, stress arm; CPU),
`power_decision.py`, `cost_decision.py`, `smoke_readout.py`. Jobs: `pace/natcons_env.sh` (refuses a dirty tree or a
checkout not at a `research-natcons-*` tag, checks the states file's checksum, offline Hugging Face cache),
`pace/natcons_score.sbatch`, `pace/natcons_analysis.sbatch`, `pace/natcons_submit.sh` (stages `smoke`, `anchor`,
`strong`, `nolist`, `analysis RUN`; every job `-A coc -q coc-ice --nice=0 --deadline=2026-12-16T21:00:00`; a stage is
never submitted twice, and one resubmission is allowed only after all earlier jobs ended). Output root
`/storage/ice1/2/1/gmat3/research/natcons`. Tests: `tests/research/test_natcons_decision.py` (with the earlier natcons
tests, about 12 seconds in one process).

### 11.5 Power at the archived natural exposure (synthetic responses, real exposure; revised in 3.1)

`scripts/research/natcons_power_decision.py` takes each game's pivotal SFG decisions (verb-restricted label) from the
archived Stage 1b blind yes/no scores, computed by the evaluation's own code (`decision.state_record`), and simulates
only the aware-versus-blind response at them: a net acceptance shift $\Delta$ with a reversal share $r$ among
discordant pairs, or independent draws. Because the no-verifier agent repeats the same failing action in a loop, the
same (game, action) pair recurs (152 SFG candidates are 39 distinct pairs in 22 games), so two response models are
reported: one draw per decision (repeats independent, the optimistic bound) and one draw per (game, action) cluster
(repeats identical, close to the truth because the scores of an action at consecutive near-identical states are highly
correlated). The archive has no stress-candidate scores, so the stress-calibrated common threshold cannot be planned
from it; the natural-calibrated threshold is used for planning and the realised exposure at the common threshold is a
reading of the new run (review M2). Results: `notes/research/natcons_power_decision.json` (400 datasets per row).

| Blind archived model: pivotal decisions, distinct, games | Shift 0.114 (Stage 2), per decision / clustered | Shift 0.275 (Option C), per decision / clustered |
|---|---|---|
| Qwen3-8B: 80, 31, 18 | 35% to 64% / 11% to 14% | 90% to 97% / 47% to 70% |
| Llama-3.1-8B: 57, 24, 17 | 23% to 36% / 4% to 7% | 74% to 88% / 40% to 58% |
| Mistral-7B: 78, 27, 17 | 31% to 61% / 7% to 12% | 89% to 96% / 48% to 67% |

(Ranges over the couplings: independent draws, and $r$ = 0 or 0.05.) At half the Stage 2 shift power is at most 19%
per decision and 4% clustered. **Exposure needed.** Resampling archived games (so the archived spread is kept), the
clustered model with independent draws reaches 80% power at the Stage 2 shift only at about 1,600 games, that is about
290 to 370 distinct pivotal decisions, twelve times the archived population. $E^{\ast}_{\text{distinct}} = 373$ is
set by that rule, which uses no archived contrast; exposure is now a pre-stated **reading** ("exposure sufficient" or
"insufficient"), not a gate, so no model enters or leaves an analysis because of it (review B4, M3).

**Verdict (revised).** On the agents' natural states the representative decision-level P1 is very unlikely to detect a
Stage 2-sized effect (about 10% power with repeats treated as identical) and has roughly even odds for an Option C-sized
one. A representative evaluation informative at the Stage 2 shift would need about 1,600 natural episodes with 20
samples per state; Stage 1b's sampling ran at about one GPU-hour per 34 games, so about 47 GPU-hours of sampling before
any scoring. That is outside any plausible budget before ICE ends. The expected representative reading is therefore
"no decision change detected; bounded by exposure" or "not determined", and is reported as a statement about how rarely
the decision arises, not as evidence that the bias is small. The value of the run is in (i) the stress arm (972
insertions in 118 games, where the decision effect can be estimated precisely), (ii) prediction quality without a
threshold and decision-error rates against the oracle on natural states, and (iii) the cross-model comparison of the
same matched decisions.

### 11.6 Cost (GPU-hours; priors until the smoke measures the rates; revised in 3.1)

Scores per model on the with-list population: 18,150 (12,880 natural, 3,304 stress, 1,966 swapped) for models scored
in full; 6,065 for Llama and Mistral, whose natural-candidate prompts are byte-identical to Stage 1b's, so their natural
scores are taken from the archive (`data/natcons/archived_stage1b_<model>.jsonl.gz`, converted by
`wf/research/natcons/archived_scores.py`) and the run scores their stress candidates plus natural candidates at a
seeded 10% of states as a reproducibility check against the archive (`wf/research/natcons/cost_decision.py`). At the
prior rates (0.18 to 0.23 seconds per score for the 7B to 9B models, from agent-harm's Stage 2 with the same code; 0.35
to 0.40 seconds for the 27B and 31B models on an 80 GB GPU, scaled) plus loading: anchor roster 2.8 GPU-hours (Qwen3-8B
1.1, OLMo-2 1.0, Llama 0.4, Mistral 0.35), stronger roster 5.4 (Qwen3.5-9B 1.3, Qwen3.8-27B 1.9, Gemma-4-31B 2.2), 8.2
for all seven. The smoke (30 states per anchor model on one 48 GB GPU, 0:30; 15 per stronger model on one 80 GB GPU,
0:45; seeded spread of states) is expected to take about 0.45 GPU-hours, hard cap 1.25 by its time limits, and replaces
every prior rate (`python -m wf.research.natcons.smoke_readout runs/smoke`, contrast-blind).

### 11.7 Responses to the open review findings, from the archive

| Finding | Status after revision 3 |
|---|---|
| 3 (exposure population; acceptance as execution) | done: exposure measured on the agents' own candidate lists with the exact rule, per state (11.2) |
| 5 (coupling) | done: reversal share measured, about 0.04; both bounds reported; $E^{\ast}$ from the measured coupling (11.5) |
| 8 (sampling, deduplication, cap) | done: Option C's 20-sample list as archived; k = 3, cap 4 as a sensitivity |
| 15 (dispersion) | done: no dispersion parameter is assumed; per-game counts are resampled from the archive |
| 18 (per-split figures) | the with-list archive has `valid_unseen` only; the no-list figures are per split (11.2); the matched-state evaluation uses the archived split as is |
| 7 (roster and readout without shift sizes) | done for the new roster (format rules); disclosed non-independence for Llama and Mistral |
| 11 (multiplicity) | P1 is one test per anchor model, Holm over the gate-passing anchors; everything else descriptive |
| 12 (error types) | prediction quality without a threshold, attributable decision errors at pivotal states, regret against the oracle, kept separate |

### 11.8 Revision 3.1: response to the pipeline review (`review_natcons_pipeline_2026-12-14.md`, of `ebc6dab`)

Every finding is accepted. Fixed in code and text at the commit that adds this section unless marked otherwise.

| Finding | Response |
|---|---|
| B1 stress fallback executes the inserted take | `choose_stress`: the inserted take is executed only if accepted; otherwise the accepted-only rule runs on the agent's own list with fallback to the agent's greedy proposal; "greedy" in the stress arm is the agent's; test added |
| B2 anchor smoke scores nothing; readout passes anyway | budgets now use an absolute stop time (job start + limit - margin - a load reserve per later model), no equal split; smoke limits 0:30 and 0:45; the readout requires every roster model's G0, run record and states |
| B3 submit guards broken; tag too loose | job id parsed from `stage=X sub=N ID`; submissions (not jobs) counted per stage; one resubmission only when none of the stage's jobs is active; analysis dependency fixed; every stage but the smoke needs a `research-natcons-(design-frozen|deviation)-` tag (also enforced inside the job); the smoke has no analysis stage (only the contrast-blind readout) |
| B4 power overstated; E* spread | clustered response model, archived spread, E* in distinct decisions from a contrast-free rule; 11.5 rewritten; G4 is a reading |
| M1 label composition; "strict" mislabelled | primary SFG restricted to take, move, heat, cool, clean (152 candidates: away from the receptacle 86, hands full 49, not holding 17; verbs move 81, take 53, cool 15, clean 2, heat 1); every SFG outcome is also reported by reason; G2's working positives use the same verbs; 11.1 and 11.2 corrected. **The representative P1 is about location and holding failures, not about "the history shows the object is absent"**; the latter is studied only in the stress arm, whose inserted takes are contents-settled |
| M2 planning and gate thresholds differ | the share of natural SFG accepted by the blind prompt and the exposure at all three thresholds are reported (contrast-blind); 11.5 states that planning exposure does not transfer |
| M3 parameters set knowing contrasts; Llama and Mistral rescoring | the archived P1 analogue is disclosed (11.9); E* now uses no archived contrast and is not a gate; the primary family is the two models whose natural scores are new data (Qwen3-8B plain observation readout, OLMo-2-7B), Holm over those passing G0 and G2; Llama and Mistral are post hoc (archived natural scores, new stress scores, reproducibility sample); the stronger roster is descriptive |
| M4 margin reading automatic; per-episode is not success; channel outside G4; stronger roster readings | "inside the margin" counts only if pivotal decisions per episode are at least twice the margin, else "bounded by exposure"; P1 is also reported with repeats collapsed (distinct actions per game); the per-episode count is stated not to be a success cost; the stronger roster gets its unadjusted p, labelled descriptive |
| M5 load time outside the budget; timing lost | absolute stop time checked between states; the run record is written at start and finished at the end; a progress file with the measured rate every 25 states; margins 300 s (48 GB jobs) and 900 s (80 GB jobs) |
| M6 constraint brackets | added |
| M7 loader safeguards | loading report must show no missing weights, no unexpected ones beyond the spec's allowance (`^mtp\.` for Qwen3.5/3.8), every parameter on the GPU, the pinned revision; exact environment versions checked before loading (serve 4.51.3/2.6.0; serve2 5.23.0/2.14.1, no `kernels`); nested template output normalised; a reply-token check (the template's rendered "Yes"/"No" reply begins with the readout token) is part of G0 and blocking for the stronger roster. Not done: Gemma 4's eager-versus-SDPA agreement check, and Qwen3.8's default of writing empty think blocks into the few-shot replies is kept and disclosed |
| Minor 1 insertions | 972 insertions in 118 games (first state of each arrival) |
| Minor 2 planted check | exact expected value computed per insertion; pass if within three binomial standard deviations plus one |
| Minor 3 oracle constant | plus or minus 10^6 |
| Minor 4 KeyError | union of keys |
| Minor 5 overflow | clamped to -1000 |
| Minor 6 resume | every shard's done markers of the model are honoured; a prompt-hash mismatch under a resumed run stops the job |
| Minor 7 smoke timing | seeded spread of states across games |
| Minor 8 goal-object definition | verb restriction applied to the with-list label and to G2 |
| Minor 9 swap object | Stage 1b's per-state rule, descriptive; stated |
| Minor 10 Holm in power | noted: power is per model at 5%; with Holm over two models the first rejection needs 2.5% |
| Minor 11 no-list | one job per model |
| Minor 12 cache path | every job checks that each pinned snapshot exists in the offline cache before loading |
| Minor 13 notes | handoff corrected; `--nice=0` as the coordinator instructed for this workstream |

### 11.9 Disclosure: the P1 analogue on the archived scores (computed before revision 3.1's choices)

`scripts/research/natcons_archived_p1.py` (output `notes/research/natcons_archived_p1.json`) runs the evaluation's own
analysis on the archived yes/no scores (Qwen3-8B in chat format with the empty think block; Llama-3.1-8B; Mistral-7B).
The P1 analogue under propose-verify at the natural-calibrated threshold, as the total over 134 games of aware-minus-blind
SFG executions: Qwen +3 (3 games), Llama +20 (9 games, sign-flip p = 0.023), Mistral +9 (9 games, p = 0.031); with
repeats collapsed to distinct actions: +2, +3, +2 (none significant). Under the trust-the-model rule (argmax) the totals
are +18, +38 and +20. All decision errors (every failing execution, which includes the any-task rejection of working
actions): Qwen +63 (p = 0.0001), Llama +34, Mistral +39. Blind discrimination (G2, verb-restricted): 0.77, 0.62 and
0.71, so Llama and Mistral's archived yes/no blind readouts would fail G2. These numbers were visible before the
choices of 11.8 were made; the choices that could have used them (roster, primary family, E*, reading rules) are fixed
by the stated rules, and Llama and Mistral are outside the primary family.

### 11.10 Smoke of 14 December (`research-natcons-smoke-2026-12-14c`, 516be04) and the node-local weights fix

Read contrast-blind from the run records (no aware-minus-blind quantity was computed). Anchor job 7751433 (H200,
5 min 14 s): Qwen3-8B, OLMo-2-7B, Llama-3.1-8B and Mistral-7B each passed G0 (single readout tokens, reply-token check,
blind query free of the task line, finite first scores), scored 30 states (192, 192, 48 and 48 scores; none null), at
0.040 to 0.043 seconds per score, about five times faster than the prior on this GPU type. Stronger job 7751434 failed
before scoring: the shared offline cache holds only config and tokenizer files for Qwen3.5-9B, Qwen3.8-27B and
Gemma-4-31B. Fix (no other change): serve2 models are now downloaded at the start of their slot to node-local disk,
with a free-space check and a SHA-256 check of every file against the committed wave B manifests
(`wf/research/natcons/weights.py`, copied from the LS study's copy of wave B's tool; `weights_manifests/`), one job per
stronger model with the download inside its time limit; anchors stay offline on the shared cache.
