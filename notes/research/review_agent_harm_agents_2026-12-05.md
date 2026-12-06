# Review of the agent-harm design: planning and agents (2026-12-05)

**Reviewed:** `notes/research/agent_harm_design.md` at commit `ad24682` (branch `research/agent-harm`, "design draft,
before review"), and `scripts/research/agent_harm_exposure_dry.py`. **Read for context:** `notes/rq3_results.md`,
`notes/realwm_50_results.md`, `notes/optionc_results.md`, `notes/decisionsim_agent_exposure.md` (with the Stage 1b
summary it carries), `notes/research/D_exposure_design.md` on `research/D-exposure` (gate result section),
`wf/scoring/prompts.py` (`agent_react_messages`) and the `steps_when_won_mean` fields of `notes/optionc_metrics.json`.
No model was run and no data outside the repository was read. The reviewer did not take part in the design's
development. Nothing in the design note was edited.

**Role.** Adversarial reviewer for planning and agents: is the planner a fair representative of how agents use world
models, is aware-versus-blind the right comparison, and what would a sceptical agents researcher reject.

**Classes.** *Blocking*: must be resolved before the freeze, because otherwise the study either predictably cannot
run as specified or its main claim would not survive review. *Should-fix*: weakens a reading or wastes budget, fix
before the freeze if at all possible. *Minor*: clarity, bookkeeping or small risks.

## 0. Overall assessment

The design is careful in the ways the project has learned to be careful: common random numbers through the cache, an
oracle and a no-planner arm, matched-state scoring on identical states, false successes and false failures counted
separately, a model-free exposure check before any score, planted-effect tests, and an honest "cannot show" section.
The audit in section 2 is a fair reading of why the earlier agent studies were null.

The difficulty is the step from "the earlier studies had too little exposure" to the planner chosen to fix that. The
planner raises exposure by construction: it asks the world model, at every receptacle, whether the goal object can be
taken there, including receptacles whose contents the history (and the planner's own belief tracker) already lists
without the goal object; it then executes any shortcut the model accepts ahead of the policy, at an untuned fixed
threshold, for a policy that has been weakened by removing the admissible list. Each of these choices can be defended
alone. Together, a sceptical reader will see a planner built so that a world model's optimism about goal-object actions
must turn into wasted steps, and will read a harm result as "a planner that asks an LLM what it already knows, and
trusts the answer above its own policy, is hurt when the LLM is optimistic". That reading is correct, but it is not
"the goal bias matters for agents".

There is also a structural point that the design does not state and that changes what the main contrast measures
(finding B1): in this planner almost every candidate acts on the goal object, so the goal effect behaves like a
uniform shift of all candidate scores, which is equivalent to moving the threshold. At a fixed, untuned threshold the
aware-versus-blind contrast then mostly measures calibration relative to an arbitrary cutoff, which a practitioner
removes by tuning the threshold on held-out data. The substantive consequence of the RQ2 finding for an agent is the
loss of discrimination (Llama-3.1-8B's AUC falling from 0.87 to 0.77), and the design has no arm that isolates it.

Finally, existing scores already predict that the competence gate will remove most of the model roster (finding C1),
which would leave Qwen3-8B with the yes/no readout, the configuration in which earlier studies found the task's effect
to run through any-task rejection rather than naming the object.

My recommendation is to keep the study but change three things before the freeze: add a SayCan-faithful decision rule
(product of usefulness and affordance, no threshold) or per-arm calibrated thresholds, so that harm is measured at a
matched operating point; move all offline fitting (competence, the debiasing constant, thresholds, exposure) onto the
no-list agent's own states with cross-fitting between the two game splits; and check the competence gate against the
existing Stage 1b and Option C scores now, so that the realised design is known before GPU time is spent. A short
sections-by-section list follows; section 6 tabulates every finding.

## 1. External validity

### A1 (blocking for the claims as written). The decision rule is not a published planner, and "aware" is not shown to be the deployed configuration

The design calls its planner "the affordance half of a SayCan-style system with a prompted world model as the
affordance" (section 4.2) and the aware arm "the deployed configuration" (section 4.4). Both claims need qualification.

SayCan (Ahn et al., 2022) does score every skill in its library at every step, so a high exposure is in that sense
natural: an affordance function is asked about "pick up the apple" whether or not an apple is present. But SayCan
differs from this planner in three ways that matter here. First, it selects the skill with the highest product of the
language model's usefulness score and the affordance score; there is no threshold and no lexicographic priority of
goal actions over the policy's choice. Second, the affordance in SayCan is a value function conditioned on the skill
and the observation, not on the high-level instruction. SayCan's factorisation is deliberately task-free on the
affordance side: its affordance corresponds to this design's *blind* arm, and the task enters only through the
usefulness term. Third, SayCan's affordance is learned and calibrated against real outcomes, which a prompted model is
not.

So the aware arm is not "the deployed configuration" of SayCan; it is a naive prompting of an affordance model. Whether
it is the deployed configuration of the imagination planners cited in section 3 depends on whether their world-model
call receives the task. That is checkable from released prompts and code and should be checked, because it decides
whether the study's comparison is "what practitioners do against a safer alternative" or "a mistake against what
practitioners already do".

The planner also adds choices that no cited system makes. It queries the world model about candidates that its own
belief tracker already refutes: the tracker records each receptacle's last-seen contents, and the dry run's 49% are
exactly the states where that record lacks the goal object. It gives an accepted shortcut absolute priority over the
policy. And it pairs this with a policy weakened by removing the admissible list, which in D's measurement made about a
third of replies fail and 13.4% malformed.

**Fixes.**

1. Implement SayCan's actual rule as the primary decision rule, or as a co-primary next to the threshold rule. The
   skill set at a step is the shortcut candidates together with the policy's greedy proposal. Usefulness is the
   policy's own log-probability of each action string given its prompt (one prefix-cached forward pass per candidate,
   the same cost class as a world-model score). The executed action maximises the sum of the log-usefulness and the
   log-affordance. The rule has no threshold, it is the published algorithm, its exposure is as high as the current
   planner's, and the policy's usefulness term already favours goal-object actions because the task names them, so the
   route from world-model optimism to a wrong choice is exactly the one the design wants to test. Keep the current
   threshold rule as a labelled secondary, the "shortcut-priority stress test".
2. Add a short table that says, for SayCan, WebDreamer, the world-model-augmented web agent, RAP, LLM-MCTS and
   DreamGym, whether the world-model or affordance call receives the task, quoting the released prompt or code. Reword
   "deployed configuration" to match what the table shows.
3. Reframe the core study's claim in sections 1, 7.3 and 10 as a stress test. A null result here is strong evidence,
   because this planner gives the bias every opportunity. A harm result generalises only to planners that ask a
   task-conditioned world model about goal actions and act on its answer ahead of the policy. Section 10 already says
   part of this; the headline question in section 1 does not.

### A2 (should-fix). The 49% exposure is not comparable with the earlier 4.3% to 4.5%

The earlier figures count states at which the *policy proposed* a history-determined goal-object failure; the 49%
counts states at which the *planner offers* one. The first is a property of the agent, the second a property of the
candidate generator. The table in section 2.1 and the defence in section 10 ("its exposure is natural for this
decision") present them as the same quantity. They should be labelled as different quantities, and the defence should
rest on the SayCan argument (affordances are scored for every skill), not on a numerical contrast with the earlier
studies.

### A3 (should-fix). Which realistic designs would be more convincing, and what fits before 17 December

In order of how much a sceptical agents reader would credit them:

- **SayCan's product rule** (A1, fix 1). Same cost as the core loop, since usefulness scores are first-token-like
  passes on prefix-cached prompts. For one world model, aware and blind on 134 games, about 2 to 5 GPU-hours, judging by
  Option C's observation run (0.32 to 0.50 seconds per step with policy and verifier on one L40S).
- **One-step imagination lookahead (WebDreamer-lite).** At each step the policy samples k = 3 candidates; the skill set
  is those candidates together with the shortcut candidates; the world model *generates* each candidate's next
  observation (at most 40 tokens, batched); a programmatic progress value (does the imagined observation complete the
  next subgoal?) picks the action. This is the published imagination pattern, uses the readout realwm_50 found most
  optimistic, and does not need the hand-set threshold. With batching of the k generations, roughly 1.5 to 3 seconds
  per step, so 6,700 steps (134 games, two arms, about 25 steps) is about 3 to 6 GPU-hours for Qwen3-8B. Feasible if
  it replaces lower-value arms (E7).
- **Multi-step lookahead, tree search, synthetic experience.** Section 9 is right that these are where compounding
  should bite, and right that they do not fit: a depth-2 lookahead multiplies policy and generation calls by the
  branching factor at every depth, and DreamGym-style training needs trajectory generation plus fine-tuning and
  evaluation. None of these is realistic by 17 December with about 40 GPU-hours and the implementation still to be
  written.

Of these, the product rule is the one change I would insist on. The one-step generative lookahead is the best use of
the remaining budget if the generative readout's blind arm passes a sensible competence check (E4 suggests it may not,
which would itself be a finding about imagination planners).

### A4 (should-fix). The planner gives the task no legitimate role, so "help" cannot mean what section 7.3 says

At the current location, ALFWorld settles almost every shortcut from the history. An open receptacle lists its
contents on arrival, a closed one cannot be taken from, and put, clean, heat and cool depend only on what the agent
holds and where it stands. The task line therefore carries no legitimate information about these outcomes. If the
aware arm "helps", that can only be the same optimism landing on working shortcuts that the blind model wrongly
rejects (Option C saw exactly this: the task raised acceptance of working goal-object proposals from 90.0% to 96.8%).
Section 7.3's row "Help: the task's legitimate information outweighs the false successes" should be reworded
accordingly, and the debiased arm's purpose ("keeping the task's other information", section 4.4) has no content in
this planner.

The decision where the task *is* legitimately informative is search: which unopened receptacle is most likely to hold
the goal object. LLM-MCTS uses the language model's commonsense prior over object locations in exactly this way. If the
study wants to weigh harm against benefit, the cheap version is offline: at the no-list agent's states, ask the world
model, aware and blind, whether opening each unopened receptacle will reveal the goal object, and score the ranking
against the true locations. That measures legitimate goal use and goal optimism (predicting the object inside
receptacles already seen without it) on the same decision.

## 2. Causal identification of the aware-versus-blind contrast

### B1 (blocking). In this planner the goal effect is close to a threshold change, so a fixed threshold confounds calibration with discrimination

Every shortcut candidate except `use desklamp j` acts on the goal object (`take O`, `clean|heat|cool O`, `put O`). If
the task's effect on a candidate's log-odds were a constant shift $\delta$, then for every candidate

$$
\sigma\bigl(L^{\text{blind}}(a) + \delta\bigr) > \tau \iff L^{\text{blind}}(a) > \operatorname{logit}(\tau) - \delta ,
$$

so the aware planner would be the blind planner with its threshold lowered by $\delta$ nats. In that idealised case
the aware-minus-blind contrast at $\tau = 0.5$ measures only where each arm's scores sit relative to an arbitrary
cutoff, and a practitioner who tunes $\tau$ on held-out labelled states for whichever prompt they use removes the harm
completely. The design's own arms make this visible: the planted arm is exactly the blind planner at threshold
$\operatorname{logit}(\tau) - \delta$, and the debiased arm is the aware planner at threshold
$\operatorname{logit}(\tau) + \hat\delta_m$. The planted dose curve is therefore the blind model's operating curve
traced in the loop, not a model of the bias.

The task's real effect is not a constant shift. RQ2 shows it lowers discrimination (Llama-3.1-8B, AUC 0.87 to 0.77),
which means the shift differs between working and failing candidates. That part cannot be removed by any threshold,
and it is the part that says something about world models rather than about prompt calibration. The current design
mixes the two and has no arm that isolates the second.

The claim in sections 4.2 and 10 that the fixed threshold is "conservative" is also unsupported. For an optimistic
readout (the plain-text observation readout accepted 62.7% of failing step-0 candidates even task-blind, Option C
section 10.3) a threshold of 0.5 admits many failures in both arms; whether that inflates or deflates the *difference*
depends on where the two score distributions sit, which is unknown before Stage 2.

**Fixes.**

1. Add a matched-operating-point contrast as co-primary. For each arm, choose $\tau$ on held-out labelled states
   (cross-fitted, B3) to meet one fixed target, for example the same acceptance rate of history-determined failing
   shortcuts (10%) or the threshold that maximises expected steps saved, and run "aware, calibrated" against "blind,
   calibrated". Harm here is harm a practitioner cannot tune away. Alternatively, the SayCan product rule (A1) avoids
   the threshold altogether, and both fixes can share the same loop runs if budget is short.
2. Offline, report per arm the ROC on shortcut candidates and the aware-minus-blind AUC difference with its game
   interval. It is threshold-free and the right decision-level summary of discrimination loss.
3. State the decomposition explicitly in section 4.5: total harm at $\tau = 0.5$ equals a calibration part (the harm
   the debiased or calibrated arm removes) plus a discrimination part (the harm that remains at a matched operating
   point). Keep $\tau = 0.5$ as the untuned condition and delete the "conservative" claim.

### B2 (should-fix). Comparing the aware arm with the planted curve at the mean shift is not a valid attribution test

Section 4.5 reads "if the aware arm is worse or better than planted at $\hat\delta_m$, other effects of the task line
(any-task rejection, legitimate goal use) contribute". By B1, the aware arm differs from blind-plus-$\hat\delta_m$
also because the real shift is heterogeneous and depends on the true outcome, so a gap between them is the
discrimination effect itself, not evidence for other channels. A mean shift is also a poor summary if the shift is
heavy-tailed: the mean over-corrects most candidates and under-corrects a few.

**Fixes.** Replace the comparison at $\hat\delta_m$ with a *uniform-shift-equivalent* $\delta^{\ast}$: the planted
shift at which the blind planner accepts history-determined failing shortcuts as often as the aware one does (computed
offline). The residual, aware against blind-plus-$\delta^{\ast}$ on *working* shortcuts, is then the outcome-dependent
part of the shift. Set the planted loop levels relative to the measured shift (for example $\hat\delta_m/2$,
$\hat\delta_m$ and $2\hat\delta_m$) rather than 2 and 4 nats. On the evidence so far Qwen3-8B's first-token naming
shift is about 1.1 to 1.7 nats in plain text (Option C section 10.3, RQ2's 1.07), so 4 nats is far outside the
realistic range. Define in section 4.4 whether $\hat\delta_m$ is a mean over all shortcut candidates (label-free) or
over determined failures only (uses replay labels; see B3).

The in-loop planted pipeline check (section 7.4) requires the 4-nat arm, which is second-to-last in the drop order of
section 5. Either move it up or run the check on whichever planted level is guaranteed to run.

### B3 (should-fix). All offline fitting is in-sample and on the wrong population

The competence gate, $\hat\delta_m$, the threshold sweep and the exposure gate are all computed on D's 2,973 states.
These are states of the agent *with* the admissible list, drawn from the same 134 `valid_unseen` games on which the
loop is evaluated. No loop outcome leaks into the debiased arm, which answers the question asked: its constant uses no
aware-arm result. But if $\hat\delta_m$ is computed on determined failures, it uses replay labels from the evaluation
games, and in every case it is fitted on a different agent's state distribution.

**Fix.** Reorder the stages: run Stage 3 (no planner and oracle, model-free, 274 games) first, score the shortcut
candidates at those no-list states offline, and fit everything there with cross-fitting: parameters used in the
`valid_unseen` loop come from the `valid_seen` no-planner states and vice versa. This is the correct population, it
removes the in-sample concern, and it costs only reordering (the Stage 3 states replace D's states for Stage 2; D's
states can remain a descriptive comparison).

### B4 (should-fix). The attribution arms will very likely return "not separable", and one label contradicts the project's own finding

In this planner every candidate is a real-goal action. A world model told to put away a different object rejects the
real task's progress steps: in Option C the swapped prompt accepted working real-goal proposals 19.0 points (yes/no,
accepted-only) and 24.6 points (argmax) less often than the aware prompt. Here those actions are the whole candidate
set, so the obstruction check will very likely fire and the swapped loop arm will return "not separable" after
costing 125 games. Decision-level attribution at matched states (already in the design) has no such problem.

The label "attributable to naming the object" also conflicts with the project's RQ2 decomposition, in which an
object-free description of the goal kept most of the effect (meaning, not naming). Something like "attributable to the
task concerning this object" is accurate. And "explore the room" is not "any concrete task"; label the neutral contrast
"any task line".

**Fix.** Drop the swapped *loop* arm, keep swapped and neutral in matched-state scoring and offline, and use the freed
budget for the calibrated or product-rule arms (B1, A1). Relabel as above.

### B5 (minor). "Blind" is task-line-blind, not goal-blind, and its leakage differs by arm

The world model reads the history, which contains every executed goal-directed action, including the planner's own
shortcut attempts on the goal object. The blind arm therefore learns the goal object as the episode proceeds, and it
learns it faster in episodes with more shortcut attempts, which differ by arm. This dilutes the contrast and makes its
dilution arm-dependent. Report, per arm and step, how many executed actions in the history name the goal object, and
add matched-state scoring on blind episodes as well as aware ones, so the decision-level comparison is not computed
only on states the aware arm selected.

## 3. Gates

### C1 (blocking). The competence gate will predictably remove most of the roster

The competence gate requires, on the blind arm at threshold 0.5, at most 30% of history-determined failing shortcut
candidates accepted and at least 50% of working ones accepted. Existing scores bear on every model in the roster:

- **Llama-3.1-8B, yes/no.** On Stage 1b's regime candidates at the same 2,973 states (failures on the task's object
  that the history determines, the closest existing analogue of failing shortcuts), the blind prompt accepted 58.6%
  (`decisionsim_agent_exposure.md`, section 2).
- **Llama-3.1-8B, observation readout.** Its blind arm accepted every failing step-0 candidate in Option C's step-0
  check, which is why that readout was judged not competent there.
- **Mistral-7B-v0.3, the first replacement.** It accepted 98% of all candidates under either prompt in Stage 1b
  ("blanket acceptance").
- **Qwen3-8B, observation readout in plain text.** Task-blind, it accepted 62.7% of the failing step-0 candidates
  (Option C section 10.3), although its AUC stayed 1.00.
- **Qwen3-8B, yes/no.** It probably passes (20.7% of regime candidates accepted blind, chat format), but this is the
  readout whose task effect ran through any-task rejection in Stage 1b and Option C. In plain text the real task still
  cut acceptance of working first moves from 99.3% to 27.6%.

None of these is the exact gate population (different candidates, and in places a different format), so they are
indications, not results. But they agree, and the most likely realised design is Qwen3-8B with the yes/no readout
alone, whose aware-minus-blind contrast earlier studies could not attribute to the goal object. That should be known
before the freeze, not discovered at Stage 2.

**Fixes.** Compute a provisional gate now, on CPU, from the saved Stage 1b scores (regime candidates against working
candidates at the 2,973 states) and the Option C plain-text step-0 rescoring, and write the expected roster into the
design. More importantly, the 30% and 50% conditions at a fixed threshold are the wrong competence criterion once
thresholds are calibrated (B1). With calibrated thresholds, competence is the threshold-free AUC on shortcut candidates
together with the existence of a threshold that meets the target on held-out states. That keeps a model like Llama,
which discriminates but sits on the wrong side of 0.5, in the study, and it is how a practitioner would judge an
affordance model.

### C2 (should-fix). The gate is correlated with the effect, and the readout fallback changes the expected sign

A model passes the current gate when its blind scores sit well away from the threshold on both sides. Those are the
models least likely to have decisions flipped by a task shift (Qwen3-8B changes 0.2% of yes/no answers). A model
whose blind scores straddle the threshold, which is where a task shift flips decisions, is the model the gate removes.
The gate is therefore biased against finding harm, which is the safe direction, but it should be said. The readout
fallback matters more. The observation readout's task effect is to accept more, which predicts false successes; Qwen's
yes/no task effect is to reject more, which predicts false failures and possibly "help" against blind. A gate that
picks the readout from blind-arm competence thus also picks the expected sign of the primary contrast.

**Fixes.** Report the offline decision-level results for every model and readout, including those the gate removes,
so the loop's model selection can be seen. Fix now which readout each primary model uses in the loop, and treat a
fallback as a change of question that is reported as such. With calibrated thresholds most of this goes away.

### C3 (should-fix). The exposure gate cannot fail and is measured on the wrong agent

The dry run gives 49% against a 20% gate. The states come from the agent *with* the list, and the loop's agent has no
list and is steered by the planner. The gate is therefore decorative. Compute it on the no-planner arm's own episodes
at Stage 3, or drop it. The dry-run parser also has three small problems that bias the numbers in known directions:

- the `INS` pattern is defined but never used, so arriving at an already-open container does not refresh its contents;
- closed receptacles are counted as "contents unknown" (20.4%), although taking from a closed receptacle is itself a
  history-determined failure, so determined-failure exposure is understated;
- a take is counted as feasible when the goal object is present, even if the agent's hands are full, so feasible
  exposure is overstated.

None of these changes the conclusion that exposure is high; they should be fixed before the number is quoted as a
measurement.

### C4 (should-fix). The success floor is likely to bind, and success is underpowered anyway

The no-list agent's closed-loop success is unmeasured. D found 32.2% of its replies failing and 13.4% malformed (49%
malformed in D's smoke games). A no-planner success between 15% and 30% is plausible. Above the 15% floor, success
remains the primary although it is weakly powered there (D2). Decide now, before any data, that the episode score $S$
is co-primary with success, rather than letting the floor switch the primary.

### C5 (should-fix). Make "no one would deploy it" a pre-registered rule

Section 10 says that if the blind planner is worse than no planner the note "will read the contrast accordingly". Make
that a rule with numbers that reads no aware outcome. For example: the planner is "deployable" if the blind arm's
success is not more than 5 points below the no-planner arm and the oracle arm's success is at least 3 points above it.
If either fails, the aware-minus-blind contrast is reported as a stress-test result only. The oracle-minus-none gap is
also worth predicting now. The planner's shortcuts are well-formed commands, so part of any oracle gain will be the
repair of the no-list policy's malformed `put` and `take` commands rather than feasibility judgement, which is worth
separating in the decomposition.

### C6 (minor). Say what happens when the in-loop planted check fails

"The pipeline is investigated" should become a rule: stop, log a deviation, and do not read aware arms until the
check passes or the deviation is recorded. The check is mechanical (it tests that a threshold shift reaches the loop),
which is fine for plumbing but should not be described as evidence about the bias.

## 4. Outcome measures and power

### D1 (should-fix). The costly-failure rescoring is mostly a restatement of failure counts, and it opens forking paths

The rescoring counts an episode as won if it is won before the step count plus $(c-1)$ times the number of failed
actions exceeds 30. Its difference between arms is a deterministic function of the difference in failing actions
together with each win's slack. Since the aware arm executes more failing shortcuts more or less by construction under
an optimistic readout, the costly-failure success will be lower almost automatically. It is not independent evidence,
and it is not a model of costly environments either: there the agent's later trajectory would differ after a costly
failure. With success, $S$, failing actions, failing shortcuts and two costly variants, there are six routes to a harm
headline. Section 7.3's row "harm only under costly failures" makes one of them a reading.

**Fixes.** Replace the costly-failure readings with one descriptive curve. Better still, use the exact *budget curve*:
success within the first $B$ steps for $B$ in 15, 20, 25 and 30, computed by truncating the logged episodes. That is
exact if the policy's prompt does not reveal the step count or cap, and it shows directly where wasted steps begin to
cost wins. Remove the "harm only under costly failures" row from section 7.3 or mark it descriptive. Name one outcome
that carries the claim "the bias reaches decisions" (failing shortcuts executed per episode) and keep success as the
claim "it costs the agent".

### D2 (should-fix). The expected success effect is below the detectable difference; say so in advance

For game-paired outcomes in $\{-1, 0, 1\}$ the design's approximation is

$$
\operatorname{SE}(\Delta^m) \approx \sqrt{q/G},
$$

where $q$ is the share of games whose success differs between arms and $G$ the number of games. Under this planner
the aware and blind arms will diverge early in most games (in Option C's argmax run, which also changed early
decisions, the arms first differed at a median step index of 1). That makes $q$ of 0.3 to 0.5 plausible, which gives
detectable differences of about 9 to 11 points on 274 games (the design's own table). The expected effect is much
smaller. In the with-list agent's runs, won episodes took about 13 steps on average (`steps_when_won_mean` 12.96 to
13.47 in `optionc_metrics.json`), leaving about 17 steps of slack under the 30-step cap. Two or three extra wasted steps
then flip only the wins that finish near the cap. As a rough guide, the success cost of $k$ extra wasted steps is

$$
\Delta_{\text{success}} \approx -\Pr\bigl(\text{won and } 30 - s_{\text{win}} < k\bigr),
$$

where $s_{\text{win}}$ is the step at which a won episode ends.

**Fixes.** After Stage 3, compute this prediction from the no-planner arm's distribution of winning steps and the
offline flip rates, and write it into the design before any world-model arm runs. The likely outcome is "no reliable
difference" with an interval of about plus or minus 10 points, and the note should say in advance that this is what
it expects. Make $S$ co-primary (C4) and make failing shortcuts per episode the key secondary that carries the
decision-level claim.

### D3 (should-fix). The failing-action power borrows a standard error from a very different regime

The standard error of 0.42 failing actions per episode comes from Option C's yes/no run, in which aware and blind
episodes rarely diverged. Here they diverge early, and after divergence the no-list policy's own failures (about a
third of replies) add variance unrelated to the world model. Base the power statement on failing *shortcuts* (the
planner's own executed failures, whose variance the offline flip rates predict) and update it from the smoke run and
the no-planner arm.

### D4 (minor). Label candidates from the environment instead of by replay

ALFWorld returns its admissible-command list at every state. Logging it at each loop step, never showing it to the
policy, labels every scored shortcut exactly and at no cost, gives the oracle arm without replay, and removes most of
the 15 to 40 CPU-hours of labelling. Check it against replay on a sample before relying on it.

### D5 (minor). Pin the GPU type

Option C showed that a change of GPU type moves scores by a few tenths of a nat and flips 6 (Qwen) to 36 (Llama) of
3,867 accept/reject calls (section 3.1). With a threshold rule this matters for near-threshold calls. Constrain loop
jobs to L40S, record the GPU per step, and report the share of decisions within 1/8 nat of the threshold.

## 5. Missing threats

### E1 (should-fix). Policy–planner interaction

I checked `agent_react_messages`: the history renders only observations and actions, no thoughts, so a planner action
looks like any other action and RQ3's kept-prediction format artefact cannot arise. Two interactions remain. First,
in-context imitation: every failed shortcut adds a line like "take apple 1 from countertop 1 / Nothing happens." to the
policy's history. The aware arm adds more of them, and the policy may start proposing such actions itself. Second, plan
disruption: after a successful shortcut the policy holds an object it did not decide to take and must re-orient. Both
are genuine deployment harms, but they are channels through the policy, not the world model's decisions. The
decomposition should report, per arm, the policy's own failing proposals by type and, specifically, policy-proposed
history-determined goal-object failures after the first failed shortcut.

### E2 (should-fix). The no-retry rule is per candidate and is not conservative

Up to three instance candidates are offered per arrival, and only the executed-and-failed candidate is withheld. One
arrival can therefore cost three steps (`take O 1`, then `take O 2`, then `take O 3`). Re-arrivals re-offer the same
determined failure. The no-list agent loops between receptacles (D's `go to` loops), so harm then scales with a
property of the policy. A planner with memory would not retry an action that failed at a receptacle whose observed
contents have not changed.

**Fixes.** Allow one shortcut attempt per subgoal per arrival, and allow a retry after re-arrival only if the
receptacle's observed contents changed. Keep the current rule as a sensitivity analysis, and report re-arrival retries
separately. Remove "biases the study against finding harm" unless it is shown.

### E3 (should-fix). Threshold 0.5

Covered by B1: the value is arbitrary, its direction of bias on the difference is unknown, and the per-arm calibrated
or product-rule decision is the version a reviewer will accept. The offline threshold sweep should be reported as
paired aware and blind curves, with the matched-operating-point difference marked.

### E4 (should-fix). The comparison with realwm_50 is not like for like

Section 2.2(h) and section 6 use realwm_50's 84% false-success rate and its "about three directional errors per
episode" as an anchor for the generative arms. The conditions differ in every respect that matters:

- the realwm_50 agent had the admissible list;
- its errors were on the agent's own proposals, which are mostly not history-determined goal-object failures (in D,
  3.3% of replies were vulnerable);
- its world model ran in the agent's chat format;
- it had no blind arm;
- it ran on a 50-game subset;
- its error counts cover every step, not shortcut candidates.

So it cannot predict that "the generative arms should see more", and it says nothing about the aware-minus-blind
difference. What it does suggest is that the generative blind arm will fail any competence check that limits accepted
failures: a model that predicts success for 84% of failing actions regardless will accept determined failures too.
Budget the generative loop arms as probably gated out, or use the generative readout in the one-step lookahead (A3),
where a gated-out result is itself a statement about imagination planners. Also define the gate for a binary readout
(AUC reduces to balanced accuracy; the first-token-mass condition does not apply).

### E5 (minor). Planner validation criterion

"Agree with the expert's next goal action at 98% of steps" is ambiguous, because most expert steps are `go to` or
`open`. Define it as: at steps where the expert executes a subgoal action, the parser's candidate set contains it; and
at the other steps, the parser does not propose a subgoal the expert has already completed.

### E6 (minor). Define "acts on the goal object"

The planted and debiased arms depend on this indicator. Say whether `put O in R` counts through O, R or both, whether
`use desklamp` counts (the desklamp is named in the task but is not the object), and that appliances in
`clean|heat|cool` do not.

### E7 (should-fix). Compute and calendar

The upper estimate (48 GPU-hours) exceeds the roughly 40 available, and the implementation draws on code from four
branches (`research/C-ladder`, `optionc`, `research/D-exposure`, `research/A-natural`) by 8 December. Set a hard total
cap and reorder the drop order by information value:

1. aware and blind on `valid_unseen` for each model that passes the gate;
2. the calibrated-threshold or product-rule pair (B1, A1);
3. the debiased arm (with B1 it becomes the "calibration removes it?" test and is among the most informative arms;
   it is currently near the end);
4. aware and blind on `valid_seen`;
5. one planted level at the measured shift;
6. neutral;
7. one-step generative lookahead, if its blind arm is competent.

Drop the swapped loop arm (B4) and the Gemma-2-9B loop.

### E8 (minor). Citations

CALICO is cited from its abstract only, and Qwen-AgentWorld and DreamGym were not checked by this review. Verify
them before any external use.

## 6. Findings by class

| ID | Class | Finding (short) | Fix (short) |
|---|---|---|---|
| A1 | blocking (claims) | Planner is not SayCan: threshold priority over policy, task in the affordance prompt, queries already-refuted candidates | Add SayCan product rule; tabulate whether published systems pass the task to the world model; reframe as stress test |
| B1 | blocking | Goal effect is nearly a threshold shift here; fixed 0.5 mixes calibration with discrimination | Matched-operating-point (calibrated) arms or product rule; AUC difference offline; state decomposition |
| C1 | blocking | Existing scores predict the competence gate removes Llama, Mistral and Qwen's observation readout | Provisional gate from saved scores now; competence by AUC plus calibrated threshold |
| A2 | should-fix | 49% and 4.3% measure different things | Relabel; defend exposure via SayCan, not the contrast |
| A3 | should-fix | More convincing designs | Product rule (cheap); one-step generative lookahead (3 to 6 GPU-h); deeper search not feasible |
| A4 | should-fix | Task has no legitimate role at the current location; "help" mislabelled | Reword; optional offline "where to search" ranking |
| B2 | should-fix | Planted curve at the mean shift is not an attribution test; 4 nats unrealistic; check needs a late-dropped arm | Uniform-shift-equivalent shift; levels relative to the measured shift; fix check order |
| B3 | should-fix | Offline fitting in-sample and on the with-list agent | Run Stage 3 first; fit on no-list states; cross-fit splits |
| B4 | should-fix | Swapped loop arm predictably obstructs; "naming" label conflicts with RQ2 | Drop swapped loop arm; relabel |
| C2 | should-fix | Gate correlated with effect; readout fallback flips expected sign | Report gated-out models; fix readouts now |
| C3 | should-fix | Exposure gate cannot fail, wrong population; dry-run parser issues | Compute on the no-planner arm; fix parser |
| C4 | should-fix | Floor likely near-binding; success underpowered | Score S co-primary now |
| C5 | should-fix | "No one would deploy it" not a rule | Pre-registered deployability rule from blind, oracle, none |
| D1 | should-fix | Costly-failure rescoring is mechanical and adds forking paths | Budget-truncation curve, descriptive; one outcome per claim |
| D2 | should-fix | Expected success effect far below detectable | Predict from slack after Stage 3; S co-primary |
| D3 | should-fix | Failing-action SE borrowed from a non-diverging regime | Power on failing shortcuts; update from smoke |
| E1 | should-fix | Policy imitation and plan disruption | Decompose policy-originated failures per arm |
| E2 | should-fix | No-retry per candidate; up to three failures per arrival; re-arrival loops | One attempt per subgoal per arrival; retry only on changed contents |
| E3 | should-fix | Threshold 0.5 not shown conservative | As B1 |
| E4 | should-fix | realwm_50 not comparable; generative arm likely gated out | Use only qualitatively; define binary-readout gate |
| E7 | should-fix | Budget above 40 GPU-h; drop order not by value | Hard cap; reorder; drop swapped loop and Gemma loop |
| B5 | minor | Blind is not goal-blind; leakage arm-dependent | Report goal mentions; matched scoring on blind episodes |
| C6 | minor | Planted-check failure rule vague | Stop and log a deviation |
| D4 | minor | Replay labelling costly | Log admissible list for labels |
| D5 | minor | GPU-type flips near threshold | Pin L40S; report near-threshold share |
| E5 | minor | Planner validation criterion ambiguous | Define on subgoal steps |
| E6 | minor | Goal-object indicator undefined for R and desklamp | Define |
| E8 | minor | Unverified citations | Verify before external use |

## 7. Answers to the questions posed

**Is the core planner realistic, and would a sceptic accept harm here?** It is a plausible simplification of an
affordance-gated planner, but its threshold priority, its task-conditioned affordance and its weakened policy make it a
stress test, not a representative. A sceptic would accept "the bias reaches this planner's decisions" (failing
shortcuts up at matched states), and would accept "it costs the agent" only if the harm survives a matched operating
point or SayCan's product rule. A null here would be strongly informative.

**Does the debiased arm leak outcome information?** Not from the loop. Its constant is fitted offline, but on the same
games, possibly with replay labels, and on another agent's states. Cross-fit it on the no-list agent's states. In this
planner the debiased arm is the aware arm with a raised threshold, which makes it the calibration test, not a test of
"keeping the task's other information".

**Is the planted dose curve sound?** It is sound as plumbing and as the blind model's operating curve, but not as a
model of the bias, because the real shift depends on the true outcome. Compare at a uniform-shift-equivalent shift,
and set the levels relative to the measured shift.

**Can a gate be gamed or correlated with the effect?** The gates are rule-based and read no aware outcome, so gaming
is unlikely. But the competence gate is correlated with the effect (it removes the models whose decisions a shift would
flip), its readout fallback changes the expected sign, existing scores predict that it removes most of the roster, and
the exposure gate cannot fail.

**Outcomes and power.** The costly-failure rescoring is largely a mechanical restatement of failure counts. Success is
very likely underpowered for the effect wasted steps can cause, given about 17 steps of slack. Make the score $S$
co-primary and predict the success effect from the no-planner arm before any world-model arm runs.

**Missing threats.** Policy imitation of failed shortcuts; per-candidate retries (up to three failures per arrival);
re-arrival loops tied to the policy; the untuned threshold; GPU-type flips near the threshold; and a realwm_50 anchor
that is not like for like.
