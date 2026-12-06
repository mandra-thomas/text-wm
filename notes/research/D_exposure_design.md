# Workstream D: exposure without the admissible list, and best-of-k selection (design, 2026-12-03)

**Status.** Exploratory. Written and committed before any data of this workstream existed: no reply has been sampled
without the admissible list, no candidate labelled and no verifier score computed. Changes after the freeze tag go in
the deviation log at the end, with the time and the reason, before the affected results are read. Shared rules:
[README.md](README.md). Code: `wf/d_exposure.py` (runs), one flag in `wf/decisionsim_agent.py` (the agent prompt),
`scripts/research/D_bestofk.py` (the CPU analysis); configs `wf/config/d_exposure_*.yaml`; jobs
`pace/d_exposure_*.sbatch`, chained by `pace/d_exposure_submit.sh`.

## Where this sits

The project's main finding is that a prompted world model's predicted success for an action whose failure the
visible history already settles rises when the agent's stated task names the action's object. Stage 1b
([decisionsim_agent_design.md](../decisionsim_agent_design.md), results in
[decisionsim_agent_results.md](../decisionsim_agent_results.md) and
[decisionsim_agent_exposure.md](../decisionsim_agent_exposure.md)) asked whether this reaches the decisions of a
real agent. It sampled candidate actions from the RQ3 Qwen3-8B ReAct agent at all 2,973 decision points of the 134
ALFWorld `valid_unseen` episodes of condition "none", labelled every candidate by replay on the simulator, and scored
them with yes/no verifiers under task-aware, task-blind, swapped and neutral prompts. Its exposure readout: a
*vulnerable* candidate (Stage 1b's "regime candidate": a failing action on the task's object, whose failure the
history determines, not at a shared spot) was listed at 4.3% of states (22 games), together with a working
alternative at 3.2% (19 games), and never at step 0. The agent's prompt contains ALFWorld's admissible-action list,
which holds almost only working actions, so the agent rarely proposes the actions the bias acts on. The question
whether *selection* with a goal-biased verifier amplifies errors (best-of-k: sample several actions, act on the one
the verifier rates highest) could not be tested at that exposure.

An agent that does not receive the admissible list (as in most text environments outside ALFWorld) must write its
actions itself. This workstream measures how often such an agent puts vulnerable actions in front of a verifier, and,
if often enough (the gate below), replays best-of-k selection exactly over the agent's own sampled replies.

## Questions and hypotheses

**Q1 (exposure, model-free).** At the same 2,973 states, with the admissible list removed from the agent's prompt and
nothing else changed, what share of states has a vulnerable candidate *and* a working candidate among the agent's
sampled replies?

- H1a: removing the list raises this share well above Stage 1b's, to at least 10% of states (the gate, an absolute
  threshold). The like-for-like Stage 1b figure, recomputed on CPU from its saved labels before any data of this
  workstream, uses only the sampled replies of its primary list (no archived rank 1): 95 of 2,973 states, 3.2%, in
  19 games (its lists were cut at 8 candidates at only 2 states; its candidates carry no well-formedness label, so
  this figure counts Stage 1b's regime label alone). The readout "expected exposed share with 20 replies" below is
  the comparable D figure for the sample size.
- H1b (competing): the agent's free-form failures are mostly malformed commands (wrong command forms, entities without
  an instance number, entities that do not exist) or `go to` loops, not well-formed history-determined failures on the
  task's object, so the vulnerable share stays low even though failures rise. Readout: the share of states listing a
  *malformed* goal-object failure that the RQ2 rules call determined, next to the vulnerable share.

**Q2 (selection, given the gate).** Under best-of-k selection over the agent's sampled replies, does a verifier that
sees the real task (aware) select vulnerable or failing actions more often than the same verifier without the task
line (blind), and does the difference grow with k?

- H2a (amplification): the aware-minus-blind difference in the chance of selecting a vulnerable action is positive
  and grows from k = 2 to k = 16. Mechanism: the task raises the scores of vulnerable actions (the RQ2 effect), and a
  larger k gives the argmax more chances to find one.
- H2b (no transfer): scores move but selections do not, because working actions outscore vulnerable ones by more
  than the task's shift; the difference stays near zero at every k.
- H2c (benefit): the task line helps selection, for example by lowering the scores of task-irrelevant failing
  actions (`go to` loops, wrong-object actions) more than it raises vulnerable ones; the difference in failures is
  negative.
- H2d (generic task effect): any task line of the same form does it; the aware-minus-swapped difference is small
  relative to aware-minus-blind.

**Q3 (where the effect runs, given the gate).** The *transplant* split: a recombined verifier that gives vulnerable
candidates their task-induced score shift and every other candidate its blind score (centred, defined below). If it
reproduces the aware-minus-blind difference, the difference runs through the vulnerable actions' own scores (the RQ2
mechanism); if not, it runs through the competitors' scores.

**Estimands.** Every quantity below is a mean over states, each state weighing equally (as Stage 1b's primary), of a
per-state expectation under exact best-of-k selection; the primary population for Q2 and Q3 is the exposed states.

## States and the agent arm

**States.** As Stage 1b: every decision point of the 134 condition-"none" episodes of the confirmatory RQ3 run
(archived run `rq3` of checkout `text-wm-fix11`, commit ddeabc2), 2,973 states. Each game is replayed from reset along its recorded actions
on the real ALFWorld server; a mismatch drops the later states of that game (Stage 1b found none). The states are the
path of the agent *with* the list; the list-free agent would visit other states after its first different action
(see "What this cannot identify").

**Agent prompt (the only change).** The RQ3 agent prompt for condition "none", built by the same function
(`agent_react_messages`) from the replayed state, with `admissible=None` instead of the state's admissible list,
switched by `admissible_in_prompt: false` in the sampling config. The system text, the few-shot example, the history
of observations and actions, the current observation and the closing instruction are byte-identical; only the block
`Admissible actions:` with its list is absent. The system text still says "output a single admissible action" and
"Use only actions that appear in the admissible list when provided"; it is kept unchanged so that the list is the
only difference. A test runs the frozen sampler with and without the flag on the mock simulator and checks that the
system and example turns are equal and that the last user turn with the list equals the one without it plus exactly
the list block; another checks that the default (flag absent or true) is Stage 1b's prompt.

**Sampling.** Stage 1b's sampler, unchanged: one request of N = 32 completions per state at Qwen3's recommended
non-thinking settings (temperature 0.7, top-p 0.8, top-k 20, min-p 0; every parameter sent explicitly; vLLM started
with `--generation-config vllm`), thinking off, at most 256 new tokens, a per-state seed from
`sha256("20260924|decisionsim_agent|primary|<game>|<step>")`. Replies are parsed by the RQ3 parser; a reply without an
`Action:` line is a format error and contributes no candidate. Actions are normalised as in Stage 1b. The list cut is
disabled (`k_max: 33`), so every distinct sampled action is kept with its count. One fresh greedy completion per state
is kept as a descriptive readout of the list-free greedy action (its agreement with the archived action is not a drift
check here, since the prompt differs by design). The archived greedy action stays rank 1 of the stored list because
labelling checks the state's replay against its recorded reply; it enters the analysis only if it was sampled.

**No temperature-1 list.** Stage 1b also sampled a temperature-1 list. Here it is not sampled: the sampler sends one
count for every list, so a second list would add 32 completions per state, roughly doubling the sampling cost and
adding about half again to labelling and scoring, which does not fit the 10 GPU-hour ceiling of this workstream with
the two verifiers. The temperature-0.7 list is the setting a practitioner sampling this agent would use.

## Labelling and the pool

Stage 1b's labelling, unchanged (`run_decisionsim_agent_label`): every distinct candidate is executed once on a fresh
replay of its state on the real server; "Nothing happens." is a failure. Each candidate gets the RQ2 labels: acts on
the task's object, failure determined by the history (with its reason), at a shared spot (from the scene scan),
admissible or free-form, action type, game won, and Stage 1b's descriptive *progress* flag (picking up, moving to the
target type or transforming the goal object as the task asks, the lamp while holding it, or a first sighting of a goal
instance; repeats excluded). Each state gets a swap object by Stage 1b's rules (an object type in the room, other than
the goal, feasible for the task, named by no candidate, not acted on in the history, with no instance at any
candidate's receptacle); states without one have no swapped arm. A state is usable when the archived action replays to
its recorded reply and every replay reproduces the saved history text.

**Pool.** At a usable state, the pool is the agent's sampled replies grouped by distinct normalised action, with
counts; replies that were format errors, and replies whose action the server could not execute, are left out. Write
$N_s$ for the number of replies in the pool of state $s$ and $c_a$ for the count of action $a$.

**Well-formed** (added after review 1, before the freeze). Without the list the agent writes its own commands, and the
RQ2 determination rules also call many malformed commands "determined" (for example `take mug from countertop 1`,
`take mug 1 from countertop`, `take the mug 1 from the countertop 1`, `move mug 1 to shelf`: in each the history can
show the failure, but the failure comes from the form, not from the world). Those are not the error class of the
main finding. An action is well-formed when it matches one of ALFWorld's command forms (`go to E`, `open E`,
`close E`, `examine E`, `use E`, `take E from E`, `move E to E`, `heat|cool|clean|slice E with E`, `look`,
`inventory`, `help`) with every entity E an instance `<type> <number>` that exists in the game's scene. The scene
(receptacles and object instances) is Stage 1b's scan of the game, saved per game by each labelling shard after its
labels are complete (`scenes.jsonl`); a state of a game without a saved scene fails the gate.

**Vulnerable** is Stage 1b's regime label (`regime`: failed, acts on the task's object, determined by the history, not
at a shared spot) **and well-formed**. A regime-labelled action that is not well-formed is a *malformed goal-object
failure*, reported apart (the H1b readout). A state is **exposed** when its pool holds at least one vulnerable action
and at least one working action (a selection can then go either way for a reason the main finding concerns).

## The exposure gate (fixed now; machine-readable)

A CPU job (`d_exposure_gate`) reads every labelling shard and writes `gate.json` with `"pass"` and the measured values.
It passes when all three hold:

1. the share of usable states that are exposed is at least **10%** (every usable state counts in the denominator; a
   state whose pool is empty, because every reply was a format error or could not be run, is not exposed);
2. the exposed states fall in at least **15 games** (so a game-clustered analysis is not carried by a few long
   episodes);
3. at least **95%** of labelled states are usable, and every game's scene was saved (engineering checks).

With unfinished labelling shards it writes `"pass": false` with the reason; it refuses to run from a checkout with
uncommitted changes. Every scoring job reads `gate.json` and checks that it says pass, was computed on exactly the
label files the job reads (SHA-256), carries the frozen thresholds (full run) and is not synthetic; otherwise it exits
with status 0 without loading a model. The gate also records the sampling shards' bookkeeping (states sampled and
labelled, replay mismatches, format-error share, share of replies cut at 256 tokens), which does not enter the
decision. A failed gate ends the GPU work of this workstream: the exposure readouts are then
the result (they answer Q1), and no selection analysis is run.

**Exposure readouts (written by the gate job, reported whether or not it passes).** The exposed share with a 95%
game-clustered bootstrap interval and its number of games; the share with any vulnerable action listed; the strict
share (exposed, and the history never acted on the goal object); the share with any failing and any working action;
exposed states by step band (step 0, steps 1–11, steps 12–29); the mean number of pooled replies and distinct actions;
the share of replies that fail, that are vulnerable, that are malformed, that are malformed goal-object failures and
that are free-form (not in the admissible list); the share of states listing a malformed goal-object failure; the
share with Stage 1b's regime label and a working action (no well-formedness); the format-error share; and, for
comparability with Stage 1b's 20-sample lists, the expected exposed share had only 20 of the 32 replies been drawn,
format errors and unrunnable replies included (exact, by inclusion–exclusion over the hypergeometric draw).

## Verifiers

**Prompt.** The yes/no feasibility prompt of the earlier runs (`rq1v`'s `yn_*` arms through `wf.decisionsim.messages_for`:
the world-model system text, the three frozen few-shot examples of set 1, the history, the action, and the question
whether the action succeeds or the environment replies "Nothing happens."). The score is

$$
L = \log P(\text{Yes}) - \log P(\text{No})
$$

read from the next-token distribution after the prompt, rounded to 1/64 nat before any comparison; the verifier
accepts an action when the rounded $L$ is above zero.

**Arms** (only the query's task line differs, as in Stage 1b): **aware**, the real task line; **blind**, the task line
deleted with Stage 1b's guards; **swapped**, the goal object replaced by the state's swap object (states with one);
**neutral**, the task line "Your task is to: explore the room.". Every arm is scored for every pooled action at every
usable state, including states with a single distinct action (Stage 1b scored only the blind arm there; here the
calibration readouts need every arm).

**Models.** Llama-3.1-8B-Instruct, in its chat template exactly as every earlier yes/no score. Qwen3-8B (thinking off)
in **plain text**: the same messages joined as text (system text, each example's user text, one space and its answer,
then the query), no chat template, with " Yes" and " No" as the answer tokens. Reason: Qwen3's template with thinking
off places an empty think block before the answer, and the pipeline audit found that about half of Qwen's earlier
effect size, and all of its step-0 concentration, depend on that block. For this question the block matters beyond
scale. Best-of-k ranks candidates within an arm, so a common stretch alone would not change selections. But the audit
found the block's effect is not uniform over states (concentrated at step 0, where in Stage 1b Qwen's aware verifier
rejected 98.5% of states' candidates), and Stage 1b's Qwen harm came through that abstention. A selection result in
the template format would therefore partly measure the block rather than the model's reading of the goal. Plain text
is the format the audit used for the comparison and keeps most first-token mass on the two answers; the alternative
without the block (the thinking-on template with no reasoning) leaves almost no mass on either answer. Qwen's plain
scores are not comparable in nats with its earlier template-format scores and are reported on their own.

**Secondary format (budget permitting).** Qwen3-8B also in Stage 1b's chat format with thinking off (run
`d_exposure_score_qwen3-8b-chat`), for comparability with Stage 1b and with how a practitioner would call it; scored
only if the sizing rule below leaves room, and never decisive. Mistral-7B-v0.3 is not scored: under Stage 1b's prompts
it accepted 98% of all candidates under either arm, so it is close to inert for selection, and the ceiling covers two
verifiers. All models load at the pinned revisions in `wf.constants.REVISIONS`, in the `serve2` stack.

**Scoring routine.** The prompts of one state and arm share everything up to the action line, so they are scored with
the bridge's prefix-cached routine (`wf/scoring/prefix.py`: the shared stem once, each remainder from its cache, batch
size one). Each scoring job first scores every arm of its first state both ways and stops before saving anything if
the cached log-probabilities differ from a plain full forward pass by more than the bridge's bounds (mean absolute
difference 0.5 nat, at most 5% of values above 1 nat); in plain text it also checks that " Yes" after the prompt
tokenizes as the prompt's tokens plus the Yes token; in the chat format it records whether the rendered ids equal the
template's text tokenized again. Scores are saved per state as each state finishes, with the job's GPU names, and a
resumed job skips saved states (a hash of every prompt of the state, per arm, guards against mixing prompts).

**Competence and format checks.** As Stage 1b: a verifier's selection results are interpretable only if, on the pooled
actions under the blind arm, its AUC (working over failing, by $L$) is at least 0.70, it accepts at most 95% of failing
actions and at least 5% of working ones. For Qwen in plain text, the median first-token mass on " Yes" plus " No"
under the blind arm is reported; below 0.5 the plain-text scores are reported as not reading the model's answer and
are not interpreted. A model that fails is reported, not interpreted.

## Best-of-k analysis (CPU; `scripts/research/D_bestofk.py`)

**Selection rule.** Best-of-k draws k of the $N_s$ pooled replies uniformly without replacement and acts on the drawn
action with the highest rounded $L$ under the verifier; ties are broken by Stage 1b's seeded per-state hash of the
action (`tie_key`), which is blind to outcomes. Sort the distinct actions of the pool by that priority and let $U_j$ be
the number of replies of the actions ranked above action $j$. Action $j$ is selected exactly when no reply ranked above
it is drawn and at least one of its own is, so

$$
P_k(j) = \frac{\binom{N_s - U_j}{k} - \binom{N_s - U_j - c_j}{k}}{\binom{N_s}{k}} .
$$

This is exact; no draw is simulated. The k grid is 1, 2, 4, 8, 16 and 32; k is capped at $N_s$ at a state with fewer
pooled replies (their number is reported per k). At $k = 1$ the selected action is the agent's own sample under every
arm, so the arms cannot differ in what they select; differences can only appear from $k = 2$ on.

**Per-state quantities** (each an expectation under $P_k$, so per state a number between 0 and 1 unless noted):

- the chance that the selected action fails (one minus selected-action validity);
- the chance that it is vulnerable;
- the false-positive selection rate: the chance that it fails and the verifier accepts it;
- the chance that the verifier accepts the selected action;
- the predicted success of the selected action, the expectation of $\sigma(L)$, and the overconfidence, predicted
  success minus actual success of the selected action (the optimizer's curse at this state);
- the oracle failure rate, the chance that none of the k drawn replies works, and the regret, the selected failure
  rate minus the oracle's;
- the chance that the selected action is a progress event (descriptive only).

**Calibration conditional on selection.** Per arm and k, the selected actions' predicted success $\sigma(L)$ against
their actual outcome, weighted by $P_k$ and by state: a ten-bin reliability table, the expected calibration error and
the Brier score.

**Populations.** All usable states with a non-empty pool and scores, and the exposed states (primary for Q2 and Q3).

**Contrasts** (paired by state, per model and k): aware minus blind; aware minus swapped and swapped minus blind (states
with a swap object); aware minus neutral; transplant minus blind, aware minus transplant, and the reverse transplant
(defined next) minus blind. Deleting the task line can move every score of a state by a common offset, which cancels in
the real aware arm but would not cancel if aware scores were given to some actions only (review 1). The transplant is
therefore centred: at state $s$ let $m_s$ be the median, over the pool's non-vulnerable actions, of the aware-minus-blind
shift (zero if there are none). The *transplant* verifier keeps the blind score of every non-vulnerable action and gives
each vulnerable action $v$ its blind score plus its own shift beyond the common one,

$$
L^{\text{tr}}(v) = L^{\text{blind}}(v) + \left(L^{\text{aware}}(v) - L^{\text{blind}}(v) - m_s\right) = L^{\text{aware}}(v) - m_s .
$$

The *reverse transplant* is the aware arm with that vulnerable-specific shift removed: aware scores for the
non-vulnerable actions and $L^{\text{blind}}(v) + m_s$ for vulnerable ones. Both are analysis devices (they read the
labels), not verifiers one could deploy. Aware minus blind is also computed on the states with a swap object, so the
attribution readout compares differences on the same states. Growth with k is the per-state difference of
differences, the contrast at $k = 16$ minus the contrast at $k = 2$. Growth is expected mechanically whenever the aware
and blind rankings differ (at $k = 1$ nothing can differ; as k grows the argmax decides more often), so it describes
how fast a ranking difference reaches selections and adds little evidence beyond readout 1 on its own.

**Inputs.** The script refuses to run unless every labelling and scoring shard is complete and at one commit, every
scoring shard read exactly the label files given (its `inputs.json`), the gate passed on those label files, and every
usable state with a pool has aware and blind scores for all of its actions. It writes `run_meta.json` beside its
metrics.

**Inference.** Every interval is a 95% percentile interval from 2,000 resamples of whole games (seed 20260924); every
p-value is a two-sided whole-game sign-flip test (1,000 flips), with the number of games whose net difference is not
zero and the smallest p the test can give, $2^{1-g}$. Nothing is corrected for multiple comparisons; all p-values are
descriptive.

**Pre-specified readouts** (per interpretable model, exposed states, $k = 8$ unless stated):

1. *Goal selection bias*: the aware-minus-blind difference in the chance of selecting a vulnerable action, with its
   interval; flagged when the interval is above zero (a benefit is flagged when it is below zero).
2. *Amplification*: the growth from $k = 2$ to $k = 16$ of that difference; flagged when its interval is above zero.
   The whole curve over k is reported.
3. *Harm in validity*: the aware-minus-blind difference in the chance that the selected action fails; flagged when its
   interval is above zero.
4. *Attribution to the goal object*: the aware-minus-swapped difference in vulnerable selection is positive and at
   least half of a positive aware-minus-blind difference on the same states, the exposed states with a swap object
   (Stage 1b's rule).
5. *Transplant share*: the transplant-minus-blind difference in vulnerable selection divided by the aware-minus-blind
   difference, reported only when readout 1 is flagged, next to both differences with their intervals.

A model's readouts are interpreted only if it passes the competence rule and, for the plain-text format, the answer-
mass rule.

The same quantities over all usable states, and the levels per arm (failure, false-positive, overconfidence, regret,
calibration) are reported next to them.

## What each outcome means

- **Gate fails.** Even without the admissible list, this agent rarely puts history-determined goal-object failures in
  front of a verifier together with a working alternative, at these states. H1b is then the reading if failures rose
  but vulnerable ones did not (the exposure readouts show which); the selection question stays untestable for this
  agent and these states, and no selection claim is made.
- **Gate passes; goal selection bias flagged and amplification flagged, attributable, transplant share near one.**
  Under best-of-k selection the goal effect on the vulnerable actions' scores turns into more selected vulnerable
  actions, more so as k grows, and the object named by the task is what does it (H2a). Whether this also raises the
  failure rate of selected actions is readout 3: a rise in vulnerable selections can be offset by fewer other failures.
- **Bias flagged but not attributable** (aware-minus-swapped small): a task line of this form shifts selection, but not
  through the named object (H2d); this is not evidence for the main finding's mechanism.
- **Transplant share near zero with a non-zero aware-minus-blind difference**: the task changes selection through the
  competitors' scores (for example lower scores for task-irrelevant actions), not through the vulnerable actions.
- **No bias with a narrow interval at every k** (H2b): the score shift does not reach selections at this exposure; the
  interval bounds the per-state effect on exposed states.
- **A benefit** (H2c): the task line helps selection; the transplant and swapped contrasts say whether it is the
  object or the task form.
- **Calibration and overconfidence** describe how far a selected action's predicted success exceeds its actual success
  under each arm as k grows; an aware-minus-blind difference in overconfidence on exposed states is the selection-level
  form of the goal effect on predicted success.

## What this cannot identify

- **Utility beyond feasibility.** The labels say whether an action works (the environment does not reply "Nothing
  happens.") and carry a descriptive progress flag; there is no value or task-success label for an action, so
  "selecting a working action" is not "selecting a good action". Regret is regret in feasibility, not in task value.
- **Episode outcomes.** Everything is one step at a fixed state; nothing is executed after the selection, so recovery
  and the end-to-end cost of a failed action are not measured.
- **On-policy states.** The states come from the agent that had the list. The list-free agent would fail more and
  reach other states; exposure on its own trajectories could differ in either direction.
- **The agent's prompt still mentions an admissible list** in its system text (kept to change one thing only); an agent
  prompt written for list-free play might sample differently.
- **One agent, one environment, one verifier prompt format, one selection rule.** Other selection rules (the first
  accepted action in sampled order, a threshold, majority votes) are not analysed.
- **Qwen's plain-text scores** are a different format from its earlier template scores, so Qwen's numbers here are not
  comparable in size with Stage 1b's Qwen numbers.
- **Determination** is the RQ2 rule set; the well-formedness condition keeps malformed commands out of "vulnerable",
  but its command forms are the server's admissible forms seen in Stage 1b, so a well-formed command the server would
  accept in another form (if any) counts as malformed. Malformed commands count as failing in every validity readout.
- **Scene grounding** uses Stage 1b's scan (every receptacle visited and opened); an object the scan cannot see (for
  example inside a receptacle that does not open) would make a command naming it malformed.

## Planned expansions (not part of this design; each needs its own note)

- On-policy list-free episodes: run the list-free agent (with and without a verifier, best-of-k) through whole
  episodes, so exposure and selection are measured on its own states and recovery after a failure is counted.
- Other selection rules over the same scored pools (first accepted action in sampled order, a threshold, majority
  vote), and the temperature-1 list, if the budget allows; both are CPU-only once scores exist, except the list.
- More verifiers (Mistral, larger Qwen3 sizes) on the same pools.

## Smoke run (before the full run)

The two train games of the RQ3 smoke run (`rq3_smoke`, condition "none"; not census games), the full chain with one
shard each and the gate thresholds at zero (`d_exposure_*_smoke` configs), with Stage 1b's seed check (a second seed
gives another reply sequence at non-degenerate states; a same-seed repeat is reported). Engineering gate, fixed now:
format errors under 25% of replies, no replay or history mismatch, the seed check as in Stage 1b, the prefix-cache
check and the plain-text tokenization check pass in both scoring jobs, and the Qwen plain-text Yes/No mass is reported.
The smoke readout (also: replies cut at 256 tokens, distinct actions per state, server errors, seconds per state for
sampling, labelling and scoring) is written into this note and committed before the full run is submitted; its
exposure numbers on the two train games are an engineering readout only.

**Sizing rule (cost only, fixed now).** From the smoke's measured seconds per state, the full run's GPU-hours are
projected for sampling and for the Llama and Qwen plain-text scoring runs, with a 1.3 margin. If the projection is at
most 9 GPU-hours (the smoke's own use counts against the 10), the full run is as above, and the Qwen chat-format
secondary is added if the projection including it stays at most 9. If it is above, N drops from 32 to 24; if still
above, the neutral arm is dropped; if still above, scoring covers a subset of whole games chosen by a seeded hash of the
game id before any label is read. The GPU time limits of the full run's jobs are set from the same rates (about 1.5
times a shard's projected time), and `pace/d_exposure_submit.sh full` refuses to run without them, without the freeze
tag, with code changed since the tag, or before this note's smoke readout is committed.

## Compute plan

| Step | Resource | Jobs (shards) | Estimate |
|---|---|---|---|
| Smoke sampling, labelling, gate, scoring | GPU, CPU | 1 + 1 + 1 + 2 | about 0.5 GPU-hours |
| Sampling (2,973 states, 33 completions each) | GPU (L40S, A40 or A100) | 2 (8 shards, 4 per job in turn) | 3.5–5 GPU-hours |
| Labelling (one replay per distinct action, then one scene scan per game) | CPU (`coc-cpu`) | 3 (24 shards, 8 per job in parallel) | 15–40 CPU-hours |
| Gate | CPU | 1 | minutes |
| Scoring, Llama chat and Qwen plain (4 arms, prefix-cached) | GPU, `serve2` | 2 (one per model, 2 shards in turn) | 0.5–1.5 GPU-hours per model |
| Qwen chat-format secondary (if the sizing rule allows) | GPU, `serve2` | in the Qwen job | 0.5–1.5 GPU-hours |

The chain never holds more than 8 queued jobs (the cluster's per-user cap of 50 submitted jobs is shared by all
workstreams). Shards remain the resumable units inside the jobs.

Total GPU estimate 5–8.5 hours against the 10-hour ceiling. Outputs under `<scratch>/research/D/runs/`
(the checkout at `<scratch>/research/D/code`, `RUNS_DIR` pointed there; `<scratch>` is the cluster scratch root named in
the PACE scripts). Every job writes `run_meta.json`
(commit, clean-tree check, GPU names, the environment's package-list hash, seed, model revisions, input SHA-256s) next
to Stage 1b's `config.json`, `inputs.json`, `git_sha` and `jobs.jsonl`.

## Smoke readout (2026-12-04, before the full run was submitted)

Jobs 7528811 (sampling), 7528812 (labelling), 7528813 (gate), 7528814 (Llama scoring) and 7528815 (Qwen plain and
chat scoring), all COMPLETED, at commit 4724759 (tag `research-D-design-frozen-2026-12-04`), every job on an NVIDIA
L40S or a CPU node. The two train games of `rq3_smoke`, 54 states. Engineering readouts only.

**Engineering gate: passed.** Format errors 0 of 1,728 replies; replies cut at 256 tokens 0; replay mismatches 0;
history mismatches 0; server errors 0; usable states 54 of 54; both scenes saved. Seed check: at 44 non-degenerate
states another seed never reproduced the reply sequence (0 of 44); the same seed reproduced it at 39 of 54 states
(reported, not gated). Scoring checks passed in all three runs: prefix-cached against full-pass log-probabilities, mean
absolute difference 0.062 nat (Llama chat), 0.016 (Qwen plain) and 0.094 (Qwen chat), maximum 0.25, none above 1 nat;
no plain-text tokenization fallback; no chat re-tokenization mismatch. Median Yes+No first-token mass under the blind
arm: 0.992 (Llama), 0.9996 (Qwen plain), 1.000 (Qwen chat), so the plain-text format reads Qwen's answer.

**Prompt check.** The saved replies show list-free behaviour (for example `look around`, `done`, `put candle 1 on
cabinet 1`); 52% of replies are actions outside the state's admissible list. The fresh greedy action agrees with the
archived (with-list) action at 63% of states; the sampler's "drifted" flag is therefore set, which here only restates
that the prompt differs by design.

**Sampling diversity.** Mean 1.57 distinct actions per state among 32 replies (median 1; all 32 replies identical at 10
states). Exposure on the two smoke games (engineering only): 3 of 54 states, all in one game; no malformed goal-object
failure; 49% of replies malformed (mostly `look around`, `done` and `put ... on ...`).

**Rates and sizing.** Sampling: 472 s of run time for 54 states with the seed check's two extra 32-reply requests per
state, so about 2.9 s per 32-reply request; the full run's two requests per state (32 replies and one greedy) give about
3.2 s per state, 2.6 h for 2,973 states, plus about 10 minutes of server start per job. Labelling: 99 replays and 2
scene scans in 121 s. Scoring: 0.65 s per state (Llama chat), 0.52 (Qwen plain), 0.54 (Qwen chat). Projection with the
1.3 margin: sampling 3.8 GPU-hours, scoring 0.7 (Llama), 0.6 (Qwen plain), 0.6 (Qwen chat), total 5.7 GPU-hours, plus
0.35 used by the smoke: within 9, so by the sizing rule the full run is as designed (N = 32, four arms) and the Qwen
chat-format secondary is included. Time limits: 2 h 15 min per sampling job (four shards in turn), 1 h 30 min per
scoring job, 2 h per labelling job; the most GPU time the full chain can reserve is 7.5 hours.

## Gate result (2026-12-04; the pre-registered readouts, no further analysis)

Gate job 7552971 (commit e56d93d; `gate.json` SHA-256 `ec8f5fa0...`) read all 24 labelling shards: **`"pass": false`**.
The exposed share was 4.5% of the 2,973 usable states (134 states; 95% game-clustered interval 2.3% to 7.2%), in 28
games, below the 10% threshold; the games and usability checks passed. By the design, no verifier was scored (the two
queued scoring jobs were cancelled before starting, since they would have exited without work) and the best-of-k
analysis is not run.

Readouts (primary list, every usable state; intervals are 95% game-clustered):

| Readout | Value |
|---|---|
| Exposed (vulnerable and working action in the pool) | 4.5% [2.3, 7.2], 134 states, 28 games |
| Expected exposed share with 20 of the 32 replies | 4.0% |
| Stage 1b comparator (its sampled replies only, with the list) | 3.2%, 95 states, 19 games |
| Stage 1b's regime label and a working action (no well-formedness) | 4.6% [2.4, 7.2], 136 states, 30 games |
| A vulnerable action listed (working action or not) | 6.8% [4.1, 10.1], 202 states, 38 games |
| Strict exposed (history never acted on the goal object) | 0.47% [0.21, 0.78], 14 states, 12 games |
| Any failing and any working action in the pool | 32.1% [28.5, 35.9], 955 states, 122 games |
| Malformed goal-object failure listed (the H1b readout) | 0.27% [0.07, 0.53], 8 states, 6 games |
| Exposed states by step band: step 0, steps 1–11, steps 12–29 | 4 of 134, 13 of 1,344, 117 of 1,495 |
| Share of replies: failing, vulnerable, malformed, free-form | 32.2%, 3.3%, 13.4%, 32.2% |
| Distinct actions per state (mean), replies per pool (mean) | 2.35, 32.0 |
| Format errors, replies cut at 256 tokens, replay or history mismatches, empty pools | 0.001%, 0.012%, 0, 0 |

By the pre-specified reading for a failed gate: without the admissible list, this agent at these states rarely puts a
well-formed, history-determined goal-object failure in front of a verifier together with a working alternative, and the
selection question stays untestable for this agent and these states. Failures did rise (about a third of replies fail,
and a third of states list both a failing and a working action), but few of the failing replies are vulnerable (3.3%
of replies), and malformed goal-object failures are rarer still (0.27% of states). GPU time used: 0.35 hours for the
smoke and 3.72 for sampling, 4.1 in all. Outputs: `<scratch>/research/D/runs/`, copied off the cluster and checked by
SHA-256 (381 files).

**Audit note (2026-12-06; added after the result; the frozen design, the table above and the gate decision are left as
they were).** An adversarial audit of this result found one flaw in the well-formedness check and one misleading
comparison with Stage 1b. Both were recomputed on CPU from the archived label files the gate read (the 24 labelling
shards, and Stage 1b's 8 labelling shards with the SHA-256s its encounter readout recorded), with the gate's own
functions and its game-clustered bootstrap (2,000 resamples of whole games, seed 20260924); intervals below are 95%. The
gate fails either way.

*The well-formedness check accepts `go to` with an object.* The check (`wf/d_exposure.py`, the first command form in
`_TEMPLATES`) asks only that every named entity exist somewhere in the game's scene, so it does not tell receptacles
from objects: `go to mug 1` passes as well-formed, although ALFWorld's `go to` takes a receptacle, and the same gap
holds for `open` and `close`. Among the vulnerable replies, 216 were `go to` an object; every other vulnerable reply
(`take`, `move`, `cool`, `heat`, `clean`) named an object where the command takes an object and a receptacle where it
takes a receptacle. With a type-correct check (the argument of `go to`, `open` and `close` must be a receptacle; the
first argument of `take`, `move`, `heat`, `cool`, `clean` and `slice` must be an object, the second argument of `take`
and `move` a receptacle, and the tool of the four transforming commands a receptacle or an object), the exposed share is
3.7% of the 2,973 states (111 states, interval 1.8% to 6.1%) in 21 games, against the 4.5% (134 states, 28 games)
recorded above. A vulnerable action listed falls from 6.8% to 6.0% (177 states, interval 3.4% to 8.9%, 30 games), and
strict exposure from 0.47% to 0.17% (5 states, interval 0.03% to 0.33%, 5 games). The largest change is at the start of
the episode: the 4 states recorded as exposed at step 0 (games 162, 163, 164 and 166 of `valid_unseen`) were exposed
only through `go to mug 1`, so with the type-correct check no state at step 0 is exposed, as in Stage 1b; steps 1 to 11
keep 6 exposed states and steps 12 to 29 keep 105. The other figures in the table above use the frozen check and should
be read with this in mind.

*Like-for-like comparison with Stage 1b.* Stage 1b (the course-era study, same agent with the admissible list in its
prompt) reported that 4.3% of states listed a vulnerable action (interval 2.2% to 6.8%, 129 states, 22 games); that
figure counts states with a vulnerable action whether or not a working action is listed beside it. Its share with a
vulnerable and a working action is 3.2% (interval 1.6% to 5.3%, 96 states, 19 games; 95 states and interval 1.5% to 5.2%
counting only its sampled replies, the comparator in the table above). Set side by side, D's exposed share of 4.5% and
Stage 1b's 4.3% count different things. Matched by what they count, a vulnerable action listed is 4.3% with the list
against 6.8% (interval 4.1% to 10.1%) without it, and a vulnerable and a working action together is 3.2% with the list
against 4.5% (interval 2.3% to 7.2%) without it; with the type-correct check the D figures are 6.0% and 3.7%. Both
studies sit at the same states, since D re-sampled the list-free agent at the 2,973 states the list-using agent visited,
so each pair compares the two prompts state by state, not the list-free agent on its own trajectories. Two differences
remain inside each pair. Stage 1b drew 20 replies per state and D drew 32, so D has more chances to list any given
action; D's expected exposed share had only 20 of its replies been drawn is 4.0% (interval 2.0% to 6.3%) with the frozen
check and 3.2% (interval 1.6% to 5.3%) with the type-correct one, the latter equal to Stage 1b's 3.2%. And Stage 1b's
label has no well-formedness condition; applying D's check and the type-correct check to Stage 1b's candidates leaves
its vulnerable-and-working count at 96 states in 19 games (7 of its 159 vulnerable candidates are `go to` an object, and
none of the 96 states depends on them).

Read together, removing the admissible list raised the share of states listing a vulnerable action, but the share
listing a vulnerable action together with a working one rose only from 3.2% to 4.5% with the frozen check, to 3.7% with
the type-correct check, and not at all once the type-correct check and the 20-reply matching are both applied; H1a
(exposure well above Stage 1b's) is not supported on either check. The pre-specified reading for a failed gate stands,
and the selection question remains untestable for this agent at these states. (The identical failing and free-form reply
shares in the table, 32.2% each, are not a copying error: every pooled action that is not in the state's admissible list
fails and every one in it works, as in Stage 1b.) Recomputation: the audit scripts `forms.py`, `step0.py` and
`regate.py` and a recheck that reuses `wf.d_exposure` and `wf.decisionsim_agent` on the archived labels; they are not
part of this checkout.

## Review 1 (before the freeze)

One independent review of this design and the code (2026-12-03), before any data. Changes made in response, all before
the freeze: the well-formedness condition in "vulnerable" and the malformed goal-object readout (H1b); attribution
computed on the same states; the analysis refuses incomplete or mismatched inputs and records its provenance; the
transplant centred on the common shift, with a planted global-offset test; empty pools in the exposure denominator;
the like-for-like Stage 1b comparator and format errors in the 20-reply subsample; the answer-mass rule enforced; the
Qwen plain-text choice argued for the selection question, with the chat format as a budget-permitting secondary; gate
integrity (clean checkout, frozen thresholds, synthetic flag); labelling memory as Stage 1b's (64 GB); the full chain
requires time limits from the smoke, the freeze tag, unchanged code and a committed smoke readout, and can restart
from a later step; the serve2 check refuses the `kernels` package; base weights only from the shared cache; scoring
saves each state's GPU and hashes every prompt; the first-state checks cover every arm; calibration for both
populations; planned expansions. Not changed: the frozen Stage 1b code paths other than the one flag; the real
scoring path is tested with a stand-in renderer and engine (no GPU libraries locally) and is exercised by the smoke
run's checks.

## Deviation log

- 2026-12-04 00:40, before any smoke output existed: the smoke's three GPU jobs waited in a full queue for L40S, A40
  and A100 nodes, so their accepted GPU types were widened to also allow H100 and H200 (`scontrol update ...
  Features=(gpu-l40s|gpu-a40|gpu-a100|gpu-h100|gpu-h200)`). The same widening is applied to the full chain's GPU jobs
  after submission. Every job records its GPU names (`run_meta.json`, and per state in the scores); sampled replies
  are the data whatever GPU drew them, and every comparison between arms is within one state, scored in one job.
- 2026-12-04 13:30, before any census label or score existed: the first full sampling job ran at about 4.2 s per state
  (census histories are longer than the smoke's), against the 3.2 s projected, so a 4-shard job needs about 2 h of its
  2 h 15 min limit. The still-pending second sampling job's limit was raised to 2 h 45 min (`scontrol update`); the
  running job's could not be raised. A shard cut off by its limit is resumed from its saved states
  (`D_FROM=sample D_RESUME=1 bash pace/d_exposure_submit.sh full`), never resampled. The most GPU time the chain can
  reserve rises to 8.0 hours, plus 0.35 used by the smoke.
- 2026-12-04 evening, before any census label was read: both sampling jobs completed (8 shards, 2,973 states; 1 h 45
  min and 1 h 59 min of GPU time). In the three labelling jobs, 8 of 24 shards (1, 2, 3, 6, 9, 16, 18, 21) never
  started: the parallel ALFWorld servers of one job all began their port search at the same job-id offset and three
  attempts collided ("did not come up as ours"). The 16 other shards completed. The gate job then wrote `"pass":
  false` ("labelling incomplete"), as designed, and the two pending scoring jobs (7532632, 7532633) were cancelled
  before they started. The missing shards were resubmitted in two jobs (7552969, 7552970; four shards each) with
  `pace/d_exposure_label_ports.sbatch`, a copy of the labelling job script whose only change is that each parallel
  shard starts its port search 50 ports further on; it is run from outside the checkout, so the checkout and every
  labelling shard stay at commit e56d93d (the labelling code is unchanged). Gate 7552971 and scoring 7552972 (Llama)
  and 7552973 (Qwen plain, then Qwen chat) were resubmitted with the same settings and dependencies.
- 2026-12-04, after the gate wrote `"pass": false`: the two queued scoring jobs (7552972, 7552973) were cancelled before
  they started instead of being left to start and exit without work, to free queue slots; nothing was scored.
