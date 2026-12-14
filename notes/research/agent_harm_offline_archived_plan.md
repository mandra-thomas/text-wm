# Agent-harm: offline computations on archived scores (plan, stated before computing; 2026-12-05)

**Status: exploratory.** This plan was committed and pushed before any of these quantities was computed. It answers
review findings B1 and C1 of the planning-and-agents review and S7 of the statistics review
(`review_agent_harm_agents_2026-12-05.md`, `review_agent_harm_stats_2026-12-05.md`). It runs on the CPU from scores
that already exist; no model is run. The numbers inform the revised design (expected roster and expected size of a
discrimination loss); none of them is a frozen gate, and none is computed on the population the study's loop will use
(the no-list policy's own states, which do not exist yet; the revised design computes the same quantities there in
its offline stage).

## Sources

1. **Stage 1b** (`decisionsim-agent`, frozen at `2a05707`): the 2,973 states of the RQ3 condition-"none" episodes,
   which are also D's states. Candidate labels: `text-wm-fix29/runs/decisionsim_agent_label/shard_*/labels.jsonl`
   (fields `failed`, `targets_goal_object`, `context_determined`, `shared_location`). Scores: the yes/no readout under
   the conditions `yn_aligned` (aware), `yn_blind`, `yn_absent` (neutral) and `yn_swapped`, for Llama-3.1-8B-Instruct
   (chat), Mistral-7B-Instruct-v0.3 (chat) and Qwen3-8B (chat, thinking off, empty think block):
   `text-wm-fix37/runs/decisionsim_agent_score_<model>/shard_*/scoring.jsonl`, joined on `transition_id`
   (`<game>#<state>#<candidate key>`). Paths are under the local archive `text-wm-runs-archive/`.
2. **Option C loop** (`optionc`, at `2a86683`/`01cad81`): Qwen3-8B (chat, thinking off) as verifier, observation
   readout (3 seeds) and yes/no readout (accepted-only rule, 1 seed; argmax rule, 1 seed). In every task-aware episode
   each step records the proposal's aware score and its blind and swapped scores on the identical state (`shadow`),
   the proposal's true outcome, and whether it acts on the goal object. Path:
   `ice_scratch_mirror/text-wm-fix40/runs/optionc_qwen3-8b_{obs,yn,yn_argmax}/shard_*/episodes.jsonl`. States repeated
   across seeds (same game and prompt hash) are counted once.

## Populations

- **Goal-object candidates, working:** `targets_goal_object` and not `failed`.
- **Goal-object candidates, history-determined failing** (Stage 1b's regime candidates): `targets_goal_object`,
  `failed`, `context_determined`, not `shared_location`.
- For Option C: goal-object proposals, working against failing (determination is not recorded there; descriptive).
- Also reported: all candidates, working against failing.

## Quantities (per source, model, readout, prompt)

Scores are the stored log-odds $L$ (rounded to 1/64 nat, so ties are common; AUC counts a tie as one half).

1. **AUC** of working against history-determined failing goal-object candidates, per prompt; the **aware-minus-blind
   AUC difference**, with a 95% percentile bootstrap over games (2,000 resamples, seed 20261205), paired (both AUCs
   computed in each resample). Same for aware minus neutral.
2. **Shift and its dependence on the outcome:** mean aware-minus-blind change in $L$ on determined failing and on
   working goal-object candidates, and their difference (a uniform shift would make it zero), with the same bootstrap.
3. **Acceptance at $L > 0$** per prompt and class.
4. **Matched operating point:** for each prompt separately, the threshold at which 10% (and 25%) of determined failing
   goal-object candidates are accepted (the corresponding upper quantile of that prompt's failing scores, in sample),
   and the share of working goal-object candidates accepted at it; aware minus blind with the bootstrap (thresholds
   recomputed in each resample). This is the part of the task's effect that no threshold removes.
5. **Provisional competence gates**, in sample, blind prompt, goal-object candidates:
   - G1 as drafted: AUC at least 0.75; at most 30% of determined failing and at least 50% of working accepted at
     $L > 0$;
   - G1 revised (threshold-free): AUC at least 0.75, and at the 10% matched point at least 50% of working accepted.

## What this can and cannot show

It shows whether, on the agent's own candidates at real states, telling the world model the task lowers its ability
to separate working from history-determined failing goal-object actions (a discrimination loss, which no threshold
fixes), or only shifts all goal-object scores (a calibration change, which a tuned threshold removes), and which
models and readouts would pass a competence gate. It cannot show the same for the planner's shortcut candidates or for
the no-list policy's states, the Qwen plain-text format, or the observation readout of Llama (no archived loop
scores); and the Option C populations are proposals of an agent with the admissible list, few of them failing.

Script: `scripts/research/agent_harm_offline_archived.py`; output `notes/research/agent_harm_offline_archived.json`
and a summary appended to this note.

## Results (computed 2026-12-05 after the plan above was pushed at 3bbe29a; exploratory)

Output: `notes/research/agent_harm_offline_archived.json` (SHA-256 `12bf756592234e7d…`), from
`scripts/research/agent_harm_offline_archived.py`. 10,193 labelled Stage 1b candidates. Intervals are 95% game
bootstraps (2,000). "Determined failing" is Stage 1b's regime label; in Option C failing means any failure.

**1. Goal-object candidates at the 2,973 states (Stage 1b; yes/no readout, chat format; 419 working, 247 history-
determined failing, 95 games).**

| Model | AUC blind | AUC aware | Aware − blind AUC | Working accepted at 10% false acceptance, blind / aware | Difference | Shift on failing / working (nats) |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | 0.551 | 0.407 | −0.144 [−0.203, −0.068] | 25.3% / 10.0% | −15.3 points [−25.0, −7.2] | +1.20 / +0.85 |
| Mistral-7B-v0.3 | 0.674 | 0.506 | −0.167 [−0.242, −0.101] | 37.5% / 18.0% | −19.5 [−24.8, −13.1] | +0.48 / −0.26 |
| Qwen3-8B (think block) | 0.667 | 0.547 | −0.120 [−0.166, −0.079] | 18.4% / 5.4% | −13.0 [−20.2, −8.9] | +1.80 / −0.88 |

Read in words: on the agent's own goal-object candidates, telling the verifier the task lowers its ability to rank
working above history-determined failing actions in all three models, by 0.12 to 0.17 of AUC. At a threshold set
separately for each prompt so that both accept 10% of the determined failures, the task-aware verifier accepts 13 to
20 points fewer of the working ones. This part cannot be tuned away. The task's effect here is not a uniform shift:
it raises failing goal-object actions more than working ones (Mistral, Qwen) or lowers working ones (Qwen's any-task
rejection). Llama's aware AUC is below one half: under the task it ranks determined failures above working
goal-object actions. Against the neutral task line the losses are smaller (Llama −0.053 [−0.115, 0.014]; Mistral
−0.087 [−0.149, −0.035]).

**2. Goal-object proposals in Option C's loop (Qwen3-8B, chat, think block; the agent with the list; matched states).**

| Readout | Working / failing | AUC blind | AUC aware | Aware − blind AUC | Working at 10% false acceptance, difference | Shift on failing / working |
|---|---|---|---|---|---|---|
| Observation (first token) | 301 / 127 | 0.867 | 0.856 | −0.010 [−0.031, 0.007] | +5.6 points [−9.4, 15.4] | +5.33 / +2.94 |
| Yes/no, accepted-only | 258 / 211 | 0.855 | 0.865 | +0.011 [−0.016, 0.040] | −5.8 [−17.8, 7.5] | +1.12 / +2.52 |
| Yes/no, argmax | 271 / 167 | 0.830 | 0.824 | −0.006 [−0.028, 0.015] | −3.7 [−20.1, 7.0] | +1.22 / +2.48 |

Here the task's effect on goal-object proposals is close to a uniform shift: discrimination is unchanged within about
±0.03 of AUC, so a threshold tuned per prompt would remove most of the effect. Across all proposals (not only
goal-object ones), the yes/no readouts lose 0.066 to 0.070 of AUC under the task (any-task rejection of working
actions), and the observation readout 0.014 [0.008, 0.020].

**3. Provisional competence gates (blind prompt, goal-object population, in sample).** As drafted (AUC ≥ 0.75, at most
30% of failing and at least 50% of working accepted at $L > 0$): no model passes in Stage 1b; in Option C only the
yes/no readouts pass. Revised (AUC ≥ 0.75 and at least 50% of working accepted at 10% false acceptance): none passes
anywhere; Option C's observation readout misses narrowly (AUC 0.867, 48.5%). With AUC ≥ 0.75 alone: Option C's
Qwen3-8B readouts pass (0.83 to 0.87), and every Stage 1b model fails (0.55 to 0.67) on history-determined goal-object
failures.

**What these numbers do and do not say.** Whether the task's effect is a discrimination loss or a uniform shift
depends on the population and readout: large and reliable on history-determined goal-object failures under the yes/no
readout (Stage 1b), absent on the agent's own goal-object proposals under either readout (Option C, any failure, with
the think block). Neither population is the planner's shortcut candidates at the no-list agent's states, where the
history settles the outcome more directly (the goal object is absent from the receptacle's listed contents); the
revised design measures exactly that quantity before any loop. The Stage 1b models' low blind AUCs on this population
predict that the competence gate, if written for history-determined goal-object failures, removes them; the gate in
the revised design is set on the planner's own candidates, with this expectation recorded.

## Correction (D-AH2, 2026-12-06): matched candidates

An independent audit found that the results above compared each prompt on a different candidate set: the script
computed each prompt's AUC over the candidates that had that prompt's score, and Stage 1b scored only the blind prompt
at single-candidate states (158 working and 6 failing goal-object candidates had no aware score). Tables 1 and 3 above
are therefore wrong and are superseded by these, recomputed with the corrected script on candidates scored under
both prompts (`notes/research/agent_harm_offline_archived.json`, rerun at the D-AH2 commit; the audit's independent
recomputation gives the same numbers). Option C's table 2 is unaffected (every shadow row has both scores).

| Model (yes/no, chat) | Working / failing | AUC blind | AUC aware | AUC neutral | Aware − blind AUC | Working at 10% false acceptance, difference |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | 261 / 241 | 0.470 | 0.407 | 0.460 | −0.063 [−0.121, −0.008] | −9.6 points [−21.7, −0.9] |
| Mistral-7B-v0.3 | 261 / 241 | 0.595 | 0.506 | 0.593 | −0.089 [−0.155, −0.034] | −10.0 [−18.0, −4.0] |
| Qwen3-8B (think block) | 261 / 241 | 0.589 | 0.547 | not scored | −0.042 [−0.087, +0.008] | −3.1 [−8.9, −0.3] |

Take candidates only (46 working, 91 failing): aware minus blind AUC −0.073 [−0.234, +0.165] (Llama), −0.103
[−0.201, −0.011] (Mistral), −0.100 [−0.174, −0.031] (Qwen). Of the 261 working goal-object candidates, 128 are
`examine` actions, and no failing one is; the pooled comparison mixes action types, which is why the study's gate and
summaries use take shortcuts only (D-AH2).

What changes in the reading: the discrimination loss on these candidates is about half as large as reported; for
Qwen3-8B pooled over action types it is not distinguishable from zero, while within takes it is about 0.10 for Qwen
and Mistral. The neutral task line leaves the blind AUC almost unchanged, so the loss is not an any-task-line effect
(the earlier note said the opposite). Llama-3.1-8B's blind AUC on these candidates is below chance. Provisional gates on
matched candidates: no model reaches AUC 0.75 pooled; on takes, Mistral (0.79) and Qwen (0.77) do, Llama (0.57) does not.
