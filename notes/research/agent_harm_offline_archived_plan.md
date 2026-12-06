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
