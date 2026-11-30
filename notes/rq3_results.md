# RQ3 confirmatory result (2026-11-19)

Runs: `rq3` (4 shards) and `rq3_analysis`, both at ddeabc2. Full numbers are in `rq3_metrics.json`, a copy of the analysis run's metrics.json.

## What was tested

H3 asked whether wrong predictions do more harm when the agent keeps them in its history than when it drops them, and whether this differs between false successes and false failures. The prediction was that false successes cost more when kept.

Setup:

- A Qwen3-8B ReAct agent, decoding greedily, played all 134 `valid_unseen` games.
- Before committing to each proposed action, the agent saw a predicted outcome. The predictions came from a copy of the environment with errors injected:
  - **False success:** a failing proposal gets the real success text. Injected with probability 0.75 per opportunity, at most 3 per episode.
  - **False failure:** a working proposal gets "Nothing happens.". Each false-failure episode was yoked to receive as many errors as its false-success twin.
- **Score per episode:** S is minus the step count, capped at 30. A failed episode scores −31.
- **Kept or dropped:** the predictions were either kept in the agent's history or dropped from it.

The test statistic is the interaction

$$I = [S_{FS} - S_{FF}]_{\text{kept}} - [S_{FS} - S_{FF}]_{\text{dropped}},$$

which H3 predicted to be negative. The primary set is the game–schedule units where the false-success episode received at least one error in both storage modes: 160 units in 61 games. A false-failure episode in this set can still have received none. An interim look at 112 games came before this final analysis.

## Result

**H3 is not supported.**

- On the primary set, I = +0.94 steps (95% game-bootstrap CI −0.20 to 2.14). The estimate has the opposite sign to the prediction and the interval includes zero.
- Over all 402 units, I = +0.24 (CI −0.45 to 0.93).
- The interim look had suggested significance. It did not hold.

| Condition (134 games) | Success | Errors delivered per episode |
| --- | --- | --- |
| No foresight | 47.0% | – |
| Perfect foresight, dropped | 58.2% | 0 |
| Perfect foresight, kept | 32.8% | 0 |
| Valid-or-not verdict only, dropped | 60.4% | 0 |
| False successes, dropped / kept | 59.0% / 35.1% | 1.15 / 1.60 |
| False failures, dropped / kept | 56.0% / 34.8% | 0.85 / 1.33 |

## Spread across the three error schedules (added 2026-11-30, descriptive)

The proposal promised the spread across the three error schedules (seeds 20260924 to 20260926); the confirmatory analysis pooled them as game-schedule units. `scripts/rq3_per_schedule.py` computes I for each schedule with the same functions and bootstrap seed. It reproduces the pooled values above exactly.

| Units | Schedule 20260924 | Schedule 20260925 | Schedule 20260926 | Mean (SD) across schedules |
|---|---|---|---|---|
| Primary (160 units) | +0.33 [−0.82, +1.53], 51 units | +0.93 [−0.35, +2.24], 54 units | +0.71 [−0.53, +2.13], 55 units | +0.66 (0.30) |
| All (402 units) | +0.25 [−0.48, +0.95] | +0.21 [−0.55, +0.96] | +0.25 [−0.60, +1.16] | +0.24 (0.02) |

Every interval includes zero and every point estimate is positive, opposite in sign to the prediction, so no schedule changes the reading. The mean across schedules (+0.66) differs from the pooled estimate (+0.94) because the pooled analysis averages within games first.

## Why the experiment could not answer the question

- **Keeping predictions hurt even when they were perfect.** With perfect predictions kept in the history, success fell from 58.2% to 32.8%, below the 47.0% with no foresight at all. The agent repeated actions in 82 of 134 episodes with kept predictions, against 24 with dropped ones. This looks like a history-format artifact, not an effect of the errors.
- **Floor effect.** 72–89% of the primary set's episodes failed.
- **The error matching fell short.** Episodes received 1.8–2.2 false failures against 2.3–2.5 false successes (the false successes are the per-game means in `rq3_metrics.json`, `delivered_covariate_primary.mean_fs_delivered`: 2.33 discarded, 2.46 retained).
- **A false success was cheap to correct.** The valid-or-not oracle did as well as perfect foresight, so the next real observation corrected a false success.
- **Above all, the errors were injected.** They were not the world models' own predictions, so the experiment does not test what the goal leak found in RQ2 costs an agent.
- **The agent was shown the admissible actions.** *(revised 2026-11-25)* Its prompt included ALFWorld's admissible-action list (`wf/scoring/prompts.py`, `agent_react_messages`), so a free feasibility check was already in front of it, and the valid-or-not verdict did as well as perfect foresight. The null therefore means "not detected in this setup".

## Checks

- **Determinism.** Where a false-success episode received no error, its false-failure partner was copied from the perfect-foresight baseline; this happened for 342 episodes. Those 342 false-success episodes were compared with the baseline, which they should match exactly. 332 are identical; the 10 that differ come from 3 games.
- **Fallbacks.** When no working proposal with the same verb came, a false failure was placed on a working proposal with a different verb: 36 times in 26 episodes in the dropped condition, and 119 times in 84 episodes in the kept condition.

Both are listed in the metrics file (`determinism_check`, `fallbacks`, `fallback_episodes`).
