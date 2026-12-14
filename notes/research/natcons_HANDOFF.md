# Workstream 4 (natural consequences) handoff, 2026-12-13 evening

**Status: INCOMPLETE.** The laptop session stopped at a hard deadline (22:00 EST). A cloud session continues from
branch `research/natural-consequence-design` (branched from `origin/research/agent-harm` at `7e8a153`). Nothing has
been run on a GPU or cluster; nothing is frozen or approved.

## Done

- `wf/research/natcons/exposure.py`: decision-type definitions (`classify_decision`, `decision_rates`) for per-step
  records of a future run, and `diagnose`, which combines the committed agent-harm Stage 3/Stage 2 aggregates
  (`notes/research/agent_harm_stage23_readout.json`) with quoted figures (each with its source in `QUOTED`) into
  expected task-caused failing takes per episode. Result: 0.29 (Qwen3-8B), 0.25 (Llama), 0.04 (Gemma), 0.14 (Mistral)
  on `valid_unseen`; 0.20, 0.19, 0.03, 0.03 on `valid_seen`; visits per exposed episode 6.25 and 5.16; 41% and 39%
  of games exposed.
- `wf/research/natcons/simulate.py`: synthetic generative model (zero-inflated negative-binomial exposure, coupled
  aware/blind acceptance, closed-loop success with planted cost `h` and divergence), sign-flip and exact McNemar
  tests, `power`, `exposure_needed`.
- `tests/research/test_natcons.py`: six tests (definitions, committed readout, planted decision effect recovered,
  null size, planted success harm recovered, McNemar); run in about 2 seconds with
  `.venv/bin/python -m pytest -q tests/research/test_natcons.py`.
- `scripts/research/natcons_power.py`: writes `runs_mock/natcons_power.json` (synthetic). Run from the repository
  root as `python -m scripts.research.natcons_power`. See the end of `natcons_design.md` for whether its output was
  committed before the deadline.

## Half-done

- `notes/research/natcons_design.md`: draft with the diagnosis (section 3, complete), design (section 4), gates
  (section 5), primary tests and outcome table (section 6, draft), power model (section 7; results appended only if the
  simulation finished in time), costed GPU plan (section 8, first pass from agent-harm throughput).

## Remains

1. Finish section 7: read `runs_mock/natcons_power.json`, state the exposure $E^{\ast}$ needed for 80% power on P1
   and on P2 at 134 and 274 games, and judge realism against the measured 2.0 to 2.6 visits per episode (40% of games).
   Expected from arithmetic: P1 (decision level at matched states) is well powered at current exposure for a 10-point
   acceptance shift; P2 (success) is not, unless the cost per wasted step `h` is large or exposure is many times the
   measured rate.
2. Check `k_disp = 1.1` against the committed pooled `opportunities_sd = 5.11` (readout JSON, `stage3.
   reachability_decision_errors`; note it pools both splits and counts opportunities, mean 3.57, not strict visits)
   and add a sensitivity row.
3. Commission ONE independent adversarial methodological review (fresh subagent, given only file paths: this
   note's siblings `natcons_design.md`, `wf/research/natcons/*.py`, `tests/research/test_natcons.py`,
   `scripts/research/natcons_power.py`, `notes/research/agent_harm_design.md`,
   `notes/research/agent_harm_stage23_readout.json`), focused on hidden outcome-based selection and on whether the
   representative arm is truly representative. Save verbatim as `notes/research/review_natcons_method_<date>.md`;
   answer every finding in the design note.
4. Write `notes/research/natcons_summary.md` in plain words (not frozen, not approved, nothing run).
5. Re-check the GPU costing table (section 8) line by line against the cited run records; decide whether the
   matched-state scoring figure should be scaled from Stage 2's 52,184 Qwen scores.

## Decisions taken and why

- **Representative candidates come from the policy only** (not the agent-harm shortcut generator), because the dry
  run's 34% exposure is a planner property; a planner generator would make the arm a stress test. Open for the owner.
- **Policy chosen by an ordered list and a competence gate on `train` games without a world model**, because the
  frozen no-list agent never succeeds and the with-list agent avoids the decisions; selection by competence on other
  games is not outcome-based for the treatment contrast. The list's content is an owner decision.
- **Primary comparator is an existence-preserving blind prompt**, to keep the task's legitimate information
  (an object of the named type exists) while removing the goal; the plain blind prompt is secondary. Its validity is
  gated (G3) without any aware score.
- **Decision-level primary at matched states, success second in a fixed sequence**, because matched-state scoring
  separates prediction changes from decision changes without trajectory divergence, and committed arithmetic shows
  success is unlikely to be powered.
- **No review was started**, per the coordinator's instruction that a review which cannot finish by 21:55 be left
  to the continuation, and because reviewing an unfinished draft would waste the single allowed review.
- The branch's upstream was unset after creation so that no push could reach `research/agent-harm`.
