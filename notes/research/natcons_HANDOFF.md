# Workstream 4 (natural consequences) handoff, 2026-12-13 evening

**Status: INCOMPLETE.** The laptop session stopped at a hard deadline (22:00 EST). A cloud session continues from
branch `research/natural-consequence-design` (branched from `origin/research/agent-harm` at `7e8a153`; upstream unset
so that no push reaches `research/agent-harm`). Nothing has been run on a GPU or cluster; nothing is frozen or
approved.

## Done

- `wf/research/natcons/exposure.py`: decision-type definitions (`classify_decision`, `decision_rates`) and
  `diagnose`, which combines the committed agent-harm Stage 3/Stage 2 aggregates
  (`notes/research/agent_harm_stage23_readout.json`) with quoted figures (each with its source in `QUOTED`) into
  expected task-caused failing takes per episode under a shortcut-offering planner: 0.29 (Qwen3-8B), 0.25 (Llama),
  0.04 (Gemma), 0.14 (Mistral) on `valid_unseen`; 0.20, 0.19, 0.03, 0.03 on `valid_seen`.
- `wf/research/natcons/simulate.py`, `scripts/research/natcons_power.py`, `runs_mock/natcons_power.json` (synthetic;
  force-added because `runs_mock/` is ignored, as agent-harm did).
- `tests/research/test_natcons.py`: six tests, about 2 seconds
  (`.venv/bin/python -m pytest -q tests/research/test_natcons.py`).
- `notes/research/natcons_design.md`: diagnosis (section 3, complete and confirmed by the reviewer), design draft
  (sections 4 to 8, written before the review), response table (section 10, which governs where it conflicts with
  sections 4 to 8).
- **The one independent review is done**: `notes/research/review_natcons_method_2026-12-13.md`, verbatim, of commit
  `913d6b4`. Do not commission another; answer this one. Four blocking findings: (1) the existence-preserving blind
  comparator names the goal object and G3 chose the primary by a treatment-like quantity; (2) per-arm calibration
  cancels P1; (3) power used planner-offered exposure, not policy-proposed, and treated acceptance as execution;
  (4) G4's exposure count was defined loosely.

## Half-done (each listed as "remains" in design section 10)

- Blocking 1 and 2 are resolved in section 10's text (primary = aware against plain blind at a common threshold:
  the blind arm's calibrated threshold applied to both, plus log-odds 0), but sections 2, 4.3, 4.4 and 5 still carry
  the old wording and must be rewritten to match.
- Blocking 3: the P1 power claim and the "not determined by construction" sentence are withdrawn (marked in 7). The
  simulation must be redone on the policy's candidate structure. **This needs the archived per-state Stage 3 logs,
  which are not on GitHub** (`text-wm-runs-archive/research_2026-12/AH` on the owner's laptop). A cloud session cannot
  do it; it can (a) add the independent-draw coupling bound, (b) parameterise exposure as policy-proposed at about
  4.5% of states (about 1.3 per 30-step episode, quoted from agent_harm_design.md 2.1) with the share of games
  exposed as an explicit unknown swept over a range, and label the result as bounds pending the archive.
- Blocking 4: implement `pivotal_exposure` in `exposure.py` (settled-failing goal-object candidate in the policy's set
  and its acceptance would change the executed action given the other candidates' blind scores) with a test; restate
  G4 and $E^{\ast}$ in those units.

## Remains

1. Code fixes still open from findings 10, 15, 18 (benefit channel; dispersion anchored to archived strict-visit counts; per-split parameters). Done at the last laptop commit: coupling bound (5), two-sided McNemar output `power_success_two_sided` (10, partly), docstring references (15, partly), grid capped at 16 (16), real sign-flip size test (17), `pivotal_exposure` with a test (blocking 4, code only; G4 text still to restate). Original list:
   docstring references and dispersion claim, grid capped at the step budget, a real null-size test, per-split
   parameters). Re-run `scripts/research/natcons_power.py`, recommit the JSON with `git add -f`.
2. Text fixes from findings 7, 8, 11, 14 (roster and readout fixed with shift-free reasons; margin derived from a
   stated success cost; sampling and dedup fixed; multiplicity families; recosting). The costing table in section 8
   is marked invalid; the minimal plan exceeds the 7.4 unallocated GPU-hours and ICE ends 17 December.
3. Write `notes/research/natcons_summary.md` in plain words (not frozen, not approved, nothing run).

## Decisions taken and why

- **Representative candidates come from the policy only** (not the agent-harm shortcut generator), because the dry
  run's 34% exposure is a planner property. Open for the owner.
- **Policy chosen by an ordered list and a competence gate on `train` games without a world model**; the list's
  content is an owner decision; entry (i), the frozen no-list agent, is skipped by rule after the review (0 of 134).
- **All review findings accepted**; none rejected.
- **The review was started at 21:17 and returned at about 21:23**, within the coordinator's 21:55 limit.
