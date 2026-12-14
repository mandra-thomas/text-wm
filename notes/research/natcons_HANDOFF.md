# Workstream 4 (natural consequences) handoff, updated 2026-12-14 by the cloud continuation

**Status: COMPLETE as a design task.** The design is NOT frozen, NOT approved, and nothing has been run on a GPU or
cluster. Read `natcons_summary.md` (plain words) and then `natcons_design.md` (revision 2).

## What the cloud continuation did (on top of the laptop's work, which it verified rather than redid)

- Verified the laptop's code: the six original tests plus three added at the last laptop commit pass (system Python,
  about 1 second); the diagnosis arithmetic in design section 3.1 recomputes from the committed readout.
- Found committed natural frequencies for a competent agent that the laptop session had not used: Option C's blind-arm
  counts and decision-level contrast variance (`notes/optionc_metrics.json` @0f47529 on branch
  `optionc-results-update`). These replace the archived per-state records that the handoff said were needed for review
  finding 3, except for three residual checks listed in design section 9, item 4.
- `wf/research/natcons/policy_sim.py`: simulation on the policy's own proposal structure under Option C's
  accepted-only rule (pivotal failing goal-object proposals, fallback, benefit channel, both coupling bounds,
  divergence), consequence-derived margin, exposure needed, stress arm under shortcut priority.
- `wf/research/natcons/cost.py`: costing from per-step and per-score rates in committed run records, each cited.
- `wf/research/natcons/exposure.py`: `optionc_rates` added to the diagnosis.
- `tests/research/test_natcons_policy.py`: ten tests (planted effects recovered, null size, benefit sign, feasibility,
  stress pivotality, margin and readings, costing, anchors). All 19 natcons tests run in about 2 seconds:
  `python3 -m pytest -q tests/research/`.
- `scripts/research/natcons_power_policy.py` writes `runs_mock/natcons_power_policy.json` (synthetic; about five
  minutes); `runs_mock/natcons_cost.json` holds the plans. Both force-added (`runs_mock/` is ignored).
- `natcons_design.md` rewritten as revision 2: every review finding answered (section 10); sections 2 and 4 to 8 now
  consistent with the responses. `natcons_summary.md` written.

## The review

One independent review was commissioned, by the laptop session, of revision 1 (`review_natcons_method_2026-12-13.md`).
The task allows one review, so the continuation did not commission a second; the file therefore carries the 13 December
date rather than 14 December. Revision 2's changes are not independently reviewed; design section 9 lists that as an
owner decision.

## Decisions taken in the continuation and why

- **Recommended policy changed** to the with-list RQ3 agent (Option C's), with the no-list variants as later entries.
  Reason: it is competent and its exposure is committed. Disclosed in design 4.2: chosen after reading Option C.
- **Evaluation games are fresh `train` games** (review finding 7), so the sample size is a design choice.
- **Stress insertion rank changed from last to first** (shortcut priority), because "last" gives the inserted take
  almost no leverage; recorded in design 4.6.
- **No second review**, as above.

## Open for the owner

Design section 9: whether to use any GPU (the representative decision-level test needs about 800 games, the full plan
about 21 GPU-hours central, over the 7.4 unallocated); the policy list; the cost per wasted step behind the margin; three
CPU-only counts from the archive that should come first (settled share of Option C's failing goal-object proposals,
reversal rate, candidate structure); whether revision 2 needs a second review.


## Update, 2026-12-14 evening (laptop session, revision 3)

- Cloud commits 3628d8b and 80eb553 arrived and were fast-forwarded; revision 3 builds on them (design section 11).
- Archive read (read-only): `wf/research/natcons/archive.py`, `scripts/research/natcons_archive_exposure.py` ->
  `notes/research/natcons_archive_exposure.json` (SHA-256 of every input). Settled share, reversal rate and candidate
  structure (section 9, item 4) are answered in 11.2.
- Owner/coordinator instruction (Paper A priority): matched-state decision-level evaluation on natural states is the
  primary deliverable; stress tests labelled; no underpowered success comparisons. Implemented:
  `states.py` (states file `data/natcons/natural_states_v1.jsonl.gz`), `wm_models.py`, `score.py`, `decision.py`,
  `power_decision.py`, `cost_decision.py`, `smoke_readout.py`; `pace/natcons_*`; tests in
  `tests/research/test_natcons_decision.py`.
- One independent review of the pipeline (of `ebc6dab`): `notes/research/review_natcons_pipeline_2026-12-14.md`; 4 blocking, 7 major, 13 minor, all accepted; responses in design 11.8 (revision 3.1). The archived P1 analogue is disclosed in 11.9.
- The coordinator created the tag `research-natcons-smoke-2026-12-14` at `ebc6dab`; that commit's smoke must NOT be submitted (review B2). Nothing has been submitted; freezing and submission are the coordinator's.
- The cloud's closed-loop arms are withdrawn (owner instruction: no underpowered success comparisons).
