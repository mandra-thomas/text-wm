# ES-v2 handoff (status: INCOMPLETE)

Written 2026-12-13, about 21:25 EST, by an unattended session that had to stop before 22:00 EST (laptop going offline).
A continuation session picks up from branch `research/ES-v2-design` (cut from `origin/research/ES-design` at f39bf67).
Nothing is frozen, approved or run on GPU. No other branch was touched.

## Task being done

Produce a revised ES design ("ES-v2") that is interpretable, or conclude that none is feasible: diagnosis of the ESp K2
failure; a readable evidence manipulation with a contrast-blind competence gate; predictions, outcome table, primary
tests with multiplicity control, margins, power by simulation with seed variance from committed metrics; CPU code
(data generation, exact references, simulation, analysis, planted-effect tests) under `wf/research/esv2/`,
`scripts/research/`, `tests/research/`; a costed GPU plan from measured throughput; ONE independent adversarial
methodological review by a fresh subagent given only the design file paths, saved verbatim as
`notes/research/review_ESv2_method_<date>.md` and answered in writing; `ESv2_design.md` and `ESv2_summary.md` stating
NOT frozen, NOT approved, nothing run on GPU. Rules: design/simulation/writing only; push only this branch, never
force-push; no personal details; LaTeX never inside bullets or table cells; tests under 2 minutes on one CPU.

## Done (committed and pushed)

- `wf/research/esv2/refs.py`: exact references for one or k empty sensings with miss probability f, by closed form and
  rational enumeration; the object-specific sensor. Uncoupled player only.
- `wf/research/esv2/analysis.py`: evidence-use slope, contrast-blind Gate E, attenuation A, same-token settlement
  contrast S, paired t, Holm, TOST classification with ES's precedence; a self-contained t distribution (scipy is not
  installed on the laptop; the repository's other analysis code uses scipy, which is fine on ICE or the cloud).
- `wf/research/esv2/sim.py`: synthetic learners (reading slope, goal term, attenuation per nat, settlement drop, seed
  noise from ESp per-seed metrics).
- `tests/research/test_esv2_refs.py` (4 tests) and `tests/research/test_esv2_analysis.py` (5 tests, including a planted
  drop recovered, planted attenuation recovered, null reads "no difference", Gate E fails a learner with ESp's slopes).
  pytest is not installed on the laptop; they were run by calling each test function (about 1 second, all pass). Run them
  with `python -m pytest -q tests/research/test_esv2_*.py` in the cloud.
- `scripts/research/ESv2_power.py` and its output `notes/research/ESv2_power_draft.json` (300 replicates, about 1 minute).
- `notes/research/ESv2_design.md`: sections 0 to 3 (diagnosis with established vs conjectured; proposed design; Gate E),
  section 4 partial (estimands, draft primary family, account predictions, draft outcome table E.0 to E.7 for the
  coupled arm), section 5 (seed SDs from `ESp_metrics.json` per-seed values; draft power table), section 6 (preliminary
  cost from DR3 jobs 7708914 and 7711143 and ESp job 7722238), section 7 (limits).
- `notes/research/ESv2_summary.md`: short plain-words summary (draft).

## Half-done

- **Outcome table** (`ESv2_design.md` section 4): only the coupled arm, under "option (a)". Missing: the legitimate arm's
  block (ES Block II analogue), the fourth arm ("both": LR9 with the tilt) and its additivity test, the context arm (ES
  Block III; dropped from ES-v2 so far without a stated reason: decide and state), planted-learner list with ES's
  acceptance rule (at least 200 replicates, stated row in at least 90%, each forbidden row at most 5%).
- **Exact references**: coupled-player references (DR's step-6 tilt at odds ratio 8, last step only) not implemented in
  `refs.py`; ES's design says the exact coupled goal effect is ln 8 in every non-decisive cell, which should be verified
  by enumeration in ES-v2's world (ES-v2 drops ES's 66-action sensor set to five open sensors, one perfect, one
  object-specific: the action count changes, so the template player and tilt feasibility need re-checking).
- **Data generation**: not started (template player with per-seed randomized sensor weights; text rendering for Qwen with
  neutral sensor names permuted across seeds; data-support counts per sensor and line).
- **Power**: draft only. Needs at least 2,000 replicates, the outcome rows rather than single tests, the joint
  probability of E.2 and E.3 under each account, and a simulation of how Gate E's threshold (0.7) relates to whether the
  object-specific contrast is interpretable. The simulation's decisive registration (8 nats times the reading slope) is a
  placeholder.
- **GPU cost**: projection assumes run time scales with steps; needs a timing-smoke plan and an explicit minimal/full
  table with scoring time for the larger probe set.

## Remaining

1. Finish the items above; reconcile section 4's open question (below).
2. Commission the ONE independent adversarial methodological review (fresh subagent; give it only the paths
   `notes/research/ESv2_design.md`, `notes/research/ESv2_summary.md`, `wf/research/esv2/`, `scripts/research/ESv2_power.py`,
   `tests/research/test_esv2_*.py`, plus the background files it may read: `ES_design.md`, and on other branches
   `ESp_results.md`, `ESp_design.md`, `ESp_analysis/`). Do not give it these conclusions. It was deliberately NOT
   started in this session: the design was incomplete, and only one review is allowed.
3. Save it verbatim as `notes/research/review_ESv2_method_<date>.md`; answer every finding in the design note.
4. Update `ESv2_summary.md`; remove "INCOMPLETE"; keep NOT frozen / NOT approved / nothing run on GPU.
5. Final report to the coordinator: diagnosis, design paragraph, gate, power minimal/full, cost, reviewer's blocking
   findings and fixes, open owner decisions, pushed commit hash.

## Decisions taken and why

- **Single sensings instead of a ladder.** ESp's committed metrics show the first look is read (1.20 to 1.47 nats against
  1.20) and later looks are not (about 0.1 nats each), and the training data hold about 219 one-look takes and about 11
  two-look takes per training set. A single observation per probe needs no accumulation.
- **Train new adapters on data where every sensor is supported**, with per-seed randomized sensor exposure (ES section 16's
  variant) so that data support and evidence strength are separable.
- **Object-specific sensor as the primary settlement contrast** (recommended, owner's decision per ES amendment 4): holds
  the token fixed between settled and open queries.
- **Gate E at 0.7, contrast-blind** (null arm, neutral line only), with a pilot choosing training size from a fixed list;
  failure stops the study. 0.7 is a judgement not yet backed by simulation; flagged.
- **Draft finding (important):** a level-dependent attenuation of 0.05 per nat makes the settlement contrast S read
  "difference" in 82 to 100% of runs, so S cannot alone separate suppression from attenuation. Option (a) in section 4 (read
  suppression only when attenuation reads "no difference") was adopted as the conservative default; option (b)
  (subtract the model's own fitted attenuation) reintroduces extrapolation. Not reviewed.
- **Platform assumed Qwen3-1.7B-Base with DR3's recipe** because it is the platform with the measured per-run cost and a
  competent record on random-tester data; not decided by the owner. ES-1's from-scratch CPU platform remains an
  alternative not evaluated here.
- **The review was not started** (see Remaining 2).
- **Environment note:** this session ran on the owner's laptop worktree, not in the cloud; no cluster was accessed.
