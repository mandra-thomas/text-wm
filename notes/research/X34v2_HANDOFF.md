# X34 v2 handoff (2026-12-13, laptop session ending 22:15 EST)

**Status: INCOMPLETE.** Branch `research/X34-v2-design`, branched from `origin/research/X34-design` at 231c07f. It has
no upstream set, on purpose, so a bare `git push` cannot reach `research/X34-design`. Push with
`git push origin research/X34-v2-design`. Nothing is frozen, approved, tagged or run on a GPU. No score of any kind
was opened.

## Task (as given by the coordinator), in short

Steps 1 to 7: mechanism predictions per environment; a BabyAI-first X4 v2 design (exact references, twins,
mention-matched controls, logging policy, settled against uncertain); gates without treatment contrasts, primary
tests with Holm and margins, an outcome table, power by simulation; CPU code under `wf/research/x34v2/` with tests
under `tests/research/`; a costed GPU plan from committed run records; ONE independent adversarial method review and
ONE implementation review, each by a fresh subagent given only file paths, saved verbatim as
`notes/research/review_X34v2_method_<date>.md` (and an implementation review file), with every finding fixed or
answered; `X34v2_design.md` and `X34v2_summary.md`. The hard rules (one branch, no GPU, no sealed readings, no paper
narrative, LaTeX outside bullets and tables, tests under 2 minutes) are in the coordinator's original brief.

## Done

- `notes/research/X34v2_design.md`: draft design. §1 is the mechanism account, §2 the per-environment predictions
  (directions only; probabilities still to attach), §3 the BabyAI design, §4 the τ uncertain class (feasibility
  unchecked), §5 gates, §6 tests T1 to T3 with Holm and an outcome table, §8 cost, §9 limits.
- `wf/research/x34v2/reference.py` and `tests/research/test_x34v2_reference.py`: the exact reference probability for
  U items (pick-up into a never-seen front cell). It equals 1 over the number of unseen allowed cells under
  exchangeable uniform placement. It is checked against brute-force enumeration (300 random 3-by-3 cases) and a Monte
  Carlo of the sequential generator with the agent placed last. 5 tests pass in about 1.4 s.
  - Run them with the project venv: `.venv/bin/python -m pytest -q tests/research/test_x34v2_reference.py`.

## Half-done (file names)

- `X34v2_design.md` §2: directions given; label probabilities in the `x34_predictions.md` format are NOT yet
  attached. They must be added and committed (ideally tagged) before any data.
- `X34v2_design.md` §3.2 item 4: the U-class reference assumes MiniGrid's PutNextLocal and PutNext place objects
  uniformly among unoccupied allowed cells and the agent afterwards. **Unverified.** MiniGrid is not installed on this
  laptop: neither the project `.venv` nor any found environment has it. v1 used MiniGrid 3.3.0 and Gymnasium 1.4.0.
  Read the generator source and confirm. In particular, check PutNext's room constraint, any adjacency rejection, and
  whether the agent is placed before or after the objects (if before, conditioning is still only a cell exclusion,
  but confirm). Wire `reference.exact_front_prob` to the engine state (allowed cells, seen set from the logged views)
  and add a cross-check against `mc_front_prob_agent` on real worlds.
- `X34v2_design.md` §8 cost: an upper-bound rate from one committed record (practice job 7704034: one L40S, 28 min,
  four models, 676 items, ledger 0.47 GPU-h; claims register PC-98). The pass count per model (about 1,400) is taken
  from the v1 practice plan, not measured. Recompute once item counts are fixed.

## Remains (in order)

1. Verify the generator assumption (above); install MiniGrid 3.3.0 and Gymnasium 1.4.0 in a scratch venv if allowed,
   and record versions and licences (MiniGrid is Apache-2.0; confirm from the installed package metadata).
2. U-item builder: `wf/research/x34v2/items.py`. Use goal-independent random logging (no pick-ups, no bumps), stop
   when the front cell is unseen, compute the seen set from the engine and again from the rendered text
   (`wf/research/x34/babyai.py`: `render`, `parse_view`), and drop disagreements. Add the U-mm control. Reuse v1's
   `build_level` and `crossed_in_world` for the S classes, unchanged, so the prompt format is identical. Render with
   `wf/research/x34/prompts.x4_messages`. Use evaluation seeds disjoint from the practice partition
   (`babyai.check_seed_range`; practice seeds 4,000,000 to 4,999,999; seeds from 1,500,000 are reserved for crossed
   evaluation per X34-D4). Pick a new disjoint range for U and log it in `x34_deviations.md`-style text inside the v2
   note, not in the v1 log.
3. Analysis: `wf/research/x34v2/analysis.py`, with T1 through the existing `wf/research/x34/analysis.analyse_env`;
   T2 and T3 as world-clustered bootstrap estimates in nats; Holm over T1 to T3 per model; G-cal (log score against
   the constant predictor). Add planted-effect tests (planted 0 must give "about zero" or "not determined" most of
   the time; planted 0.5 nats must give "positive").
4. Power by simulation (§7 of the design): `wf/research/x34v2/power.py`. Take variance components from committed X1
   and X2 metrics only.
5. Probabilities for §2 and the outcome table, committed before any data.
6. Method review (fresh subagent, file paths only), saved verbatim; fix or answer everything. Then the implementation
   review, the same way.
7. `notes/research/X34v2_summary.md` in plain words: NOT frozen, NOT approved, nothing run on GPU; owner decisions.

## Decisions taken, and why

- **Practice competence readings were NOT opened.** The brief said to use practice results for feasibility, but the
  frozen practice design (`x34_practice_design_2026-12-12.md` §6) seals them until the owner records the
  construction choice, and the status file (`status_2026-12-13.md` on `origin/research/post-course-2026-12`) and PC-98
  confirm they remain sealed. The only practice facts used are those already committed: the infrastructure gate
  reported passed, the job's wall time and its ledger actual. Feasibility claims in the design are therefore about
  build yield and cost, not competence.
- **BabyAI's new contribution is an uncertain class with exact references.** This is the cleanest available test of
  the account's main prediction (a larger goal effect where the outcome is unsettled). The goal-independent logging
  makes the reference goal-free by construction, so any goal effect there is inappropriate.
- **No reversal is predicted** for off-the-shelf models in any v2 environment. Only anti-informative training
  coupling predicts reversal, and that is testable only in the house world.
- **v1 constructions are kept as they are.** The owner's open choice between the designed and cue-balanced
  constructions (constructions note §0) is not pre-empted. v2 reports both S populations.
- **Nats margins (0.10) for T2 and T3** are a placeholder choice and must be justified by the power simulation before
  any freeze.
- **The mechanism account in design §1 cites study codes** (W3, F2, F3b, DR3, B2, B7Bt) from the program summary.
  The continuation should check each against the claims register entries and fix any mis-citation.

## Open owner decisions

- Whether to run X4 v2 at all. ICE ends 2026-12-17, and no compute after that is authorized.
- The designed against cue-balanced primary construction (inherited from v1, still open).
- Whether the U class and T2 and T3 enter as confirmatory or exploratory.
