# EXP2 (NGC4666) implementation report, 2026-12-20

Design: `EXP2_nongoal_controls_4666.md` (draft revision 4, not frozen; revision 3 was reviewed, revision 4's changes await independent review). This report says what was built for
the freeze, how it was tested, what the code decided where the text was silent, and the owner's pre-freeze decisions,
taken on 2026-12-20 (design revision 4), with the code that implements them. No model was loaded and no score of this study exists.

## What was built

- `wf/research/ngc/params.py`: conditions, model specifications (pinned revisions, template and tokenizer settings,
  forbidden prompt strings, G2 target runs with their SHA-256), primaries per model, both tier ladders, gate
  thresholds, the frozen constants `FROZEN_G5_CACHED_ROUTINE`, `FROZEN_ZONE_BOUNDS`, `FROZEN_DECISION_LEVEL`
  (section 12 items 2 and 3) and `FROZEN_M4` (set in revision 4 to offered, (-0.25, 0.25, 0.75, 1.25), 1 - 0.05/3 and
  excluded; every job refuses while one is unset), the parameter-file
  reader (A1 holds B only since revision 4; refuses to run without it and refuses a file that carries a frozen key; handles every
  allowed value), the A2 smoke-record reader (refuses a tier other than the tier rule's, and a record missing a
  candidate's pace or G5 result) and the tier rule.
- `wf/research/ngc/builder.py`: population, frozen-sample check, assertion order, control object, the 14 condition
  prompts for both readouts, the no-task deletion, the G0 prompt checks.
- `wf/research/ngc/scorer.py`: a port of the wave B scorer at `de8312f` (needed for the serve2 stack; the shared
  `wf/scoring/logodds.py` on this branch predates it); plain and cached routines; the environment fingerprint on every
  record; the fixed-date render and its positive control for Ministral-3-8B.
- `wf/research/ngc/runner.py`: smoke, core and bracket jobs, game by game, per-item checkpoint and resume, G0 before
  any score (exit 2), the budget cap (exit 3), the one-time overrun stop (exit 4), the clean stop before the wall
  time (exit 5), the study lock (exit 6; one job at a time; a background heartbeat from acquisition, model loading included, and
  an ownership check before every item that stops a job whose lock was taken over), start, `loaded` and heartbeat events for the budget proxy,
  the bracket refusal until every core job is finished, the G2 rescore jobs (`<job>_<model>_r1`), smoke selection and
  the smoke summary that drafts addendum A2 (no contrast; flags masses below G4's thresholds).
- `wf/research/ngc/chain.py`: the job chain (section 7's queue order, one job at a time, resubmission after a clean
  stop, "not run (budget)" markers, the minimum budget for a step, the rescore phase and its record
  `rescore_<model>.json`; `chain start` refuses while any NGC4666 job is queued or the queue cannot be read); called at
  each job's end by `pace/ngc4666_chain_submit.sh`.
- `wf/research/ngc/gates.py`: G0, fingerprints, G1, G1b, G2 (against the stored files by SHA-256), G4, G5, the
  descriptive reproduction check (only for models that pass G2), and the scope of each failure; a rescored model is
  read from its `_r1` jobs; a `g2_only` mode for the rescore decision.
- `wf/research/ngc/analysis.py`: the estimands of section 5, game-clustered bootstrap, zones and readings of section
  8, robustness, neutral splits, strata, bracket, secondary scales, the multi-model statement, the per-item file; the
  yes/no item share, the pooled verb stratum (take against move, heat, cool, clean) and permutation p-values for the
  bracket split (review M6); `--g2-only`.
- `wf/research/ngc/mock.py`: mock scores with game clustering for the tests.
- Scripts: `scripts/ngc_builder_equality.py` (message level local, token level on the cluster),
  `scripts/ngc_recompute.py` (independent recompute, plain Python; intervals with numpy), `scripts/ngc_mock_rates.py`
  (reading rates and half-widths, output `EXP2_mock/NGC4666_mock_rates.json`).
- Jobs: `pace/NGC4666_{smoke,core,bracket}.sbatch` with the shared body `pace/_ngc4666.sh` (L40S only, one model per
  job, every cluster path from environment variables, start time `NGC_T0` set fresh at each job start, checks the
  serve2 versions, optional node-local model copy, explains each exit code, calls the chain at the end) and the guard
  `pace/_ngc4666_guard.sh` (tag name `research-paperA-EXP2-<label>`, annotated tag, HEAD at the tag, clean, A1 and A2 tracked at the tag and their SHA-256 in
  the note).
- Notes: "Implementation clarifications (2026-12-20)" in the design note (26 clarifications, the builder-equality
  record, the reading-rate section), `EXP2_RUNBOOK.md`.

## Tests

Run on CPU in the isolated environment (Python 3.12, torch 2.2.2, transformers 4.51.3), with
`NGC_RUNS_DIR` pointing at the archive's `text-wm-fix12/runs` so the whole-sample builder test runs. Result on
2026-12-20, after the review fixes: 154 passed, 1 expected failure (strict), in 7 min 8 s. After the revision 4
changes (2026-12-20): 175 passed, no expected failure, in 7 min 52 s (the `tests/test_ngc_*.py` files alone: 152; one
chain test that still expected four smoke submissions was corrected to the three core models). The suite is every
`tests/test_ngc_*.py` (builder, scorer, runner, chain, gates, guard, reported quantities, analysis, mock calibration)
plus the existing `tests/test_sizes.py`, `test_rq1v.py`, `test_rq1.py` (the wave B builders the new builder must
equal). The chain tests include an end-to-end run of the real job script and chain hook with a fake `sbatch`. Before
revision 4, one test was a strict expected failure naming Ministral-3-8B's reading-rate shortfall; it is now replaced by
`test_ministral_rates_fall_short_hence_excluded` (decision 3 below), and the new `tests/test_ngc_budget.py` covers the
G5 check and the budget accounting. Tests that need the four pinned study tokenizers cannot run locally (none is cached) and are
cluster checks before the freeze (below).

## Response to the code review of 2026-12-20

An independent review (one blocking, six major and nine minor findings) was answered as follows; the full response is
in the review file's "Response" section. B1 (the mock's numerator-G covariance and the reading rates) is handled by a
separate task. M1: one job at a time through a chain with a study lock, a clean stop before the wall time and a
minimum budget per step. M2: a rescore phase with its record, `_r1` jobs and a G2-only analysis. M3: section 12 items 2
and 3 as code constants set in the freeze commit; A1 carries B and M4 only (history; since revision 4 A1 carries B only). M4: the job guard. M5: fifteen boundary
tests; the four surviving mutations are now caught. M6: the three missing reported quantities. m1 to m9: done (m3 in
the runner, m5 to m7 as clarifications 9, 10 and 21, m9 in the runbook's section 7). Two choices of the implementing
sessions were accepted by the main session: a smoke step needs only the load time (plus the clean-stop margin), and
`NGC_T0` is set fresh at each job start.

## Implementation facts and clarifications

All are listed in the design note's "Implementation clarifications (2026-12-20)". None changes an estimand, gate,
threshold, zone, level, sample or decision rule. Two concern only the mock: the item SDs (the design's SDs for the
two-candidate readout of three models, stored-sample SDs elsewhere) and the mock competence successes' two-candidate
mean raised from 5 to 8 nats, because with 5 the mock's own G1b AUC was 0.72, at the gate's edge; that is a property of
the mock, not of a rule.

Added this session: the Ministral-3-8B two-date check had no positive control on the cluster stack. If transformers
5.23 no longer read the patched `datetime`, both renders would be identical and the check would pass vacuously. The
check now also renders a probe template that prints `strftime_now` and requires each fixed date to appear; a local test
covers the probe.

## Cluster checks that must pass before the freeze tag

(Commands in `EXP2_RUNBOOK.md`, step 0.)
1. Token-level builder equality for each of the three core models (Ministral-3-8B optional since revision 4): conditions 1 to 3, both readouts, and the competence set,
   NGC4666 encoder against the wave B encoder at `de8312f`, with each model's pinned tokenizer. Message-level equality
   already passed locally (10,148 message lists identical; a one-character perturbation caught).
2. Stored token-id comparison for Qwen3-8B and Llama-3.1-8B against the digests of the wave B rescoring check.
3. Ministral-3-8B two-date render with its positive control, and no "The current date" or "Le Chat" in any prompt:
   no longer required since revision 4 (Ministral-3-8B excluded); optional, as a record.
4. The sacct output format on the cluster (`sacct -n -P -X -j <past job id> -o JobID,JobName,ElapsedRaw,AllocTRES,State`):
   confirm the `gres/gpu` spelling of AllocTRES that `budget.GPU_RE` parses.

## Owner decisions before the freeze: decided 2026-12-20 (design revision 4)

The owner took these decisions on 20 December 2026, before any score of this study exists. The note records them in
its "Revision record, 2026-12-20: owner pre-freeze decisions (revision 4)" and in the sections and clarifications
(2, 20, 27, 28, 29) named there.
1. **Section 12 item 2: decided, offered subject to G5.** `FROZEN_G5_CACHED_ROUTINE = "offered"`. A model's core,
   bracket or rescore job uses the cached routine only after a verified smoke pass: `runner.verify_g5` recomputes G5
   from the model's smoke rows on disk before the job lock and the model load, and refuses the job ("G5 check
   refused") if the smoke record disagrees with the rows in either direction (clarification 27). The smoke cost rises
   by 840 sequences per model.
2. **Section 12 item 3: decided, kept.** ±0.25 zones and the 98.33% level for every model (`FROZEN_ZONE_BOUNDS`,
   `FROZEN_DECISION_LEVEL`).
3. **Ministral-3-8B's reading rates: decided, excluded from the run on precision grounds, documented before any
   score.** Its four section 11 requirements fall short under the calibrated mock: "full" at a planted assertion share
   of 1 (two-candidate 90.0%, yes/no 94.0%), "about zero" at role share 0 (76.5%, 84.0%), "reversed" at role share
   −0.5 (84.5%, 90.0%) and "readout-dependent" (87.5%); the three core models meet every requirement in both
   readouts (closest cell Qwen3-8B yes/no "about zero" at role share 0, 97.0%). `FROZEN_M4 = "excluded"`; the ladder
   is the three-core-model one (Qwen3.5-9B, Qwen3-8B, Llama-3.1-8B), L40S. The former strict expected failure is
   replaced by `test_ministral_rates_fall_short_hence_excluded` (the exact shortfall from the rates file, SHA-256
   `df9aec43…7edf40`, and the exclusion) and `test_stored_rates_meet_the_design` over the core models (clarification
   29). Ministral-3-8B's code paths remain, unused.
4. **Budget record: decided, scheduler-accounted GPU use is authoritative.** New module `wf/research/ngc/budget.py`:
   per job of the study, the larger of sacct elapsed time times allocated GPUs and the logged time; conservative
   fallbacks when sacct is unavailable (logged + 0.1 h, granted wall time for unfinished or unlogged jobs); the job
   logs alone only without any scheduler (the tests). The runner's hard stop and the smoke summary use it (the running
   job excludes its own id and counts itself from its start), and `chain reconcile` (also run automatically at every
   budget stop and at the end of a phase, report only) writes `budget_reconciliation.json` with the ledger command
   and a flag when the ledger differs from the sacct total by more than 0.05 h (clarifications 20 and 28).
5. **Proposed ceiling: B = 50 GPU-h**, fixed in addendum A1 after the freeze; a draft A1 with the tier figures is at
   the end of the note. The remaining GPU allocation is not verified, and no A1 file is committed.

## After the freeze (not decisions of this design)

Addendum A1 (B only, since revision 4) before any smoke; addendum A2 (smoke record and tier) before the full run. Both are tagged;
the jobs refuse to run without their files.
