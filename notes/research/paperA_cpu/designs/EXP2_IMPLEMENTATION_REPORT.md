# EXP2 (NGC4666) implementation report, 2026-12-20

Design: `EXP2_nongoal_controls_4666.md` (draft revision 3, reviewed, not frozen). This report says what was built for
the freeze, how it was tested, what the code decided where the text was silent, and which decisions remain for the
owner before the freeze tag. No model was loaded and no score of this study exists.

## What was built

- `wf/research/ngc/params.py`: conditions, model specifications (pinned revisions, template and tokenizer settings,
  forbidden prompt strings, G2 target runs with their SHA-256), primaries per model, both tier ladders, gate
  thresholds, the frozen constants `FROZEN_G5_CACHED_ROUTINE`, `FROZEN_ZONE_BOUNDS`, `FROZEN_DECISION_LEVEL`
  (section 12 items 2 and 3; unset until the freeze commit, and every job refuses while unset), the parameter-file
  reader (A1 holds B and M4 only; refuses to run without it and refuses a file that carries a frozen key; handles every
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
2026-12-20, after the review fixes: 154 passed, 1 expected failure (strict), in 7 min 8 s. The suite is every
`tests/test_ngc_*.py` (builder, scorer, runner, chain, gates, guard, reported quantities, analysis, mock calibration)
plus the existing `tests/test_sizes.py`, `test_rq1v.py`, `test_rq1.py` (the wave B builders the new builder must
equal). The chain tests include an end-to-end run of the real job script and chain hook with a fake `sbatch`. One
test, `test_stored_rates_meet_the_design` (now for Ministral-3-8B only), is a strict expected failure by decision: it
names the reading-rate shortfall below. Tests that need the four pinned study tokenizers cannot run locally (none is cached) and are
cluster checks before the freeze (below).

## Response to the code review of 2026-12-20

An independent review (one blocking, six major and nine minor findings) was answered as follows; the full response is
in the review file's "Response" section. B1 (the mock's numerator-G covariance and the reading rates) is handled by a
separate task. M1: one job at a time through a chain with a study lock, a clean stop before the wall time and a
minimum budget per step. M2: a rescore phase with its record, `_r1` jobs and a G2-only analysis. M3: section 12 items 2
and 3 as code constants set in the freeze commit; A1 carries B and M4 only. M4: the job guard. M5: fifteen boundary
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
1. Token-level builder equality for each of the four models: conditions 1 to 3, both readouts, and the competence set,
   NGC4666 encoder against the wave B encoder at `de8312f`, with each model's pinned tokenizer. Message-level equality
   already passed locally (10,148 message lists identical; a one-character perturbation caught).
2. Stored token-id comparison for Qwen3-8B and Llama-3.1-8B against the digests of the wave B rescoring check.
3. Ministral-3-8B two-date render with its positive control, and no "The current date" or "Le Chat" in any prompt.

## Owner decisions before the freeze

1. **Section 12 item 2:** whether the shared-prefix cached routine is offered for G5, or plain passes only. The code
   handles both; the smoke cost rises by 840 sequences per model if offered. The decision is written in the note and,
   in the same freeze commit, as `FROZEN_G5_CACHED_ROUTINE` in `params.py`.
2. **Section 12 item 3:** confirmation of the ±0.25 zones and of the 98.33% decision level for every model; written in
   the note and as `FROZEN_ZONE_BOUNDS` and `FROZEN_DECISION_LEVEL` in the freeze commit.
3. **Ministral-3-8B's reading rates.** Under the calibrated mock (note, clarification 8 and the subsection
   "Mock-score reading rates (2026-12-20, calibrated mock): met in the three core models, not in Ministral-3-8B"),
   every reading that section 11 requires in at least 95% of mock datasets is met in the three core models
   (Qwen3.5-9B, Qwen3-8B, Llama-3.1-8B), in both readouts; the closest cell is Qwen3-8B yes/no "about zero" at role
   share 0 (97.0%). The decision concerns Ministral-3-8B only, whose four requirements fall short: "full" at a planted
   assertion share of 1 (two-candidate 90.0%, yes/no 94.0%), "about zero" at role share 0 (76.5%, 84.0%), "reversed"
   at role share −0.5 (84.5%, 90.0%) and "readout-dependent" (87.5%); its primaries' structure is borrowed from other
   models. The options, with their consequences, are listed in the note: accept the rates as a precision fact, demote
   Ministral-3-8B's primaries (or the model), change section 12 item 3 (zones and level, which nothing in the core
   models now calls for), or a design that adds games. This report recommends none of them. For information, not a
   decision: section 11's quoted item SDs and ICC were replaced by the stored values (the note's revision record of
   2026-12-20); a confirming review found the core-model result the same under section 11's literal values.
4. **Budget record (for the main session).** The runner's hard stop counts GPU time from the job logs under the
   study's output root (clarification 20, now with start, `loaded` and heartbeat events, and with one job at a time
   under the study lock, clarification 22); the note defines B by the project's GPU ledger. The runbook compares the two
   before the tier choice; if the owner wants the ledger to drive the stop directly, that is a code change before the
   freeze.

## After the freeze (not decisions of this design)

Addendum A1 (B and M4) before any smoke; addendum A2 (smoke record and tier) before the full run. Both are tagged;
the jobs refuse to run without their files.
