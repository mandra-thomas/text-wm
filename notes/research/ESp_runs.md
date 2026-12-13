# ESp: run record

Design: [ESp_design.md](ESp_design.md) (version 3 with the implementation clarifications of section 20). Frozen at the
annotated tag `research-ESp-design-frozen-2026-12-13` (commit 3d09b84) and run as the fuller version (section "Freeze,
submission and runs" below). Results: [ESp_results.md](ESp_results.md).

## Before the freeze (CPU only; no model scored; no GPU used)

| Job | Commit | What | Result |
|---|---|---|---|
| 7722038 | 4a9fbd3 | `ESp_tests.sbatch` on the development checkout `research/ESp/dev`: probe file and references against `ESp_probes.sha256`, the test suite, the planted acceptance run (400 simulations at each noise level) | hashes match on ICE (the references too); 11 passed; every planted learner passed |
| 7722134 | 1476ccf | the same, after the implementation review's fixes | hashes match; 16 passed; all pass |
| 7722211 | dbaf09c | the same, at the freeze-ready code | hashes match; 16 passed in 28 s; all 25 planted learners pass at calibrated noise. The record is [ESp_planted_acceptance.json](ESp_planted_acceptance.json). The pessimistic shortfalls (reported, not asserted) are exponential attenuation at 0.30 (forbidden 2.2%), the masked platform artifact (expected 80%), and the DR3-like lock (forbidden 4%) |

Commits after dbaf09c changed documentation only (`notes/`). Code, tests and job scripts are identical to dbaf09c.

**Timing evidence.** No ESp timing smoke was run or is needed.
- Scoring rates are measured on the same scorer and models: `final_score_sec / n_score_rows` from every source run.
- The in-process adapter swap was measured by DR3p's contrast-blind smoke, job 7721714: 0.52 s per swap on an H200 for
  Qwen3-1.7B.

**Scratch on ICE:** about 0.1 GB under `research/ESp/`, mostly the development checkout. The scores will add under
50 MB.

## Freeze and submission (for the coordinator)

1. Tag the reviewed commit on `research/ESp`: `research-ESp-design-frozen-2026-12-1X` (annotated). Make a clean ICE
   checkout at the tag in `/storage/ice1/2/1/gmat3/research/ESp/code`, for example from a git bundle, as for the other
   studies. The GPU and analysis jobs refuse to run unless HEAD carries the tag and the checkout is clean.
2. Ledger: reserve 1.0 GPU-hours for the minimal version (DR3's 138 Qwen adapters, one job of 1:00 on H100 or H200), or
   1.75 for the fuller version (adding one H200 job of 0:45 for W8d's 12 OLMo-7B and B2's 48 OLMo-1B adapters). Expected
   use is 0.30 to 0.52 (minimal) and 0.48 to 0.86 (fuller).
3. Submit from the checkout: `VERSION=minimal bash pace/research/ESp_submit.sh` (or `VERSION=fuller`). This submits
   ESp-qwen, [ESp-olmo] and ESp-analysis (CPU, afterany): at most three queue slots, nice 300, GPU deadline
   2026-12-16T10:00. Job IDs are appended to `research/ESp/JOBS`.
4. If a GPU job stops on its time budget (`scores/<platform>/END.json` reason "time budget"), run a planned
   continuation. Cancel the pending analysis job first, then run
   `MODE=continue PLATFORMS_CONT=qwen LIMIT=<remaining cap> [DEP_EXTRA=<running ESp GPU job>] bash pace/research/ESp_submit.sh`.
   Finished models are skipped.
5. Infrastructure failures: one resubmission, which skips finished models and retries those with `ERROR.json`. A
   "commit mismatch" stop (exit 6) means scores exist from another commit: stop and decide; never delete them.
6. Copy-off: `research/ESp/scores/`, `analysis/`, `logs/`, `fetch/`, `JOBS`.

## Freeze, submission and runs (2026-12-13)

The coordinator tagged 3d09b84 as `research-ESp-design-frozen-2026-12-13` (annotated) and submitted the **fuller**
version from a clean ICE checkout at the tag (allocation decision 2 in the sprint log: reserve 1.75 GPU-hours, Qwen cap
1.0 on H100 or H200, OLMo cap 0.75 on H200). `JOBS` holds `7722238 7722239 7722240`.

| Job | Name | Resources | Start | End | Elapsed | Outcome |
|---|---|---|---|---|---|---|
| 7722238 | ESp-qwen | 1 × H100 80GB, 6 CPUs, 64 GB | 09:05:17 | 09:27:51 | 0:22:34 | `END.json` "complete", 0 errors; 138 models: 130 ok, 8 reproduction failed (all r0_LR9) |
| 7722239 | ESp-olmo | 1 × H200, 6 CPUs, 64 GB | 09:09:48 | 09:21:38 | 0:11:50 | olmo7 complete, 12 ok; olmo1 complete, 44 ok, 4 reproduction failed (all LR1 PR) |
| 7722240 | ESp-analysis | ice-cpu, 2 CPUs | 09:28:21 | 09:28:41 | 0:00:20 | `ESp_metrics.json`, `ESp_report.md`, `SHA256SUMS` written |

Times are EST, from sacct. Every model was scored at 3d09b84 (`END.json`, `DONE`, `check.json`). No continuation job
or resubmission was needed. The software, from `JOB_<id>.json`, was torch 2.14.1+cu126, transformers 5.23.0 and peft
0.22.0. Qwen3-1.7B-Base was fetched node-local at snapshot ea980cb0 (fetch record `fetch/fetch_record_7722238.json`).
The OLMo bases were read from `hfcache` (7B 7df9a825, 1B a1847dff).

**GPU use:** 0.57 GPU-hours (0:22:34 + 0:11:50) of the 1.75 reserved. The expected use was 0.48 to 0.86.

**Copy-off:** `text-wm-runs-archive/research_2026-12/ESp/` (scores, analysis, logs, fetch, probes, the pre-freeze test
outputs, `JOBS`, the bundle) with manifest `MANIFEST_ESp_2026-12-13_0933.sha256` (1,833 files). All 1,833 were
re-verified locally for the results note. `ESp_metrics.json` (sha256 38a4c368…) and `ESp_report.md` (4e39834a…) match
`SHA256SUMS` on ICE.

**Reproduction check.** Under the frozen rule, 8 of 23 r0_LR9 Qwen models and 4 of 12 OLMo-1B LR1 PR models failed,
each on the goal-effect Pearson only. The per-line check passed for every model. The platform rule (at most a fifth)
was met, so every platform was read. The coordinator recorded the decision to apply the rule unchanged in the sprint
log while the Qwen job was running. The log's clock label for that entry is "09:35". Its content matches the state
between 09:21:41 and 09:22:30 (see [ESp_results.md](ESp_results.md), section 2.5). The models that failed the check
were not scored on the ESp probes, because the frozen scorer stops there.

**Results note:** [ESp_results.md](ESp_results.md), with its post hoc scripts in `ESp_results_posthoc/` and its
independent review in [review_ESp_results_2026-12-13.md](review_ESp_results_2026-12-13.md).
