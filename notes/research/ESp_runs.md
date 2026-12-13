# ESp: run record

Design: [ESp_design.md](ESp_design.md) (version 3 with the implementation clarifications of section 20). Nothing is frozen
or submitted. The coordinator freezes (annotated tag) and submits after approval. Under the owner's delegation, the
coordinator may do this once both independent reviews have passed with their blocking findings fixed, which they have.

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
