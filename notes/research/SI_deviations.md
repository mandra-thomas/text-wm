# Selective-invariance pilot: deviations from the frozen design

Append-only. Each entry is dated and written before any result it could affect exists. Frozen design:
`selective_invariance_design.md` at tag `research-SI-design-frozen-2026-12-09` (0023936).

## D-SI-1 (2026-12-09, after the tag, before any GPU job was submitted): the GPU-hour guard's start date

**What.** `scripts/research/SI_budget.py` summed the GPU-hours of `SI-` jobs from 2026-12-10 by default. GPU jobs
submitted on the freeze day (2026-12-09) that ended the same day would not have been counted, so the owner's hard
15 GPU-hour cap could have been exceeded without the guard noticing. Found while preparing the submission, before
any GPU job existed.

**Change.** The default start date is 2026-12-09. Every `SI-` job before the freeze was a CPU-only job (dry runs
7655324 and 7655526, probe build 7655791; no GPUs allocated), so nothing spurious is counted. A test checks the
default. No estimand, rule, arm, probe, metric or threshold changes.

**Tag.** The job scripts require HEAD to be at a `research-SI-design-frozen-*` tag for the smoke run and differ from
it only under `notes/` for later stages, so the fix is tagged `research-SI-design-frozen-2026-12-09-r1`. The
original tag is not moved. No data exist from either tag.
