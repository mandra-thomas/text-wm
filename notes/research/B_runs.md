# Workstream B: run record

Design frozen at tag `research-B-design-frozen-2026-12-04` (commit fd66029). The grid submission was repacked into 6
jobs at 4d704ef (ICE's 50-job cap); the runs, gate and code paths are unchanged.

## Jobs (ICE, account coc, QOS coc-ice), submitted 2026-12-04

| Job | What | Depends on |
|---|---|---|
| 7528506, 7528507 | probes, LR1 and LR9 (CPU) | none |
| 7528508 | probes concatenated, SHA-256 written (CPU) | afterok both |
| 7528509 | smoke: arms Q, T, PR, C on 500 trajectories, midpoint scoring (GPU) | afterok 7528508 |
| 7528510 | learning-rate runs (S, LR9, seed 900) at 1e-4, 3e-4, 1e-3, then `gate.json` (GPU) | afterok 7528508 |
| 7528616–7528621 | grid, one job per generator x seed: 12 base-model arms, then 5 Instruct-backbone arms (GPU) | afterok 7528509, afterany 7528510, and `gate.json` passing (checked in the job) |

An earlier smoke job (7527338, pre-review code) was cancelled before it started.

## Outputs

`/storage/ice1/2/1/gmat3/research/B/` (probes/, hp/, runs/<base>/<gen>/<arm>/seed<k>/, logs/, runlists/), copied off ICE by
`scripts/research/preserve_from_ice.sh` (in branch research/post-course-2026-12).

## Smoke readout and gate

(filled in when they exist, before any grid result is read)
