# F1 run record

Design: `f1_coherence_design.md`, frozen at tag `research-F1-design-frozen-2026-12-11` (058db6e). ICE checkout:
`/storage/ice1/2/1/gmat3/research/F1/code`, detached at the tag. **Do not pull anything into it**: every run must be at
the tag's commit. Items: `research/F1/items/items_f1.jsonl`, SHA-256
`bba0d3ba8b26c1f1b8ea4028b90d01e69ccba4ccba4a133e71bb40b5f307c042`.

| Job | What | Commit | State when recorded (2026-12-11, 06:47 EST) |
|---|---|---|---|
| 7689345 | CPU: tests, including real TextWorld worlds | df649be | done, 35 passed |
| 7689346 | CPU: item build | df649be | done, 300 of 300 worlds |
| 7689347 | CPU: power simulation | df649be | done |
| 7689544 | CPU: tests at the freeze tag | 058db6e | done, 35 passed |
| **7689545** | GPU (L40S, limit 4:00): smoke, gate, main run | 058db6e | pending (priority) |
| **7689546** | CPU: analysis and report, `afterany:7689545` | 058db6e | pending (dependency) |

Submitted from the checkout:

    sbatch -A coc -q coc-ice -p ice-gpu --export=ALL pace/f1_gpu.sbatch
    sbatch -A coc -p ice-cpu --dependency=afterany:7689545 --export=ALL pace/f1_cpu.sbatch

Before the freeze, with no model loaded: the four real tokenizers passed the tokenization checks on two worlds in the
job's own environment, and an independent macOS build gave the same 4,200 item hashes. The last implementation check
read commit 501ba8e; after it, the gate's cost margin was changed from 80% to 85% of 3.6 h and its per-model allowance
from 120 to 60 s, because the tokenization check takes about 5 minutes per model.

**Ledger:** 4.0 GPU-h reserved for F1 (cap 5).

**If something goes wrong**
- *The gate fails* (`gates/smoke_gate.json` has `"pass": false`; the job's log says "STOPPED BY THE SMOKE GATE"): no main
  run, and the analysis exits without a report. Release the unused reservation. Nothing is resubmitted.
- *Infrastructure failure in the main run* (one resubmission at most): resubmit the GPU job with `--time` no longer than
  5 h minus the time already used, then a new analysis job. It skips the smoke and resumes the saved scores.
- *A re-tag* (bug fix with no scores read): move the old `smoke/` directory aside first.

**Outputs:** `research/F1/gates/smoke_gate.json`, `runs/chat/<model>/` (scores, run record, timing, tokenization record),
`analysis/metrics.json`, `analysis/report.md`, `analysis/SHA256SUMS`.
