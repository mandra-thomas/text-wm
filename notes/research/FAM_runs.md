# FAM: run record

Design: [FAM_design.md](FAM_design.md). ICE directory `/storage/ice1/2/1/gmat3/research/FAM` (code checkout in `code/`, cloned from a git bundle). Probe file: `probes/probes.jsonl`, a copy of B2's (SHA-256 `39bb76e7faa06422dd845d5641507d0e930d59c7f22967dfe439fe525857b847`, identical to `B2_probes.sha256`). Ledger study FAM, cap 7.0 GPU-h.

## Before the freeze (no score read)

| Job | What | Result |
|---|---|---|
| 7702377 | engineering probe (`pace/research/FAM_engprobe.sbatch`, commit faaf076, H100, 1 min 27 s, nice 300): download of `Qwen/Qwen3-1.7B-Base` at `ea980cb0…` to node-local `/tmp`, SHA-256 verified, deleted at exit; tokenization of every B2 probe and of 16,000 training sequences; one tiny S run for throughput, its scores deleted unread | 0 straddles; replies' first tokens always differ; no BOS added; longest sequence 103 tokens; 0.50 s a training step; 33 s to score one world; peak 37 GB; full run projected at 354 s. Ledger: 0.25 reserved, 0.22 released after the job |
| (login node) | `scripts/research/FAM_extract_b2_reference.py` on B2's frozen `B2_metrics.json` | `FAM_b2_reference.json`, 84 OLMo runs, source SHA-256 `a4e600bd…` |
| (login node) | stability rule checked on B's and B2's existing training logs | flags 0 of 180 OLMo-2-1B runs and 10 of 12 OLMo-2-7B runs (B's ten unstable runs) |
| 7702811 | CPU, 15 s, commit ce34c9d: `FAM_extract_b2_items.py` on B2's 84 OLMo score files (read only) | `FAM_b2_items.json`: per run, mean goal effect on the retry items it registers, for spread condition 5's positive control; OLMo reads "replicated" on seeds 3–6, 3–7, 3–8, 3–10 and all 12 |

## Submission (2026-12-12)

Frozen at the annotated tag `research-FAM-design-frozen-2026-12-12` (commit 86d6144). The ICE checkout `code/` is at the tag with a clean tree. Submitted with `bash pace/research/FAM_submit_chain.sh` from it, nice 300; job ids are written to `/storage/ice1/2/1/gmat3/research/FAM/JOBS`. Ledger: 6.92 GPU-h reserved for the chain (plus 0.03 for the engineering probe: 6.95 of the 7.0 cap).

| Job | What | Depends on | Limit |
|---|---|---|---|
| 7702828 | FAM-calib (GPU, H100 or H200): fetch and check the backbone, B2's smoke and smoke gate, three calibration runs (S, LR9, seed 900), calibration gate, then the untrained backbones scored in the time left | none | 0:40 |
| 7702829 | FAM-main (GPU, H100 or H200): the planned runs in order, with the time-budget stop | afterok 7702828, and both gate files pass | 6:15 |
| 7702830 | FAM-analysis (CPU): metrics, automatic report, SHA256SUMS; refuses while training could still follow | afterany 7702829 | 1:00 |

## If something fails

**First rule: no contrast may be computed while training could still continue, and no training may follow once one has been.** Do not open score files. Do not move the ICE checkout from the freeze tag.

- **The calibration job ends with exit 75 ("incomplete") or dies before its gates (infrastructure).** The main job is cancelled by Slurm; the analysis refuses and has queued `FAM-final` for 16 December 19:30 (one queue slot). Once, within the cap (release the failed job's unused reservation first): check that no other FAM job but `FAM-final` is queued, then from `code/`:
  `STAGE=calib sbatch --parsable --export=ALL -A coc -q coc-ice --nice=300 -p ice-gpu -t 0:40:00 --deadline=2026-12-16T12:40:00 -J FAM-calib -o ../logs/calib_%j.out pace/research/FAM_runs.sbatch`
  then, with its id as `J1`: `STAGE=main sbatch --parsable --export=ALL -A coc -q coc-ice --nice=300 --kill-on-invalid-dep=yes -p ice-gpu -t 6:15:00 --deadline=2026-12-16T18:15:00 -J FAM-main -o ../logs/main_%j.out --dependency=afterok:$J1 pace/research/FAM_runs.sbatch`
  and the analysis: `sbatch --parsable -A coc -q coc-ice --nice=300 -J FAM-analysis -o ../logs/analysis_%j.out --dependency=afterany:<main id> pace/research/FAM_analysis.sbatch` (cancel the queued `FAM-final` first, and remove `JOB_FINAL`, so that at most three FAM jobs are queued). Finished runs and calibration runs are skipped; an interrupted run resumes (stable backbone path).
- **A gate fails on its criteria** (smoke gate, calibration "competence failed", `STOP_PROVENANCE`). Never resubmit. The analysis writes the report without readings.
- **The main job dies (node failure).** Once, within the cap: resubmit `FAM-main` and the analysis as above (without `--dependency=afterok`).
- **The main job ends by "time budget".** By design; nothing to do.
- **The analysis refuses (exit 3).** It has queued itself as `FAM-final` for 16 December 19:30. **Exit 2** with `logs/ANALYSIS_REFUSED.txt`: the checkout is dirty or off the tag; restore it and resubmit `pace/research/FAM_analysis.sbatch`. To re-analyse after a stopped-chain report, move `analysis/` aside first.
- **Unused reservation.** If the main job never runs, release its 6.25 GPU-h in the ledger.

## Outcome (2026-12-12)

7702828 (20 min, H100), 7702829 (3 h 43 min, H100; 60 runs, ended "complete", no retry) and 7702830 (analysis) all COMPLETED; 4.05 GPU-h (plus 0.03 for the probe). The calibration gate selected $3 \times 10^{-4}$; no second rate passed, so the robustness subset did not run. Results: [FAM_results.md](FAM_results.md); the automatic report and checksums are in [FAM_analysis/](FAM_analysis/); the metrics are on ICE in `research/FAM/analysis/`. Release 2.87 GPU-h of the reservation (6.92 reserved, 4.05 used).
