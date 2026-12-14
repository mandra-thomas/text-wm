# DR3: run record

Design: [DR3_design.md](DR3_design.md). ICE layout: `/storage/ice1/2/1/gmat3/research/DR3/`: `code/` (a clean clone at
the freeze tag for every job after the freeze), `probes/` (`probes_timing.jsonl`, `probes_calib.jsonl`, `probes.jsonl`,
`DR3_refs.json`), `timing/`, `smoke/`, `calib/`, `gate_calib.json`, `runs/` (`D/<arm>/seed<s>` or `A/seed<s>` and
`B/<arm>/seed<s>`, `ASSIGNED`, `gate_platform.json`, `ADAPTERS.sha256`), `MAIN_END`, `analysis/`, `fetch/`, `logs/`,
`JOBS`, `COMMIT`.

## Before the freeze (no model of any coupling arm trained; no goal effect computed)

| Job | What | Result |
|---|---|---|
| 7708913 | CPU, commit 4a2959e: `DR3_build_probes.py` builds the three fresh probe files with B2's frozen builder and the main file's exact references | `probes_timing.jsonl` (seed 2039, LR1, 2,520 probes) `57b5012d…`; `probes_calib.jsonl` (2031, LR1, 2,520) `1483fa03…`; `probes.jsonl` (2032, LR1 and LR9, 5,040) `373d0fcd…`; `DR3_refs.json` `456ae84e…`. No non-finite reference. Exact excess −1.948, −0.962, 0, +0.887, +1.588 nats; LR9 legitimate effect +0.480 |
| 7708914 | **Timing smoke**, one H200, commit 4a2959e, 4 min 29 s (0.075 GPU-h; 0.25 reserved in the ledger, 0.17 released). Qwen3-1.7B-Base fetched to node-local disk (9 s, SHA-256 verified); data generation and tokenization timed (r0 and r0_LR9 at 20,000 episodes, the goal-free tester at 80,000); one goal-free stage-A run (12,800 episodes, 200 steps, 3e-4) scored on the neutral line only on the throwaway timing file; adapter deleted | 0.2855 s a step; 8.4 s to score 2,520 probes on one line; peak 36 GB; load 2 s; about 45 s process start-up a run; no straddling. No treatment contrast exists in its outputs |

| 7709674 | CPU, commit 59aec81 (after both reviews): the DR3, DR2 and DR test suites on ICE (bash 5.1) | 65 passed |

| 7709847 | CPU, at the freeze tag `research-DR3-design-frozen-2026-12-12` (409d7e8), ICE checkout `code/` clean at the tag | 65 passed |

Ledger: DR3 cap 3.0 (calibration, including this smoke); 0.08 reserved after the release.

## Submission

**2026-12-12 17:28 EST: calibration only, submitted by hand** (the coordinator relayed the owner's pre-authorization of
up to 3 GPU-h for contrast-blind calibration; the main job's 8.83 GPU-h waits for an explicit go-ahead). Submission-mechanics
note, not a deviation: `DR3_submit.sh` submits the whole chain, so the calibration job was submitted alone with exactly
the script's parameters, from the ICE checkout clean at `research-DR3-design-frozen-2026-12-12` (409d7e8), after the
probe and reference hashes were checked and `COMMIT` written:

    sbatch -A coc -q coc-ice --nice=300 -t 2:40:00 --deadline=2026-12-15T20:00:00 \
        -o $R/logs/calib_%j.out pace/research/DR3_calib.sbatch          # job 7709979

Ledger: `reserve DR3 2.670` ("DR3 calibration only (contrast-blind; owner pre-authorized): 1 GPU (H100/H200) x 2:40,
deadline 15 Dec 20:00; main NOT submitted"); DR3 now 2.75 reserved of the 3.0 cap. No main or analysis job is queued.
The design requires no chaining: the main job reads `gate_calib.json` itself when it is submitted. When the go-ahead
comes, submit the main job and the analysis by hand:

    sbatch -A coc -q coc-ice --nice=300 -t 8:50:00 --deadline=2026-12-16T10:00:00 \
        -o $R/logs/main_%j.out pace/research/DR3_main.sbatch
    sbatch -A coc -q coc-ice --nice=300 --dependency=afterany:<main id> -o $R/logs/analysis_%j.out pace/research/DR3_analysis.sbatch

### The planned full chain (for reference)

After approval, from the ICE checkout at the freeze tag:

    python3 .../ledger.py reserve DR3 2.67 --jobs pending --note "DR3 calibration, 1 GPU x 2:40"
    (main: the 9.0 GPU-h opened by the coordinator; reserve 8.83 for 1 GPU x 8:50)
    bash pace/research/DR3_submit.sh

which submits DR3-calib (2:40, deadline 15 Dec 20:00), DR3-main (8:50, afterok calib, deadline 16 Dec 10:00) and
DR3-analysis (CPU, afterany main), nice 300, H100 or H200 only.

## If something fails

- **Smoke gate fails:** the calibration job exits non-zero; the main job never starts (cancel it and the analysis); never retried.
- **Calibration "calibration failed: no recipe passes":** the main job starts, reads the verdict, does no work; the analysis
  writes the stopped report (platform limitation). Release the main reservation.
- **Calibration "incomplete", time-out, node failure:** no verdict. One resubmission of the calibration job within the
  remaining calibration cap (finished runs are skipped); resubmit the main and analysis jobs after it.
- **Platform gate fails:** training stops; never retried; the analysis prints estimates without readings.
- **Main infrastructure failure:** one resubmission with limit = 9.0 minus GPU time used, rounded down to 10 minutes;
  assigned seeds are completed before new ones. A time-limit kill is not an infrastructure failure.
- **Before any resubmission:** cancel the queued `DR3-analysis`/`DR3-final` job, then submit a fresh analysis job
  `sbatch -A coc -q coc-ice --nice=300 --dependency=afterany:<id> -o $R/logs/analysis_%j.out pace/research/DR3_analysis.sbatch`.
- **The analysis refuses (exit 3):** it queued itself for 16 December 10:30. Once no training can follow, run at once with
  `FINAL=1 sbatch --export=ALL -A coc -q coc-ice -o $R/logs/final_%j.out pace/research/DR3_analysis.sbatch`.
- **Two-stage resubmission order (noted by the confirming review):** a seed whose start crashed is neither assigned nor
  marked not assigned, so a resubmission retries it when the loop reaches it, possibly before later assigned seeds.
  Start selection is pre-treatment and the three-failure stop bounds it, so this cannot bias any contrast.
- **The analysis exits 4:** the provenance check removed every run: the checkout or `COMMIT` is wrong, not the runs.

## Calibration outcome

- 2026-12-12: DR3-calib 7709979 COMPLETED (exit 0) in 1:02:07 on one H100 (about 1.04 GPU-h). Smoke gate passed; no
  retries. Verdict `gate_calib.json` (SHA-256 `2e056330…`): **pass, recipe D3** (direct from the base model at 3e-4),
  phase 1. D3: 8 of 8 seeds competent; D1: 8 of 8 (recorded, not chosen: the order is strict). Neutral-line competence
  only; no aligned or other row exists in any calibration file. D3 runs: sighting prediction 0.78 to 0.90 (exact 0.80),
  certain-success 0.81 to 0.92, retry registration 8.6 to 10.4 nats, AUC 0.98 to 1.00. D1 runs: sighting 0.75 to 0.85,
  registration 6.3 to 9.1, AUC 0.96 to 0.97 (both from `gate_calib.json`). Every run stable; about 202 s per run (faster
  than the 264 s projected).
- Ledger: 1.63 of the 2.67 reservation released; DR3 now 1.12 reserved of the 3.0 cap.
- The main job is **not submitted**; it waits for the coordinator's go-ahead (commands above).

## Main submission

- **Approval:** approved 2026-12-12 18:40 EST by the coordinator under the owner's delegation; no owner reply within
  the window. DR3 cap raised to 12.0.
- **Ledger:** `reserve DR3 8.830` ("DR3 main: 1 GPU (H100/H200) x 8:50, deadline 16 Dec 10:00; approved 2026-12-12
  18:40 EST by the coordinator under the owner's delegation"), made before submission with jobs "pending"; it is for
  job 7711143. DR3: 9.95 reserved of 12.0.
- **Submitted by hand, exactly as above**, from the ICE checkout clean at `research-DR3-design-frozen-2026-12-12`
  (409d7e8, equal to `COMMIT`), after checking that `gate_calib.json` passes with recipe D3:
  - DR3-main **7711143** (1 GPU, H100 or H200, `-t 8:50:00`, `--deadline=2026-12-16T10:00:00`, nice 300);
  - DR3-analysis **7711144** (CPU, `--dependency=afterany:7711143`); `JOB_FINAL` holds 7711144.

## Main outcome

- DR3-main 7711143 COMPLETED in 8:23:59 on one H200 (8.40 GPU-h of the 8.83 reserved; the coordinator released 0.43).
  It stopped on its time budget ("time budget: 1584s left, seed 1423 needs about 1644s: stopping"), with `MAIN_END`
  reason "time budget" and 0 failed runs. Seeds 1400 to 1422 were assigned: 23 runs in each of the six arms, all
  finished, and 138 adapters hashed in `runs/ADAPTERS.sha256`. The design expected 14 to 16 seeds; runs took about
  3.6 minutes each. No run was retried.
- Platform gate (after seeds 1400 and 1401): pass, 3 of 4 uncoupled-arm runs competent (r0 at seed 1400 was not).
- DR3-analysis 7711144 (CPU) COMPLETED in 59 s and wrote `analysis/DR3_metrics.json`, `DR3_report.md` and `SHA256SUMS`.
- The coordinator's copy-off to `text-wm-runs-archive/research_2026-12/DR3/` was running when the results were written.
- Storage: 9.7 GB under `runs/`, more than the design's stated 7 GB because 23 seeds ran.
- Results: [DR3_results.md](DR3_results.md).
