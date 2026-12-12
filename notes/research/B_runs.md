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

### Smoke (job 7528509, completed 2026-12-04 01:29, 8 min 20 s on one H200)

Pipeline check only: arms Q, T, PR and C on 500 LR9 trajectories, one epoch, seed 901, commit 4d704ef (clean tree).
No goal-effect quantity was computed or read from it.

| Arm | Sequences (main + auxiliary) | Supervised tokens (weight) | Steps | Train time | Val loss / token | Score rows (final, mid) | Median two-candidate mass |
|---|---|---|---|---|---|---|---|
| Q | 500 + 426 | 17,320 | 8 | 13.8 s (first run, includes warm-up) | 0.104 | 12,600, 3,600 | 0.866 |
| T | 500 + 0 | 18,423 | 8 | 2.7 s | 0.087 | 25,200, 7,200 (two tag modes) | 0.870 |
| PR | 500 + 0 | 17,661 | 8 | 2.5 s | 0.107 | 12,600, 3,600 | 0.849 |
| C | 500 + 58 | 18,597 | 8 | 2.4 s | 0.090 | 12,600, 3,600 | 0.906 |

All four wrote DONE, both adapters (93 MB each), train_log, val.json, scores and run_meta (git commit, GPU, torch,
transformers, peft, input hashes). No supervised span straddled a token boundary (straddle 0 in training data and in
all score rows). Every arm drew the same informed share (0.807), as the common-random-numbers design requires.

Cost implication: training is about 0.33 s per optimizer step on an H200, so a full run (626 steps) is about 3.5 min of
training plus about 2 min of loading and scoring, roughly 6 GPU-min (H200) and an estimated 12-20 GPU-min on an L40S or A40.
The primary grid plus the Instruct expansion (102 runs) is therefore about 10-30 GPU-h depending on GPU type. The upper
end exceeds the 20 GPU-h workstream ceiling only if every run lands on the slowest GPU; the 7B expansion is decided
from the measured grid cost, not from this estimate.

The median mass after 8 steps (0.85-0.91) is below the gate's 0.90 threshold for some arms; the gate is applied to the
full-length learning-rate runs, not to the smoke, so this is recorded and not acted on.

### Operational changes (no effect on runs or analysis)

- 2026-12-04 04:40: time limit of 7528510 (learning-rate runs and gate) lowered from 3:00:00 to 2:00:00 with
  `scontrol update`, to backfill sooner; the smoke implies about 1 h at most on the slowest GPU.
- 2026-12-04, after the gate: time limits of the grid jobs 7528616-7528621 lowered from 7:00:00 to 4:30:00
  (17 runs per job at the measured ~3.5 H100-min each is about 1 h on an H100, about 3.5 h on the slowest GPU).
  Runs resume per unit, so a job cut by its limit is resubmitted with the same run list.

### Gate (job 7528510, completed 2026-12-04, 10 min 38 s on one H100; three runs plus the gate)

Learning-rate runs: S arm, LR9, seed 900, 20,000 trajectories, 2 epochs, 626 optimizer steps, about 126-129 s of
training each, identical data (sha 965b9848...) across rates.

| Learning rate | Validation loss per supervised token |
|---|---|
| 1e-4 | 0.07815 |
| 3e-4 | 0.07757 |
| 1e-3 | 0.07715 (chosen) |

The chosen rate is the largest of the three tried; the three validation losses differ by about 1%, so the choice is
not sensitive to it. The grid uses 1e-3 (read from gate.json by every grid job).

Gate on the chosen run, 1,200 `int` probes x 3 task lines (3,600 rows), all four criteria met, `pass: true`:

| Criterion | Threshold | Measured |
|---|---|---|
| KL(exact interventional, model), mean | at most half the history-blind baseline (0.309), so 0.154 | 0.0094 |
| AUC, unsettled vs settled probes (aligned task line) | 0.90 | 0.954 |
| AUC, high vs low stratum among unsettled probes | 0.90 | 1.000 |
| Median two-candidate mass | 0.90 | 0.9995 |

So the S-trained 1B model reproduces the exact interventional success probabilities closely (mean KL about 3% of the
history-blind baseline's). The grid jobs 7528616-7528621 were released by this gate automatically.

Measured cost: about 3.5 GPU-min per 1B run on an H100 (training about 2 min plus loading and scoring).

## Status (2026-12-05 ~20:00 EST; no score read)

- Grid jobs 7528616 and 7528617 completed (56 min 38 s and 57 min 00 s). 34 of the 102 grid runs have `DONE`: the 17
  arm-backbone combinations of run lists `grid_LR1_s0` and `grid_LR1_s1` (12 base-model arms and 5 Instruct-backbone
  arms, generator LR1, seeds 0 and 1).
- Jobs 7528618-7528621 (the remaining run lists: `grid_LR1_s2`, `grid_LR9_s0`, `grid_LR9_s1`, `grid_LR9_s2`) are
  pending on priority.
- No analysis has been run and no probe score has been read. `scripts/research/B_analysis.py` pairs arms by seed and
  reports intervals only with at least two seeds, and the LR9 generator (needed for every legitimate-use estimand, LR9 minus LR1) has no finished run yet.
- 2026-12-05, operational: these jobs were held for about 20 minutes during the scratch-quota incident (shared README,
  OPS-1) and released unchanged.

## Status (2026-12-10): grid complete, analysed

- All six grid jobs COMPLETED: 7528618 (2026-12-06, 57 min 25 s, H100), 7528619 (2026-12-06/07, 2 h 13 min 33 s,
  L40S), 7528620 (2026-12-07, 57 min 17 s, H100) and 7528621 (2026-12-10 11:05 to 11:57, 51 min 42 s, H200), after
  7528616 and 7528617 above. All 102 runs (72 base, 30 Instruct) have `DONE`; every `run_meta.json` records commit
  4d704efd, clean tree, learning rate 1e-3 and probe file `b8f77cac...`.
- GPU-hours from `sacct` (one GPU per job times elapsed): smoke 0.14, learning-rate runs and gate 0.18, grid 6.89;
  7.21 in all, against the 20 GPU-hour ceiling. The 7B expansion was not submitted.
- Copied off ICE 2026-12-10 (`text-wm-runs-archive/research_2026-12/B/`, manifest `MANIFEST_B_2026-12-10_1214.sha256`,
  797 files identical to ICE; adapters listed with their ICE SHA-256 in `VERIFY_B_2026-12-10_1214.txt`, 102 adapter
  files of 3.28 GB on ICE only).
- Post-processing for D-B1 to D-B4 committed at 87726df and recorded as D-B5 (270b624) before any output was read; the
  frozen analysis and the post-processing were then run at 270b624. Results: [B_results.md](B_results.md).

## 7B expansion submitted (2026-12-10 ~14:45 EST)

The owner approved the pre-specified 7B expansion (design section 7) on 2026-12-10, after the 1B grid had been analysed
(`B_results.md`, d9d596a). The design's condition, that the measured 1B cost confirms it fits the 20 GPU-h budget, is met:
B had used 7.2 GPU-h.

The expansion is exactly as specified: `allenai/OLMo-2-1124-7B` (base, revision 7df9a825 in `olmo_revisions.json`), arms
S, P, PR, T, Q and M50, generator LR9, seeds 0 and 1. That is 12 runs, at the gate's learning rate ($10^{-3}$) with the same
probe file and the same frozen code (ICE checkout 4d704ef, clean). There are two jobs, one per seed, each running
its six arms in order:

- 7684028: `runlists/7b_LR9_s0.txt`
- 7684029: `runlists/7b_LR9_s1.txt`

Both were submitted with `RUNLIST=... OUTROOT=... PROBES=... GATE=... sbatch --export=ALL -A coc -q coc-ice -p ice-gpu -t 8:00:00 --nice=1500 --constraint="gpu-a100|gpu-h100|gpu-h200" pace/research/B_runs.sbatch`.
The constraint follows the job script's own comment that the 7B runs ask for A100, H100 or H200. The design estimate is
25–40 GPU-min per run, about 6 GPU-h in all.

**Reading.** The design's question for this expansion is "1B against 7B: does scale change the fraction of excess
learned and the spillover?" (section 6). With two seeds, every 7B quantity and every 1B-versus-7B comparison is
descriptive (D-B1). None enters the primary family, and none is read as "difference" or "no difference". It is analysed with the
same frozen `B_analysis.py` and `B_postprocess.py`.

### 7B expansion: out-of-memory on H100 and retry on H200 (2026-12-11)

- **The failure.** Job 7684028 (seed 0) started 04:29 on an H100 80 GB and FAILED after 7 min 28 s (0.12 GPU-h). It ran out of GPU memory in the first training step of the first run (7B, LR9, S, seed 0). PyTorch had 64.0 GB allocated and 13.5 GB reserved, and could not allocate 2.4 GB in `log_softmax` over the full vocabulary. The frozen training code takes a batch of 64 sequences with no micro-batching, so the 7B runs need more than 80 GB. No training step completed, and no score exists.
- **The retry.** Under the retry policy (one infrastructure retry), seed 0 was resubmitted as **7687623** with `--constraint=gpu-h200` (141 GB). The code, arguments, run list and output folder are unchanged. The run's own config check refuses to mix runs, and the earlier attempt left only `config.json` and the training metadata, which are identical. The allocator setting `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` was added; it changes memory management only, not the computation. The pending seed-1 job 7684029 was also restricted to H200.
- **If H200 also fails.** Making 7B fit on smaller GPUs would need gradient accumulation in the frozen code. That is a code change, which needs a deviation entry and a re-tag before any 7B data exists. It is not done automatically. The expansion would then be reported as not run.
- **Seed 1 (2026-12-11 05:38):** job 7684029 started on an H100 80 GB node before the H200-only constraint update took effect. It trained 20 steps and then FAILED with the same out-of-memory error (5 min, 0.08 GPU-h). No score exists. Its one infrastructure retry is job **7688327**, on H200 only, with a 4 h 30 min limit and `expandable_segments:True`. The seed-0 retry 7687623 (H200 only, 4 h 30 min) is still pending.

## 7B expansion: analysis (2026-12-12, descriptive only)

**Runs.** Both jobs COMPLETED: 7687623 (seed 0, H200, 1 h 23 min) and 7688327 (seed 1, H200, 1 h 16 min). All 12 runs have `DONE` (arms S, P, PR, T, Q, M50; LR9; learning rate 1e-3 from the 1B gate).

**Analysis.** ICE CPU job 7702280. It ran `pace/research/B_post7b.sh` from the B2 checkout (tag `research-B2-design-frozen-2026-12-11`), which first checks that `B_analysis.py`, `B_gate.py` and the house modules are as frozen and that `B_postprocess.py` is as of 87726df. Outputs in `/storage/ice1/2/1/gmat3/research/B/analysis_7b/`: `B_7b_metrics.json`, `B_7b_postprocess.json` (its primary-family block removed, as two seeds cannot be read), `B_7b_tables.md`, `SHA256SUMS`. Two seeds and one world, so nothing here is a test; D-B1 makes the expansion descriptive.

**Most 7B runs did not train stably at this learning rate, so the expansion says nothing about scale.**

- **Loss spikes.** In 10 of the 12 runs the training loss jumped to between 0.48 and 3.80 per token at some point between steps 100 and 300, against about 0.06 to 0.09 for the 1B runs. It recovered by the end, but every 7B run except one ended with a higher validation loss than its 1B counterpart (for example P 0.061 against 0.052 at seed 0; PR seed 0 0.336 against 0.075).
- **Collapsed predictions.** Those ten runs end close to task-blind and history-poor:
  - unsettled excess about −0.47 nats in every arm, which is exactly what a model that ignores the task line scores;
  - settled goal effects near 0;
  - KL from the exact interventional probability of 0.22 to 0.81, against 0.01 to 0.34 at 1B.
  - Median reply mass was as low as 0.72 (T, seed 0).
- **The two smooth runs**, T seed 1 and M50 seed 1 (losses 0.05 to 0.09 throughout), look like their 1B counterparts:
  - M50 seed 1 has an excess of +1.03 nats, and settled effects of +1.08 (retry), +2.34 (locked) and −2.93 (carried);
  - T seed 1 has −1.04, −0.60, −0.71 and −0.39.

**Reading.** The learning rate was chosen for the 1B model and is too high for LoRA on OLMo 2 7B at this batch size. The 7B results reflect unstable optimisation, not what a larger model learns from these data. The one P run per seed is among the collapsed ones, so no 7B statement about the privileged arm is possible. A usable 7B comparison would need its own learning-rate check (for example 1e-4 and 3e-4 on the S arm) before any arm is trained. That is not queued.

**Where B2 bears on this.** The settled-probe numbers in `B_7b_tables.md` use B's pooled probe file. Read them with `B_addendum_2026-12-11.md`: lock reports were barely used at 1B.
