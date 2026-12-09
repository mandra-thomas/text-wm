# Selective-invariance GPU pilot: run record

Design: `selective_invariance_design.md`, frozen at `research-SI-design-frozen-2026-12-09` (0023936), plus deviation
D-SI-1 (`SI_deviations.md`, budget-guard start date) at `research-SI-design-frozen-2026-12-09-r1` (e5eccf4). The
pilot is descriptive under the owner's conditions of 2026-12-09: nice 2500, hard cap 15 GPU-hours through the budget
guard, `--deadline=2026-12-15T12:00:00`, stage 2 only through the stage-1 gate, results labelled descriptive pilot data.
Owner away from 2026-12-13 under "run to plan, rules only": anything outside the frozen rules is logged here and the
pilot stops.

## Setup on ICE (2026-12-09)

- Checkout: `/storage/ice1/2/1/gmat3/research/SI/code`, clean, detached at `research-SI-design-frozen-2026-12-09-r1`
  (e5eccf4); `si_guard smoke` and `si_guard full` both accept it.
- Probe file: built at the tag by CPU job 7655791 into `/storage/ice1/2/1/gmat3/research/SI/probes/probes_pilot.jsonl`:
  3,870 probes, SHA-256 `c89894e130a45ccac741f1867eccf5e391b13d4f9b720d244bb3ae757cbccfe7`, equal to the committed
  expectation.
- Budget guard before submission: 0.00 SI GPU-hours used.
- Earlier CPU-only jobs (no GPU): dry runs 7655324 (cancelled) and 7655526, probe build 7655791.

## Scratch footprint (estimated before submission)

Scratch was at 283.5 of 300 GB (`pace-quota`). Per run: LoRA adapters (rank 32, all linear layers of a 1B model, about
93 MB each as in B's smoke) at the midpoint and the end, about 190 MB; scores about 12 MB (35,550 rows); logs and
metadata under 1 MB. 29 runs (2 smoke, 3 learning-rate, 3 N, 21 stage 2) give about 5.5 GB of adapters and 0.3 GB of
scores: about 6 GB in all, leaving about 10 GB. The frozen code keeps adapters; nothing in the analysis reads them.
Plan: keep them; if scratch passes 292 GB while the pilot runs, delete `adapter_mid` of finished runs (DONE present),
which the analysis never reads, and log it here. After the outputs are copied off ICE and checked, the adapters can
be deleted.

## Jobs (submitted 2026-12-09 about 04:20 EST with `bash pace/research/SI_submit.sh` from the checkout)

| Job | Name | Stage | Time limit | Dependency |
|---|---|---|---|---|
| 7655832 | SI-smoke | smoke: tokenization check, SEL and NSEL@1/4 on 500 trajectories | 1:15:00 | none |
| 7655833 | SI-stage1 | learning-rate runs, N seeds 0-2, stage-1 gate | 3:00:00 | afterok:7655832, kill on invalid dependency |
| 7655834 | SI-stage2 | seed 0: SEL, DUP, NSEL@1/16, @1/4, @1, SELX, DUPX | 5:00:00 | afterok:7655833, kill on invalid dependency |
| 7655835 | SI-stage2 | seed 1, same list | 5:00:00 | same |
| 7655836 | SI-stage2 | seed 2, same list | 5:00:00 | same |

Verified after submission for every job (`scontrol show job`, `sacct --env-vars`): Nice=2500;
Deadline=2026-12-15T12:00:00; partitions ice-gpu,coc-gpu; QOS coc-ice; WorkDir the tagged checkout; stored
environment STAGE as listed, R=`/storage/ice1/2/1/gmat3/research/SI`, and RUNLIST=`.../runlists/stage2_seed{0,1,2}.txt`
for the stage-2 jobs only (no stray RUNLIST in the smoke and stage-1 jobs). Variables were set as
`VAR=... sbatch --export=ALL`.

## Smoke readout (job 7655832, 2026-12-09 08:41-08:51 EST)

Ran at the r1 tag (e5eccf4) on one NVIDIA L40S; COMPLETED in 9 min 25 s (0.16 GPU-hours). Smoke gate
(`gates/smoke_gate.json`): pass. Tokenization check passed in both runs; SEL and NSEL@1/4 (500 trajectories, one epoch)
finished and wrote DONE; 71,100 score rows (35,550 per run, the full probe file under the scored lines); gate commit
e5eccf4. Wall time per tiny run 302 s (SEL) and 248 s (NSEL@1/4), mostly loading and scoring. The budget guard ran
before each run (0.00, then 0.09 GPU-hours used, counting the running job). No model output was read beyond the gate's
counts. Stage 1 (7655833) depends on this job and is now eligible.

## Stage-1 readout (job 7655833, 2026-12-09 09:25-10:14 EST; written before any stage-2 job started)

Ran at the r1 tag on one L40S; COMPLETED in 49 min (0.82 GPU-hours). Budget guard before each run: 0.16 to 0.81 SI
GPU-hours used. Descriptive pilot data.

**Learning rate** (`gates/lr.json`; N, HP seed 900, validation loss per supervised token, no probes): 1e-4 0.08830,
3e-4 0.08774, 1e-3 0.08752. Chosen 1e-3, the largest value of the grid, so the sweep did not bracket a minimum (as in
A); the three losses differ by less than 1%. Recorded, not a deviation: the rule is the frozen one.

**Stage-1 gate** (`gates/stage1_gate.json`): **pass**; stage 2 runs.

| Check | Seed 0 | Seed 1 | Seed 2 | Rule | Result |
|---|---|---|---|---|---|
| Competence: KL ratio to the history-blind baseline | 0.143 | 0.151 | 0.147 | at most 0.5 | pass |
| Competence: AUC, unsettled vs non-twin settled failures, template-U neutral line | 0.944 | 0.931 | 0.926 | at least 0.90 | pass |
| Twin AUC (diagnostic only) | 0.183 | 0.187 | 0.187 | none | (reported) |
| Median first-token mass | 0.9993 | 0.9993 | 0.9994 | at least 0.90 | pass |
| Code-reading slope | 0.84 | 1.07 | 1.06 | mean at least 0.5, lower bound above 0 | learned (mean 0.99, lower bound 0.85) |
| U/I use-slope ratio (diagnostic only) | 0.56 | 0.38 | 0.34 | none | (reported) |
| Dependence on H1 (mean absolute / signed) | 0.0076 / 0.0056 | 0.0070 / 0.0037 | 0.0059 / −0.0034 | mean at least 0.03, lower bound at least 0.015, signed lower bound above 0 | fails (mean 0.0068, signed lower bound −0.0032) |
| Dependence on the twins (mean absolute / signed) | 0.243 / 0.243 | 0.206 / 0.202 | 0.130 / 0.128 | same | passes (mean 0.193, lower bound 0.130; signed lower bound 0.127) |

Readouts (first token against full reply) agree in sign on both sets.

**What the frozen rules say now** (design sections 8.1, 8.4, 8.5). Existence passed on the twins only. So: H1
readings are "not testable here" (the natural arm shows no inappropriate dependence of a useful size on the
well-supported reploc family); stage 2 runs, and its twin readings are exploratory and can inform only a redesign that
gives the lock family training support, never a confirmatory stage. Pilot contrasts on the twin set carry a
regression-to-the-mean bias toward a reduction, small here because N's twin dependence (0.19) is far above the 0.03
threshold. This matches the toy's structure (dependence concentrated in the thinly supported lock-family twins).

Stage-2 jobs 7655834-7655836 were PENDING when this was written.

## Stage 2 and completion (2026-12-09)

All three stage-2 jobs COMPLETED on L40S GPUs: 7655834 (seed 0, 1 h 10 min), 7655835 (seed 1, 1 h 10 min), 7655836
(seed 2, 1 h 20 min). All 21 runs wrote DONE; no run failed; the budget guard never stopped a list (largest reading
4.47 GPU-hours used before the last run started); no deadline refusal. Every job ran at the r1 tag (e5eccf4), clean.

**GPU-hours (sacct, GPUs x elapsed):** smoke 0.16, stage 1 0.82, stage 2 1.17 + 1.16 + 1.33 = 3.66; **total 4.64** of
the 15 cap (design estimate about 5.3 central).

**Scratch:** the SI folder holds 5.8 GB (estimate about 6 GB); `pace-quota` 283.5 of 300 GB at the end. No adapter was
deleted during the pilot (the 292 GB trigger was never reached).

**Descriptive report** (CPU job 7662130 at the tag: `SI_analysis.py`; `analysis/SI_pilot_report.json`; no run
missing). Descriptive pilot data only; nothing below is a test. First-token readout (the full-reply readout agrees in
every row to the second decimal). Seed means over seeds 0 to 2; differences against N with 90% t intervals over seeds
(2 degrees of freedom). V = 0.0235 nats; margin 0.0023 nats.

| Arm | Dependence on H1 | Dependence on twins (signed) | Template-U dependence, unsettled | Task gain | Full loss | Use slope |
|---|---|---|---|---|---|---|
| N | 0.007 | 0.193 (0.191) | 0.046 | 0.0161 | 0.021 | 0.93 |
| SEL | 0.002 | 0.075 (0.046) | 0.025 | 0.0111 | 0.040 | 0.49 |
| DUP | 0.004 | 0.165 (0.161) | 0.048 | 0.0115 | 0.034 | 0.78 |
| NSEL at 1/16 | 0.008 | 0.135 (0.134) | 0.043 | 0.0156 | 0.024 | 0.68 |
| NSEL at 1/4 | 0.005 | 0.124 (0.111) | 0.026 | 0.0149 | 0.023 | 0.64 |
| NSEL at 1 | 0.005 | 0.037 (0.020) | 0.016 | 0.0116 | 0.032 | 0.30 |
| SELX (exploratory) | 0.002 | 0.209 (0.207) | 0.052 | 0.0116 | 0.029 | 1.15 |
| DUPX (exploratory) | 0.002 | 0.188 (0.185) | 0.050 | 0.0096 | 0.033 | 1.05 |

| Contrast | Twins dependence | Task gain |
|---|---|---|
| SEL − N | −0.118 (−0.257 to 0.020) | −0.0050 (−0.0205 to 0.0104) |
| SEL − DUP | −0.090 (−0.113 to −0.068) | −0.0004 (−0.0027 to 0.0019) |
| DUP − N | −0.028 (−0.148 to 0.092) | −0.0047 (−0.0178 to 0.0085) |
| NSEL at 1 − N | −0.156 (−0.248 to −0.065) | −0.0046 (−0.0128 to 0.0037) |
| SELX − N | +0.016 (−0.225 to 0.258) | −0.0045 (−0.0247 to 0.0157) |

**What the frozen rules give.**

- **H1:** not testable here (N's dependence 0.007); not sized.
- **Twins (exploratory):** the matched non-selective dose for SEL is 0.544, interpolated between 1/4 and 1, and both
  identifiability conditions hold (bracketing gap 0.087 against twice its SE, 0.079, and the tolerance 0.015). By
  interpolation the matched arm's twin dependence (about 0.075) is SEL's and its task gain (about 0.013) is above
  SEL's (0.011): descriptively, SEL keeps no more legitimate use than a non-selective arm of the same dependence, the
  toy's pattern. The sizing rule's answer for the twins is "not run as designed" (and the twins can never be
  confirmatory). SELX's matched dose is at the grid end (not identifiable).
- **Consequence fixed in advance (sections 8.1, 8.4):** no confirmatory stage follows; the pilot can inform only a
  redesign that gives the lock family training support.

**Observations to carry into any redesign (descriptive, not tests).**

- The twin dependence moves with the task redrawing in the copies, not with the extra exposure: SEL − DUP −0.090
  with an interval excluding 0, over 3 seeds.
- Every copy arm, DUP included, has a lower task gain than N (about 0.011 to 0.012 against 0.016), and so does NSEL at
  full dose, while the low NSEL doses are close to N. With the number of optimizer steps fixed and copies drawn from a
  larger pool, the copy arms see fewer natural trajectories (open risk 10); this, not selectivity, may be what costs
  task gain. DUP holds the pool fixed against SEL, and SEL − DUP in gain is about 0.
- The intervals are wide (3 seeds); the pooled paired SD of twin dependence is 0.068 and of the task gain 0.0098 (4.2
  margins), far above the toy's.
- The learning rate (1e-3) is at the edge of its grid.
- Pilot contrasts on the twins, the set the gate picked, carry a regression-to-the-mean bias toward a reduction
  (small here: N's twin dependence 0.19 against a 0.03 threshold).

## Copy off ICE

Copied on 2026-12-09, well before the 16 December limit, with `rsync -a` (code checkouts excluded) to the local archive
`text-wm-runs-archive/research_2026-12/SI/` (5.5 GB). The checksum manifest `SHA256SUMS` (433 files, SHA-256 of the
manifest c284c623…) was written on ICE by CPU job 7662130. Local check: 432 files OK. The one mismatch is that job's own
Slurm log, hashed while the job was still running (the epilog was appended afterwards); its final hash is identical
on ICE and locally (4fccde77…). Recorded in `VERIFY_2026-12-09.txt` beside the copy. Every run output, gate file,
probe file and the analysis report verified. The ICE copy is left in place; its adapters (about 5.4 GB) can be deleted
when the coordinator says so.
