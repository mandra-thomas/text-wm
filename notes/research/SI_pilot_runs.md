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

## Completion and copy off ICE

(to be filled)
