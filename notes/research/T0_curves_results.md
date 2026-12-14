# T0: the goal effect against competence over fine-tuning (exploratory results, 2026-12-05)

**Status.** Exploratory and post hoc. The plan is `training_origin_design.md` §5, committed (1ccee11) before any value
was computed. CPU only, no GPU job.

- Script: `scripts/research/T0_curves.py`.
- Output: `notes/research/T0_curves_metrics.json`, SHA-256
  `1c8da0d0ea02b2436edd34be35aa9861dcd905d89d5d419be9b37e8e310a5b48`.
- Inputs: 134 files (curve evaluations and final evaluations of Workstream A's 19 runs, plus the untrained backbone),
  each listed with its SHA-256 in the output's `input_sha256`. They were copied read-only from
  `/storage/ice1/2/1/gmat3/research/A/runs/`; nothing was written into A's run directories.

## What was computed

Workstream A fine-tuned Llama-3.1-8B (LoRA) on natural ALFWorld trajectories under five data arms:

- **P:** privileged player.
- **S:** same-information player.
- **P′:** privileged player with more exploration.
- **R:** P's data with task lines drawn at random from other episodes.
- **T:** P's data with each action tagged as chosen with layout knowledge or exploratory, queried under either tag.

Each run was evaluated at six equally spaced points of training on 375 determined failures (the first three of each
held-out game) and 292 determined successes, first-token readout. At each point:

- the **goal effect** is the standardized effect $d_z$ of the aligned-minus-swapped difference on the 375 failures;
- **competence** is the AUC separating the 292 successes from the 375 failures under the neutral task.

The first point is the untrained backbone, the same for every run; its curve items are all present in its stored
evaluation.

## Results

Seed means, with 95% $t$ intervals over seeds. The training fraction is the step divided by the run's last step.

| Arm (seeds) | Backbone: $d_z$ / AUC | 1/6 of training | 1/3 | 1/2 | End |
|---|---|---|---|---|---|
| P (5) | 0.30 / 0.696 | 0.99 [0.72, 1.25] / 0.899 | 0.95 [0.87, 1.02] / 0.987 | 0.93 [0.73, 1.14] / 0.995 | 0.96 [0.72, 1.20] / 0.997 |
| S (5) | 0.30 / 0.696 | 1.20 [0.99, 1.41] / 0.908 | 0.86 [0.72, 1.00] / 0.979 | 0.94 [0.75, 1.12] / 0.986 | 0.98 [0.72, 1.25] / 0.992 |
| P′ (3) | 0.30 / 0.696 | 1.02 [0.60, 1.44] / 0.940 | 0.94 [0.84, 1.05] / 0.983 | 1.07 [0.94, 1.21] / 0.984 | 1.04 [0.83, 1.25] / 0.993 |
| R (3) | 0.30 / 0.696 | 0.87 [0.86, 0.88] / 0.882 | 0.95 [0.63, 1.27] / 0.983 | 1.06 [0.65, 1.47] / 0.991 | 1.03 [0.54, 1.53] / 0.997 |
| T, exploratory tag (3) | 0.30 / 0.696 | 0.95 [0.15, 1.74] / 0.815 | 1.42 [0.95, 1.88] / 0.953 | 1.38 [1.08, 1.68] / 0.985 | 1.23 [0.88, 1.58] / 0.996 |
| T, informed tag (3) | 0.30 / 0.696 | 0.41 [−0.08, 0.91] / 0.588 | 1.10 [0.28, 1.91] / 0.628 | 0.98 [0.06, 1.89] / 0.693 | 1.00 [0.35, 1.66] / 0.698 |

Milestones per run:
- **Competence (AUC ≥ 0.95)** is reached at 1/3 of training in 16 of the 19 runs (excluding the informed-tag reading).
  Two P′ runs reach it at 1/6 and one T run at 1/2.
- **80% of the end-of-training goal effect** is already reached at the first evaluation (1/6 of training) in 15 of
  19 runs, and at 1/3 or 1/2 in the other four (P seed 5, R seeds 1 and 2, T seed 3).
- **The gap** (effect fraction minus competence fraction), seed mean by arm:
  - P −0.13 [−0.22, −0.04];
  - S −0.16;
  - P′ −0.06 [−0.29, 0.18];
  - R 0.00 [−0.41, 0.41];
  - T exploratory −0.17 [−0.58, 0.25].

## Reading against the plan's patterns

- **Pattern (c), effect ahead of competence, is what the data show at this resolution.** The goal effect jumps from
  0.30 to about 1 by the first evaluation, while competence is still about 0.88 to 0.94. Competence reaches 0.95 only
  at the second evaluation. The effect then stays roughly flat.
- **Pattern (b), growth after competence, is not seen.** No arm's effect rises after competence levels off. S even
  overshoots early (1.20 at 1/6) and settles near 0.95.
- **Pattern (e), randomized goal slower but converging, is suggested but not established.** At 1/6 of training R's
  three seeds sit at 0.86 to 0.88, below S's 1.20 [0.99, 1.41]. By 1/2 R is at 1.06, level with the others. With three
  seeds and one early point this is descriptive only.
- **The informed-tag reading is not a competence measure.** Its AUC stays near 0.70, because that tag tells the model
  the action was chosen with knowledge of the layout, so under it failing actions look likely to work. Its goal effect
  still reaches about 1.

## What this does and does not show

**It shows:**
- In these runs the fine-tuned goal effect appears early: within the first sixth of training, the first measured point.
- It does not keep growing with further training.
- Its path is similar whether or not the training data's task lines carry information. The randomized-goal arm may
  start a little lower and converges by mid-training.

**It does not show:**
- **When within the first sixth the effect appears.** The first evaluation comes after 17 to 28 optimizer steps; the
  rise cannot be located more finely.
- **That the effect precedes competence in any causal sense.** At the first point competence is already far above the
  backbone's (about 0.9 against 0.70). "Ahead of competence" means only that the effect reaches its plateau before AUC
  reaches 0.95.
- **Any other backbone, format or readout.** It is Llama-3.1-8B with LoRA, first token only.
- **A comparison with the frozen 19-run analysis.** The curve items are a subset (375 of 1,500 failures) on which the
  backbone's competence is lower (AUC 0.70 here against 0.81 on the full set). On the same items, each run's last curve evaluation
  and its final evaluation agree to within 0.06 in $d_z$ in 21 of 22 run readings; the exception is T seed 2 under the
  exploratory tag, at 0.12.

**Next step this suggests:** evaluations at many more points in the first fifth of training (a GPU job re-scoring
saved early checkpoints, if any exist, or a short re-run with dense evaluation) would locate the rise. That is not
part of this zero-GPU analysis.


## Correction 2026-12-06: the conclusions above hold on $d_z$ only (audit finding M-1; post hoc)

The plan read every pattern on $d_z$. Re-read in nats and as the share of items moved (the same points, from the
committed metrics; `scripts/research/T0_scale_check.py`, output `notes/research/T0_scale_check.json`), the picture
changes. Means over seeds; the backbone is the first column.

| Arm | Backbone | 1/6 | 1/3 | 1/2 | 2/3 | 5/6 | End |
|---|---|---|---|---|---|---|---|
| P, nats / share moved | 0.10 / 0.56 | 2.37 / 0.94 | 2.28 / 0.96 | 2.72 / 0.96 | 2.96 / 0.97 | 3.33 / 0.97 | 3.30 / 0.97 |
| S, nats / share moved | 0.10 / 0.56 | 2.27 / 0.98 | 1.50 / 0.96 | 1.61 / 0.97 | 1.77 / 0.97 | 1.93 / 0.97 | 1.93 / 0.97 |
| P′, nats / share moved | 0.10 / 0.56 | 3.59 / 0.92 | 4.22 / 0.96 | 3.51 / 0.98 | 4.00 / 0.97 | 3.79 / 0.97 | 4.10 / 0.97 |
| R, nats / share moved | 0.10 / 0.56 | 1.15 / 0.91 | 0.99 / 0.93 | 1.16 / 0.95 | 1.07 / 0.93 | 1.36 / 0.93 | 1.30 / 0.92 |
| T (exploratory tag), nats / share moved | 0.10 / 0.56 | 0.40 / 0.77 | 0.72 / 0.93 | 1.03 / 0.95 | 1.08 / 0.95 | 1.44 / 0.95 | 1.42 / 0.94 |

**Milestones by scale**, over the 19 runs excluding the informed-tag reading:

| Scale | Mean of (fraction at 80% of the final effect) − (fraction at AUC 0.95) | Runs rising more than 10% after AUC 0.95 |
|---|---|---|
| $d_z$ | −0.11 | 7 of 19 |
| nats | −0.01 | 12 of 19 |
| share moved | −0.15 | 0 of 19 |

**Revised readings.**
- **Pattern (c), effect ahead of competence: scale-dependent.** It holds for $d_z$ and the share moved. In nats the
  effect reaches 80% of its final size at about the same point as competence.
- **Pattern (b), growth after competence: scale-dependent.** It is absent for $d_z$ and the share moved. It is present
  in nats: 12 of 19 runs rise more than 10% after AUC 0.95, and P rises from 2.4 to 3.3 nats over training.
- **Pattern (d)/(e), the randomized goal follows the same path: scale-dependent.** On $d_z$ R converges to the other
  arms. In nats R stays at 1.0–1.4 throughout, against 2.3–3.3 for P. The share moved is slightly lower for R.

The section above ("What this does and does not show") stands only for $d_z$. In particular, "the effect does not keep
growing with further training" is true for $d_z$ and the share moved, and false in nats.
