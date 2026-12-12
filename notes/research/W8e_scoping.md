# W8e scoping: a settled-route planner experiment (design only, not frozen)

**Status.** Scoping note, 2026-12-12, written on the coordinator's request while W8d awaits the owner's decision. Nothing
is designed to freeze here, nothing is submitted, no ledger reservation is made. Every number below comes from measured
job times (W8c, B7Bt) or from a CPU simulation with *planted* predictors that mimic the measured probe-level
distortions of B2's 1B and B7Bt's 7B models (`scripts/research/W8e_scoping_sim.py`, laptop, seconds per run); no trained
model has driven any planner for this note, and no W8c planner outcome was read.

## 1. The question

The owner asked whether the 7B models' reduced settled-retry distortion reduces planning harm. W8d cannot answer it,
because in W8's threshold planner the privileged-data models' harm runs through uncertain-take optimism, and their
settled-failing takes are rare (0.01 to 0.04 per episode at 1B, W8). W8e would answer two versions of the question,
which must be kept apart:

1. **Isolated settled route (the direct answer).** How much expected success does the task line's distortion of the
   model's predictions *on settled-failing takes alone* cost a planner whose other predictions are exact? And is that
   harm smaller for the 7B models than for the 1B models trained on the same data? This is a counterfactual planner: it
   measures the planning consequence of the settled distortion itself, holding everything else at the exact values.
2. **Deployed settled route.** In the planner run with the model's full predictions, how much of the line's harm is
   carried by settled-failing takes, and does that share shrink at 7B?

## 2. Proposed design (sketch)

**World, planner, episodes, configuration.** Unchanged from W8, W8c and W8d: B's house at LR9, W8's threshold planner,
W8's configuration (three forced steps, three planner steps, two takes), W8c's episode sets `4027 + seed`, 1,000 episodes
per seed. The simulation (section 4) shows that W8's configuration already gives the settled route ample exposure once
uncertain optimism is held out, and a longer prefix (six forced steps) does not increase the isolated harm materially
(section 4), so no new configuration, references or episode generator are needed.

**Models.** W8d's twelve 7B adapters (P and PR, seeds 3 to 8), if W8d is approved and trained, and B2's twelve 1B LR9
adapters for the same seeds (kept by B2, hashes in `pace/research/W8c_adapter_sha256.txt`). PR (replayed actions, no
information) is the negative control: its settled goal effect is about 0 at both sizes.

**Four new closed-loop runs per model, beside the usual runs with and without the line.** Write $\ell$ for the model's
take log-odds and $\pi$ for the exact success probability under the history (exactly 0 on settled-failing takes).
- *Isolated, with the line:* exact predictions for every query, except settled-failing goal takes, which get the model's
  prediction with the task line.
- *Isolated, without the line:* the same, with the model's prediction under the neutral line on settled-failing takes.
- *Settled route removed:* the model's predictions with the task line everywhere, except settled-failing goal takes,
  which get its neutral-line prediction.
- (The existing runs with and without the line.)

The settled-failing set is determined by the exact world from the history alone (W8c's `obs_dist`), so the routing uses
no outcome. Each hybrid is a small predictor class wrapping W8c's cached language-model predictors (one cache per task
line) and its exact predictor; W8c's runner, planner and references are reused unchanged.

**Estimands** (points of expected success, per model $m$, averaged over the seed's $N$ episodes $i$):

$$h^{\text{iso}}_m = \frac{100}{N}\sum_i \bigl(x_i^{\text{iso, without}} - x_i^{\text{iso, with}}\bigr), \qquad h^{\text{dep}}_m = \frac{100}{N}\sum_i \bigl(x_i^{\text{removed}} - x_i^{\text{with}}\bigr).$$

Primary candidate, with the training seed as the unit of replication:

$$d_s = h^{\text{iso}}_{1B,P,s} - h^{\text{iso}}_{7B,P,s},$$

the scale contrast of the isolated settled-route harm. Secondary: the same for $h^{\text{dep}}$; P − PR at each size;
settled-failing takes per episode by kind (retry, locked); realised success; regret against the oracle.

## 3. How many settled-failing takes the configuration produces

From the simulation, W8's configuration, 500 episodes, two predictor brackets. The *probe bracket* sets each size's mean
predicted success with the line on settled retries and locked boxes to the stored probe means (1B 0.259 and 0.519; 7B
0.091 and 0.397). The *low bracket* uses lower values (1B 0.15 and 0.35; 7B 0.06 and 0.30); it reproduces W8's measured
1B behaviour (line cost about 5 points, 0.03 to 0.04 settled-failing takes per episode), so it is the realistic one. Both
add the measured +1.6 nats of uncertain-take excess with the line and one nat of query noise.

| Quantity (per episode) | 1B, probe bracket | 7B, probe bracket | 1B, low bracket | 7B, low bracket |
|---|---|---|---|---|
| Settled-failing takes, deployed with the line | 0.16 | 0.05 | 0.03 to 0.04 | 0.02 to 0.03 |
| Settled-failing takes, isolated with the line | 1.08 (retry 0.91, locked 0.17) | 0.32 (retry 0.17, locked 0.15) | 0.58 to 0.62 | 0.20 to 0.21 |
| Settled-failing takes, isolated without the line | 0.01 | 0.00 | about 0.01 | about 0.00 |
| Availability (a settled take could be avoided) | 0.92 | | 0.92 | |

The locked-box takes barely fall from 1B to 7B (as on the probes); the retry takes do.

## 4. Realistic size of the settled-route harm, and precision

| Quantity (points) | Probe bracket | Low bracket (realistic) | Per-episode SD of the scale difference |
|---|---|---|---|
| Isolated harm, 1B P | 19.2 | 10.1 to 11.1 | |
| Isolated harm, 7B P | 5.4 | 3.2 to 3.6 | |
| **Isolated, scale contrast (1B − 7B)** | **13.8** | **6.6 to 7.9** | 13 to 17 |
| Deployed settled-route harm, 1B P | 2.8 | 0.5 to 0.7 | |
| Deployed, 7B P | 0.8 | 0.3 to 0.4 | |
| Deployed, scale contrast | 2.1 | 0.2 to 0.3 | 4 to 8 |
| Whole line cost, scale contrast (W8d's S3) | 1.5 | −1.0 to −0.3 | 15 to 18 (probe bracket) |

With six forced steps instead of three the isolated harms are 21.2 and 7.1 (scale 14.1, probe bracket), about the same;
with one take instead of two they are smaller (14.5 and 5.6). W8's configuration is therefore kept.

**Precision of the isolated scale contrast.** Sampling error per seed at 1,000 episodes: about $15/\sqrt{1000} \approx 0.5$
points. Variation between training runs dominates: the 1B P models' settled probability shift varies across seeds 3 to 8
from 0.13 to 0.34 (SD 0.075, a third of the mean), the 7B models' from 0.078 to 0.106 (SD 0.011). Scaling the isolated
harm in proportion gives a seed-level SD of about 3.5 points at 1B and 0.4 at 7B, so about 3.6 for the contrast. With six
seeds the standard error is about 1.5 points and the minimum detectable effect at 80% power (two-sided, 0.05) about 5
points, below the realistic 6.6 to 7.9; at a seed-level SD of 2.5 it is about 3.7. The realistic effect is detected with
probability roughly 0.85 to 0.95 (low bracket) and near 1 (probe bracket). A 2-point margin is reachable for "no
difference" only if the true contrast is near 0, which the probe data make unlikely.

**Precision of the deployed contrast.** Realistic size 0.2 to 0.3 points; seed-level SD about 0.2 to 0.3; it will read
"no difference" within ±2 points with near certainty and cannot resolve its own size (minimum detectable effect about 0.4
to 0.5). It is a secondary that bounds the practical importance of the settled route in the deployed planner.

**What the answer would mean, in advance.** The likely result is that the isolated settled-route harm falls by roughly
two thirds from 1B to 7B (from about 10 to about 3.5 points), carried by retries, with locked-box takes unchanged, while
the deployed settled-route harm is below 1 point at both sizes. That would answer the owner's question as: *yes, the
reduced settled-retry distortion would reduce planning harm by several points in a planner exposed to it, but in the
planner as deployed the settled route carries well under a point at either size, because uncertain optimism dominates.*
The isolated estimand is largely a decision-level rendering of the probe-level reduction, so its direction is
predictable; its value is the size in planning units, its split by settled kind, and the bound from the deployed share.

## 5. Cost (measured rates)

- *1B planner:* W8c's job 7705320 (H200): 98 s per model for W8's configuration (two roles and the calibrated view).
- *7B:* the same workload scales by 3.1 to 4 (B7Bt's and B2's probe scoring of the same 18,720 sequences).
- *Per model in W8e:* the runs with and without the line (about 83 s at 1B), the settled-route-removed run (mostly cache
  hits under the line; its own planner time), and the two isolated runs (model queries only on settled-failing takes at
  exact-planner histories, a few per episode): about 1.6 times a W8 unit, so about 2.7 minutes per 1B model and 7 to 9
  minutes per 7B model.
- *Total:* 12 × 7B (84 to 108 min) + 12 × 1B (about 32 min) + two base loads and a smoke (about 10 min): **about 2.1 to
  2.5 GPU-hours** on one H200; a 3-hour limit would reserve **3.0 GPU-hours**. A CPU prepare job (tests, W8c's references
  for B2's episode sets at the W8e commit) costs no GPU time.
- *If W8d is not run,* W8e would have to train the 7B adapters itself: add W8d's 2.17-hour training reservation, about
  **5.2 GPU-hours** in all.
- *Compute source.* The owner's 5-hour planning reserve is taken by W8d (4.92). W8e would need about 3.0 GPU-hours from
  the 6.3 uncommitted hours, which only the owner can release.
- *Storage:* under 0.2 GB (planner outputs and references); it reads W8d's and B2's adapters in place.

## 6. Gates (proposed)

1. *Upstream:* W8d's `train_gate.json` passes at W8d's frozen commit, and every 7B adapter matches W8d's manifest
   (`--dependency=afterok:<W8d-train>` plus a check at job start). B2's 1B adapters match W8c's manifest.
2. *Prepare (CPU):* tests, including a planted-effect test in which planted settled offsets of known size give the
   expected isolated harm and scale contrast, and every reading branch; W8c's references at the W8e commit.
3. *Smoke and gate (start of the GPU job, as in W8c-D1):* P and PR seed 3 at each size through all six runs on a few
   episodes; the scoring checks (300 probes against each run's stored scores, W8's tolerance); routing check (the
   isolated runs equal the oracle when the model's settled predictions are replaced by the exact ones); exposure
   (availability at least 50%, planted 2-nat settled consequence at least 10%: W8c's gate criteria for this
   configuration, measured at 0.73 to 0.89 and 0.25 on W8c's reference sets).
4. *Competence:* the 7B runs' competence from W8d's training gate; 1B PR seed 8 excluded from P − PR (B2's dynamics check).
5. *Time:* no new unit after a stop time leaving 20 minutes for the analysis; 1B units first (cheap), then 7B by seed.
6. No automatic GPU retry; failed scientific gates are never retried or relaxed.

## 7. Feasibility verdict

**Designable, reviewable and runnable in the window, but only conditionally.**
- *Engineering:* about half a day: three small hybrid predictor classes, a runner wrapping W8c's (unchanged), the
  analysis and tests. Design and code could be ready for two parallel reviews on Dec 13 morning, fixed and confirmed, and
  frozen by Dec 13 evening.
- *Data dependency:* the 7B side exists only if W8d is approved and its training job runs. W8e's GPU job would be
  submitted with `afterok` on W8d's training job, which is possible as long as W8d is submitted first; it must be
  submitted by Dec 15 12:00 and would run in about 2.5 hours once W8d's adapters exist, well before the Dec 16 copy-off.
- *Approval:* it needs the owner's approval of about 3.0 additional GPU-hours from the uncommitted pool, beyond W8d's
  4.92, while the owner travels from Dec 13. If approval cannot be obtained before departure, W8e becomes a future
  experiment: everything it needs except the GPU time (W8d's adapters, B2's adapters, W8c's code) will be archived.
- *Risk to W8d:* none; W8e does not change W8d's frozen code or jobs and reads its outputs only.

**If the window cannot be met** (no approval, or W8d not run), W8e is written here as a future experiment with the same
design; its cost after the window is the 2.1 to 2.5 GPU-hours above (plus 2.17 for training if W8d's adapters do not
exist), on any H200 with the archived adapters.

## 8. Open points for the design proper

- The isolated estimand's routing uses exact predictions for unsettled takes and for looks; the reviewers should check
  that this does not make the threshold planner's last-step rule ("take the best box when running out of steps") the
  only route, and report the harm by the planner step at which the settled take happens.
- Whether to add the value-of-information planner (paired configuration) for the isolated estimand: it reads level
  differences across histories and would add about 1 GPU-hour.
- The isolated runs need the model's prediction on settled-failing takes at histories the model never reaches itself;
  the scoring is the same prompt and scorer, so no new validity question arises, but the share of such histories should be
  reported.
