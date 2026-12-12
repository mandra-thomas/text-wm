# W8d proposal summary: a targeted 7B planning replication (for the owner's decision)

Full design: [W8d_design.md](W8d_design.md), frozen at `research-W8d-design-frozen-2026-12-12`. Three independent reviews
(methodological, implementation, confirming) are saved verbatim beside it. Nothing has been submitted; W8d's ledger cap
is 0 until approval.

**Option chosen: (b), not (a).** A bridge from DR3 is not feasible: no DR3 design or branch existed on Dec 12, both earlier
pretrained coupling attempts (DR's OLMo arm, DR2) stopped at their competence gates, DR3's models could not exist before
Dec 14 or 15, and a bridge over five arms of six seeds would cost 4.5 to 5.5 GPU-hours, the whole reserve.

**Please read this first: W8d cannot answer the question as you posed it.** You asked whether the 7B models' smaller
probability-level distortion translates into smaller planning harm. What 7B reduces is the distortion on *settled
retries* (decision flips on retry probes fall from 23% to 6%). In the only planner with a measured 1B harm (W8's
threshold planner), that harm runs through committing too soon on *uncertain* boxes; the 1B models make only 0.01 to 0.04
settled-failing takes per episode. On mid-probability uncertain probes the 7B models are as distorted as the 1B models
(decision flips 86% against 88%), and on low-probability ones they cross 0.5 more often (17% against 10%). So the reduced
distortion has no material route into this planner's harm, and **the most probable result is "no difference" between
sizes**. A planner whose harm runs through settled retries would need a new configuration and review: about one to two
days of work and 1.5 to 2 GPU-hours with the adapters W8d keeps, after the ICE window.

**What W8d does answer.** (1) Is the planning harm attributable to the information in the privileged player's data still
present at 7B (S1: the privileged models' line cost minus the replayed models', 7B)? (2) Does 7B training under B7Bt's
recipe reduce this planner's line cost by 2 points or more (S3: privileged models' line cost at 1B minus 7B, same seeds
and episodes)? The *line cost* is what asking a model with the task line, instead of without it, costs the planner in
expected task success. A "no difference" on S3 would say the 7B models' stronger reading of evidence does not protect this
planner by 2 points or more, consistent with the probes; it would say nothing about settled-outcome distortion. A
reduction (with the regret check below) would show the 7B models are better at the planner's own histories than the
off-path probes suggest. The run also leaves **twelve 7B adapters, kept with hashes and provenance**, which any later
settled-route planner, scoring or intervention study can use without retraining.

**Design.** Retrain twelve OLMo 2 7B LoRA world models, the privileged player (P) and its replayed twin (PR), seeds 3 to 8,
with B7Bt's frozen recipe and code, keeping the adapters. Run W8c's frozen planner code unchanged: the threshold planner on
W8's configuration (1,000 episodes per seed, with and without the task line, plus the calibrated view), and the
value-of-information planner for P (160 episodes per seed). The 1B side is W8c's existing 1B units for the same seeds and
the identical episodes (W8c's outcomes were not read). Controls as in W8c: the exact-prediction oracle, the goal-free
control, the calibration map, and PR as the negative control. Primary family: S1 and S3, Holm, margin 2 points. The
primary deliberately stays on the threshold planner, the only planner with a measured 1B harm; actual task success
(realised line cost), regret (cost with the line against the oracle), action selection (first action a take; settled takes
by kind) and value of information (P's line cost under the value-of-information planner, 1B minus 7B) are named
secondaries with readings. A smaller line cost counts as reduced harm only if the regret with the line is also lower.

**Power.** Seed-level spread of S3 assumed 0.7 to 1.4 points (sampling floor about 0.5; W8 and W8b three-seed spreads 0.25
to 0.69). With six seeds, S1 (expected about +5 points) is detected with near certainty. For S3, a reduction of 2 points
or more is detected with probability 0.80 to 1.00; under a true null S3 reads "no difference" with probability 0.79 to
0.95 and **"not determined" up to about 17% of the time**; **reductions of 1 to 2 points cannot be resolved**. The
value-of-information secondary can only detect effects of about 3.3 to 5.8 points.

**Measured runtime and GPU-hours.** 7B training: 8.5 minutes per run on an H200 (B7Bt's job 7702507). Planner: 98 s per 1B
model for W8's configuration and about 410 s for the paired configuration (W8c's job 7705320, H200), scaled by 3.1 to 4
for 7B (measured on the same probe-scoring workload). Expected use 3.6 to 4.1 GPU-hours; **reservation 4.92 GPU-hours**
(training 2 h 10 min and planner 2 h 45 min time limits, one H200 each). Dropping the value-of-information units would
lower the reservation to 4.17.

**Storage.** Worst case about 2.5 GB on ICE scratch (twelve bfloat16 adapters of about 160 MB, 1.9 GB; scores, planner
outputs, references, code). This is above the default 2 GB study cap and needs the coordinator's agreement before
training. The adapters are the only copy: the coordinator is asked to copy them off, with `adapter_sha256.txt`,
`provenance_sha256.txt` (SHA-256 of every run file), `train_gate.json` and every run folder, on the day the training gate
passes and verify with `sha256sum -c`. Nothing is deleted on ICE.

**Gates.** A training gate (at least 5 of 6 seeds with both arms finished, on the recipe, stable and competent; it always
runs because no run starts after 112 minutes) releases the planner; W8c's frozen planner gate (smoke, scoring checks,
adapter hashes, lockstep, exposure) releases the closed loops. Failed gates are never retried or relaxed; no GPU job is
resubmitted automatically.

**Timeline.** Frozen Dec 12. On approval: ledger reservation, ICE clones at the two freeze tags, then three jobs (CPU
prepare, H200 training, H200 planner), ideally Dec 13; about 2 hours of training and 2 to 2.5 hours of planning after the
jobs start. Deadlines stop any job from ending after Dec 16 14:00 (training) or 17:00 (planner); submission limit Dec 15
12:00 EST; copy-off by Dec 16 evening.

**Recommendation.** Run W8d only if a clean boundary condition is worth 4.92 GPU-hours to you: the first 7B planning test
of information-attributable harm, a test of whether the probe picture carries over to the planner, and twelve preserved 7B
adapters. If you want your literal question answered, do not run W8d for that purpose; the settled-route configuration
above is the experiment that would.
