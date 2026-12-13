# W8e: does the 7B models' smaller settled-retry distortion reduce planning harm? A settled-route planner experiment

**Status: post hoc; approved 2026-12-12 18:40 EST by the coordinator under the owner's delegation (cap 3.0 GPU-hours from
the uncommitted budget), conditional on independent reviews and a freeze before submission.** Designed on 2026-12-12 from
`W8e_scoping.md`, after W8d was frozen and submitted. No W8c, W8d or W8e planner outcome has been read. The probe scores
of B2's 1B and B7Bt's 7B models are known and set the predictions (section 5). The primary test is confirmatory for a new
question on new runs. Changes after the freeze go to `W8e_deviations.md`, dated, before the affected results are read.

**Code.** `wf/research/w8e/` (`core.py`: the two route-isolating predictors and a routing check; `run.py`: the GPU runner
with its gate; `analysis.py`), `tests/research/test_w8e.py`, `pace/research/W8e_gpu.sbatch`, `W8e_submit.sh`, `W8e_cpu.sbatch` (analysis by hand);
`scripts/research/W8e_scoping_sim.py`, `W8e_perseed_probes.py` and `W8e_perseed_sim.py` (design inputs, with
`notes/research/W8e_perseed_probes.json`). W8c's
planner, language-model predictor and runner class, W8's modules and B's house modules are imported unchanged (W8d's
test checks their SHA-256 against W8c's freeze tag; that test is in this branch's history). W8d's frozen code and jobs are
not touched; W8e reads W8d's adapters, manifest, training gate and references only.

## 1. Question

The owner asked whether the 7B models' reduced probability-level distortion translates into reduced planning harm. What
7B training reduces is the task line's distortion of predictions on *settled retries*, takes that have already failed
(decision flips on retry probes 23% at 1B, 6% at 7B), much less on takes from boxes reported locked (51% and 41%), and
not on uncertain takes. W8d asks about the planner's whole task-line cost, which runs through uncertain takes. W8e asks
the settled-route question directly, in two forms:

1. **Isolated settled route (primary, a counterfactual).** How much expected success does the task line's effect on
   a model's predictions on settled-failing takes cost a planner that is otherwise exact, and is that cost smaller for
   7B models than for 1B models trained on the same data in the same order? The primary is named throughout the
   *settled-prediction cost in an otherwise exact planner (counterfactual)*.
2. **Deployed settled route (secondary).** In the planner run with the model's full predictions, how much of the
   task line's harm goes through settled-failing takes, and does it shrink at 7B?

**What the primary can and cannot teach (methodological review M1).** Its sign is nearly implied by the probe scores
already known; its information lies in the magnitude in planning units, in where the cost arises (planner step, forced
or threshold decision, kind of settled take, section 6), and in the level of the models' settled predictions on the
planner's own queries (saved for every query). In the planner as deployed, optimism on uncertain takes shields settled
boxes at both sizes, so the deployed half bounds the practical importance of the settled route. The report must quote
the two halves together. In this world and configuration, the isolated cost is mostly a ranking error under a forced
commit: with three planner steps and two takes the planner looks at most once and then must take its best box, and the
simulation attributes about 80% of the realistic isolated cost to such forced takes (methodological review M2).

## 2. Relation to existing evidence

| Branch, note | What it found | What W8e uses |
|---|---|---|
| `research/W8-planner`, `W8_results.md` | 1B P's line cost +5.6 points; route: committing too soon; settled-failing takes 0.01 to 0.04 per episode; mean predicted success on settled takes 0.13 to 0.20 at the planner's queries. | W8's threshold planner and configuration. |
| `research/W8c` (781b1c4) | Planner code, references and gate (frozen). | Runner class, language-model predictor, closed loop, unchanged. |
| `research/W8d` (frozen 9c6fb54; chain 7711188 to 7711190 submitted) | Trains 12 7B adapters (P, PR, seeds 3 to 8) under B7Bt's recipe; computes W8c's references for B2's episode sets. | The 7B adapters, their manifest and training gate; the oracle references. |
| `research/B2-replication` | 1B adapters P and PR, seeds 3 to 14 (PR seed 8 fails the dynamics check). | The 1B adapters for seeds 3 to 8. |
| `research/B7Bt` | 7B registers retries at 4.1 nats (1B 1.4) and keeps the line's log-odds effect; probability shift on retries a quarter of 1B's. | Predictions (section 5). |

## 3. Conditions, in plain words

World, planner and episodes are W8's, as in W8c and W8d: B's house in LR9, W8's threshold planner (take from the best
box if its predicted success is at least 0.5 or the planner is running out of steps, otherwise look into the
lowest-numbered unlooked box), three forced prefix steps then three planner steps with at most two takes, episode set
$4027 + k$ for training seed $k$, 1,000 episodes per seed.

A *settled-failing goal take* is a take of the episode's goal object whose exact success probability, given the history,
is 0 (the take already failed, the box was reported locked, or the object was seen elsewhere). It is determined from the
history alone. Each model (a size, an arm and a seed) drives the planner five times on the same episodes:

- **with the line:** the model's predictions under the episode's task line;
- **without the line:** under the neutral line ("explore the house");
- **settled route removed:** with the line, except that settled-failing goal takes get the model's neutral-line prediction;
- **isolated, with the line:** exact predictions everywhere (under the episode's task line), except that settled-failing
  goal takes get the model's prediction with the line;
- **isolated, without the line:** the same, with the model's neutral-line prediction on settled-failing goal takes.

The *oracle* (exact predictions everywhere) is W8d's reference for the same episodes. The isolated planner is a
counterfactual: it shows the decision consequence of the model's settled predictions alone, holding everything else
exact.

## 4. Models

1B: B2's LR9 adapters P (privileged player) and PR (P's actions replayed on fresh layouts), seeds 3 to 8, SHA-256 in
`pace/research/W8c_adapter_sha256.txt`. 7B: W8d's adapters for the same arms and seeds, SHA-256 in W8d's
`adapter_sha256.txt`, used only if W8d's training gate passed at W8d's frozen commit. Each pair of sizes shares the
training data and order (B7Bt). The sizes also differ in base checkpoint, learning rate (1e-3 against 1e-4), midpoint
scoring and training GPU (W8d design section 4); every size statement means "two checkpoints of one family, each with its
own recipe". Exclusions, fixed now: 1B PR seed 8 (B2's dynamics check); any 7B run that W8d's training gate does not call
competent. No model is selected on its scores.

## 5. Competing explanations and predictions

Write $x_i^{m}$ for the expected success (the summed exact success probability of the takes made, times 100, in points) of run $m$
on episode $i$.

| Explanation | T1: P's isolated harm, 1B − 7B | Isolated harm, each size | Deployed settled-route harm |
|---|---|---|---|
| **R. The probability-level reduction on retries carries into decisions** | positive, several points | 1B about 10, 7B about 3.5 | small at both sizes |
| **L. Locked-box takes dominate the settled route** (barely reduced at 7B) | small | similar at both sizes, carried by locked takes | small |
| **O. On the planner's own histories the settled predictions differ from the probes** (W8: 0.13 to 0.20 at 1B against the probes' 0.26) | smaller than R predicts, sign as R | lower than R | — |
| **Rg. Better registration lowers the baseline; the line's log-odds effect is unchanged** (B7Bt: the effect on settled retries is about the same in log-odds at both sizes, while registration is 4.1 against 1.4 nats) | positive, as R | as R | small |
| **N. No settled-route harm** (settled predictions too low to be chosen even by an otherwise exact planner) | about 0, not interpretable | about 0 | about 0 |
| **G. A generic line response shared with the replayed-action arm** (PR's settled shifts reach 0.07) | partly carried by PR too | PR above 0 at 1B | — |

T1 cannot separate R from Rg (methodological review M4). The saved settled predictions give an exploratory split: the
neutral-line log-odds (the baseline that registration sets) and the line's log-odds effect, each 1B minus 7B (section
6). Every positive reading is worded "the line's effect on settled predictions costs less at 7B", with no claim that
the shortcut itself is weaker. The locked-box numbers rest on 24 probes (W8d's table), and W8's 0.13 to 0.20 is a mean
over all settled kinds at the first decision, not comparable with the 0.26 retry-probe mean (review M8). The scoping
simulation puts every settled kind at the floor without the line; 1B barely registers lock reports, so its neutral-line
predictions on locked boxes are higher than simulated and the "without the line" side is optimistic (review M8).

**Simulated sizes** (`W8e_scoping.md`, planted predictors matched to the probe means; the "low" bracket reproduces W8's
measured 1B behaviour, the "probe" bracket uses the probe means directly):

| Quantity (points) | Low bracket | Probe bracket |
|---|---|---|
| Isolated harm, 1B P | 10.1 to 11.1 | 19.2 |
| Isolated harm, 7B P | 3.2 to 3.6 | 5.4 |
| T1, isolated, 1B − 7B | 6.6 to 7.9 | 13.8 |
| Deployed settled-route harm, 1B P / 7B P | 0.5 to 0.7 / 0.3 to 0.4 | 2.8 / 0.8 |
| Settled-failing takes per episode, isolated with the line, 1B / 7B | 0.58 to 0.62 / 0.20 to 0.21 | 1.08 / 0.32 |

**Per-seed simulation (methodological review M6).** Plugging each seed's probe means (retry and locked, with and
without the line; `notes/research/W8e_perseed_probes.json`, from B2's and B7Bt's stored scores) into the simulation
(`scripts/research/W8e_perseed_sim.py`, 400 episodes per seed) gives, per seed 3 to 8:

| Bracket | 1B isolated cost | 7B isolated cost | Contrast | Mean (SD) of the contrast |
|---|---|---|---|---|
| Low | 5.7, 8.8, 16.3, 9.8, 12.5, 9.2 | 4.8, 3.4, 4.6, 2.8, 3.2, 4.1 | 0.9, 5.4, 11.7, 7.0, 9.3, 5.1 | 6.6 (3.7) |
| Probe | 9.5, 15.9, 24.6, 16.8, 20.6, 15.7 | 7.2, 5.1, 7.5, 4.6, 5.9, 7.1 | 2.3, 10.8, 17.1, 12.2, 14.6, 8.6 | 10.9 (5.2) |

**Predictions, written before any run.** T1 positive, about 6 to 11 points ("difference (positive)"); both isolated
costs positive; isolated retry takes fall from 1B to 7B, locked-box takes much less; most of the isolated cost at forced
decisions; the line's log-odds effect on settled queries about equal at both sizes and the neutral-line baseline lower at
7B (Rg); deployed settled-route harm below 1 point at both sizes (95% upper limits) and its scale contrast "no
difference"; PR's isolated cost about 0 at both sizes.

## 6. Estimands and statistics

For model $m$ and its $N$ episodes,

$$h^{\text{iso}}_m = \frac{1}{N}\sum_{i=1}^{N}\bigl(x_i^{\text{iso, without}} - x_i^{\text{iso, with}}\bigr), \qquad h^{\text{dep}}_m = \frac{1}{N}\sum_{i=1}^{N}\bigl(x_i^{\text{removed}} - x_i^{\text{with}}\bigr).$$

**Primary (one test, confirmatory).** With the training seed as the unit of replication,

$$d_s = h^{\text{iso}}_{1B,P,s} - h^{\text{iso}}_{7B,P,s},$$

over seeds 3 to 8 without excluded runs, at least 5 seeds; two-sided one-sample $t$ test of the mean; margin 2 points.
Readings (W8c's rules): *difference (positive or negative)* if $p \le 0.05$, *negligible* in addition if the 90% interval
lies within ±2; *no difference* if not a difference and the 90% interval lies within ±2; otherwise *not determined*;
*not computed* below 5 seeds; sign disagreement named first. Exact sign-flip p reported, not used.

**Conditions (qualify the wording, never the reading; on T1's seeds).**
- *Precondition:* P's isolated harm at 1B must be shown (95% interval above 0); otherwise "not interpretable".
- *Regret condition:* a positive difference is qualified "not shown lower at 7B" unless the isolated planner's cost with
  the line against the oracle, 1B minus 7B, has a 95% interval above 0 (mirror for a negative difference). This guards
  against a smaller harm that comes from 7B's settled predictions *without* the line being worse.
- *Without the line:* every computed reading states whether the isolated planner's cost without the line differs
  between sizes (90% interval within ±2 points: "do not differ"; otherwise "not shown to match").
- *Replayed-action control (review M5):* a difference is worded "the cost of P's whole line response on settled
  takes" (the control does not isolate the privileged-data distortion) if PR's isolated cost at 1B has a 95% interval
  above 0, or if (P − PR) at 1B minus (P − PR) at 7B is not shown positive (95% interval above 0).
- *Reporting:* the effect size over the seed-level SD ($d_z$), every seed's contrast and the realised SD are printed.

**Exploratory (pre-specified, unadjusted readings):** deployed settled-route harm, P, 1B − 7B; the isolated planner's
cost with the line against the oracle, P, 1B − 7B (regret); isolated cost on realised success, 1B − 7B; the whole line
cost, P, 1B − 7B (a recomputation on the same models and episodes as W8d's S3, not independent evidence); isolated
avoidable retry takes and locked-box takes per episode with the line, P, 1B − 7B; (P − PR) at 1B minus (P − PR) at 7B;
isolated and deployed cost, P − PR, at each size (PR is the negative control); each size's and arm's own costs, line
cost, regrets, avoidable settled takes in every run, and the direction of decision changes (episodes with more, and
with fewer, settled takes with the line).

*Where the isolated cost arises (review M2).* Each isolated episode is replayed from its seed; its cost is assigned to
its first settled-failing take's planner step, its rule (*forced*: steps left at most takes left, so the planner takes
its best box whatever it predicts; or *threshold*), its kind, and, for retries, whether the failure was in the prefix or
the planner's own. Mean contributions per size, summing to the isolated cost.

*Settled predictions (reviews M3, M4).* Every settled-failing goal-take query the model answered, under each line, is
saved with its probability, kind and whether it lies on the model's own deployed path. Per size, arm and kind: mean
predicted success with and without the line, the share at least 0.5, the share that beats the best exact live box at
the same history (the comparison that decides a forced take; confirming review N3), the share off the deployed path,
the neutral-line log-odds and the line's log-odds effect on keys answered under both lines; for P, each 1B minus 7B,
the log-odds quantities read in nats with B's margin of 0.25, the shares reported with intervals. The settled-take
count contrasts are reported as estimates and intervals only (no margin applies to counts; confirming review N2).

*Deployed bound (review M7):* "the settled route carries less than 1 point as deployed" is claimed for a size only if
the 95% upper limit of P's deployed settled-route harm at that size is below 1 point. Its analytic cap, the mean per
episode of the best live-box success probability at each avoidable settled take made with the line, is computed by
replaying the run with the line (confirming review N4).

*Missing control runs (confirming review N7):* if 7B PR runs are lost (for example to the stop time), the (P − PR)
contrast may be "not shown positive" for lack of seeds, which triggers the replayed-action wording; the report says so
when it is computed on fewer than 2 seeds.

Settled-take counts are W8c's *avoidable* retry or locked-box takes (takes from boxes where the object was seen
elsewhere, and unavoidable ones, are not counted; implementation review I6).

## 7. Outcome to interpretation

| T1 reading | Meaning |
|---|---|
| Positive (not negligible), regret condition met | The line's effect on settled predictions would cost a counterfactual planner, exact elsewhere, less with the 7B models (R or Rg; the saved predictions say which). In the planner as deployed the route carries what the deployed bound says (below 1 point at a size only if its 95% upper limit is). |
| Positive, with the replayed-action wording | As above, but PR pays too: this is P's whole line response on settled takes, not the privileged-data distortion alone. |
| Positive, regret condition not met | The isolated harm is smaller at 7B, but the cost with the line is not shown lower; the difference may come from the predictions without the line. |
| Positive, negligible | A reduction smaller than 2 points (L, or O). |
| No difference | The settled distortion costs this otherwise exact planner about equally at both sizes (L, or a route the probes miss). |
| Negative | 7B's settled predictions cost more; reported as found. |
| Not interpretable | No isolated harm at 1B (N): the settled distortion does not move this planner even when everything else is exact. |
| Not determined, not computed | The seeds could not tell, or too few finished. |
| Seeds disagree in sign (any reading) | Named first; under a true null it is expected and does not change the reading. |
| Without the line "not shown to match" | The sizes' settled predictions without the line differ in cost or could not be shown not to; the contrast mixes registration and line effect (Rg). |
| Precondition fails while T1 is a difference | "Not interpretable": there is no shown 1B cost to reduce. |
| Deployed upper limit at or above 1 point at a size | The settled route may carry a material part of the deployed harm at that size; reported as found. |

Every reading is about two checkpoints of one family, each trained with its own recipe, never about scale (review M12);
the report prints this qualifier in its first lines.

**What W8e cannot show.** The isolated planner is a counterfactual, not a deployed agent; its harm is the decision
consequence of the settled predictions given exact predictions elsewhere. Anything about other planners, worlds or
configurations; size separated from the recipe differences listed in section 4; mechanism.

## 8. Precision

Sampling error per seed at 1,000 episodes: per-episode SD of the scale difference 13 to 17 points, so about 0.5 points.
The spread between training runs dominates. The per-seed simulation (section 5) gives a seed-level SD of the contrast
of 3.7 (low bracket) to 5.2 points (probe bracket); proportional scaling of the probe spread (3.6) understated it at the
probe end, since the cost is steeper than proportional (review M6). Two-sided one-sample $t$ test, power:

| Seeds | Mean 6.6, SD 3.7 | Mean 10.9, SD 5.2 | Mean 6.6, SD 4.8 | Mean 6.6, SD 6.0 |
|---|---|---|---|---|
| 6 | 0.93 | 0.98 | 0.77 | 0.58 |
| 5 | 0.83 | 0.93 | 0.64 | 0.47 |

So power is about 0.6 to 0.95 at the realistic end. The 7B spread comes from B7Bt's runs; W8d's retrains are new runs of
the same recipe. "No difference" is reachable only for a true contrast near 0. The deployed contrast (predicted 0.2 to
0.3 points) will read "no difference" with near certainty and cannot resolve its size; its analytic cap is the avoidable
settled takes per episode times the mean success forgone per take (both reported).

## 9. Controls and checks

- **Routing (gate and tests):** a predictor that raises on any key other than a settled-failing goal take, wrapped by
  the isolated planner (and by the removed planner on its settled side), reproduces the oracle exactly, which proves
  that no other key reaches it; and a planted optimistic settled predictor (0.6) costs the isolated planner expected
  success (reviews I4, M11).
- **Negative control:** PR's isolated and deployed harm at each size.
- **Scoring check per model** (W8c's, unchanged): 300 B2 probes rescored with the bfloat16 adapter against the run's own
  stored scores (W8's tolerance); a failing model is not run. H200 only, the GPU type of the 7B stored scores.
- **Exposure:** W8d's references for seeds 3 to 8 must show availability at least 50% and planted-bias consequence at
  least 10% on W8's configuration (W8c's criteria).
- **Episode identity:** each model's five runs must carry the oracle reference's episode hashes, or the model is dropped
  and listed.

## 10. Gates, cost, job, stopping

**One GPU job** (H200, 3 h limit, `--deadline` 2026-12-16 17:00, afterok on W8d's prepare job 7711188 and training job
7711189). In order: W8e's tests (any failure: the job stops); the 1B phase; the 7B phase only if the 1B gate passed; the
analysis. Each phase first runs its gate, written to `lm1B/gate.json` or `lm7B/gate.json`:
- base snapshot (7B: B7Bt's revision 7df9a825);
- upstream (7B only): W8d's `train_gate.json` passes at W8d's commit 9c6fb54;
- adapters (review I1): at 1B all 12 must match W8c's manifest; at 7B, W8d's manifest lists only its usable runs, so
  P and PR seed 3 and at least 5 seeds with both arms must be present and match; a run absent from the manifest is not
  run and is listed; a run present but not matching fails the gate;
- exposure as in section 9, from W8d's references written at W8d's commit (review I7);
- the base snapshot exists (1B) or is B7Bt's revision (7B), and the stop time has not passed (reviews I7, I8);
- routing check;
- smoke: P then PR seed 3 (an adapter swap) through all five runs on 20 episodes, scoring checks passing, every file
  written.
A failed gate stops its phase (and the 7B phase if the 1B gate failed); the analysis then reports. Each phase deletes its
old `gate.json` first, so a stale pass can never release a phase (review I3). Gates are never relaxed or retried. The job's
tests include W8d's check that the reused W8c, W8 and house modules are byte-identical to W8c's freeze (review I10).

**Cost, from measured rates.** W8c's 1B threshold unit on W8's configuration took 98 s per model (two task lines and the
calibrated view; job 7705320, H200); 7B scales by 3.1 to 4 (B7Bt's and B2's probe scoring of the same 18,720
sequences). W8e's five runs per model cost about 1.6 times a W8 unit: about 2.7 minutes per 1B model, and per 7B
model at the measured scaling 8.4 to 10.8 minutes (2.7 minutes per 1B model times 3.1 to 4; confirming review
N5). Total about 2.3 to 2.8 hours including base loads, smokes and the analysis. **Reservation 3.0 GPU-hours** (the
limit). No new model starts after 160 minutes; models run 1B first, then 7B, and within each size P for all seeds before
PR (review M9), so at the upper end of the estimate the stop time costs the last one or two 7B PR models (the control),
never a P model before every P model has started. Storage
under 0.2 GB.

**Submission (review I2).** `W8e_submit.sh` makes each W8d job still pending or running an `afterok` dependency, drops
a completed one but requires its output (`refs/refs_b2.json`, `train_gate.json`), and refuses any other state. If W8d's
training times out, the afterok cannot be met and the whole W8e job is cancelled, including the 1B phase (T1 needs both
sizes; review I9); recovery would be W8d's `MODE=traingate` at W8d's commit, then a resubmission passing that job's ID as `W8D_TRAIN`
(the script refuses the timed-out ID), by the coordinator's decision (confirming review N8). If the GPU job ends before
its analysis, `W8e_cpu.sbatch` runs it by hand, with `COMMIT` set to the commit the models were made at if the checkout
has moved (confirming review N9). No automatic retry; a resubmission (`RESUME=1`, models skipped only at the same commit) only
by the coordinator's decision.

## 11. Not done

- **The value-of-information planner** (owner's request): not run for W8e, about 1 GPU-hour more within a 3-hour cap; the
  owner's request for value of information is met only by W8d's value-of-information units (P, 160 episodes).
- **The scoping's "settled-only line" variant** (the model's neutral-line predictions everywhere, line predictions on
  settled takes), suggested in review M2 as a bracket with the model's own competitors: it mixes the two lines' levels on
  different boxes (the neutral line's lower prior for the goal object), which in the scoping inflated the cost; not run.
- **A replay that swaps 1B and 7B components** (review M4): the swapped planner reaches histories neither model was
  queried on, so it cannot be computed from saved predictions; the baseline and line-effect readouts replace it.
- **Full prompt logs** (review I11): only the settled-query predictions are saved.
- S, PRm and Q arms; seeds 9 to 14.

## 12. Review responses

Two independent reviews of commit 1949d17, saved verbatim: `review_W8e_method_2026-12-12.md` (M) and
`review_W8e_implementation_2026-12-12.md` (I). All changes were made before the freeze; no W8e run exists.

**Methodological review** (nothing fatal).

| Finding | Response |
|---|---|
| M1 Counterfactual with a nearly implied sign; "Yes" misreadable | Adopted: primary renamed (section 1); the report's headline must quote the isolated cost and the deployed bound and settled-take counts together; outcome rows reworded; information value stated (section 1). |
| M2 Forced-take dominance; step breakdown wrongly dropped | Adopted: a CPU replay attributes each episode's isolated cost to its first settled take's step, rule (forced or threshold), kind and origin (section 6; tested to sum to the total); the ranking-under-forced-commit character stated (section 1). The settled-only-line bracket is not run (section 11, with the reason). |
| M3 Predictions not saved | Adopted: every settled-failing goal-take query under both lines is saved with probability, kind and on-path flag; readouts pre-specified (section 6). |
| M4 Registration confound | Adopted: explanation Rg added; T1 cannot separate R from Rg, stated; positive readings worded without a claim about the shortcut's strength; exploratory baseline and line-effect contrasts from the saved predictions. The swapped replay is not computable (section 11). |
| M5 Negative control without consequence | Adopted: (P − PR) 1B − 7B secondary and a wording condition (section 6), with an outcome row. |
| M6 Precision overstated | Adopted: per-seed simulation from per-seed probe means (section 5); power stated as about 0.6 to 0.95 (section 8); per-seed values, SD and $d_z$ printed. |
| M7 Deployed claim without a rule | Adopted: 95% upper limit below 1 point per size (section 6); outcome row for the failing case; analytic cap reported. |
| M8 Incomplete explanations and table; weak bases | Adopted: 24 locked probes, the optimistic "without the line" side and the non-comparable 0.13 to 0.20 stated (section 5); harm by kind through the attribution; outcome rows added. |
| M9 Run order | Adopted: P for all seeds before PR. Within a model the plain runs come first because the on-path flags need them; the isolated runs are fast (CPU-bound, few model queries). |
| M10 Reporting gaps | Adopted: value of information stated as unmet by W8e (section 11); decision-change direction, $d_z$, per-seed values and the actual settled-take columns reported; secondaries labelled "exploratory (pre-specified)"; the whole line cost labelled a recomputation. |
| M11 Routing check a pass-through | Fixed (with I4): a predictor that raises on any unsettled key, and a planted settled predictor. |
| M12 Qualifier not in the wording | Adopted: the report prints the qualifier in its first lines; the outcome table states it. |

**Implementation review.**

| Finding | Response |
|---|---|
| I1 (blocker) 7B gate demands all 12 | Fixed: 7B needs the smoke pair and 5 seeds with both arms; absent runs are not run and listed; a mismatching run fails; 1B still needs all 12; tested. |
| I2 afterok on finished jobs; no resubmission path | Fixed: the submit script checks each W8d job's state with `sacct` (pending or running: dependency; completed: output required; otherwise refuse); `RESUME=1` works without dependencies. |
| I3 Stale gate | Fixed: each phase deletes its `gate.json` first. |
| I4 Routing check | Fixed (as M11). |
| I5 "n/a" column | Fixed. |
| I6 Settled-take labels | Fixed: "avoidable retry or locked-box takes". |
| I7 Reference commit, 1B base | Fixed: references must be W8d's at W8d's commit; the base path must exist. |
| I8 Stop time before load | Fixed: a time criterion in the gate, checked before the base model loads. |
| I9 W8d timeout cancels the 1B phase | Stated, with the recovery path (section 10). |
| I10 Hash test not run | Fixed: the job runs W8d's module-hash test. |
| I11 Provenance, fallback | Settled-query predictions saved (M3); `W8e_cpu.sbatch` for the analysis by hand; full prompt logs not saved (section 11). |

**Confirming review** (`review_W8e_confirm_2026-12-12.md`, of 8dfe80a): can be frozen; every earlier finding fixed or
answered. New findings, all answered before the freeze:

| Finding | Response |
|---|---|
| N1 A negligible T1 lost the regret qualifier | Fixed (prefix match), tested. |
| N2 Counts read with a points margin | Fixed: estimate and interval only. |
| N3 "At least 0.5" instead of the decision-relevant comparison | Fixed: the share of settled queries beating the best exact live box, per role and kind; 1B − 7B reported (section 6). |
| N4 Analytic cap not computed | Fixed: computed by replay and printed in the headline; tested. |
| N5 7B time understated | Corrected (section 10); the cap holds. |
| N6 Contradictory run-order sentence | Fixed. |
| N7 Missing PR runs trigger the control wording | Stated, and flagged in the report. |
| N8 Empty array; recovery wording | Fixed (`${DEPARG[@]+...}`; ICE has bash 5.1 anyway); recovery wording corrected. |
| N9 Fallback commit | `COMMIT` override in `W8e_cpu.sbatch`. |
| N10 Formatting, smoke file check, code list | Fixed. |

