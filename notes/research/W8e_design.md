# W8e: does the 7B models' smaller settled-retry distortion reduce planning harm? A settled-route planner experiment

**Status: post hoc; approved 2026-12-12 18:40 EST by the coordinator under the owner's delegation (cap 3.0 GPU-hours from
the uncommitted budget), conditional on independent reviews and a freeze before submission.** Designed on 2026-12-12 from
`W8e_scoping.md`, after W8d was frozen and submitted. No W8c, W8d or W8e planner outcome has been read. The probe scores
of B2's 1B and B7Bt's 7B models are known and set the predictions (section 5). The primary test is confirmatory for a new
question on new runs. Changes after the freeze go to `W8e_deviations.md`, dated, before the affected results are read.

**Code.** `wf/research/w8e/` (`core.py`: the two route-isolating predictors and a routing check; `run.py`: the GPU runner
with its gate; `analysis.py`), `tests/research/test_w8e.py`, `pace/research/W8e_gpu.sbatch`, `W8e_submit.sh`. W8c's
planner, language-model predictor and runner class, W8's modules and B's house modules are imported unchanged (W8d's
test checks their SHA-256 against W8c's freeze tag; that test is in this branch's history). W8d's frozen code and jobs are
not touched; W8e reads W8d's adapters, manifest, training gate and references only.

## 1. Question

The owner asked whether the 7B models' reduced probability-level distortion translates into reduced planning harm. What
7B training reduces is the task line's distortion of predictions on *settled retries*, takes that have already failed
(decision flips on retry probes 23% at 1B, 6% at 7B), much less on takes from boxes reported locked (51% and 41%), and
not on uncertain takes. W8d asks about the planner's whole task-line cost, which runs through uncertain takes. W8e asks
the settled-route question directly, in two forms:

1. **Isolated settled route (primary).** How much expected success does the task line's distortion of a model's
   predictions on settled-failing takes cost a planner that is otherwise exact, and is that harm smaller for 7B models
   than for 1B models trained on the same data in the same order?
2. **Deployed settled route (secondary).** In the planner run with the model's full predictions, how much of the
   task line's harm goes through settled-failing takes, and does it shrink at 7B?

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
| **N. No settled-route harm** (settled predictions too low to be chosen even by an otherwise exact planner) | about 0, not interpretable | about 0 | about 0 |

**Simulated sizes** (`W8e_scoping.md`, planted predictors matched to the probe means; the "low" bracket reproduces W8's
measured 1B behaviour, the "probe" bracket uses the probe means directly):

| Quantity (points) | Low bracket | Probe bracket |
|---|---|---|
| Isolated harm, 1B P | 10.1 to 11.1 | 19.2 |
| Isolated harm, 7B P | 3.2 to 3.6 | 5.4 |
| T1, isolated, 1B − 7B | 6.6 to 7.9 | 13.8 |
| Deployed settled-route harm, 1B P / 7B P | 0.5 to 0.7 / 0.3 to 0.4 | 2.8 / 0.8 |
| Settled-failing takes per episode, isolated with the line, 1B / 7B | 0.58 to 0.62 / 0.20 to 0.21 | 1.08 / 0.32 |

**Predictions, written before any run.** T1 positive, about 6 to 14 points ("difference (positive)"); both isolated
harms positive; isolated retry takes fall from 1B to 7B, locked-box takes do not; deployed settled-route harm below 1
point at both sizes and its scale contrast "no difference"; PR's isolated harm about 0 at both sizes.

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

**Secondary (pre-specified, unadjusted readings):** deployed settled-route harm, P, 1B − 7B; isolated harm on realised
success, 1B − 7B; the whole line cost, P, 1B − 7B (a replication of W8d's S3 within W8e's runs); isolated settled retry
takes and locked-box takes per episode with the line, P, 1B − 7B; isolated and deployed harm, P − PR, at each size (PR is
the negative control); each size's and arm's own harms, line cost, regrets and settled takes.

## 7. Outcome to interpretation

| T1 reading | Meaning |
|---|---|
| Positive (not negligible), regret condition met | Yes: the 7B models' smaller settled-retry distortion reduces the planning harm it would cause a planner exposed to it (R, or O with the same sign). With the deployed harm below 1 point, the settled route carries little harm in the planner as deployed at either size. |
| Positive, regret condition not met | The isolated harm is smaller at 7B, but the cost with the line is not shown lower; the difference may come from the predictions without the line. |
| Positive, negligible | A reduction smaller than 2 points (L, or O). |
| No difference | The settled distortion costs this otherwise exact planner about equally at both sizes (L, or a route the probes miss). |
| Negative | 7B's settled predictions cost more; reported as found. |
| Not interpretable | No isolated harm at 1B (N): the settled distortion does not move this planner even when everything else is exact. |
| Not determined, not computed | The seeds could not tell, or too few finished. |

**What W8e cannot show.** The isolated planner is a counterfactual, not a deployed agent; its harm is the decision
consequence of the settled predictions given exact predictions elsewhere. Anything about other planners, worlds or
configurations; size separated from the recipe differences listed in section 4; mechanism.

## 8. Precision

Sampling error per seed at 1,000 episodes: per-episode SD of the scale difference 13 to 17 points, so about 0.5 points.
The spread between training runs dominates: across seeds 3 to 8 the 1B P models' settled probability shift ranges from
0.13 to 0.34 (SD 0.075, a third of its mean), the 7B models' from 0.078 to 0.106 (SD 0.011). Scaling the isolated harm
in proportion gives seed-level SDs of about 3.5 (1B) and 0.4 (7B) points, about 3.6 for $d_s$. With six seeds the
standard error is about 1.5 points and the minimum detectable effect at 80% power (two-sided, 0.05) about 5 points (3.7
at a spread of 2.5). The predicted 6.6 to 14 points are detected with probability about 0.85 to 1. "No difference" is
reachable only for a true contrast near 0. The deployed contrast (predicted 0.2 to 0.3 points, seed-level SD about 0.3)
will read "no difference" with near certainty and cannot resolve its size.

## 9. Controls and checks

- **Oracle and routing:** with exact predictions substituted for the model, both hybrid planners reproduce the oracle's
  actions and expected success exactly (gate criterion and test).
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
- every adapter of the 12 matches its manifest and has stored scores;
- exposure as in section 9;
- routing check;
- smoke: P then PR seed 3 (an adapter swap) through all five runs on 20 episodes, scoring checks passing, every file
  written.
A failed gate stops its phase (and the 7B phase if the 1B gate failed); the analysis then reports. Gates are never
relaxed or retried.

**Cost, from measured rates.** W8c's 1B threshold unit on W8's configuration took 98 s per model (two task lines and the
calibrated view; job 7705320, H200); 7B scales by 3.1 to 4 (B7Bt's and B2's probe scoring of the same 18,720
sequences). W8e's five runs per model cost about 1.6 times a W8 unit: about 2.7 minutes per 1B model and 7 to 9 per 7B
model. Total 1.9 to 2.4 hours including base loads, smokes and the analysis. **Reservation 3.0 GPU-hours** (the limit).
No new model starts after 160 minutes; models run 1B first, then 7B by seed (P then PR), so a time limit costs the last 7B
seeds. Storage under 0.2 GB. No automatic retry; a resubmission (`RESUME=1`, models skipped only at the same commit) only
by the coordinator's decision.

## 11. Not done

- The value-of-information planner for the isolated estimand (about 1 GPU-hour more).
- A breakdown of the isolated harm by the planner step at which the settled take happens: the records do not store it.
- S, PRm and Q arms; seeds 9 to 14.

## 12. Review responses

(Filled in after the reviews.)
