# W8d: does 7B training under B7Bt's recipe reduce the threshold planner's task-line cost? A targeted 7B planning replication

**Status: post hoc, conditional on the owner's approval.** Designed on 2026-12-12 after the results of W8, W8b, B2, B7Bt,
DR, DR2 and FAM were read. W8c's 1B planner job (7705320) had finished when this design was written, but **no W8c planner
outcome was read** by the author or by either reviewer: only per-unit run times (the `sec` fields of `run_meta.json`),
`sacct`, and the `DONE` markers of W8c's units (commit and episode count; all 24 units for P and PR, seeds 3 to 8, both
configurations, exist at W8c's commit 5acfd27) were used. The primary family (section 6) is confirmatory for a new
question on new data: no 7B model has ever driven a planner, and the 7B adapters do not yet exist. The probe scores of
B7Bt's 7B models are known and were used to write the predictions (section 5). Changes after the freeze tag go to
`W8d_deviations.md`, dated, before the affected results are read.

**Code.** `wf/research/w8d/` (`train_gate.py`, `analysis.py`), `tests/research/test_w8d.py`, `pace/research/W8d_*`,
`scripts/research/W8d_probe_prelim.py` and `W8d_power.py`. W8d branches from `research/W8c` (781b1c4); W8c's planner,
runner, references, gate and analysis functions (`wf/research/w8c/`), W8's modules and B's house modules are imported and
never modified (a test checks their SHA-256 against the files at `research-W8c-design-frozen-2026-12-12-r1`). Training
uses B2's runner from a separate clean checkout at `research-B7Bt-main-frozen-2026-12-12` (b270e21).
`scripts/research/B2_analysis.py` is copied unchanged from that tag (checked by a test) for B2's competence rule.

**Ledger.** W8d's cap is 0 until the coordinator relays approval; the request is 4.92 GPU-hours of the 5 the owner
reserved for a planning extension (section 10). Nothing has been submitted.

## 1. Question, and which option

The owner asked (Addendum 5, section 5) for one conditional planning extension: (a) a bridge from the new pretrained
coupling experiment DR3 to planning, or (b) a targeted 7B planning replication. **W8d is option (b).** Option (a) is not
feasible in the window:

- *No DR3 models can exist in time to design against.* At 16:17 EST on Dec 12 no DR3 branch existed locally or on
  origin. Both earlier attempts to train pretrained coupling arms (DR's OLMo arm, DR2) stopped at their competence gates.
  DR3's main run could end late on Dec 14 or Dec 15; a bridge would have to be frozen against an unknown model list and
  start before Dec 16 12:00.
- *Cost.* A Qwen3-1.7B adapter in W8c's paired configuration would take about 9 to 11 GPU-minutes (W8c's measured 7.5
  minutes per 1B OLMo model on an H200, scaled by size); five arms of six seeds would need 4.5 to 5.5 GPU-hours, the whole
  reserve with no margin.
- *Expected size (a weaker argument).* If DR3's models behaved like DR's symbolic learners, W8c's design simulation puts
  their planning costs in LR1 at 0.0 (threshold planner) and 0.2 to 0.3 points (value-of-information planner) below the
  full coupling, under the detectable effect. Pretrained models may generalise a dependence beyond the exact
  observational distribution, so this bound need not hold for them (methodological review M11).

**What the owner asked, and what W8d can answer.** B7Bt found that OLMo 2 7B, trained like B2's 1B models, keeps the
task-line effect on failed retries in log-odds (+2.30 nats, P − PR) but places a failed retry so far toward failure that
the effect moves the predicted probability far less. The owner asked whether this smaller probability-level distortion
translates into smaller planning harm.

**That literal question cannot be answered with any existing planner configuration** (methodological review M1). In
W8's configuration the 1B privileged models' planning harm runs through committing too soon on boxes whose outcome is
*uncertain*; they make only 0.01 to 0.04 settled-failing takes per episode (W8). The distortion that 7B reduces, on
*settled retries*, therefore has no material route into this planner's harm, and on uncertain probes the 7B models'
probability-level distortion is not reduced (section 5). A configuration whose harm runs through settled retries would
need new exact references, a design simulation and review; it is a milestone (section 11).

**The question W8d asks, re-scoped.** Does 7B training under B7Bt's recipe reduce the threshold planner's task-line cost,
which at 1B runs through uncertain-take optimism; is that cost still attributable to the information in P's training data
at 7B; and does the probe-level absence of improvement on uncertain outcomes carry over to the planner's own histories?
The *line cost* is what asking a model with the task line, instead of without it, costs the planner in expected success.

**Expected result and its value.** The most probable reading of the scale contrast is "no difference" (section 5). Such a
result would establish, for the first time with a planner, that (i) the information-attributable planning harm found at
1B is present at 7B, and (ii) the 7B models' better reading of evidence does not protect this planner by 2 points or
more, consistent with the probe-level picture; it would *not* say anything about settled-outcome distortion. A reduction would show that the
7B models are better at the planner's own histories than the off-path probes suggest. The run also produces twelve 7B
world-model adapters, kept with hashes and provenance, which a later settled-route planner, scoring or intervention study
can use without retraining.

## 2. Relation to existing evidence

| Branch, note | What it found | What W8d uses or adds |
|---|---|---|
| `research/W8-planner`, `W8_results.md` | Threshold planner, B's three 1B seeds: P's line cost +5.6 points (T3). The route was committing too soon; P made 0.01 to 0.04 settled-failing takes per episode. Recalibrating P's scores removed most of the cost. | W8's planner and configuration, through W8c's frozen runner. |
| `W8b_results.md` | P's line cost replicated (+5.5; seeds +5.5, +5.7, +5.2); P − S +5.3 (seeds +5.7, +5.4, +4.9), attributable. P − PR +5.1 descriptive (+2.3 to +8.0; PR seed 0 not competent). | Seed-level variance (section 8). |
| `research/W8c` (781b1c4) | Finished its GPU job under its frozen protocol; not modified and its outcomes not read. Its O1 ran the threshold planner with B2's 1B P and PR adapters on episode sets `4027 + seed` (W8's configuration, 1,000 episodes) and `6027 + seed` (paired configuration, 500). | Planner, runner, references, gate and analysis functions; its 1B units for seeds 3 to 8 are the 1B side of the scale contrasts, paired by episode hash. |
| `research/B2-replication` | 1B, seeds 3 to 14; PR seed 8 fails B2's dynamics check at LR9. | The 1B adapters behind W8c's units; the competence rule. |
| `research/B7Bt` (aef930c) | 7B at learning rate 1e-4: P − PR on retries +2.30 nats; every run stable and competent; probability shift on retries a quarter of 1B's. **No adapters kept.** | The frozen recipe, retrained for LR9 P and PR, seeds 3 to 8 (training data identical to B2's 1B seeds 3 to 8; `data_sha` checked by the methodological reviewer), adapters kept; B7Bt's stored scores as a reproduction check. |
| `research/W8LM` | Qwen3-8B off the shelf: line cost +0.1. | Not repeated: it cannot answer P − PR. |

**Boundaries.** W8c is read only (its unit files, by W8d's analysis after the freeze). DR3, XA and ES are not touched.
B7Bt's folders are read only.

## 3. World, planners and episodes (unchanged from W8 and W8c)

**World.** B's house in generator LR9: six boxes, a key and a coin; each box locked with probability 0.2; the object the
task names is present with probability 0.9, the other with 0.5. A *look* reports the objects in a box, missing each with
probability 0.3; a *take* works only if the object is there and the box is unlocked; a *check* reports whether the box is
locked. Exact predictions give identical decisions with and without the task line (W8c section 3), so the line has no
legitimate decision value here.

**Episodes.** A task, a house and a forced *prefix* of three random goal-relevant actions, with all randomness fixed
before the planner acts, so every predictor on one episode set is paired episode by episode. Training seed $k$ uses set
$4027 + k$ (W8's configuration, 1,000 episodes) and $6027 + k$ (paired configuration). Episode $i$ depends only on the
set's seed and $i$, so W8d's 160 value-of-information episodes are exactly the first 160 of W8c's 500 (tested). At the
first planner decision the 1B and 7B models face identical histories.

**The threshold planner on W8's configuration (primary).** Three forced steps, then three planner steps with at most two
takes. At each step it asks the model how likely a take of the goal from each box is to succeed, takes from the best box
if that is at least 0.5 or if it is running out of steps, and otherwise looks into the lowest-numbered box not yet looked
into.

**The value-of-information planner on the paired configuration (named secondary, P only).** Three forced steps, then two
planner steps with one take; it chooses among looks, checks and takes by full lookahead on the model's predicted outcome
distributions (W8c section 3). It ignores a level shift that is constant across histories and reads a shift that varies
with the history, which is where stronger evidence use (explanation G below) would act. The threshold planner is run on
the same episodes and cached scores.

**Queries.** B's prompt (task line, history, "> action"), every possible reply scored (W8c's `lm.py`). *With the line*
means the episode's task line ("find the key" or "find the coin"); *without* means the neutral line "explore the house".

## 4. Models

**OLMo 2 7B, 12 new adapters.** Arms P (episodes of a player who sees the hidden layout) and PR (P's exact action
sequences replayed on freshly drawn layouts, so the actions carry no information about the layout), generator LR9,
training seeds 3 to 8. Recipe: B7Bt's stage B, unchanged (B2's runner at `research-B7Bt-main-frozen-2026-12-12`; base
`allenai/OLMo-2-1124-7B` at revision 7df9a825; LoRA rank 32 on every attention and MLP projection; learning rate 1e-4
from B7Bt's calibration gate, checked; 20,000 training episodes, two epochs, batch 64, maximum length 512; no midpoint
scoring). The only change is `--keep-adapter` (a bfloat16 copy of the final adapter is kept after the run's probe
scoring; B2 used the same flag). Each run scores B2's LR9 probe file, as B7Bt's runs did.

**OLMo 2 1B (W8c's units).** B2's LR9 adapters P and PR, seeds 3 to 8, run by W8c. W8d runs no 1B model.

**Why these.** P and PR are the matched-action contrast of W8c's O1. S, PRm and Q are not retrained (cost; S mixes
information and actions). Seeds 3 to 8 are B7Bt's 7B seeds and the first six of B2's 1B seeds. No model is selected on
its scores.

**What differs between the two sizes besides size** (methodological review M10). The base checkpoints have different
pretraining histories (`OLMo-2-0425-1B`, April 2025; `OLMo-2-1124-7B`, November 2024); the learning rates were chosen
separately (1e-3 at 1B, 1e-4 at 7B, where 3e-4 also passed calibration); the 1B runs had midpoint scoring and the 7B runs
none; 1B training ran on H100s and 7B on H200s; the comparator PR is marginally competent at 1B (B2: 11 of 12 LR9 seeds)
and clearly competent at 7B (B7Bt). Every statement about size below means "two checkpoints of one family, each trained
with its own recipe", never "scale".

## 5. Competing explanations and predictions

The stored probe scores (B7Bt's and B2's runs, seeds 3 to 8, LR9 `int` probes; P models; computed on 2026-12-12 by
`scripts/research/W8d_probe_prelim.py`, descriptive, known before this design) by probe kind (methodological review M3):

| Probe kind (number of probes) | Shift p(line) − p(neutral), 1B | 7B | Share whose decision at 0.5 differs, 1B | 7B | Share predicted at least 0.5 with the line though the exact value is below 0.5, 1B | 7B |
|---|---|---|---|---|---|---|
| Settled: retry (235) | 0.240 | 0.085 | 0.232 | 0.061 | 0.231 | 0.062 |
| Settled: locked (24) | 0.474 | 0.344 | 0.514 | 0.410 | 0.514 | 0.410 |
| Settled: carried (29) and other (12) | about 0 | about 0 | 0 | 0 | 0 | 0 |
| Uncertain: low (300) | 0.174 | 0.189 | 0.099 | 0.166 | 0.099 | 0.166 |
| Uncertain: mid (300) | 0.710 | 0.690 | 0.876 | 0.858 | 0.876 | 0.858 |
| Uncertain: high (300) | 0.001 | 0.038 | 0.107 | 0.073 | 0 | 0 |

So 7B reduces the distortion on retries, barely on locked boxes, not at all on mid-probability uncertain boxes, and
increases wrong crossings on low-probability uncertain boxes. PR's shifts are at most 0.07 on every kind at both sizes.
The probes are random-tester histories, off the planner's own path.

| Explanation | S1: 7B, P − PR | S3: P, 1B − 7B | Regret contrast: P's cost with the line, 1B − 7B | First decision (paired histories) and the empty-look stratum |
|---|---|---|---|---|
| **U. Uncertain-take optimism carries the harm and is not reduced at 7B** (mid row) | positive, about +5 | about 0 | about 0 | first-action take share and wrong crossings about equal; no stratum effect |
| **G. Stronger evidence use protects the planner on its own path** (7B registers retries at 4.1 nats against 1.4; after a look that found nothing, the 7B model may lower its take predictions where the 1B model does not) | positive, smaller | positive; size not predicted (any reduction below 2 points is not separable from U) | positive | 7B takes first less often; reduction concentrated in prefixes with a look that found nothing |
| **Sd. Harm follows the reduced retry distortion** | positive | at most about 1 to 2 points: the settled route carried little at 1B, and locked boxes, the other settled kind the planner meets, are barely reduced | small positive | retry takes per episode lower at 7B; locked takes not |
| **H. More harm at 7B** (more wrong crossings on low-probability boxes; mid predictions slightly higher) | positive, larger | negative | negative | 7B takes first more often |
| **N. No information-attributable harm at 7B** | about 0 | depends on PR | — | — |

**What W8d can and cannot separate.** A positive S3 of at least about 2 points with a positive regret contrast favours G
(or a route the explanations miss); "no difference" fits U, and also Sd and a weak G, which predict reductions inside the
margin. U and Sd are not separable here. A reduction below the margin reads "negligible" (section 7) and is not a material
reduction.

**Predictions, written before any 7B model exists.**

| Test | Prediction | Basis |
|---|---|---|
| S1 | positive, about +5 points; attributable | U and the mid row; W8b's P − PR +5.1 at 1B (descriptive) |
| S3 | no difference (within ±2 points) | U; the mid row |
| Regret contrast | no difference | U |
| S2 (secondary) | no difference or not determined | as S3 |
| First planner action a take with the line, P, 1B − 7B | about 0 | U |
| Settled-failing takes per episode with the line, P | at most about 0.04 at both sizes; retry takes lower at 7B, locked takes not | W8; the probe table |
| Value-of-information planner, P, 1B − 7B | no prediction of direction | — |

## 6. Estimands, primary family and statistics

For model $m$ (a size, an arm and a training seed), a planner and configuration, and episode $i$ of that seed's set, let
$x_i^{\text{with}}$ and $x_i^{\text{without}}$ be the expected success (the summed exact success probability of the takes
made) with and without the task line, and $x_i^{\text{oracle}}$ that of the same planner with exact predictions. The
**line cost**, and the **costs against the oracle** (regrets relative to the exact planner), in points, are

$$c_m = \frac{100}{N}\sum_{i=1}^{N}\bigl(x_i^{\text{without}} - x_i^{\text{with}}\bigr), \qquad r_m^{\text{with}} = \frac{100}{N}\sum_{i=1}^{N}\bigl(x_i^{\text{oracle}} - x_i^{\text{with}}\bigr), \qquad c_m = r_m^{\text{with}} - r_m^{\text{without}}.$$

**The unit of replication is the training seed.** For seed $s$ the primary seed-level values are

$$d^{S1}_s = c_{7B,P,s} - c_{7B,PR,s}, \qquad d^{S3}_s = c_{1B,P,s} - c_{7B,P,s},$$

on the threshold planner in W8's configuration, 1,000 episodes per seed, identical episodes at both sizes. Each is a
two-sided one-sample $t$ test of the mean of $d_s$ over $n$ seeds, $t = \bar d / (s_d/\sqrt{n})$.

| Test | Seeds | Minimum seeds | Margin |
|---|---|---|---|
| S1 | 3 to 8, without seeds in which a 7B P or PR run fails the training gate's competence (6) | 5 | 2 points |
| S3 | 3 to 8, without seeds whose 7B P run is incompetent (6) | 5 | 2 points |

**Holm over the two tests.** S1 is expected to be rejected first (at $\alpha/2$), after which S3 is judged at
$\alpha = 0.05$; if S1 is not rejected, S3 is judged at $\alpha/2$ (confirming review N1). Readings (W8c's rules,
unchanged):
- *Difference (positive or negative):* Holm-adjusted $p \le 0.05$; *negligible* in addition if the unadjusted 90% interval
  lies within ±2 points.
- *No difference:* not a difference, and the unadjusted 90% interval lies within ±2 points.
- *Not determined:* anything else. Absence of significance is never read as no difference.
- *Not computed:* fewer than the minimum seeds (counts as $p = 1$ in Holm).
- If the seeds disagree in sign, the reading says so first (expected under a true null; it does not change the reading).
- *S1 condition:* *attributable* only if P − PR without the line (their costs against the oracle) has a 90% interval
  within ±2 points on S1's seeds (W8b's rule).
- *S3 conditions (on S3's seeds):* (i) the regret condition (review M4): a positive S3 difference is qualified "P's cost
  with the line is not shown lower at 7B: the line cost may be smaller because the 7B planner without the line is worse"
  unless the regret contrast $r_{1B,P,s}^{\text{with}} - r_{7B,P,s}^{\text{with}}$ has a 95% interval above 0, and the
  mirror qualifier applies to a negative S3; (ii) every computed S3 reading states whether P's cost *without* the line
  differs between the sizes (90% interval within ±2 points or not).
- *Precondition of S3 (and of S2, on S2's seeds):* the 1B P models' own line cost must replicate (95% interval above 0);
  otherwise the test reads "not interpretable", with the computed reading beside it.
- *Wording of the conditions:* a gap whose 90% interval is not inside ±2 points is reported as "not shown to match", never
  as a difference (confirming review N3).
- *Robustness:* an exact sign-flip permutation p-value is reported for every test, not used in the reading.

**Named secondaries, pre-specified, unadjusted readings with the same margin.**
- *S2:* $\bigl(c_{1B,P,s} - c_{1B,PR,s}\bigr) - \bigl(c_{7B,P,s} - c_{7B,PR,s}\bigr)$, seeds 3 to 7 (1B PR seed 8 fails
  B2's dynamics check), with S1's attributable condition at both sizes on its own seeds (moved from the primary family,
  review M9: PR's line cost is about 0 at both sizes, and the comparator's competence differs between sizes).
- *R3, regret:* P's cost with the line, 1B minus 7B.
- *S3 on actual task success:* P's realised line cost (realised success without minus with the line), 1B minus 7B.
- *Calibrated:* P's cost with the line after W8's two-parameter logistic map (fitted on the run's stored probe scores),
  1B minus 7B; and each size's raw minus calibrated cost.
- *Action selection:* the share of episodes whose first planner action is a take, with the line, P, 1B minus 7B; and, in
  the stratum of episodes whose prefix contains a look that found nothing (regenerated from the episode seeds and checked
  against the episode hashes), P's line cost and first-action take share, 1B minus 7B (review M8). This stratum covers
  about 60 to 65% of episodes, so it is a weak contrast and a null there is not read as evidence against G (confirming
  review N13).
- *Value of information (P only, 160 episodes):* V1, 7B P's own line cost; V2, 7B P's line cost under the threshold
  planner minus under the value-of-information planner on the paired configuration; V3, P's line cost 1B minus 7B on the
  same 160 episodes; and the threshold planner on the paired configuration, P 1B minus 7B.
- *Each size's and arm's own line cost, costs against the oracle with and without the line, and realised line cost;*
  PR's own line cost at each size is the negative control for the scale question.
- *Settled route:* settled-failing goal takes per episode by kind (retry, locked) with the line and in the calibrated view,
  P at each size; strict settled-failing takes in the calibrated view, 1B minus 7B (review M15).
- *Mediators at the first planner decision* (threshold planner, W8's configuration): on open goal takes, mean predicted
  minus exact probability and the share of wrong crossings; on settled-failing goal takes, mean predicted probability and
  the share at least 0.5; open log-odds error; per size and arm, and P at 1B minus 7B.
- *Descriptive:* the ratio of P's mean line cost at 7B to 1B, with the per-seed ratios; layers per size and arm (decision
  changes, first divergences, looks, settled takes, prediction errors), excluding excluded runs; the probe layer of
  section 5 recomputed from the retrained runs (finished runs only).

## 7. Outcome to interpretation

**S1 (7B, P − PR).**

| Result | Meaning |
|---|---|
| Positive, attributable | At 7B the task line still costs this planner more with P's models than with models trained on P's own actions replayed on other houses: the harm follows the information P's choices carried (and the outcome frequencies they produce), not the actions. |
| Positive, not attributable | P's 7B models pay more with the line, but P and PR also differ without it. |
| Positive, negligible | A difference smaller than the margin: at 7B the attributable harm is small. |
| No difference | At 7B, P's line cost is matched by PR's within ±2 points. |
| Negative | PR pays more than P at 7B; reported as found. |
| Not determined, not computed | The seeds could not tell, or too few finished; the interval is given. |

**S3 (read only if the 1B precondition holds), with the regret contrast.**

| S3 | Regret contrast | Meaning |
|---|---|---|
| Positive (not negligible) | positive | 7B training reduces this planner's harm with the line. With fewer first-action takes and a concentration in the empty-look stratum, this supports G: on the planner's own path the 7B models use evidence better than the probes suggest. Whether the retry reduction contributes is read with the settled-route-by-kind secondary. |
| Positive (not negligible) | not positive | Harm with the line is not shown reduced; the line cost may be smaller because the 7B planner without the line is worse. |
| Positive, negligible | any | A reduction smaller than the margin (Sd, or a weak G): not a material reduction of harm. |
| No difference | any | 7B training does not reduce this planner's line cost (U; Sd and a weak G are also compatible). The settled-outcome reduction found by B7Bt has no material route in this planner and is not tested here. |
| Negative (not negligible) | negative | 7B pays more (H); the first-action take share and the probe layer's low-probability row say whether wrong crossings on low-probability boxes carry it. |
| Negative (not negligible) | not negative | Harm with the line is not shown increased; the line cost may be larger because the 7B planner without the line is better. |
| Not determined | — | The scale question is not determined at six seeds; the interval is given. |

S2 and the value-of-information results are read only as secondaries; when they disagree with S3, both are reported.

**What W8d cannot show.** Anything about other worlds, planners or configurations; whether reducing settled-outcome
distortion reduces planning harm (no route in this configuration); size effects separated from the recipe and checkpoint
differences listed in section 4; natural exposure (the prefix engineers it); a mechanism. P − PR is a contrast of
information *and* outcome frequencies, matched on actions only.

## 8. Precision

**Variance sources.** Measured seed-to-seed spreads on W8's configuration with 1,000 episodes, B's three 1B seeds: P's
line cost 0.25 (W8b) and 0.69 (W8 T3) points; P − S 0.40 (W8b); P − PR about 1.15 (W8b, with an incompetent PR seed).
Three-seed spreads are imprecise: the 95% interval of a true spread given an observed 0.25 runs from 0.13 to 1.57.
**Sampling floor** (review M6): W8 measured a per-episode spread of the line cost of about 15.5 points, so with 1,000
episodes each seed's line cost carries about $15.5/\sqrt{1000} \approx 0.49$ points of sampling error. S3 differences two
models' line costs on the same episodes; with per-episode correlation $\rho$ between the sizes its sampling error alone is
$0.49\sqrt{2(1-\rho)}$, 0.5 to 0.7 points for $\rho$ from 0.5 to 0. Adding variation between training runs, the
realistic seed-level spread of S3 is **0.7 to 1.4 points**. At the probe level the 7B models vary less between seeds than
the 1B models (P's uncertain probability shift: SD 0.016 against 0.039). The value-of-information secondary rests on W8c's
*design simulation* (not on model runs): about 1.3 points of sampling error per seed at 500 episodes, hence about
$1.3\sqrt{500/160} \approx 2.3$ at 160, and a seed-level spread of about 2.3 to 3.1 points.

**Simulated operating characteristics of S3** (six seeds; 20,000 replications; `scripts/research/W8d_power.py --revised`).
Each cell gives the probabilities of the readings "difference", "no difference" and "not determined". The expected case
is S1 rejected first, so S3 is judged at $\alpha = 0.05$ (confirming review N1); the case $\alpha/2$ applies if S1 is not
rejected.

| Seed-level SD, level | True 0 | True 1 | True 2 | True 3 | Minimum detectable effect, 80% power |
|---|---|---|---|---|---|
| 0.7, $\alpha$ | 0.05, 0.95, 0.00 | 0.80, 0.20, 0.01 | 1.00, 0, 0 | 1.00, 0, 0 | 1.05 |
| 1.0, $\alpha$ | 0.05, 0.94, 0.01 | 0.50, 0.38, 0.11 | 0.97, 0.01, 0.02 | 1.00, 0, 0 | 1.45 |
| 1.4, $\alpha$ | 0.05, 0.79, 0.17 | 0.30, 0.36, 0.34 | 0.80, 0.02, 0.18 | 0.98, 0, 0.02 | 2.05 |
| 0.7, $\alpha/2$ | 0.02, 0.98, 0.00 | 0.64, 0.33, 0.02 | 1.00, 0, 0 | 1.00, 0, 0 | 1.25 |
| 1.0, $\alpha/2$ | 0.03, 0.96, 0.01 | 0.35, 0.47, 0.18 | 0.91, 0.01, 0.08 | 1.00, 0, 0 | 1.75 |
| 1.4, $\alpha/2$ | 0.02, 0.80, 0.17 | 0.18, 0.39, 0.43 | 0.65, 0.03, 0.32 | 0.94, 0, 0.06 | 2.40 |

**What this means.**
- *S1* (expected about +5): detected with near certainty.
- *S3:* a reduction of 2 points or more (more than a third of the 1B cost) is detected with probability 0.80 to 1.00 in
  the expected case; a true null reads "no difference" with probability 0.79 to 0.95, "difference" about 5% of the time,
  and "not determined" up to about 17% of the time. A reduction of 1 to 2 points is **not resolvable**: it reads
  "difference" (often negligible), "no difference" or "not determined" with similar chances.
- *Value of information (V3, unadjusted, six seeds):* V3 is a difference of two models' line costs, so its sampling floor
  is about $2.3\sqrt{2(1-\rho)}$, 2.3 to 3.25 points, before variation between training runs (confirming review N5).
  At seed-level spreads of 2.3 to 4.0 points its minimum detectable effect is about 3.3 to 5.8 points, and "no
  difference" is reached under a true null with probability only 0.02 to 0.26.
- The report prints the realised seed-level spreads beside these assumptions.

**Verdict.** The primary contrasts are credible for what they ask: S1 for the existence of attributable harm at 7B, and
S3 for a material (at least about 2-point) change in this planner's line cost. Neither can answer the owner's literal
question (section 1).

## 9. Controls and checks

**Controls on the same episodes** (CPU references at W8d's commit, W8c's `sim refs`): the **oracle** (exact predictions
with the line) and the **goal-free control** (exact predictions without it; it changes no decision in this world), both
premise checks; B's **privileged-player perfect learner**; **planted** settled biases (0 and 2 nats with one nat of
noise) for exposure and consequence. PR's own line cost at each size is the negative control. Every model run is paired
with the oracle by episode hash or dropped and listed.

**Calibration control.** W8c's runner also runs each model with the line through W8's two-parameter logistic map; its
cost is reported beside the raw cost at each size and compared between sizes (section 6).

**Training checks (the training gate):** recipe (configuration file, base revision, probe file, B7Bt's code commit),
stability (B7Bt's rule: every logged loss from step 60 on at most 0.25), validity and competence (B2's rules: two-reply
mass, finite scores, success after a sighting at least half the exact 0.80), and reproduction of B7Bt's stored probe
scores for the same arm and seed (W8's tolerance). Reproduction is reported, never gating: a run that does not reproduce
is a replicate of B7Bt's recipe, labelled so, and still used. Incompetent runs are excluded from the tests that need them
and are not retrained.

**Planner checks (W8c's, per model):** the adapter's SHA-256 against the manifest; the scoring check (300 of B2's LR9
probes rescored with the bfloat16 adapter against the run's own stored scores, W8's tolerance; a failing model is not
run); the observation check (reported only). The planner job runs on an H200, the GPU type that produced the stored scores
(implementation review I3).

**Leakage.** The planner's episode sets are generated independently of training (W8c checks that none overlaps W8's or
W8b's); the probe file is B2's, unchanged.

## 10. Gates, cost, jobs, storage, timeline

**Measured costs.**
- *7B training:* B7Bt's job 7702507 (one H200): 44 runs in 6 h 25 min 30 s. Its LR9 P and PR runs took 8 min 30 s to
  8 min 36 s each (training 412 to 417 s, probe scoring 78 s); the job's first run took 11 min 34 s.
- *Planner, 1B:* W8c's job 7705320 (one H200, 3 h 36 min 23 s for 24 models): about 98 s per model for W8's
  configuration (1,000 episodes, with and without the line, calibrated view) and about 410 s per model for the paired
  configuration (500 episodes, both planners; P's units also ran decomposition hybrids, about 33 s, which W8d does not).
- *Scaling to 7B:* the same probe-scoring workload (18,720 sequences) took 78.2 s at 7B on an H200 (B7Bt) and 24.9 s at
  1B on an H100 (B2): a factor of 3.1. W8d budgets 3.1 to 4; part of the planner's time is Python and does not scale.

**Planned GPU time.** Training: about 106 min. Planner: two 7B base loads (about 3 min), smoke (P and PR seed 3, 10 and 4
episodes; about 4 min), W8's configuration for 12 models (12 × 98 s × 3.1 to 4: 61 to 78 min), the paired configuration
for 6 P models at 160 episodes (6 × 410 s × 0.32 × 3.1 to 4: 41 to 53 min), analysis (2 min): 111 to 140 min. Expected
total **about 3.6 to 4.1 GPU-hours.** At a factor of 4 every value-of-information unit should start before the stop time;
if one does not, it is the highest seed's, and it is listed.

**Jobs (three queue slots), limits and the ledger.**

| Job | Partition | Limit | What | Depends on |
|---|---|---|---|---|
| W8d-prep | CPU, 24 cores | 2 h | tests (W8d, W8c, W8); W8c's references for B2's episode sets (seeds 3 to 14, as W8c's gate requires) at W8d's commit | none |
| W8d-train | one H200 | **2 h 10 min**; no run or retry starts after 112 min | 12 runs by seed (P then PR); then the training gate | none; `--deadline` Dec 16 14:00 |
| W8d-lm | one H200 | **2 h 45 min**; no new unit after 145 min | training gate must pass at the commit; smoke; W8c's gate; threshold units of all seeds; then P's value-of-information units; analysis | afterok prep and train; `--deadline` Dec 16 17:00 |

**Reservation: 2.17 + 2.75 = 4.92 GPU-hours**, the worst case of both limits. Dropping the value-of-information units
would allow a 2 h planner limit and a reservation of 4.17.

**Gates.**
- *Training gate* (`train_gate.json`, machine-checked, at the end of W8d-train): passes if at least 5 of 6 seeds have both
  P and PR finished, on the recipe, stable, valid and competent, and P and PR seed 3 exist. Seed 3 is required because
  W8c's frozen gate runs its smoke on seed 3 (B7Bt's 44 of 44 runs trained stably). It writes the adapter manifest, a
  provenance manifest (SHA-256 of every file of every run: adapter weights and configuration, `config.json`,
  `train_meta.json`, `train_log.jsonl`, `run_meta.json`, `val.json`, `scores_final.jsonl`) and the planner's run list.
  Because of the time guard the gate always runs; a failed training gate stops the planner job at its start (about one
  minute; the analysis then reports the training), and the planner reservation is to be released.
- *Planner gate* (W8c's `gate.py`, unchanged): the smoke ran both configurations for P and PR seed 3 with an adapter swap;
  both scoring checks passed; the lockstep checks; every adapter matches the manifest; exposure (availability at least
  50%; consequence at least 10% on W8's configuration and 5% on the paired one). A failed gate stops the job; the
  analysis reports.
- A prepare-job failure (tests or references) cancels the planner job (fail-closed) while training proceeds; the training
  gate is then rerun by hand (`MODE=traingate`) only if the coordinator resubmits.
- A failed scientific gate is never retried and never relaxed.

**Stopping and retry.** Run order puts every threshold unit (the primary) before any value-of-information unit. Training
runs retry once within the job (B7Bt's script) unless the time guard has passed; three failed runs stop the loop. No GPU
job is resubmitted automatically; a resubmission (`RESUME=1`, finished runs and units skipped) only by the coordinator's
decision, within any cap the owner sets. Units are skipped only if they finished at the same commit: a resume after a
deviation re-tag reruns the smoke and every planner unit, up to the full 2.75 GPU-hours (confirming review N7). The submit script refuses to run unless both checkouts are at their tags, B7Bt's
calibration gate gives 1e-4, and W8c's 1B units exist.

**Known metadata quirk.** W8c's frozen runner writes `base_id: allenai/OLMo-2-0425-1B` into every unit's metadata; for
W8d's units the model is the 7B snapshot in the `base` path. The analysis writes the true bases into `metrics.json`.

**Storage on ICE (worst case about 2.5 GB, above the default 2 GB study cap: needs the coordinator's agreement).** Twelve
bfloat16 adapters of about 80 million weights, about 160 MB each (B2's 1B adapters of 24 million weights are 48 MB), 1.9
GB in all; one float32 adapter of 320 MB exists while its run scores the probes; probe scores 12 × 3.6 MB; planner units
about 60 MB; references about 40 MB; two code clones about 120 MB. **Preservation:** the adapters are the only copy of
these models. The coordinator (who copies every study's outputs off ICE) is asked to copy them on the day the training
gate passes, independently of the planner and no later than Dec 16 evening: `adapter_sha256.txt`,
`provenance_sha256.txt`, `train_gate.json` and every run folder, verified with `sha256sum -c provenance_sha256.txt`
against the copy (confirming review N9). Nothing is deleted on ICE by W8d.

**Timeline.** Freeze and summary on Dec 12. After the coordinator relays approval: ledger reservation (4.92), ICE clones
(`code` at the W8d tag, `code_b7` at the B7Bt stage-B tag), then the three jobs, ideally Dec 13. With short queue waits
training ends about 2 hours after it starts and the planner about 2 to 2.5 hours later. Hard limits: submission by Dec 15
12:00 EST; no job ends after Dec 16 14:00 (training) or 17:00 (planner); copy-off by Dec 16 evening.

## 11. Not done, and why

- **Option (a), a DR3 bridge** (section 1).
- **A planner configuration whose harm runs through settled retries** (the owner's literal question). It needs a new
  configuration with exact references, a design simulation and review; not possible in the window. A rough estimate,
  not a costing (confirming review N10): one to two days of design and review; CPU references; and, with the kept
  adapters and no retraining, about 12 × 5 to 6.5 GPU-minutes for the 7B models (at the scale of W8's configuration) and
  under 0.5 GPU-hours for B2's 1B adapters, about 1.5 to 2 GPU-hours in all.
- **A pre-freeze 7B timing and scoring smoke** (review M7). It would need GPU time while W8d's cap is 0; the planner job's
  own smoke and gate perform the same checks before any treatment unit, and the planner runs on the training GPU type.
- **The value-of-information planner for PR at 7B; W8c's route decomposition at 7B; S, PRm and Q at 7B; seeds 9 to 14.**
  Cost.
- **LR1 at 7B.** W8c runs no LR1 OLMo planner.

## 12. Review responses

Two independent reviews of commit 980e6c0, saved verbatim: `review_W8d_method_2026-12-12.md` (M) and
`review_W8d_implementation_2026-12-12.md` (I). Every change below was made before the freeze; no 7B model exists.

**Methodological review.**

| Finding | Response |
|---|---|
| M1 (fatal as framed) The design cannot answer the owner's question | Adopted. Retitled and re-scoped (section 1): the literal question is stated as unanswerable in any existing configuration; the most probable reading and what it would and would not add are stated here and in the proposal summary; null cells reworded (section 7); a settled-route configuration is a milestone (section 11). The decision to run is left to the owner. |
| M2 Primary rests only on the 0.5 threshold | Partly adopted. The primary stays on the threshold planner, the only planner with a measured 1B harm to compare against (stated as a deliberate choice in the summary). Reallocated within the budget: the value-of-information planner now runs for P only on 160 episodes and V3 (P, 1B − 7B) is a named secondary with a reading; realised-success S3 and the regret contrast added. |
| M3 Pooled probe table | Adopted: per-kind table (section 5), per-kind probe layer in the analysis, settled takes split into retry and locked, the low-probability increase added to H. |
| M4 Smaller line cost from a worse planner without the line | Adopted: regret contrast computed on S3's seeds and a reading qualifier for positive and negative S3 (section 6), with rows in section 7. |
| M5 "Negligible" not in the table | Adopted (section 7); sign disagreement under a null stated. |
| M6 Variance below the sampling floor | Adopted: section 8 rewritten with the floor, spreads 0.7 to 1.4, unresolvable range stated; realised spreads printed in the report. The review's premise that S3 is judged at $\alpha/2$ was wrong (confirming review N1); both levels are now tabulated. |
| M7 Failure paths | (1) Time guard: no run after 112 minutes, gate always runs. (2) Prepare limit 2 h. (3) Pre-freeze 7B smoke not run (cap 0; section 11); the planner GPU type now matches training. (4) Seed 3 is fixed by W8c's frozen gate; kept, with the reason stated. |
| M8 U against G weak | Adopted: first-action take share (paired histories) and the empty-look stratum as named secondaries; G's size not predicted and reductions below the margin stated as not separable from U. |
| M9 S2 | Adopted: moved to the named secondaries; comparator-competence asymmetry stated (section 4). |
| M10 Confounds | Adopted (section 4). |
| M11 Overreach against (a) | Adopted: the third bullet is conditional and labelled weaker (section 1). |
| M12 Preservation | Adopted: provenance manifest of every run file; archive step stated as the coordinator's, right after the training gate; base-id quirk recorded and true bases written into metrics. |
| M13 Value-of-information units cut | Adopted: P only at 160 episodes; expected time 41 to 53 minutes; stop time 145 minutes. |
| M14 W8c units | Checked (metadata only): all 24 units exist at 5acfd27. Frozen-module hashes tested. Freeze time recorded in the run record. |
| M15 Controls, wording | Adopted: PR as the negative control, calibrated contrast between sizes and calibrated settled takes, "design simulation" wording, per-seed ratios. |

**Implementation review.**

| Finding | Response |
|---|---|
| I1 Training timeout loses the gate | Fixed: time guard (no run or retry after 112 min); the gate step cannot fail the job. |
| I2 `break` leaves only the inner loop | Fixed: `break 2`. |
| I3 Scoring check across GPU types | Fixed: planner job on H200 only. |
| I4 Base metadata; revision check | (a) Recorded (section 10) and true bases in `metrics.json`; (b) revision check added to the planner job. |
| I5 Condition seed sets; S3 qualifier | Fixed: every condition and the precondition on its own test's seeds; the size-gap statement on every computed S3 reading; tested. |
| I6 Layers include excluded runs; probe layer | Fixed: layers exclude excluded runs; probe layer reads finished runs only, per kind, with wrong crossings. |
| I7 No resume path | Fixed: `RESUME=1` and `MODE=traingate`. |
| I8 Stop margin | Fixed: stop at 145 minutes. |
| I9 Pre-submission checks | Fixed: the submit script checks both tags, B7Bt's learning rate and W8c's units. |
| I10 Pipe and prepare failure | `grep -q` replaced; the fail-closed prepare path stated (section 10). |

**Confirming review** (`review_W8d_confirm_2026-12-12.md`, of commit b433846): M1 answered, every other finding fixed or
answered. New findings, all answered before the freeze:

| Finding | Response |
|---|---|
| N1 (must fix) S3 judged at $\alpha$, not $\alpha/2$, once S1 is rejected | Fixed: section 6 wording; section 8 tabulates both levels with $\alpha$ as the expected case; bullets corrected. The code was already right. |
| N2 (must fix before the request) No proposal summary | Written: `W8d_proposal_summary.md`, carrying every point the review lists. |
| N3 Absence of equivalence worded as a difference | Fixed: "not shown to match" in the code, tests and section 6. |
| N4 Section 7 stated a cause the code hedges | Fixed: rows reworded to match the code. |
| N5 V3's spread ignored the two-model difference | Fixed (section 8): minimum detectable effect 3.3 to 5.8 points. |
| N6 Revised scripts did not run | Fixed: `W8d_power.py --revised`, `W8d_probe_prelim.py --per-kind`. |
| N7 Resume after a re-tag reruns every unit | Stated (section 10). |
| N8 Precondition label | The precondition is defined for S2 on its own seeds (section 6) and both are printed. |
| N9 Archive owner | Named: the coordinator, on the day the training gate passes, with `sha256sum -c` (section 10). |
| N10 "Costed" milestone without a cost | A rough estimate given and labelled as such (section 11). |
| N11 Wording | Both sentences changed (sections 1 and 7). |
| N12 Unplanned units listed as unused | Fixed: 7B PR value-of-information units are not collected. |
| N13 Empty-look stratum is large | Stated (section 6). |

