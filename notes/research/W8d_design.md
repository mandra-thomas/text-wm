# W8d: does the 7B models' smaller probability-level distortion reduce planning harm? A targeted 7B planning replication

**Status: post hoc, conditional on the owner's approval.** Designed on 2026-12-12 after the results of W8, W8b, B2, B7Bt,
DR, DR2 and FAM were read. W8c's 1B planner job (7705320) had finished when this design was written, but **no W8c planner
outcome was read** by the author: only per-unit run times (the `sec` fields of `run_meta.json`) and `sacct` were used, for
costing. The primary family (section 6) is confirmatory for a new question on new data: no 7B model has ever driven a
planner, and the 7B adapters do not yet exist. The probe scores of B7Bt's 7B models are known (and were used, section 5,
to write the predictions), so W8d is not blind to how distorted 7B predictions are on probes; it is blind to what that
distortion does to planning. Changes after the freeze tag go to `W8d_deviations.md`, dated, before the affected results
are read.

**Code.** `wf/research/w8d/` (`train_gate.py`, `analysis.py`), `tests/research/test_w8d.py`, `pace/research/W8d_*`.
W8d branches from `research/W8c` (781b1c4, whose `wf/` and `tests/` are identical to the freeze tag
`research-W8c-design-frozen-2026-12-12-r1`, 5acfd27). W8c's planner, runner, references, gate and analysis functions
(`wf/research/w8c/`), W8's modules, and B's and B2's house modules are imported and never modified. Training uses B2's
runner from a separate clean checkout at `research-B7Bt-main-frozen-2026-12-12` (b270e21). `scripts/research/B2_analysis.py`
is copied unchanged from that tag (SHA-256 `32bb4d4c…`, checked by a test) for B2's competence rule.

**Ledger.** W8d's cap is 0 until the coordinator relays approval; the request is 4.92 GPU-hours of the 5 the owner
reserved for a planning extension (section 10). Nothing has been submitted.

## 1. Question, and which option

The owner asked (Addendum 5, section 5) for one conditional planning extension, either (a) a bridge from the new
pretrained coupling experiment DR3 to planning, or (b) a targeted 7B planning replication, but not both unless the budget
supports credible versions of both. **W8d is option (b).** Option (a) is not feasible:

- *No DR3 models can exist in time, and none may exist at all.* At 16:17 EST on Dec 12 no DR3 branch existed locally or
  on origin. Both earlier attempts to train pretrained coupling arms (DR's OLMo arm, DR2) stopped at their competence
  gates, DR2 with one competent start erased by continuation. DR3's main run could end late on Dec 14 or Dec 15; a bridge
  frozen before DR3's arms, seeds and adapters exist would have to be frozen against an unknown model list.
- *Even with DR3 models, the expected planning effects are below what the seeds could detect.* W8c's frozen design
  simulation (W8c_design.md, Tables C and D) puts the threshold planner's cost of every coupling arm in LR1 at 0.0 points
  at every learned fraction (no LR1 prediction crosses 0.5), and the value-of-information planner's cost at 0.2 to 0.3
  points for a learner of the informed arm at half to 0.7 of the exact excess (4.5 points only at the full coupling). At
  W8c's measured per-seed sampling error (about 1.3 points at 500 episodes) and a handful of seeds per arm, a 0.3-point
  effect is far below the minimum detectable effect (about 2 points with six seeds, section 8).
- *Cost.* A Qwen3-1.7B adapter in W8c's paired configuration would take about 9 to 11 GPU-minutes (W8c's measured 7.5
  minutes per 1B OLMo model on an H200, scaled by size); five arms of six seeds would need 4.5 to 5.5 GPU-hours, the whole
  reserve with no margin.

**The question W8d asks.** B7Bt found that OLMo 2 7B, trained like B2's 1B models, keeps B2's task-line effect on failed
retries in log-odds (+2.30 nats, P − PR) but places a failed retry so far toward failure that the effect moves the
predicted probability far less: decisions on retry probes change in 3 to 6% at 7B against 29 to 37% at 1B. Does this
smaller probability-level distortion translate into smaller planning harm? Concretely: in W8's planner and world, is the
privileged-data models' *line cost* (what asking them with the task line instead of without it costs the planner) smaller
at 7B than at 1B for the same training seeds and the same episodes, and is it still attributable to the information in
P's training data (P against PR)?

## 2. Relation to existing evidence

| Branch, note | What it found | What W8d uses or adds |
|---|---|---|
| `research/W8-planner`, `W8_results.md` | Threshold planner, B's three 1B seeds: P's line cost +5.6 points (T3). The route was committing too soon on uncertain boxes; P made only 0.01 to 0.04 settled-failing takes per episode with or without the line. Recalibrating P's scores removed most of the cost. | W8's planner and configuration, through W8c's frozen runner. |
| `W8b_results.md` | P's line cost replicated (+5.5; seeds +5.5, +5.7, +5.2); P − S +5.3 (seeds +5.7, +5.4, +4.9), attributable. P − PR +5.1 descriptive (+2.3 to +8.0; PR seed 0 not competent). | Seed-level variance for the power analysis (section 8). |
| `research/W8c` (781b1c4) | Running at design time under its frozen protocol; not modified and its outcomes not read. Its O1 runs the threshold planner with B2's 1B P and PR adapters, seeds 3 to 14, on episode sets `4027 + seed` (W8's configuration, 1,000 episodes) and `6027 + seed` (paired configuration, 500). | The planner, runner, references, gate and analysis functions; its 1B units for seeds 3 to 8 are the 1B side of the scale contrasts (section 6), paired by episode hash. |
| `research/B2-replication` | 1B, seeds 3 to 14; PR seed 8 fails B2's dynamics check at LR9. | The 1B adapters behind W8c's 1B units; the competence rule. |
| `research/B7Bt` (aef930c) | 7B at learning rate 1e-4 (chosen by its calibration gate): P − PR on retries +2.30 nats, every run stable and competent, every P run flagged by B's rule; probability shift on retries a quarter of 1B's; dissociated retry items 4% against 24%. **No adapters kept.** | The frozen recipe, retrained for LR9 P and PR, seeds 3 to 8 (the seeds B7Bt used, whose training data equal B2's 1B seeds 3 to 8), with adapters kept; B7Bt's stored scores as a reproduction check. |
| `research/W8LM` | Qwen3-8B off the shelf with stated rules: line cost +0.1 (no difference). | Not repeated: it cannot answer P − PR. |

**Boundaries.** W8c is read only (its unit files, after W8d's freeze, by W8d's analysis). DR3, XA (the existing-score
analysis) and ES are not touched. B7Bt's folders are read only.

## 3. World, planner and episodes (unchanged from W8 and W8c)

**World.** B's house in generator LR9: six boxes, a key and a coin; each box locked with probability 0.2; the object the
task names is present with probability 0.9, the other with 0.5. A *look* reports the objects in a box, missing each with
probability 0.3; a *take* works only if the object is there and the box is unlocked; a *check* reports whether the box is
locked. In this world the task line has no legitimate decision value for a planner that maximises success (W8c
section 3): exact predictions with and without the line give identical decisions.

**Episodes.** A task, a house and a forced *prefix* of three random goal-relevant actions, with all randomness fixed
before the planner acts, so every predictor on one episode set is paired episode by episode. The episode sets are W8c's:
training seed $k$ uses set $4027 + k$ (W8's configuration, 1,000 episodes) and $6027 + k$ (paired configuration). Episode
$i$ of a set depends only on the set's seed and $i$, so W8d's 100 value-of-information episodes are exactly the first 100
of W8c's 500 (tested).

**The threshold planner on W8's configuration (primary).** Three forced steps, then three planner steps with at most two
takes. At each step it asks the model how likely a take of the goal from each box is to succeed, takes from the best box
if that is at least 0.5 or if it is running out of steps, and otherwise looks into the lowest-numbered box not yet looked
into.

**The value-of-information planner on the paired configuration (exploratory here).** Three forced steps, then two planner
steps with one take; it chooses among looks, checks and takes by full lookahead on the model's predicted outcome
distributions (W8c section 3). The threshold planner is also run on the same episodes and cached scores.

**Queries.** The language model is asked with B's prompt (task line, history, "> action") and scored on every possible
reply (W8c's `lm.py`). *With the line* means the episode's task line ("find the key" or "find the coin"); *without* means
the neutral line "explore the house".

## 4. Models

**OLMo 2 7B, the 12 new adapters.** Arms P (episodes of a player who sees the hidden layout) and PR (P's exact action
sequences replayed on freshly drawn layouts, so the actions carry no information about the layout), generator LR9,
training seeds 3 to 8. Recipe: B7Bt's stage B, unchanged (B2's runner at `research-B7Bt-main-frozen-2026-12-12`; base
`allenai/OLMo-2-1124-7B` at revision 7df9a825; LoRA rank 32 on every attention and MLP projection; learning rate 1e-4,
read from B7Bt's calibration gate and checked; 20,000 training episodes, two epochs, batch 64, maximum length 512; no
midpoint scoring). The only change is `--keep-adapter`, which keeps a bfloat16 copy of the final adapter after the
run's probe scoring (B2 used the same flag). Each run also scores B2's LR9 probe file, as B7Bt's runs did.

**OLMo 2 1B (W8c's units).** B2's LR9 adapters P and PR, seeds 3 to 8, run by W8c. W8d reads W8c's finished unit files
for these seeds; it runs no 1B model.

**Why these and no others.** P and PR are the matched-action contrast that W8c's O1 asks at 1B; S, PRm and Q are not
retrained (S's contrast with P mixes information and actions; PRm and Q add cost without bearing on the scale question).
Seeds 3 to 8 are the seeds B7Bt trained at 7B and the first six of B2's 1B seeds, so each 7B model has a 1B model trained
on the same data in the same order. No model is selected on its scores; the list is fixed above.

## 5. Competing explanations and predictions

Write $c_m$ for a model's line cost (section 6). At 1B, W8 traced P's line cost to committing too soon on boxes whose
outcome is uncertain, not to retrying known failures. What B7Bt reduced at 7B is the probability-level distortion on
*settled* failures. On *uncertain* probes, the stored probe scores (computed on 2026-12-12 from B7Bt's and B2's stored
scores, seeds 3 to 8, LR9 `int` probes, by `scripts/research/W8d_probe_prelim.py`; descriptive, known before this design)
show no reduction:

| Quantity (P models, mean over seeds 3 to 8) | 1B (B2) | 7B (B7Bt) |
|---|---|---|
| Uncertain probes: p(success) with the task line minus with the neutral line | 0.295 | 0.306 |
| Uncertain probes: share predicted at least 0.5 with the line whose exact value is below 0.5 | 0.325 | 0.341 |
| Uncertain probes: share whose decision at 0.5 differs between the two lines | 0.360 | 0.366 |
| Settled probes: probability shift | 0.227 | 0.094 |
| Settled probes: share whose decision differs | 0.223 | 0.081 |

PR's uncertain shift is 0.048 (1B) and 0.032 (7B), with almost no decision changes. The probes are random-tester
histories, which lie off the planner's own path, so they need not predict what happens at the planner's histories.

| Explanation | S1: 7B, P − PR | S3: P, 1B − 7B | S2: (P − PR), 1B − 7B | First-decision mediator (open goal takes, wrong crossings with the line), 7B against 1B |
|---|---|---|---|---|
| **U. Uncertain-take optimism carries the harm, and it is not reduced at 7B** (the probe table) | positive, about +5 | about 0 | about 0 | about equal |
| **G. Stronger evidence use protects the planner at 7B.** The 7B models read evidence far more strongly (retry registration 4.1 against 1.4 nats); at the planner's own histories, after looks that found nothing, this could cancel the optimism even where the probes show none | positive, smaller | positive | positive | smaller at 7B |
| **Sd. The harm follows the settled-outcome distortion that 7B reduces** | positive | positive but small: at 1B the settled route carries at most about 1 to 2 points in this configuration (P makes 0.01 to 0.04 settled-failing takes per episode, W8) | small positive | settled-take predictions lower at 7B; open ones equal |
| **H. Larger harm at 7B** (its uncertain-take predictions sit higher above 0.5: 0.595 against 0.567 with the line) | positive, larger | negative | negative | larger at 7B |
| **N. No harm at 7B attributable to information** (PR pays as much as P at 7B) | about 0 | depends on PR | positive | — |

**What W8d can and cannot separate.** U and G make opposite predictions for S3 and the mediator, and the margin (2
points) is well below the 1B line cost (about 5.5). U and Sd are **not** separable in this configuration: both predict S3
within the margin, because the settled route was small at 1B already. So W8d tests whether the 7B models' improvement
reduces this planner's harm at all, and whether the probe-level picture (no reduction on uncertain outcomes) carries over
to the planner's own histories. It cannot show that a reduction of settled-outcome distortion would reduce harm in a
planner whose harm runs through settled retries; no existing configuration has such a route at 1B (section 11).

**Predictions, written before any 7B model exists.**

| Test | Prediction | Basis |
|---|---|---|
| S1 | positive, about +5 points; attributable | U and the probe table; W8b's P − PR +5.1 at 1B (descriptive) |
| S3 | no difference (within ±2 points) | U and Sd; the probe table |
| S2 | no difference, or not determined (five seeds, see section 8) | as S3 |
| Mediator (open wrong crossings at the first decision, P, with the line) | about equal at the two sizes | the probe table |
| Settled-failing takes per episode with the line, P | low at both sizes (at most about 0.04) | W8 |
| Value-of-information planner (exploratory) | no prediction of direction; precision too low for a reading below about 4 points | — |

## 6. Estimands, primary family and statistics

For model $m$ (a size, an arm and a training seed), a planner and configuration, and episode $i$ of that seed's set, let
$x_i^{\text{with}}$ and $x_i^{\text{without}}$ be the expected success (the summed exact success probability of the takes
made) with and without the task line, and $x_i^{\text{oracle}}$ that of the same planner with exact predictions. The
**line cost** and the **cost against the oracle** (a regret relative to the exact planner) are, in points,

$$c_m = \frac{100}{N}\sum_{i=1}^{N}\bigl(x_i^{\text{without}} - x_i^{\text{with}}\bigr), \qquad r_m^{\text{with}} = \frac{100}{N}\sum_{i=1}^{N}\bigl(x_i^{\text{oracle}} - x_i^{\text{with}}\bigr).$$

**The unit of replication is the training seed.** For seed $s$ the three primary seed-level values are

$$d^{S1}_s = c_{7B,P,s} - c_{7B,PR,s}, \qquad d^{S2}_s = \bigl(c_{1B,P,s} - c_{1B,PR,s}\bigr) - \bigl(c_{7B,P,s} - c_{7B,PR,s}\bigr), \qquad d^{S3}_s = c_{1B,P,s} - c_{7B,P,s},$$

all on the threshold planner in W8's configuration, 1,000 episodes per seed, identical episodes at both sizes. Each test
is a two-sided one-sample $t$ test of the mean of $d_s$ over $n$ seeds, $t = \bar d / (s_d/\sqrt{n})$.

| Test | Seeds | Minimum seeds | Margin |
|---|---|---|---|
| S1 | 3 to 8, without any seed in which a 7B P or PR run fails the training gate's competence (6) | 5 | 2 points |
| S2 | 3 to 8 without seed 8 (B2's 1B PR seed 8 fails B2's dynamics check, as in W8c), and without 7B-incompetent seeds (5) | 4 | 2 points |
| S3 | 3 to 8, without seeds whose 7B P run is incompetent (6) | 5 | 2 points |

**Holm over the three tests.** Readings (W8c's rules, unchanged):
- *Difference (positive or negative):* Holm-adjusted $p \le 0.05$; *negligible* in addition if the unadjusted 90% interval
  lies within ±2 points.
- *No difference:* not a difference, and the unadjusted 90% interval lies within ±2 points.
- *Not determined:* anything else. Absence of significance is never read as no difference.
- *Not computed:* fewer than the minimum seeds (counts as $p = 1$ in Holm).
- If the seeds disagree in sign, the reading says so first.
- *Conditions (qualify the wording, never the reading):* S1 is *attributable* only if P − PR without the line (their costs
  against the oracle) has a 90% interval within ±2 points (W8b's rule). S2 is attributable only if that holds at both
  sizes. S3 is qualified "the two sizes' planners also differ without the line" unless P's cost without the line at 1B
  minus 7B has a 90% interval within ±2 points.
- *Precondition of S2 and S3:* the 1B P models' own line cost must replicate on these seeds (95% interval above 0);
  otherwise S2 and S3 read "not interpretable", with the computed reading beside it.
- *Robustness:* every primary test reports an exact sign-flip permutation p-value (reported, not used in the reading).

**Secondary, pre-specified, unadjusted (descriptive readings with the same margin):**
- each size's and arm's own line cost per planner and configuration; its costs against the oracle with and without the
  line (regret); the realised line cost (actual task success);
- the calibration control: P's cost with the line, raw minus after W8's two-parameter logistic map fitted on the run's
  stored probe scores, at each size;
- *action selection:* the share of episodes whose actions change with the line, how the run with the line first departs
  from the run without it (an earlier take, a later take, another box), the share of episodes whose first planner action
  is a take, looks per episode, and settled-failing takes per episode with and without the line; the settled route, P's
  settled-failing takes per episode with the line, 1B minus 7B;
- *mediators* at the planner's first decision (W8c's first-decision diagnostics, threshold planner, W8's configuration):
  on open goal takes, the mean predicted minus exact probability and the share of wrong crossings (predicted at least
  0.5, exact below 0.5); on settled-failing goal takes, the mean predicted probability and the share at least 0.5; open
  log-odds error and its spread (W8c's layer 2); each per size and arm, and P at 1B minus 7B;
- the ratio of P's mean line cost at 7B to 1B (descriptive only);
- the probe layer: the table of section 5 recomputed from the retrained runs' own scores.

**Exploratory (value-of-information planner, 100 episodes per model):** 7B P − PR; 7B P under the threshold planner minus
the value-of-information planner on the paired configuration; P at 1B minus 7B and (P − PR) at 1B minus 7B, on the same
100 episodes (W8c's first 100); 7B P − PR under the threshold planner on the paired configuration. Unadjusted readings,
labelled exploratory. Their precision is low (section 8); W8c's route decomposition is not run at 7B.

## 7. Outcome to interpretation

**S1 (7B, P − PR).**

| Result | Meaning |
|---|---|
| Positive, attributable | At 7B the task line still costs this planner more with P's models than with models trained on P's own actions replayed on other houses: the harm follows the information P's choices carried (and the outcome frequencies those choices produce), not the actions. |
| Positive, not attributable | P's 7B models pay more with the line, but P and PR also differ without it. |
| Positive, negligible | A difference smaller than the margin. |
| No difference | At 7B, P's line cost is matched by PR's within ±2 points. |
| Negative | PR pays more than P at 7B; reported as found. |
| Not determined, not computed | The seeds could not tell, or too few finished; the interval is given. |

**S3 and S2 jointly (scale contrasts; read only if the 1B precondition holds).**

| S3 \ S2 | S2 positive | S2 no difference | S2 not determined |
|---|---|---|---|
| **S3 positive** | The 7B models' improvement reduces the planning harm, and the reduction is in the information-attributable part (G, or Sd if small). The mediator says whether the planner's own first-decision predictions improved. | P's harm falls at 7B but so does PR's: the reduction is not specific to the information-attributable part. | P's harm falls; the attributable part could not be resolved with five seeds. |
| **S3 no difference** | Inconsistent unless PR's line cost rises at 7B; reported as found. | The smaller probability-level distortion at 7B does not translate into smaller harm for this planner (U, or Sd with a small settled route): the harm runs through uncertain-take optimism, which is not reduced at 7B. | As the cell to the left for P; the attributable part is not resolved. |
| **S3 negative** | reported as found | P's harm is larger at 7B (H). | P's harm is larger at 7B; attributable part not resolved. |
| **S3 not determined** | reported as found; S3 is the primary answer to the owner's question | The scale question is not determined at six seeds; the interval is given. | Not determined. |

"Reduced probability-level distortion" refers to B7Bt's finding on settled probes. A null S3 therefore does not say that
reducing settled-outcome distortion never matters for planning; it says it does not matter for this planner, whose harm
at 1B runs through uncertain outcomes (section 5). If S3 is positive and the mediator shows fewer wrong crossings at 7B
at the planner's first decision, the difference lies at the planner's own histories, which the off-path probes miss.

**What W8d cannot show.** Anything about other worlds, planners or configurations; scale in general (one family, two
sizes, one recipe per size, two learning rates); natural exposure (the prefix engineers it); a test of the settled route
in a planner that depends on it; a mechanism. P − PR is a contrast of information *and* of outcome frequencies; it is
matched on actions only. The 1B and 7B models were trained at different learning rates (1e-3 and 1e-4, each chosen for
its size), so S2 and S3 compare *recipes at two sizes*, not size alone.

## 8. Precision

**Variance sources (measured).** Seed-to-seed standard deviation of seed-level planner contrasts on W8's configuration
with 1,000 episodes, B's 1B seeds (W8b): P's own line cost 0.25 points (+5.5, +5.7, +5.2); P − S 0.40 (+5.7, +5.4,
+4.9); P − PR about 1.15 (from its 95% interval +2.3 to +8.0 over three seeds, one PR seed not competent); W8 T3 seeds
+5.2, +6.4, +5.2 (SD 0.69). No 7B planner variance exists. At the probe level the 7B models vary less across seeds than
the 1B models (P's uncertain probability shift: SD 0.016 at 7B against 0.039 at 1B), so 7B planner variance is not
expected to exceed 1B's. The scale contrasts difference two independent trainings per seed; if their errors are
independent, the seed-level standard deviation is about $\sqrt{2}$ times one size's: about 0.4 to 1.0 points for S3 and
1.6 for S2.

**Simulated operating characteristics** (20,000 replications of a one-sample $t$ test; "strictest" is Holm's first step,
$\alpha = 0.05/3$; "last" is $\alpha = 0.05$; "no diff." is the probability of the "no difference" reading; script
`scripts/research/W8d_power.py`):

| Seeds, seed-level SD | True 0: no diff. | True 1: difference (strictest / last); no diff. | True 2 | True 3 | True 5 | Minimum detectable effect, 80% power (strictest / last) |
|---|---|---|---|---|---|---|
| 6, 0.5 | 0.95 | 0.85 / 0.97; 0.03 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.95 / 0.75 |
| 6, 1.0 | 0.94 | 0.27 / 0.51; 0.37 | 0.85 / 0.97 | 1.00 / 1.00 | 1.00 / 1.00 | 1.90 / 1.45 |
| 6, 1.6 | 0.66 | 0.11 / 0.24; 0.32 | 0.42 / 0.69 | 0.80 / 0.95 | 1.00 / 1.00 | 3.05 / 2.35 |
| 6, 2.5 | 0.20 | 0.05 / 0.13; 0.13 | 0.17 / 0.35 | 0.40 / 0.65 | 0.85 / 0.97 | 4.70 / 3.65 |
| 5, 1.0 | 0.90 | 0.19 / 0.40; 0.37 | 0.68 / 0.91 | 0.95 / 1.00 | 1.00 / 1.00 | 2.30 / 1.70 |
| 5, 1.6 | 0.50 | 0.08 / 0.19; 0.27 | 0.31 / 0.57 | 0.62 / 0.87 | 0.97 / 1.00 | 3.70 / 2.70 |
| 5, 2.5 | 0.14 | 0.04 / 0.10; 0.09 | 0.12 / 0.28 | 0.28 / 0.53 | 0.68 / 0.91 | 5.70 / 4.20 |

**What this means.**
- *S1* (expected about +5 points): detected with near certainty at any plausible spread.
- *S3* (6 seeds, expected SD 0.4 to 1.0): a reduction of 2 points or more (more than a third of the 1B cost) is detected
  with probability 0.85 to 1.00 at Holm's strictest step, and a true null reads "no difference" with probability about
  0.94. A reduction of 1 point is not reliably detected. If the spread is 1.6 points or more, "no difference" becomes
  unlikely and S3 will often read "not determined".
- *S2* (5 seeds, expected SD about 1.6): detects only reductions of about 3 points or more; "no difference" is reached
  with probability about 0.5 under a true null. S2 is the weakest test and its likely reading under U is "not
  determined" or "no difference".
- *Value of information (exploratory).* W8c's design simulation gives about 1.3 points of sampling error per seed-level
  line-cost difference at 500 episodes; at 100 episodes that is about $1.3\sqrt{5} \approx 2.9$ points, so with six
  seeds and some between-seed spread the seed-level SD is about 3 points and the minimum detectable effect is about 4.5
  points (unadjusted). It can show a large effect; it cannot show no difference or a moderate scale change.

**Verdict.** The primary contrast that answers the owner's question (S3) is credible at six seeds if the seed-level spread
is near the 1B values (at most about 1 point), and degrades to "not determined" rather than to a false reading if it is
larger. The design is recommended to run (section 10), with S2 and the value-of-information results labelled as
precision-limited in advance.

## 9. Controls and checks

**Controls on the same episodes** (CPU references at W8d's commit, W8c's `sim refs`): the **oracle** (exact predictions
with the line), the **goal-free control** (exact predictions without it; it changes no decision in this world, a premise
check), B's **privileged-player perfect learner**, and **planted** settled biases (0 and 2 nats with one nat of noise) for
the exposure and consequence measures. Every model run is paired with the oracle by episode hash or dropped and listed.

**Calibration control.** W8c's runner also runs P and PR with the line through W8's two-parameter logistic map fitted on
the run's own stored probe scores (the calibrated view); its cost is reported beside the raw cost (section 6).

**Training checks (the training gate, section 10):** recipe (configuration file, base revision, probe file, B7Bt's code
commit), stability (B7Bt's rule), validity and competence (B2's rules: two-reply mass, finite scores, success after a
sighting at least half the exact 0.80), and reproduction of B7Bt's stored probe scores for the same arm and seed (W8's
tolerance: median absolute difference at most 0.25 nats, 95th percentile at most 1.00, mean within ±0.15, correlation at
least 0.99). Reproduction is reported, never gating: a run that does not reproduce is a replicate of B7Bt's recipe, so
labelled, and still used. Incompetent runs are excluded from the tests that need them (section 6); they are not
retrained.

**Planner checks (W8c's, per model):** the adapter's SHA-256 against the manifest written by the training gate; the
scoring check (300 of B2's LR9 probes rescored with the bfloat16 adapter against the run's own stored scores, W8's
tolerance; a model failing it is not run); the observation check (looks and checks against the exact distributions,
reported only).

**Leakage.** The 7B models are trained on B2's training generator with seeds 3 to 8; the planner's episodes are W8c's
sets 4027 + seed and 6027 + seed, generated independently of training (W8c's test checks that no episode set overlaps
W8's or W8b's). The probe file is B2's, unchanged.

## 10. Gates, cost, jobs, storage, timeline

**Measured costs.**
- *7B training:* B7Bt's job 7702507 (one H200) ran 44 runs in 6 h 25 min 30 s. Its LR9 P and PR runs each took 8 min
  30 s to 8 min 36 s from start to end (run_meta), of which training 412 to 417 s and the probe scoring 78 s; the job's
  first run took 11 min 34 s.
- *Planner, 1B:* W8c's job 7705320 (one H200, 3 h 36 min 23 s for 24 models): about 98 s per model for W8's
  configuration (1,000 episodes, with and without the line and the calibrated view) and about 410 to 450 s per model for
  the paired configuration (500 episodes, both planners).
- *Scaling to 7B:* the same probe-scoring workload (18,720 sequences) took 78.2 s at 7B on an H200 (B7Bt) and 24.9 s at
  1B on an H100 (B2): a factor of 3.1. Allowing for the H100/H200 difference, W8d budgets a factor of 4.

**Planned GPU time.** Training: 12 runs × 8.6 min plus 3 min, about 106 min. Planner: two loads of the 7B base (about 3
min), smoke (P and PR seed 3, 10 and 4 episodes; about 4 min), W8's configuration for 12 models (12 × 98 s × 4 ≈ 78
min), the paired configuration at 100 episodes for 12 models (12 × 430 s × 0.2 × 4 ≈ 69 min), analysis (2 min): about
154 min at a factor of 4, about 125 min at 3.1. Expected total: **about 3.8 to 4.3 GPU-hours.**

**Jobs (three queue slots), time limits and the ledger.**

| Job | Partition | Limit | What | Depends on |
|---|---|---|---|---|
| W8d-prep | CPU, 24 cores | 1 h | tests (W8d, W8c, W8); W8c's references for B2's episode sets at W8d's commit | none |
| W8d-train | one H200 (B7Bt's constraint: B's 7B runs ran out of memory on an H100 at batch 64) | **2 h 10 min** | 12 runs by seed (P then PR); the training gate | none; `--deadline` Dec 16 14:00 |
| W8d-lm | one H100 or H200 | **2 h 45 min**; no new unit after 150 min | training gate must pass at the commit; smoke; W8c's gate; threshold units of all seeds; then value-of-information units; analysis | afterok prep and train; `--deadline` Dec 16 17:00 |

**Reservation: 2.17 + 2.75 = 4.92 GPU-hours** of the 5 reserved, the worst case of both time limits. If the value-of-
information units were dropped, the planner limit could be 1 h 45 min and the reservation 3.92.

**Gates.**
- *Training gate* (`train_gate.json`, machine-checked, at the end of W8d-train): passes if at least 5 of the 6 seeds have
  both P and PR finished, on the recipe, stable, valid and competent, and P and PR seed 3 exist (the smoke models). It
  writes the adapter manifest and the planner's run list (every finished run on the recipe). A failed training gate
  stops the planner job at its start (about 1 minute; the analysis then reports the training only), and the planner
  reservation is to be released.
- *Planner gate* (W8c's `gate.py`, unchanged, at the start of W8d-lm): the smoke ran both configurations for P and PR seed
  3 with an adapter swap; both scoring checks passed; the planner's lockstep loop equals one-episode-at-a-time runs and
  W8's loop; every adapter matches the manifest; exposure (availability at least 50%; consequence at least 10% on W8's
  configuration and 5% on the paired one). A failed gate stops the job; the analysis reports.
- A failed scientific gate is never retried and never relaxed.

**Stopping and retry.** Run order puts every threshold unit (the primary) before any value-of-information unit, so a time
limit costs exploratory units first; a unit not started is marked and listed. Training runs retry once within the job
(B7Bt's script), and three failed runs stop the training loop (the gate then decides). No GPU job is resubmitted
automatically: a resubmission would exceed the cap. An infrastructure failure may be resumed (finished runs and units are
skipped) only by the coordinator's decision, within any cap the owner sets.

**Storage on ICE (worst case about 2.5 GB, above the default 2 GB study cap: needs the coordinator's agreement).** Twelve
bfloat16 adapters of about 80 million weights each, about 160 MB each (B2's 1B adapters of 24 million weights are 48 MB),
1.9 GB in all; one float32 adapter of 320 MB exists while its run scores the probes; probe scores 12 × 3.6 MB; planner
units about 60 MB; references about 40 MB; two code clones about 120 MB. **Preservation:** the adapters are the only copy
of these models and must be archived with the manifest (SHA-256 per adapter, written by the training gate and checked
before every load), each run's `config.json` (recipe, seed, base revision, probe hash, code commit), `train_meta.json`
(training-data hash), `train_log.jsonl`, `run_meta.json` (package versions, GPU, host), `scores_final.jsonl` and the
training gate. Nothing is deleted on ICE by W8d.

**Timeline.** Freeze and summary on Dec 12. After the coordinator relays approval: ledger reservation (4.92), ICE clones
(`code` at the W8d tag, `code_b7` at the B7Bt stage-B tag), then the three jobs, ideally Dec 13. With short queue waits
the training ends about 2 hours after it starts and the planner about 2 to 2.5 hours later. Hard limits: submission by Dec
15 12:00 EST; the deadlines prevent any job from ending after Dec 16 14:00 (training) or 17:00 (planner); copy-off by Dec
16 evening.

## 11. Not done, and why

- **Option (a), a DR3 bridge** (section 1).
- **A planner configuration whose harm runs through settled retries.** It would test the settled route that 7B reduces,
  but it needs a new configuration with its own exact references, design simulation and review; not possible in the
  window. A costed milestone: W8c's runner accepts the 12 kept adapters without retraining.
- **S, PRm and Q at 7B; seeds 9 to 14 at 7B.** Each pair of runs costs about 0.3 GPU-hours of training plus planner time.
- **W8c's route decomposition at 7B** (value-of-information hybrids): not run, to save time; the kept adapters allow it
  later.
- **LR1 at 7B.** W8c runs no LR1 OLMo planner (PR fails B2's dynamics check in half its LR1 1B runs).

## 12. Review responses

(Filled in after the two independent reviews.)
