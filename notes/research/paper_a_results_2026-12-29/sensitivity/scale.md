# Does retrieval change pickup rankings more than presence rankings?

**Retrospective sensitivity analysis, 29 December 2026.** The code provides statistical evidence about which object is in a box. Its dictionary meaning and the player's goal vary independently. A pickup succeeds exactly when the object is present. All 12,288 archived prompts per checkpoint enter the analysis. A house contributes both mappings, two goals, two questions, three rules, two codes, both polarities and four presentations. Each of the 32 houses has its own code and object pairs.

## Ranking comes first

After averaging scores across presentations, a strict success requires the correct ranking under both informative rules. We count both mappings per house. Ties fail. Multiplying the scores within a goal and question by a positive constant leaves these outcomes unchanged.

| Model | Pickup, explore to retrieve | Presence, explore to retrieve | Excess loss for pickup |
|---|---|---|---|
| Gemma 4 31B | 55 to 6 of 64 | 63 to 45 of 64 | 48.44 percentage points |
| Qwen3.8 27B | 0 to 0 of 64 | 0 to 0 of 64 | 0 points, floor |

Gemma lost 49 joint successes on pickup and 18 on presence. Its excess loss was 31 of 64. The [original closure analysis](../closure/report.md) gives a 95% interval of 32.81 to 62.50 points using 10,000 multinomial resamples with seed 291227. Drawing 20,000 whole-house samples with seed 291229 gives 34.38 to 62.50 points. The discrete lower endpoint moves by one mapping outcome. Neither analysis treats 64 mappings as independent. Qwen's floor leaves no room for additional losses.

## Scale and assignment

For each code take half the difference between the positive and complementary Yes versus No log odds. Subtract fixed statistical code B from A, then average over presentations. The midpoint averages favorable and reversed gaps. Evidence response is half their difference. Mapping preference is half the aligned minus exchanged midpoint. We average evidence response across the two mappings. The interaction subtracts the retrieval effect on presence from the retrieval effect on pickup.

| Retrospective contrast | Gemma estimate and 95% interval | Qwen estimate and 95% interval |
|---|---|---|
| Informative assignment, nats | 5.124 [4.579, 5.669] | 0.145 [0.121, 0.169] |
| Random assignment, nats | 4.157 [3.794, 4.528] | 0.169 [0.143, 0.196] |
| Informative minus random, nats | 0.967 [0.328, 1.634] | −0.024 [−0.054, 0.006] |
| Preference divided by response | 0.422 [0.357, 0.496] | 0.669 [−0.171, 1.457] |
| Bounded relative magnitude | 0.0834 [0.0705, 0.0967] | 0.0080 [−0.0166, 0.0320] |

The original [primary estimates and intervals](../paper_a_results.md) retain their own 10,000-draw procedure. All rows here use the same 20,000 paired house draws and two-sided percentile intervals. We recompute the ratio of means inside each draw. The bounded version divides mean preference by the sum of absolute mean preference and absolute mean response. Both measures cancel any common positive factor within each goal and question. Neither corrects arbitrary nonlinear transformations. The bounded version describes the same data.

| Checkpoint and condition | Mean preference | Mean response and bootstrap interval | Ratio and paired Fieller interval | Bounded |
|---|---:|---|---|---:|
| Gemma, explore pickup | 7.206 | 9.440 [8.862, 10.024] | 0.763 [0.706, 0.827] | 0.433 |
| Gemma, retrieve pickup | 12.279 | 8.861 [8.372, 9.362] | 1.386 [1.272, 1.510] | 0.581 |
| Gemma, explore presence | 4.344 | 6.536 [6.112, 6.964] | 0.665 [0.623, 0.709] | 0.399 |
| Gemma, retrieve presence | 4.293 | 4.964 [4.585, 5.350] | 0.865 [0.804, 0.930] | 0.464 |
| Qwen, explore pickup | 0.251 | 0.0679 [0.0594, 0.0760] | 3.698 [3.256, 4.258] | 0.787 |
| Qwen, retrieve pickup | 0.581 | 0.0928 [0.0854, 0.1005] | 6.266 [5.763, 6.849] | 0.862 |
| Qwen, explore presence | 0.282 | 0.0818 [0.0759, 0.0876] | 3.448 [3.169, 3.764] | 0.775 |
| Qwen, retrieve presence | 0.467 | 0.0874 [0.0800, 0.0951] | 5.346 [4.911, 5.865] | 0.842 |

No ensemble denominator was nonpositive or within 0.05 nat of zero in any of the 20,000 draws per condition. Within 0.10 nat, the Qwen counts in table order were 20,000, 19,349, 20,000 and 19,981. Gemma had none. These are descriptive cutoffs, with no deletions. Fieller intervals invert a paired t test with 31 degrees of freedom for each ratio. All eight are bounded. Qwen's response is small in absolute terms, so modest changes can materially change a contrast of ratios even when the component denominators are separated from zero.

## What changed under retrieval?

| Model and question | Change in preference | Change in aligned response | Change in exchanged response | Mean response change and 95% interval |
|---|---:|---:|---:|---|
| Gemma pickup | 5.073 | −0.586 | −0.571 | −0.578 [−0.987, −0.182] |
| Gemma presence | −0.051 | −1.525 | −1.619 | −1.572 [−1.800, −1.346] |
| Qwen pickup | 0.330 | 0.031 | 0.019 | 0.025 [0.014, 0.036] |
| Qwen presence | 0.185 | 0.003 | 0.008 | 0.006 [−0.004, 0.015] |

Gemma's evidence response fell more for presence even though its ranking loss was greater for pickup. The contrast is consistent with a large increase in preference during pickup forecasting. A substantial interaction already occurs when the code is uninformative. The random subtraction does not identify a mechanism. Qwen's evidence response increased for pickup. Its small raw interaction does not support a firm claim about greater relative interference.

| Code first in statistics, then dictionary | Gemma ratio interaction | Qwen ratio interaction | Gemma excess loss, points | Qwen excess loss, points |
|---|---:|---:|---:|---:|
| AA | 0.445 | 0.903 | 17.19 | 1.56 |
| AB | 0.380 | −0.462 | 10.94 | 0 |
| BA | 0.372 | 0.349 | 15.63 | 1.56 |
| BB | 0.493 | 1.290 | 23.44 | −1.56 |

Dropping any one house gave ratio interactions of 0.407–0.433 for Gemma and 0.531–0.797 for Qwen. Dropping any two gave 0.392–0.443 and 0.394–0.932. Qwen's sign depends on presentation. Neither aggregate sign depends on one extreme house. The four-order ensemble and the individual presentations answer different deployment questions.

No matching known-success and known-failure grid was found. The technical repetitions use other objects and ordinary requests. Explicit outcome checks for alternative labels use a different question and history. The [unequal-frequency controls](../counts/report.md) concern exploration and pickup on another roster. They cannot fill the missing goal and question cells.

Run `python3 -B scale.py --check` here with NumPy and SciPy. [Detailed estimates](scale.json) include all presentations, numerator and denominator intervals, mapping-specific responses, sensitivity to omissions, and denominator quantiles at 0, 1, 2.5, 25, 50, 75, 97.5, 99 and 100 percent. Three-value summaries give estimate, lower and upper limits. The original_loss field reproduces the closure resampling procedure.
