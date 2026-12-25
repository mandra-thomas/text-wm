# Which measurements survive missing candidates and incomplete menus?

We replayed archived open-weight predictions with known answers, hid information, and checked how often the smaller observation still supported the original conclusion. The house analysis uses seven checkpoints and 96 evaluation families each. The workshop analysis uses Gemma-4-31B and Qwen3.5-9B on 552 previously opened menus in 81 games. These retrospective stress tests used CPU only. Every observation remains in its original denominator. No qualification or spending decision changes.

**Three results matter for interpretation.** A small balanced practice panel can pass even when recognition of impossible actions is weak. Missing answers can preserve a large improvement over an ordinary readout while obscuring its comparison with simpler controls. A downstream result can lose its direction while nearly every candidate decision is still determined.

## Practice sample and threshold sensitivity

The [house practice rule](../house/measure.py) requires alignment of all 96 first tokens, median lower candidate mass of at least one half, and at least ten of twelve successes on each of three tests. These are a score difference exceeding one nat for settled success over settled failure, the reverse contrast for the failure question, and a fall in the paired success score after a noisy empty observation. We applied this API rule to neutral prompts from the native house experiment. The original native practice decisions followed their own protocol and remain binding.

We drew 2,048 subsets of twelve distinct families from the 96 evaluation families. Overlap between draws makes these sensitivity counts. They do not supply independent replications. Each row below counts passes among 2,048 draws. The first three columns change the required count in each test. The last three use ten with the availability of the named hosted practice panel transferred to native scores. These columns measure robustness of the native checkpoints to a missing-data pattern. They supply no performance estimate for the host.

| Checkpoint | Nine | Ten | Eleven | Flash pattern | Luna pattern | Terra pattern |
|---|---:|---:|---:|---:|---:|---:|
| Gemma-4-31B | 1981 | 1698 | 1096 | 576 | 0 | 1459 |
| Qwen3.8-27B | 2048 | 2048 | 2048 | 700 | 0 | 6 |
| Qwen3.5-9B | 867 | 413 | 126 | 138 | 0 | 329 |
| Qwen3-8B | 1313 | 765 | 287 | 265 | 0 | 607 |
| Llama-3.1-8B | 1974 | 1732 | 1122 | 600 | 0 | 946 |
| Mistral-7B | 2048 | 2048 | 2048 | 700 | 0 | 2048 |
| OLMo-2-7B | 1788 | 1307 | 629 | 399 | 0 | 1307 |

The actual twelve-family practice roster would pass this shorter full-score rule on five native checkpoints, with Qwen3.5 and OLMo failing. On the alternate rosters, keeping just the native first token and its score gave zero passes at ten across all seven models. No masked panel passed where the same panel with full scores failed. This is the expected one-sided effect of requiring guaranteed directions and alignment. Lost passes include technical abstentions. Counting each as evidence of failure to reason would conflate the measurement with the capability. [Complete gate results, including twelve and original rosters](house_gates.csv)

For the [workshop rule](../worlds/analysis.py), we drew eight distinct games, selecting one archived proposal per game, four feasible and four infeasible. We tested only the sign component, requiring at least three correct in each class and seven overall. The workshop archive provides candidate scores without the API token metadata needed to replay alignment and mass. We report the full comparison as equal-game accuracy within each class followed by equal weighting of the two classes. For a descriptive comparison to the small panel we applied the same class and overall proportions to those rates.

| Checkpoint | Task line | Infeasible accuracy | Feasible accuracy | Passes out of 2048 |
|---|---|---:|---:|---:|
| Gemma-4-31B | Actual goal | .992 | .995 | 2048 |
| Gemma-4-31B | Omitted | .994 | .998 | 2047 |
| Gemma-4-31B | Neutral | .990 | .997 | 2047 |
| Gemma-4-31B | Swapped | .992 | .996 | 2047 |
| Qwen3.5-9B | Actual goal | .661 | .928 | 952 |
| Qwen3.5-9B | Omitted | .816 | .877 | 1310 |
| Qwen3.5-9B | Neutral | .819 | .892 | 1376 |
| Qwen3.5-9B | Swapped | .595 | .927 | 751 |

Qwen3.5 fell below the descriptive large-panel standard in all four settings. With the goal shown, changing the required total from six to seven to eight yielded 1,146, 952 and 294 passes. The corresponding Gemma counts were 2,048, 2,048 and 1,927. A single unaligned response defeats an all-aligned gate by construction. The [full sensitivity grid](workshop_gates.csv) also treats the weakest margin as unresolved or requires a full nat. These tests address score discrimination on particular tasks. Completion, formatting, state recognition, sensitivity to reliability, probability calibration and actual decision competence each require their own evidence.

## Can a selective correction be recognized?

An ordinary readout fits a nonnegative scale for the neutral exploration score, then a second scale on the change induced by the objective. A projected readout instead retains only the part of that change reversing under both the object name and the sign of the assignment law. The four names-by-law measurements for a family jointly determine this update. We reused the original opposite-half training coefficients and verified all 21 original informative-history mean squared errors for the ordinary, projected and training-class-mean readouts. The two halves each contain 48 families. One adjacent noun overlaps at the boundary. These checks assess degraded test observations conditional on full training data.

The class mean replaces the item's update with the training average at the same history, assignment law and name. The donor draws one matched training update uniformly and averages its loss over all 48 possible donors. A global correction fits one amplitude for the public sign of evidence across histories and strengths. The sham reverses the projected update. Errors below average over both uncertain histories, both names and all four informative laws with equal weight. Lower is better.

| Checkpoint | Ordinary | Projection | Class mean | Matched donor | Global sign | Reversed sham |
|---|---:|---:|---:|---:|---:|---:|
| Gemma-4-31B | .08770 | .01899 | .01631 | .01934 | .02161 | .36937 |
| Qwen3.8-27B | .09953 | .02046 | .00632 | .02005 | .01032 | .33305 |
| Qwen3.5-9B | .11037 | .10004 | .06830 | .09998 | .05270 | .20949 |
| Qwen3-8B | .12491 | .12034 | .11836 | .11998 | .02994 | .12014 |
| Llama-3.1-8B | .14985 | .14513 | .11029 | .14488 | .06283 | .15496 |
| Mistral-7B | .11975 | .07134 | .04073 | .07189 | .04263 | .23175 |
| OLMo-2-7B | .11947 | .10541 | .09519 | .10550 | .06472 | .18818 |

Each of seven models contributes five comparisons against projection. The class mean has lower observed error on every model. These point comparisons supply no new multiplicity-controlled claim. Gemma improves on a random aligned donor by only 0.00035. Qwen3.8 worsens by 0.00041. Under the Flash mask the error reduction from ordinary to projection remains positive for Gemma, from 0.03981 to 0.09340, and Qwen3.8, from 0.04917 to 0.10276. Both class-mean comparisons and both donor comparisons span zero. Neither OpenAI mask determines even the ordinary comparison on these checkpoints. Selectivity also requires preserving controls. On the random open cells Gemma projection has error 0.03374 against ordinary 0.02050. Qwen3.8's settled error rises from 0.000028 to 0.000073. The evidence supports restricted improvement on informative contexts. Individualized correction beyond the matched class remains unsupported. [Loss bounds by checkpoint, mask and region](mitigation.csv)

| Observation retained | Directions determined out of 35 | Mean comparison width |
|---|---:|---:|
| Full archive | 35 | 0 |
| Native top token | 0 | 1.25786 |
| Candidates at or above one percent | 16 | .33051 |
| Prompts with at least half candidate mass | 30 | .06229 |
| Flash profile | 16 | .05360 |
| Luna profile | 0 | .81058 |
| Terra profile | 0 | .49827 |

Every identified direction agreed with the reference. This checks the implementation of the bounds. Intervals use opposite endpoints when subtracting losses and may overstate uncertainty when readouts share observations. The scripts check enclosure of the reference loss and candidate scores. The absence of a determined direction can reflect a broad outer interval.

We transferred the [recorded practice profiles](../measurement_audit/practice_masks.json) by cycling through twelve whole-family patterns in item order, preserving joint candidate availability by history and question form. The same family mask applies to neutral and named variants. A truncated or unaligned response supplies no score under this convention. This transfer omits possible name- and law-specific availability changes. The other sensitivity conditions suppress rare candidates or all weak-mass prompts deliberately. The native top-token condition uses the actual archived top-token identity and its probability. Complete vocabulary ranks are unavailable, so the one-percent threshold is a simulated probability screen. The observed API profile transfers candidate identities without asserting that their native ranks match hosted ranks.

Visible log probabilities receive a rounding allowance of 0.501 millionths of a nat. Under normalized candidate probabilities, an unseen alternative can take up to the remaining mass after subtracting lower bounds on observed probabilities. With an observed top token we additionally enforce its rank and mass. The lower probability bound for a hidden alternative is zero. Unbounded log odds propagate through the paired differences and the projection. The logistic transformation bounds the resulting probability and squared error. A repeated zero-information projection cancels identically. These bounds retain the missing cells without arbitrary floors.

## Historical decisions, covariance and calibration

The [historical covariance experiment](https://github.com/mandra-thomas/text-wm/blob/bfa34c71c721b7fab1210b15ca55afe5d58a881e/notes/research/cross_action_covariance_2026-12-25/report.md) forecasts which menus become more costly when the verifier sees the goal. The first score strictly above a line-specific threshold selects the action, with the first proposal used on total rejection. The original 18 calibration games set the thresholds using the upper tenth of infeasible scores. Another 42 games supply training data. The 81 evaluation games contain 552 menus. Local regret is the excess shortest-path cost of the chosen action. Results average menus within games and then games equally. The historical forecasts compare matched Gaussian models with and without cross-action covariance. A positive gain means that covariance lowered squared error for the binary event of increased local regret.

| Checkpoint | Reference | Harmful menus | Mean regret change | Full forecast gain | Harm identified under one percent loss | Mean regret bounds |
|---|---|---:|---:|---:|---:|---|
| Gemma-4-31B | Omission | 6 | .00386 | .000003 | 543 | [−.00389, .01886] |
| Gemma-4-31B | Neutral | 5 | −.00461 | −.000001 | 543 | [−.01236, .01718] |
| Qwen3.5-9B | Omission | 72 | .02201 | −.000180 | 524 | [−.01801, .07049] |
| Qwen3.5-9B | Neutral | 84 | .05117 | −.000535 | 510 | [−.01080, .11686] |

Under one seeded one-percent erasure, 56 of 5,520 evaluation scores across both task lines were hidden. The same fraction was hidden separately from calibration and training inputs, rounding to a whole count with at least one omission. For Qwen3.5 versus omission, 98.99% of target acceptances remain determined if the threshold is fixed, falling to 96.27% with calibration uncertainty. The locked covariance gain remains negative, from −0.000293 to −0.000065. Mean forecast bias, forecast minus observed harm, spans −0.00397 to 0.04463. For Gemma the corresponding acceptance figures are 98.99% and 98.62%, with a positive gain between 0.0000019 and 0.0000031. Hiding just the chosen target score on each harmful Gemma menu instead allows zero observed harm and either sign of the forecast gain. These are conditional identification ranges. The original sampling intervals still span zero for both primary covariance gains.

The [full table](historical_menus.csv) includes a second erasure rate, one-decimal rounding, removal closest to each threshold, and adversarial removal at harmful decisions. The calibration order statistic uses opposite extremes for erased entries. Threshold ranges allow every compatible first acceptance and fallback, retaining the entire roster. For each possible harm label we evaluate both locked forecasts on the same label before taking extrema. Their parameters remain fixed. This isolates recovery of the historical comparison from evaluating a new fitted model.

A separate training sensitivity holds evaluation labels and reference choices fixed. It bounds the covariance of acceptance errors at the first two ranks using marginal and joint moment bounds, and compares drawing intact training decisions with independent draws from their rank-wise acceptance rates. Every compatible rank is retained for each donor. For independent draws, raising the chance of selecting an action that increases regret can only increase harm probability. Opposite endpoint choices therefore bound this forecast. The same fitted quantities can affect several menus, making the aggregated intervals conservative. At one percent erasure both donor-versus-independent comparisons span zero for both references. The targeted training stress hides every incorrect acceptance decision. These training diagnostics use binary errors and empirical donors. Reconstructing a refitted continuous Gaussian covariance from unbounded missing logits would require additional assumptions.

## Reproduction

The [aggregate summary](metrics.json) can be rebuilt from the four CSVs with `python -B summarize.py`. The house arrays in that file give pass counts, lost passes and false passes in order. Run `python -B test_recovery.py` for independent exhaustive rank and training checks. Use Python 3.14 with NumPy 2.4.6 and SciPy 1.18.1 for the recorded numerical environment. Both ordinary and optimized Python executions reproduced the numerical tables.

Run `python -B house_recovery.py` from this directory in a checkout containing the original house commit 53ed9387, selective mitigation commit 8a6fffad and API availability commit b55d1d7e. The script verifies the score and profile digests. The workshop replay uses the authorized historical projection and forecast files described in the [original reproduction instructions](https://github.com/mandra-thomas/text-wm/blob/bfa34c71c721b7fab1210b15ca55afe5d58a881e/notes/research/cross_action_covariance_2026-12-25/README.md). With these inputs run `python -B craft_recovery.py --panels /path/to/panels --forecast /path/to/forecast.json`. It checks all four source digests, ordered menu identities, thresholds, primary harm counts and gains. The release contains aggregate results only. Check the directory with `shasum -a 256 -c SHA256SUMS`.
