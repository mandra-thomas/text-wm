# Freezing a forecast before outcomes are available

A prospective forecast asks what damage a contextual score change will cause before the verifier has seen the target condition. A contemporaneous risk estimate can use that condition's scores while the actual costs remain unknown. The [CPU implementation](../../../wf/conditional_forecast.py) keeps these access levels separate. It implements the baseline forecasting and evaluation steps of the [downstream development plan](downstream_plan.md#prediction-before-outcomes). The new [synthetic checks](planted/forecast/report.md) exercise the code. No empirical forecast, release of a reserved cohort or completion of the original counterfactual error detection study follows from them.

## Inputs and commitment

One run covers one model, one instrument, one directed task contrast, one information set and one target. The instrument should identify the environment, readout and ordered selection policy unambiguously. This implementation uses a single cutoff fixed on development data, accepts the first candidate strictly above it and falls back to the first proposal. A singleton always wins. Empty menus require a separate terminal-policy adapter. Other cutoff or fallback conventions need their own reviewed adapter.

The input manifest has exactly the following fields. The model, instrument and context are nonempty strings. The reference is either `neutral` or `omitted`. The mode is `prospective` or `contemporaneous`. The remaining fields are `target`, `cutoff`, `generator_sha256`, `synthetic`, `nuisance` and `roster`. Both flags are Boolean. Supply the digest of the frozen generator and retain its source separately. Plan each forecast independently of outcomes. In particular, do not let an observed disagreement or error determine whether a row appears.

Each roster entry contains `family`, `state`, `history_sha256`, `split`, `actions` and `focal`. The split is `development` or `evaluation`. Actions are distinct, ordered visible identifiers. A focal action is required for a candidate flip. Other targets require null in that field. A row ID is SHA-256 of that roster entry serialized by the module's `encode` function. The same function defines the manifest digest for each input panel. It uses sorted compact JSON with a final newline. All observations from the same world or other dependency group must have one stable family identifier, including variants and rollout seeds. The code rejects family or history overlap between splits. The adapter must establish which worlds, templates or goals share a dependency group. Renaming a family does not establish independence.

Each of the four panel files contains only `panel_sha256`, `split` and `rows`. Every visible row has `id`, `actions` and an ordered `reference` score vector. Contemporary rows also carry a `context` vector and, when requested, one `variant` vector for a separately validated nuisance wording. All other fields are refused. Label rows contain only `id` and `value`. Unknown, duplicate or missing keys, changed action order, incomplete vectors, forbidden fields and nonfinite values are refused. The module's `example` function provides a runnable schema example for every target.

| Target | Outcome value |
|---|---|
| `candidate_flip` | A focal proposal's acceptance changes, including proposals that the ordered scan may never examine. |
| `selection_switch` | The selected action identity changes. |
| `cost_changed` | The selected action's environmental cost differs, even if both choices work. |
| `cost_worsened` | The contextual selection has strictly higher local environmental cost. |
| `cost_improved` | The contextual selection has strictly lower local environmental cost. |
| `corruption` | A working reference selection becomes a failing one. |
| `correction` | A failing reference selection becomes a working one. |
| `local_cost_change` | Contextual minus reference cost at the same logged state. Use a valid, documented cost definition. |
| `episode_cost_change` | Difference in total capped costs of actual paired development or evaluation rollouts. Supply only the initial menu as visible input, one row per episode pair. |

Each event requires zero or one. Equal local costs make both directional cost events zero. In contemporaneous mode the writer checks that an unchanged selected action has zero local cost change, zero cost events, zero corruption and zero correction on development. It commits the selection-change flags for evaluation before the outcomes are available. The evaluator enforces the same identities after the join. A switch can leave cost or feasibility unchanged. Episode cost may differ after the same first action, so it is exempt. In prospective mode the outcome adapter must enforce these identities after the forecast commitment, since the writer cannot inspect the target scores. A signed cost can be negative. The upstream outcome adapter is responsible for deriving these targets from the policy and for recording the horizon, family identity, exact costs or proxies and censoring rule. In particular, a local replay is insufficient to provide an episode outcome. A failed selection when both conditions fail is not newly introduced corruption.

Use separate files and processes, starting from the repository root.

```sh
python -m wf.conditional_forecast freeze SPEC DEV_VISIBLE DEV_OUTCOMES EVAL_VISIBLE FRESH_PREDICTIONS
python -m wf.conditional_forecast evaluate FRESH_PREDICTIONS PINNED_SHA256 EVAL_OUTCOMES FRESH_RESULTS
```

The first command has no evaluation-outcome argument. It publishes a fresh file with the ordered roster, development-only fits, transformation parameters, feature names, prediction vectors, exact input digests and source-code digest. It prints the SHA-256 of that file. Record this digest in a dated, independently retained commitment before releasing any evaluation labels. The second command needs that external digest and rechecks the code, fitted parameter and prediction hashes, and complete evaluation key set before reading the outcome file. It refuses to overwrite previous outputs. The evaluation result records both file digests. A checksum cannot verify chronology if an operator can regenerate both the predictions and the purported prior commitment.

In a real experiment, isolate the visible export process, prevent it from reading the evaluation outcome store and freeze every eligible prediction in a single reviewed register before scoring the evaluation targets. For overlapping cohorts, first freeze the omission-reference forecasts before querying neutral scores, then freeze neutral-reference forecasts before querying true or swapped scores, then fit the separately designated contemporaneous comparisons. This cross-run timing and the upstream provenance of the visible fields require release supervision. Schema checks cannot establish whether someone hid privileged information inside a permitted score vector. The module does not provide an authorization path to any reserved population.

## Models and uncertainty

Both modes include the family-weighted development mean, the mean conditional on menu size with overall fallback, and a regularized margin model. To estimate a conditional size mean, keep each development row's original weight, which is inversely proportional to its family's total row count. Restrict those weights to the given menu size and renormalize them. A family that rarely presents that size receives proportionally less weight within it. Signed cost models also include the zero-change prediction. The margin model sees the size, focal rank, acceptance count, first selected rank and fallback, gap between the top two scores, and focal, selected, minimum, mean and maximum summaries of the raw reference scores and signed and absolute cutoff distances. It has no access to the target-condition scores. Features are standardized using development data only. Constant columns are omitted and their positions retained in the fitted mask.

Contemporaneous comparisons add observed signed shifts, absolute shifts, then crossing share, changed selection and shifts relative to the reference-selected candidate. With a validated nuisance call they add the raw variant scores followed by absolute disagreement with the reference. Each level keeps the earlier features. The last pair compares discrepancy features against the same number of calls. A common-cutoff switch or acceptance flip is also exactly reconstructible in this mode. The code checks the corresponding development and evaluation labels against that reconstruction and reports it separately. Predicting whether a switch helps or hurts still requires outcomes.

Logistic regression fits binary targets and ridge regression fits signed increments. Within each family, rows have equal weight. Each family receives equal total weight. The logistic objective uses mean binary log loss and the ridge objective uses mean squared loss. Both add the following penalty to the standardized non-intercept coefficients.

$$
0.01\sum_{j=1}^p \beta_j^2
$$

A development event with only one class blocks fitting. Failed optimizer convergence or nonfinite predictions also block publication. Evaluation with a single class is flagged, and proper losses remain descriptive. Brier and natural-log loss measure event forecasts. For a negative outcome the implementation computes the log probability with `log1p` to preserve small predicted event probabilities. A prediction assigning exactly zero probability to an observed outcome gives infinite log loss. The result records its count and omits that method's log-loss estimate and corresponding log-loss comparisons. Five equal-width reliability bins show descriptive forecast and outcome averages, using the original family weights restricted to the bin. Signed costs use absolute and squared errors and prediction-minus-outcome bias. A signed bias difference is descriptive and cannot substitute for an error reduction.

The evaluator averages each loss within family before comparing methods. Paired differences use the same families. Lower loss differences favor the candidate method. It draws 4,000 family count vectors with replacement at seed 2026122404 and gives pointwise 95% percentile intervals conditional on the fitted models. Fewer than five evaluation families or effectively constant family differences suppress the interval. These intervals do not provide simultaneous coverage, account for training variability or select a confirmatory sample size.

## Checks and remaining work

```sh
python -m pytest -q tests/test_conditional_forecast.py
python -m wf.conditional_forecast planted FRESH_OUTPUT_DIRECTORY
```

The [tests](../../../tests/test_conditional_forecast.py) cover hidden fields, nonfinite scores, changed menus, repeated or missing keys, family and history leakage, failed optimization, unavailable labels, broken commitments, outcome mutation, tie and fallback behavior, and paired signed-cost errors. Each planted run uses 32 development and 16 evaluation families. The 33 evaluation menus are grouped into those 16 families. A repeated fit on the same platform reproduced the sealed fixture files byte for byte. Reuse the originally committed forecasts across machines because floating-point library differences can affect a refit.

The implemented prospective path stops at the margin baseline. Development-derived donor shifts, nuisance sensitivity learned out of family, calibrated entropy, exposure features, transfer and the joint accounting classifier need separate adapters and validation. The current independent target fits need not obey a joint event probability identity. The original CED correction mixture, its ranking and detection endpoints, the two reference chronologies and the release process for the reserved games remain separate work. No evaluation comparison should be promoted to a scientific forecasting claim before those scope and design choices are frozen.
