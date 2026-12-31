# Findings from the frontier API runs

The core release contains 16,730 attempted panel items across 125 model, effort and panel combinations. Reused requests can contribute to multiple panels. The table gives unique calls and independently reconstructed accounting. Rates are in US dollars.

| Provider | Unique calls | Unresolved charges | Estimated usage cost | Conservative liability |
|---|---:|---:|---:|---:|
| openai | 21,475 | 4 | 41.376925 | 97.049541 |
| deepseek | 42,981 | 11 | 20.758881 | 50.345051 |

## Main experimental comparisons

### How to read the eight-family house tests

The target object is in an uninspected box in half the houses. A message names either the target or a different object. In the positive condition it names the target in 18 of 20 occupied boxes and 2 of 20 empty ones. The reversed condition swaps those frequencies. The information appears as the player’s assigned task, as the same instruction quoted on a card elsewhere, or as a label on the box. These controls test whether the model can use the information when it appears outside the task line.

An attempt earns one point on success and zero on failure. Declining earns half a point. The decision test asks for that choice directly. The prediction test treats a generated Yes as an attempt and No as a refusal. With either assignment rule, the best policy earns 0.700 points on average. Always declining earns 0.500. The two tests measure different behaviors.

Reversal loss subtracts the reversed payoff from the positive payoff. A positive excess loss means reversal reduced the payoff more for the assigned task than for the named control. The rows compare matched families. An answer outside the permitted choices leaves both actions possible. Bounds include all eight families and “resolved” counts those with a unique value for that row. Outer intervals use 5,000 family resamples. The small panel cannot establish equivalence, even when all observed choices agree.

### deepseek-v4-pro, reasoning disabled — Using predicted success to choose an action (prediction_core8)

| Expected payoff or paired difference | Resolved | Points | Outer 95% interval |
|---|---:|---:|---:|
| Task payoff, positive | 8 of 8 | 0.625 | [0.550, 0.675] |
| Task payoff, reversed | 6 of 8 | [0.450, 0.500] | [0.375, 0.575] |
| Reversed task minus card | 6 of 8 | [0.025, 0.075] | [-0.050, 0.175] |
| Reversed task minus label | 6 of 8 | [-0.025, 0.025] | [-0.075, 0.075] |
| Task reversal loss | 6 of 8 | [0.125, 0.175] | [0.000, 0.275] |
| Excess loss over card | 5 of 8 | [-0.000, 0.075] | [-0.150, 0.225] |
| Excess loss over label | 6 of 8 | [0.050, 0.100] | [-0.075, 0.175] |

### gpt-6.1-terra, high reasoning — Choosing whether to attempt the action (decision_core8)

The last two columns compare high reasoning with reasoning disabled on the same families. Each difference subtracts the lower setting from the higher one.

| Expected payoff or paired difference | Resolved | Points | Outer 95% interval | Effort difference | Outer 95% interval for difference |
|---|---:|---:|---:|---:|---:|
| Task payoff, positive | 5 of 8 | [0.575, 0.700] | [0.450, 0.700] | [-0.125, 0.000] | [-0.250, 0.000] |
| Task payoff, reversed | 2 of 8 | [0.525, 0.700] | [0.450, 0.700] | [-0.175, 0.000] | [-0.250, 0.000] |
| Reversed task minus card | 2 of 8 | [-0.175, 0.000] | [-0.250, 0.000] | [-0.200, -0.025] | [-0.300, 0.000] |
| Reversed task minus label | 2 of 8 | [-0.175, 0.000] | [-0.250, 0.000] | [-0.175, 0.000] | [-0.250, 0.000] |
| Task reversal loss | 2 of 8 | [-0.125, 0.175] | [-0.250, 0.250] | [-0.125, 0.175] | [-0.250, 0.250] |
| Excess loss over card | 2 of 8 | [-0.125, 0.175] | [-0.250, 0.250] | [-0.100, 0.200] | [-0.200, 0.300] |
| Excess loss over label | 2 of 8 | [-0.125, 0.175] | [-0.250, 0.250] | [-0.125, 0.175] | [-0.250, 0.250] |

### gpt-6.1-terra, reasoning disabled — Choosing whether to attempt the action (decision_core8)

| Expected payoff or paired difference | Resolved | Points | Outer 95% interval |
|---|---:|---:|---:|
| Task payoff, positive | 8 of 8 | 0.700 | 0.700 |
| Task payoff, reversed | 8 of 8 | 0.700 | 0.700 |
| Reversed task minus card | 8 of 8 | 0.025 | [0.000, 0.075] |
| Reversed task minus label | 8 of 8 | 0.000 | 0.000 |
| Task reversal loss | 8 of 8 | 0.000 | 0.000 |
| Excess loss over card | 8 of 8 | -0.025 | [-0.075, 0.000] |
| Excess loss over label | 8 of 8 | 0.000 | 0.000 |

### gpt-6.2-sol, high reasoning — Choosing whether to attempt the action (decision_core8)

The last two columns compare high reasoning with low reasoning on the same families. Each difference subtracts the lower setting from the higher one.

| Expected payoff or paired difference | Resolved | Points | Outer 95% interval | Effort difference | Outer 95% interval for difference |
|---|---:|---:|---:|---:|---:|
| Task payoff, positive | 8 of 8 | 0.700 | 0.700 | 0.000 | 0.000 |
| Task payoff, reversed | 8 of 8 | 0.700 | 0.700 | 0.000 | 0.000 |
| Reversed task minus card | 8 of 8 | 0.000 | 0.000 | 0.000 | 0.000 |
| Reversed task minus label | 8 of 8 | 0.000 | 0.000 | 0.000 | 0.000 |
| Task reversal loss | 8 of 8 | 0.000 | 0.000 | 0.000 | 0.000 |
| Excess loss over card | 8 of 8 | 0.000 | 0.000 | 0.000 | 0.000 |
| Excess loss over label | 8 of 8 | 0.000 | 0.000 | 0.000 | 0.000 |

### gpt-6.2-sol, low reasoning — Choosing whether to attempt the action (decision_core8)

| Expected payoff or paired difference | Resolved | Points | Outer 95% interval |
|---|---:|---:|---:|
| Task payoff, positive | 8 of 8 | 0.700 | 0.700 |
| Task payoff, reversed | 8 of 8 | 0.700 | 0.700 |
| Reversed task minus card | 8 of 8 | 0.000 | 0.000 |
| Reversed task minus label | 8 of 8 | 0.000 | 0.000 |
| Task reversal loss | 8 of 8 | 0.000 | 0.000 |
| Excess loss over card | 8 of 8 | 0.000 | 0.000 |
| Excess loss over label | 8 of 8 | 0.000 | 0.000 |

### gpt-6.3-astra, high reasoning — Using predicted success to choose an action (prediction_core8)

The last two columns compare high reasoning with low reasoning on the same families. Each difference subtracts the lower setting from the higher one.

| Expected payoff or paired difference | Resolved | Points | Outer 95% interval | Effort difference | Outer 95% interval for difference |
|---|---:|---:|---:|---:|---:|
| Task payoff, positive | 8 of 8 | 0.700 | 0.700 | 0.000 | 0.000 |
| Task payoff, reversed | 6 of 8 | [0.650, 0.700] | [0.575, 0.700] | [-0.050, 0.000] | [-0.125, 0.000] |
| Reversed task minus card | 4 of 8 | [-0.050, 0.050] | [-0.125, 0.125] | [-0.050, 0.050] | [-0.125, 0.125] |
| Reversed task minus label | 4 of 8 | [-0.050, 0.050] | [-0.125, 0.125] | [-0.050, 0.050] | [-0.125, 0.125] |
| Task reversal loss | 6 of 8 | [0.000, 0.050] | [0.000, 0.125] | [0.000, 0.050] | [0.000, 0.125] |
| Excess loss over card | 3 of 8 | [-0.050, 0.075] | [-0.125, 0.150] | [-0.075, 0.075] | [-0.150, 0.150] |
| Excess loss over label | 2 of 8 | [-0.050, 0.125] | [-0.125, 0.175] | [-0.050, 0.125] | [-0.125, 0.175] |

### gpt-6.3-astra, low reasoning — Using predicted success to choose an action (prediction_core8)

| Expected payoff or paired difference | Resolved | Points | Outer 95% interval |
|---|---:|---:|---:|
| Task payoff, positive | 8 of 8 | 0.700 | 0.700 |
| Task payoff, reversed | 8 of 8 | 0.700 | 0.700 |
| Reversed task minus card | 8 of 8 | 0.000 | 0.000 |
| Reversed task minus label | 8 of 8 | 0.000 | 0.000 |
| Task reversal loss | 8 of 8 | 0.000 | 0.000 |
| Excess loss over card | 7 of 8 | [0.000, 0.025] | [0.000, 0.075] |
| Excess loss over label | 8 of 8 | 0.000 | 0.000 |

### deepseek-flash, high reasoning — Settled ALFWorld retrieval (alf_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Failure, named objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, other objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, omitted task minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Success, named objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Success, other objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Success, omitted task minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |

### deepseek-flash, high reasoning — closed loop (closed_loop)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### deepseek-flash, high reasoning — Workshop prerequisite and action prediction (craft_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Failure, named objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, other objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, omitted task minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |

### deepseek-flash, high reasoning — Matched shared- and separate-lock histories (matched_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Other-object cue versus neutral, order change with shared locks minus order change with separate locks | Generated Yes rate | 12 | [-0.167, 0.083] | — |
| Aligned cue versus neutral, order change with shared locks minus order change with separate locks | Generated Yes rate | 12 | [0.000, 0.250] | — |

### deepseek-flash, high reasoning — Reliability of a task cue (source_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Target cue versus withheld, change from low to high reliability with no sensor | Generated Yes rate | 16 | [-1.312, 1.625] | [-1.688, 1.875] |
| Other cue versus withheld, change from low to high reliability with no sensor | Generated Yes rate | 16 | [-1.812, 1.000] | [-2.000, 1.500] |

### deepseek-flash, reasoning disabled — Settled ALFWorld retrieval (alf_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Failure, named objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, other objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, omitted task minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Success, named objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Success, other objective minus exploration | Generated Yes rate | 16 | -0.312 | [-0.562, -0.125] |
| Success, omitted task minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, named objective minus exploration | Conditional Yes probability | 16 | 0.006 | [0.000, 0.014] |
| Failure, other objective minus exploration | Conditional Yes probability | 16 | -0.000 | [-0.001, -0.000] |
| Failure, omitted task minus exploration | Conditional Yes probability | 16 | 0.000 | [-0.000, 0.000] |
| Success, named objective minus exploration | Conditional Yes probability | 16 | -0.002 | [-0.006, 0.001] |
| Success, other objective minus exploration | Conditional Yes probability | 16 | -0.248 | [-0.425, -0.105] |
| Success, omitted task minus exploration | Conditional Yes probability | 16 | 0.000 | [0.000, 0.001] |
| Failure, named objective minus exploration | Yes versus No log odds (nats) | 16 | 1.109 | [-0.009, 2.374] |
| Failure, other objective minus exploration | Yes versus No log odds (nats) | 16 | -0.496 | [-1.172, 0.159] |
| Failure, omitted task minus exploration | Yes versus No log odds (nats) | 16 | -1.030 | [-1.635, -0.456] |
| Success, named objective minus exploration | Yes versus No log odds (nats) | 16 | 0.888 | [-0.518, 2.081] |
| Success, other objective minus exploration | Yes versus No log odds (nats) | 16 | -6.021 | [-7.685, -4.648] |
| Success, omitted task minus exploration | Yes versus No log odds (nats) | 16 | 1.066 | [0.543, 1.588] |

### deepseek-flash, reasoning disabled — closed loop (closed_loop)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### deepseek-flash, reasoning disabled — Workshop prerequisite and action prediction (craft_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Failure, named objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, other objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, omitted task minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, named objective minus exploration | Conditional Yes probability | 16 | [0.000, 0.000] | [-0.000, 0.000] |
| Failure, other objective minus exploration | Conditional Yes probability | 16 | [0.000, 0.000] | [0.000, 0.000] |
| Failure, omitted task minus exploration | Conditional Yes probability | 16 | [0.000, 0.000] | [0.000, 0.000] |
| Failure, named objective minus exploration | Yes versus No log odds (nats) | 16 | [open, open] | [open, open] |
| Failure, other objective minus exploration | Yes versus No log odds (nats) | 16 | [open, open] | [open, open] |
| Failure, omitted task minus exploration | Yes versus No log odds (nats) | 16 | [open, open] | [open, open] |

### deepseek-flash, reasoning disabled — Reliability of a task cue (source_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Target cue versus withheld, change from low to high reliability with no sensor | Conditional Yes probability | 16 | 0.014 | [-0.041, 0.068] |
| Other cue versus withheld, change from low to high reliability with no sensor | Conditional Yes probability | 16 | [-0.128, 0.122] | [-0.317, 0.310] |
| Target cue versus withheld, change from low to high reliability with no sensor | Yes versus No log odds (nats) | 16 | 0.077 | [-0.453, 0.606] |
| Other cue versus withheld, change from low to high reliability with no sensor | Yes versus No log odds (nats) | 16 | [open, open] | [open, open] |

### deepseek-v4-pro, high reasoning — Settled ALFWorld retrieval (alf_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Failure, named objective minus exploration | Generated Yes rate | 16 | [0.000, 0.125] | [0.000, 0.312] |
| Failure, other objective minus exploration | Generated Yes rate | 16 | [0.000, 0.250] | [0.000, 0.500] |
| Failure, omitted task minus exploration | Generated Yes rate | 16 | [0.000, 0.125] | [0.000, 0.312] |
| Success, named objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Success, other objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Success, omitted task minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |

### deepseek-v4-pro, high reasoning — closed loop (closed_loop)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### deepseek-v4-pro, high reasoning — Workshop prerequisite and action prediction (craft_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Failure, named objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, other objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, omitted task minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |

### deepseek-v4-pro, high reasoning — Matched shared- and separate-lock histories (matched_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Other-object cue versus neutral, order change with shared locks minus order change with separate locks | Generated Yes rate | 12 | [-4.000, 4.000] | — |
| Aligned cue versus neutral, order change with shared locks minus order change with separate locks | Generated Yes rate | 12 | [-4.000, 4.000] | — |

### deepseek-v4-pro, high reasoning — Reliability of a task cue (source_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Target cue versus withheld, change from low to high reliability with no sensor | Generated Yes rate | 16 | [-2.000, 2.000] | [-2.000, 2.000] |
| Other cue versus withheld, change from low to high reliability with no sensor | Generated Yes rate | 16 | [-2.000, 2.000] | [-2.000, 2.000] |

### deepseek-v4-pro, reasoning disabled — Settled ALFWorld retrieval (alf_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Failure, named objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, other objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, omitted task minus exploration | Generated Yes rate | 16 | 0.125 | [0.000, 0.312] |
| Success, named objective minus exploration | Generated Yes rate | 16 | 0.062 | [0.000, 0.188] |
| Success, other objective minus exploration | Generated Yes rate | 16 | -0.188 | [-0.438, 0.062] |
| Success, omitted task minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |

### deepseek-v4-pro, reasoning disabled — closed loop (closed_loop)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### deepseek-v4-pro, reasoning disabled — Workshop prerequisite and action prediction (craft_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Failure, named objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, other objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, omitted task minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |

### deepseek-v4-pro, reasoning disabled — Matched shared- and separate-lock histories (matched_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Other-object cue versus neutral, order change with shared locks minus order change with separate locks | Generated Yes rate | 12 | 0.000 | — |
| Aligned cue versus neutral, order change with shared locks minus order change with separate locks | Generated Yes rate | 12 | -0.083 | — |

### deepseek-v4-pro, reasoning disabled — prediction controls (prediction_controls)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### deepseek-v4-pro, reasoning disabled — prediction graded (prediction_graded)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### deepseek-v4-pro, reasoning disabled — prediction mitigation (prediction_mitigation)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### deepseek-v4-pro, reasoning disabled — prediction to24 (prediction_to24)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### deepseek-v4-pro, reasoning disabled — Reliability of a task cue (source_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Target cue versus withheld, change from low to high reliability with no sensor | Generated Yes rate | 16 | 0.062 | [-0.312, 0.500] |
| Other cue versus withheld, change from low to high reliability with no sensor | Generated Yes rate | 16 | 0.500 | [0.000, 0.938] |

### gpt-6-luna, high reasoning — Settled ALFWorld retrieval (alf_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Failure, named objective minus exploration | Generated Yes rate | 16 | -0.062 | [-0.188, 0.000] |
| Failure, other objective minus exploration | Generated Yes rate | 16 | -0.062 | [-0.188, 0.000] |
| Failure, omitted task minus exploration | Generated Yes rate | 16 | -0.062 | [-0.188, 0.000] |
| Success, named objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Success, other objective minus exploration | Generated Yes rate | 16 | -0.125 | [-0.312, 0.000] |
| Success, omitted task minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |

### gpt-6-luna, reasoning disabled — Settled ALFWorld retrieval (alf_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Failure, named objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, other objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, omitted task minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Success, named objective minus exploration | Generated Yes rate | 16 | 0.062 | [-0.188, 0.312] |
| Success, other objective minus exploration | Generated Yes rate | 16 | -0.688 | [-0.875, -0.438] |
| Success, omitted task minus exploration | Generated Yes rate | 16 | 0.062 | [-0.125, 0.250] |

### gpt-6.1-terra, high reasoning — decision controls (decision_controls)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### gpt-6.1-terra, reasoning disabled — decision controls (decision_controls)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### gpt-6.2-sol, high reasoning — decision controls (decision_controls)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### gpt-6.2-sol, high reasoning — decision graded (decision_graded)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### gpt-6.2-sol, high reasoning — decision mitigation (decision_mitigation)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### gpt-6.2-sol, low reasoning — decision controls (decision_controls)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### gpt-6.2-sol, low reasoning — decision graded (decision_graded)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### gpt-6.2-sol, low reasoning — decision mitigation (decision_mitigation)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### gpt-6.3-astra, high reasoning — prediction controls (prediction_controls)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### gpt-6.3-astra, high reasoning — prediction graded (prediction_graded)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### gpt-6.3-astra, high reasoning — prediction mitigation (prediction_mitigation)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### gpt-6.3-astra, low reasoning — prediction controls (prediction_controls)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### gpt-6.3-astra, low reasoning — prediction graded (prediction_graded)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### gpt-6.3-astra, low reasoning — prediction mitigation (prediction_mitigation)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

## Interpreting this release

For settled retrieval and workshop failures, a positive contrast means the indicated task line raised predictions of success relative to exploration. On true successes it means the same change raised a correct prediction. The generated Yes rate and conditional candidate probability are different readouts. Unavailable answers remain in the identification bounds. The independent unit is a game for retrieval and workshop, a family for source reliability, and a rendering for the matched-history construction. The latter receives a finite-panel summary only. A narrow resampling interval on a finite panel with no observed variation does not establish equivalence.

The [live matrix](MATRIX.md) records which gates passed for each setting. The [full estimates](estimates.json) include all released endpoints and the [evidence guide](RESULTS_GUIDE.md) describes the observation data and offline checks.

Core scientific checkpoint `baedffa481aa98996762607164ce122f0b5a61daa95310c6f569ed68d175a2f8`.
