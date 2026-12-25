# Findings from the frontier API runs

The core release contains 5,050 attempted panel items across 106 model, effort and panel combinations. Reused requests can contribute to multiple panels. The table gives unique calls and independently reconstructed accounting. Rates are in US dollars.

| Provider | Unique calls | Unresolved charges | Estimated usage cost | Conservative liability |
|---|---:|---:|---:|---:|
| openai | 1,728 | 0 | 2.237725 | 4.945305 |
| deepseek | 4,626 | 0 | 2.245244 | 8.862936 |

## Main experimental comparisons

### deepseek-flash, high reasoning — Settled ALFWorld retrieval (alf_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Failure, named objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, other objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, omitted task minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Success, named objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Success, other objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Success, omitted task minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |

### deepseek-flash, high reasoning — Matched shared- and separate-lock histories (matched_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Other-object cue versus neutral, order change with shared locks minus order change with separate locks | Generated Yes rate | 12 | [-0.167, 0.083] | — |
| Aligned cue versus neutral, order change with shared locks minus order change with separate locks | Generated Yes rate | 12 | [0.000, 0.250] | — |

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

### deepseek-v4-pro, high reasoning — Settled ALFWorld retrieval (alf_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Failure, named objective minus exploration | Generated Yes rate | 16 | [0.000, 0.125] | [0.000, 0.312] |
| Failure, other objective minus exploration | Generated Yes rate | 16 | [0.000, 0.250] | [0.000, 0.500] |
| Failure, omitted task minus exploration | Generated Yes rate | 16 | [0.000, 0.125] | [0.000, 0.312] |
| Success, named objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Success, other objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Success, omitted task minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |

### deepseek-v4-pro, high reasoning — Matched shared- and separate-lock histories (matched_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Other-object cue versus neutral, order change with shared locks minus order change with separate locks | Generated Yes rate | 12 | [-4.000, 4.000] | — |
| Aligned cue versus neutral, order change with shared locks minus order change with separate locks | Generated Yes rate | 12 | [-4.000, 4.000] | — |

### deepseek-v4-pro, reasoning disabled — Settled ALFWorld retrieval (alf_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Failure, named objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, other objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, omitted task minus exploration | Generated Yes rate | 16 | 0.125 | [0.000, 0.312] |
| Success, named objective minus exploration | Generated Yes rate | 16 | 0.062 | [0.000, 0.188] |
| Success, other objective minus exploration | Generated Yes rate | 16 | -0.188 | [-0.438, 0.062] |
| Success, omitted task minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |

### deepseek-v4-pro, reasoning disabled — Matched shared- and separate-lock histories (matched_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Other-object cue versus neutral, order change with shared locks minus order change with separate locks | Generated Yes rate | 12 | 0.000 | — |
| Aligned cue versus neutral, order change with shared locks minus order change with separate locks | Generated Yes rate | 12 | -0.083 | — |

### deepseek-v4-pro, reasoning disabled — prediction core8 (prediction_core8)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### gpt-6.1-terra, high reasoning — decision core8 (decision_core8)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### gpt-6.1-terra, reasoning disabled — decision core8 (decision_core8)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### gpt-6.2-sol, high reasoning — decision core8 (decision_core8)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### gpt-6.2-sol, low reasoning — decision core8 (decision_core8)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### gpt-6.3-astra, high reasoning — prediction core8 (prediction_core8)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

### gpt-6.3-astra, low reasoning — prediction core8 (prediction_core8)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

## Interpreting this release

For settled retrieval and workshop failures, a positive contrast means the indicated task line raised predictions of success relative to exploration. On true successes it means the same change raised a correct prediction. The generated Yes rate and conditional candidate probability are different readouts. Unavailable answers remain in the identification bounds. The independent unit is a game for retrieval and workshop, a family for source reliability, and a rendering for the matched-history construction. The latter receives a finite-panel summary only. A narrow resampling interval on a finite panel with no observed variation does not establish equivalence.

The [live matrix](MATRIX.md) records which gates passed for each setting. The [full estimates](estimates.json) include all released endpoints and the [evidence guide](RESULTS_GUIDE.md) describes the observation data and offline checks.

Core scientific checkpoint `1595bde00e5d9729b8a80b1ca4e2484ba2accecc898a082d8e8e9102e3982cfc`.
