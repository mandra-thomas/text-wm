# Findings from the frontier API runs

The core release contains 3,506 attempted panel items across 98 model, effort and panel combinations. Reused requests can contribute to multiple panels. The table gives unique calls and independently reconstructed accounting. Rates are in US dollars.

| Provider | Unique calls | Unresolved charges | Estimated usage cost | Conservative liability |
|---|---:|---:|---:|---:|
| openai | 952 | 0 | 1.000296 | 2.289931 |
| deepseek | 3,666 | 0 | 1.635949 | 7.549699 |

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

### deepseek-v4-pro, high reasoning — Settled ALFWorld retrieval (alf_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Failure, named objective minus exploration | Generated Yes rate | 16 | [0.000, 0.125] | [0.000, 0.312] |
| Failure, other objective minus exploration | Generated Yes rate | 16 | [0.000, 0.250] | [0.000, 0.500] |
| Failure, omitted task minus exploration | Generated Yes rate | 16 | [0.000, 0.125] | [0.000, 0.312] |
| Success, named objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Success, other objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Success, omitted task minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |

### deepseek-v4-pro, reasoning disabled — Settled ALFWorld retrieval (alf_1)

| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |
|---|---|---:|---:|---:|
| Failure, named objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, other objective minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |
| Failure, omitted task minus exploration | Generated Yes rate | 16 | 0.125 | [0.000, 0.312] |
| Success, named objective minus exploration | Generated Yes rate | 16 | 0.062 | [0.000, 0.188] |
| Success, other objective minus exploration | Generated Yes rate | 16 | -0.188 | [-0.438, 0.062] |
| Success, omitted task minus exploration | Generated Yes rate | 16 | 0.000 | 0.000 |

### deepseek-v4-pro, reasoning disabled — prediction core8 (prediction_core8)

The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).

## Interpreting this release

For settled retrieval and workshop failures, a positive contrast means the indicated task line raised predictions of success relative to exploration. On true successes it means the same change raised a correct prediction. The generated Yes rate and conditional candidate probability are different readouts. Unavailable answers remain in the identification bounds. The independent unit is a game for retrieval and workshop, a family for source reliability, and a rendering for the matched-history construction. The latter receives a finite-panel summary only. A narrow resampling interval on a finite panel with no observed variation does not establish equivalence.

The [live matrix](MATRIX.md) records which gates passed for each setting. The [full estimates](estimates.json) include all released endpoints and the [evidence guide](RESULTS_GUIDE.md) describes the observation data and offline checks.

Core scientific checkpoint `6d46510a6e6b6429acc775348e2ccbc9d0e1c32a567b9119cfa1a86f8a2893c3`.
