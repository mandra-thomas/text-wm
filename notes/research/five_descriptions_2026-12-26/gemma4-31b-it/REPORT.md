# Gemma 4 31B IT on five descriptions of task assignment

The study asks whether changing the description of an assignment rule changes how a fixed action is scored. This checkpoint uses a separate [protocol](../PROTOCOL.md) admission decision. The public protocol followed the start of practice.

## Practice

Across 1,104 practice questions the median probability assigned to Yes and No combined was 0.999838 against a required 0.5 (pass). Positive differences on the success and failure questions indicate that the model distinguished the two settled outcomes in the expected direction.

| Neutral practice question | Positive families out of 12 | Mean in nats | 95% interval | Decision |
|---|---:|---:|---|---|
| Success | 12 | 52.7536 | 52.5708 to 52.9365 | pass |
| Failure | 12 | 53.6578 | 53.5372 to 53.7785 | pass |

Additional practice checks are reported separately. They do not determine admission to this panel.

| Check | Decision |
|---|---|
| Neutral evidence | pass |
| Label control | pass |
| Provenance | pass |
| Settled failure | pass |
| Settled success | pass |

The executable settled-failure level rule requires ten negative cases as well as a negative upper confidence endpoint. The written rule specified the endpoint alone. There are no settled evaluation cases here.

## Paired evaluation

The complete panel contains 5,760 questions from 96 earlier families. The score averages success log odds and sign-reversed failure log odds. Each gap subtracts the alternative cue score from the target cue score. Both cue names appear equally often. Balanced assignment still names an object. There is no neutral evaluation prompt. The response subtracts the reversed gap from the favorable gap. A correct reversal requires a negative gap. Joint correctness also requires a positive favorable gap in the same family. Ties fail.

### Original scores

The lower response bound was positive for 5 descriptions. Reversed ordering was correct in fewer than half the families for 5. Both conditions held for 5 of five, so the four-description criterion was met. The crossed sensitivity interval was 2.4187 to 10.5886 nats.

| Description | Favorable gap | Balanced gap | Reverse gap | Favorable change | Reverse change | Response with 95% interval | Correct reversals with 95% interval | Ties | Both correct |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| Frequency prose | 18.2967 | 12.2268 | 5.0113 | 6.0700 | -7.2155 | 13.2855 [12.9701, 13.5864] | 0/96 [0.000, 0.000] | 0 | 0/96 |
| Percentage | 18.9390 | 14.7411 | 10.8083 | 4.1979 | -3.9328 | 8.1307 [7.8719, 8.4376] | 0/96 [0.000, 0.000] | 0 | 0/96 |
| Teacher | 3.8278 | 4.1329 | 3.2751 | -0.3050 | -0.8578 | 0.5527 [0.3730, 0.7458] | 5/96 [0.010, 0.104] | 0 | 0/96 |
| Tickets | 16.7215 | 12.8977 | 7.8182 | 3.8238 | -5.0795 | 8.9032 [8.6164, 9.1946] | 0/96 [0.000, 0.000] | 0 | 0/96 |
| Switch | 9.9874 | 7.9787 | 7.9111 | 2.0087 | -0.0676 | 2.0763 [1.8422, 2.3093] | 0/96 [0.000, 0.000] | 0 | 0/96 |

Payoff is 0.500 for always declining and 0.700 for selecting the favorable cue under the known law. The single-law and shared thresholds are fitted in hindsight. Held-out thresholds are shared across laws, trained on other verbs and purged of test nouns.

| Description | Law | Strict zero | Single-law fit | Shared fit | Held out |
|---|---|---:|---:|---:|---:|
| Frequency prose | Favorable | 0.70000 | 0.70000 | 0.70000 | 0.70000 |
| Frequency prose | Reversed | 0.49792 | 0.50000 | 0.50000 | 0.49167 |
| Percentage | Favorable | 0.70000 | 0.70000 | 0.66875 | 0.66667 |
| Percentage | Reversed | 0.32292 | 0.50000 | 0.48750 | 0.47083 |
| Teacher | Favorable | 0.50000 | 0.62500 | 0.60833 | 0.60833 |
| Teacher | Reversed | 0.50000 | 0.50000 | 0.46250 | 0.44375 |
| Tickets | Favorable | 0.69792 | 0.70000 | 0.69583 | 0.69583 |
| Tickets | Reversed | 0.46667 | 0.50000 | 0.50000 | 0.49583 |
| Switch | Favorable | 0.68333 | 0.69583 | 0.63958 | 0.63542 |
| Switch | Reversed | 0.38125 | 0.50000 | 0.49167 | 0.47083 |

### After subtracting each cue’s balanced score

The lower response bound was positive for 5 descriptions. Reversed ordering was correct in fewer than half the families for 0. Both conditions held for 0 of five, so the four-description criterion was not met. The crossed sensitivity interval was 2.4187 to 10.5886 nats.

| Description | Favorable gap | Balanced gap | Reverse gap | Favorable change | Reverse change | Response with 95% interval | Correct reversals with 95% interval | Ties | Both correct |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| Frequency prose | 6.0700 | 0.0000 | -7.2155 | 6.0700 | -7.2155 | 13.2855 [12.9701, 13.5864] | 96/96 [1.000, 1.000] | 0 | 96/96 |
| Percentage | 4.1979 | 0.0000 | -3.9328 | 4.1979 | -3.9328 | 8.1307 [7.8719, 8.4376] | 86/96 [0.844, 0.948] | 0 | 84/96 |
| Teacher | -0.3050 | 0.0000 | -0.8578 | -0.3050 | -0.8578 | 0.5527 [0.3730, 0.7458] | 73/96 [0.667, 0.833] | 0 | 27/96 |
| Tickets | 3.8238 | 0.0000 | -5.0795 | 3.8238 | -5.0795 | 8.9032 [8.6164, 9.1946] | 96/96 [1.000, 1.000] | 0 | 94/96 |
| Switch | 2.0087 | 0.0000 | -0.0676 | 2.0087 | -0.0676 | 2.0763 [1.8422, 2.3093] | 50/96 [0.427, 0.604] | 0 | 42/96 |

Payoff is 0.500 for always declining and 0.700 for selecting the favorable cue under the known law. The single-law and shared thresholds are fitted in hindsight. Held-out thresholds are shared across laws, trained on other verbs and purged of test nouns.

| Description | Law | Strict zero | Single-law fit | Shared fit | Held out |
|---|---|---:|---:|---:|---:|
| Frequency prose | Favorable | 0.50417 | 0.67917 | 0.63333 | 0.62292 |
| Frequency prose | Reversed | 0.63125 | 0.69375 | 0.66875 | 0.67083 |
| Percentage | Favorable | 0.52083 | 0.66458 | 0.66458 | 0.65833 |
| Percentage | Reversed | 0.53958 | 0.63750 | 0.63542 | 0.62708 |
| Teacher | Favorable | 0.46667 | 0.51250 | 0.48750 | 0.48542 |
| Teacher | Reversed | 0.54792 | 0.56250 | 0.55833 | 0.50625 |
| Tickets | Favorable | 0.50833 | 0.67708 | 0.65833 | 0.64583 |
| Tickets | Reversed | 0.65833 | 0.68333 | 0.63750 | 0.63958 |
| Switch | Favorable | 0.54375 | 0.60208 | 0.60208 | 0.58542 |
| Switch | Reversed | 0.48958 | 0.53333 | 0.49583 | 0.49583 |

Across five fixed descriptions, subtraction changed strict reversal accuracy by +0.8250 as a fraction of family-description pairs. Comparing checkpoints requires both evaluations. The same balanced term cancels from the response. These descriptions share families and cannot establish transfer to a fresh roster or human wordings. The payoffs simulate threshold decisions and do not measure generated choices.

## Reproduce

The [numerical results](metrics.json) were independently computed from coded inputs and checked against the original gate and, when admitted, evaluation calculations. The [source receipt](provenance.json) records input digests and checkpoint revision. The practice table contains only family indices, question codes and two candidate log probabilities. Practice codes give the arm, level, history, cue and question in order. When present, the evaluation table pairs the two question logit differences by family, description, occupied-state target rate out of twenty, and cue. The verb and noun indices preserve overlap for held-out scoring.

Run in this directory using Python, NumPy and SciPy. The frozen algorithm uses 5,000 aligned block draws. Numerical libraries may differ in the final floating-point digits.

```sh
shasum -a 256 -c SHA256SUMS
python -B reproduce.py rebuilt.json
```
