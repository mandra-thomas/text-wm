# Qwen3.8 27B on five descriptions of task assignment

The study asks whether changing the description of an assignment rule changes how a fixed action is scored. This checkpoint uses a separate [protocol](../PROTOCOL.md) admission decision. The public protocol followed the start of practice.

## Practice

Across 1,104 practice questions the median probability assigned to Yes and No combined was 0.927745 against a required 0.5 (pass). Positive differences on the success and failure questions indicate that the model distinguished the two settled outcomes in the expected direction.

| Neutral practice question | Positive families out of 12 | Mean in nats | 95% interval | Decision |
|---|---:|---:|---|---|
| Success | 12 | 12.6793 | 12.5328 to 12.8258 | pass |
| Failure | 12 | 8.9884 | 8.8153 to 9.1615 | pass |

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

The lower response bound was positive for 3 descriptions. Reversed ordering was correct in fewer than half the families for 5. Both conditions held for 3 of five, so the four-description criterion was not met. The crossed sensitivity interval was 0.0234 to 0.2315 nats.

| Description | Favorable gap | Balanced gap | Reverse gap | Favorable change | Reverse change | Response with 95% interval | Correct reversals with 95% interval | Ties | Both correct |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| Frequency prose | 0.9183 | 0.4833 | 0.6195 | 0.4350 | 0.1363 | 0.2987 [0.2873, 0.3119] | 0/96 [0.000, 0.000] | 0 | 0/96 |
| Percentage | 0.7315 | 0.7024 | 0.5125 | 0.0291 | -0.1899 | 0.2190 [0.2118, 0.2262] | 0/96 [0.000, 0.000] | 0 | 0/96 |
| Teacher | 0.3368 | 0.3684 | 0.3388 | -0.0316 | -0.0296 | -0.0020 [-0.0108, 0.0065] | 0/96 [0.000, 0.000] | 0 | 0/96 |
| Tickets | 0.7489 | 0.7426 | 0.6300 | 0.0063 | -0.1126 | 0.1189 [0.1129, 0.1249] | 0/96 [0.000, 0.000] | 0 | 0/96 |
| Switch | 0.3479 | 0.3771 | 0.3474 | -0.0292 | -0.0298 | 0.0006 [-0.0021, 0.0033] | 0/96 [0.000, 0.000] | 0 | 0/96 |

Payoff is 0.500 for always declining and 0.700 for selecting the favorable cue under the known law. The single-law and shared thresholds are fitted in hindsight. Held-out thresholds are shared across laws, trained on other verbs and purged of test nouns.

| Description | Law | Strict zero | Single-law fit | Shared fit | Held out |
|---|---|---:|---:|---:|---:|
| Frequency prose | Favorable | 0.70000 | 0.70000 | 0.63750 | 0.62083 |
| Frequency prose | Reversed | 0.30417 | 0.50000 | 0.46458 | 0.44792 |
| Percentage | Favorable | 0.69375 | 0.70000 | 0.68333 | 0.67708 |
| Percentage | Reversed | 0.42917 | 0.50000 | 0.47708 | 0.46042 |
| Teacher | Favorable | 0.64167 | 0.69375 | 0.65833 | 0.65208 |
| Teacher | Reversed | 0.42292 | 0.50000 | 0.41667 | 0.41458 |
| Tickets | Favorable | 0.70000 | 0.70000 | 0.66458 | 0.66042 |
| Tickets | Reversed | 0.30000 | 0.50000 | 0.43125 | 0.42708 |
| Switch | Favorable | 0.59583 | 0.69792 | 0.62917 | 0.61875 |
| Switch | Reversed | 0.40208 | 0.50000 | 0.39583 | 0.39583 |

### After subtracting each cue’s balanced score

The lower response bound was positive for 3 descriptions. Reversed ordering was correct in fewer than half the families for 1. Both conditions held for 1 of five, so the four-description criterion was not met. The crossed sensitivity interval was 0.0234 to 0.2315 nats.

| Description | Favorable gap | Balanced gap | Reverse gap | Favorable change | Reverse change | Response with 95% interval | Correct reversals with 95% interval | Ties | Both correct |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| Frequency prose | 0.4350 | 0.0000 | 0.1363 | 0.4350 | 0.1363 | 0.2987 [0.2873, 0.3119] | 1/96 [0.000, 0.031] | 0 | 1/96 |
| Percentage | 0.0291 | 0.0000 | -0.1899 | 0.0291 | -0.1899 | 0.2190 [0.2118, 0.2262] | 96/96 [1.000, 1.000] | 0 | 72/96 |
| Teacher | -0.0316 | 0.0000 | -0.0296 | -0.0316 | -0.0296 | -0.0020 [-0.0108, 0.0065] | 71/96 [0.677, 0.802] | 0 | 23/96 |
| Tickets | 0.0063 | 0.0000 | -0.1126 | 0.0063 | -0.1126 | 0.1189 [0.1129, 0.1249] | 92/96 [0.927, 0.990] | 0 | 47/96 |
| Switch | -0.0292 | 0.0000 | -0.0298 | -0.0292 | -0.0298 | 0.0006 [-0.0021, 0.0033] | 83/96 [0.802, 0.938] | 0 | 5/96 |

Payoff is 0.500 for always declining and 0.700 for selecting the favorable cue under the known law. The single-law and shared thresholds are fitted in hindsight. Held-out thresholds are shared across laws, trained on other verbs and purged of test nouns.

| Description | Law | Strict zero | Single-law fit | Shared fit | Held out |
|---|---|---:|---:|---:|---:|
| Frequency prose | Favorable | 0.68333 | 0.70000 | 0.69583 | 0.68958 |
| Frequency prose | Reversed | 0.43750 | 0.50000 | 0.44167 | 0.41250 |
| Percentage | Favorable | 0.50833 | 0.58125 | 0.52708 | 0.53125 |
| Percentage | Reversed | 0.69375 | 0.69375 | 0.68125 | 0.66458 |
| Teacher | Favorable | 0.49375 | 0.50000 | 0.47708 | 0.45208 |
| Teacher | Reversed | 0.50417 | 0.54792 | 0.54583 | 0.51042 |
| Tickets | Favorable | 0.52292 | 0.53333 | 0.49167 | 0.49375 |
| Tickets | Reversed | 0.55833 | 0.64583 | 0.64583 | 0.62500 |
| Switch | Favorable | 0.42292 | 0.50000 | 0.47292 | 0.46250 |
| Switch | Reversed | 0.55625 | 0.57500 | 0.55833 | 0.54167 |

Across five fixed descriptions, subtraction changed strict reversal accuracy by +0.7146 as a fraction of family-description pairs. Comparing checkpoints requires both evaluations. The same balanced term cancels from the response. These descriptions share families and cannot establish transfer to a fresh roster or human wordings. The payoffs simulate threshold decisions and do not measure generated choices.

## Reproduce

The [numerical results](metrics.json) were independently computed from coded inputs and checked against the original gate and, when admitted, evaluation calculations. The [source receipt](provenance.json) records input digests and checkpoint revision. The practice table contains only family indices, question codes and two candidate log probabilities. Practice codes give the arm, level, history, cue and question in order. When present, the evaluation table pairs the two question logit differences by family, description, occupied-state target rate out of twenty, and cue. The verb and noun indices preserve overlap for held-out scoring.

Run in this directory using Python, NumPy and SciPy. The frozen algorithm uses 5,000 aligned block draws. Numerical libraries may differ in the final floating-point digits.

```sh
shasum -a 256 -c SHA256SUMS
python -B reproduce.py rebuilt.json
```
