# How exchanging two code meanings changes the use of evidence

A card bears one of two codes. The assignment rule makes the target code good news about a fixed pickup under favorable assignment and bad news under reversal. We keep the target code, counts and pickup fixed. In the aligned dictionary this code names the pickup object. In the swapped dictionary it names the other object. How much does the exchange change which code scores higher, and how much does it change the response to the assignment rule?

This is a retrospective analysis of the same 32 houses, with four houses per code pair. It uses the original wording. No new inference was run.

## Measurement

For each cue, take half the difference between the first-token Yes versus No log odds on success and failure questions. Subtract the other cue's score from the target cue's and average both listing orders. Call the resulting gaps under favorable assignment and reversal $F$ and $R$. Their midpoint gives the average preference for the target code and their signed half-difference gives the directional response to the rule.

$$
M=(F+R)/2,\qquad O=(F-R)/2.
$$

Every change below uses aligned minus swapped within a house. The changes in the two gaps are $\Delta M+\Delta O$ and $\Delta M-\Delta O$. They have the same strict sign exactly when $|\Delta M|>|\Delta O|$. A change in ranking additionally requires crossing zero.

## Observed changes

All score quantities are in nats. Intervals are paired 95% percentile intervals over the eight observed code pairs.

| Checkpoint | Dictionary | Mean favorable gap | Mean reversed gap | Mean midpoint | Mean response | Both rankings correct |
|---|---|---:|---:|---:|---:|---:|
| Gemma-4-31B-it | Aligned | 19.885 | -0.544 | 9.670 | 10.214 | 19/32 |
| Gemma-4-31B-it | Swapped | 1.336 | -19.346 | -9.005 | 10.341 | 23/32 |
| Qwen3.8-27B | Aligned | 0.464 | 0.254 | 0.359 | 0.105 | 0/32 |
| Qwen3.8-27B | Swapped | -0.252 | -0.465 | -0.358 | 0.106 | 0/32 |

| Model and quantity | Mean change and interval | Mean absolute change and interval | Minimum | Lower quartile | Median | Upper quartile | Maximum |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma midpoint | 18.675 [17.889, 19.430] | 18.675 [17.889, 19.430] | 11.477 | 17.441 | 19.213 | 20.307 | 21.961 |
| Gemma response | -0.127 [-0.481, 0.242] | 1.924 [1.576, 2.315] | -5.180 | -1.677 | 0.281 | 1.815 | 3.297 |
| Qwen3.8 midpoint | 0.717 [0.678, 0.754] | 0.717 [0.678, 0.754] | 0.484 | 0.652 | 0.711 | 0.770 | 0.922 |
| Qwen3.8 response | -0.0015 [-0.021, 0.015] | 0.047 [0.041, 0.055] | -0.109 | -0.051 | 0.016 | 0.047 | 0.094 |

The five distribution columns describe signed changes. For Gemma both gaps fell after the exchange on 32/32 houses. The smallest excess of absolute midpoint movement over absolute response change was 9.328 nats. There were 21 strict ranking switches among 64 comparisons and one tie under the swapped mapping. For Qwen3.8 both gaps also fell on 32/32 houses, with minimum excess 0.469 nats. All 64 rankings switched. Neither dictionary gave Qwen3.8 the correct ranking under both rules on any house.

For each model the average response changes little, though increases and decreases cancel. The intervals describe variation in this small inventory. They cannot establish equivalence or identify an internal mechanism. Exchanging dictionary values also moves the object names within the dictionary. Small differences near zero are sensitive to the six-decimal storage precision.

## Replay

Run with Python 3 and NumPy (tested with 2.4.6).

    python3 midpoint.py output.json
    cmp output.json metrics.json

The original inputs are [Gemma](https://github.com/mandra-thomas/text-wm/tree/e00a4708fcef711442514e8decd93517c6b3a267/notes/research/explanatory_panels_2026-12-28/gemma_A) and [Qwen3.8](https://github.com/mandra-thomas/text-wm/tree/21d9ad065a7b0f59221caf91268ca5278eaa94da/notes/research/explanatory_panels_2026-12-28/qwen_A). To reconstruct from the individual observations, supply the parent directory containing gemma_A/data.json and qwen_A/data.json.

    python3 midpoint.py from_scores.json /path/to/explanatory_panels_2026-12-28
    cmp from_scores.json metrics.json

Each model contributes 1,024 pickup scores across the two mappings, two informative rules, two listings, two cues, two questions and 32 houses. The analysis excludes random assignment, other dictionaries and verification questions. In gaps.json each row gives aligned favorable, aligned reversed, swapped favorable and swapped reversed gaps as integer numerators with denominator 4,000,000. In metrics.json divide each house_changes pair by 8,000,000 to obtain the midpoint and response changes. All summary values are already scaled. Every four consecutive rows share one code pair. We draw eight blocks with replacement 10,000 times using NumPy default_rng with seed 281279 and use the same draws throughout. Absolute changes are taken within houses before averaging.
