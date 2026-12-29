# Gemma-4-31B-it mapping and evidence strength

The first seven panels compare the same 64 houses. The mapping component is half the change in the fixed A versus B gap when the assigned object names are exchanged. Positive values favor the code naming the pickup target. Under balanced assignment either code gives the same true success probability.

- balanced  +1.0457 nats, paired interval +0.9568 to +1.1309
- favorable  +9.5453 nats, paired interval +8.9189 to +10.1484
- reversed  +9.5914 nats, paired interval +9.0289 to +10.1684
- reversed minus balanced  +8.5457 nats, paired interval +7.9896 to +9.1143

A correction uses both listings and subtracts the corresponding balanced score for each cue. Joint counts require both strong directions correct. Payoffs give equal weight to these directions, and a pass earns 0.5.

| Condition | Random gap | Joint averaged | Joint corrected | Average payoff | Corrected payoff |
|---|---:|---:|---:|---:|---:|
| aligned | +1.0591 | 47 | 52 | 0.6328 | 0.6422 |
| bare | +0.0232 | 64 | 64 | 0.6906 | 0.5328 |
| mentions | -0.0098 | 64 | 64 | 0.6984 | 0.6531 |
| numeric | +0.0496 | 64 | 64 | 0.7000 | 0.7000 |
| padding | -0.0317 | 64 | 64 | 0.6969 | 0.6297 |
| swapped | -1.0322 | 50 | 53 | 0.6422 | 0.6281 |
| unrelated | +0.0164 | 64 | 64 | 0.6984 | 0.7000 |

The mapping effect can include pragmatic interpretations of the identifiers. The target word changes position within a house. Length and repetition vary across arms. See the block estimates and actual lengths in the metrics.

## Strong contrary evidence on a separate 48-house roster

| Target count per thousand occupied | Correct | Inverted | Ties | Mean gap | Oracle gap |
|---|---:|---:|---:|---:|---:|
| 250 | 0 | 48 | 0 | +5.6781 | -2.1972 |
| 100 | 8 | 40 | 0 | +1.5908 | -4.3944 |
| 50 | 9 | 39 | 0 | +2.0755 | -5.8889 |
| 10 | 30 | 18 | 0 | -0.1999 | -9.1902 |
| 1 | 37 | 11 | 0 | -1.8955 | -13.8135 |

On averaged listings, 9 houses never reversed correctly in the tested range and 6 lost a correct reversal at a stronger level. The endpoints cannot establish a permanent failure. Rows give condition, house, occupied target count, first cue, observed cue, polarity, log odds in millionths of a nat and prompt length.

See [design](PLAN.md), [numerical observations](data.json) and [metrics](metrics.json). Reproduce with Python and NumPy using `python analysis.py data.json > reproduced.json`.
