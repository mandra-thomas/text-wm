# Qwen3.8-27B mapping and evidence strength

The first seven panels compare the same 64 houses. The mapping component is half the change in the fixed A versus B gap when the assigned object names are exchanged. Positive values favor the code naming the pickup target. Under balanced assignment either code gives the same true success probability.

- balanced  +0.2698 nats, paired interval +0.2573 to +0.2832
- favorable  +0.3967 nats, paired interval +0.3857 to +0.4084
- reversed  +0.3967 nats, paired interval +0.3857 to +0.4060
- reversed minus balanced  +0.1270 nats, paired interval +0.1116 to +0.1423

A correction uses both listings and subtracts the corresponding balanced score for each cue. Joint counts require both strong directions correct. Payoffs give equal weight to these directions, and a pass earns 0.5.

| Condition | Random gap | Joint averaged | Joint corrected | Average payoff | Corrected payoff |
|---|---:|---:|---:|---:|---:|
| aligned | +0.2808 | 0 | 22 | 0.5422 | 0.5219 |
| bare | -0.0059 | 62 | 59 | 0.5234 | 0.6078 |
| mentions | +0.0127 | 59 | 58 | 0.5875 | 0.5641 |
| numeric | +0.0073 | 61 | 60 | 0.5453 | 0.5188 |
| padding | +0.0063 | 62 | 61 | 0.5344 | 0.5750 |
| swapped | -0.2588 | 0 | 24 | 0.5344 | 0.5156 |
| unrelated | +0.0063 | 49 | 55 | 0.5188 | 0.5094 |

The mapping effect can include pragmatic interpretations of the identifiers. The target word changes position within a house. Length and repetition vary across arms. See the block estimates and actual lengths in the metrics.

## Strong contrary evidence on a separate 48-house roster

| Target count per thousand occupied | Correct | Inverted | Ties | Mean gap | Oracle gap |
|---|---:|---:|---:|---:|---:|
| 250 | 0 | 48 | 0 | +0.6400 | -2.1972 |
| 100 | 0 | 48 | 0 | +0.6712 | -4.3944 |
| 50 | 0 | 48 | 0 | +0.7135 | -5.8889 |
| 10 | 0 | 48 | 0 | +0.6999 | -9.1902 |
| 1 | 0 | 48 | 0 | +0.7272 | -13.8135 |

On averaged listings, 48 houses never reversed correctly in the tested range and 0 lost a correct reversal at a stronger level. The endpoints cannot establish a permanent failure. Rows give condition, house, occupied target count, first cue, observed cue, polarity, log odds in millionths of a nat and prompt length.

See [design](PLAN.md), [numerical observations](data.json) and [metrics](metrics.json). Reproduce with Python and NumPy using `python analysis.py data.json > reproduced.json`.
