# What changes when prerequisites come first?

A crafting agent can try the final recipe immediately, or start by gathering and crafting the ingredients it needs. We checked how ordering changes cost in two settings. One follows a proposer through entire games without any model. The other uses archived model scores to choose **one** action from a fixed menu and measures its cost assuming optimal continuation. The second setting cannot tell us how a scored policy would behave throughout an episode.

## Reproduce both checks

Use Python 3.10 or newer and NumPy. Run the following from this directory with assertions enabled.

```sh
python -B verify.py
```

The command uses the files in this folder and writes no results into the checkout. The original aggregate calculations used Python 3.14.3 and NumPy 2.4.6.

## Whole games without a verifier

The [paired records](order_only/paired.csv) cover 60 development games, ten for each combination of recipe depth (two, three or four) and inventory display (explicit or inferred from history). The native proposer lists unfinished crafts from the goal down, then missing raw materials. It skips actions that have failed since the last success. Prerequisite-first sorts those same candidates by decreasing distance from the target in the visible recipe graph, preserving native order for ties. Both policies take the first proposal.

Both finished all 60 games. Native order took 16.93 interactions on average. Prerequisite-first took 5.72, reaching the shortest path every time. The mean saving was **11.22 interactions** with a paired 95% percentile interval of 10.62 to 11.82. The [estimator](order_only/reproduce.py) resamples ten paired games per cell, with 20,000 replicates and seed 24122473.

Why is the saving so consistent? These chains have no competing uses for an ingredient. Once a dependency is satisfied, an action toward the target makes irreversible progress. Native order repeatedly tries blocked parent recipes. In this particular generator there is always a useful candidate and the deepest one is feasible. A verifier cannot shorten the prerequisite-first path further.

The [state enumeration](order_only/chain_check.py) checks 491 distinct nonterminal states and 1,776 transitions over the five possible target-chain shapes. Every admissible path finishes within the corresponding cap of 14, 22 or 32 interactions. Native order reaches the maximum, prerequisite-first the minimum. This result concerns candidates returned by this proposer. An unrestricted agent could repeat a failing action indefinitely.

| Depth | Games | Minimum interactions | Maximum interactions |
|---|---:|---:|---:|
| 2 | 20 | 4 | 9 |
| 3 | 6 | 5 | 12 |
| 3 | 14 | 6 | 18 |
| 4 | 11 | 7 | 22 |
| 4 | 9 | 8 | 30 |

The [standalone simulator](order_only/simulate.py) reconstructs each chain shape from the recorded depth and minimum. These identify whether the second ingredient of the first craft is already present. It consumes ingredients and executes both orders, then compares the resulting lengths and success flags with all 60 rows. This verifies the path costs conditional on the recorded shapes. The anonymous rows do not regenerate the original seed draw, names or prompts. See the [public generator and proposer](../../calibration_decisions_2026-12-25/orders/) for the underlying environment.

## Fixed menus with a verifier

The exploratory replay covers 552 five-action menus across 81 previously examined games. Each menu is scored with the actual objective shown to the verifier and with it omitted. The proposer knows the objective in both cases. The first action strictly above the relevant score cutoff wins. If all fail, the first proposal wins. Each prompt has a separate cutoff chosen to pass at most 10% of failed candidates on 18 calibration games. The cost is extra interactions compared with an optimal choice. We average within games, then give each game equal weight.

Order gain means native cost minus prerequisite-first cost. A positive number favors prerequisite-first. The differential gain subtracts the gain under omission from the gain with the objective shown. Intervals below are pointwise 95% game-bootstrap intervals. The first three columns keep the original cutoffs fixed. The last column also resamples calibration games and refits both cutoffs.

| Model | Gain under omission | Gain with objective shown | Differential gain | Refit interval for differential gain |
|---|---|---|---|---|
| Qwen3.5-9B | 0.0661 [0.0162, 0.1150] | 0.1108 [0.0742, 0.1476] | 0.0447 [0.0016, 0.0889] | [−0.0051, 0.1029] |
| Gemma 4 31B IT | −0.0419 [−0.1067, 0.0208] | −0.0313 [−0.0963, 0.0325] | 0.0106 [−0.0039, 0.0260] | [−0.0118, 0.0240] |

For Qwen, moving prerequisites first lowered the estimated cost in both prompt conditions. Most of the differential gain came from menus where some action passed (0.0399), with a smaller contribution when all were rejected (0.0047). The fixed-cutoff lower limit is close enough to zero to change sign across finite resamples. The refit interval leaves the difference between prompt conditions unresolved. For Gemma, both order gains have negative point estimates and intervals crossing zero. With prerequisite-first held fixed, showing the objective changed estimated cost by −0.0227 [−0.0630, 0.0170] for Qwen and −0.0068 [−0.0150, 0.0001] for Gemma. Neither comparison establishes a direction.

The [numerical results](ordering/results.json) retain fixed-cutoff contrast distributions and aggregate interval brackets, including alternative fallback and cutoff choices. The [replay functions](ordering/replay.py) document the original menu computation. Repeating that computation or fitting fresh cutoffs requires the authorized menu scores, calibration panel and parent game summaries. The public checks reproduce the contrast means from unlinked frequencies and check interval arithmetic, including 48 calibration-refit intervals. They cannot reconstruct the underlying calibration draws from the brackets. See the [field guide and bootstrap checks](ordering/README.md) for the distinction between the original and recomputed intervals.
