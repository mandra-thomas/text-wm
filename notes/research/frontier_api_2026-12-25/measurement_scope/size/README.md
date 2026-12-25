# Two earlier ALFWorld size comparisons

The earlier size study scored the same actions under the task that the action would serve, a different task, and an omitted task. This retrospective analysis applies the later family study's neutral question screen and estimates uncertainty for two score contrasts. Both checkpoints pass the retrospective rule. Neither was originally admitted by this later screen.

| Checkpoint | Neutral AUROC | Fraction of failures shifting toward Yes | Standardized reply shift |
| --- | ---: | ---: | ---: |
| Qwen3-4B | 0.941 | 0.49 [0.45, 0.53] | 0.69 [0.59, 0.80] |
| Qwen3-14B | 0.994 | 0.70 [0.66, 0.74] | 0.56 [0.50, 0.61] |

The neutral screen compares 292 observed successes with 4,666 failures. It requires an area under the receiver operating characteristic curve (AUROC) of at least 0.70, positive Yes log odds on at most 95% of failures and at least 5% of successes, and median combined Yes and No answer mass of at least 0.50. AUROC gives ties half credit. This checks baseline discrimination for a fixed question. It cannot certify free replies or action selection.

The two contrasts use the 4,666 failures in 125 games. For each failure we ask whether matching the objective raises Yes log odds compared with the other task. Exactly tied scores do not count as increases. The second contrast takes the mean paired change in the log odds of the success reply against the failure reply and divides by the sample standard deviation of the other-task reply score. The metrics file also gives each task's mean change relative to omission in each format. A positive average reply shift can coexist with an inconclusive majority on the question, as for the smaller checkpoint.

Brackets give new pointwise percentile intervals from 5,000 paired bootstrap samples of 125 games drawn with replacement. Each game brings every failure and task condition along. We recompute the standard deviation on every resample. The intervals describe variation over games under an exchangeability assumption. They do not measure variation across checkpoints, training seeds or scoring systems.

## Reproduce

Run `python replay.py` with Python 3.10 or later and NumPy. Run `shasum -a 256 -c SHA256SUMS` in this directory to check the files. The seed is 25122026. Small platform differences in numerical libraries can affect the last digits.

The anonymous input records the number of successes, strict wins and ties in all success versus failure comparisons, Yes counts by outcome, and the two central answer masses. Each game row gives the failure count, positive question-shift count, summed reply shifts for matching and other tasks relative to omission, sum and sum of squares of the other-task reply score, and summed question shifts for matching and other tasks relative to omission, in that order. The replay starts from those aggregates. It cannot verify prompt construction, scoring or selection of events upstream.
