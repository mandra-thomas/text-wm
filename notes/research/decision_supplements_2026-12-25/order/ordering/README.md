# Prerequisite-first ordering on fixed menus

These files support the exploratory comparison on 552 menus in 81 previously examined games. The outcome is extra interactions for one action followed by optimal continuation. A lower cost is better. The replay does not follow a policy to its next state.

## Offline checks

Use Python 3.10 or later with NumPy. The reference run used Python 3.14.3 and NumPy 2.4.6. From this directory run

```sh
python check.py
python bootstrap_limit.py
```

The first command tests strict passage, stable ties, the maximum path rule for shared ingredients, first-proposal and highest-score fallback, all 120 orders and the equality of the two ways of computing the interaction. It checks the mean, leave-one-game-out range and interval interpolation against the released numerical summaries. It also resamples every single-metric frequency table. The second command uses numerical convolution to calculate the limiting bootstrap quantiles of the main native and prerequisite-first statistics and the alternative-policy interactions. Both commands work without network access or research data.

The release provides frequencies for each game mean or paired game contrast separately. Each entry gives a value rounded to 14 decimal places and the number of games at that value. All pairing for a contrast was done within game before aggregation. There are no game keys, links across tables, raw scores, prompts, actions or calibration records. Use the distribution of the desired contrast directly. Joining separately sorted arms by row would create false pairs.

The original run sampled 81 games with replacement 20,000 times using NumPy PCG64 seed 2026122419. Every arm shared the same game indices. Each statistic gives the original pointwise 95% percentile interval and the two adjacent aggregate order statistics at each limit, using linear interpolation. The offline frequency tables preserve the empirical distribution of each contrast. Sorting those tables changes which games a finite pseudorandom sample selects. Monte Carlo endpoints therefore vary, even with the recorded seed. For the Qwen differential benefit the original interval was 0.001587 to 0.088865, the sorted-table sample gave −0.000040 to 0.090501, and numerical convolution gives 0.000877 to 0.089624. Interpret the lower endpoint as very close to zero.

Convolution recovers the discrete rational grid of integer losses averaged within each game. The bootstrap mean is the sum of 81 independent draws from that distribution divided by 81. The program raises the discrete Fourier transform of the probability masses to the 81st power and inverts it, padding beyond the greatest possible sum. It checks total mass and the recovered expectation and reports the first value at or above each target cumulative probability. This avoids simulation noise for the reported fixed-cutoff checks.

## Reading results.json

The model keys separate Qwen3.5-9B and Gemma 4 31B IT. Each condition has menu counts, game-weighted metrics and their uncertainty. The primary order comparison also has game and recipe-depth concentration summaries.

| Field | Meaning |
|---|---|
| main | Separate 10% cutoffs, first passing action or first proposal |
| best | Same cutoffs, first passing action or highest score on rejection of every action |
| shared | Omission cutoff applied to both prompts, first proposal on fallback |
| shared_best | Omission cutoff applied to both prompts, highest score on fallback |
| N, P, U | Native, prerequisite-first and uniform order |
| A, B | Actual objective shown and omitted, respectively |
| NA, PB and analogous pairs | Mean action cost under the indicated order and prompt |
| delta | Shown cost less omitted cost within each order |
| G | Native cost less prerequisite-first cost within each prompt |
| D | Shown order gain less omitted order gain |
| pass, reject | Contributions when any candidate passed or all failed, retaining all menus in the denominator |
| unverified | Cost of taking the first proposal without checking a score |
| verification_gain | Unverified cost less verified cost under the same order |
| paired_D_changes | Main interaction less each alternative interaction, paired within game |
| concentration | Sign counts across games, largest absolute contribution and mean by recipe depth |
| calibration | Joint uncertainty from independent resampling of evaluation and calibration games |
| calibration_stratified | Same calculation with calibration games drawn within the six observation-mode and depth strata |

A cost tie includes unchanged selections. The count of changed equal-cost selections excludes those unchanged cases. Passing-order changes concern the entire subsequence of passing candidates. The first-passer count concerns the winner only. A change of default means the first proposal changed even if the fallback did not fire.
