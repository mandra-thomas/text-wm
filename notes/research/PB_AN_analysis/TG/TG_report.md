# TG automatic report

commit dd65cc0b92706c189b13aa91dc67e5b52274f1c1; plan full; written 2026-12-15T00:15:56

| Test | n | estimate | 95% | 90% | Holm p | margin | reading |
|---|---|---|---|---|---|---|---|
| Q1 | 16 | -0.079 | -0.131 to -0.028 | -0.122 to -0.037 | 0.01505801797551425 | 0.1 | seeds disagree in sign; difference (negative) |
| P2 | 16 | +0.079 | +0.007 to +0.152 | +0.020 to +0.139 | 0.055411230998123034 | 0.16 | seeds disagree in sign; no difference |
| Q3 | 16 | +0.007 | +0.001 to +0.013 | +0.002 to +0.012 | 0.055411230998123034 | 0.02 | seeds disagree in sign; no difference |
| MC1 | 16 | +0.892 | +0.847 to +0.938 | +0.855 to +0.930 | 5.581145425714096e-17 | 0.1 | difference (positive) |
| MC2 | 16 | +1.502 | +1.425 to +1.578 | +1.439 to +1.564 | 5.590810015210033e-17 | 0.16 | difference (positive) |
| S_Q1 | 27 | -0.016 | -0.059 to +0.027 | -0.052 to +0.019 | 0.4425738111740451 | 0.1 | seeds disagree in sign; no difference |
| S_MC1 | 27 | +0.701 | +0.673 to +0.730 | +0.677 to +0.725 | 2.4528259950746506e-27 | 0.1 | difference (positive) |
| Q3a | 16 | +0.172 | +0.162 to +0.182 | +0.164 to +0.180 | 3.164609963934058e-16 | 0.02 | difference (positive) |
| Q3b | 16 | +0.239 | +0.231 to +0.247 | +0.232 to +0.246 | 1.560301370268494e-19 | 0.02 | difference (positive) |

## Joint readings

- association_vs_goal_relevance: the goal-irrelevant coupling is learned to a larger fraction (not predicted) (scratch symmetry check passed)
- weighting: inverse-propensity weighting brings the net average task dependence to that of the model trained on uncoupled data in the same world, within the margin; how much of the remaining dependence is legitimate and how much inappropriate is not separated
- weighted_vs_uncoupled_off_policy: for an actor that chooses without layout knowledge the weighted model is as accurate as the model trained on uncoupled data, within the margin
- evaluation_reference_crossover: crossover shown (descriptive)

## Status

182 runs done and competent; scratch|xp1|2: not competent; scratch|xp1|15: not competent; scratch|xp1|19: not competent; scratch|rp1|19: not competent
