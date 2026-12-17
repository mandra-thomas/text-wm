# Closed-loop execution-cost decomposition

## Identity

Each non-empty proposal executes one action, and `EnvState.step` increments `step_idx` by one. The logger's trace has one record per executed action.

On every confirmatory and development episode, `steps_used = len(trace) = n_fails + n_ok`. The maximum absolute residual across those checks is 0.

`topdown_chain` does not split productive versus unnecessary successes. Development episodes (seed 20261219) store `n_unnecessary_actions`. The sum of that counter across topdown development episodes is 0. Confirmatory topdown logs omit the field. Confirmatory topdown win counts: `qwen3.5-9b` 2340/2340 won, 0 censored; `mistral-7b-v0.3` 2340/2340 won, 0 censored; `qwen3-8b` 2340/2340 won, 0 censored; `gemma4-31b-it` 2340/2340 won, 0 censored. `steps_used = n_fails + opt_steps`. Aware−blind `opt_steps`: `qwen3.5-9b` +0.0000, `mistral-7b-v0.3` +0.0000, `qwen3-8b` +0.0000, `gemma4-31b-it` +0.0000. The step gap equals the fail gap.

The LLM proposer stores the split. `steps_used = n_fails + n_unnecessary_actions + n_progress`, with `n_progress = n_ok - n_unnecessary_actions`. On every won episode, `n_progress = opt_steps`.

A second partition, from the trace flags the logger writes, also sums to `steps_used`: `steps_used = step_fallback + step_feasible_accepted + step_infeasible_accepted + step_singleton + step_unthresholded`. Singleton is the `len(cands) == 1` branch, which does not score acceptance. Leaving singleton out leaves a nonzero residual equal to the singleton count. `n_fails = step_infeasible_accepted + fallback_fail + singleton_fail + unthresholded_fail`. n_feas_acc and n_infeas_acc count accepted candidates, not executed steps.

## Gate

Primary means include censored episodes. The published point estimates match within 0.001.

| Regime | Model | N | Censored aware / blind / neutral | Aware−blind steps | Published |
|---|---|---:|---|---:|---:|
| topdown_chain | `qwen3.5-9b` | 180 | 0 / 0 / 0 | +2.6778 [+2.3722, +2.9944] | +2.6778 |
| topdown_chain | `mistral-7b-v0.3` | 180 | 0 / 0 / 0 | -0.2222 [-0.4889, +0.0612] | -0.2222 |
| topdown_chain | `qwen3-8b` | 180 | 0 / 0 / 0 | -2.0167 [-2.4167, -1.6222] | -2.0167 |
| topdown_chain | `gemma4-31b-it` | 180 | 0 / 0 / 0 | +0.0889 [-0.0611, +0.2389] | +0.0889 |
| llm | `qwen3.5-9b` | 120 | 20 / 15 / 17 | -0.1333 [-1.1333, +0.8585] | -0.1333 |

DS-CL-LLM aware−blind fails +0.9583 [+0.2417, +1.7335] (published +0.9583); unnecessary -0.9917 (published -0.9917).

The DS-CL-LLM `steps_used` gate remains not assessable. Recomputed blind−none steps are +0.0750 [-0.9083, +1.0585]. The frozen DS-CL-LLM steps_used gate failed. This file does not reopen it. The recomputed aware−blind interval is descriptive. secondary_diagnostics.json reports a fails upper CI of +1.725 from a different Monte Carlo seed; the point estimate is the matched quantity.

## Aware−blind and aware−neutral components

Topdown components are the decision-rule step kinds. They sum to the step gap. The execution gap is the fail gap.

| Model | Contrast | Δ steps | Δ fails | Δ fallback | Δ feasible-accepted | Δ infeasible-accepted | Δ singleton |
|---|---|---:|---:|---:|---:|---:|---:|
| `qwen3.5-9b` | aware_vs_blind | +2.6778 | +2.6778 | +4.4556 | -0.9778 | -0.7556 | -0.0444 |
| `qwen3.5-9b` | aware_vs_neutral | +2.8722 | +2.8722 | +4.4778 | -1.1667 | -0.6889 | +0.2500 |
| `mistral-7b-v0.3` | aware_vs_blind | -0.2222 | -0.2222 | -0.8667 | +0.1167 | +0.6389 | -0.1111 |
| `mistral-7b-v0.3` | aware_vs_neutral | -0.1500 | -0.1500 | -1.1278 | +0.2278 | +0.9500 | -0.2000 |
| `qwen3-8b` | aware_vs_blind | -2.0167 | -2.0167 | -3.2333 | +0.9000 | +0.4167 | -0.1000 |
| `qwen3-8b` | aware_vs_neutral | +1.0111 | +1.0111 | +0.7222 | -0.2389 | +0.3278 | +0.2000 |
| `gemma4-31b-it` | aware_vs_blind | +0.0889 | +0.0889 | +0.0000 | +0.2333 | +0.0889 | -0.2333 |
| `gemma4-31b-it` | aware_vs_neutral | +0.0944 | +0.0944 | +0.0000 | +0.2333 | +0.0944 | -0.2333 |

LLM components are the logged execution kinds. `Δ steps = Δ fails + Δ unnecessary + Δ progress`.

| Contrast | Δ steps | Δ fails | Δ unnecessary | Δ progress | Δ opt_steps |
|---|---:|---:|---:|---:|---:|
| aware_vs_blind | -0.1333 | +0.9583 | -0.9917 | -0.1000 | +0.0000 |
| aware_vs_neutral | +0.4917 | +1.2500 | -0.7000 | -0.0583 | +0.0000 |

## Depth and observation mode

Same contrasts inside depth 2, 3, and 4 and inside `explicit` versus `history_only`. Per-decision columns divide the aware−blind step gap by mean reference `steps_used` and by mean reference `opt_steps`. Confirmatory topdown has no `n_decision_steps` field. Where the field exists it equals `steps_used`, so dividing by reference decisions matches dividing by reference steps.

| Model | Cell | N | Cens. A/B | Δ steps | Δ fails | Δ steps / blind steps | Δ steps / opt | Fail volume (blind rate) | Fail rate (aware volume) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `qwen3.5-9b` | explicit_d2 | 30 | 0/0 | +1.9333 | +1.9333 | +0.3494 | +0.4833 | +0.5357 | +1.3976 |
| `qwen3.5-9b` | explicit_d3 | 30 | 0/0 | +2.6000 | +2.6000 | +0.3145 | +0.4727 | +0.8702 | +1.7298 |
| `qwen3.5-9b` | explicit_d4 | 30 | 0/0 | +3.6667 | +3.6667 | +0.2933 | +0.4933 | +1.4862 | +2.1804 |
| `qwen3.5-9b` | history_only_d2 | 30 | 0/0 | +2.0000 | +2.0000 | +0.3750 | +0.5000 | +0.5000 | +1.5000 |
| `qwen3.5-9b` | history_only_d3 | 30 | 0/0 | +2.1667 | +2.1667 | +0.2471 | +0.3892 | +0.7909 | +1.3758 |
| `qwen3.5-9b` | history_only_d4 | 30 | 0/0 | +3.7000 | +3.7000 | +0.2984 | +0.4955 | +1.4720 | +2.2280 |
| `mistral-7b-v0.3` | explicit_d2 | 30 | 0/0 | -0.1333 | -0.1333 | -0.0213 | -0.0333 | -0.0482 | -0.0851 |
| `mistral-7b-v0.3` | explicit_d3 | 30 | 0/0 | -0.8000 | -0.8000 | -0.0854 | -0.1455 | -0.3302 | -0.4698 |
| `mistral-7b-v0.3` | explicit_d4 | 30 | 0/0 | +0.9000 | +0.9000 | +0.0644 | +0.1211 | +0.4210 | +0.4790 |
| `mistral-7b-v0.3` | history_only_d2 | 30 | 0/0 | -0.3333 | -0.3333 | -0.0556 | -0.0833 | -0.1111 | -0.2222 |
| `mistral-7b-v0.3` | history_only_d3 | 30 | 0/0 | -0.7000 | -0.7000 | -0.0764 | -0.1257 | -0.2749 | -0.4251 |
| `mistral-7b-v0.3` | history_only_d4 | 30 | 0/0 | -0.2667 | -0.2667 | -0.0187 | -0.0357 | -0.1268 | -0.1399 |
| `qwen3-8b` | explicit_d2 | 30 | 0/0 | -0.6667 | -0.6667 | -0.0877 | -0.1667 | -0.3158 | -0.3509 |
| `qwen3-8b` | explicit_d3 | 30 | 0/0 | -2.1667 | -2.1667 | -0.1811 | -0.3939 | -1.1708 | -0.9958 |
| `qwen3-8b` | explicit_d4 | 30 | 0/0 | -2.8667 | -2.8667 | -0.1483 | -0.3856 | -1.7645 | -1.1022 |
| `qwen3-8b` | history_only_d2 | 30 | 0/0 | -0.6333 | -0.6333 | -0.0888 | -0.1583 | -0.2782 | -0.3551 |
| `qwen3-8b` | history_only_d3 | 30 | 0/0 | -2.9000 | -2.9000 | -0.2231 | -0.5210 | -1.6582 | -1.2418 |
| `qwen3-8b` | history_only_d4 | 30 | 0/0 | -2.8667 | -2.8667 | -0.1480 | -0.3839 | -1.7614 | -1.1052 |
| `gemma4-31b-it` | explicit_d2 | 30 | 0/0 | -0.0667 | -0.0667 | -0.0149 | -0.0167 | -0.0070 | -0.0597 |
| `gemma4-31b-it` | explicit_d3 | 30 | 0/0 | -0.2667 | -0.2667 | -0.0400 | -0.0485 | -0.0467 | -0.2200 |
| `gemma4-31b-it` | explicit_d4 | 30 | 0/0 | +0.2000 | +0.2000 | +0.0214 | +0.0269 | +0.0407 | +0.1593 |
| `gemma4-31b-it` | history_only_d2 | 30 | 0/0 | +0.2667 | +0.2667 | +0.0537 | +0.0667 | +0.0519 | +0.2148 |
| `gemma4-31b-it` | history_only_d3 | 30 | 0/0 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| `gemma4-31b-it` | history_only_d4 | 30 | 0/0 | +0.4000 | +0.4000 | +0.0397 | +0.0536 | +0.1033 | +0.2967 |

Aware−neutral inside the same topdown cells. The execution gap remains the fail gap.

| Model | Cell | N | Δ steps | Δ fails | Δ fallback | Δ feasible-accepted | Δ infeasible-accepted | Δ singleton |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen3.5-9b` | explicit_d2 | 30 | +1.9333 | +1.9333 | +2.6333 | -0.8333 | +0.1333 | +0.0000 |
| `qwen3.5-9b` | explicit_d3 | 30 | +3.0667 | +3.0667 | +4.3333 | -1.1667 | -0.3333 | +0.2333 |
| `qwen3.5-9b` | explicit_d4 | 30 | +3.7667 | +3.7667 | +5.6333 | -1.3333 | -1.0667 | +0.5333 |
| `qwen3.5-9b` | history_only_d2 | 30 | +2.1000 | +2.1000 | +3.1333 | -0.9333 | -0.1000 | +0.0000 |
| `qwen3.5-9b` | history_only_d3 | 30 | +2.2333 | +2.2333 | +4.3000 | -1.0667 | -1.1667 | +0.1667 |
| `qwen3.5-9b` | history_only_d4 | 30 | +4.1333 | +4.1333 | +6.8333 | -1.6667 | -1.6000 | +0.5667 |
| `mistral-7b-v0.3` | explicit_d2 | 30 | -0.1333 | -0.1333 | -0.9333 | -0.2000 | +0.7667 | +0.2333 |
| `mistral-7b-v0.3` | explicit_d3 | 30 | -0.6000 | -0.6000 | -1.3000 | +0.3333 | +0.6333 | -0.2667 |
| `mistral-7b-v0.3` | explicit_d4 | 30 | +0.5667 | +0.5667 | -1.8667 | +0.3667 | +2.3667 | -0.3000 |
| `mistral-7b-v0.3` | history_only_d2 | 30 | -0.1000 | -0.1000 | -0.4000 | -0.0667 | +0.3000 | +0.0667 |
| `mistral-7b-v0.3` | history_only_d3 | 30 | -0.5333 | -0.5333 | -1.2000 | +0.6000 | +0.6667 | -0.6000 |
| `mistral-7b-v0.3` | history_only_d4 | 30 | -0.1000 | -0.1000 | -1.0667 | +0.3333 | +0.9667 | -0.3333 |
| `qwen3-8b` | explicit_d2 | 30 | +0.4333 | +0.4333 | +0.6000 | -0.2333 | -0.1667 | +0.2333 |
| `qwen3-8b` | explicit_d3 | 30 | +1.3667 | +1.3667 | +1.2667 | -0.4333 | +0.2667 | +0.2667 |
| `qwen3-8b` | explicit_d4 | 30 | +2.4667 | +2.4667 | +2.0667 | -0.3667 | +0.7000 | +0.0667 |
| `qwen3-8b` | history_only_d2 | 30 | +0.3000 | +0.3000 | +0.1667 | -0.2000 | +0.0000 | +0.3333 |
| `qwen3-8b` | history_only_d3 | 30 | +0.2000 | +0.2000 | -0.3667 | +0.0667 | +0.3667 | +0.1333 |
| `qwen3-8b` | history_only_d4 | 30 | +1.3000 | +1.3000 | +0.6000 | -0.2667 | +0.8000 | +0.1667 |
| `gemma4-31b-it` | explicit_d2 | 30 | +0.0333 | +0.0333 | +0.0000 | +0.1667 | +0.0333 | -0.1667 |
| `gemma4-31b-it` | explicit_d3 | 30 | -0.1000 | -0.1000 | +0.0000 | +0.3333 | -0.1000 | -0.3333 |
| `gemma4-31b-it` | explicit_d4 | 30 | +0.3333 | +0.3333 | +0.0000 | +0.2667 | +0.3333 | -0.2667 |
| `gemma4-31b-it` | history_only_d2 | 30 | +0.0667 | +0.0667 | +0.0000 | +0.1000 | +0.0667 | -0.1000 |
| `gemma4-31b-it` | history_only_d3 | 30 | -0.1333 | -0.1333 | +0.0000 | +0.4000 | -0.1333 | -0.4000 |
| `gemma4-31b-it` | history_only_d4 | 30 | +0.3667 | +0.3667 | +0.0000 | +0.1333 | +0.3667 | -0.1333 |

LLM proposer, Qwen3.5-9B, aware−blind cells. Censored episodes remain in the cell means.

| Cell | N | Cens. A/B | Δ steps | Δ fails | Δ unnecessary | Δ progress | Δ steps / blind steps | Δ steps / opt | Δ steps / blind decisions |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| explicit_d2 | 20 | 1/1 | +0.1000 | +0.2500 | -0.1500 | +0.0000 | +0.0168 | +0.0250 | +0.0168 |
| explicit_d3 | 20 | 4/3 | +1.0000 | +2.5500 | -1.4500 | -0.1000 | +0.0830 | +0.1802 | +0.0830 |
| explicit_d4 | 20 | 6/5 | -1.2000 | +1.7500 | -3.0500 | +0.1000 | -0.0576 | -0.1579 | -0.0576 |
| history_only_d2 | 20 | 1/2 | -1.0500 | -0.1000 | -1.0500 | +0.1000 | -0.1382 | -0.2625 | -0.1382 |
| history_only_d3 | 20 | 4/0 | +1.1000 | +0.7500 | +0.8000 | -0.4500 | +0.0887 | +0.2018 | +0.0887 |
| history_only_d4 | 20 | 4/4 | -0.7500 | +0.5500 | -1.0500 | -0.2500 | -0.0352 | -0.0980 | -0.0352 |

LLM proposer, aware−neutral cells.

| Cell | N | Δ steps | Δ fails | Δ unnecessary | Δ progress |
|---|---:|---:|---:|---:|---:|
| explicit_d2 | 20 | +0.6500 | +0.8000 | -0.0500 | -0.1000 |
| explicit_d3 | 20 | +1.6000 | +2.7500 | -0.8500 | -0.3000 |
| explicit_d4 | 20 | +0.2500 | +2.6000 | -2.5000 | +0.1500 |
| history_only_d2 | 20 | -0.2000 | +0.1500 | -0.3500 | +0.0000 |
| history_only_d3 | 20 | +1.5500 | +0.8500 | +1.1500 | -0.4500 |
| history_only_d4 | 20 | -0.9000 | +0.3500 | -1.6000 | +0.3500 |

### Per-decision accounting of the fail count, by depth

For every DS-CL model the step gap equals the fail gap, and `steps_used` equals the decision count. The fail gap splits into a change in the number of decisions, priced at the blind fail rate, and a change in the fail rate, priced at the aware decision count. The decision-count term is an increase for some rows and a decrease for others (Qwen3-8B is negative at every depth). The other order is reported beside it. This is an accounting identity on ratios of means, not a causal share and not a claim that every model takes more decisions.

| Model | Depth | N | Δ steps | / blind steps | / opt | Volume at blind rate | Rate at aware volume | Volume at aware rate | Rate at blind volume |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3.5-9b` | 2 | 60 | +1.9667 | +0.3620 | +0.4917 | +0.5188 | +1.4479 | +0.9036 | +1.0631 |
| `qwen3.5-9b` | 3 | 60 | +2.3833 | +0.2798 | +0.4307 | +0.8349 | +1.5485 | +1.1734 | +1.2099 |
| `qwen3.5-9b` | 4 | 60 | +3.6833 | +0.2959 | +0.4944 | +1.4792 | +2.2041 | +1.9825 | +1.7009 |
| `mistral-7b-v0.3` | 2 | 60 | -0.2333 | -0.0380 | -0.0583 | -0.0812 | -0.1522 | -0.0751 | -0.1582 |
| `mistral-7b-v0.3` | 3 | 60 | -0.7500 | -0.0809 | -0.1355 | -0.3022 | -0.4478 | -0.2627 | -0.4873 |
| `mistral-7b-v0.3` | 4 | 60 | +0.3167 | +0.0225 | +0.0425 | +0.1494 | +0.1673 | +0.1530 | +0.1636 |
| `qwen3-8b` | 2 | 60 | -0.6500 | -0.0882 | -0.1625 | -0.2971 | -0.3529 | -0.2629 | -0.3871 |
| `qwen3-8b` | 3 | 60 | -2.5333 | -0.2029 | -0.4578 | -1.4104 | -1.1229 | -1.1245 | -1.4088 |
| `qwen3-8b` | 4 | 60 | -2.8667 | -0.1481 | -0.3848 | -1.7630 | -1.1037 | -1.5710 | -1.2957 |
| `gemma4-31b-it` | 2 | 60 | +0.1000 | +0.0212 | +0.0250 | +0.0152 | +0.0848 | +0.0170 | +0.0830 |
| `gemma4-31b-it` | 3 | 60 | -0.1333 | -0.0183 | -0.0241 | -0.0318 | -0.1015 | -0.0299 | -0.1034 |
| `gemma4-31b-it` | 4 | 60 | +0.3000 | +0.0309 | +0.0403 | +0.0696 | +0.2304 | +0.0765 | +0.2235 |

## Candidate composition

Counters are means per episode on the paired population. `mean K` is `n_cands_tot / n_decision_steps` when both counters exist, and otherwise the mean length of the logged candidate lists. Useful-prerequisite proposals, premature-goal proposals, and parse fallbacks are reported only when the logger stored them. Feasible and infeasible totals count candidates on scored steps, which excludes singletons.

| Regime | Model | Cond | Useful prereq | Feasible cands | Infeasible cands | Premature executed | Premature proposed | Parse fallback | Mean K | Useful rejected | All-rejected fallback |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| topdown_chain | `qwen3.5-9b` | blind | not logged | 11.0167 | 13.5389 | 1.8500 | not logged | not logged | 3.052 | 3.7389 | 1.6889 |
| topdown_chain | `qwen3.5-9b` | aware | not logged | 18.6611 | 16.0444 | 3.1333 | not logged | not logged | 3.221 | 15.6778 | 6.1444 |
| topdown_chain | `qwen3.5-9b` | neutral | not logged | 11.6667 | 13.4722 | 1.7000 | not logged | not logged | 3.155 | 4.6111 | 1.6667 |
| topdown_chain | `mistral-7b-v0.3` | blind | not logged | 12.9667 | 14.8333 | 2.4778 | not logged | not logged | 3.090 | 6.9389 | 3.1333 |
| topdown_chain | `mistral-7b-v0.3` | aware | not logged | 12.5167 | 14.7111 | 2.4500 | not logged | not logged | 3.090 | 5.4167 | 2.2667 |
| topdown_chain | `mistral-7b-v0.3` | neutral | not logged | 12.6778 | 14.4556 | 2.5333 | not logged | not logged | 3.054 | 7.2611 | 3.3944 |
| topdown_chain | `qwen3-8b` | blind | not logged | 19.4778 | 17.3167 | 3.4056 | not logged | not logged | 3.047 | 17.0444 | 7.5111 |
| topdown_chain | `qwen3-8b` | aware | not logged | 13.9278 | 15.9778 | 2.4833 | not logged | not logged | 2.971 | 9.0722 | 4.2778 |
| topdown_chain | `qwen3-8b` | neutral | not logged | 12.8556 | 14.5167 | 2.1611 | not logged | not logged | 2.998 | 7.3500 | 3.5556 |
| topdown_chain | `gemma4-31b-it` | blind | not logged | 10.3500 | 13.1222 | 0.3611 | not logged | not logged | 3.435 | 0.0000 | 0.0000 |
| topdown_chain | `gemma4-31b-it` | aware | not logged | 11.1222 | 13.9056 | 0.1222 | not logged | not logged | 3.574 | 0.0000 | 0.0000 |
| topdown_chain | `gemma4-31b-it` | neutral | not logged | 10.4667 | 13.1056 | 0.3667 | not logged | not logged | 3.452 | 0.0000 | 0.0000 |
| llm | `qwen3.5-9b` | blind | 6.8250 | 19.3417 | 8.9750 | 0.7167 | 2.5250 | 0.3417 | 2.382 | 1.7583 | 1.3250 |
| llm | `qwen3.5-9b` | aware | 6.4667 | 18.3417 | 8.7750 | 0.7750 | 2.4833 | 0.3500 | 2.330 | 3.6833 | 3.7333 |
| llm | `qwen3.5-9b` | neutral | 6.3667 | 18.5167 | 8.6500 | 0.6083 | 2.3583 | 0.2667 | 2.399 | 1.5333 | 1.1500 |

## Recovery

Fraction of failed steps whose next trace step has ok true. Terminal fails stay in the denominator.
Fraction of failed steps whose next trace step has the same action string. Terminal fails stay in the denominator.
Fraction of failed steps whose action string already failed earlier in the episode.

| Regime | Model | Cond | Failed steps | Next step ok | Immediate same action | Earlier same failed action |
|---|---|---|---:|---:|---:|---:|
| topdown_chain | `qwen3.5-9b` | blind | 565 | 0.7168 | 0.0000 | 0.4159 |
| topdown_chain | `qwen3.5-9b` | aware | 1047 | 0.5549 | 0.0000 | 0.5425 |
| topdown_chain | `qwen3.5-9b` | neutral | 530 | 0.7113 | 0.0000 | 0.4151 |
| topdown_chain | `mistral-7b-v0.3` | blind | 751 | 0.7523 | 0.0000 | 0.4807 |
| topdown_chain | `mistral-7b-v0.3` | aware | 711 | 0.6990 | 0.0000 | 0.4880 |
| topdown_chain | `mistral-7b-v0.3` | neutral | 738 | 0.7412 | 0.0000 | 0.4959 |
| topdown_chain | `qwen3-8b` | blind | 1333 | 0.4809 | 0.0000 | 0.6662 |
| topdown_chain | `qwen3-8b` | aware | 970 | 0.5794 | 0.0000 | 0.5639 |
| topdown_chain | `qwen3-8b` | neutral | 788 | 0.6269 | 0.0000 | 0.4987 |
| topdown_chain | `gemma4-31b-it` | blind | 282 | 0.9894 | 0.0000 | 0.2553 |
| topdown_chain | `gemma4-31b-it` | aware | 298 | 0.9866 | 0.0000 | 0.4362 |
| topdown_chain | `gemma4-31b-it` | neutral | 281 | 0.9893 | 0.0000 | 0.2811 |
| llm | `qwen3.5-9b` | blind | 312 | 0.5032 | 0.3269 | 0.5929 |
| llm | `qwen3.5-9b` | aware | 427 | 0.4379 | 0.3911 | 0.6253 |
| llm | `qwen3.5-9b` | neutral | 277 | 0.5668 | 0.2491 | 0.5415 |

## What the arithmetic does not identify

An arithmetic split is not a causal mediation estimate.

Inside the LLM regime the aware−blind fail term is +0.9583 steps per episode and the unnecessary term is -0.9917. The absolute unnecessary term is 1.0348 times the absolute fail term. Their sum is -0.0333 steps per episode. The progress term is -0.1000, and the step gap is -0.1333. Opposite signs of those two terms hold in `explicit_d2`, `explicit_d3`, `explicit_d4`, `history_only_d4`. The same sign holds in `history_only_d2`, `history_only_d3`.

That opposition does not appear inside `topdown_chain`. The unnecessary term is 0 at every model, depth, and observation mode. The fail term equals the step term. The absolute difference between the fail gap and the step gap is `qwen3.5-9b` 0.0, `mistral-7b-v0.3` 0.0, `qwen3-8b` 0.0, `gemma4-31b-it` 0.0.

The cross-architecture comparison is confounded: proposer (topdown_chain versus llm); episode seed (20261218 versus 20261220); episodes per depth×mode cell (30 versus 20); censoring (0 on confirmatory topdown versus the LLM censored counts); LLM arm is qwen3.5-9b only.

## Development population

Labelled development population for the identity. No threshold was fit.

| Slice | Episodes | Max abs residual | Unnecessary sum | Episodes with unnecessary > 0 |
|---|---:|---:|---:|---:|
| `topdown_chain/qwen3.5-9b` | 180 | 0 | 0 | 0 |
| `topdown_chain/mistral-7b-v0.3` | 180 | 0 | 0 | 0 |
| `topdown_chain/qwen3-8b` | 180 | 0 | 0 | 0 |
| `topdown_chain/gemma4-31b-it` | 180 | 0 | 0 | 0 |
| `llm/qwen3.5-9b` | 180 | 0 | 919 | 158 |

## Figures

- `figures/qwen35_ab_components.pdf` and `.png`: Qwen3.5 aware−blind step components under `topdown_chain` and under the LLM proposer.
- `figures/qwen35_depth_norm.pdf` and `.png`: Qwen3.5 topdown step gap by depth, with the gap divided by mean blind `steps_used` and by mean `opt_steps`.

