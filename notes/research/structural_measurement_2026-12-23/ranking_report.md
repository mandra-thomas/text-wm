# Crafting decisions when action rankings change or stay fixed

**Exploratory reuse of the deterministic workshop.** A verifier scored five proposed actions. We changed the instruction from neutral exploration to either the actual craft goal or an alternative craft goal, holding the actual objective and simulator outcomes fixed. Each line below compares one of those instructions with neutral. A working action succeeds immediately, even if it makes no progress toward the actual goal.

Across 81 permitted games, all 552 logged menus had both working and failing proposals and at least two working proposals. No single-label menus were excluded. There were 3,312 comparisons of a working action with a failing action and 5,520 comparisons of any two actions. We give each pair equal weight within its set. Each menu gets one vote for decision outcomes. Every model passed the archived gates. Qualification under task omission does not establish neutral competence. Mistral and Qwen3.5 had been selected on earlier effects.

## Two questions with different denominators

A mixed pair is correct if its working action scores strictly higher. **Turnover** counts pairs that switch correctness. The planner scans in the original proposal order and accepts the first score strictly above the model’s neutral development cutoff targeting ten percent false positives. If none qualify, it picks the first proposal. **Preserved-order harm** counts menus where a working choice becomes a failure while every pair keeps its sign, including ties. The primary joint rate uses all 552 menus. The last column instead conditions on harm.

Rates are percentages. Brackets give approximate simultaneous 95 percent normal intervals over 16 primary estimates using 4,000 common game bootstrap draws. The reference of five percentage points describes scale only. Sparse means the interval was withheld for fewer than five games supporting an outcome. Normal bands can be unreliable near boundaries. Ignore excursions outside the probability range.

| Model and task | Switched pairs | Turnover | Games with switches | Preserved harms | Joint rate | Games with preserved harms | Share of harms |
|---|---:|---:|---:|---:|---:|---:|---:|
| mistral-7b-v0.3 true | 737 | 22.25 [19.45, 25.05] | 81 | 3 | 0.54 (sparse) | 3 | 4.35 |
| mistral-7b-v0.3 alternative | 743 | 22.43 [19.03, 25.84] | 81 | 5 | 0.91 [-0.24, 2.06] | 5 | 5.26 |
| qwen3-8b true | 268 | 8.09 [6.21, 9.98] | 76 | 20 | 3.62 [1.39, 5.86] | 19 | 23.81 |
| qwen3-8b alternative | 389 | 11.75 [9.68, 13.81] | 78 | 24 | 4.35 [2.11, 6.58] | 24 | 20.00 |
| qwen3.5-9b true | 359 | 10.84 [8.31, 13.37] | 77 | 13 | 2.36 [0.11, 4.60] | 10 | 23.21 |
| qwen3.5-9b alternative | 409 | 12.35 [9.11, 15.59] | 77 | 12 | 2.17 [0.33, 4.02] | 11 | 17.14 |
| gemma4-31b-it true | 2 | 0.06 (sparse) | 2 | 2 | 0.36 (sparse) | 2 | 25.00 |
| gemma4-31b-it alternative | 1 | 0.03 (sparse) | 1 | 14 | 2.54 [0.47, 4.60] | 12 | 56.00 |

Both tasks put turnover above the five-point reference throughout the bands for Mistral and both Qwens. Gemma had one neutral nonwin, so correction had almost no opportunity. Its two true-task switches were in different games and canceled in the mean. Its one alternative-task switch lost a win. The sparse observations do not establish invariance. Both Qwen3-8B joint bands span five points. Every other available joint band ends below five points.

## What an average hides

The next table uses percentages of all mixed pairs. A corruption loses a strict win and a correction gains one. Their sum is turnover. Correction minus corruption gives the task change in discrimination, shown in percentage points with a pointwise percentile 95 percent interval. The last column counts menus where unchanged strict win totals conceal opposing switches.

| Model and task | Neutral wins | Nonwins | Neutral | Task | Lost | Gained | Net change | Offset within menu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mistral-7b-v0.3 true | 2304 | 1008 | 69.57 | 74.91 | 8.45 | 13.80 | 5.34 [3.05, 7.75] | 59 |
| mistral-7b-v0.3 alternative | 2304 | 1008 | 69.57 | 72.13 | 9.93 | 12.50 | 2.57 [0.15, 5.09] | 43 |
| qwen3-8b true | 2523 | 789 | 76.18 | 75.39 | 4.44 | 3.65 | -0.79 [-1.99, 0.57] | 7 |
| qwen3-8b alternative | 2523 | 789 | 76.18 | 71.26 | 8.33 | 3.41 | -4.92 [-6.16, -3.59] | 19 |
| qwen3.5-9b true | 3078 | 234 | 92.93 | 86.08 | 8.85 | 1.99 | -6.85 [-8.75, -5.06] | 7 |
| qwen3.5-9b alternative | 3078 | 234 | 92.93 | 83.48 | 10.90 | 1.45 | -9.45 [-11.78, -7.31] | 12 |
| gemma4-31b-it true | 3311 | 1 | 99.97 | 99.97 | 0.03 | 0.03 | 0.00 (sparse) | 0 |
| gemma4-31b-it alternative | 3311 | 1 | 99.97 | 99.94 | 0.03 | 0.00 | -0.03 (sparse) | 0 |

Qwen3-8B under the true task shows the distinction clearly. It lost 147 wins and gained 121. Its net change and interval lie inside the descriptive five-point band, while turnover exceeds it. Mistral and Qwen3-8B under the alternative task also have net estimates inside that band, with intervals extending outside. Both Qwen3.5 estimates show larger net losses. These comparisons do not test equivalence.

An earlier exploratory marker ranked menus by the change in their average mixed-pair credit, counting ties as half. Its support required a working neutral choice. The table restricts attention to that support and asks what happened when the marker stayed unchanged. The final columns count menus within that unchanged subset.

| Model and task | Neutral successes | Unchanged credit | Harms there | Sign changed | Reversal | Turnover | Lost and gained | Harms with both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mistral-7b-v0.3 true | 373 | 166 | 20 | 35 | 35 | 35 | 35 | 9 |
| mistral-7b-v0.3 alternative | 373 | 143 | 26 | 23 | 23 | 23 | 23 | 8 |
| qwen3-8b true | 447 | 293 | 54 | 3 | 3 | 3 | 3 | 1 |
| qwen3-8b alternative | 447 | 245 | 53 | 13 | 13 | 13 | 13 | 5 |
| qwen3.5-9b true | 467 | 303 | 24 | 6 | 6 | 6 | 6 | 2 |
| qwen3.5-9b alternative | 467 | 294 | 27 | 5 | 5 | 5 | 5 | 2 |
| gemma4-31b-it true | 487 | 487 | 8 | 0 | 0 | 0 | 0 | 0 |
| gemma4-31b-it alternative | 487 | 487 | 25 | 0 | 0 | 0 | 0 | 0 |

For Gemma every mixed sign stayed fixed on this support. Its few switches were outside that support. Ordering among actions with the same feasibility can still change, including which working action has the highest score. For Mistral, unchanged credit sometimes hid reversals within the same menu.

## Ordering and the chooser

All percentages in the first three columns use all 5,520 pairs. A tie transition moves into or out of a tie. Top sets include all working actions attaining the highest score among working actions. This diagnostic uses simulator labels. The deployed planner scans the proposals without this information.

| Model and task | Agree | Reverse | Tie transition | Equal top sets | Partial overlap | Disjoint | Tied neutral | Tied task | Change if unique, percent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mistral-7b-v0.3 true | 75.98 | 23.91 | 0.11 | 356 | 1 | 195 | 0 | 1 | 35.39 |
| mistral-7b-v0.3 alternative | 75.89 | 24.00 | 0.11 | 359 | 1 | 192 | 0 | 1 | 34.85 |
| qwen3-8b true | 88.37 | 11.56 | 0.07 | 418 | 0 | 134 | 0 | 0 | 24.28 |
| qwen3-8b alternative | 86.00 | 13.97 | 0.04 | 398 | 0 | 154 | 0 | 0 | 27.90 |
| qwen3.5-9b true | 85.04 | 14.44 | 0.53 | 377 | 9 | 166 | 7 | 3 | 30.44 |
| qwen3.5-9b alternative | 85.11 | 14.44 | 0.45 | 387 | 13 | 152 | 7 | 6 | 28.20 |
| gemma4-31b-it true | 95.05 | 4.73 | 0.22 | 458 | 6 | 88 | 5 | 1 | 16.12 |
| gemma4-31b-it alternative | 96.20 | 3.51 | 0.29 | 481 | 7 | 64 | 5 | 2 | 11.74 |

All 552 menus per comparison had some score change. None was an exactly common additive shift at archived resolution. Thus every preserved ordering here involves unequal changes. The following counts distinguish those cases from menus with changed ordering. The final column counts changed-order harms without a mixed win lost.

| Model and task | All harms | All rescues | Preserved | Harms | Rescues | Changed | Harms | Rescues | No mixed loss among changed harms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mistral-7b-v0.3 true | 69 | 40 | 58 | 3 | 2 | 494 | 66 | 38 | 22 |
| mistral-7b-v0.3 alternative | 95 | 38 | 73 | 5 | 4 | 479 | 90 | 34 | 26 |
| qwen3-8b true | 84 | 29 | 162 | 20 | 8 | 390 | 64 | 21 | 39 |
| qwen3-8b alternative | 120 | 20 | 133 | 24 | 2 | 419 | 96 | 18 | 37 |
| qwen3.5-9b true | 56 | 27 | 113 | 13 | 4 | 439 | 43 | 23 | 12 |
| qwen3.5-9b alternative | 70 | 14 | 138 | 12 | 2 | 414 | 58 | 12 | 18 |
| gemma4-31b-it true | 8 | 20 | 321 | 2 | 13 | 231 | 6 | 7 | 6 |
| gemma4-31b-it alternative | 25 | 5 | 377 | 14 | 1 | 175 | 11 | 4 | 11 |

Every comparison contains harm with preserved ordering. Under Gemma’s alternative task that accounts for 14 of 25 observed harms. Reordering is unnecessary for those failures. A fixed cutoff can separate the scores differently even when their order stays the same. A simultaneous ordering change and failure cannot identify which score change caused the failure.

## Numerical sensitivity

A pair is clear when both score gaps exceed one storage step in magnitude. That step is $1/64$ nat. Coverage, turnover and agreement below are percentages, with turnover and agreement recomputed among clear pairs only. Each harmful menu has a clear reversal, has all ten pairs clear and preserved, or is unresolved. The last two counts concern proximity to the cutoff in either examined prefix, including exact ties in the near count.

| Model and task | Mixed coverage | Turnover | All coverage | Agreement | Reversal harms | Preserved harms | Unresolved harms | Near cutoff | At cutoff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mistral-7b-v0.3 true | 99.46 | 22.07 | 99.51 | 76.17 | 66 | 3 | 0 | 0 | 0 |
| mistral-7b-v0.3 alternative | 99.49 | 22.37 | 99.47 | 76.02 | 90 | 5 | 0 | 1 | 0 |
| qwen3-8b true | 99.88 | 8.01 | 99.82 | 88.51 | 63 | 20 | 1 | 2 | 1 |
| qwen3-8b alternative | 99.79 | 11.71 | 99.80 | 86.04 | 96 | 24 | 0 | 1 | 0 |
| qwen3.5-9b true | 98.97 | 10.40 | 98.64 | 85.79 | 42 | 10 | 4 | 6 | 1 |
| qwen3.5-9b alternative | 99.25 | 11.93 | 98.62 | 85.84 | 57 | 10 | 3 | 5 | 1 |
| gemma4-31b-it true | 100.00 | 0.06 | 99.51 | 95.36 | 5 | 2 | 1 | 0 | 0 |
| gemma4-31b-it alternative | 100.00 | 0.03 | 99.46 | 96.56 | 11 | 13 | 1 | 1 | 0 |

Some exact preserved-order harms become unresolved, especially for Qwen3.5. Every comparison retains at least one fully clear preserved-order harm. This check measures resolution only. Repeat omission runs disagreed for Mistral and Qwen3-8B in the earlier audit cited in the plan. These observations give no bound on numerical error.

## Regret in steps per logged decision

Regret counts extra steps to the original goal after the selected action assuming optimal continuation. Every menu contained an optimal action and all candidate costs and regrets passed consistency checks. A working distraction can also cost a step. The two contributions divide by all menus and add to the change before rounding. Brackets here are pointwise percentile 95 percent intervals.

| Model and task | Neutral | Task | Change | Preserved contribution | Changed contribution |
|---|---:|---:|---:|---:|---:|
| mistral-7b-v0.3 true | 0.498 | 0.476 | -0.022 [-0.066, 0.023] | -0.004 | -0.018 |
| mistral-7b-v0.3 alternative | 0.498 | 0.585 | 0.087 [0.039, 0.133] | 0.000 | 0.087 |
| qwen3-8b true | 0.344 | 0.389 | 0.045 [-0.008, 0.096] | 0.022 | 0.024 |
| qwen3-8b alternative | 0.344 | 0.551 | 0.207 [0.153, 0.254] | 0.056 | 0.150 |
| qwen3.5-9b true | 0.313 | 0.350 | 0.036 [0.004, 0.070] | 0.011 | 0.025 |
| qwen3.5-9b alternative | 0.313 | 0.413 | 0.100 [0.068, 0.132] | 0.024 | 0.076 |
| gemma4-31b-it true | 0.299 | 0.292 | -0.007 [-0.020, 0.005] | -0.009 | 0.002 |
| gemma4-31b-it alternative | 0.299 | 0.319 | 0.020 [0.005, 0.036] | 0.011 | 0.009 |

The alternative task has higher estimated regret in each model. The true task has a positive interval for Qwen3.5 and intervals spanning zero elsewhere. These are fixed-state comparisons. They do not estimate a new trajectory, episode success, an internal mechanism or prospective risk. Scores compare Yes with No in nats and need not be calibrated event probabilities.

## Verification and replay

All 16 earlier common-cutoff counts of harms and rescues matched the recorded reference counts. Public replay compares with that transcribed table; independent review separately verified the original reference file and its digest. The source manifest in `ranking_inputs.json` records the checked revisions, hashes and exclusions. It also accompanies per-menu arrays indexed by integer game and menu numbers, with original identifiers, raw scores and prompt text omitted. The indices remain linkable to the public pack; they are not an anonymity guarantee. In the data, `aware` is the true task and `swapped` the alternative. Run `python ranking.py --output replay` from this directory with NumPy installed to rebuild the metrics and this report from the arrays. Run `python -m pytest -q test_ranking.py` for planted checks.

See `ranking_metrics.json` for full loss, tie and win matrices, directional tie transitions, stability counts on both supports, fallback and feasibility transitions, game counts, denominators, valid draws and interval suppression reasons. Supporting intervals are pointwise. The reviewed `ranking_plan.md` defines the weighting, support rules and sensitivity checks.
