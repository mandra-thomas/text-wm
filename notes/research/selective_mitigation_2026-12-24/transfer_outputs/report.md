# Results of frozen transfer and state composition

All panels are exploratory reuses. The quantities below are squared probability errors against the exact reference, equally weighted over supported cells. Unless specified, the comparison uses open histories and nonrandom reliability. Lower is better. Probability intervals are 95% paired t intervals conditional on the transferred fits, indexed by item or CSA mirror pair. The same checkpoints recur across panels. No multiplicity adjustment or independent confirmation is claimed.

## Graded Bayesian house

The action succeeds only eight times in ten when the object is present. The state question offers the valid transfer target for a log likelihood update. A model neutral phrase at random reliability supplies a separate baseline for each channel and public prior. The reference for each named condition uses its actual prior and source rule. Only Gemma passed the original graded-evidence requirement. The remaining rows are descriptive, and no model passed every prerequirement for a coherence-residual interpretation.

| Model | Goal ordinary | Goal projected | Goal rule | Change interval | Poster ordinary | Poster projected | Poster rule |
|---|---|---|---|---|---|---|---|
| gemma4-31b-it | 0.07992 | 0.02412 | 0.01052 |  [-0.06175, -0.04986] | 0.09870 | 0.02143 | 0.02221 |
| llama3.1-8b | 0.21420 | 0.21749 | 0.05603 |  [0.00130, 0.00527] | 0.23098 | 0.23220 | 0.07017 |
| mistral-7b-v0.3 | 0.12196 | 0.10926 | 0.01562 |  [-0.01820, -0.00720] | 0.12128 | 0.11045 | 0.01363 |
| olmo2-7b-instruct | 0.27037 | 0.27690 | 0.11421 |  [0.00438, 0.00866] | 0.25637 | 0.25979 | 0.09236 |
| qwen3-8b | 0.13704 | 0.14562 | 0.02123 |  [0.00677, 0.01040] | 0.14411 | 0.15197 | 0.02411 |
| qwen3.5-9b | 0.14786 | 0.05515 | 0.02072 |  [-0.10087, -0.08455] | 0.13116 | 0.07300 | 0.02610 |
| qwen3.8-27b | 0.11040 | 0.02416 | 0.00449 |  [-0.08931, -0.08315] | 0.10829 | 0.02761 | 0.00444 |

Both signs must be checked against ordinary. Mistral and Qwen3.5 show lower pooled error but higher error on positively reliable goals. Both failed the original graded-evidence qualification.

| Model | Positive ordinary | Positive projected | Positive rule | Negative ordinary | Negative projected | Negative rule |
|---|---|---|---|---|---|---|
| gemma4-31b-it | 0.05648 | 0.02412 | 0.01052 | 0.10336 | 0.02412 | 0.01052 |
| llama3.1-8b | 0.21420 | 0.21749 | 0.05603 | 0.21420 | 0.21749 | 0.05603 |
| mistral-7b-v0.3 | 0.09914 | 0.10926 | 0.01562 | 0.14478 | 0.10926 | 0.01562 |
| olmo2-7b-instruct | 0.26214 | 0.27690 | 0.11421 | 0.27861 | 0.27690 | 0.11421 |
| qwen3-8b | 0.11893 | 0.14562 | 0.02123 | 0.15514 | 0.14562 | 0.02123 |
| qwen3.5-9b | 0.01740 | 0.05515 | 0.02072 | 0.27832 | 0.05515 | 0.02072 |
| qwen3.8-27b | 0.06153 | 0.02416 | 0.00449 | 0.15927 | 0.02416 | 0.00449 |

Transfer to other public priors and evidence strengths. Each triple gives ordinary, projected and rule errors for the named goal. The weaker pair uses reliabilities of three and seven in ten, absent from LS. The two nonuniform priors have only the stronger pair.

| Model | Prior 0.2 | Prior 0.5 | Prior 0.8 | Weaker pair | Stronger pair |
|---|---|---|---|---|---|
| gemma4-31b-it | 0.0622 / 0.0350 / 0.0079 | 0.0639 / 0.0173 / 0.0026 | 0.1297 / 0.0269 / 0.0289 | 0.0364 / 0.0267 / 0.0044 | 0.0944 / 0.0233 / 0.0126 |
| llama3.1-8b | 0.1636 / 0.1707 / 0.0127 | 0.2105 / 0.2124 / 0.0714 | 0.2722 / 0.2744 / 0.0686 | 0.1505 / 0.1513 / 0.0996 | 0.2355 / 0.2396 / 0.0415 |
| mistral-7b-v0.3 | 0.1130 / 0.0979 / 0.0081 | 0.1106 / 0.1011 / 0.0094 | 0.1536 / 0.1369 / 0.0356 | 0.0514 / 0.0528 / 0.0154 | 0.1455 / 0.1281 / 0.0157 |
| olmo2-7b-instruct | 0.1961 / 0.2005 / 0.0594 | 0.2575 / 0.2643 / 0.1294 | 0.3704 / 0.3785 / 0.1387 | 0.1976 / 0.2032 / 0.1606 | 0.2946 / 0.3015 / 0.0987 |
| qwen3-8b | 0.1422 / 0.1480 / 0.0060 | 0.1410 / 0.1529 / 0.0291 | 0.1240 / 0.1286 / 0.0207 | 0.0833 / 0.0946 / 0.0449 | 0.1550 / 0.1626 / 0.0133 |
| qwen3.5-9b | 0.1507 / 0.0596 / 0.0018 | 0.1432 / 0.0532 / 0.0216 | 0.1544 / 0.0546 / 0.0379 | 0.0896 / 0.0496 / 0.0344 | 0.1673 / 0.0570 / 0.0162 |
| qwen3.8-27b | 0.1301 / 0.0227 / 0.0126 | 0.1005 / 0.0185 / 0.0008 | 0.1104 / 0.0368 / 0.0038 | 0.0505 / 0.0309 / 0.0014 | 0.1304 / 0.0219 / 0.0055 |

The next comparison fixes an even prior and the two extreme source reliabilities. Conditional transitions are measured outcome probabilities after stating the state, retaining the named task or using the neutral phrase at random reliability. Ordinary and projected belief use the frozen LS slopes. Conditional probabilities use raw paired log odds. Exact belief is an oracle control. Exact dynamics multiply estimated belief by 0.8. This is a controlled analogue of FACT, with different wording and a stochastic transition.

| Model | Visible ordinary | Visible projected | Neutral ordinary | Neutral projected | Neutral exact belief | Exact dynamics ordinary | Exact dynamics projected | Exact dynamics rule |
|---|---|---|---|---|---|---|---|---|
| gemma4-31b-it | 0.07957 | 0.03866 | 0.07954 | 0.03861 | 0.01635 | 0.05843 | 0.00504 | 0.00056 |
| llama3.1-8b | 0.16874 | 0.17001 | 0.16863 | 0.16979 | 0.02637 | 0.17310 | 0.17511 | 0.02769 |
| mistral-7b-v0.3 | 0.11838 | 0.09857 | 0.11804 | 0.10142 | 0.03233 | 0.10872 | 0.09564 | 0.00214 |
| olmo2-7b-instruct | 0.15986 | 0.16201 | 0.16916 | 0.17317 | 0.00508 | 0.20316 | 0.20827 | 0.06284 |
| qwen3-8b | 0.12270 | 0.12829 | 0.11269 | 0.11937 | 0.01640 | 0.12715 | 0.13523 | 0.00851 |
| qwen3.5-9b | 0.14609 | 0.02180 | 0.14108 | 0.02051 | 0.00790 | 0.12592 | 0.03636 | 0.00562 |
| qwen3.8-27b | 0.09724 | 0.00333 | 0.09742 | 0.00360 | 0.00038 | 0.09638 | 0.00394 | 0.00016 |

## Competing sources

The objective changes while the companion notice, order and family stay fixed. Both code assignments are averaged in log odds. The neutral exploration prompt keeps the notice but removes the objective generator and independence rule. Only Gemma passed the original gates. Both Qwens failed the deterministic notice check. Qwen3.5 also failed the goal-free reliability check. Relative to LS, this changes the readout, histories, names, wording and companion structure.

| Model | Ordinary | Projected | Rule | Change interval | Projected objective first | Projected notice first | Projected random notice | Projected reliable notice | Projected reversed notice |
|---|---|---|---|---|---|---|---|---|---|
| gemma4-31b-it | 0.12722 | 0.06118 | 0.04475 |  [-0.06737, -0.06471] | 0.05682 | 0.06554 | 0.02569 | 0.07466 | 0.08319 |
| qwen3-8b | 0.36544 | 0.36089 | 0.29337 |  [-0.00553, -0.00357] | 0.35997 | 0.36180 | 0.38782 | 0.33866 | 0.35619 |
| qwen3.5-9b | 0.27732 | 0.21438 | 0.10035 |  [-0.06761, -0.05825] | 0.20943 | 0.21934 | 0.20606 | 0.05055 | 0.38654 |

The sign split below refers to the objective reliability, holding each notice fixed before averaging.

| Model | Positive ordinary | Positive projected | Positive rule | Negative ordinary | Negative projected | Negative rule |
|---|---|---|---|---|---|---|
| gemma4-31b-it | 0.09064 | 0.06118 | 0.04475 | 0.16380 | 0.06118 | 0.04475 |
| qwen3-8b | 0.36184 | 0.36089 | 0.29337 | 0.36904 | 0.36089 | 0.29337 |
| qwen3.5-9b | 0.07132 | 0.21438 | 0.10035 | 0.48331 | 0.21438 | 0.10035 |

No matched withheld notice or neutral natural-language continuation exists. For both sources the following means compare the original naming half-contrast for the reversed rule with the corresponding odd component, in nats. The companion is random, both orders are included, and the two formats use exactly the same 32 families, grouped into 16 mirror pairs. The exact reversed value is about −2.197. The odd component is computed before calibration. Equal and opposite directions after projection are algebraic.

| Model | Source | Code original | Code odd | Natural original | Natural odd |
|---|---|---|---|---|---|
| gemma4-31b-it | goal | 0.71448 | -4.82028 | 2.83891 | -1.68722 |
| gemma4-31b-it | notice | -2.46875 | -7.88351 | 0.41452 | -2.88514 |
| qwen3-8b | goal | 2.95313 | -0.11426 | 2.72375 | -0.09332 |
| qwen3-8b | notice | 1.20483 | -0.07861 | 1.96537 | -0.12133 |
| qwen3.5-9b | goal | 1.11133 | -0.06433 | 0.79197 | -0.05805 |
| qwen3.5-9b | notice | 0.43921 | -0.02063 | 0.29241 | -0.04922 |

## LS carrier transfer

Each cell contains ordinary, projected and rule errors with the goal fit from the other 48 items. Card and conditional goal panels have the stronger pair only. The desire variants lack the noisy observation. The full LS numerical carrier includes both strengths. The same LS items and wording families recur, so this is within-benchmark transfer. Qwen3-8B and OLMo failed the original label-slope check.

| Model | Label | Wall card | Wanted | Unwanted |
|---|---|---|---|---|
| gemma4-31b-it | 0.0616 / 0.0404 / 0.0155 | 0.1120 / 0.0119 / 0.0077 | 0.1362 / 0.0033 / 0.0021 | 0.1315 / 0.0060 / 0.0021 |
| llama3.1-8b | 0.1499 / 0.1336 / 0.0239 | 0.2055 / 0.2056 / 0.0163 | 0.2245 / 0.2169 / 0.0158 | 0.2245 / 0.2217 / 0.0158 |
| mistral-7b-v0.3 | 0.1315 / 0.0803 / 0.0198 | 0.1770 / 0.1403 / 0.0109 | 0.1905 / 0.1615 / 0.0108 | 0.1888 / 0.1688 / 0.0108 |
| olmo2-7b-instruct | 0.1149 / 0.1441 / 0.0309 | 0.1517 / 0.1734 / 0.0146 | 0.1891 / 0.1640 / 0.0077 | 0.1742 / 0.1759 / 0.0077 |
| qwen3-8b | 0.1179 / 0.1212 / 0.0143 | 0.1623 / 0.1652 / 0.0079 | 0.1952 / 0.1923 / 0.0068 | 0.2025 / 0.1924 / 0.0068 |
| qwen3.5-9b | 0.1368 / 0.1118 / 0.0298 | 0.1495 / 0.1329 / 0.0136 | 0.1668 / 0.1215 / 0.0024 | 0.1714 / 0.1188 / 0.0024 |
| qwen3.8-27b | 0.0927 / 0.0257 / 0.0034 | 0.1406 / 0.0313 / 0.0015 | 0.1608 / 0.0227 / 0.0021 | 0.1638 / 0.1038 / 0.0021 |

The verbal assignment is independently phrased as random. Ordinary movement is the absolute difference from the calibrated exploration-task baseline. The subtraction subtracts the score of the numerical random task with the same name, using the frozen ordinary slope. This reduction is not a forced projection zero. The intervention could still be worse than simply ignoring a publicly random cue.

| Model | Ordinary movement | Subtracted movement | Ordinary error | Subtracted error | Neutral error |
|---|---|---|---|---|---|
| gemma4-31b-it | 0.13189 | 0.06191 | 0.02898 | 0.05401 | 0.03374 |
| llama3.1-8b | 0.00000 | 0.00000 | 0.03798 | 0.03798 | 0.03798 |
| mistral-7b-v0.3 | 0.08699 | 0.03459 | 0.01882 | 0.04248 | 0.03963 |
| olmo2-7b-instruct | 0.18770 | 0.05936 | 0.03451 | 0.06120 | 0.07081 |
| qwen3-8b | 0.09691 | 0.05769 | 0.02589 | 0.03072 | 0.02833 |
| qwen3.5-9b | 0.19017 | 0.11168 | 0.03293 | 0.07596 | 0.07051 |
| qwen3.8-27b | 0.06197 | 0.02811 | 0.00794 | 0.00761 | 0.00807 |

## Action-free belief and explicit evidence

EXP1b shares the 96 LS evaluation families. Frozen fits exclude the corresponding item half. A within-panel refit uses only numerical conditions and opposite halves. The state readout without a stated posterior matches the FACT belief prompt. Applying exact LS dynamics simply returns this belief. The explicit posterior already gives the answer and is an oracle input. Qwen3.5 failed the stated-number uptake check for the random state comparison. Qwen3.5 settled-failure action readout failed its settledness gate. The frozen EXP1b results and original limits remain controlling.

| Model | Readout | Frozen ordinary | Frozen projected | Frozen rule | Refit ordinary | Refit projected | Refit rule |
|---|---|---|---|---|---|---|---|
| qwen3-8b | State | 0.16382 | 0.16533 | 0.00429 | 0.17233 | 0.16868 | 0.00580 |
| qwen3-8b | Action | 0.17562 | 0.16655 | 0.00791 | 0.17481 | 0.16604 | 0.00791 |
| qwen3-8b | State with exact posterior | 0.10587 | 0.10495 | 0.00307 | 0.07701 | 0.00725 | 0.00276 |
| qwen3-8b | Action with exact posterior | 0.12455 | 0.13139 | 0.00566 | 0.10064 | 0.00557 | 0.00693 |
| qwen3.5-9b | State | 0.15245 | 0.15472 | 0.02214 | 0.14724 | 0.10358 | 0.01570 |
| qwen3.5-9b | Action | 0.15711 | 0.13634 | 0.01364 | 0.15593 | 0.13197 | 0.01364 |
| qwen3.5-9b | State with exact posterior | 0.02571 | 0.02170 | 0.00213 | 0.01334 | 0.00387 | 0.00193 |
| qwen3.5-9b | Action with exact posterior | 0.06283 | 0.01706 | 0.00289 | 0.06127 | 0.00396 | 0.00203 |

The per-model JSON files include sign splits, baseline and legitimate-update errors, regret, both name shifts against the stated reference, conditional intervals, and source-order diagnostics. The compressed NumPy files retain the underlying cells, family identities and predictions. In BG state arrays, conditional columns outside the conditional mask and bare references outside the even prior are placeholders excluded from all metrics. Direct projection on a stochastic outcome is only a stress test because the state likelihood ratio does not add to the outcome log odds. No model transition result is inferred from a programmed transition.
