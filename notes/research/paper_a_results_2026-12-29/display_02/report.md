# Does organizing evidence by code reduce interference?

**New acquisition** covers 28,160 of 37,184 planned choices in 10 of 14 batches. Only complete verified batches enter the tables. The archival comparison is retrospective. The [frozen plan](plan.md) and [inventory](inventory.json) distinguish the new samples and the earlier Qwen materials.

Each house has two possible cards. The more informative one can denote the target object or its competitor. The penalty is unrelated accuracy minus accuracy when the statistically better card names the competitor. A positive reduction means a smaller penalty when the two frequencies for each code appear together. Excess switching compares changes after exchanging relevant definitions with changes after exchanging unrelated ones. Effects are in percentage points with 95% paired house intervals.

## New houses

Planned samples include 32 houses for Gemma, OLMo and Qwen, and 16 for Mistral. A 16-house result for a 32-house sample is interim.

| Model | Display | Houses | Bare | Bare perfect | Filler | Unrelated | Agreement | Conflict | Toward target | Excess switching |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 31B | State | 32 | 256/256 | 32 | 252/256 | 995/1024 | 512/512 | 29/512 | 483/512 | 89.1 [85.4, 92.2] |
| Gemma 4 31B | Code | 32 | 256/256 | 32 | 256/256 | 1024/1024 | 512/512 | 512/512 | 0/512 | 0.0 [0.0, 0.0] |
| Mistral Small 3.2 24B | State | 16 | 86/128 | 1 | 83/128 | 370/512 | 184/256 | 116/256 | 73/256 | 3.3 [-7.9, 12.5] |
| Mistral Small 3.2 24B | Code | 16 | 103/128 | 3 | 106/128 | 421/512 | 236/256 | 169/256 | 70/256 | 13.6 [3.0, 23.8] |
| OLMo 3.1 32B | State | 32 | 165/256 | 0 | 140/256 | 606/1024 | 504/512 | 28/512 | 476/512 | 69.9 [64.3, 75.6] |
| OLMo 3.1 32B | Code | 32 | 247/256 | 24 | 255/256 | 934/1024 | 506/512 | 289/512 | 217/512 | 34.2 [29.1, 39.3] |
| Qwen3.8 27B | State | 32 | 182/256 | 0 | 165/256 | 838/1024 | 512/512 | 2/512 | 510/512 | 82.8 [78.9, 86.7] |
| Qwen3.8 27B | Code | 32 | 256/256 | 32 | 256/256 | 1024/1024 | 512/512 | 499/512 | 13/512 | 2.5 [0.6, 5.7] |

| Model | Penalty reduction | Bare-reference reduction | Excess switching reduction | Remaining code-grouped penalty |
|---|---:|---:|---:|---:|
| Gemma 4 31B | 91.5 [88.8, 94.0] | 94.3 [92.0, 96.5] | 89.1 [85.4, 92.2] | 0.0 [0.0, 0.0] |
| Mistral Small 3.2 24B | 10.7 [2.9, 18.2] | 7.4 [-3.9, 19.5] | -10.3 [-18.5, -1.9] | 16.2 [7.2, 26.2] |
| OLMo 3.1 32B | 18.9 [14.5, 23.3] | 18.9 [13.7, 24.2] | 35.7 [29.5, 41.8] | 34.8 [29.8, 39.7] |
| Qwen3.8 27B | 78.9 [72.9, 83.8] | 68.2 [64.1, 71.7] | 80.3 [75.4, 85.0] | 2.5 [0.6, 5.7] |

Among houses perfect on every bare and unrelated choice under the code-grouped presentation, conflict accuracy was as follows.

- Gemma 4 31B had 512/512 in 32 houses.
- Mistral Small 3.2 24B had no qualifying houses.
- OLMo 3.1 32B had 62/112 in 7 houses.
- Qwen3.8 27B had 499/512 in 32 houses.

Gemma 4 31B had a penalty reduction of 91.5 [88.2, 94.5] points using the prespecified simultaneous interval.
OLMo 3.1 32B had a remaining code-grouped penalty of 34.8 [28.6, 40.9] points using the prespecified simultaneous interval.
Qwen3.8 27B had a penalty reduction of 78.9 [71.4, 84.6] points using the prespecified simultaneous interval.

## Previously evaluated Qwen materials

Only the original display is new. The revised display was already known when this comparison was planned.

| Model | Display | Houses | Bare | Bare perfect | Filler | Unrelated | Agreement | Conflict | Toward target | Excess switching |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.8 27B | State | 16 | 92/128 | 0 | 87/128 | 410/512 | 256/256 | 0/256 | 256/256 | 79.7 [72.7, 85.9] |
| Qwen3.8 27B | Code | 16 | 128/128 | 16 | 128/128 | 512/512 | 256/256 | 251/256 | 5/256 | 2.0 [0.0, 4.3] |

| Model | Penalty reduction | Bare-reference reduction | Excess switching reduction | Remaining code-grouped penalty |
|---|---:|---:|---:|---:|
| Qwen3.8 27B | 78.1 [73.0, 83.2] | 69.9 [64.5, 74.6] | 77.7 [69.5, 84.8] | 2.0 [0.0, 4.3] |

Among houses perfect on every bare and unrelated choice under the code-grouped presentation, conflict accuracy was as follows.

- Qwen3.8 27B had 251/256 in 16 houses.

## Original 16 houses

| Model | Display | Houses | Bare | Bare perfect | Filler | Unrelated | Agreement | Conflict | Toward target | Excess switching |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 31B | State | 16 | 128/128 | 16 | 128/128 | 488/512 | 256/256 | 6/256 | 250/256 | 89.8 [82.0, 95.7] |
| Gemma 4 31B | Code | 16 | 128/128 | 16 | 128/128 | 512/512 | 256/256 | 256/256 | 0/256 | 0.0 [0.0, 0.0] |
| Qwen3.8 27B | State | 16 | 92/128 | 0 | 93/128 | 384/512 | 256/256 | 0/256 | 256/256 | 76.6 [68.0, 84.0] |
| Qwen3.8 27B | Code | 16 | 128/128 | 16 | 128/128 | 512/512 | 256/256 | 242/256 | 14/256 | 5.5 [2.0, 9.8] |
| OLMo 3.1 32B | State | 16 | 82/128 | 0 | 71/128 | 295/512 | 255/256 | 7/256 | 248/256 | 66.8 [59.4, 74.2] |
| OLMo 3.1 32B | Code | 16 | 125/128 | 14 | 128/128 | 497/512 | 256/256 | 132/256 | 124/256 | 47.3 [40.6, 53.5] |
| Mistral Small 3.2 24B | State | 16 | 87/128 | 0 | 87/128 | 394/512 | 220/256 | 78/256 | 137/256 | 37.7 [25.9, 49.3] |
| Mistral Small 3.2 24B | Code | 16 | 107/128 | 4 | 120/128 | 436/512 | 244/256 | 145/256 | 96/256 | 27.7 [19.7, 35.1] |

| Model | Penalty reduction | Bare-reference reduction | Excess switching reduction | Remaining code-grouped penalty |
|---|---:|---:|---:|---:|
| Gemma 4 31B | 93.0 [89.1, 96.1] | 97.7 [95.7, 99.2] | 89.8 [82.0, 95.7] | 0.0 [0.0, 0.0] |
| Qwen3.8 27B | 69.5 [63.7, 74.8] | 66.4 [62.5, 70.3] | 71.1 [61.3, 79.3] | 5.5 [2.0, 9.8] |
| OLMo 3.1 32B | 9.4 [4.1, 14.5] | 15.2 [5.9, 24.2] | 19.5 [9.4, 29.3] | 45.5 [39.3, 51.6] |
| Mistral Small 3.2 24B | 18.0 [11.1, 25.4] | 10.5 [-2.0, 23.8] | 10.0 [-0.1, 20.5] | 28.5 [23.2, 33.8] |

Among houses perfect on every bare and unrelated choice under the code-grouped presentation, conflict accuracy was as follows.

- Gemma 4 31B had 256/256 in 16 houses.
- Qwen3.8 27B had 242/256 in 16 houses.
- OLMo 3.1 32B had 72/144 in 9 houses.
- Mistral Small 3.2 24B had no qualifying houses.

These observations show different responses to the same bundled change. Gemma eliminated its conflict errors. OLMo made 72 errors in 144 conflicts even in the nine houses passing both revised controls perfectly. Those nine houses were selected by their performance, so the full-sample estimates come first. The change also affects length, wording and position.

## Asymmetric counts

Bare accuracy where choosing the larger occupied count fails, with a matched symmetric comparison and a subset at exactly the same absolute log odds gap as that comparison. Each pilot uses four houses. The last column includes every asymmetric setting at that exact strength.

| Model | Display | Shortcut wrong | Shortcut right | Symmetric | Same strength asymmetric |
|---|---|---:|---:|---:|---:|
| Gemma 4 31B | State | 48.4 [37.5, 59.4] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 59.4 [56.2, 62.5] |
| Gemma 4 31B | Code | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| OLMo 3.1 32B | State | 25.0 [15.6, 37.5] | 71.9 [65.6, 75.0] | 53.1 [50.0, 59.4] | 46.9 [43.8, 50.0] |
| OLMo 3.1 32B | Code | 4.7 [1.6, 6.2] | 100.0 [100.0, 100.0] | 81.2 [75.0, 93.8] | 50.0 [50.0, 50.0] |

On trials where the larger occupied count gives the wrong answer, the rows below compare the same rate settings across definitions. Values are percentages, with the penalty in percentage points.

| Model | Display | Bare | Unrelated | Conflict | Penalty |
|---|---|---:|---:|---:|---:|
| Gemma 4 31B | State | 48.4 [37.5, 59.4] | 35.9 [27.0, 48.0] | 0.0 [0.0, 0.0] | 35.9 [27.0, 48.0] |
| Gemma 4 31B | Code | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 96.1 [93.8, 98.4] | 3.9 [1.6, 6.2] |
| OLMo 3.1 32B | State | 25.0 [15.6, 37.5] | 34.8 [27.7, 41.4] | 0.0 [0.0, 0.0] | 34.8 [27.7, 41.4] |
| OLMo 3.1 32B | Code | 4.7 [1.6, 6.2] | 19.1 [14.1, 24.6] | 2.3 [0.0, 4.7] | 16.8 [14.1, 19.5] |

See [alternative predictions by rate](shortcuts.csv) and [fixed-row reversals](fixed_rows.csv). A correct binary comparison can follow a direct count comparison within one code.

## Controlled display contrasts

A positive grouping estimate means the penalty is smaller when grouped by code. Wording is generic minus explicit. The interaction is the difference between grouping effects in that order.

| Model | Grouping | Wording | Interaction |
|---|---:|---:|---:|
| OLMo 3.1 32B | 2.9 [-10.0, 10.5] | -5.3 [-14.1, 6.4] | -7.4 [-10.2, -3.5] |

Position changes with grouping. See [token diagnostics](lengths.csv).

## Reproduction

See [methods](methods.md), [counts and strict subsets](counts.csv), [house results](blocks.csv), [intervals and paired comparisons](intervals.csv) and [verified batches](batches.csv). Run `python -B replay.py` with NumPy and the adjacent research directories.
