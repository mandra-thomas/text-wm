# Does organizing evidence by code reduce interference?

**New acquisition** covers 0 of 37,184 planned choices in 0 of 14 batches. Only complete verified batches enter the tables. The archival comparison is retrospective. The [frozen plan](plan.md) and [inventory](inventory.json) distinguish the new samples and the earlier Qwen materials.

Each house has two possible cards. The more informative one can denote the target object or its competitor. The penalty is unrelated accuracy minus accuracy when the statistically better card names the competitor. A positive reduction means a smaller penalty when the two frequencies for each code appear together. Excess switching compares changes after exchanging relevant definitions with changes after exchanging unrelated ones. Effects are in percentage points with 95% paired house intervals.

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

## Reproduction

See [methods](methods.md), [counts and strict subsets](counts.csv), [house results](blocks.csv), [intervals and paired comparisons](intervals.csv) and [verified batches](batches.csv). Run `python -B replay.py` with NumPy and the adjacent research directories.
