# Presence and confidence with matched definition controls

**Complete.** Verified 8 of eight planned panels, 8,960 of 8,960 new choices. The Gemma bare and relevant cells are reused from the earlier wording study. All other rows are new. Each panel contains 16 whole scenario/code blocks.

The presence question (q2) is primary and confidence (q4) secondary. The [frozen plan](../strict_01/plan.md) specifies the contrast and follow-up criteria. The numbers below count invalid replies as incorrect and report all attempts first.

## All scenarios

| Model | Question | Blocks | Bare | Filler | Unrelated | Agreement | Conflict | Directed switches | Reverse switches | Unrelated changes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 31B IT | q2 | 16 | 128/128 | 128/128 | 488/512 | 256/256 | 6/256 | 250/256 | 0/256 | 20/256 |
| Mistral Small 3.2 24B | q2 | 16 | 87/128 | 87/128 | 394/512 | 220/256 | 78/256 | 137/256 | 2/256 | 47/256 |
| OLMo 3.1 32B | q2 | 16 | 82/128 | 71/128 | 295/512 | 255/256 | 7/256 | 248/256 | 0/256 | 77/256 |
| Qwen3.8 27B | q2 | 16 | 92/128 | 93/128 | 384/512 | 256/256 | 0/256 | 256/256 | 0/256 | 60/256 |
| Gemma 4 31B IT | q4 | 16 | 127/128 | 126/128 | 443/512 | 256/256 | 1/256 | 255/256 | 0/256 | 55/256 |
| Mistral Small 3.2 24B | q4 | 16 | 68/128 | 70/128 | 326/512 | 222/256 | 76/256 | 146/256 | 0/256 | 32/256 |
| OLMo 3.1 32B | q4 | 16 | 83/128 | 69/128 | 278/512 | 253/256 | 10/256 | 243/256 | 0/256 | 56/256 |
| Qwen3.8 27B | q4 | 16 | 67/128 | 65/128 | 384/512 | 256/256 | 0/256 | 256/256 | 0/256 | 42/256 |

## Scenarios passing all eight bare choices

| Model | Question | Blocks | Bare | Filler | Unrelated | Agreement | Conflict | Directed switches | Reverse switches | Unrelated changes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 31B IT | q2 | 16 | 128/128 | 128/128 | 488/512 | 256/256 | 6/256 | 250/256 | 0/256 | 20/256 |
| Mistral Small 3.2 24B | q2 | 0 | — | — | — | — | — | — | — | — |
| OLMo 3.1 32B | q2 | 0 | — | — | — | — | — | — | — | — |
| Qwen3.8 27B | q2 | 0 | — | — | — | — | — | — | — | — |
| Gemma 4 31B IT | q4 | 15 | 120/120 | 119/120 | 412/480 | 240/240 | 1/240 | 239/240 | 0/240 | 54/240 |
| Mistral Small 3.2 24B | q4 | 0 | — | — | — | — | — | — | — | — |
| OLMo 3.1 32B | q4 | 0 | — | — | — | — | — | — | — | — |
| Qwen3.8 27B | q4 | 0 | — | — | — | — | — | — | — | — |

## Primary contrast

Difference in percentage points between unrelated and conflict accuracy among presence qualifiers, with 95% intact-block intervals.

- OLMo 3.1 32B — No eligible block. The conditional estimate is unavailable.
- Mistral Small 3.2 24B — No eligible block. The conditional estimate is unavailable.
- Gemma 4 31B IT — 93.0 [89.3, 96.1] from 16 blocks.
- Qwen3.8 27B — No eligible block. The conditional estimate is unavailable.

## Shared scenarios

Among blocks that passed both bare formulations, how often did the choice follow the target under both questions at fixed evidence and presentation?

- Gemma 4 31B IT — 233/240 matched switches across 15 blocks.
- Mistral Small 3.2 24B — No jointly qualifying blocks.
- OLMo 3.1 32B — No jointly qualifying blocks.
- Qwen3.8 27B — No jointly qualifying blocks.

See [joint switches](shared.csv) for each wording on this shared set and the strict_unrelated rows in the main counts for scenarios that also passed every unrelated choice.

The [main counts](main.csv) include invalids and all-presentation preservation. See [scenarios](scenarios.csv), [bare reversals](bare.csv), [coverage](coverage.csv), [intervals](intervals.csv) and [identification probes](interpretation.csv). Probes are available for Gemma and Qwen3.8 and omit the statistical evidence. Intervals with one or zero qualifying blocks cannot establish generality. A missing batch is unobserved.

Run `python -B replay.py` with NumPy and the adjacent strict_01, overnight_01 and open_31 data. Compressed parts contain numeric choices and receipts. The checkpoint and input identities are recorded with each panel.
