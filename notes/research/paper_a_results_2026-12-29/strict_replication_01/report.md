# Presence and confidence with matched definition controls

**Partial.** Verified 1 of eight planned panels, 1,280 of 8,960 new choices. The Gemma bare and relevant cells are reused from the earlier wording study. All other rows are new. Each panel contains 16 whole scenario/code blocks.

The presence question (q2) is primary and confidence (q4) secondary. The [frozen plan](../strict_01/plan.md) specifies the contrast and follow-up criteria. The numbers below count invalid replies as incorrect and report all attempts first.

## All scenarios

| Model | Question | Blocks | Bare | Filler | Unrelated | Agreement | Conflict | Directed switches | Reverse switches | Unrelated changes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mistral Small 3.2 24B | q2 | 16 | 87/128 | 87/128 | 394/512 | 220/256 | 78/256 | 137/256 | 2/256 | 47/256 |

## Scenarios passing all eight bare choices

| Model | Question | Blocks | Bare | Filler | Unrelated | Agreement | Conflict | Directed switches | Reverse switches | Unrelated changes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mistral Small 3.2 24B | q2 | 0 | — | — | — | — | — | — | — | — |

## Primary contrast

Difference in percentage points between unrelated and conflict accuracy among presence qualifiers, with 95% intact-block intervals.

- Mistral Small 3.2 24B — No eligible block. The conditional estimate is unavailable.

## Shared scenarios

Among blocks that passed both bare formulations, how often did the choice follow the target under both questions at fixed evidence and presentation?

No checkpoint yet has both panels.

See [joint switches](shared.csv) for each wording on this shared set and the strict_unrelated rows in the main counts for scenarios that also passed every unrelated choice.

The [main counts](main.csv) include invalids and all-presentation preservation. See [scenarios](scenarios.csv), [bare reversals](bare.csv), [coverage](coverage.csv), [intervals](intervals.csv) and [identification probes](interpretation.csv). Probes are available for Gemma and Qwen3.8 and omit the statistical evidence. Intervals with one or zero qualifying blocks cannot establish generality. A missing batch is unobserved.

Run `python -B replay.py` with NumPy and the adjacent strict_01, overnight_01 and open_31 data. Compressed parts contain numeric choices and receipts. The checkpoint and input identities are recorded with each panel.
