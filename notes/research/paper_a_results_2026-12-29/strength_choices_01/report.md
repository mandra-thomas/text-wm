# Completed Gemma choices across evidence strengths

**Partial.** Verified 2,304 of 11,520 fixed-denominator choices. Each batch contains whole scenario blocks. The denominator-20 baseline and available denominator-100 bridge are separate.

## Change from 99% to 99.9% reliability

The estimates use all scheduled responses in verified blocks. Invalid responses count as unsuccessful. Intervals resample intact blocks. Negative values indicate a decline.

| Format | Condition | Blocks | Correct at 99% | Correct at 99.9% | Change in percentage points [95% interval] |
|---|---|---:|---:|---:|---:|
| both | agreement | 8 | 256/256 | 256/256 | +0.0 [+0.0, +0.0] |
| both | unrelated | 8 | 386/512 | 350/512 | -7.0 [-9.6, -4.5] |
| both | conflict | 8 | 36/256 | 66/256 | +11.7 [+6.2, +17.2] |
| both | bare | 8 | 103/128 | 103/128 | +0.0 [-6.2, +6.2] |
| both | conflict minus bare | 8 | — | — | +11.7 [+5.5, +18.0] |
| both | conflict minus unrelated | 8 | — | — | +18.8 [+12.1, +26.2] |
| table | agreement | 8 | 128/128 | 128/128 | +0.0 [+0.0, +0.0] |
| table | unrelated | 8 | 220/256 | 206/256 | -5.5 [-9.0, -1.6] |
| table | conflict | 8 | 32/128 | 54/128 | +17.2 [+6.2, +27.3] |
| table | bare | 8 | 56/64 | 62/64 | +9.4 [+3.1, +17.2] |
| table | conflict minus bare | 8 | — | — | +7.8 [-0.8, +15.6] |
| table | conflict minus unrelated | 8 | — | — | +22.7 [+12.5, +33.6] |
| tickets | agreement | 8 | 128/128 | 128/128 | +0.0 [+0.0, +0.0] |
| tickets | unrelated | 8 | 166/256 | 144/256 | -8.6 [-14.1, -4.7] |
| tickets | conflict | 8 | 4/128 | 12/128 | +6.2 [+1.6, +12.5] |
| tickets | bare | 8 | 47/64 | 41/64 | -9.4 [-18.8, -3.1] |
| tickets | conflict minus bare | 8 | — | — | +15.6 [+7.8, +23.4] |
| tickets | conflict minus unrelated | 8 | — | — | +14.8 [+7.0, +26.2] |

See the [frozen protocol](../strength_01/choice_plan.md), [accuracy and bare reversals](accuracy.csv), [dictionary switches](switches.csv), [individual presentations](presentations.csv) and [paired changes](changes.csv). The changes file separates invalid transitions, retention and settings passing both bare directions twice. A, or the first named code, is encoded as 1 and B as −1. A bare dictionary order is zero. Rates are per thousand regardless of the actual denominator. Chance trials have no correct direction and remain in the input records only. Empty matched subsets have no estimate.

Run `python -B replay.py` with NumPy and the adjacent open_31 observations. Each compressed part contains a receipt and anonymous choice records. The earlier denominator-100 series covers a subset and uses no unrelated definitions. The frozen 18/2 responses are reused only at their original denominator.
