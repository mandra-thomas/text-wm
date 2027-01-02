# Completed Gemma choices across evidence strengths

**Complete.** Verified 11,520 of 11,520 fixed-denominator choices. Each batch contains whole scenario blocks. The denominator-20 baseline and available denominator-100 bridge are separate.

## Change from 99% to 99.9% reliability

The estimates use all scheduled responses in verified blocks. Invalid responses count as unsuccessful. Intervals resample intact blocks. Negative values indicate a decline.

| Format | Condition | Blocks | Correct at 99% | Correct at 99.9% | Change in percentage points [95% interval] |
|---|---|---:|---:|---:|---:|
| both | agreement | 16 | 511/512 | 512/512 | +0.2 [+0.0, +0.6] |
| both | unrelated | 16 | 740/1024 | 685/1024 | -5.4 [-7.7, -3.0] |
| both | conflict | 16 | 55/512 | 120/512 | +12.7 [+9.6, +16.0] |
| both | bare | 16 | 201/256 | 209/256 | +3.1 [-1.2, +7.8] |
| both | conflict minus bare | 16 | — | — | +9.6 [+5.1, +14.3] |
| both | conflict minus unrelated | 16 | — | — | +18.1 [+14.1, +22.7] |
| table | agreement | 16 | 255/256 | 256/256 | +0.4 [+0.0, +1.2] |
| table | unrelated | 16 | 426/512 | 403/512 | -4.5 [-7.8, -1.0] |
| table | conflict | 16 | 47/256 | 102/256 | +21.5 [+14.8, +27.7] |
| table | bare | 16 | 110/128 | 124/128 | +10.9 [+4.7, +17.2] |
| table | conflict minus bare | 16 | — | — | +10.5 [+3.1, +18.0] |
| table | conflict minus unrelated | 16 | — | — | +26.0 [+18.9, +33.0] |
| tickets | agreement | 16 | 256/256 | 256/256 | +0.0 [+0.0, +0.0] |
| tickets | unrelated | 16 | 314/512 | 282/512 | -6.2 [-10.2, -2.9] |
| tickets | conflict | 16 | 8/256 | 18/256 | +3.9 [+0.8, +7.8] |
| tickets | bare | 16 | 91/128 | 85/128 | -4.7 [-10.9, +0.8] |
| tickets | conflict minus bare | 16 | — | — | +8.6 [+2.3, +14.8] |
| tickets | conflict minus unrelated | 16 | — | — | +10.2 [+4.9, +17.2] |

See the [frozen protocol](../strength_01/choice_plan.md), [accuracy and bare reversals](accuracy.csv), [dictionary switches](switches.csv), [individual presentations](presentations.csv) and [paired changes](changes.csv). The changes file separates invalid transitions, retention and settings passing both bare directions twice. A, or the first named code, is encoded as 1 and B as −1. A bare dictionary order is zero. Rates are per thousand regardless of the actual denominator. Chance trials have no correct direction and remain in the input records only. Empty matched subsets have no estimate.

Run `python -B replay.py` with NumPy and the adjacent open_31 observations. Each compressed part contains a receipt and anonymous choice records. The earlier denominator-100 series covers a subset and uses no unrelated definitions. The frozen 18/2 responses are reused only at their original denominator.
