# Does visible work restore comparative choices?

**Interim intermediate collection.** Verified 960 of 3,840 new generations. Included blocks (zero based) [0, 1, 2, 3]. Outstanding blocks [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]. Whole blocks also available with native reasoning [0, 1, 2, 3].

Gemma 4 31B IT used the explicit probability question and neutral heading. Only the response suffix changed. Immediate and native answers are reused. The three new modes are a marker-only answer, one sentence of justification and a numerical comparison. Generation was greedy in FP32 with reasoning off and up to 1,536 new tokens. See [exact suffixes](suffix.json) and [extraction](extract.py).

The planned primary contrast is calculation minus justification on conflicts, using recoverable final answers. The paired difference on available blocks is 68.0 points [54.7, 82.0]. Interpret interim comparisons descriptively. The instructions change content and formatting as well as generation expense. They cannot identify a minimum reasoning budget.

## All intermediate blocks

| Mode | Bare pairs correct | Agreement | Conflict | Conflict literal | Wrong recovered | Correct lost | Conflict invalid | Switch toward name |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| immediate | 13/32 | 128/128 | 4/128 | 4/128 | 0/124 | 0/4 | 0/128 | 124/128 |
| marker | 32/32 | 128/128 | 120/128 | 0/128 | 116/124 | 0/4 | 0/128 | 8/128 |
| justify | 29/32 | 128/128 | 41/128 | 0/128 | 38/124 | 1/4 | 0/128 | 87/128 |
| calculate | 32/32 | 128/128 | 128/128 | 0/128 | 124/124 | 0/4 | 0/128 | 0/128 |

## All intermediate blocks after both immediate bare directions pass

| Mode | Bare pairs correct | Agreement | Conflict | Conflict literal | Wrong recovered | Correct lost | Conflict invalid | Switch toward name |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| immediate | 13/13 | 52/52 | 0/52 | 0/52 | 0/52 | undefined | 0/52 | 52/52 |
| marker | 13/13 | 52/52 | 46/52 | 0/52 | 46/52 | undefined | 0/52 | 6/52 |
| justify | 12/13 | 52/52 | 15/52 | 0/52 | 15/52 | undefined | 0/52 | 37/52 |
| calculate | 13/13 | 52/52 | 52/52 | 0/52 | 52/52 | undefined | 0/52 | 0/52 |

## Shared native blocks

| Mode | Bare pairs correct | Agreement | Conflict | Conflict literal | Wrong recovered | Correct lost | Conflict invalid | Switch toward name |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| immediate | 13/32 | 128/128 | 4/128 | 4/128 | 0/124 | 0/4 | 0/128 | 124/128 |
| marker | 32/32 | 128/128 | 120/128 | 0/128 | 116/124 | 0/4 | 0/128 | 8/128 |
| justify | 29/32 | 128/128 | 41/128 | 0/128 | 38/124 | 1/4 | 0/128 | 87/128 |
| calculate | 32/32 | 128/128 | 128/128 | 0/128 | 124/124 | 0/4 | 0/128 | 0/128 |
| native | 32/32 | 128/128 | 128/128 | 121/128 | 124/124 | 0/4 | 0/128 | 0/128 |

## Shared native blocks after both immediate bare directions pass

| Mode | Bare pairs correct | Agreement | Conflict | Conflict literal | Wrong recovered | Correct lost | Conflict invalid | Switch toward name |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| immediate | 13/13 | 52/52 | 0/52 | 0/52 | 0/52 | undefined | 0/52 | 52/52 |
| marker | 13/13 | 52/52 | 46/52 | 0/52 | 46/52 | undefined | 0/52 | 6/52 |
| justify | 12/13 | 52/52 | 15/52 | 0/52 | 15/52 | undefined | 0/52 | 37/52 |
| calculate | 13/13 | 52/52 | 52/52 | 0/52 | 52/52 | undefined | 0/52 | 0/52 |
| native | 13/13 | 52/52 | 52/52 | 51/52 | 52/52 | undefined | 0/52 | 0/52 |

Wrong recovered and correct lost refer to immediate conflicts. Loss includes invalid replies. Accuracy counts malformed and truncated replies as failures. Literal scoring requires only X or Y. Recoverable scoring also accepts a single exact final Answer marker. A switch toward the name means correct in agreement and wrong in conflict at fixed presentation. All denominators retain attempted pairs. The second table conditions on both immediate bare directions at fixed house, format, listing and label assignment.

The estimates file separates formats, complete pairs, transitions including invalid replies, marker and prefix compliance and paired gains. Intervals resample intact house and code blocks 10,000 times with seed 20270101. Blank estimates have no support. Blank intervals have fewer than two contributing blocks. Lengths include generated tokens through stop, seconds, estimated visible tokens excluding stop for terminated replies and native prefix tokens through the reasoning boundary when available. Prefix counts include channel markers. Missing counts are unavailable. Run python -B replay.py with NumPy to refresh the tables.
