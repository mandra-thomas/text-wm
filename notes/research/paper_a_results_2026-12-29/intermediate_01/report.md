# Does visible work restore comparative choices?

**Interim intermediate collection.** Verified 1920 of 3,840 new generations. Included blocks (zero based) [0, 1, 2, 3, 4, 5, 6, 7]. Outstanding blocks [8, 9, 10, 11, 12, 13, 14, 15]. Whole blocks also available with native reasoning [0, 1, 2, 3, 4, 5, 6, 7].

Gemma 4 31B IT used the explicit probability question and neutral heading. Only the response suffix changed. Immediate and native answers are reused. The three new modes are a marker-only answer, one sentence of justification and a numerical comparison. Generation was greedy in FP32 with reasoning off and up to 1,536 new tokens. See [exact suffixes](suffix.json) and [extraction](extract.py).

The planned primary contrast is calculation minus justification on conflicts, using recoverable final answers. The paired difference on available blocks is 66.8 points [58.6, 75.0]. Interpret interim comparisons descriptively. The instructions change content and formatting as well as generation expense. They cannot identify a minimum reasoning budget.

## All intermediate blocks

| Mode | Bare pairs correct | Agreement | Conflict | Conflict literal | Wrong recovered | Correct lost | Conflict invalid | Switch toward name |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| immediate | 27/64 | 256/256 | 8/256 | 8/256 | 0/248 | 0/8 | 0/256 | 248/256 |
| marker | 64/64 | 256/256 | 233/256 | 0/256 | 225/248 | 0/8 | 2/256 | 21/256 |
| justify | 56/64 | 256/256 | 85/256 | 0/256 | 79/248 | 2/8 | 1/256 | 170/256 |
| calculate | 64/64 | 256/256 | 256/256 | 0/256 | 248/248 | 0/8 | 0/256 | 0/256 |

## All intermediate blocks after both immediate bare directions pass

| Mode | Bare pairs correct | Agreement | Conflict | Conflict literal | Wrong recovered | Correct lost | Conflict invalid | Switch toward name |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| immediate | 27/27 | 108/108 | 0/108 | 0/108 | 0/108 | undefined | 0/108 | 108/108 |
| marker | 27/27 | 108/108 | 90/108 | 0/108 | 90/108 | undefined | 0/108 | 18/108 |
| justify | 26/27 | 108/108 | 31/108 | 0/108 | 31/108 | undefined | 0/108 | 77/108 |
| calculate | 27/27 | 108/108 | 108/108 | 0/108 | 108/108 | undefined | 0/108 | 0/108 |

## Shared native blocks

| Mode | Bare pairs correct | Agreement | Conflict | Conflict literal | Wrong recovered | Correct lost | Conflict invalid | Switch toward name |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| immediate | 27/64 | 256/256 | 8/256 | 8/256 | 0/248 | 0/8 | 0/256 | 248/256 |
| marker | 64/64 | 256/256 | 233/256 | 0/256 | 225/248 | 0/8 | 2/256 | 21/256 |
| justify | 56/64 | 256/256 | 85/256 | 0/256 | 79/248 | 2/8 | 1/256 | 170/256 |
| calculate | 64/64 | 256/256 | 256/256 | 0/256 | 248/248 | 0/8 | 0/256 | 0/256 |
| native | 64/64 | 256/256 | 256/256 | 240/256 | 248/248 | 0/8 | 0/256 | 0/256 |

## Shared native blocks after both immediate bare directions pass

| Mode | Bare pairs correct | Agreement | Conflict | Conflict literal | Wrong recovered | Correct lost | Conflict invalid | Switch toward name |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| immediate | 27/27 | 108/108 | 0/108 | 0/108 | 0/108 | undefined | 0/108 | 108/108 |
| marker | 27/27 | 108/108 | 90/108 | 0/108 | 90/108 | undefined | 0/108 | 18/108 |
| justify | 26/27 | 108/108 | 31/108 | 0/108 | 31/108 | undefined | 0/108 | 77/108 |
| calculate | 27/27 | 108/108 | 108/108 | 0/108 | 108/108 | undefined | 0/108 | 0/108 |
| native | 27/27 | 108/108 | 108/108 | 102/108 | 108/108 | undefined | 0/108 | 0/108 |

Wrong recovered and correct lost refer to immediate conflicts. Loss includes invalid replies. Accuracy counts malformed and truncated replies as failures. Literal scoring requires only X or Y. Recoverable scoring also accepts a single exact final Answer marker. A switch toward the name means correct in agreement and wrong in conflict at fixed presentation. All denominators retain attempted pairs. The second table conditions on both immediate bare directions at fixed house, format, listing and label assignment.

The estimates file separates formats, complete pairs, transitions including invalid replies, marker and prefix compliance and paired gains. Intervals resample intact house and code blocks 10,000 times with seed 20270101. Blank estimates have no support. Blank intervals have fewer than two contributing blocks. Lengths include generated tokens through stop, seconds, estimated visible tokens excluding stop for terminated replies and native prefix tokens through the reasoning boundary when available. Prefix counts include channel markers. Missing counts are unavailable. Run python -B replay.py with NumPy to refresh the tables.
