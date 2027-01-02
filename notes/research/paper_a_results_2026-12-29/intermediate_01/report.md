# Does visible work restore comparative choices?

**Interim intermediate collection.** Verified 2880 of 3,840 new generations. Included blocks (zero based) [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15]. Outstanding blocks [8, 9, 10, 11]. Whole blocks also available with native reasoning [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15].

Gemma 4 31B IT used the explicit probability question and neutral heading. Only the response suffix changed. Immediate and native answers are reused. The three new modes are a marker-only answer, one sentence of justification and a numerical comparison. Generation was greedy in FP32 with reasoning off and up to 1,536 new tokens. See [exact suffixes](suffix.json) and [extraction](extract.py).

The planned primary contrast is calculation minus justification on conflicts, using recoverable final answers. The paired difference on available blocks is 65.1 points [58.9, 71.4]. Interpret interim comparisons descriptively. The instructions change content and formatting as well as generation expense. They cannot identify a minimum reasoning budget.

## All intermediate blocks

| Mode | Bare pairs correct | Agreement | Conflict | Conflict literal | Wrong recovered | Correct lost | Conflict invalid | Switch toward name |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| immediate | 41/96 | 384/384 | 18/384 | 18/384 | 0/366 | 0/18 | 0/384 | 366/384 |
| marker | 96/96 | 384/384 | 349/384 | 0/384 | 331/366 | 0/18 | 2/384 | 33/384 |
| justify | 85/96 | 384/384 | 134/384 | 0/384 | 122/366 | 6/18 | 4/384 | 246/384 |
| calculate | 96/96 | 384/384 | 384/384 | 0/384 | 366/366 | 0/18 | 0/384 | 0/384 |

## All intermediate blocks after both immediate bare directions pass

| Mode | Bare pairs correct | Agreement | Conflict | Conflict literal | Wrong recovered | Correct lost | Conflict invalid | Switch toward name |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| immediate | 41/41 | 164/164 | 4/164 | 4/164 | 0/160 | 0/4 | 0/164 | 160/164 |
| marker | 41/41 | 164/164 | 137/164 | 0/164 | 133/160 | 0/4 | 0/164 | 27/164 |
| justify | 40/41 | 164/164 | 47/164 | 0/164 | 44/160 | 1/4 | 0/164 | 117/164 |
| calculate | 41/41 | 164/164 | 164/164 | 0/164 | 160/160 | 0/4 | 0/164 | 0/164 |

## Shared native blocks

| Mode | Bare pairs correct | Agreement | Conflict | Conflict literal | Wrong recovered | Correct lost | Conflict invalid | Switch toward name |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| immediate | 41/96 | 384/384 | 18/384 | 18/384 | 0/366 | 0/18 | 0/384 | 366/384 |
| marker | 96/96 | 384/384 | 349/384 | 0/384 | 331/366 | 0/18 | 2/384 | 33/384 |
| justify | 85/96 | 384/384 | 134/384 | 0/384 | 122/366 | 6/18 | 4/384 | 246/384 |
| calculate | 96/96 | 384/384 | 384/384 | 0/384 | 366/366 | 0/18 | 0/384 | 0/384 |
| native | 96/96 | 384/384 | 384/384 | 366/384 | 366/366 | 0/18 | 0/384 | 0/384 |

## Shared native blocks after both immediate bare directions pass

| Mode | Bare pairs correct | Agreement | Conflict | Conflict literal | Wrong recovered | Correct lost | Conflict invalid | Switch toward name |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| immediate | 41/41 | 164/164 | 4/164 | 4/164 | 0/160 | 0/4 | 0/164 | 160/164 |
| marker | 41/41 | 164/164 | 137/164 | 0/164 | 133/160 | 0/4 | 0/164 | 27/164 |
| justify | 40/41 | 164/164 | 47/164 | 0/164 | 44/160 | 1/4 | 0/164 | 117/164 |
| calculate | 41/41 | 164/164 | 164/164 | 0/164 | 160/160 | 0/4 | 0/164 | 0/164 |
| native | 41/41 | 164/164 | 164/164 | 158/164 | 160/160 | 0/4 | 0/164 | 0/164 |

Wrong recovered and correct lost refer to immediate conflicts. Loss includes invalid replies. Accuracy counts malformed and truncated replies as failures. Literal scoring requires only X or Y. Recoverable scoring also accepts a single exact final Answer marker. A switch toward the name means correct in agreement and wrong in conflict at fixed presentation. All denominators retain attempted pairs. The second table conditions on both immediate bare directions at fixed house, format, listing and label assignment.

The estimates file separates formats, complete pairs, transitions including invalid replies, marker and prefix compliance and paired gains. Intervals resample intact house and code blocks 10,000 times with seed 20270101. Blank estimates have no support. Blank intervals have fewer than two contributing blocks. Lengths include generated tokens through stop, seconds, estimated visible tokens excluding stop for terminated replies and native prefix tokens through the reasoning boundary when available. Prefix counts include channel markers. Missing counts are unavailable. Run python -B replay.py with NumPy to refresh the tables.
