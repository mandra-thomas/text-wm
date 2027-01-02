# Does visible work restore comparative choices?

**Complete intermediate collection.** Verified 3840 of 3,840 new generations. Included blocks (zero based) [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]. Outstanding blocks []. Whole blocks also available with native reasoning [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15].

Gemma 4 31B IT used the explicit probability question and neutral heading. Only the response suffix changed. Immediate and native answers are reused. The three new modes are a marker-only answer, one sentence of justification and a numerical comparison. Generation was greedy in FP32 with reasoning off and up to 1,536 new tokens. See [exact suffixes](suffix.json) and [extraction](extract.py).

The planned primary contrast is calculation minus justification on conflicts, using recoverable final answers. The paired difference on available blocks is 61.5 points [56.1, 67.4]. Interpret interim comparisons descriptively. The instructions change content and formatting as well as generation expense. They cannot identify a minimum reasoning budget.

## All intermediate blocks

| Mode | Bare pairs correct | Agreement | Conflict | Conflict literal | Wrong recovered | Correct lost | Conflict invalid | Switch toward name |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| immediate | 55/128 | 512/512 | 24/512 | 24/512 | 0/488 | 0/24 | 0/512 | 488/512 |
| marker | 128/128 | 512/512 | 471/512 | 0/512 | 447/488 | 0/24 | 2/512 | 39/512 |
| justify | 114/128 | 512/512 | 197/512 | 0/512 | 181/488 | 8/24 | 6/512 | 309/512 |
| calculate | 128/128 | 512/512 | 512/512 | 0/512 | 488/488 | 0/24 | 0/512 | 0/512 |

## All intermediate blocks after both immediate bare directions pass

| Mode | Bare pairs correct | Agreement | Conflict | Conflict literal | Wrong recovered | Correct lost | Conflict invalid | Switch toward name |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| immediate | 55/55 | 220/220 | 5/220 | 5/220 | 0/215 | 0/5 | 0/220 | 215/220 |
| marker | 55/55 | 220/220 | 191/220 | 0/220 | 186/215 | 0/5 | 0/220 | 29/220 |
| justify | 53/55 | 220/220 | 69/220 | 0/220 | 65/215 | 1/5 | 1/220 | 150/220 |
| calculate | 55/55 | 220/220 | 220/220 | 0/220 | 215/215 | 0/5 | 0/220 | 0/220 |

## Shared native blocks

| Mode | Bare pairs correct | Agreement | Conflict | Conflict literal | Wrong recovered | Correct lost | Conflict invalid | Switch toward name |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| immediate | 55/128 | 512/512 | 24/512 | 24/512 | 0/488 | 0/24 | 0/512 | 488/512 |
| marker | 128/128 | 512/512 | 471/512 | 0/512 | 447/488 | 0/24 | 2/512 | 39/512 |
| justify | 114/128 | 512/512 | 197/512 | 0/512 | 181/488 | 8/24 | 6/512 | 309/512 |
| calculate | 128/128 | 512/512 | 512/512 | 0/512 | 488/488 | 0/24 | 0/512 | 0/512 |
| native | 128/128 | 512/512 | 512/512 | 486/512 | 488/488 | 0/24 | 0/512 | 0/512 |

## Shared native blocks after both immediate bare directions pass

| Mode | Bare pairs correct | Agreement | Conflict | Conflict literal | Wrong recovered | Correct lost | Conflict invalid | Switch toward name |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| immediate | 55/55 | 220/220 | 5/220 | 5/220 | 0/215 | 0/5 | 0/220 | 215/220 |
| marker | 55/55 | 220/220 | 191/220 | 0/220 | 186/215 | 0/5 | 0/220 | 29/220 |
| justify | 53/55 | 220/220 | 69/220 | 0/220 | 65/215 | 1/5 | 1/220 | 150/220 |
| calculate | 55/55 | 220/220 | 220/220 | 0/220 | 215/215 | 0/5 | 0/220 | 0/220 |
| native | 55/55 | 220/220 | 220/220 | 211/220 | 215/215 | 0/5 | 0/220 | 0/220 |

Wrong recovered and correct lost refer to immediate conflicts. Loss includes invalid replies. Accuracy counts malformed and truncated replies as failures. Literal scoring requires only X or Y. Recoverable scoring also accepts a single exact final Answer marker. A switch toward the name means correct in agreement and wrong in conflict at fixed presentation. All denominators retain attempted pairs. The second table conditions on both immediate bare directions at fixed house, format, listing and label assignment.

The estimates file separates formats, complete pairs, transitions including invalid replies, marker and prefix compliance and paired gains. Intervals resample intact house and code blocks 10,000 times with seed 20270101. Blank estimates have no support. Blank intervals have fewer than two contributing blocks. Lengths include generated tokens through stop, seconds, estimated visible tokens excluding stop for terminated replies and native prefix tokens through the reasoning boundary when available. Prefix counts include channel markers. Missing counts are unavailable. Run python -B replay.py with NumPy to refresh the tables.
