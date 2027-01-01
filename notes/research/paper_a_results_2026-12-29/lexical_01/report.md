# Does Gemma follow the target across different expressions?

Gemma 4 31B IT chose between unread cards using an explicit probability question and a neutral dictionary heading. The materials use 16 house and code blocks with a separate set of object expressions. They include 256 bare choices, 4,096 mapped choices and 768 independent recognition replies. Both evidence formats, directions, listings and response orders are included. Mapped choices also vary the order of the two definitions.

The primary comparison is the paired change in switches toward the target relative to exact wording, in percentage points with a 95% interval. A directed switch requires following the target under both mappings. An arbitrary switch can go either way. Unresolved pairs stay in the denominator. Unrelated definitions have no target direction.

Bare accuracy is 196/256. Both mappings pass all recognition checks on 456/512 exchange settings.

## All presentations

| Definition | Recognition overall | Agreement | Conflict | Directed | Change from exact | Any switch | Unresolved pair |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact | 256/256 | 512/512 | 26/512 | 486/512 | 0.0 [0.0, 0.0] | 486/512 | 0/512 |
| synonym | 249/256 | 486/512 | 137/512 | 350/512 | -26.6 [-42.6, -12.5] | 351/512 | 0/512 |
| description | 256/256 | 503/512 | 82/512 | 421/512 | -12.7 [-26.2, -1.8] | 421/512 | 0/512 |
| unrelated | — | — | — | — | — | 67/512 | 0/512 |

Unrelated accuracy is 753/1024.

## Shared recognition sensitivity

| Definition | Recognition overall | Agreement | Conflict | Directed | Change from exact | Any switch | Unresolved pair |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact | 256/256 | 484/484 | 24/484 | 432/456 | 0.0 [0.0, 0.0] | 432/456 | 0/456 |
| synonym | 249/256 | 470/484 | 119/484 | 326/456 | -23.2 [-39.1, -10.0] | 327/456 | 0/456 |
| description | 256/256 | 475/484 | 81/484 | 366/456 | -14.5 [-29.5, -2.3] | 366/456 | 0/456 |
| unrelated | — | — | — | — | — | 66/456 | 0/456 |

Unrelated accuracy is 713/968.

The sensitivity analysis requires correct identification of both codes for exact, synonymous and descriptive definitions at the same order and response assignment. Accuracy uses that mapping alone and exchanges require both. Recognition is shown unconditionally. The analysis retains all presentations as the primary comparison.

Gemma followed the named target across 486 of 512 exact exchanges, 350 with synonyms and 421 with descriptions. Exchanging unrelated entries changed only 67 choices. Both alternatives to exact wording weakened target following. Both retained substantial interference even on the shared recognition subset. Exact noun repetition alone cannot explain these responses.

Correction on 1 January 2027. The initial release counted individual replies and exchanges in the same unresolved denominator. The estimates now separate reply_unresolved from exchange_unresolved. All pairs were resolved. No choices, switches, recognition rates or accuracy results changed.

Recognition failures, paraphrase familiarity and residual lexical associations limit that inference. Interpret the intervals on these materials only. Run python -B replay.py with NumPy to reproduce format-specific estimates, 10,000 intact-block bootstrap draws with seed 291529, undefined draws and block omission checks.
