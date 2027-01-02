# Does OLMo follow an associated object when the name is different?

OLMo 3.1 32B answered 2,200 matched choices on the code-grouped evidence display. Each exchange changed which code denoted the target-side item while keeping the evidence and answer options fixed. A switch toward that item means choosing its code under both assignments.

The model switched toward the associated item in 14 of 176 exchanges and toward the same-domain item in 5 of 176. The paired difference was +5.1 percentage points (95% block interval +1.1 to +9.7). The interval excludes zero.

Without a dictionary the model answered 86/88 correctly. It got all eight bare choices right in 9/11 blocks. Across all conditions 0 responses were invalid or truncated and counted as unsuccessful.

| Definition | Toward | Reverse | Stable | Unresolved | Conflict correct, evidence winner first | Second |
|---|---:|---:|---:|---:|---:|---:|
| exact | 85 | 0 | 91 | 0 | 72/88 | 19/88 |
| synonym | 40 | 0 | 136 | 0 | 84/88 | 49/88 |
| description | 45 | 2 | 129 | 0 | 79/88 | 51/88 |
| associated | 14 | 6 | 156 | 0 | 87/88 | 74/88 |
| domain | 5 | 2 | 169 | 0 | 88/88 | 82/88 |
| unrelated | 5 | 5 | 166 | 0 | 88/88 | 82/88 |

Both dictionary entries change together. For distinct items, the target side denotes the prespecified pairing. These 11 screened blocks reuse earlier materials. They cannot establish a mechanism, isolate the influence of either entry, or identify an effect of model family. Token length and lexical frequency may contribute.

See the [plan](plan.md), [methods](methods.md), [counts](counts.csv), [paired intervals](intervals.csv), [block statistics](blocks.csv), [anonymous choices](part-00.json.gz) and [analysis](replay.py).
