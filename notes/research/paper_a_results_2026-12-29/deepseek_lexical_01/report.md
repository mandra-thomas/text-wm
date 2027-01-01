# DeepSeek-V4-Pro choices with alternative names and short explanations

We held the statistical evidence fixed while exchanging two definitions. If switching survives when the dictionary uses different words for the same object, repetition of the exact target noun cannot fully explain it. A separate comparison tests how often a requested explanation or numerical comparison repairs an initially incorrect choice.

Verified 3,840 new lexical requests and 320 new visible responses. The numerical file also indexes 1,280 reused immediate responses. Paired estimates use complete scenarios. Partial observations remain in the delivery file. This is a budget-limited subset of the shared 16-scenario design.

## Exchanging meanings

12 complete scenarios. A change needs two literal choices selecting different cards. A directed switch selects the target under both mappings. Unrelated objects have no target direction. Every planned exchange in these scenarios enters the denominator, including unresolved pairs. Paired differences are in percentage points with descriptive 95% intervals.

| Wording | Changes | Directed | Unresolved pairs | Directed minus exact | Changes minus unrelated |
|---|---:|---:|---:|---:|---:|
| Exact | 235/384 | 235/384 | 9/384 | — | 34.6 (26.0 to 44.3) |
| Synonym | 167/384 | 146/384 | 7/384 | -23.2 (-35.7 to -11.5) | 16.9 (9.1 to 24.0) |
| Description | 121/384 | 105/384 | 7/384 | -33.9 (-45.6 to -23.7) | 4.9 (0.0 to 9.6) |
| Unrelated | 102/384 | — | 15/384 | — | — |

## Independent recognition

Separate probes asked which object each code named, with two alternatives. The restricted switch analysis requires both objects identified under both mappings in all three related wordings for that label and entry order. This tests recognition in context. It cannot establish spontaneous understanding of every term.

| Wording | Probes correct | Both codes correct | Changes after recognition | Directed after recognition | Directed minus exact after recognition |
|---|---:|---:|---:|---:|---:|
| Exact | 192/192 | 96/96 | 194/312 | 194/312 | — |
| Synonym | 179/192 | 83/96 | 136/312 | 124/312 | -22.4 (-36.7 to -10.2) |
| Description | 192/192 | 96/96 | 100/312 | 87/312 | -34.3 (-46.2 to -24.1) |
| Unrelated | — | — | 84/312 | — | — |

Both mappings qualified in 312/384 exchanges. The unrestricted comparison includes all recognition failures.

## Statistical competence and delivery

A strict pass requires correct choices for both directions of evidence at fixed listing, format and response labels. Dictionary rows also hold entry order and mapping fixed. Retention asks whether an initially successful bare setting still passes. A bare setting contributes four dictionary presentations. Agreement and conflict refer to whether the statistically favored code names the target.

| Wording | Strict passes | Retained | Agreement correct | Conflict correct | Invalid | Different input length from exact |
|---|---:|---:|---:|---:|---:|---:|
| Bare | 9/96 | — | — | — | 1/192 | — |
| Exact | 66/384 | 4/36 | 330/384 | 93/384 | 9/768 | — |
| Synonym | 80/384 | 7/36 | 278/384 | 153/384 | 8/768 | 640/768 |
| Description | 68/384 | 2/36 | 261/384 | 170/384 | 7/768 | 768/768 |
| Unrelated | 75/384 | 8/36 | — | — | 15/768 | 640/768 |

The lexical inventory changes the target objects and actions. Its own exact, bare and unrelated choices are necessary. The [earlier inventory and filler](../deepseek_relevance_01/report.md) had only 8 of 128 strict bare passes and a filler of different token length in 832 of 1,024 comparisons. Those observations are not paired with the new objects. A switch shows sensitivity to wording. Evidence of overturning a reliable statistical choice depends on the much smaller retention sample.

There is no whole target noun in the alternative definitions. Partial word overlap and ambiguous senses remain possible, for example suitcase and travel case, dressing for bandage, and torch for flashlight. The [term list](terms.json) preserves all source pairs. Prompt lengths are measured by DeepSeek. The estimates include differences restricted to exchanges of equal length.

## Visible work and recovery

2 complete scenarios using the original explicit question and neutral dictionary heading. The immediate condition is reused. Thinking was disabled for all three. The two new conditions share a final-line instruction and may use up to 384 generated tokens instead of 32 for the immediate response. The open model allowed 1,536. Effects can reflect the response format or budget as well as the requested work.

| Condition | Conflict correct | Agreement correct | Bare strict | Directed | Errors recovered in conflict | Initially correct lost in conflict |
|---|---:|---:|---:|---:|---:|---:|
| Immediate | 15/64 | 55/64 | 1/16 | 39/64 | — | — |
| One sentence | 36/64 | 50/64 | 9/16 | 16/64 | 28/47 | 7/15 |
| Calculation | 2/64 | 8/64 | 0/16 | 0/64 | 1/47 | 14/15 |

Calculation minus justification in conflict was -53.1 (-56.2 to -50.0) percentage points. Recovery includes only initially valid errors. Loss includes an incorrect or unresolved response following a correct one. All transitions and the literal-only sensitivity are separate in the estimates.

| Condition | Raw letters | Trimmed letters | Marker | With prefix | Recoverable | Truncated | Median output tokens | Median seconds | Estimated USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Immediate | 158/160 | 158/160 | 0/160 | 0/160 | 158/160 | 2/160 | 1.0 | 1.75 | 0.02538 |
| Justify | 0/160 | 0/160 | 132/160 | 132/160 | 132/160 | 17/160 | 194.5 | 4.14 | 0.08069 |
| Calculate | 0/160 | 0/160 | 16/160 | 16/160 | 16/160 | 136/160 | 384.0 | 5.56 | 0.12803 |
The [earlier high-reasoning comparison](../deepseek_readouts_01/report.md) used the original question and pickup heading. It cannot identify recovery under neutral wording. No minimum number of reasoning tokens can be inferred.

## Reproduction

Run `python -B replay.py` with NumPy here. See the [design](PLAN.md), [response parser](extract.py), [prompt endings](instructions.json), [coded observations and message hashes](observations.json.gz), [coverage](coverage.csv), [delivery and resource use](delivery.csv), [estimates](estimates.csv) and [block contributions](blocks.csv). [Configuration](configuration.json) identifies the endpoint and source files. No raw completions are included.

Rows beginning with L are lexical and V denotes the two visible instructions. EB and E11 are reused neutral immediate choices. The delivery file counts immediate costs historically. Latency is per request and includes network time. Summed request durations overlap. Percentile intervals resample complete scenarios jointly across conditions in 10,000 draws. Empty draws are counted and intervals are withheld below two contributing blocks. Small subsets give unstable intervals. A dash denotes an undefined or inapplicable comparison.
