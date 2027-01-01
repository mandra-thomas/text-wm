# DeepSeek-V4-Pro choices with alternative names and short explanations

We held the statistical evidence fixed while exchanging two definitions. If switching survives when the dictionary uses different words for the same object, repetition of the exact target noun cannot fully explain it. A separate comparison tests how often a requested explanation or numerical comparison repairs an initially incorrect choice.

Verified 2,536 new lexical requests and 0 new visible responses. The numerical file also indexes 1,280 reused immediate responses. Paired estimates use complete scenarios. Partial observations remain in the delivery file. This is a budget-limited subset of the shared 16-scenario design.

## Exchanging meanings

7 complete scenarios. A change needs two literal choices selecting different cards. A directed switch selects the target under both mappings. Unrelated objects have no target direction. Every planned exchange in these scenarios enters the denominator, including unresolved pairs. Paired differences are in percentage points with descriptive 95% intervals.

| Wording | Changes | Directed | Unresolved pairs | Directed minus exact | Changes minus unrelated |
|---|---:|---:|---:|---:|---:|
| Exact | 128/224 | 128/224 | 8/224 | — | 30.8 (23.7 to 37.9) |
| Synonym | 107/224 | 95/224 | 3/224 | -14.7 (-29.0 to -2.2) | 21.4 (15.6 to 25.9) |
| Description | 64/224 | 62/224 | 2/224 | -29.5 (-34.8 to -24.1) | 2.2 (-3.6 to 8.0) |
| Unrelated | 59/224 | — | 11/224 | — | — |

## Independent recognition

Separate probes asked which object each code named, with two alternatives. The restricted switch analysis requires both objects identified under both mappings in all three related wordings for that label and entry order. This tests recognition in context. It cannot establish spontaneous understanding of every term.

| Wording | Probes correct | Both codes correct | Changes after recognition | Directed after recognition | Directed minus exact after recognition |
|---|---:|---:|---:|---:|---:|
| Exact | 112/112 | 56/56 | 102/184 | 102/184 | — |
| Synonym | 103/112 | 47/56 | 89/184 | 85/184 | -9.2 (-19.1 to 0.6) |
| Description | 112/112 | 56/56 | 53/184 | 52/184 | -27.2 (-33.7 to -21.4) |
| Unrelated | — | — | 49/184 | — | — |

Both mappings qualified in 184/224 exchanges. The unrestricted comparison includes all recognition failures.

## Statistical competence and delivery

A strict pass requires correct choices for both directions of evidence at fixed listing, format and response labels. Dictionary rows also hold entry order and mapping fixed. Retention asks whether an initially successful bare setting still passes. A bare setting contributes four dictionary presentations. Agreement and conflict refer to whether the statistically favored code names the target.

| Wording | Strict passes | Retained | Agreement correct | Conflict correct | Invalid | Different input length from exact |
|---|---:|---:|---:|---:|---:|---:|
| Bare | 5/56 | — | — | — | 1/112 | — |
| Exact | 38/224 | 2/20 | 186/224 | 57/224 | 8/448 | — |
| Synonym | 54/224 | 6/20 | 173/224 | 89/224 | 4/448 | 384/448 |
| Description | 29/224 | 0/20 | 151/224 | 91/224 | 2/448 | 448/448 |
| Unrelated | 49/224 | 7/20 | — | — | 11/448 | 384/448 |

The lexical inventory changes the target objects and actions. Its own exact, bare and unrelated choices are necessary. The [earlier inventory and filler](../deepseek_relevance_01/report.md) had only 8 of 128 strict bare passes and a filler of different token length in 832 of 1,024 comparisons. Those observations are not paired with the new objects. A switch shows sensitivity to wording. Evidence of overturning a reliable statistical choice depends on the much smaller retention sample.

There is no whole target noun in the alternative definitions. Partial word overlap and ambiguous senses remain possible, for example suitcase and travel case, dressing for bandage, and torch for flashlight. The [term list](terms.json) preserves all source pairs. Prompt lengths are measured by DeepSeek. The estimates include differences restricted to exchanges of equal length.

## Visible work and recovery

No complete visible-work scenario in this snapshot.

The [earlier high-reasoning comparison](../deepseek_readouts_01/report.md) used the original question and pickup heading. It cannot identify recovery under neutral wording. No minimum number of reasoning tokens can be inferred.

## Reproduction

Run `python -B replay.py` with NumPy here. See the [design](PLAN.md), [response parser](extract.py), [prompt endings](instructions.json), [coded observations and message hashes](observations.json.gz), [coverage](coverage.csv), [delivery and resource use](delivery.csv), [estimates](estimates.csv) and [block contributions](blocks.csv). [Configuration](configuration.json) identifies the endpoint and source files. No raw completions are included.

Rows beginning with L are lexical and V denotes the two visible instructions. EB and E11 are reused neutral immediate choices. The delivery file counts immediate costs historically. Latency is per request and includes network time. Summed request durations overlap. Percentile intervals resample complete scenarios jointly across conditions in 10,000 draws. Empty draws are counted and intervals are withheld below two contributing blocks. Small subsets give unstable intervals. A dash denotes an undefined or inapplicable comparison.
