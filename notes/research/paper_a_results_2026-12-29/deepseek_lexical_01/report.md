# DeepSeek-V4-Pro choices with alternative names and short explanations

We held the statistical evidence fixed while exchanging two definitions. If switching survives when the dictionary uses different words for the same object, repetition of the exact target noun cannot fully explain it. A separate comparison tests how often a requested explanation or numerical comparison repairs an initially incorrect choice.

Verified 3,110 new lexical requests and 0 new visible responses. The numerical file also indexes 1,280 reused immediate responses. Paired estimates use complete scenarios. Partial observations remain in the delivery file. This is a budget-limited subset of the shared 16-scenario design.

## Exchanging meanings

9 complete scenarios. A change needs two literal choices selecting different cards. A directed switch selects the target under both mappings. Unrelated objects have no target direction. Every planned exchange in these scenarios enters the denominator, including unresolved pairs. Paired differences are in percentage points with descriptive 95% intervals.

| Wording | Changes | Directed | Unresolved pairs | Directed minus exact | Changes minus unrelated |
|---|---:|---:|---:|---:|---:|
| Exact | 168/288 | 168/288 | 9/288 | — | 30.6 (24.3 to 36.8) |
| Synonym | 129/288 | 111/288 | 4/288 | -19.8 (-35.4 to -6.2) | 17.0 (8.7 to 24.0) |
| Description | 87/288 | 80/288 | 4/288 | -30.6 (-38.9 to -22.9) | 2.4 (-2.8 to 7.6) |
| Unrelated | 80/288 | — | 12/288 | — | — |

## Independent recognition

Separate probes asked which object each code named, with two alternatives. The restricted switch analysis requires both objects identified under both mappings in all three related wordings for that label and entry order. This tests recognition in context. It cannot establish spontaneous understanding of every term.

| Wording | Probes correct | Both codes correct | Changes after recognition | Directed after recognition | Directed minus exact after recognition |
|---|---:|---:|---:|---:|---:|
| Exact | 144/144 | 72/72 | 136/232 | 136/232 | — |
| Synonym | 133/144 | 61/72 | 104/232 | 94/232 | -18.1 (-35.9 to -3.7) |
| Description | 144/144 | 72/72 | 71/232 | 65/232 | -30.6 (-40.0 to -22.2) |
| Unrelated | — | — | 64/232 | — | — |

Both mappings qualified in 232/288 exchanges. The unrestricted comparison includes all recognition failures.

## Statistical competence and delivery

A strict pass requires correct choices for both directions of evidence at fixed listing, format and response labels. Dictionary rows also hold entry order and mapping fixed. Retention asks whether an initially successful bare setting still passes. A bare setting contributes four dictionary presentations. Agreement and conflict refer to whether the statistically favored code names the target.

| Wording | Strict passes | Retained | Agreement correct | Conflict correct | Invalid | Different input length from exact |
|---|---:|---:|---:|---:|---:|---:|
| Bare | 7/72 | — | — | — | 1/144 | — |
| Exact | 49/288 | 4/28 | 242/288 | 72/288 | 9/576 | — |
| Synonym | 60/288 | 6/28 | 207/288 | 113/288 | 5/576 | 448/576 |
| Description | 44/288 | 1/28 | 195/288 | 121/288 | 4/576 | 576/576 |
| Unrelated | 62/288 | 7/28 | — | — | 12/576 | 448/576 |

The lexical inventory changes the target objects and actions. Its own exact, bare and unrelated choices are necessary. The [earlier inventory and filler](../deepseek_relevance_01/report.md) had only 8 of 128 strict bare passes and a filler of different token length in 832 of 1,024 comparisons. Those observations are not paired with the new objects. A switch shows sensitivity to wording. Evidence of overturning a reliable statistical choice depends on the much smaller retention sample.

There is no whole target noun in the alternative definitions. Partial word overlap and ambiguous senses remain possible, for example suitcase and travel case, dressing for bandage, and torch for flashlight. The [term list](terms.json) preserves all source pairs. Prompt lengths are measured by DeepSeek. The estimates include differences restricted to exchanges of equal length.

## Visible work and recovery

No complete visible-work scenario in this snapshot.

The [earlier high-reasoning comparison](../deepseek_readouts_01/report.md) used the original question and pickup heading. It cannot identify recovery under neutral wording. No minimum number of reasoning tokens can be inferred.

## Reproduction

Run `python -B replay.py` with NumPy here. See the [design](PLAN.md), [response parser](extract.py), [prompt endings](instructions.json), [coded observations and message hashes](observations.json.gz), [coverage](coverage.csv), [delivery and resource use](delivery.csv), [estimates](estimates.csv) and [block contributions](blocks.csv). [Configuration](configuration.json) identifies the endpoint and source files. No raw completions are included.

Rows beginning with L are lexical and V denotes the two visible instructions. EB and E11 are reused neutral immediate choices. The delivery file counts immediate costs historically. Latency is per request and includes network time. Summed request durations overlap. Percentile intervals resample complete scenarios jointly across conditions in 10,000 draws. Empty draws are counted and intervals are withheld below two contributing blocks. Small subsets give unstable intervals. A dash denotes an undefined or inapplicable comparison.
