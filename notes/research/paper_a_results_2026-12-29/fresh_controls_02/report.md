# Do unrelated definitions preserve evidence tracking in 32 fresh houses?

Gemma 4 31B IT followed both statistical directions on 77.1% of table comparisons with unrelated definitions and 15.0% with definitions that named the objects in the task. The drop was smaller on tickets, where tracking was already weak with unrelated definitions.

This prespecified follow-up used the explicit probability question and neutral heading. It reused 2,560 [fresh bare and relevant choices](../overnight_01/fresh/receipt.json) and added 2,048 unrelated and 512 filler choices. All 5,120 answers were valid. Generation was greedy in FP32. Both kinds of added control matched relevant prompt length in model tokens. The unrelated object names came from other pairs in a fixed cycle.

## Primary comparison

For each house, format, listing and X/Y assignment, a pair passes when both evidence directions are answered correctly. Each dictionary pair holds mapping and entry order fixed. We average over the four combinations of mapping and order within each setting. The final column gives the paired difference in percentage points with a 95% interval from 10,000 whole-house bootstrap draws. The same 32 scenario/code blocks appear in both formats.

| Format | Both correct with unrelated names | Both correct with relevant names | Drop in points |
|---|---:|---:|---:|
| Tables | 77.1% | 15.0% | 62.1 [56.3, 67.8] |
| Tickets | 21.1% | 6.1% | 15.0 [8.6, 22.1] |
| Combined | 49.1% | 10.5% | 38.6 [34.4, 42.7] |

Among the 121 of 256 settings where both bare directions were correct, the combined drop was 57.4 points [51.6, 63.6]. This qualification is specific to the listing and letter assignment. The [eight-choice scenario audit](../strict_01/report.md) requires every such setting to pass within a format.

## Individual choices and exchanges

Across formats Gemma answered 377/512 bare and 367/512 filler choices correctly. With unrelated definitions it answered 1,526/2,048 correctly. With relevant definitions it answered 1,023/1,024 agreement and 108/1,024 conflict choices correctly. At fixed evidence, exchanging relevant names changed 915/1,024 answers and exchanging unrelated names changed 132/1,024. The larger exchange effect shows sensitivity to which objects the definitions name. These data alone cannot establish the internal mechanism.

Run `python -B replay.py` with NumPy to regenerate [estimates](estimates.csv) and [block contributions](blocks.csv) from the anonymous [choices](observations.json.gz) and [filler matches](links.json). Weighted pair counts can be fractional because of the four dictionary presentations. See the [receipt](receipt.json) for model and data hashes.
