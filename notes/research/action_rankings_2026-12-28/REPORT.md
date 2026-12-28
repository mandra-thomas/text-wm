# Which pickup is more likely to succeed under a fixed request?

One box contains one of two equally likely objects. A machine requests the object in the box 90 percent of the time under favorable assignment and 10 percent under reversal. We hold a named request fixed and compare scores for two proposed pickups on separate copies of the same history. Under reversal, picking up the other object is more likely to succeed physically. The model never chose from a menu. Meeting a user's goal would be a different objective.

## Results

Each of 32 families contributes two requests. Sixteen families use object names for the actions and sixteen use operation codes. All three scores ranked every favorable comparison correctly on both checkpoints. The table gives the number correct under reversal out of 64, counting ties as misses.

| Checkpoint | Success | Failure oriented toward success | Average of the two |
| --- | ---: | ---: | ---: |
| Gemma-4-31B-it | 41 | 14 | 26 |
| Qwen3.8-27B | 0 | 4 | 0 |

Combining the two questions cost Gemma 15 correct rankings relative to success alone. Qwen favored the requested pickup on every paired comparison even when that pickup had only a 10 percent chance of success. This result concerns ranking pickups for one request. Ranking two requests for one pickup uses a different contrast.

Subtract the No log probability from the Yes log probability for success. Reverse that subtraction for the failure question. The paired score averages the two. No comparisons tied with these stored log probabilities. Repeating the calculation with the candidate logits changed only the failure results. Gemma had 13 correct and one tie. Qwen had two correct and four ties. Those small failure-only counts depend on numerical precision.

## Scope and replay

This retrospective analysis uses earlier Gemma observations and the Qwen supplement. We matched 768 rows per model from 5,888 evaluation records per checkpoint, selecting assigned requests with names, both pickup targets and both questions, excluding crossover trials. This includes random assignment, which provides no strictly better pickup and contributes no accuracy denominator. We matched IDs to the shared design and checked Qwen messages against the generator. Gemma's compact archive retains identifiers and scores. We checked the Qwen source journal against its verification digest.

On the Qwen failure question the zero cutoff classified 49 of 64 known practice cases correctly while 31 of 32 matched comparisons were correctly ordered. The original paired confirmation remains not assessable. The supplementary rankings describe behavior, without requiring an inference about the model's understanding. See the [practice audit](https://github.com/mandra-thomas/text-wm/blob/21d9ad065a7b0f59221caf91268ca5278eaa94da/notes/research/assignment_qualification_audit_2026-12-26/REPORT.md) and [earlier request-ranking analysis](https://github.com/mandra-thomas/text-wm/blob/21d9ad065a7b0f59221caf91268ca5278eaa94da/notes/research/overnight_qualification_2026-12-27/REPORT.md).

Run these commands here with Python 3 and NumPy.

    shasum -a 256 -c SHA256SUMS
    python3 -B replay.py > /tmp/action-ranking-replay.json
    diff -u metrics.json /tmp/action-ranking-replay.json

The input file contains anonymous counts of correct and tied comparisons per family, rule, checkpoint, numerical representation and score. The replay reconstructs the totals and pointwise 95 percent percentile intervals with 10,000 resamples of 32 intact families. It cannot reconstruct prompt matching or raw scores from counts. A constant interval on this sample gives no population guarantee.
