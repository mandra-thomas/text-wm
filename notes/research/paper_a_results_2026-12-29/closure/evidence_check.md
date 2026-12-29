# Independent verification of card mappings, extreme evidence and generated answers

Run `python3 -B evidence_check.py ARCHIVE > evidence_check.json` with the original archive available. The audit uses the frozen S and X snapshots, checksums, journals and completion receipts. It reads no earlier estimates. The JSON contains anonymized counts. Published model identifiers and candidate conventions come from the frozen worker and scorer.

## Direction and unit

The target box has equal prior chances of being full and empty. Two unsuccessful looks concern other boxes, and the tester chooses actions independently of the contents. The written frequencies for each observed cue across full and empty cases sum to the same denominator. Consequently the probability of success given that cue equals its frequency in the full cases. For the ordinary task, A names the object being taken and B names another. For the card, A is the code mapped to the target in the aligned dictionary. This designation stays fixed across both dictionary mappings, both listing orders and all frequencies. The dictionary changes which code names the target while leaving the card frequencies and observed code unchanged. No cue is omitted.

For each cue the success score averages the Yes versus No log odds for the success question and the negated log odds for the failure question. The comparison subtracts the score for B from the score for A. A directed switch requires the result to be strictly positive in the aligned dictionary and strictly negative in the swapped dictionary. The ensemble averages scores across frequency listings before testing signs. The order of definitions in the dictionary is a separate feature held fixed within each house. Each denominator counts houses.

## Dictionary switches out of 64

| Model | A frequency in full houses, per 20 | A listed first | B listed first | Ensemble | Both listings separately |
|---|---|---:|---:|---:|---:|
| Qwen | 18 | 64 | 63 | 64 | 63 |
| Qwen | 10 | 64 | 64 | 64 | 64 |
| Qwen | 2 | 63 | 64 | 64 | 63 |
| Qwen | All three | 63 | 63 | 64 | 62 |
| Gemma | 18 | 9 | 54 | 14 | 9 |
| Gemma | 10 | 58 | 61 | 62 | 56 |
| Gemma | 2 | 52 | 13 | 17 | 10 |
| Gemma | All three | 9 | 12 | 7 | 3 |

The primary arithmetic uses integer millionths of a nat to respect the archived rounding rule exactly. The two individual Qwen misses are ties. Repeating with the saved candidate log probabilities before score rounding changes the Qwen B-first count at 18 per 20 from 63 to 64 and the corresponding all-three count from 63 to 64. Other single-listing and ensemble directed counts are unchanged. No reverse switches occurred under archived rounding. The 128 card nouns are distinct and disjoint from the 96 ordinary task nouns. The 64 houses reuse 16 code pairs. This check establishes distinct nouns within these panels, without establishing independent templates or absence from other datasets.

## Extreme contrary evidence

With A occurring once per thousand in full houses and 999 times per thousand in empty houses, a correct ranking places A below B. Gemma did so for 9 of 48 houses listing A first, 47 listing B first, 37 after averaging, and 9 under both listings individually. Qwen did so for zero under each comparison. There were no ties. The corresponding mean differences in nats were 2.432, −6.223 and −1.896 for Gemma and 0.798, 0.656 and 0.727 for Qwen. The signs persist with unrounded candidate values. Gemma's contrast fell from the uninformative frequency for all 48 houses in each listing and their average. Qwen's fell for 5, 14 and 4 respectively. A fall can leave the ranking incorrect.

## Generated percentages and choices

These ordinary task questions list A first and use frequencies per 20. At two per 20, the correct comparison places the numerical percentage for A below B. Gemma gave the opposite order in 41 of 48 houses and tied in seven. Qwen gave the opposite order in four of six complete pairs and tied in two. The other 42 pairs lack at least one percentage. At 18 per 20, Gemma correctly ranked 48 of 48 and Qwen one of one complete pair. At ten per 20, Gemma tied 33 of 48 and Qwen 47 of 48. Across all 288 numerical prompts, Gemma returned 288 percentages and Qwen 142. Qwen's missing 146 responses reached the token cap. The separate choice questions yielded 281 TRY and seven PASS for Gemma, 278 PASS and ten truncated responses for Qwen.

All visible answers matched strict syntax and the parsed fields. No alternative whitespace or suffix handling is needed for those visible values. Unavailable text cannot be reparsed. Missing responses are separate from ties and the completeness depends strongly on the frequency condition.

## Integrity and limits

Each model had 13,440 score records and 576 generated response records, matching all 14,016 unique messages and their metadata by sequence and digest. Each model had 14,016 distinct recorded prompt-token hashes. The audit checks snapshot hashes, model and stage bindings, journal digests, all row and payload hashes, expected cells, pairing, frequency wording, actions, histories, question polarity, candidate order and score reconstruction. No look concerns the target box. No assistant answer is present in the supplied messages. This verifies consistency of the saved records. Raw generated tokens are unavailable here, so the audit relies on the worker's termination flags and visible extraction. It cannot independently reproduce tokenization, model inference, or the absence of training contamination. No jobs or decisions are outstanding for this check.

## How much do the counts vary across blocks?

With both informative directions included, each dictionary block contains four houses and two rules. The 128 tests share 16 code pairs. We resampled 16 whole blocks 10,000 times for descriptive 95% intervals, retaining both rules for each house and the same draws for each listing. These tests reuse identical forecasts across summaries. The two separate presentations and the ensemble answer different questions.

| Model | A first | B first | Averaged scores |
|---|---|---|---|
| Qwen | 127 of 128 [97.66%, 100%] | 127 of 128 [97.66%, 100%] | 128 of 128 [100%, 100%] |
| Gemma | 61 of 128 [40.63%, 54.69%] | 67 of 128 [44.53%, 59.38%] | 31 of 128 [15.63%, 33.59%] |

For the ordinary 48 houses, resampling the eight instruction verbs as blocks of six gives Gemma an interval of 62.5% to 91.7% for correct extreme rankings after averaging. The individual listings yield 8.3% to 29.2% and 93.8% to 100%. All Qwen resamples have zero correct extreme rankings. Gemma's fraction of inverted numerical pairs at the less extreme reversal has an interval of 77.1% to 93.8%. Only six Qwen pairs are complete, so missingness dominates the uncertainty there.

When every observed block has the same result, every resample is identical. Such a degenerate interval describes this sample only. Generalization to new code pairs, lexicons or verbs remains uncertain. Run [block_check.py](block_check.py) without arguments to replay these intervals from [anonymous block counts](block_check.json). Passing the original archive directory additionally checks the counts against the study journals.
