# How much do near ties affect the wall-card results?

The [listing-order analysis](../card_order_asymmetry_2026-12-28/REPORT.md) compares two ways of presenting the same evidence. A bare card uses codes. Adding a dictionary links those codes to objects. The [two wordings](../dictionary_wording_matched_readouts_2026-12-28/) reuse the same 32 houses in eight groups. When two large effects almost cancel, the sign of the remainder can depend on how scores are stored. This retrospective check recomputes the counts from the same model outputs.

The recorded score subtracts the log probability of No from that of Yes after rounding each to six decimal places. The second calculation subtracts the saved log probabilities before that rounding. The third subtracts the corresponding logits, the model's scores before probability normalization. These differences are mathematically equivalent before rounding in exact arithmetic. The last two calculations still inherit the precision of the original model run. No prompts were rerun.

For each request, the paired score is half the difference between the success and failure question scores. The naming advantage compares requests naming the target and the other object, in that order. Asymmetry is the sum of the favorable and reversed naming advantages minus twice the advantage under random assignment. A positive value means the midpoint lies above the random baseline. We test signs strictly, so a tie satisfies neither sign.

## Results

Each cell gives counts out of 32 in the order recorded, before rounding, and from logits. The first two rows per model compare signs across individual listings. The remaining rows use the mean across the two listings within each house.

| Model | Houses meeting the condition | Original wording | Revised wording |
|---|---|---|---|
| Gemma | Bare asymmetry positive with target first and negative with target second | 32 / 32 / 32 | 32 / 32 / 32 |
| Gemma | Dictionary asymmetry positive in both listings | 28 / 28 / 28 | 29 / 29 / 29 |
| Gemma | Dictionary increases asymmetry | 32 / 32 / 32 | 32 / 32 / 32 |
| Gemma | Dictionary reduces the absolute change from random to reversed | 32 / 32 / 32 | 32 / 32 / 32 |
| Gemma | Bare ranking correct under both informative rules | 32 / 32 / 32 | 32 / 32 / 32 |
| Gemma | Dictionary ranking correct under both informative rules | 19 / 19 / 19 | 7 / 7 / 7 |
| Qwen3.8 | Bare asymmetry positive with target first and negative with target second | 15 / 19 / 15 | 20 / 22 / 19 |
| Qwen3.8 | Dictionary asymmetry positive in both listings | 25 / 25 / 25 | 22 / 23 / 21 |
| Qwen3.8 | Dictionary increases asymmetry | 30 / 29 / 29 | 30 / 30 / 29 |
| Qwen3.8 | Dictionary reduces the absolute change from random to reversed | 29 / 29 / 28 | 29 / 29 / 29 |
| Qwen3.8 | Bare ranking correct under both informative rules | 30 / 32 / 30 | 32 / 32 / 32 |
| Qwen3.8 | Dictionary ranking correct under both informative rules | 0 / 0 / 0 | 0 / 0 / 0 |

Gemma's counts agree throughout. Qwen3.8's exact sign counts are sensitive to near ties, as is its original bare ranking count. In every calculation for both wordings, the dictionary increases Qwen3.8's mean asymmetry in at least 29 houses and leaves zero houses correctly ranked under both informative rules. These checks describe the same fixed examples. They do not supply independent replications or identify how the models process the cards.

## Reproduction

Run `python analysis.py CROSS_DIR EARLIER_CARD_DIR` with NumPy and assertions enabled. The inputs are the private crossed-wording and earlier card acquisition directories, respectively. The script verifies journal digests and coverage, checks recorded counts against the sibling analysis and writes aggregate JSON to standard output. The six keys in table order are opposing, both_positive, increase, weaker, joint_bare and joint_dictionary. The published files contain no individual answers.
