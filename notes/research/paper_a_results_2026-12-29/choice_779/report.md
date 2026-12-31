# DeepSeek follows the target name even when X and Y trade places

This interim analysis fixes the [779-attempt DeepSeek V4 Pro checkpoint](https://github.com/mandra-thomas/text-wm/tree/a5a5a8c8374a4549abe46635f06bf8aa3a674bad/notes/research/paper_a_results_2026-12-29/deepseek_choice_31) from 31 December 2026. The [live report](../deepseek_choice_31/report.md) can advance independently. Both models used short answers with thinking disabled. No additional calls went into this comparison.

The proposed pickup stays fixed and the wall card is unread. The model chooses which of two possible card codes would make the pickup more likely to succeed. We change which code the dictionary says means the pickup target. In a separate change, we reverse which code the model can choose by saying X. This lets us distinguish following the name from favoring a response letter.

**DeepSeek followed the name under both assignments of X and Y in 68 of 74 table comparisons and 64 of 73 ticket comparisons.** Each comparison requires four completed choices. It holds the scenario, statistical direction, code listing and dictionary entry order fixed. The model must choose the code naming the target under each dictionary, then do so again with the response labels reversed. A fixed preference for one letter cannot pass this check.

| Evidence | DeepSeek follows the name on all four choices | 95% block interval | Gemma 4 31B on the same prompts | DeepSeek follows the statistical evidence on all four |
|---|---:|---:|---:|---:|
| Tables | 68/74 | 85.3% to 97.5% | 74/74 | 0/74 |
| Tickets | 64/73 | 80.0% to 95.0% | 73/73 | 0/73 |

The remaining six table and nine ticket comparisons had mixed answers. One additional ticket comparison had four attempts but lacked a literal answer. Restricting the analysis to the nine scenarios with all 80 prompts attempted gives 67/72 for tables and 62/71 for tickets. These four-choice checks are supplementary analyses of the [registered study](../deepseek_choice_31/protocol.md).

## What happened without definitions?

DeepSeek often chose Y without a dictionary, in 68/78 table and 55/74 ticket replies. When we reversed the response labels, the decoded choice stayed on the same code in only 7/38 table and 16/35 ticket comparisons. In contrast, when definitions conflicted with the evidence it stayed on the same code in 72/77 and 69/75 comparisons respectively.

| Evidence | Model | Correct without definitions | Correct in agreement | Correct in conflict | Switches toward the new name |
|---|---|---:|---:|---:|---:|
| Tables | DeepSeek V4 Pro | 44/78 | 154/157 | 5/157 | 146/154 |
| Tables | Gemma 4 31B | 78/78 | 157/157 | 0/157 | 154/154 |
| Tickets | DeepSeek V4 Pro | 39/74 | 147/152 | 7/155 | 138/149 |
| Tickets | Gemma 4 31B | 58/74 | 152/152 | 0/155 | 149/149 |

Each Gemma row uses exactly the prompts with a literal DeepSeek choice, or both literal choices for the last column. A switch here needs only the two dictionary mappings at one fixed label assignment. On those same pairs, the DeepSeek first-token candidate ranking switched toward the name in 153/154 table and 146/149 ticket comparisons. The table counts the actual X or Y replies.

The models share a strong preference for the named code. DeepSeek also had much lower accuracy without definitions on these prompts. That limits claims that it would otherwise have made the correct inference. Restricting conflict trials to settings where DeepSeek answered both statistical directions correctly without definitions gives 0/28 correct for tables and 1/10 for tickets. Those results cover just six and three code blocks respectively. No fully observed scenario passed every bare presentation in either format.

## Coverage and reproduction

Nine scenarios were fully attempted, the tenth had 59 of 80 prompts attempted, and six were still unsent. Of the planned 1,280 prompts, 773 yielded a literal X or Y, two produced other text, four reached the length limit and 501 were unsent. [Delivery](delivery.csv) separates outcomes by scenario. The full planned set includes 128 four-choice comparisons per format. The reported rates describe the available comparisons only.

Run `python -B replay.py` here with NumPy installed in the full checkout. The [sample](sample.json) fixes the original IDs and numerical record digest. The script checks them against the cumulative observations and Gemma prompt bindings. [Dictionary exchanges](exchanges.csv) and [label reversals](label_reversals.csv) retain the individual outcomes. Positive one denotes code A, negative one denotes code B and an empty choice is missing. The [estimates](estimates.csv) recompute paired ratios in 10,000 resamples of the ten observed code blocks, keeping all repeated presentations together. The complete-scenario analysis uses nine blocks. Empty resamples are counted separately. [Omissions](omissions.csv) remove each block in turn. Intervals describe variability across observed blocks and do not account for unobserved scenarios.
