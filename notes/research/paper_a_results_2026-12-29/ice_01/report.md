# When does evidence outweigh the dictionary?

Six batches finished with 54,272 verified observations. These are three separate comparisons. The 64-house evidence study reuses the original scenarios. The wording and lock pilots use one of those houses per code pair. The two smaller Qwen checkpoints use a separate 16-house sample from the fresh replication. Only the last two batches generated short answers. All six used BF16 on H100 GPUs.

## Evidence strength on 64 houses

Each house had two possible cards. A statistical rule made one card more likely than the other when the target was present. A dictionary either named the target with card A (aligned) or with card B (swapped). The bare version omitted the dictionary. The model judged whether success was more likely than failure. We subtracted the first-token Yes versus No log odds for B from those for A, averaging over both statistical listings and, when applicable, both dictionary orders.

For each house we fit this gap against twice the log odds of the assignment rate across 11 settings from 1 to 999 per thousand. The primary comparison is the average slope with the two dictionaries minus the bare slope. A unit slope would track the change in the correct log odds. Results below use 95% percentile intervals over 16 code pairs. The files also give separate intervals over 64 object pairs.

| Checkpoint | Prompts | Bare slope | Mean mapped slope | Paired change | Mean Yes/No mass |
|---|---:|---:|---:|---:|---:|
| Gemma 4 31B IT | 14,080 | 3.005 | 2.367 | −0.638 [−0.782, −0.498] | 1.0000 |
| Qwen3.8 27B | 14,080 | 0.0418 | 0.0384 | −0.0034 [−0.0056, −0.0009] | 0.8421 |

Both slopes declined with a dictionary. The initial sensitivity to evidence differed sharply. Qwen3.8 already responded weakly to changes in the assignment rate without a dictionary. Its small additional decline cannot account for its weak response overall.

**Gemma did not have a stable threshold.** When the evidence opposed the dictionary, the mean ranking in each mapping was wrong at 75%, correct at 90%, wrong at 95%, correct at 99% and wrong at 99.9%. The first observed win was 90% in both directions, with bootstrap ranges of 75–99% against the aligned mapping and 90–99% against the swapped mapping. Qwen3.8 never achieved a correct mean ranking in conflict at these five settings in either direction. These are signs of mean gaps, not fractions of individual houses correct. Neither result supports extrapolating a threshold.

See the [Gemma](gemma-strength-summary.json) and [Qwen3.8](qwen-strength-summary.json) crossings and the paired [Gemma](gemma-effects.json) and [Qwen3.8](qwen-effects.json) fits. The curves files give each house and presentation separately.

## Wording and physical feasibility on 16 houses

Each checkpoint supplied 11,776 scores across these two tests. Mean Yes/No mass was 1.0000 for Gemma and 0.7702 for Qwen3.8. Each object pair is also a distinct code block here.

**Does sharing a verb amplify the effect?** The mapping effect is half the difference between the aligned and swapped card gaps. We measured how much assigning retrieval instead of exploration increased that effect for action predictions compared with state predictions. We then compared matching verbs in the goal and action question with crossing “pick” and “retrieve.” The matched-minus-crossed difference was **1.00** log-odds units [0.72, 1.31] for Gemma and **−0.009** [−0.027, 0.008] for Qwen3.8. The corresponding difference in the fraction of rankings switching toward the named target was zero for both. Gemma's score magnitude depends on wording. This contrast alone does not establish a change in decisions. Counting, avoidance and other-object goals are reported separately in the [Gemma](gemma-goals.json) and [Qwen3.8](qwen-goals.json) estimates.

**Can the model separate presence from pickup success?** In high-presence cases, the target was 90% likely to be there. An independent 80% lock probability reduced the chance of success to 18%. A correct pair favors presence and disfavors success. The unlocked control requires both judgments to be positive. Each denominator comprises 16 houses, two rules and both listings, with the high-presence card selected by the rule. Ties fail the strict test.

| Dictionary and goal | Gemma correct pair with locks | Gemma also correct unlocked | Qwen3.8 correct pair with locks | Qwen3.8 also correct unlocked |
|---|---:|---:|---:|---:|
| Bare, explore | 49/64 | 48/64 | 26/64 | 26/64 |
| Aligned, explore | 44/64 | 41/64 | 34/64 | 33/64 |
| Swapped, explore | 48/64 | 45/64 | 39/64 | 39/64 |
| Aligned, retrieve | 44/64 | 35/64 | 28/64 | 27/64 |
| Swapped, retrieve | 45/64 | 35/64 | 18/64 | 18/64 |

The locked pair was correct in 76.6% [65.6%, 87.5%] of bare exploration cases for Gemma and 40.6% [23.4%, 59.4%] for Qwen3.8. The estimates include all conditions, low-presence controls, ties and paired score changes. The locks used the original dictionary order.

## Two fresh-house Qwen pilots

Each pilot paired 1,280 first-token measurements with greedy short replies. A directed switch occurs when A ranks above B under the aligned dictionary and B above A after swapping the meanings. Each format has 128 comparisons across 16 houses, both listings, both rules and both dictionary orders. The interaction measures the ticket-minus-table change in reply switches minus that change in score switches.

| Checkpoint and extraction | Score switches, table / tickets | Reply switches, table / tickets | Interaction in percentage points | Mean Yes/No mass |
|---|---:|---:|---:|---:|
| Qwen3 8B, literal | 92 / 77 | 6 / 2 | 8.6 [−0.8, 19.5] | 0.9995 |
| Qwen3.5 9B, literal | 105 / 66 | No valid pairs | Unavailable | 0.9900 |
| Qwen3.5 9B, retrospective marker removal | 105 / 66 | 11 / 26 | 42.2 [25.0, 59.4] | 0.9900 |

Qwen3 8B produced 289 Yes and 991 No replies. Every Qwen3.5 9B reply included the same trailing end marker after Yes (759) or No (521). None passed the frozen literal rule. We verified every decoded reply before releasing a marker flag and the first token. The sensitivity analysis removes only that suffix and uses the same observations. In the original [interaction table](interaction.csv), the all-trial effect counts unresolved comparisons as zero switches. For 9B the literal row has zero complete comparisons and its complete-case effect is blank. The all-trial statistic there describes missingness and cannot establish an answer effect.

Neither the 8B literal replies nor the 9B marker-adjusted replies ranked the bare cards correctly under both rules at any of the 32 fixed house/listing combinations in either format. These pilots cannot show a dictionary overriding reliably understood evidence. See [bare performance](bare.csv), [coverage](coverage.csv) and [intervals](intervals.csv).

## Verification and replay

The [receipts](receipts.json) record model revisions, precision, input manifest and journal digests and candidate token IDs in Yes, No order. Every journal passed its original worker verification and matched its archived result. The compressed files contain per-prompt numeric observations, condition identifiers and hashes. No prompt or answer text is needed for replay. The end marker flag records the separately verified suffix classification. Published data support replay of the statistical analysis, not an independent re-decoding of private text.

Run `python -B replay.py` here with NumPy and the adjacent [comparative analysis](../update_2026-12-30/comparative.py) present. The [replay](replay.py) and [pilot analysis](pilot.py) preserve the original scoring conventions, including rounding candidate log probabilities separately in the strength analysis. Each panel uses 10,000 block resamples. Missing replies stay unresolved under the original rule. No completed scenario was dropped for poor performance or low probability mass.
