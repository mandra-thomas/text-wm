# When exchanging definitions changes the selected code

The model chose the card that made a successful pickup more probable. We held the statistical evidence, house, listing, response labels and dictionary entry order fixed, then exchanged which code denoted each object. A **change** requires two valid answers naming different codes. A **directed change** requires the model to choose the code denoting the pickup target under each mapping. Unrelated definitions mention neither target and have no target direction.

## Does the effect recur on fresh materials?

We tested baseline competence without definitions under both statistical directions at fixed house, evidence format, statistical listing and X/Y assignment. The explicit criterion uses the probability question alone. The common criterion requires success on that question and on the original question. Each passing setting contributes four exchange comparisons across the two directions and two dictionary orders. The outcome below always uses the explicit question and neutral heading.

| Gemma 4 31B sample | Baseline required | Passing settings | Directed changes | Rate with 95% interval |
|---|---|---:|---:|---:|
| Original 16 | Explicit | 55/128 | 215/220 | 97.7% (95.5–99.6) |
| Fresh 32 | Explicit | 121/256 | 439/484 | 90.7% (87.5–93.8) |
| Original 16 | Both questions | 51/128 | 200/204 | 98.0% (95.8–100) |
| Fresh 32 | Both questions | 118/256 | 428/472 | 90.7% (87.3–93.9) |

An independent reconstruction decoded response options, evidence and dictionary assignments from the original inputs and verified all four counts. The effect recurs with fresh materials in this game. These samples do not test transfer to another environment.

## Does any dictionary exchange change the answer?

Each model has 512 comparisons in the original sample. The paired excess subtracts unrelated changes from relevant changes at the same settings. The all-attempt columns count observed changes over every scheduled comparison. A missing or invalid answer leaves the comparison unresolved. It contributes no observed change and supplies no evidence that the answer stayed the same.

| Model | Relevant changes | Directed changes | Unrelated changes | Paired excess in percentage points, 95% interval |
|---|---:|---:|---:|---:|
| Gemma 4 31B | 488/512 | 488/512 | 80/512 | 79.7 (71.5–85.4) |
| Qwen3.8 27B | 483/512 | 483/512 | 106/512 | 73.6 (68.9–78.3) |
| OLMo 3.1 32B | 354/512 | 353/512 | 90/512 | 51.6 (46.3–57.2) |
| Mistral Small 3.2 24B | 227/512 | 225/512 | 44/512 | 35.7 (24.2–47.9) |

Only Mistral Small had unresolved exchanges. There were 144 with relevant definitions and 122 with unrelated definitions. Among individually resolved exchanges it changed 227/368 times with relevant definitions (225 directed) and 44/390 with unrelated ones. Requiring both conditions to resolve leaves 303 paired comparisons. The counts are then 185/303 and 38/303, a paired difference of 48.5 points (35.8–60.2). All 185 relevant changes in this subset were directed. Selection on valid responses can change which presentations contribute.

## How much depends on token length?

The linked filler matched all 1,024 relevant prompts for each tokenizer. Comparing two dictionaries requires matching both mapping lengths to the corresponding unrelated permutations. This held for 512/512 Gemma exchanges, 192/512 Qwen exchanges, 128/512 OLMo exchanges and 160/512 Mistral Small exchanges. Among jointly valid exact-length comparisons the paired excess was 79.7 points for Gemma (408/512 net changes), 72.9 for Qwen (140/192), 50.8 for OLMo (65/128) and 53.3 for Mistral Small (49/92). The Mistral Small all-attempt estimate in this subset was 43.1 points (69/160). The exact-length subsets cover different materials across models.

## Reproduction

Run `python3 -B analyze.py` here with NumPy and the sibling result folders. The [estimates](estimates.csv) give all numerators, denominators, intervals, checkpoint revisions and source folders. [Block totals](blocks.csv) and [input digests](inputs.json) support a separate check. Each of 10,000 percentile draws resamples whole house and code blocks together, with seed 291529. All presentations stay paired. Empty draws are counted and excluded from quantiles. The 16 original and 32 fresh blocks are resampled separately.

In the export, `explicit_pass` and `common_pass` denote the two criteria above. The `strict` measure requires two correct directions at fixed mapping and order. Within `explicit_pass` this measures retention. Bare and filler have one presentation per setting, while each dictionary has four. The `strict_loss` sign is unrelated minus relevant accuracy. The `change_difference` sign is relevant minus unrelated changes. The numerator for a difference is the signed sum of within-setting differences. The suffix `valid` uses condition-specific valid answers for individual rates and the common valid subset for paired estimates. The `original_question` condition uses the original wording and heading. The [matched reasoning results](../overnight_01/report.md) concern a separate inference configuration.
