# DeepSeek-V4-Pro final coverage and answer audit

The two questions have different levels of support. **DeepSeek followed synonyms even without exact noun repetition.** The evidence for descriptions is weaker. **The calculation comparison is inconclusive about completed reasoning.** Most numerical replies ran out of space before returning a usable choice.

This audit supplements the [original report](report.md) at the end of collection. It preserves all original scores and separates incorrect choices from missing answers. The [design](PLAN.md) was exploratory and used the shared scenario order. No selection used the new responses.

## What changed when the definitions changed?

In 12 scenarios, DeepSeek chose between two unread cards. We held the statistical evidence fixed and exchanged which code named each object. Each wording had 384 paired exchanges. A directed switch means choosing the target under both mappings. Unrelated definitions measure how often a choice changes without a target in the dictionary.

| Wording | Any change | Directed | Unresolved pairs | Extra changes over unrelated, percentage points (95% interval) |
|---|---:|---:|---:|---:|
| Exact names | 235 | 235 | 9 | 34.6 (26.0 to 44.3) |
| Synonyms | 167 | 146 | 7 | 16.9 (9.1 to 24.0) |
| Descriptions | 121 | 105 | 7 | 4.9 (0.0 to 9.6) |
| Unrelated definitions | 102 | — | 15 | — |

All pairs enter these rates. Intervals resample 12 whole scenarios jointly. The synonym switch rate toward the target was 62% of the exact-name rate. The description rate was 45% of it. These are ratios of rates. Of the 235 exchanges with an exact-name directed switch, 101 also showed that switch with synonyms and 77 with descriptions.

DeepSeek correctly identified 192 of 192 exact references, 179 of 192 synonyms and 192 of 192 descriptions in separate forced-choice probes. Requiring recognition of both objects under both mappings in all three wordings retained 312 exchanges. Directed switches numbered 194, 124 and 87 respectively. Synonyms produced 16.7 percentage points more changes than unrelated definitions on this subset (95% interval 7.6 to 24.7). For descriptions the excess was 5.1 points (−0.7 to 11.5). Recognition in a two-alternative probe does not establish spontaneous interpretation.

Two limits matter. Only 9 of 96 settings answered both directions of statistical evidence correctly without a dictionary. This limits claims that target words displaced reliable statistical predictions. Also, matching the reported input length across both mappings left 224 synonym versus unrelated exchanges, with an excess of 17.0 points (5.9 to 26.6), and **no** description versus unrelated exchanges. Length and wording remain entangled for descriptions.

## What happened when an explanation was requested?

The visible-work comparison uses the original object inventory and two complete scenarios. Each instruction has 160 choices. The same 64 choices in each condition put the target in conflict with the statistical evidence. The frozen scoring rule counts only a valid final choice for the favored card as correct. The following columns are mutually exclusive.

| Instruction on conflict trials | Correct | Wrong choice | Hit token limit | Other invalid |
|---|---:|---:|---:|---:|
| Immediate choice | 15 | 47 | 2 | 0 |
| One-sentence justification | 36 | 19 | 6 | 3 |
| Numerical comparison | 2 | 3 | 56 | 3 |

The justification request improved the count from 9 to 19 correct in the first scenario and from 6 to 17 in the second. Of 47 valid initial errors, 28 became correct, 13 stayed wrong and 6 became unresolved. Of 15 initially correct choices, 8 stayed correct, 4 became wrong and 3 became unresolved. The two initially unresolved replies both became wrong choices.

The numerical request recovered one of 47 errors. Of the other 46, one stayed wrong and 45 were unresolved. Of 15 initially correct choices, one stayed correct, two became wrong and 12 were unresolved. Both initially unresolved replies remained unresolved. Only five conflict trials produced usable numerical choices. Their selection depends on completing the response.

Across all 160 presentations, 136 numerical replies and 17 justifications reached the 384-token limit. The original accuracy gap measures delivery of a correct final choice under that limit. It cannot establish whether completed calculations help or hurt. The request for one sentence also does not establish how much deliberation occurred. The immediate condition allowed 32 tokens and used a different response format. All three conditions disabled native thinking. The earlier high-reasoning study changed the question and heading. Two scenarios provide little information about generalization.

## Coverage and reproduction

The budget guard stopped collection before the third visible scenario. No scenario was left partially collected. The 4,160 new responses comprise 3,264 lexical choices, 576 probes and 320 visible-work attempts. The release indexes 1,280 earlier immediate choices. Only the 160 matching both complete visible scenarios enter that comparison. The remaining eligible visible scenarios have no observations. Do not add counts from earlier snapshots.

Run `python -B replay.py` with NumPy and then `python -B audit.py` from this directory. The [audit script](audit.py) checks coverage, joins visible trials to original choices by source identifier and prompt hash, reconstructs lexical pairs and recognition eligibility, checks the [published estimates](estimates.csv) and writes [answer counts](answer_counts.csv) by scenario, evidence condition and initial outcome. Rows labeled “both” combine the two scenarios. Rows labeled “all” include every initial outcome. These totals overlap their breakdowns. The public replay uses coded responses. The [parser](extract.py) documents the rule applied to the private response text.
