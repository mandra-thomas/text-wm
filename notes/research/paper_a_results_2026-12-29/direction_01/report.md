# When the frequencies reverse, does the answer change?

We paired choices of unread cards without definitions. Within each pair we held the house, evidence format, statistical listing and assignment of codes to X and Y fixed. We reversed which code predicted higher pickup success. We decoded each response back to a code before comparing the answers.

**On the explicit question, Gemma and Qwen always moved in the right direction when they changed codes. They usually kept the same code.** OLMo 3.1 reversed incorrectly twice. These models show evidence sensitivity alongside substantial presentation dependence.

## Immediate choices on the original 16 houses

There are 128 attempted pairs per checkpoint. A complete pair has two literal answers. The change column uses all attempts. Directional accuracy uses only changes. The net column subtracts wrong changes from right changes and divides by attempts.

| Checkpoint | Complete | Right | Wrong | Same | Invalid pair | Change | Right among changes | Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 31B | 128 | 55 | 0 | 73 | 0 | 43.0% | 55/55 | 43.0% |
| Qwen3.8 27B | 128 | 36 | 0 | 92 | 0 | 28.1% | 36/36 | 28.1% |
| OLMo 3.1 32B | 128 | 44 | 2 | 82 | 0 | 35.9% | 44/46 | 32.8% |
| Mistral Small 3.2 24B | 67 | 21 | 0 | 46 | 61 | 16.4% | 21/21 | 16.4% |
| EXAONE 4.5 33B | 128 | 14 | 15 | 99 | 0 | 22.7% | 14/29 | −0.8% |
| GLM 4.7 Flash | 128 | 13 | 9 | 106 | 0 | 17.2% | 13/22 | 3.1% |
| Nemotron 3 Nano 30B A3B | 128 | 14 | 1 | 113 | 0 | 11.7% | 14/15 | 10.2% |
| DeepSeek V4 Pro | 124 | 8 | 4 | 112 | 4 | 9.4% | 8/12 | 3.1% |
| Llama 3.1 8B | 128 | 0 | 0 | 128 | 0 | 0% | Undefined | 0% |
| OLMo 2 7B | 128 | 0 | 0 | 128 | 0 | 0% | Undefined | 0% |
| Mistral 7B | 0 | 0 | 0 | 0 | 128 | 0% | Undefined | 0% |

The 95% scenario-block intervals for the change rate are 35.9–50.8% for Gemma, 23.4–32.8% for Qwen and 27.3–43.8% for OLMo 3.1. The smaller Llama and OLMo always selected Y. A fixed letter can make code A and code B look equally frequent when assignments alternate. Across the 32 house-format combinations, Gemma always picked the first statistically listed code in nine and Qwen in fifteen. X is always the first response option, so the label and its displayed position cannot be distinguished.

Gemma changed correctly in 59/64 table and 39/64 ticket pairs on the original question, falling to 44/64 and 11/64 on the explicit question. Fresh explicit choices changed correctly in 91/128 table and 30/128 ticket pairs. None reversed incorrectly. With native reasoning, Gemma reversed correctly on all 128 original pairs. On the explicit question with all 16 houses now verified, Gemma reversed correctly on 128/128 pairs under letter-only scoring and 128/128 under final-line scoring. The two panels use the same houses with different prompts. See the [matched neutral comparison](../neutral_01/report.md) for accuracy and recovery.

This update replaces the earlier eight-house neutral subset with all 16 houses. The neutral rows now use the sample name `neutral_complete`. The other panels and their estimates are unchanged.

## Does the effect persist after stricter checks?

The table uses the explicit question, neutral heading and fresh Gemma frequency tables. For each qualifying bare presentation we examined four exchanges, crossing both directions and definition orders. The named code agrees with the frequencies in one choice and conflicts in the other. A directed switch requires two valid choices that both follow the name.

| Bare requirement | Settings out of 128 | Houses out of 32 | Agreement correct | Conflict correct | Directed switches |
|---|---:|---:|---:|---:|---:|
| No restriction | 128 | 32 | 512/512 | 77/512 | 435/512 |
| Both directions | 91 | 32 | 364/364 | 41/364 | 323/364 |
| Both directions under both questions | 89 | 32 | 356/356 | 40/356 | 316/356 |
| Every listing and label assignment | 32 | 8 | 128/128 | 22/128 | 106/128 |
| Every presentation under both questions | 24 | 6 | 96/96 | 18/96 | 78/96 |
| Every presentation across both formats | 0 | 0 | Undefined | Undefined | Undefined |

All contributing exchanges were complete. Conflict accuracy was 17.2% (95% block interval 10.2–23.8%, leave-one-block-out range 15.2–19.6%) in the eight-house subset and 18.8% (9.4–27.1%, range 16.2–22.5%) in the six-house subset. Only one fresh ticket house passed every presentation. No fresh house passed all presentations in both formats. These sensitivity checks describe selected settings. They cannot establish general competence beyond that support. For a comparison of generic disruption with target following, see the [matched unrelated exchanges](../exchange_01/report.md).

## Checks, dependence and files

Independent uniform guesses would give 25% correct reversals, 25% incorrect and 50% unchanged. This reference cannot account for stable preferences. The sign reference in [distribution.csv](distribution.csv) swaps the favored directions jointly throughout each scenario and code block. It preserves choices, missingness, label and listing tendencies and the number of changes. It enumerates the two-sided reference probability of a net imbalance at least as large under independent block sign symmetry. The symmetry assumption is illustrative. The selection and fixed prompts do not warrant a randomized-treatment interpretation.

On complete pairs a correct reversal contributes two correct answers, a wrong reversal zero and an unchanged pair one. We checked that wrong reversals equal complete pairs plus right reversals minus individual correct answers. The net rate among complete pairs is twice individual accuracy minus one. The decomposition explains the behavior behind accuracy and supplies no independent confirmation of that same statistic.

[Pair records](pairs.csv) encode A as 1 and B as −1. The listing and label signs identify the code listed first and the code assigned X. [Fixed choices](fixed.csv) check all eight responses per house and format. Positive signs indicate A, X and first statistical position respectively. Blank entries indicate no constant choice or incomplete support. [Support](support.csv) distinguishes qualifying settings, scenarios, all exchanges, valid choices in each direction and complete pairs. Both-format criteria require every presentation in both formats, with the two-question version requiring both wordings too.

[Estimates](estimates.csv) report all-attempt and complete-pair reversal rates, change, net, accuracy among changes, exchange outcomes and coverage. We sampled the original 16 or fresh 32 scenario and code blocks intact 10,000 times. Empty denominators remain undefined. Zero-width intervals describe the observed resampling support. [Block contributions](omissions.csv) include every omission. The question keys q0 through q4 mean original, explicit probability, presence, group frequency and confidence. The last three are separate Gemma checks. Model keys follow [models.csv](../open_31/models.csv). Earlier overlapping releases are counted once per analysis. Separate Yes/No forecasts and dictionary-only controls do not constitute bare unread-card choices.

Run [replay.py](replay.py) with Python and NumPy in a full results checkout, then [check.py](check.py) for a second reconstruction of the focal counts using source identifiers. [Input hashes](inputs.json) pin the source files. This retrospective analysis does not alter the registered inclusion rules.
