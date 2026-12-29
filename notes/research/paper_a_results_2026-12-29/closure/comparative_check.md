# Original-house comparative forecasts

The audit reads `three28_ice` directly. Run `python3 -B comparative_check.py ARCHIVE` with the original archive available. It writes `comparative_check.json` beside the script. The optional `--review-dir` argument creates a fresh private randomization and refuses to overwrite an existing key.

## Independent checks and results

The 96 houses each have two listing orders, two assignment laws and two possible tasks. All 768 histories per model agree with the corresponding original or reversed-listing record before the comparative question. Each direct question and native reasoning question uses the same messages. The explained question changes only the requested answer format. The separately scored failure question reverses success and failure. Neither it nor its scores are part of the generated-answer counts.

The prompt starts box 3 full or empty with equal probability. For the assigned task, compare its count under the full-box rule with its count under the empty-box rule. Success is more likely exactly when the former count is larger. This assumes the observations of two other boxes carry no information about box 3, as intended. No history looks inside box 3, and the tester chooses actions without observing its contents. Every computed answer, order, rule and cue agrees with the stored metadata. There is no explicit posterior hint, and no exact prompt or rendered token hash repeats between practice and evaluation. These checks cannot exclude prior training exposure.

| Model | Direct correct | Explained correct | Native reasoning correct | All eight native answers correct |
| --- | --- | --- | --- | --- |
| Gemma 4 31B | 469 of 768 | 768 of 768 | 768 of 768 | 96 of 96 houses |
| Qwen3.8 27B | 418 of 768 | 687 of 768 with 46 missing | 768 of 768 | 96 of 96 houses |

All 1,536 native visible suffixes consist of exactly Yes or No, with no visible channel markers or reported truncations. Native generation used 614–3,525 tokens for Gemma and 426–1,345 for Qwen, well below 16,384. Neither model answered all eight direct questions correctly for any house. With explanations, Gemma did so on 96 houses and Qwen on 45, with at most 67 if every missing answer were correct.

Qwen's explanation mode reached 4,096 tokens 48 times. Two of those ended at the cap and supplied answers. The other 46 lacked an end token and have no saved visible text. Qwen's correct total ranges from 687 to 733 as those are varied. Two completed explanations contain opposite choices on separate standalone lines. The required last line is correct in both. Taking the first standalone choice yields 685 correct, and withholding both leaves 685 correct with 48 unresolved. This ambiguity is confined to the explained condition.

## Boundary evidence and review limits

The script checks snapshot and journal digests, job bindings, order, exact source-row hashes and score arithmetic. The collector sends the short question to native generation with its model-specific reasoning prefix. It removes the reported end token and keeps the trimmed suffix after exactly one closing delimiter, rejecting missing or duplicate closes, empty reasoning and visible channel markers. Synthetic tests of the pinned boundary function confirmed these behaviors and ignored a contradictory pre-boundary choice. A separate final-line parser reproduced all 4,608 generated-answer fields. The journals retain output hashes and visible suffixes. They omit the emitted token sequences, so actual boundary placement and end tokens cannot be independently replayed. Perfect visible answers establish performance on this finite panel. They do not establish the particular reasoning used or guarantee performance outside it.

The [randomized review sheet](comparative_answers.csv) has 4,608 randomly ordered rows with opaque IDs, the literal final line and an empty human-label column. The only nonblank answer strings are Yes and No. The 46 blanks represent missing final answers. The linking key is held separately. The sheet can check literal labels only. It cannot check explanation consistency or the hidden boundary. No human judgments have been collected.
