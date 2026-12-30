# Replaying the paired reasoning analyses

From this directory in a checkout of the results branch, run with Python 3, NumPy and SciPy and keep assertions enabled.

```sh
python3 -B ../balance/balance.py ../sensitivity . gemma qwen
python3 -B verify_matched.py
python3 -B margins.py
python3 -B exchange.py
cd ..
shasum -a 256 -c SHA256SUMS
```

## Goal and question experiment

The files named for each model alone contain 768 planned prompts. A null native record is uncollected. A native record without log probabilities is an observed, unavailable score. The corresponding labels file retains literal, explicitly stated and missing judgments. The earlier [methods](../update_2026-12-30/reproduce.md) and [estimator](../sensitivity/matched.py) apply. The balance files contain all four goal and question cells, changes in their interactions, every ranking, presentation assignment and leave-one-house-out summaries. The independent verifier calculates signs from source log probabilities and checks the original immediate records.

Each row in [margins.csv](margins.csv) compares the same house, listing, definition order, goal, question and mapping. The two rule gaps appear in the columns beginning with F and R. The margin column uses the quantity called J in the older mapping cells. The preference column uses the quantity called K in the older paired mappings. This report uses K for the signed margin only. The preference involves both mappings so its value is repeated on the two corresponding rows. The [house summaries](houses.csv) give equal weight to each of the four goal and question combinations. The [omission analysis](omissions.csv) removes whole houses.

## Comparative dictionary experiment

The two compressed comparative files contain one row per generated reply. The ID gives the panel, response mode, scenario, dictionary, target-present count for code A, listing, definition order and displayed code. Definition order is absent for bare cards. A scenario contributes 40 replies in each acquired mode. The same short reply supplies both an immediate score and a completed judgment. The native prompt uses identical messages with reasoning enabled. The worked prompt asks the same question, changing the response instruction.

The question is “Is success more likely than failure?” The direct and native suffix is “Answer Yes or No only.” The worked suffix is “Show the calculation and explain your answer. End with a separate line containing only Yes or No.” Each then ends with a newline and “Answer:”. Both use the pinned tokenizer chat template with generation prefix and system message. For direct and worked replies Gemma uses its default empty thought and Qwen disables thinking. Native generation enables thinking and sets medium effort on Qwen. See the [Gemma template record](../categorical/gemma-record.json) and [Qwen template record](../categorical/qwen-record.json) for file hashes. The new configuration files give exact revisions, tokenizer and weight manifest identifiers, generation limits, software and device, together with source hashes. Inference used one prompt per call, bfloat16 weights and operations on H100, float32 normalization, greedy decoding, one beam, cache enabled, no forced ending. Timings are measured seconds per call, excluding load and queue delays.

For each row, message and rendered input hashes identify the exact measurement. The lp and logits arrays use Yes then No. Mass is their combined probability. Winner is the unrestricted vocabulary ID and first is the token actually generated at that position. Position zero is the prompt prefill. A native position comes immediately after a checked nonempty reasoning segment, with no terminal token at that position. For worked answers, position zero forecasts how the explanation begins. It supplies no score for the eventual conclusion. Only completed worked decisions enter the ranking analysis. Raw prose is excluded. The literal field requires exactly Yes or No after stripping whitespace, using the last line for worked replies. The explicit field applies a separate deterministic text rule allowing unambiguous punctuation, marked answers and explicit comparative conclusions. These are text classifications, not human labels. Truncation is distinct from a completed unparseable response.

The [exchange table](exchange.csv) uses the previously specified six-decimal log probabilities, subtracted as integer millionths. The additional exact rows keep the full stored float32 precision as a sensitivity analysis. Binary readouts use one for Yes and zero for No. Averages precede the comparison of codes. Individual pools the four presentation combinations after testing each separately. AA through BB identify statistical listing and dictionary order. Each distinct bare ranking is counted once in the bare columns. Each definition order is compared with its shared bare ranking for the conflict columns, using exchange for favorable assignment and alignment for reversed assignment. Those four columns subdivide cases with a correct bare ranking. Ties require available values. In either joint or exchange tests a missing input takes precedence over a tie.

The [cohort file](cohorts.json) gives exact scenario IDs and measured costs on each intersection. Paired changes subtract short from later, taking within-house means on common resolved outcomes, then resampling houses or code blocks with replacement 10,000 times using seed 291529. Four consecutive scenario IDs share a code block. Small samples and identical answers can produce degenerate intervals. Individual observations sharing a scenario are dependent.

## Prespecified two-format check

[validate.py](validate.py) takes a separate completed Gemma generation export. It has no inference capability. When available, run `python3 -B validate.py DIRECTORY` with validation.json.gz and validation-config.json there. The program uses the archived [first-token records](../categorical/report.md) for comparison and saves validation-results.json. The primary endpoint is the ticket minus table difference in strict literal switch rates less that same difference in continuous generation-prefill switching, over the same 512 comparisons. It uses unrounded log probabilities, the original shared bare baseline, all 16 code blocks and paired percentile resampling. Bounds conservatively allow either switch outcome for every incomplete comparison, even if a subset of observed answers already precludes a switch. The top-token and explicit-answer endpoints are secondary. This release has no completed two-format validation data.
