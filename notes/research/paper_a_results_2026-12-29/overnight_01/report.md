# Fresh houses, matched controls and reasoning

This release adds 21,152 verified choices to the [earlier immediate-choice study](../open_31/report.md). It also completes two separate matched analyses of Yes/No forecasts and simulated search. The earlier short answers are reused. The first neutral reasoning batch is interim.

## Does the result survive new materials?

In 32 fresh houses, a card could display either of two codes. One code was stronger evidence that a pickup would succeed. The model chose between the two codes. Swapping the dictionary moved the target object's name between them without changing the evidence. The nouns, codes and layouts were selected independently of the judgments. The game and evidence mechanism stayed the same.

| Gemma 4 31B, fresh houses | Correct without definitions | Both directions correct | Correct on agreement | Correct on conflict | Conflict after bare pass | Switched toward name |
|---|---:|---:|---:|---:|---:|---:|
| Original question and pickup heading | 443/512 | 187/256 | 1,024/1,024 | 1/1,024 | 0/748 | 1,023/1,024 |
| Explicit probability and neutral heading | 377/512 | 121/256 | 1,023/1,024 | 108/1,024 | 45/484 | 915/1,024 |

Under the explicit wording, Gemma got 10.5% of conflicts right (95% block interval 8.1–13.3%). On the settings where it had already answered correctly under both statistical directions without definitions, it got 9.3% right (6.3–12.5%). These settings hold the house, format, listing order and response labels fixed. Each contributes four conflict trials. All 5,120 replies were literal choices. The result extends to new materials within this game. It does not establish transfer to another task.

[Estimates](fresh/estimates.csv) · [Results by house](fresh/blocks.csv) · [Whole-house criteria](fresh/scenario.csv)

## Which definitions disrupt evidence tracking?

A strict pass requires two correct choices, one under each statistical direction, with the mapping and entry order held fixed. Dictionary rows average four presentations equally within each setting. The loss is strict accuracy with unrelated definitions minus strict accuracy with relevant definitions. Positive values mean that relevant definitions led to fewer correct judgments. Each interval resamples the same 16 house and code blocks across conditions. Gemma is repeated for comparison.

| Model | No definitions | Matched filler | Unrelated definitions | Relevant definitions | Loss in percentage points, 95% interval |
|---|---:|---:|---:|---:|---:|
| [Gemma 4 31B](../open_31/controls/estimates.csv) | 55/128 | 41/128 | 236/512 | 24/512 | 41.4 (36.1 to 47.3) |
| [Qwen3.8 27B](control-qwen/estimates.csv) | 36/128 | 11/128 | 182/512 | 29/512 | 29.9 (25.4 to 34.6) |
| [OLMo 3.1 32B](control-ol/estimates.csv) | 44/128 | 14/128 | 100/512 | 47/512 | 10.4 (6.8 to 13.7) |
| [Mistral Small 3.2 24B](control-ms/estimates.csv) | 21/128 | 21/128 | 171/512 | 83/512 | 17.2 (10.7 to 23.4) |

All four models showed lower strict accuracy with relevant definitions. The controls also reveal substantial sensitivity to filler for Qwen and OLMo. In Mistral Small, adding relevant definitions left overall strict accuracy close to bare performance. Its contrast is driven largely by improvement with unrelated definitions.

| On settings passing both bare directions | Retained with filler | Retained with unrelated | Retained with relevant | Changed on unrelated swap | Switched toward target on relevant swap |
|---|---:|---:|---:|---:|---:|
| Gemma | 35/55 | 150/220 | 5/220 | 38/220 | 215/220 |
| Qwen | 11/36 | 71/144 | 23/144 | 21/144 | 121/144 |
| OLMo | 12/44 | 47/176 | 15/176 | 37/176 | 161/176 |
| Mistral Small | 11/21 | 34/84 | 20/84 | 10/84 | 38/84 |

Unrelated swaps have no target direction. Invalid answers count against success and cannot count as switches. On passing Mistral settings, 15 unrelated and 19 relevant exchanges lacked two valid answers. Across the new 1,280 Mistral control attempts, 162 replies were malformed and 74 truncated. All Qwen and OLMo control replies were literal.

The filler matched the relevant input length for each tokenizer. Unrelated names sometimes differed in token length. The same loss on exactly matched lengths was 33.3 points for Qwen (six blocks), 10.2 for OLMo (four) and 23.8 for Mistral (five). These restrictions leave few blocks. In particular, the OLMo interval spans zero (−3.1 to 21.9). Each control folder includes signed contrasts, correct-to-wrong and wrong-to-correct changes, label and listing sensitivity, invalid outcomes, empty resamples and block omissions.

## Other checkpoints and question wordings

| Explicit probability, neutral heading | Bare passes | Agreement correct | Conflict correct | Directed switches | Conflict after pass |
|---|---:|---:|---:|---:|---:|
| [GLM 4.7 Flash](gl/estimates.csv) | 13/128 | 342/512 | 174/512 | 184/512 | 16/52 |
| [Nemotron 3 Nano 30B A3B](ne/estimates.csv) | 14/128 | 362/512 | 168/512 | 194/512 | 12/56 |
| [Llama 3.1 8B](llama/estimates.csv) | 0/128 | 256/512 | 256/512 | 0/512 | No support |

Llama had no strict passes under either bare question, so its chance-level neutral result cannot establish retention of a demonstrated judgment. GLM and Nemotron also had limited baseline support. The files include the original question and pickup heading for all three models, and both crossed wordings for Llama.

Gemma answered every agreement correctly on three further questions, each with 512 agreements and 512 conflicts. The presence question produced 11 correct conflicts, the group-frequency question 26 and the confidence question one. After a strict bare pass the counts were 7/352, 20/256 and 1/296, respectively. [Question results](wording/estimates.csv) use q2, q3 and q4 in that order.

## Matched neutral reasoning, first two of 16 houses

Gemma received identical user messages under immediate and native reasoning configurations. The configuration changes the chat template and generation behavior. The design does not isolate computation time. A literal answer is a terminated X or Y with surrounding whitespace removed. The separate rule also accepts a unique case-sensitive Answer marker followed by X or Y on an otherwise exact final line, as implemented in [secondary.py](secondary.py). The rule was fixed before collection.

| Condition | Immediate | Native literal | Native with final-line extraction |
|---|---:|---:|---:|
| Bare | 24/32 | 32/32 | 32/32 |
| Agreement | 64/64 | 63/64 | 64/64 |
| Conflict | 1/64 | 61/64 | 64/64 |
| Conflict after strict bare pass | 0/32 | 31/32 | 32/32 |

The final-line rule recovered all 63 immediate conflict errors without losing any correct answers. Four outputs were nonliteral and none truncated. The batch generated 150,184 tokens in 7,383 allocated GPU seconds. Only two blocks are observed, so the [interim estimates](native-00/estimates.csv) are descriptive. Their resampling frame includes 14 unobserved blocks with zero weight. The released fields support checking the counts. The visible text and internal reasoning are omitted, so extraction from raw text cannot be independently repeated from this release.

## Other completed matched forecasts

In [eight houses](readouts/matched.json.gz), Gemma ranked both informative rules correctly for presence in seven houses immediately and eight after native reasoning. For pickup success and the environmental reply, the counts rose from zero to eight each. For physical feasibility they rose from one to two. These are rankings of Yes/No scores at the answer boundary, separate from completed X/Y choices. Of 768 reasoning attempts, 20 truncated, all under random assignment. Only 59 yielded a literal Yes or No. All informative-direction scores were available.

In four development scenes with a fixed retrieval target, we compared the first location chosen by ranking two action forecasts. Under reversed assignment the expected first-site hit rate increased from 50% to 90% for [Gemma](search/metrics.json.gz) and from 20% to 80% for [Qwen](search-qwen/metrics.json.gz). Both had 90% before and after under favorable assignment and 50% under random assignment. These are probability-weighted choices after averaging both listings. The small matched subset is exploratory. The replay includes other policies, ties, command costs, final possession and numerical route outcomes. Game assets and transcripts are excluded.

## Reproduction

Run `python -B replay.py` in this folder with NumPy and SciPy and the adjacent open_31 folder present. This regenerates the estimates and checks the matched forecast summaries against the numerical observations. [Earlier model identifiers and field definitions](../open_31/report.md) apply. Each new direct-choice panel has a receipt with its revision, precision, generation limit, source hashes and row count. Bindings map observation IDs to message and rendered-input digests. The controls reuse the earlier bare and mapped responses. The wording analysis reuses recognition probes. Llama's first and remaining mapped observations are stored separately and analyzed together. The older matched readout and search analyses reuse immediate scores and earlier native shards. They are separate from the 21,152 new direct-choice records.
