# Coverage and computational cost

**29 December 2026.** All counts are per checkpoint unless specified. The focal checkpoints are Gemma 4 31B IT and Qwen3.8 27B. Replication results and the original cards use different house rosters. A dash in a results file or an unavailable score does not imply an incorrect answer.

| Design | Existing observations | Remaining coverage |
|---|---|---|
| Ordinary pickup requests, comparative | 96 houses, two listings, 768 short, worked and native replies each. Immediate short prefill and complementary failure score. [Audit](../closure/comparative_check.md) | Native completed replies available. The original comparative study did not capture final-position logits. A distinct 16-house replay did. |
| Ordinary requests, identical complementary questions | 32 original houses, target first, 384 short forecasts. Separate initial 16-house boundary comparison uses reasoning on and off. Qwen initial batch complete. | Gemma initial batch in progress. Two further 16-house sets per checkpoint planned under the original protocol. No dictionary here. |
| Original dictionary pilot | Eight houses, exploration, pickup, three card arms, both statistical listings, fixed dictionary order per house. 384 immediate inputs. | Same 384 inputs for short and native generation each, queued. |
| Goal and question factorial | 32 houses, 12,288 immediate scores. Eight selected houses keep one joint presentation apiece, 768 native prompts including random. | [First two Qwen houses](matched.md) complete. Gemma recovery and six further batches outstanding. No short or worked arm for these exact cells. |
| Alternative readouts | [Eight original houses](readouts.md), 800 observations including label checks, exact replies and requested percentages. Both models complete. | Numerical coverage limited. No claim of calibration. |
| External ALFWorld | 4,066 immediate and 110 native probes, including ten search trials across five scenes. [Decision records](../followup/report.md) | Complete. Different environment and prompts. |
| Fresh 64-house comparative exchange | 2,560 inputs per response procedure including both dictionary layouts. Short prefill supplies the immediate score. | Short, visible explanation and native batches commissioned. No complementary event for this comparative wording. |
| Cross-model replication | [Focal original dictionary order](../replication/cross_model_results.md) verified. Bare, aligned and exchanged joint counts are 64, 47, 50 for Gemma and 62, 0, 0 for Qwen. | Five additional checkpoints with 7,680 inputs each and only the missing entry order for the focal two with 3,072 each. |
| Five assignment conditions | Existing [counts and historical controls](../counts/report.md). New matched run has 5,120 inputs on the original 32 houses with both orders and shared high or low counts. | Both queued. Single exploration and pickup setting. Gemma [code versus noun crossover](../inventory/report.md) separately pending, 1,024 inputs. |
| Evidence format | 10,240 FP32 prompts on each model across count prose, percentages, tables and tickets. Each format has 512 bare, 1,024 aligned and 1,024 exchanged. | Gemma started and Qwen queued. Interpret exchange relative to the matched bare baseline. |

On the earlier 32-house bare cards, averaging the two listings before ranking gave Gemma 32, 32, 32 and 2 joint successes for counts, percentages, tables and tickets. Qwen had 31, 32, 31 and 2. Tables and percentages are therefore especially informative. Single presentations can perform much worse. These earlier complementary questions differ from the new comparative FP32 panel.

## Measured effort

Each entry gives mean input tokens, generated tokens and seconds per forecast. The first four procedures score the factorial prompts on a single H100 with BF16, no padding and batch size one. One paired score consumes two forward evaluations. For a ranking of two codes, double the work. A random reference can be cached across informative laws for the same code and presentation. Runtimes sum the observed prompt durations, excluding queue and load time.

| Procedure | Forward evaluations | Gemma input / generated / seconds | Qwen input / generated / seconds |
|---|---|---|---|
| One complementary score | 2 | 1,050 / 0 / 0.188 | 1,057 / 0 / 0.264 |
| Average statistical listings | 4 | 2,101 / 0 / 0.377 | 2,114 / 0 / 0.529 |
| Average dictionary mappings | 4 | 2,101 / 0 / 0.377 | 2,114 / 0 / 0.529 |
| Subtract random reference, uncached | 4 | 2,105 / 0 / 0.377 | 2,118 / 0 / 0.529 |
| Two-site search, one action score | 2 | 644 / 0 / 0.142 | 646 / 0 / 0.192 |

The first Qwen factorial batch has 64 complete informative polarity pairs. Its paired immediate forecast averaged 1,061 input tokens and 0.264 seconds. Native generation averaged 1,057 input and 2,044 generated tokens, taking 88.9 seconds for two requests. The answer-position scores reuse the forward passes that generate the answers. With greedy cached decoding each generated token uses a forward step including the initial prompt pass. The two procedures use the same device class and precision but different templates and forward paths.

The following measurements are from the separate 96-house comparative study on ICE H100s. Each row is one generated response, with 768 observations per model including truncations. Do not divide these times by the factorial or external study times.

| Response | Gemma input / generated / seconds | Qwen input / generated / seconds |
|---|---|---|
| Short | 438 / 2 / 0.150 | 437 / 2 / 0.214 |
| Requested explanation, native mode off | 448 / 491 / 24.701 | 447 / 1,761 / 102.640 |
| Native reasoning | 436 / 918 / 46.725 | 436 / 687 / 39.924 |

All 768 Gemma and 722 Qwen worked replies had more than 100 visible characters. Qwen truncated 46. On the separate identical-question set, 20 of 384 Gemma short requests produced over 100 visible characters with native mode disabled. A configuration flag alone cannot establish absence of working. On external H200s the 110 native probes averaged 202 input tokens per model and 716 generated tokens for Gemma or 319 for Qwen.

[Cost summaries](cost.json) give unrounded observed values. The reproduction records retain only parsed answers, candidate readouts and anonymized trial outcomes. The [existing pilot decisions](../search/gemma/pilot-decisions.json.gz) and [Qwen decisions](../search/qwen/pilot-decisions.json.gz) already encode scene-level policy inputs. The external files retain first choices, commands and recovery outcomes. No free-form reasoning, simulator assets or private logs are needed.
