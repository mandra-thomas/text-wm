# Frontier API experiment matrix

Each row is a separate model and reasoning setting. A provider authentication block leaves qualification unknown. Unique requests include attempted calls with an uncertain charge. The counts under a panel include observations reused from earlier panels. All intervals in the estimates file follow the linked study protocols.

| Provider | Model | Reasoning | Provider state | Panels finalized | Qualification |
|---|---|---|---|---:|---|
| openai | gpt-6-luna | none | waiting | 10 | score fail, fully_observed fail, prediction fail, decision fail, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| openai | gpt-6-luna | high | waiting | 7 | prediction fail, decision fail, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| openai | gpt-6.1-terra | none | waiting | 11 | score fail, fully_observed fail, prediction fail, decision pass, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| openai | gpt-6.1-terra | high | waiting | 8 | prediction fail, decision pass, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| openai | gpt-6.2-sol | low | waiting | 10 | prediction fail, decision pass, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| openai | gpt-6.2-sol | high | waiting | 10 | prediction fail, decision pass, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| openai | gpt-6.3-astra | low | waiting | 10 | prediction pass, decision pass, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| openai | gpt-6.3-astra | high | waiting | 10 | prediction pass, decision pass, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| deepseek | deepseek-flash | none | review | 12 | score fail, fully_observed fail, prediction fail, decision fail, craft_behavior pass, craft_score pass, alf_behavior pass, alf_score pass, matched_behavior fail, matched_score fail, source_behavior fail, source_score pass |
| deepseek | deepseek-flash | high | review | 10 | prediction fail, decision fail, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| deepseek | deepseek-v4-pro | none | review | 16 | prediction pass, decision fail, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| deepseek | deepseek-v4-pro | high | review | 10 | prediction fail, decision fail, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |

Provider accounting uses reported token usage. The conservative liability includes unresolved requests and can exceed the estimated charge.

- OpenAI has 21475 unique requests, an estimated charge of $41.376925 and a reserved or charged liability of $97.049541.
- DeepSeek has 43061 unique requests, an estimated charge of $21.292557 and a reserved or charged liability of $51.439190.

| Provider | Main-panel admission |
|---|---|
| OpenAI | Admitted after verified practice, 10 priced jobs |
| DeepSeek | Admitted after verified practice, 37 priced jobs |

Completed main-panel analysis releases: 46.

[Panel denominators, coverage and gates](matrix.json) · [Numerical estimates](estimates.json) · [Per-item score bounds and coded answers](observations.jsonl.gz) · [Study guide](README.md)
