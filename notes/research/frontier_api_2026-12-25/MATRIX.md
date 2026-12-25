# Frontier API experiment matrix

Each row is a separate model and reasoning setting. A provider authentication block leaves qualification unknown. Unique requests include attempted calls with an uncertain charge. The counts under a panel include observations reused from earlier panels. All intervals in the estimates file follow the linked study protocols.

| Provider | Model | Reasoning | Provider state | Panels finalized | Qualification |
|---|---|---|---|---:|---|
| openai | gpt-6-luna | none | paused | 9 | score fail, fully_observed fail, prediction fail, decision fail, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| openai | gpt-6-luna | high | paused | 6 | prediction fail, decision fail, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| openai | gpt-6.1-terra | none | paused | 10 | score fail, fully_observed fail, prediction fail, decision pass, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| openai | gpt-6.1-terra | high | paused | 7 | prediction fail, decision pass, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| openai | gpt-6.2-sol | low | paused | 7 | prediction fail, decision pass, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| openai | gpt-6.2-sol | high | paused | 7 | prediction fail, decision pass, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| openai | gpt-6.3-astra | low | paused | 7 | prediction pass, decision pass, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| openai | gpt-6.3-astra | high | paused | 7 | prediction pass, decision pass, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| deepseek | deepseek-flash | none | paused | 11 | score fail, fully_observed fail, prediction fail, decision fail, craft_behavior pass, craft_score pass, alf_behavior pass, alf_score pass, matched_behavior fail, matched_score fail, source_behavior fail, source_score pass |
| deepseek | deepseek-flash | high | paused | 8 | prediction fail, decision fail, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| deepseek | deepseek-v4-pro | none | paused | 10 | prediction pass, decision fail, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| deepseek | deepseek-v4-pro | high | paused | 8 | prediction fail, decision fail, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |

Provider accounting uses reported token usage. The conservative liability includes unresolved requests and can exceed the estimated charge.

- OpenAI has 1728 unique requests, an estimated charge of $2.237725 and a reserved or charged liability of $4.945305.
- DeepSeek has 4626 unique requests, an estimated charge of $2.245244 and a reserved or charged liability of $8.862936.

| Provider | Main-panel admission |
|---|---|
| OpenAI | Admitted after verified practice, 10 priced jobs |
| DeepSeek | Admitted after verified practice, 37 priced jobs |

Completed main-panel analysis releases: 15.

[Panel denominators, coverage and gates](matrix.json) · [Numerical estimates](estimates.json) · [Per-item score bounds and coded answers](observations.jsonl.gz) · [Study guide](README.md)
