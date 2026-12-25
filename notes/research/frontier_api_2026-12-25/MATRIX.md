# Frontier API experiment matrix

Each row is a separate model and reasoning setting. A provider authentication block leaves qualification unknown. Unique requests include attempted calls with an uncertain charge. The counts under a panel include observations reused from earlier panels. All intervals in the estimates file follow the linked study protocols.

| Provider | Model | Reasoning | Provider state | Panels finalized | Qualification |
|---|---|---|---|---:|---|
| openai | gpt-6-luna | none | paused | 9 | score fail, fully_observed fail, prediction fail, decision fail, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| openai | gpt-6-luna | high | paused | 1 | Awaiting measurement |
| openai | gpt-6.1-terra | none | paused | 9 | score fail, fully_observed fail, prediction fail, decision pass, craft_behavior pass, craft_score fail, alf_behavior pass, alf_score fail, matched_behavior pass, matched_score fail, source_behavior pass, source_score fail |
| openai | gpt-6.1-terra | high | paused | 1 | Awaiting measurement |
| openai | gpt-6.2-sol | low | paused | 1 | Awaiting measurement |
| openai | gpt-6.2-sol | high | paused | 1 | Awaiting measurement |
| openai | gpt-6.3-astra | low | paused | 1 | Awaiting measurement |
| openai | gpt-6.3-astra | high | paused | 1 | Awaiting measurement |
| deepseek | deepseek-flash | none | blocked | 0 | Awaiting measurement |
| deepseek | deepseek-flash | high | blocked | 0 | Awaiting measurement |
| deepseek | deepseek-v4-pro | none | blocked | 0 | Awaiting measurement |
| deepseek | deepseek-v4-pro | high | blocked | 0 | Awaiting measurement |

Provider accounting uses reported token usage. The conservative liability includes unresolved requests and can exceed the estimated charge.

- OpenAI has 512 unique requests, an estimated charge of $0.253655 and a reserved or charged liability of $0.580802.
- DeepSeek has 0 unique requests, an estimated charge of $0.000000 and a reserved or charged liability of $0.000000.

| Provider | Main-panel admission |
|---|---|
| OpenAI | Held pending verified live practice |
| DeepSeek | Held pending verified live practice |

Completed main-panel analysis releases: 0.

[Panel denominators, coverage and gates](matrix.json) · [Numerical estimates](estimates.json) · [Per-item score bounds and coded answers](observations.jsonl.gz) · [Study guide](README.md)
