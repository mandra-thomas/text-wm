# Frontier API experiment matrix

Each row is a separate model and reasoning setting. A provider authentication block leaves qualification unknown. Unique requests include attempted calls with an uncertain charge. The counts under a panel include observations reused from earlier panels. All intervals in the estimates file follow the linked study protocols.

| Provider | Model | Reasoning | Provider state | Panels finalized | Qualification |
|---|---|---|---|---:|---|
| openai | gpt-6-luna | none | running | 3 | Awaiting measurement |
| openai | gpt-6-luna | high | running | 0 | Awaiting measurement |
| openai | gpt-6.1-terra | none | running | 3 | Awaiting measurement |
| openai | gpt-6.1-terra | high | running | 0 | Awaiting measurement |
| openai | gpt-6.2-sol | low | running | 1 | Awaiting measurement |
| openai | gpt-6.2-sol | high | running | 0 | Awaiting measurement |
| openai | gpt-6.3-astra | low | running | 1 | Awaiting measurement |
| openai | gpt-6.3-astra | high | running | 0 | Awaiting measurement |
| deepseek | deepseek-flash | none | blocked | 0 | Awaiting measurement |
| deepseek | deepseek-flash | high | blocked | 0 | Awaiting measurement |
| deepseek | deepseek-v4-pro | none | blocked | 0 | Awaiting measurement |
| deepseek | deepseek-v4-pro | high | blocked | 0 | Awaiting measurement |

Provider accounting uses reported token usage. The conservative liability includes unresolved requests and can exceed the estimated charge.

- OpenAI has 80 unique requests, an estimated charge of $0.069346 and a reserved or charged liability of $0.166480.
- DeepSeek has 0 unique requests, an estimated charge of $0.000000 and a reserved or charged liability of $0.000000.

Completed main-panel analysis releases: 0.

[Panel denominators, coverage and gates](matrix.json) · [Numerical estimates](estimates.json) · [Per-item score bounds and coded answers](observations.jsonl.gz) · [Study guide](README.md)
