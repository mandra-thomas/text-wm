# EXP1 addendum (section 14 of EXP1_house_question_free.md), 2026-12-22, by the owner

Values fixed after the design freeze tag and before any smoke job; none depends on a score of this study. The owner
retained the configuration proposed on 2026-12-20 (including the queue order, which was proposed by the implementer:
the two primary models first, then Gemma-4-31B, whose pattern has its own rule 9.5, then Qwen3.5-9B).

- `CARD_80GB`: `H100`
- `MODELS`: `four`
- `ITEMS`: `96`
- `AUDIT_FEED`: `yes`
- `BUDGET_GPUH`: `18`
- `QUEUE_ORDER`: `qwen3-8b,llama3.1-8b,gemma4-31b-it,qwen3.5-9b`

GPU types as specified in section 10: L40S for Qwen3-8B, Llama-3.1-8B and Qwen3.5-9B; H100 80 GB for Gemma-4-31B.
BUDGET_GPUH covers smoke, practice and evaluation of every model, loading included.
