# CSA addendum (design note sections 9 and 11), 2026-12-23

Values fixed before any score of this study (smoke stage, before the design freeze); none depends on a score. They
are the values of the implementation plan: the model that needs an 80 GB card (Gemma-4-31B) runs on an H100 80 GB,
and the models are submitted in the order below (each on its own; no job waits for another).

- `CARD_80GB`: `H100`
- `QUEUE_ORDER`: `gemma4-31b-it, qwen3-8b, qwen3.5-9b`

GPU types as fixed in the code (`score.GPU_OF`) and the implementation plan (the design does not name them): L40S for Qwen3-8B and Qwen3.5-9B; H100 80 GB for Gemma-4-31B (the scorer
refuses any other card). The models, the families (64 dev, 256 confirmatory), the arms, the gates, the margins and the
analysis are part of the design, not parameters.
