# W8LM: run record

Design: [W8LM_design.md](W8LM_design.md), frozen at tag `TAG` (commit `COMMIT`). Review (method and code, one independent
reviewer) and its confirming review: `review_W8LM_method_code_2026-12-12.md`, `review_W8LM_confirm_2026-12-12.md`.
Before the freeze no language-model score in this house existed; the only runs were CPU tests and tokenizer-only checks.

## Pre-freeze jobs (CPU only; no model weights loaded)

- 7702433: the test suite at 1aa6cc6 (28 passed: CPU tests, the cached scorer against whole-prompt scoring on tiny random
  Llama, Qwen3, Mistral and OLMo 2 models, and the four real chat templates).
- 7702449: tokenizer-only measurement at 1aa6cc6: prompts 429 to 461 tokens, shared prefix 335 to 357; "Yes" and "No"
  are single template tokens on all four models and equal the words tokenized alone.
- 7702660: the test suite at 9c6c6a1 (33 passed).
- FREEZE_TESTS: the test suite at the frozen commit.

## Chain

JOBS

## Inputs

Models (pinned snapshots in `/storage/ice1/2/1/gmat3/hfcache`): Qwen/Qwen3-8B b968826d, meta-llama/Llama-3.1-8B-Instruct
0e9e39f2, allenai/OLMo-2-1124-7B-Instruct 470b1fba, mistralai/Mistral-7B-Instruct-v0.3 c170c708. Probes: B's
`/storage/ice1/2/1/gmat3/research/B/probes/probes_LR9.jsonl` (the 1,200 LR9 `int` probes; B's probe file SHA-256
96bfef31...). Environment `/storage/ice1/2/1/gmat3/envs/serve2` (torch 2.14.1, transformers 5.23.0).

## Retry log

None.
