# EXP1 smoke record: Gemma-4-31B (job 7889098, tag research-EXP1-house-qfree-deviation-2026-12-22-D3, commit 71ac5af)

Contrast-blind fields only; byte copies of `scores/gemma4-31b-it/smoke/` (SHA256SUMS beside this file).

- Run: one NVIDIA H100 80GB HBM3, node atl1-1-03-013-13-0, 22 Dec 2026, 8 min wall time (weights download and load included);
  config echo: parameters sha256 84cf418c..., stack torch 2.14.1+cu126, transformers 5.23.0.
- Tokenization check: passed (1,488 prompts, 23 strings, 0 problems; prompt length max 465, mean 428 tokens).
- GC (sampled distribution against the scorer's distribution): passed on both smoke items
  (total variation 0.0021 and 0.0029 against limits 0.027 and 0.025; 1,000 draws each).
- Shared-prefix cache: not used; the cache crop raised a ValueError, so all scoring uses full passes (the same
  fallback as the two Qwen models).
- Generation cache (greedy decoding with and without the KV cache, neutral prompts): all 8 prompts equal; cache used.
- Projected GPU-hours for one framing: 2.36.
- Smoke result: pass. Nothing in the smoke compares task-line or context conditions.
