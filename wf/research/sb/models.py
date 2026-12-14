"""The pre-specified model roster of the Paper A studies (design section 7), shared across its studies.

Anchor panel (the four models of X2, F2, F3, T): their specs are X1's (wf/research/x1.py chat_models), scored in serve2
as in F2. Stronger models: wave B's specs (wf/families.py WAVE_B: vision-language class, strict loading, thinking off,
Gemma 4 31B's empty thought channel read past). Their weights are not in the ICE cache (only tokenizer files are), so
their jobs download the pinned snapshot to node-local disk and hash it against the committed manifest before loading
(wave B's route A, pace/family_score_serve2.sbatch; WF_WEIGHTS=local).

The reasoning condition (thinking on) is Qwen3.8-27B with budgeted reasoning, generate-then-score (wf/research/sb/reason.py).
"""
from __future__ import annotations

ANCHORS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct")
STRONGER = ("qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it")
ROSTER = ANCHORS + STRONGER
REASONING = ("qwen3.8-27b",)
NODE_LOCAL = set(STRONGER)  # weights downloaded to node-local disk in the job (not cached on ICE)
GPUS = {m: ("L40S", "A100", "H100", "H200") for m in ANCHORS + ("qwen3.5-9b",)}
GPUS.update({m: ("A100-SXM4-80GB", "A100 80GB", "H100", "H200") for m in ("qwen3.8-27b", "gemma4-31b-it")})
CONTEXT = {"olmo2-7b-instruct": 4096, "mistral-7b-v0.3": 32768, "llama3.1-8b": 131072, "qwen3-8b": 32768,
           "qwen3.5-9b": 32768, "qwen3.8-27b": 32768, "gemma4-31b-it": 32768}
# relative cost per forward pass on the same prompt (8B on an L40S = 1), for the costing helper's defaults only;
# the smoke's measured timing replaces them.
REL_COST = {"qwen3-8b": 1.0, "llama3.1-8b": 1.0, "mistral-7b-v0.3": 0.9, "olmo2-7b-instruct": 0.9,
            "qwen3.5-9b": 1.3, "qwen3.8-27b": 4.2, "gemma4-31b-it": 4.5}
# deviation D1 (2026-12-14, costing only): the 27B and 31B factors raised from 2.6 and 3.0 to the Paper A gap audit's
# central rate (0.50 s per pass, about 4.2 x 0.12), so their unsmoked jobs get a wall time that is not too short


def spec(tag: str):
    from wf.families import WAVE_B
    from wf.research import x1

    if tag in ANCHORS:
        return x1.chat_models()[tag]
    if tag in STRONGER:
        return WAVE_B[tag]
    raise SystemExit(f"{tag} is not in the Paper A roster {ROSTER}")


def gpu_ok(tag: str, gpu: str) -> bool:
    return any(g in gpu for g in GPUS[tag])
