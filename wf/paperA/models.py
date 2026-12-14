"""Paper A's pre-specified model roster (shared across Paper A) and how each model is loaded.

Every model runs in serve2 (transformers 5.23.0, torch 2.14.1+cu126), as X1 and wave B did. The anchors load as wave B's
serve2 rescoring loaded them (`families.rescore_spec`: own template, wave B's loading check and gate); OLMo 2 7B
Instruct as X1 loaded it, with the same serve2 settings. The stronger models are wave B's specs unchanged; their
weights are not in the shared ICE cache (only config and tokenizer files are), so each job downloads the pinned
snapshot to node-local disk and hashes it against the committed manifest (wave B route A).
"""
from __future__ import annotations

from dataclasses import replace

ANCHORS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct")
STRONGER = ("qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it")
THINK = "qwen3.8-27b-think"  # reasoning condition: Qwen3.8 27B with thinking on, Study 7 generation only
CO_PRIMARY = ("qwen3-8b", "llama3.1-8b")  # RQ2's co-primary pair, re-specified for Study 6's primary test
# Minimal tier (coordinator, binding, 2026-12-14, after the gap audit): the co-primary pair only; the rest of the
# roster is the extension.
# Deviation D1 (owner, 2026-12-15): `strong`, the contemporary models and the reasoning condition on the same frozen
# items, generated predictions first. The reasoning condition runs inside Qwen3.8 27B's job (one download).
TIERS = {"minimal": CO_PRIMARY, "preferred": ANCHORS + STRONGER, "strong": STRONGER + (THINK,),
         "expanded": ANCHORS + STRONGER + (THINK,)}
NODE_LOCAL = set(STRONGER) | {THINK}  # weights downloaded per job (wave B route A)
BIG = {"qwen3.8-27b", "gemma4-31b-it", THINK}  # need an 80 GB card and a 128 GB job


def spec(tag: str):
    """The families ModelSpec a tag is loaded with (serve2 in every case)."""
    from wf import families as F

    if tag in ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3"):
        return replace(F.rescore_spec(tag), tag=tag, template_notes=f"Paper A: {tag} in serve2 as wave B rescored it.")
    if tag == "olmo2-7b-instruct":
        return F.ModelSpec("olmo2-7b-instruct", "allenai/OLMo-2-1124-7B-Instruct", "olmo", "OLMo 2", "2024-11-26", 7.30,
                           "native", None, {}, "Template takes a system message (<|system|>); X1's pin.",
                           wave="paperA", env="serve2", strict_load=True, gpu_min_gb=24)
    if tag in STRONGER:
        return F.WAVE_B[tag]
    if tag == THINK:
        base = F.WAVE_B["qwen3.8-27b"]
        return replace(base, tag=THINK, template_kwargs={"enable_thinking": True},
                       template_notes="Thinking on (reasoning condition, Study 7 only); no scored prompt.")
    raise KeyError(f"not in Paper A's roster: {tag}")


def weights_tag(tag: str) -> str:
    """The wave B tag whose committed manifest the node-local download is checked against."""
    return "qwen3.8-27b" if tag == THINK else tag


def gpu_constraint(tag: str) -> str:
    """Slurm --constraint, bracketed (ICE appends &cuda13). D1: 27-31B on any 80 GB-or-larger card (A100-80GB, H100,
    H200); 7-9B on an L40S."""
    return "(A100-80GB|gpu-h100|gpu-h200)" if tag in BIG else "(gpu-l40s)"


def job_mem(tag: str) -> str:
    return "128G" if tag in BIG else "64G"
