"""The RO roster (notes/research/RO_design.md section 6), fixed before any score.

Anchors: Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct (weights in the shared ICE
cache, revisions as in X1, X2, X34 v2 and LS). Stronger: Qwen3.5-9B, Qwen3.8-27B and Gemma-4-31B-it, downloaded per job
to node-local disk and hashed against `weights_manifests/` (wave B's audited manifests, copied from natcons).

Every model is run in the serve2 stack (torch 2.14.1+cu126, transformers 5.23.0; LS checked the anchors' tokenization
there) with its own chat template and thinking off (Qwen: `enable_thinking=False`, which writes an empty think block;
Gemma 4: an empty thought channel). Specs are LS's (`origin/research/paperA-legit-semantic:wf/research/ls/models.py`)
with the generation batch size and context added.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

QWEN_OFF = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
GEMMA_OFF = "<|turn>model\n<|channel>thought\n<channel|>"


@dataclass(frozen=True)
class Spec:
    tag: str
    hf_id: str
    revision: str
    tier: str                          # "anchor" or "stronger"
    weights: str                       # "shared" (ICE cache) or "local" (node-local download, manifest-checked)
    gpu_class: int                     # 48 (any 48 GB card or larger) or 80 (one 80 GB card or larger)
    mem_gb: int
    context: int                       # the prompt plus the longest generation must fit
    model_class: str = "causal"        # "causal" or "image_text_to_text"
    template_kwargs: dict[str, Any] = field(default_factory=dict)
    gen_ending: str = ""               # the rendered generation prompt must end with this text
    unexpected_keys_allowed: str = ""  # checkpoint tensors the text-only use may leave unused (regex)
    params_b: float = 0.0
    gen_batch: int = 24                # generation batch (rows); halved on an out-of-memory error

    def record(self) -> dict[str, Any]:
        return asdict(self)


ROSTER: dict[str, Spec] = {s.tag: s for s in (
    Spec("qwen3-8b", "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", "anchor", "shared", 48, 64, 40960,
         template_kwargs={"enable_thinking": False}, gen_ending=QWEN_OFF, params_b=8.19),
    Spec("llama3.1-8b", "meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659", "anchor",
         "shared", 48, 64, 131072, gen_ending="<|start_header_id|>assistant<|end_header_id|>\n\n", params_b=8.03),
    Spec("mistral-7b-v0.3", "mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71", "anchor",
         "shared", 48, 64, 32768, gen_ending="[/INST]", params_b=7.25),
    Spec("olmo2-7b-instruct", "allenai/OLMo-2-1124-7B-Instruct", "470b1fba1ae01581f270116362ee4aa1b97f4c84", "anchor",
         "shared", 48, 64, 4096, gen_ending="<|assistant|>\n", params_b=7.30),
    Spec("qwen3.5-9b", "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", "stronger", "local", 48, 96,
         32768, model_class="image_text_to_text", template_kwargs={"enable_thinking": False}, gen_ending=QWEN_OFF,
         unexpected_keys_allowed=r"^mtp\.", params_b=9.41),
    Spec("qwen3.8-27b", "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0", "stronger", "local", 80, 160,
         32768, model_class="image_text_to_text", template_kwargs={"enable_thinking": False}, gen_ending=QWEN_OFF,
         unexpected_keys_allowed=r"^mtp\.", params_b=27.36, gen_batch=12),
    Spec("gemma4-31b-it", "google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475", "stronger", "local", 80,
         160, 32768, model_class="image_text_to_text", template_kwargs={"enable_thinking": False},
         gen_ending=GEMMA_OFF, params_b=31.27, gen_batch=12),
)}
ANCHORS = tuple(t for t, s in ROSTER.items() if s.tier == "anchor")
STRONGER = tuple(t for t, s in ROSTER.items() if s.tier == "stronger")
