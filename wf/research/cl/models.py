# Copied from origin/research/paperA-legit-semantic (ef7e17d), wf/research/ls/models.py, for CL (notes/research/CL_design.md,
# section 4); only the import paths of this package were changed.
"""The Paper A roster (pre-specified, shared across Paper A) and how each model renders an LS prompt.

Anchors: Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct (weights in the shared ICE
cache). Stronger: Qwen3.5-9B, Qwen3.8-27B (thinking off; thinking on as the expanded-tier reasoning condition) and
Gemma-4-31B-it, whose weights are not in the shared cache and are downloaded per job to node-local disk and hashed
against the committed manifests (`wf/config/weights_manifests/`, wave B's audited route, copied unchanged from
`origin/families-waveb-serve2-rescore`).

Revisions are the snapshots on ICE (anchors) and wave B's pins (stronger models). Every model is scored in its own
chat template with thinking off (Qwen: `enable_thinking=False`, which writes an empty think block), as in X2, X2N and
wave B. Each spec pins the text the generation prompt must end with; the tokenization gate refuses anything else.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

QWEN_OFF = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
QWEN_ON = "<|im_start|>assistant\n<think>\n"


@dataclass(frozen=True)
class Spec:
    tag: str
    hf_id: str
    revision: str
    tier: str                         # "anchor" or "stronger"
    weights: str                      # "shared" (ICE cache) or "local" (node-local download, manifest-checked)
    gpu: str                          # Slurm constraint for the scoring job
    gpu_min_gb: int
    mem_gb: int
    model_class: str = "causal"       # "causal" or "image_text_to_text" (wave B's vision-language checkpoints)
    template_kwargs: dict[str, Any] = field(default_factory=dict)
    gen_ending: str = ""              # the rendered generation prompt must end with this text
    generation_suffix: str = ""       # text the generation prompt has but a rendered reply does not (Gemma 4)
    unexpected_keys_allowed: str = ""  # checkpoint tensors the text-only use may leave unused (regex)
    params_b: float = 0.0
    notes: str = ""

    def record(self) -> dict[str, Any]:
        return asdict(self)


ROSTER: dict[str, Spec] = {
    "qwen3-8b": Spec("qwen3-8b", "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", "anchor", "shared",
                     "gpu-l40s", 24, 64, template_kwargs={"enable_thinking": False}, gen_ending=QWEN_OFF, params_b=8.19,
                     notes="Thinking off; the template writes an empty think block."),
    "llama3.1-8b": Spec("llama3.1-8b", "meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659",
                        "anchor", "shared", "gpu-l40s", 24, 64,
                        gen_ending="<|start_header_id|>assistant<|end_header_id|>\n\n", params_b=8.03,
                        notes="The template's fixed date (26 Jul 2024) in the system header."),
    "mistral-7b-v0.3": Spec("mistral-7b-v0.3", "mistralai/Mistral-7B-Instruct-v0.3",
                            "c170c708c41dac9275d15a8fff4eca08d52bab71", "anchor", "shared", "gpu-l40s", 24, 64,
                            gen_ending="[/INST]", params_b=7.25,
                            notes="The system text goes into the last user turn; a reply follows '[/INST]'."),
    "olmo2-7b-instruct": Spec("olmo2-7b-instruct", "allenai/OLMo-2-1124-7B-Instruct",
                              "470b1fba1ae01581f270116362ee4aa1b97f4c84", "anchor", "shared", "gpu-l40s", 24, 64,
                              gen_ending="<|assistant|>\n", params_b=7.30,
                              notes="Native system turn; revision as in X1, X2, X2N and C."),
    "qwen3.5-9b": Spec("qwen3.5-9b", "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", "stronger", "local",
                       "gpu-l40s", 24, 96, model_class="image_text_to_text",
                       template_kwargs={"enable_thinking": False}, gen_ending=QWEN_OFF,
                       unexpected_keys_allowed=r"^mtp\.", params_b=9.41,
                       notes="Wave B spec: vision-language class, text only; thinking off."),
    "qwen3.8-27b": Spec("qwen3.8-27b", "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0", "stronger",
                        "local", "A100-80GB", 80, 128, model_class="image_text_to_text",
                        template_kwargs={"enable_thinking": False}, gen_ending=QWEN_OFF,
                        unexpected_keys_allowed=r"^mtp\.", params_b=27.36,
                        notes="Wave B spec; thinking off. The thinking-on condition is run by wf.research.ls.think."),
    "gemma4-31b-it": Spec("gemma4-31b-it", "google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475",
                          "stronger", "local", "A100-80GB", 80, 128, model_class="image_text_to_text",
                          gen_ending="<|turn>model\n<|channel>thought\n<channel|>",
                          generation_suffix="<|channel>thought\n<channel|>", params_b=31.27,
                          notes="Wave B spec; thinking off writes an empty thought channel that a rendered reply "
                                "lacks; the score is read after it."),
}
ANCHORS = tuple(t for t, s in ROSTER.items() if s.tier == "anchor")
STRONGER = tuple(t for t, s in ROSTER.items() if s.tier == "stronger")
THINK_MODELS = ("qwen3.8-27b",)
