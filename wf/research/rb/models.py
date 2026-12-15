"""RB's models, and how each writes a reasoning block (design note, section 4).

Revisions: Qwen3-8B and Qwen3.8-27B as in LS (`wf.research.ls.models`); Gemma-4-E4B-it as in wave B's manifest (copied
unchanged from origin/research/paperA-alfworld-validity, `wf/config/weights_manifests/`).

The thinking-on prompt must be the thinking-off prompt plus an open block. Qwen3-8B satisfies this as shipped. Qwen3.8's
template adds an effort instruction to the system message unless `reasoning_effort="medium"` is passed, which adds no
text, so RB passes it (the "xhigh" arm, the developer's default, is a secondary calibration reading only). Gemma 4 writes
`<|think|>` into the system turn when thinking is on, so its thinking-off prompt is a different prompt: its budget 0 is
built from the thinking-on prompt, and the native thinking-off reading is reported separately.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Spec:
    tag: str
    hf_id: str
    revision: str
    family: str
    weights: str                       # "shared" (ICE cache) or "local" (node-local download, manifest-checked)
    model_class: str                   # "causal" or "image_text_to_text"
    params_b: float
    header: str                        # the thinking-on generation prompt ends with this, then (if absent) the opener
    opener: str                        # text that opens the reasoning block
    end_token: str                     # the single token that closes it
    empty_close: str                   # what follows the opener in an empty block, up to the answer position
    forced_close: str                  # what is appended to a trace cut at a budget, up to the answer position
    natural_tail: str                  # what the template writes between the end token and the answer
    sampling: dict[str, Any]           # the developer's recommended sampling (generation_config.json at the revision)
    kv_bytes_per_token: int            # upper bound of the cache per token and row, for batch sizing only
    row_bytes: int = 0                 # recurrent state per row (Qwen3.8's linear-attention layers), for batch sizing
    limits: tuple[int, ...] = (2048, 4096, 8192)   # candidate generation limits; practice traces run to the largest
    on_kwargs: dict[str, Any] = field(default_factory=lambda: {"enable_thinking": True})
    off_kwargs: dict[str, Any] = field(default_factory=lambda: {"enable_thinking": False})
    off_is_budget0: bool = True        # the native thinking-off prompt is the budget-0 prompt, token for token
    unexpected_keys_allowed: str = ""

    def record(self) -> dict[str, Any]:
        return asdict(self)


QWEN = dict(header="<|im_start|>assistant\n", opener="<think>\n", end_token="</think>", empty_close="\n</think>\n\n",
            forced_close="\n</think>\n\n", natural_tail="\n\n")

ROSTER: dict[str, Spec] = {
    "qwen3-8b": Spec("qwen3-8b", "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", "Qwen", "shared",
                     "causal", 8.19, sampling={"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                     kv_bytes_per_token=36 * 2 * 8 * 128 * 2, **QWEN),
    "gemma4-e4b-it": Spec("gemma4-e4b-it", "google/gemma-4-E4B-it", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c", "Gemma",
                          "local", "image_text_to_text", 7.94, header="<|turn>model\n", opener="<|channel>thought\n",
                          end_token="<channel|>", empty_close="<channel|>", forced_close="\n<channel|>",
                          natural_tail="", sampling={"temperature": 1.0, "top_p": 0.95, "top_k": 64},
                          kv_bytes_per_token=42 * 2 * 2 * 256 * 2, off_is_budget0=False),
    "qwen3.8-27b": Spec("qwen3.8-27b", "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0", "Qwen", "local",
                        "image_text_to_text", 27.36, sampling={"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                        kv_bytes_per_token=16 * 2 * 4 * 256 * 2, row_bytes=48 * 48 * 128 * 128 * 4, limits=(2048, 4096),
                        on_kwargs={"enable_thinking": True, "reasoning_effort": "medium"},
                        unexpected_keys_allowed=r"^mtp\.", **QWEN),
}
XHIGH_MODEL = "qwen3.8-27b"
XHIGH_KWARGS = {"enable_thinking": True, "reasoning_effort": "xhigh"}
