"""PAR plans (frozen with the design; design note, section 6). Models per plan, the cells each model is scored in, the
number of evaluation failures (the first n of the frozen evaluation order), and the reasoning cell's models."""
from __future__ import annotations

BASE_CELLS = ("ref", "plain", "pos_system", "pos_head", "pos_preaction")
QWEN_CELLS = ("ref", "plain", "noblock", "filled", "pos_system", "pos_head", "pos_preaction")
# Review finding 4: Mistral-7B's template writes the system text into the last user turn, so its "system" cell would be a
# labelled line at the head of the query turn; it is not run for Mistral.
MISTRAL_CELLS = tuple(c for c in BASE_CELLS if c != "pos_system")

_ANCHORS = {"qwen3-8b": QWEN_CELLS, "llama3.1-8b": BASE_CELLS, "mistral-7b-v0.3": MISTRAL_CELLS,
            "olmo2-7b-instruct": BASE_CELLS}
_STRONGER = {"qwen3.5-9b": QWEN_CELLS, "qwen3.8-27b": QWEN_CELLS, "gemma4-31b-it": BASE_CELLS}
N_EVAL = {"qwen3-8b": 200, "llama3.1-8b": 200, "mistral-7b-v0.3": 200, "olmo2-7b-instruct": 200, "qwen3.5-9b": 200,
          "qwen3.8-27b": 150, "gemma4-31b-it": 150}
THINK_MODELS = ("qwen3.5-9b", "qwen3.8-27b")
# Qwen3.8-27B with thinking on is costed but not in a recommended plan: at batch size 1 it needs about 3 GPU-h (8 upper)
# on an 80 GB card, and the Paper A ALFWorld study's strong tier already runs it on fresh ALFWorld items in RQ2's prompt
# format (origin/research/paperA-alfworld-validity, deviation D1).

PLANS: dict[str, dict] = {
    "minimal": {"models": dict(_ANCHORS), "think": ()},
    "preferred": {"models": {**_ANCHORS, **_STRONGER}, "think": ()},
    "expanded": {"models": {**_ANCHORS, **_STRONGER}, "think": ("qwen3.5-9b",)},
    "expanded27": {"models": {**_ANCHORS, **_STRONGER}, "think": THINK_MODELS},
}
SMOKE_MODELS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct")


def cells_of(plan: str, model: str) -> tuple[str, ...]:
    p = PLANS[plan]["models"]
    if model not in p:
        raise SystemExit(f"{model} is not in plan {plan}")
    return p[model]


def all_cells(model: str) -> tuple[str, ...]:
    """Every cell the model is scored in under any plan (the smoke checks all of them)."""
    if model == "mistral-7b-v0.3":
        return MISTRAL_CELLS
    return QWEN_CELLS if model in ("qwen3-8b", "qwen3.5-9b", "qwen3.8-27b") else BASE_CELLS
