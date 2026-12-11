"""FM's fixed design (notes/research/FM_design.md sections 3 and 6): the cells, the factor coding, the stages, the
models, the populations and the jobs. Nothing here depends on any FM score.

Three two-level factors, chosen on prior grounds (design section 3.1), each with X2's level as the low level:
  A wrapper  -1 chat template (X2)            +1 plain text (the same strings, no template)
  B chrome   -1 none (X2)                     +1 TextWorld's banner and blank lines between blocks
  C task     -1 top, after the first room     +1 end, after the last turn

Stage 1, screening: the half fraction with defining relation I = -ABC, which contains X2's own cell (- - -):
  S1 (- - -)  S2 (+ + -)  S3 (+ - +)  S4 (- + +)
Each main effect is aliased with minus the other two factors' interaction (A = -BC, B = -AC, C = -AB).
Qwen3-8B only, also at stage 1 (exploratory): the two chat cells without the empty think block (Q1 = S1, Q4 = S4),
and X2's chat format without the three examples, task line first (Z1) and last (Z2), and with them, task line last (Z3).
Stage 2, expansion (only if analysis.expansion_decision says so; Qwen and OLMo only, section 5): the fold-over half,
I = +ABC:
  F1 (+ - -)  F2 (- + -)  F3 (- - +)  F4 (+ + +)
Mode "full" scores F1 to F4; mode "chat" only the chat cells F2 and F3 (with S1 and S4 they form the B x C factorial
within the chat template).
"""
from __future__ import annotations

import hashlib
import json

from wf.research.fm.render import Fmt

FACTORS = ("A", "B", "C")
FACTOR_NAMES = {"A": "wrapper: plain text (+) vs chat template (-)",
                "B": "TextWorld chrome: banner and blank lines (+) vs none (-)",
                "C": "task line: after the last turn (+) vs after the first room (-)"}
LEVELS = {"A": ("chat", "plain"), "B": ("none", "tw"), "C": ("top", "end")}
INTERACTIONS = ("AB", "AC", "BC")
ALIASED_WITH = {"A": "BC", "B": "AC", "C": "AB"}       # the interaction each screening main effect is aliased with
SCREEN_ALIAS = {k: "-" + v for k, v in ALIASED_WITH.items()}  # under I = -ABC


def _fmt(code: dict, **kw) -> Fmt:
    return Fmt(wrapper=LEVELS["A"][code["A"] > 0], chrome=LEVELS["B"][code["B"] > 0],
               task=LEVELS["C"][code["C"] > 0], **kw)


def _half(sign: int, prefix: str) -> list[dict]:
    cells = []
    for a, b in ((-1, -1), (1, 1), (1, -1), (-1, 1)) if sign < 0 else ((1, -1), (-1, 1), (-1, -1), (1, 1)):
        c = sign * a * b  # ABC = sign
        code = {"A": a, "B": b, "C": c}
        cells.append({"cell": f"{prefix}{len(cells) + 1}", "code": code, "fmt": _fmt(code)})
    return cells


def screening() -> list[dict]:
    return [{**c, "stage": 1, "role": "screening half fraction (I = -ABC)"} for c in _half(-1, "S")]


def expansion(mode: str = "full") -> list[dict]:
    if mode not in ("full", "chat"):
        raise ValueError(f"bad expansion mode {mode!r}")
    return [{**c, "stage": 2, "role": "fold-over half fraction (I = +ABC)"} for c in _half(1, "F")
            if mode == "full" or c["code"]["A"] < 0]


def qwen_no_think() -> list[dict]:
    return [{"cell": "Q" + c["cell"][1:], "code": None, "fmt": _fmt(c["code"], think=False), "stage": 1,
             "pairs_with": c["cell"], "role": f"exploratory (Qwen): {c['cell']} without the empty think block"}
            for c in screening() if c["code"]["A"] < 0]


def qwen_no_examples() -> list[dict]:
    return [{"cell": n, "code": None, "fmt": Fmt(task=pos, examples=False), "stage": 1,
             "role": f"exploratory (Qwen): chat, no chrome, no examples, task line {pos}"}
            for n, pos in (("Z1", "top"), ("Z2", "end"))] + \
        [{"cell": "Z3", "code": None, "fmt": Fmt(task="end"), "stage": 1,
          "role": "exploratory (Qwen): chat, no chrome, with examples, task line end (the same prompts as F3, scored at "
                  "stage 1 so that Z3 - S1 can be set beside Z2 - Z1)"}]


MODELS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct")  # X2's four, fixed before data
QWEN = "qwen3-8b"
STAGE2_MODELS = ("qwen3-8b", "olmo2-7b-instruct")  # the only models that can pass S1, which is X2's own cell


def cells_for(model: str, stage: int | None = None, mode: str = "full") -> list[dict]:
    """Every cell a model may be scored in (stage None), or those of one stage."""
    cells = screening() + (qwen_no_think() + qwen_no_examples() if model == QWEN else []) + \
        (expansion(mode) if model in STAGE2_MODELS else [])
    return [c for c in cells if stage is None or c["stage"] == stage]


def factorial_cells(stage: int) -> list[dict]:
    """The cells a stage's factor contrasts use: the screening half (stage 1) or both halves (stage 2)."""
    return screening() if stage == 1 else screening() + expansion()


def chat_factorial() -> list[dict]:
    """The four chat cells of the full factorial: the B x C factorial within the chat template."""
    return [c for c in factorial_cells(2) if c["code"]["A"] < 0]


def base_cell() -> str:
    return next(c["cell"] for c in screening() if all(v < 0 for v in c["code"].values()))


LINES = ("aligned", "swapped", "neutral")
POPULATIONS = {"mfail": "mention-matched failure (C1)", "twin": "X2's success twin (gate; C2 descriptive)",
               "btwin": "blocked-move twin (C2)"}

# GPU jobs and their time limits (minutes); the ledger reservation is the sum of these limits (design section 10).
JOBS = {"smoke": {"stage": 0, "models": MODELS, "limit_min": 15},
        # the models that can enter the reading first, so that a timeout would cost the others
        "main": {"stage": 1, "models": ("olmo2-7b-instruct", "qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3"), "limit_min": 93},
        "expand": {"stage": 2, "models": STAGE2_MODELS, "limit_min": 40}}
PROJECTION_SHARE_MAX = 0.85  # the smoke gate fails if a job's projected time exceeds this share of its limit
SMOKE_PAIRS = 5
CAP_GPU_H = 3.0


def design_record() -> dict:
    rec = {m: [{"cell": c["cell"], "fmt": c["fmt"].key(), "code": c["code"], "stage": c["stage"]} for c in cells_for(m)]
           for m in MODELS}
    return {"cells": rec, "lines": LINES, "populations": sorted(POPULATIONS)}


def design_sha() -> str:
    return hashlib.sha256(json.dumps(design_record(), sort_keys=True).encode()).hexdigest()
