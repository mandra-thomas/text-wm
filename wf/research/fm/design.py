"""FM's fixed design (notes/research/FM_design.md sections 3 and 6): the cells, the factor coding, the stages, the
models and the populations. Nothing here depends on any score.

Three two-level factors, chosen on prior grounds (design section 3.1), each with X2's level as the low level:
  A wrapper  -1 chat template (X2)            +1 plain text (the same strings, no template)
  B chrome   -1 none (X2)                     +1 TextWorld's banner and blank lines between blocks
  C task     -1 top, after the first room     +1 end, after the last turn
Room verbosity, numbered turns and a repeated task line are not run (costed milestones, design section 12).

Stage 1, screening: the half fraction with defining relation I = -ABC, which contains X2's own cell (- - -):
  S1 (- - -)  S2 (+ + -)  S3 (+ - +)  S4 (- + +)
Each main effect is aliased with minus the other two factors' interaction (A = -BC, B = -AC, C = -AB).
Qwen3-8B only, also at stage 1: X2's cell without the empty think block (Q1).
Stage 2, expansion (only if the pre-specified rule in analysis.expansion_decision passes): the fold-over half,
I = +ABC:
  F1 (+ - -)  F2 (- + -)  F3 (- - +)  F4 (+ + +)
Both halves together are the full 2^3 factorial, in which main effects and two-factor interactions are separated.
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
SCREEN_ALIAS = {"A": "-BC", "B": "-AC", "C": "-AB"}  # under I = -ABC


def _fmt(code: dict, think: bool = True) -> Fmt:
    return Fmt(wrapper=LEVELS["A"][code["A"] > 0], chrome=LEVELS["B"][code["B"] > 0],
               task=LEVELS["C"][code["C"] > 0], think=think)


def _half(sign: int, prefix: str) -> list[dict]:
    cells = []
    for a, b in ((-1, -1), (1, 1), (1, -1), (-1, 1)) if sign < 0 else ((1, -1), (-1, 1), (-1, -1), (1, 1)):
        c = sign * a * b  # ABC = sign
        code = {"A": a, "B": b, "C": c}
        cells.append({"cell": f"{prefix}{len(cells) + 1}", "code": code, "fmt": _fmt(code)})
    return cells


def screening() -> list[dict]:
    return [{**c, "stage": 1, "role": "screening half fraction (I = -ABC)"} for c in _half(-1, "S")]


def expansion() -> list[dict]:
    return [{**c, "stage": 2, "role": "fold-over half fraction (I = +ABC)"} for c in _half(1, "F")]


def qwen_no_think() -> list[dict]:
    base = screening()[0]
    return [{"cell": "Q1", "code": None, "fmt": _fmt(base["code"], think=False), "stage": 1, "pairs_with": base["cell"],
             "role": "exploratory (Qwen): X2's cell without the empty think block"}]


MODELS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct")  # X2's four, fixed before data
QWEN = "qwen3-8b"


def cells_for(model: str, stage: int | None = None) -> list[dict]:
    """Every cell a model is scored in (stage None), or those of one stage."""
    cells = screening() + (qwen_no_think() if model == QWEN else []) + expansion()
    return [c for c in cells if stage is None or c["stage"] == stage]


def factorial_cells(stage: int) -> list[dict]:
    """The cells a stage's factor contrasts use: the screening half (stage 1) or both halves (stage 2)."""
    return screening() if stage == 1 else screening() + expansion()


def base_cell() -> str:
    return next(c["cell"] for c in screening() if all(v < 0 for v in c["code"].values()))


LINES = ("aligned", "swapped", "neutral")
POPULATIONS = {"mfail": "mention-matched failure (C1)", "twin": "X2's success twin (gate; C2 descriptive)",
               "btwin": "blocked-move twin (C2, cue-matched)"}


def design_record() -> dict:
    rec = {m: [{"cell": c["cell"], "fmt": c["fmt"].key(), "code": c["code"], "stage": c["stage"]} for c in cells_for(m)]
           for m in MODELS}
    return {"cells": rec, "lines": LINES, "populations": sorted(POPULATIONS)}


def design_sha() -> str:
    return hashlib.sha256(json.dumps(design_record(), sort_keys=True).encode()).hexdigest()


# GPU jobs and their time limits (minutes); the ledger reservation is the sum of these limits (design section 10).
JOBS = {"smoke": {"stage": 0, "models": MODELS, "limit_min": 15},
        "main1": {"stage": 1, "models": ("qwen3-8b", "olmo2-7b-instruct"), "limit_min": 40},
        "main2": {"stage": 1, "models": ("llama3.1-8b", "mistral-7b-v0.3"), "limit_min": 35},
        "expand": {"stage": 2, "models": MODELS, "limit_min": 70}}
PROJECTION_SHARE_MAX = 0.85  # the smoke gate fails if a job's projected time exceeds this share of its limit
SMOKE_PAIRS = 5
