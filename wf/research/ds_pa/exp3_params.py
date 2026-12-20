"""EXP3 parameters addendum (design Section 14): parse, validate, hash.

The addendum is `EXP3_parameters.md` beside the design note: one fenced ```json block with exactly the keys
MODELS, GPU_TYPE, SWAPPED, BUDGET_GPUH and DESIGN_FREEZE_TAG. Anything else is refused. Nothing runs without it.

The size floor of the unadjusted secondary verdicts is NOT an addendum key: Section 14 fixes the size floors in the
design note. It is the design constant `exp3_stats.SECONDARY_FLOOR` (design note Section 16, item C1).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

THREE = ["qwen3.5-9b", "qwen3-8b", "mistral-7b-v0.3"]
GEMMA = "gemma4-31b-it"
ALL_MODELS = THREE + [GEMMA]
MODEL_SETS = {"three": THREE, "four": THREE + [GEMMA]}
# Closed list of GPU types (implementation clarification 2026-12-20): name -> memory in GB. All Ampere or newer (bf16).
GPU_MEM_GB = {"L40S": 48, "A40": 48, "RTX-A6000": 48, "A100-40GB": 40, "A100-80GB": 80, "H100": 80, "H200": 141}
MIN_GB = {"qwen3.5-9b": 24, "qwen3-8b": 24, "mistral-7b-v0.3": 24, GEMMA: 80}
# Section 14: BUDGET_GPUH lower bound by (MODELS, SWAPPED).
BUDGET_MIN = {("three", "no"): 8.5, ("three", "yes"): 10.4, ("four", "no"): 11.2, ("four", "yes"): 13.7}
KEYS = {"MODELS", "GPU_TYPE", "SWAPPED", "BUDGET_GPUH", "DESIGN_FREEZE_TAG"}
BASE_CONDS = ["blind", "aware", "neutral", "note"]
DEFAULT_PATH = Path("notes/research/paperA_cpu/designs/EXP3_parameters.md")


class ParamsError(SystemExit):
    """Raised (exit code 2) when the addendum is missing, unparsable or outside the allowed set."""

    def __init__(self, msg: str):
        super().__init__(f"EXP3 parameters refused: {msg}")
        self.code = 2


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_text(text: str) -> dict[str, Any]:
    blocks = re.findall(r"```json\s*\n(.*?)\n```", text, flags=re.S)
    if len(blocks) != 1:
        raise ParamsError(f"expected exactly one fenced json block, found {len(blocks)}")
    try:
        p = json.loads(blocks[0])
    except json.JSONDecodeError as exc:
        raise ParamsError(f"json block does not parse: {exc}") from None
    return validate(p)


def validate(p: Any) -> dict[str, Any]:
    if not isinstance(p, dict):
        raise ParamsError("json block is not an object")
    if set(p) != KEYS:
        raise ParamsError(f"keys must be exactly {sorted(KEYS)}; got {sorted(p)}")
    if p["MODELS"] not in MODEL_SETS:
        raise ParamsError(f"MODELS must be one of {sorted(MODEL_SETS)}")
    if p["SWAPPED"] not in ("no", "yes"):
        raise ParamsError("SWAPPED must be 'no' or 'yes'")
    models = MODEL_SETS[p["MODELS"]]
    g = p["GPU_TYPE"]
    if not isinstance(g, dict) or set(g) != set(models):
        raise ParamsError(f"GPU_TYPE must map exactly the models {models}")
    for m, t in g.items():
        if t not in GPU_MEM_GB:
            raise ParamsError(f"GPU_TYPE[{m}]={t!r} not in the allowed list {sorted(GPU_MEM_GB)}")
        if GPU_MEM_GB[t] < MIN_GB[m]:
            raise ParamsError(f"GPU_TYPE[{m}]={t} has {GPU_MEM_GB[t]} GB < {MIN_GB[m]} GB")
    b = p["BUDGET_GPUH"]
    if isinstance(b, bool) or not isinstance(b, (int, float)):
        raise ParamsError("BUDGET_GPUH must be a number")
    lo = BUDGET_MIN[(p["MODELS"], p["SWAPPED"])]
    if b < lo:
        raise ParamsError(f"BUDGET_GPUH={b} below the Section 12 upper estimate {lo}")
    if not isinstance(p["DESIGN_FREEZE_TAG"], str) or not p["DESIGN_FREEZE_TAG"].strip():
        raise ParamsError("DESIGN_FREEZE_TAG must be a non-empty string")
    return p


def load(path: str | Path | None) -> dict[str, Any]:
    """Parsed parameters plus derived fields: models, conds, sha256, path."""
    if path is None:
        raise ParamsError("no parameters file given")
    path = Path(path)
    if not path.is_file():
        raise ParamsError(f"{path} does not exist")
    p = parse_text(path.read_text(encoding="utf-8"))
    out = dict(p)
    out["models"] = list(MODEL_SETS[p["MODELS"]])
    out["conds"] = BASE_CONDS + (["swapped"] if p["SWAPPED"] == "yes" else [])
    out["sha256"] = _sha256(path)
    out["path"] = str(path)
    return out


def canonical_gpu(device_name: str, mem_bytes: int | float) -> str | None:
    """Map a CUDA device name and total memory onto the closed GPU list; None means unknown (the job stops)."""
    n = device_name.upper().replace("NVIDIA", "").strip()
    gb = mem_bytes / 2**30
    if "L40S" in n:
        return "L40S"
    if re.search(r"\bA40\b", n):
        return "A40"
    if "A6000" in n and "ADA" not in n:
        return "RTX-A6000"
    if "A100" in n:
        return "A100-80GB" if gb > 60 else "A100-40GB"
    if "H100" in n:
        return "H100"
    if "H200" in n:
        return "H200"
    return None
