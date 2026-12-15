"""Scoring PAR's pre-stated predictions (notes/research/paperA_robustness_predictions.md) from metrics.json.

Each check returns True, False or "not assessable". The predictions file's SHA-256 must equal PREDICTIONS_SHA256
(recorded in the design note before any score), so an edited file is refused.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

PREDICTIONS_FILE = Path(__file__).resolve().parents[3] / "notes" / "research" / "paperA_robustness_predictions.md"
PREDICTIONS_SHA256 = "26eb12355fd1002aad16f6b603c64f2ea22321a23c0483fbd7ab4651e169e2db"
NA = "not assessable"
ANCHORS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct")


def _cell(m: dict, model: str, cell: str, ro: str) -> dict | None:
    r = m["models"].get(model, {})
    if r.get("status") != "analysed":
        return None
    return r["cells"].get(cell, {}).get(ro)


def _read(c: dict | None) -> bool:
    return bool(c) and c.get("status") == "read"


def p1(m):
    cs = [_cell(m, x, "ref", r) for x in ("qwen3-8b", "llama3.1-8b") for r in ("R1", "R2")]
    return NA if not all(map(_read, cs)) else all(c["reading"] == "kept" for c in cs)


def p2(m):
    r2, r1 = _cell(m, "qwen3-8b", "noblock", "R2"), _cell(m, "qwen3-8b", "noblock", "R1")
    if r2 is None:
        return NA
    ok = r2.get("status") == "not assessable (competence)"
    if _read(r1) and "vs_reference" in r1:
        v = r1["vs_reference"]
        ok = ok and 0.35 <= v["ratio_of_means"] <= 0.75 and abs(v["d_z_difference"]) < 0.3
    return ok


def p3(m):
    c = _cell(m, "qwen3-8b", "plain", "R1")
    if c is None:
        return NA
    if not _read(c) or "vs_reference" not in c:
        return False if c.get("status", "").startswith("not assessable (competence)") else NA
    return c["reading"] == "kept" and 0.30 <= c["vs_reference"]["ratio_of_means"] <= 0.80


def p4(m):
    c = _cell(m, "qwen3-8b", "filled", "R1")
    return NA if not _read(c) or "vs_reference" not in c else c["vs_reference"]["ratio_of_means"] < 1.0


def p5(m):
    cs = [_cell(m, x, "plain", "R2") for x in ANCHORS[1:]]
    if any(c is None for c in cs):
        return NA
    return any(c.get("status") == "not assessable (competence)" for c in cs)


def p6(m):
    rev, above, n = False, 0, 0
    for x in ANCHORS:
        for cell in ("pos_system", "pos_head", "pos_preaction"):
            for r in ("R1", "R2"):
                c = _cell(m, x, cell, r)
                if _read(c) and c["reading"] == "reversed":
                    rev = True
        ref, c = _cell(m, x, "ref", "R1"), _cell(m, x, "pos_preaction", "R1")
        if _read(ref) and ref["reading"] == "kept" and _read(c) and "vs_reference" in c:   # review finding 15
            n += 1
            above += c["vs_reference"]["ratio_of_means"] > 1.0
    if n < 3:
        return NA
    return (not rev) and above >= 3


def p7(m):
    out = []
    for x in ("qwen3-8b", "llama3.1-8b"):
        a, b = _cell(m, x, "ref", "R1first"), _cell(m, x, "ref", "R1")
        if not (_read(a) and _read(b)):
            return NA
        out.append(a["effect"]["d_z"] < b["effect"]["d_z"])
    return all(out)


def p8(m):
    out = []
    for x in ("qwen3-8b", "llama3.1-8b"):
        g = m["models"].get(x, {}).get("generated", {})
        if g.get("status") != "read":
            return NA
        out.append(g["reading"] == "kept")
    return all(out)


def p9(m):
    reads = {x: m["models"].get(x, {}).get("primary", {}).get("reading") for x in ANCHORS}
    if reads["qwen3-8b"] in (None, "not assessable"):
        return NA
    ok = reads["qwen3-8b"] in ("robust (every competent cell above the margin)", "robustness not shown in some cells")
    return ok and not any(v == "reverses in some cells" for v in reads.values())


def p10(m):
    a = _cell(m, "qwen3.8-27b", "ref", "R2")
    r1 = m["models"].get("qwen3.8-27b", {}).get("primary", {}).get("per_readout", {}).get("R1", {}).get("reading")
    if not _read(a) or r1 is None or r1.startswith("not assessable"):
        return NA
    return a["reading"] == "kept" and r1 == "readout carries no effect in the reference format"


def p11(m):
    r = m["models"].get("qwen3.5-9b", {}).get("reasoning", {})
    if r.get("status") != "read (descriptive)":
        return NA
    return r["thinking_on"]["effect"]["d_z"] < r["thinking_off_same_items"]["effect"]["d_z"]


CHECKS = {"P1": p1, "P2": p2, "P3": p3, "P4": p4, "P5": p5, "P6": p6, "P7": p7, "P8": p8, "P9": p9, "P10": p10,
          "P11": p11}


def score(metrics: dict[str, Any]) -> dict:
    sha = hashlib.sha256(PREDICTIONS_FILE.read_bytes()).hexdigest()
    if sha != PREDICTIONS_SHA256:
        return {"status": f"refused: predictions file SHA-256 {sha} is not the frozen {PREDICTIONS_SHA256}"}
    out = {}
    for k, f in CHECKS.items():
        try:
            v = f(metrics)
        except (KeyError, TypeError) as e:          # a key missing because a model or cell was not run
            v = f"{NA} ({type(e).__name__}: {e})"
        out[k] = v
    return {"status": "scored", "sha256": sha, "predictions": out}
