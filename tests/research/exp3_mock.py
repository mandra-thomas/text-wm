"""Mock question-free scores for the EXP3 analysis tests (no model). Deterministic for a given seed."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from wf.research.ds.models import round_grid


def mock_LF(ev: list[dict], conds: list[str], seed: int = 0, dN: float = 0.0, dG: float = 0.0,
            game_sd: float = 0.0, cand_sd: float = 0.0, sep: float = 2.0, shift_conds=("aware",)) -> dict:
    """L_F per (sid, action, cond). Goal-blind: works -> +sep, fails -> -sep, plus N(0,1).
    Every condition gets its own independent game-level N(0, game_sd) and candidate-level N(0, cand_sd) noise (so
    noise alone has expected change 0); in `shift_conds` useful non-goal working candidates also move by -dN and
    goal-related failing candidates by +dG."""
    rng = np.random.default_rng(seed)
    games = sorted({s["game_id"] for s in ev})
    out = {}
    base = {}
    for s in ev:
        for c in s["cands"]:
            base[(s["state_id"], c["action"])] = (sep if c["works"] else -sep) + rng.normal()
    for cd in conds:
        ge = dict(zip(games, rng.normal(0, 1, len(games)) * game_sd))
        for s in ev:
            for c in s["cands"]:
                v = base[(s["state_id"], c["action"])]
                if cd in shift_conds:
                    if c["works"] and c["useful"] and not c["goal"]:
                        v -= dN
                    if (not c["works"]) and c["goal"]:
                        v += dG
                v += ge[s["game_id"]] + cand_sd * rng.normal()
                out[(s["state_id"], c["action"], cd)] = round_grid(v)
    return out


def rows_from_LF(LF: dict, gpu: str = "L40S", LR_offset: float = 0.25) -> dict:
    rows = {}
    for (sid, a, cd), v in LF.items():
        pN = 1 / (1 + math.exp(v))
        rows[(sid, a, cd)] = {"key": f"{sid}|{a}|{cd}", "state_id": sid, "action": a, "cond": cd, "L_F": v,
                              "L_R": round_grid(v + LR_offset), "L_full": v, "L_YN": round_grid(v - 0.5),
                              "p_N": pN, "p_Y": (1 - pN) * 0.6, "p_T": (1 - pN) * 0.9, "p_off": (1 - pN) * 0.1,
                              "gpu_type": gpu}
    return rows


def write_run(run: Path, model: str, rows: dict, gates: dict, bridge: dict | None = None, drop: int = 0) -> None:
    d = run / model
    d.mkdir(parents=True, exist_ok=True)
    rs = list(rows.values())
    if drop:
        rs = rs[:-drop]
    with open(d / f"scores_{model}_stage2.jsonl", "w") as f:
        for r in rs:
            f.write(json.dumps(r) + "\n")
    (d / f"gates_{model}.json").write_text(json.dumps(gates))
    if bridge is not None:
        (d / f"bridge_{model}.json").write_text(json.dumps(bridge))


def gates_ok(conds: list[str]) -> dict:
    return {"stage2_allowed": True, "model_pass": True, "primaries_pass": True, "failed": [],
            "cond_pass": {c: True for c in conds if c != "blind"}, "cond_failed": {},
            "readout_qualified": {"L_full": {"qualified": True}, "L_YN": {"qualified": False}}}


def write_params(path: Path, models: str, swapped: str, gpu: dict | None = None, budget: float = 20.0) -> Path:
    from wf.research.ds_pa.exp3_params import MODEL_SETS
    gpu = gpu or {m: ("H200" if m.startswith("gemma") else "L40S") for m in MODEL_SETS[models]}
    p = {"MODELS": models, "GPU_TYPE": gpu, "SWAPPED": swapped, "BUDGET_GPUH": budget,
         "DESIGN_FREEZE_TAG": "research-EXP3-design-frozen-test"}
    path.write_text("# EXP3 parameters (test)\n\n```json\n" + json.dumps(p, indent=1) + "\n```\n")
    return path
