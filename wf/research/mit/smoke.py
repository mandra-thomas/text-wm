"""The contrast-blind smoke readout and the cost helper (design note, section 9).

    python -m wf.research.mit.smoke --root ROOT            # readout of ROOT/smoke/{ls,sb}/<model>/ -> ROOT/smoke/readout.json
    python -m wf.research.mit.smoke --root ROOT --cost     # plus projected GPU-hours per plan and per job pack
    python -m wf.research.mit.smoke --cost-only            # the projection at prior rates (no smoke yet)

Contrast-blind: per model and platform it reports whether the prompt checks passed, load time, seconds per scored
prompt, seconds and tokens per generation, the share of generations the model ended itself (per method), the median
answer mass and prompt counts. No difference between any two prompt types, lines, cues or methods is computed.

Projection per model = practice scoring (LS 12 x 92 prompts; PA-SB 48 worlds x 92 units; skipped in reality when the
frozen study's gate is imported) + the generation gate (LS 96, PA-SB 192 generations) + evaluation (LS n x 448 scored
prompts and n x 64 generations; PA-SB n x 108 scored units and n x 24 generations) + four model loads + the node-local
download for the stronger models. Smoked models use their measured rates (upper: x1.5); others the PRIOR rates below.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from wf.research.ls.score import read_jsonl, write_atomic
from wf.research.mit import frozen as F
from wf.research.mit import methods as M

# Prior rates, seconds: (LS per scored prompt, PA-SB per scored unit, per generation, per model load), central and
# upper. Scoring: LS's smoke (0.050-0.063 s per prompt, 8B, L40S) and PA-SB's audit rate (0.092 s per unit); 27-31B at
# the Paper A gap audit's 0.50 s (upper 0.66). Generation is not measured anywhere in the program: assumed batched
# greedy for 7-8B anchors (16 per batch) and Gemma (8 per batch), one sequence at a time for the Qwen3.5/3.8 hybrids.
PRIOR = {
    "anchor": {"central": (0.063, 0.092, 0.25, 60), "upper": (0.11, 0.20, 0.60, 120)},
    "qwen3.5-9b": {"central": (0.08, 0.12, 1.7, 120), "upper": (0.20, 0.26, 3.0, 240)},
    "qwen3.8-27b": {"central": (0.50, 0.60, 3.5, 240), "upper": (0.66, 0.80, 6.0, 480)},
    "gemma4-31b-it": {"central": (0.50, 0.60, 1.0, 240), "upper": (0.66, 0.80, 2.0, 480)},
}
DOWNLOAD_MIN = (2.5, 39.0)
LOCAL = {"qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it"}
N_PRACTICE = {"ls": 12 * 92, "sb": 48 * 92}
N_GEN_GATE = {"ls": 12 * 8, "sb": F.GEN_GATE_SB_WORLDS * 2 * 2 * 2}
PER_UNIT = {"ls": (len(M.ls_units()), len(M.ls_gen_units())), "sb": (6 * len(M.sb_units()), 6 * len(M.sb_gen_units()))}
RESERVE_FACTOR = 1.3        # ledger policy (2026-12-15): reservations at measured rate x 1.3


def readout(root: Path) -> dict:
    out: dict = {}
    for model in F.PLANS["expanded"]["models"]:
        rec = {}
        for platform in ("ls", "sb"):
            d = root / "smoke" / platform / model
            if not (d / "DONE.json").exists():
                rec[platform] = {"status": "not smoked" if not d.exists() else "incomplete"}
                continue
            recs = read_jsonl(d / "scores.jsonl")
            tg = json.loads((d / "tokenization_gate.json").read_text())
            tm = read_jsonl(d / "timing.jsonl")
            n_sc = sum(r["timing"]["n_scores"] for r in recs)
            n_gen = sum(r["timing"]["n_gen"] for r in recs)
            if platform == "ls":
                masses = [math.exp(v["lp_yes"]) + math.exp(v["lp_no"]) for r in recs for v in r["scores"].values()]
            else:
                masses = [v["mass"] for r in recs for v in r["scores"].values()]
            gens = [(k.split("|")[-2] if platform == "sb" else k.split("|")[0], o) for r in recs
                    for k, o in r["gens"].items()]
            closed = {m: [o["closed"] for mm, o in gens if mm == m] for m in M.GENERATING}
            rec[platform] = {
                "status": "smoked", "prompt_checks_ok": bool(tg["ok"]), "n_units": len(recs), "n_scores": n_sc,
                "n_generations": n_gen,
                "seconds_per_score": sum(r["timing"]["score_s"] for r in recs) / n_sc if n_sc else None,
                "seconds_per_generation": sum(r["timing"]["gen_s"] for r in recs) / n_gen if n_gen else None,
                "tokens_per_generation": sum(r["timing"]["gen_tokens"] for r in recs) / n_gen if n_gen else None,
                "load_and_checks_s": max(x["load_and_checks_s"] for x in tm),
                "median_answer_mass": statistics.median(masses) if masses else None,
                "share_generations_closed": {m: (sum(v) / len(v) if v else None) for m, v in closed.items()},
                "gpu": tm[-1]["gpu"]}
        out[model] = rec
    return out


def _rates(model: str, ro: dict) -> dict:
    cls = model if model in PRIOR else "anchor"
    c, u = PRIOR[cls]["central"], PRIOR[cls]["upper"]
    r = {"central": list(c), "upper": list(u), "basis": "prior"}
    sm = ro.get(model, {})
    if all(sm.get(p, {}).get("status") == "smoked" for p in ("ls", "sb")):
        ls, sb = sm["ls"], sm["sb"]
        gen = (ls["seconds_per_generation"] * ls["n_generations"] + sb["seconds_per_generation"] * sb["n_generations"]) \
            / (ls["n_generations"] + sb["n_generations"])
        load = max(ls["load_and_checks_s"], sb["load_and_checks_s"]) / 1.0
        meas = (ls["seconds_per_score"], sb["seconds_per_score"], gen, load)
        r = {"central": list(meas), "upper": [1.5 * x for x in meas], "basis": "smoke"}
    return r


def project(ro: dict) -> dict:
    plans = {}
    for name in F.PLAN_ORDER:
        plan = F.PLANS[name]
        per, tot = {}, {"central": 0.0, "upper": 0.0}
        for model, (n_ls, n_sb) in plan["models"].items():
            r = _rates(model, ro)
            res = {"basis": r["basis"]}
            for lvl in ("central", "upper"):
                s_ls, s_sb, s_gen, s_load = r[lvl]
                sec = (N_PRACTICE["ls"] * s_ls + N_PRACTICE["sb"] * s_sb
                       + (N_GEN_GATE["ls"] + N_GEN_GATE["sb"]) * s_gen
                       + n_ls * (PER_UNIT["ls"][0] * s_ls + PER_UNIT["ls"][1] * s_gen)
                       + n_sb * (PER_UNIT["sb"][0] * s_sb + PER_UNIT["sb"][1] * s_gen) + 4 * s_load)
                if model in LOCAL:
                    sec += 60 * DOWNLOAD_MIN[0 if lvl == "central" else 1]
                res[f"gpu_h_{lvl}"] = sec / 3600
                tot[lvl] += sec / 3600
            per[model] = res
        packs = []
        for pk in plan["packs"]:
            hi = sum(per[m]["gpu_h_upper"] for m in pk)
            minutes = max(60, math.ceil(1.5 * hi * 60 / 15) * 15)
            packs.append({"models": pk, "gpu_h_central": sum(per[m]["gpu_h_central"] for m in pk), "gpu_h_upper": hi,
                          "time_limit_minutes": minutes})
        plans[name] = {"per_model": per, "packs": packs, "gpu_h_central": tot["central"], "gpu_h_upper": tot["upper"],
                       "reserve_gpu_h": RESERVE_FACTOR * tot["central"]}
    return {"plans": plans, "prior_rates_s": PRIOR, "download_minutes": DOWNLOAD_MIN, "per_unit": PER_UNIT,
            "reserve_factor": RESERVE_FACTOR}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.mit.smoke")
    ap.add_argument("--root", default="")
    ap.add_argument("--cost", action="store_true")
    ap.add_argument("--cost-only", action="store_true")
    a = ap.parse_args(argv)
    if a.cost_only:
        print(json.dumps(project({}), indent=1))
        return 0
    root = Path(a.root)
    rec = {"readout": readout(root)}
    if a.cost:
        rec["cost"] = project(rec["readout"])
    write_atomic(root / "smoke" / "readout.json", rec)
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
