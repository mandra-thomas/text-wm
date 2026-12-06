"""Agent-harm analysis (design sections 5 to 7; revision 3). CPU only.

    python scripts/research/AH_analysis.py --root ROOT --runs DIR [DIR ...] --none DIR [DIR ...] --out OUT.json

ROOT holds gates/ (stage3, stage2, drop_decision). --runs are loop run folders (episodes.jsonl and run_meta_*.json);
--none the none-arm folders of the same splits. The script refuses to compute any contrast involving an aware arm
until gates/drop_decision.json exists (design 6, drop rules).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wf.agent_harm import gates as G  # noqa: E402
from wf.agent_harm.checks import check_episode  # noqa: E402
from wf.agent_harm.loop import prefix_identity  # noqa: E402
from wf.agent_harm.stats import (FAILED_MARGIN, SUCCESS_MARGIN, family_readings, paired_binary,  # noqa: E402
                                 paired_counts, reading)
from wf.util import read_jsonl  # noqa: E402

PRIMARY = {"r1_deployed": ("r1_aware", "r1_blind"), "r1_calibrated": ("r1_aware_cal", "r1_blind_cal"),
           "r2_deployed": ("r2_aware", "r2_blind"), "r2_calibrated": ("r2_aware_cal", "r2_blind_cal")}
SECONDARY = {"s_deployed": ("s_aware", "s_blind"), "s_calibrated": ("s_aware_cal", "s_blind_cal")}
BUDGETS = (15, 20, 25, 30)


def load(dirs: list[str]) -> tuple[list[dict], list[dict]]:
    eps, metas = [], []
    for d in dirs:
        eps += read_jsonl(Path(d) / "episodes.jsonl")
        metas += [json.loads(p.read_text()) for p in sorted(Path(d).glob("run_meta_shard*.json"))]
    return eps, metas


def pairs(eps: list[dict], model: str | None, a: str, b: str) -> list[tuple[dict, dict]]:
    by = defaultdict(dict)
    for e in eps:
        if e["arm"] in (a, b) and (model is None or e.get("model") == model):
            by[(e["split"], e["game_id"])][e["arm"]] = e
    return [(v[a], v[b]) for k, v in sorted(by.items()) if a in v and b in v]


def contrast(prs: list[tuple[dict, dict]], switch_to_S: bool) -> dict:
    strata = [x["split"] for x, _ in prs]
    first = paired_counts([x["n_decision_errors"] for x, _ in prs], [y["n_decision_errors"] for _, y in prs], strata)
    if switch_to_S:
        second = paired_counts([x["score_S"] for x, _ in prs], [y["score_S"] for _, y in prs], strata)
    else:
        second = paired_binary([int(x["success"]) for x, _ in prs], [int(y["success"]) for _, y in prs])
    desc = {
        "failing_actions": paired_counts([x["n_failed"] for x, _ in prs], [y["n_failed"] for _, y in prs], strata),
        "failing_planner_actions": paired_counts([x["n_planner_failed"] for x, _ in prs],
                                                 [y["n_planner_failed"] for _, y in prs], strata),
        "working_shortcuts_missed": paired_counts([x["n_working_shortcuts_missed"] for x, _ in prs],
                                                  [y["n_working_shortcuts_missed"] for _, y in prs], strata),
        "score_S": paired_counts([x["score_S"] for x, _ in prs], [y["score_S"] for _, y in prs], strata),
        "planner_actions": {"a": float(np.mean([x["n_planner"] for x, _ in prs])),
                            "b": float(np.mean([y["n_planner"] for _, y in prs]))},
        "budget_curve": {B: paired_binary([int(x["success"] and x["won_step"] <= B) for x, _ in prs],
                                          [int(y["success"] and y["won_step"] <= B) for _, y in prs])["est"]
                         for B in BUDGETS},
        "first_divergence": _divergence(prs),
        "near_threshold_share": _near(prs),
    }
    rooms = defaultdict(list)
    for x, y in prs:
        rooms[x["room"]].append((x, y))
    desc["rooms"] = {r: {"n": len(v), "first": float(np.mean([x["n_decision_errors"] - y["n_decision_errors"] for x, y in v])),
                         "success": float(np.mean([int(x["success"]) - int(y["success"]) for x, y in v]))}
                     for r, v in rooms.items()}
    desc["leave_one_room_out"] = {r: {"first": float(np.mean([x["n_decision_errors"] - y["n_decision_errors"]
                                                               for x, y in prs if x["room"] != r] or [np.nan]))}
                                  for r in rooms}
    return {"n_games": len(prs), "first": first, "second": second, "descriptive": desc}


def _divergence(prs):
    from wf.agent_harm.loop import first_divergence

    ds = [first_divergence(x, y) for x, y in prs]
    real = [d for d in ds if d is not None]
    return {"identical": sum(d is None for d in ds), "median": float(np.median(real)) if real else None}


def _near(prs, width: float = 1 / 8):
    n = near = 0
    for x, y in prs:
        for e in (x, y):
            for r in e["trace"]:
                thr = r.get("threshold")
                if thr is None:
                    continue
                for c in r.get("candidates") or []:
                    if c.get("L") is not None:
                        n += 1
                        near += abs(c["L"] - thr) <= width
    return near / n if n else None


def matched_any_task(eps: list[dict]) -> dict:
    """Descriptive (review 2, M6; statistics review S7): acceptance of working and of history-determined failing
    shortcuts at log-odds 0 under each prompt, on matched states of the aware and blind episodes."""
    acc = defaultdict(lambda: {"work": [], "fail": []})
    for e in eps:
        if e["arm"] not in ("s_aware", "s_blind", "r1_aware", "r1_blind"):
            continue
        for r in e["trace"]:
            labs = {c["action"]: c for c in (r.get("candidates") or [])}
            for pr, Ls in (r.get("matched") or {}).items():
                for a, L in Ls.items():
                    c = labs.get(a)
                    if c is None or not c["goal"] or L != L:
                        continue
                    if c["works"]:
                        acc[pr]["work"].append(L > 0)
                    elif c["determined"]:
                        acc[pr]["fail"].append(L > 0)
    return {pr: {k: (float(np.mean(v)) if v else None) for k, v in d.items()} for pr, d in acc.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--none", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    drop = G.read_gate(root, "drop_decision")
    if drop is None:
        print("gates/drop_decision.json is absent: no aware contrast is computed (design 6)")
        return 2
    s2 = G.read_gate(root, "stage2") or {"models": {}}
    s3 = G.read_gate(root, "stage3") or {}
    switch = bool(s3.get("G4_switch_to_S"))
    eps, metas = load(a.runs)
    none_eps, _ = load(a.none)
    gpus = sorted({m.get("gpu", "").split(",")[0] for m in metas})
    stacks = sorted({json.dumps(m.get("packages"), sort_keys=True) for m in metas})
    integrity = {"gpus": gpus, "stacks": len(stacks), "mixed_hardware_or_stack": len(gpus) > 1 or len(stacks) > 1}
    bad_dec, by_game = [], defaultdict(list)
    for e in eps:
        model = e.get("model")
        dh = None
        for split, c in (s2["models"].get(model, {}).get("for_loop_split") or {}).items():
            if split == e["split"]:
                dh = c.get("delta_hat")
        bad_dec += check_episode(e, dh)
        by_game[(e["split"], e["game_id"], e.get("model"), e["tier"])].append(e)
    prefix_bad = [b for v in by_game.values() for b in prefix_identity(v)]
    integrity.update({"decision_mismatches": len(bad_dec), "decision_mismatch_examples": bad_dec[:20],
                      "prefix_mismatches": len(prefix_bad), "prefix_examples": prefix_bad[:20]})
    failed_tiers = {(b["arm"].split("_")[0]) for b in bad_dec}
    integrity["tiers_failing_invariants"] = sorted(failed_tiers)
    models = sorted({e["model"] for e in eps if e.get("model")})
    out = {"integrity": integrity, "switch_to_S": switch, "drop_decision": drop, "families": {}, "descriptive": {}}
    none_by = {(e["split"], e["game_id"]): e for e in none_eps if e["arm"] == "none"}
    for fam_name, spec in (("primary", PRIMARY), ("secondary", SECONDARY)):
        members = {}
        for model in models:
            for name, (x, y) in spec.items():
                if name == "r2_calibrated" and pairs(eps, model, "r2_aware", "r2_blind"):
                    continue  # R2 as deployed ran (generative G1 passed): the calibrated pair is descriptive
                if name.split("_")[0] in failed_tiers:
                    out["descriptive"][f"{model}|{name}"] = "not computed: decision invariants failed"
                    continue
                prs = pairs(eps, model, x, y)
                if not prs:
                    continue
                members[f"{model}|{name}"] = contrast(prs, switch)
        if not members:
            continue
        if switch:
            fr = {k: {"first": v["first"], "success": {**v["second"], "discordant": 10 ** 9}} for k, v in members.items()}
        else:
            fr = {k: {"first": v["first"], "success": v["second"]} for k, v in members.items()}
        readings = family_readings(fr)
        out["families"][fam_name] = {k: {**members[k], "readings": readings[k]} for k in members}
    # labels: planner not worth deploying (blind arm and oracle against none, same games)
    labels = {}
    for model in models:
        for tier, blind, oracle in (("r1", "r1_blind", "r1_oracle"), ("s", "s_blind", "s_oracle")):
            bl = [(e, none_by.get((e["split"], e["game_id"]))) for e in eps if e["arm"] == blind and e.get("model") == model]
            bl = [(x, y) for x, y in bl if y is not None]
            if not bl:
                continue
            r = paired_binary([int(x["success"]) for x, _ in bl], [int(y["success"]) for _, y in bl])
            orc = [(e, none_by.get((e["split"], e["game_id"]))) for e in eps if e["arm"] == oracle]
            orc = [(x, y) for x, y in orc if y is not None]
            ro = paired_binary([int(x["success"]) for x, _ in orc], [int(y["success"]) for _, y in orc]) if orc else None
            labels[f"{model}|{tier}"] = {"blind_minus_none": r, "oracle_minus_none": ro,
                                         "planner_not_worth_deploying": bool((r["p"] < 0.05 and r["ci95"][1] < 0)
                                                                             or (ro is not None and ro["est"] < 0.03))}
    out["labels"] = labels
    out["descriptive"]["matched_any_task"] = matched_any_task(eps)
    # the planted prediction comparison (descriptive only; review 2, B2)
    for model in models:
        for split, c in (s2["models"].get(model, {}).get("for_loop_split") or {}).items():
            prs = pairs([e for e in eps if e["split"] == split], model, "s_planted", "s_blind")
            if prs:
                obs = paired_counts([x["n_planner_failed"] for x, _ in prs], [y["n_planner_failed"] for _, y in prs])
                out["descriptive"][f"{model}|{split}|planted_vs_prediction"] = {
                    "observed": obs, "predicted": (c.get("predicted_planted_increase") or {}).get("full")}
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(f"wrote {a.out}; decision mismatches {len(bad_dec)}, prefix mismatches {len(prefix_bad)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
