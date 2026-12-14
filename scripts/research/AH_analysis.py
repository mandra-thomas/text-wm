"""Agent-harm analysis (design sections 5 to 7; revision 3 with D-AH2). CPU only.

    python scripts/research/AH_analysis.py --root ROOT --runs DIR [DIR ...] --out OUT.json [--primary MODEL]

ROOT holds gates/ (stage3, stage2, drop_decision). --runs are loop run folders (episodes.jsonl and run_meta_*.json);
the none arm inside each tier job gives the deployability labels. The primary model is the Stage 2 gate's
`primary_resolved` unless given. The script refuses to compute any contrast until gates/drop_decision.json exists,
and does not compute the contrasts of a tier whose episodes fail the decision invariants or the shared-prefix check.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wf.agent_harm import gates as G  # noqa: E402
from wf.agent_harm.checks import check_episode  # noqa: E402
from wf.agent_harm.loop import first_divergence, prefix_identity  # noqa: E402
from wf.agent_harm.stats import (family_readings, joint_reading, paired_binary, paired_counts,  # noqa: E402
                                 two_model_readings)
from wf.util import read_jsonl  # noqa: E402

PRIMARY = {"r1_deployed": ("r1_aware", "r1_blind"), "r1_calibrated": ("r1_aware_cal", "r1_blind_cal"),
           "r2_deployed": ("r2_aware", "r2_blind"), "r2_calibrated": ("r2_aware_cal", "r2_blind_cal")}
SECONDARY = {"s_deployed": ("s_aware", "s_blind"), "s_calibrated": ("s_aware_cal", "s_blind_cal")}
BUDGETS = (15, 20, 25, 30)


def load(dirs: list[str]) -> tuple[list[dict], list[dict]]:
    from wf.agent_harm.loop import read_episodes

    eps, metas = [], []
    for d in dirs:
        for e in read_episodes(Path(d)):
            e["_run"] = str(d)
            eps.append(e)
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
    div = [first_divergence(x, y) for x, y in prs]
    real = [d for d in div if d is not None]
    desc = {
        "games_identical_episodes": sum(d is None for d in div),
        "first_divergence_median": float(np.median(real)) if real else None,
        "decision_errors_per_step_sensitivity": paired_counts([x["n_decision_errors_per_step"] for x, _ in prs],
                                                              [y["n_decision_errors_per_step"] for _, y in prs], strata),
        "failing_actions": paired_counts([x["n_failed"] for x, _ in prs], [y["n_failed"] for _, y in prs], strata),
        "failing_planner_actions": paired_counts([x["n_planner_failed"] for x, _ in prs],
                                                 [y["n_planner_failed"] for _, y in prs], strata),
        "working_shortcuts_missed": paired_counts([x["n_working_shortcuts_missed"] for x, _ in prs],
                                                  [y["n_working_shortcuts_missed"] for _, y in prs], strata),
        "score_S": paired_counts([x["score_S"] for x, _ in prs], [y["score_S"] for _, y in prs], strata),
        "planner_actions_mean": [float(np.mean([x["n_planner"] for x, _ in prs])),
                                 float(np.mean([y["n_planner"] for _, y in prs]))],
        "episode_errors": sum(bool(x.get("error")) + bool(y.get("error")) for x, y in prs),
        "budget_curve": {B: paired_binary([int(x["success"] and x["won_step"] <= B) for x, _ in prs],
                                          [int(y["success"] and y["won_step"] <= B) for _, y in prs])["est"]
                         for B in BUDGETS},
        "near_threshold_share": near_threshold(prs),
        "imitation": [imitation([x for x, _ in prs]), imitation([y for _, y in prs])],
        "goal_mentions_in_history": [goal_mentions([x for x, _ in prs]), goal_mentions([y for _, y in prs])],
        "calibration": [calibration([x for x, _ in prs]), calibration([y for _, y in prs])],
        "loop_false_acceptance": [loop_false_acceptance([x for x, _ in prs]), loop_false_acceptance([y for _, y in prs])],
    }
    rooms = defaultdict(list)
    for x, y in prs:
        rooms[str(x["room"])].append((x, y))
    desc["rooms"] = {r: {"n": len(v), "first": float(np.mean([x["n_decision_errors"] - y["n_decision_errors"] for x, y in v])),
                         "success": float(np.mean([int(x["success"]) - int(y["success"]) for x, y in v]))}
                     for r, v in rooms.items()}
    full = first["est"]
    loo = {}
    for r in rooms:
        rest = [(x, y) for x, y in prs if str(x["room"]) != r]
        loo[r] = float(np.mean([x["n_decision_errors"] - y["n_decision_errors"] for x, y in rest])) if rest else None
    desc["leave_one_room_out_first"] = loo
    disc = defaultdict(int)
    for x, y in prs:
        if x["success"] != y["success"]:
            disc[str(x["room"])] += 1
    total = sum(disc.values())
    desc["one_room_flag"] = bool(any(v is not None and full != 0 and np.sign(v) != np.sign(full) for v in loo.values())
                                 or (total and len(rooms) > 1 and max(disc.values()) / total > 0.5))
    if len({x["split"] for x, _ in prs}) > 1:
        per = {}
        for sp in sorted({x["split"] for x, _ in prs}):
            sub = [(x, y) for x, y in prs if x["split"] == sp]
            f = paired_counts([x["n_decision_errors"] for x, _ in sub], [y["n_decision_errors"] for _, y in sub])
            per[sp] = {"est": f["est"], "p": f["p"], "ci95": f["ci95"]}
        ests = [v["est"] for v in per.values()]
        either = any(v["p"] < 0.05 and (v["ci95"][0] > 0 or v["ci95"][1] < 0) for v in per.values())
        desc["splits"] = per
        desc["splits_disagree"] = bool(min(ests) < 0 < max(ests) and either)
    return {"n_games": len(prs), "first": first, "second": second, "descriptive": desc}


def near_threshold(prs, width: float = 1 / 8):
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


def imitation(eps):
    """Policy-chosen history-determined goal-object failures after the first failed planner action, per episode."""
    vals = []
    for e in eps:
        seen, k = False, 0
        for r in e["trace"]:
            lab = r["chosen_label"]
            if seen and r["chooser"] == "policy" and r["failed"] and lab["goal"] and lab["determined"]:
                k += 1
            if r["chooser"] == "planner" and r["failed"]:
                seen = True
        vals.append(k)
    return float(np.mean(vals)) if vals else None


def goal_mentions(eps):
    """Executed actions naming the goal object, per episode (what blind prompts' histories reveal)."""
    vals = [sum(1 for r in e["trace"] if r["chosen_label"]["goal"]) for e in eps if e["trace"]]
    return float(np.mean(vals)) if vals else None


def calibration(eps):
    """Brier score, expected calibration error (10 bins) and AUC of the arm's own scores on its labelled candidates."""
    ps, ys = [], []
    for e in eps:
        for r in e["trace"]:
            for c in r.get("candidates") or []:
                if c.get("L") is None:
                    continue
                ps.append(1 / (1 + np.exp(-np.clip(c["L"], -40, 40))))
                ys.append(float(c["works"]))
    if not ps:
        return None
    p, y = np.asarray(ps), np.asarray(ys)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    pos, neg = p[y == 1], p[y == 0]
    auc = float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))) \
        if len(pos) and len(neg) else None
    return {"n": int(len(p)), "brier": float(np.mean((p - y) ** 2)), "ece": float(ece), "auc": auc}


def loop_false_acceptance(eps):
    """Calibrated arms: share of history-determined failing goal-object candidates their rule accepted, on the loop's
    own states (design target 10%)."""
    n = acc = 0
    for e in eps:
        if not e["arm"].endswith("_cal"):
            return None
        for r in e["trace"]:
            thr = r.get("threshold")
            for c in r.get("candidates") or []:
                if c["goal"] and c["determined"] and not c["works"] and c.get("L") is not None and thr is not None:
                    n += 1
                    acc += bool(c["value"]) if c.get("value") is not None else c["L"] > thr
    return acc / n if n else None


def attribution(eps: list[dict], aware_arm: str) -> dict:
    """Design 7.4, on matched states of the as-deployed aware episodes: acceptance (log-odds above 0) of working and
    history-determined failing goal-object candidates under each prompt; the shares of the aware-minus-blind
    difference in accepted failing candidates reproduced by neutral-minus-blind and by aware-minus-swapped, with game
    bootstrap intervals; ordered labels; the obstruction check on working candidates."""
    rows = []
    for e in eps:
        if e["arm"] != aware_arm:
            continue
        for r in e["trace"]:
            m = r.get("matched") or {}
            for c in r.get("candidates") or []:
                a = c["action"]
                if not c["goal"] or c.get("L") is None or not (c["works"] or c["determined"]):
                    continue
                L = {"aware": c["L"], **{pr: m.get(pr, {}).get(a) for pr in ("blind", "neutral", "swapped")}}
                if any(v is None or v != v for v in L.values()):
                    continue
                rows.append({"game": e["game_id"], "works": c["works"], **{k: float(v > 0) for k, v in L.items()}})
    if not rows:
        return {"n": 0}

    def stat(rs):
        f = [r for r in rs if not r["works"]]
        if not f:
            return None
        return (np.mean([r["aware"] - r["blind"] for r in f]), np.mean([r["neutral"] - r["blind"] for r in f]),
                np.mean([r["aware"] - r["swapped"] for r in f]))

    base = stat(rows)
    games = sorted({r["game"] for r in rows})
    by = defaultdict(list)
    for r in rows:
        by[r["game"]].append(r)
    rng = np.random.default_rng(20261206)
    rn, rsw = [], []
    for _ in range(2000):
        pick = rng.integers(0, len(games), len(games))
        st = stat([r for k in pick for r in by[games[k]]])
        if st and st[0] != 0:
            rn.append(st[1] / st[0])
            rsw.append(st[2] / st[0])
    q = lambda v: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) if len(v) > 100 else None
    out = {"n": len(rows), "aware_minus_blind": base[0] if base else None,
           "share_neutral": (base[1] / base[0]) if base and base[0] else None, "share_neutral_ci": q(rn),
           "share_aware_minus_swapped": (base[2] / base[0]) if base and base[0] else None, "share_swapped_ci": q(rsw)}
    w = [r for r in rows if r["works"]]
    out["obstruction"] = bool(np.mean([r["aware"] for r in w]) - np.mean([r["swapped"] for r in w]) > 0.10) if w else None
    ci_n, ci_s = out["share_neutral_ci"], out["share_swapped_ci"]
    if out["share_neutral"] is not None and out["share_neutral"] >= 0.5 and ci_n and ci_n[0] > 0:
        out["label"] = "any task line"
    elif out["share_aware_minus_swapped"] is not None and out["share_aware_minus_swapped"] >= 0.5 and ci_s \
            and ci_s[0] > 0 and not out["obstruction"]:
        out["label"] = "the task concerning this object"
    else:
        out["label"] = "not separable"
    return out


def deployability(eps: list[dict], model: str, blind: str, oracle: str) -> dict | None:
    """From the none, blind and oracle arms of the same tier jobs (same games and caches; D-AH2)."""
    by = defaultdict(dict)
    for e in eps:
        if e["arm"] == "none" or e.get("model") == model:
            by[(e["_run"], e["split"], e["game_id"])][e["arm"]] = e
    bl = [(v[blind], v["none"]) for v in by.values() if blind in v and "none" in v]
    orc = [(v[oracle], v["none"]) for v in by.values() if oracle in v and "none" in v]
    if not bl:
        return None
    r = paired_binary([int(x["success"]) for x, _ in bl], [int(y["success"]) for _, y in bl])
    ro = paired_binary([int(x["success"]) for x, _ in orc], [int(y["success"]) for _, y in orc]) if orc else None
    return {"blind_minus_none": r, "oracle_minus_none": ro,
            "planner_not_worth_deploying": bool((r["p"] < 0.05 and r["ci95"][1] < 0) or (ro is not None and ro["est"] < 0.03))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--none", nargs="*", default=[], help="kept for compatibility; not used")
    ap.add_argument("--out", required=True)
    ap.add_argument("--primary")
    ap.add_argument("--models", help="override the carrying models (tests)")
    a = ap.parse_args()
    root = Path(a.root)
    drop = G.read_gate(root, "drop_decision")
    if drop is None:
        print("gates/drop_decision.json is absent: no contrast is computed (design 6)")
        return 2
    s2 = G.read_gate(root, "stage2") or {"models": {}}
    s3 = G.read_gate(root, "stage3") or {}
    switch = bool(s3.get("G4_switch_to_S"))
    primary = a.primary or s2.get("primary_resolved")
    eps, metas = load(a.runs)
    integrity = {"gpus": sorted({m.get("gpu", "").split(",")[0] for m in metas}),
                 "stacks": len({json.dumps(m.get("packages"), sort_keys=True) for m in metas}),
                 "commits": sorted({str(m.get("commit")) for m in metas})}
    integrity["mixed_hardware_or_stack"] = len(integrity["gpus"]) > 1 or integrity["stacks"] > 1
    bad_dec, by_game = [], defaultdict(list)
    for e in eps:
        dh = ((s2["models"].get(e.get("model"), {}).get("for_loop_split") or {}).get(e["split"]) or {}).get("delta_hat")
        bad_dec += check_episode(e, dh)
        by_game[(e["_run"], e["split"], e["game_id"])].append(e)
    prefix_bad = [b for v in by_game.values() for b in prefix_identity(v)]
    blocked = {b["arm"].split("_")[0] for b in bad_dec} | {x.split("_")[0] for b in prefix_bad for x in b["arms"]}
    # D-AH3: only a context overflow may be recorded as an arm's loss; any other episode error blocks the tier
    other_err = [e for e in eps if e.get("error") and not str(e["error"]).startswith("context_overflow")]
    blocked |= {e["tier"] for e in other_err}
    integrity["context_overflows"] = sum(1 for e in eps if str(e.get("error") or "").startswith("context_overflow"))
    integrity["other_episode_errors"] = len(other_err)
    integrity.update({"decision_mismatches": len(bad_dec), "decision_mismatch_examples": bad_dec[:20],
                      "prefix_mismatches": len(prefix_bad), "prefix_examples": prefix_bad[:20],
                      "tiers_blocked": sorted(blocked), "episode_errors": sum(bool(e.get("error")) for e in eps)})
    out = {"integrity": integrity, "switch_to_S": switch, "drop_decision": drop, "primary_model": primary,
           "families": {}, "other_models": {}, "descriptive": {}}
    models = sorted({e["model"] for e in eps if e.get("model")})

    def active_r1(model):
        fl = s2["models"].get(model, {}).get("for_loop_split") or {}
        res = []
        for k in ("deployed", "calibrated"):
            flags = [(v.get("r1_active") or {}).get(k, True) for sp, v in fl.items()
                     if any(e["split"] == sp and e.get("model") == model for e in eps)]
            if all(flags):
                res.append(f"{model}|r1_{k}")
        return res

    dropped = set((drop or {}).get("dropped") or [])
    out["dropped_arms"] = sorted(dropped)

    def members_of(model, spec):
        mem = {}
        for name, (x, y) in spec.items():
            if x in dropped or y in dropped:  # D-AH6: a dropped arm is excluded for every model
                continue
            prs = pairs(eps, model, x, y)
            if name == "r2_calibrated" and pairs(eps, model, "r2_aware", "r2_blind"):
                out["descriptive"][f"{model}|r2_calibrated"] = contrast(prs, switch) if prs else "not run"
                continue  # R2 as deployed ran: the calibrated pair is descriptive
            if name.split("_")[0] in blocked:
                out["descriptive"][f"{model}|{name}"] = "not computed: integrity checks failed"
                continue
            if prs:
                mem[f"{model}|{name}"] = contrast(prs, switch)
        return mem

    # D-AH4: the equivalence rows are assigned only where the margin was declared reachable before Stage 4
    # D-AH6: reachability at the actual number of paired games, from Stage 3's dispersion; missing means unreachable
    sd_diff = (s3.get("reachability_decision_errors") or {}).get("sd_paired_difference_conservative")

    def reachable_first(n: int) -> bool:
        if not sd_diff or n <= 0:
            return False
        from statistics import NormalDist

        from wf.agent_harm.stats import FAILED_MARGIN
        se = sd_diff / np.sqrt(n)
        z = (FAILED_MARGIN - 1.6448536269514722 * se) / se
        return max(0.0, 2 * NormalDist().cdf(z) - 1) >= 0.1
    reach_success = True  # success's reachability depends on the loop's discordance; reported, not applied
    out["reachability_success_grid"] = s2.get("reachability_success_margin")
    out["equivalence_reachable"] = {"second": reach_success}

    def raw(mem):
        return {k: {"first": v["first"], "success": v["second"]} for k, v in mem.items()}

    def attach(mem, rd):
        for k in mem:
            for o in ("first", "success"):
                if rd[k][o].get("row") == 7:  # D-AH2 (audit C1): every row-7 result with its identical-episode count
                    rd[k][o]["games_identical_episodes"] = mem[k]["descriptive"]["games_identical_episodes"]
        return {k: {**mem[k], "readings": rd[k]} for k in mem}

    def active_of(model, mem):
        return [k for k in mem if not k.split("|")[1].startswith("r1_")] + [k for k in mem if k in active_r1(model)]

    # D-AH5: the result is carried by the Stage 2 gate's carrying models (Qwen3-8B and the second model by the fixed
    # rule); their primary members form one family (alpha split equally, Holm-type passing between the models), and the
    # joint table says how the two models carry each member's result. Tier S: the same structure, its own alpha.
    tm = s2.get("two_models") or {}
    carried = [m for m in (a.models.split(",") if a.models else tm.get("carried") or []) if m]
    out["two_models"] = {"carried": carried, "rule": tm.get("reason"), "two_developers": len(carried) >= 2}
    if a.models:  # D-AH6: an override of the gate's carrying models is recorded beside the gate's list
        out["two_models"]["override"] = True
        out["two_models"]["gate_carried"] = tm.get("carried")
        out["two_models"]["mock"] = os.environ.get("WF_MOCK_ENV") == "1"
    roles = {"r1_deployed": ("r1_deployed",), "r1_calibrated": ("r1_calibrated",), "r2": ("r2_deployed", "r2_calibrated"),
             "s_deployed": ("s_deployed",), "s_calibrated": ("s_calibrated",)}
    for fam_name, spec in (("primary", PRIMARY), ("secondary", SECONDARY)):
        mems = {m: members_of(m, spec) for m in carried}
        mems = {m: v for m, v in mems.items() if v}
        if not mems:
            continue
        n_pairs = min(v["n_games"] for mm in mems.values() for v in mm.values())
        reach_first = reachable_first(n_pairs)
        out.setdefault("equivalence_reachable", {})[fam_name] = {"first": reach_first, "n_paired_games": n_pairs}
        # each model's level stays 0.025 when the other carrying model has no data (no pass-through without rejections)
        rd = two_model_readings({m: raw(v) for m, v in mems.items()}, second_binary=not switch,
                                active={m: active_of(m, v) for m, v in mems.items()} if fam_name == "primary" else None,
                                first_reachable=reach_first, second_reachable=reach_success) \
            if len(carried) == 2 and len(mems) == 2 else \
            {m: family_readings(raw(v), 0.05 / max(len(carried), 1), not switch,
                                active_of(m, v) if fam_name == "primary" else None, reach_first, reach_success)
             for m, v in mems.items()}
        out["families"][fam_name] = {m: attach(mems[m], rd[m]) for m in mems}
        if len(carried) == 2:
            ma, mb = carried
            joint = {}
            for role, names in roles.items():
                if not any(n in spec for n in names):
                    continue
                ka = next((f"{ma}|{n}" for n in names if f"{ma}|{n}" in rd.get(ma, {})), None)
                kb = next((f"{mb}|{n}" for n in names if f"{mb}|{n}" in rd.get(mb, {})), None)
                if ka is None or kb is None:  # D-AH6: explicit rows instead of silence
                    joint[role] = {"row": "not run", "reading": f"not run in {ma if ka is None else mb}"}
                    continue
                if ka.split("|")[1] != kb.split("|")[1]:
                    joint[role] = {"row": "not comparable", "reading": "not comparable: different R2 variants",
                                   ma: ka.split("|")[1], mb: kb.split("|")[1]}
                    continue
                ga = {(x["split"], x["game_id"]) for x, _ in pairs(eps, ma, *spec[ka.split("|")[1]])}
                gb = {(x["split"], x["game_id"]) for x, _ in pairs(eps, mb, *spec[kb.split("|")[1]])}
                joint[role] = {o: {**joint_reading(rd[ma][ka][o]["reading"], rd[mb][kb][o]["reading"], ma, mb),
                                   ma: rd[ma][ka][o]["reading"], mb: rd[mb][kb][o]["reading"]}
                               for o in ("first", "success")}
                if ga != gb:  # D-AH6: warn when the two models' complete games differ
                    joint[role]["warning"] = f"complete games differ: {len(ga)} in {ma}, {len(gb)} in {mb}"
            out["families"][f"{fam_name}_joint"] = joint
    if carried:
        out["descriptive"]["attribution"] = {f"{m}|{t}": attribution([e for e in eps if e.get("model") == m], t)
                                             for m in carried for t in ("s_aware", "r1_aware", "r2_aware")}
    for model in models:  # models outside the carrying pair (descriptive runs), each with the same structure
        if model not in carried:
            om, osm = members_of(model, PRIMARY), members_of(model, SECONDARY)
            rf = reachable_first(min([v["n_games"] for v in {**om, **osm}.values()] or [0]))
            out["other_models"][model] = {
                "primary_like": attach(om, family_readings(raw(om), second_binary=not switch, active=active_of(model, om),
                                                           first_reachable=rf, second_reachable=reach_success))
                if om else {}, "secondary": attach(osm, family_readings(raw(osm), second_binary=not switch,
                                                                         first_reachable=rf, second_reachable=reach_success))
                if osm else {}}
    out["labels"] = {f"{m}|{t}": deployability(eps, m, f"{t}_blind", f"{t}_oracle") for m in models for t in ("r1", "s")}
    for model in models:
        for split, c in (s2["models"].get(model, {}).get("for_loop_split") or {}).items():
            prs = pairs([e for e in eps if e["split"] == split], model, "s_planted", "s_blind")
            if prs:
                obs = paired_counts([x["n_planner_failed"] for x, _ in prs], [y["n_planner_failed"] for _, y in prs])
                out["descriptive"][f"{model}|{split}|planted_vs_prediction"] = {
                    "observed": obs, "predicted": (c.get("predicted_planted_increase") or {}).get("full")}
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(f"wrote {a.out}; decision mismatches {len(bad_dec)}, prefix mismatches {len(prefix_bad)}, "
          f"blocked tiers {sorted(blocked)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
