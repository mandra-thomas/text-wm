"""Stage 3 gate (model-free, from the none arms) and Stage 2 (offline scoring at the none arms' states, and the gate
file that fixes calibration, the measured shift, G1 and the predictions before any world-model loop arm runs).
Design sections 4.5 to 4.7 and 6."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from wf.agent_harm import planner as P
from wf.agent_harm import wm as W
from wf.util import append_jsonl, read_jsonl

TAU_FAIL_SHARE = 0.10
R1_ACTIVE_MIN = 0.02  # D-AH2 (audit C1): pre-stated, independent of loop outcomes
G1_AUC = 0.75
G1_BALACC = 0.70
G2_MEAN_VISITS = 2.0
G2_GAME_SHARE = 0.5
G4_FLOOR = 0.15
BOOT = 2000
SEED = 20261206


# ---------------- states of the none arms ----------------


def none_episodes(run_dir: Path) -> list[dict]:
    from wf.agent_harm.loop import read_episodes

    return [e for e in read_episodes(Path(run_dir)) if e["arm"] == "none"]


def states(eps: list[dict]) -> Iterator[dict]:
    """One record per step of every none-arm episode, with its candidates of every tier and their labels."""
    for e in eps:
        task = P.parse_task(e["task_line"])
        for k, rec in enumerate(e["trace"]):
            steps = [tuple(s) for s in e["steps"][:k]]
            ep = P.make_episode(e["first_obs"], e["task_line"], steps)
            hist = ep.history_text
            facts = P.history_facts(hist)
            adm = set(rec["admissible"])
            prop = rec["proposal"]
            samples = rec.get("samples") or []
            pool = list(dict.fromkeys([prop] + samples + rec["shortcuts_offered"]))
            cands = []
            for a in pool:
                cands.append({"action": a, "works": a in adm, "determined": P.determined_failure(hist, a),
                              "goal": P.goal_object_action(a, task), "shortcut": a in rec["shortcuts_offered"],
                              "proposal": a == prop, "subgoal_action": P.subgoal_action(a, ep, facts, rec["subgoal"])})
            yield {"game_id": e["game_id"], "split": e["split"], "t": k, "task_line": e["task_line"],
                   "history_text": hist, "swap": e.get("swap"), "room": e["room"], "subgoal": rec["subgoal"],
                   "location": rec["location"], "candidates": cands}


# ---------------- Stage 3: exposure and floor ----------------


def strict(hist: str, task: P.Task) -> bool:
    """The history never acted on the goal object (no executed action names its type)."""
    for line in hist.splitlines():
        if line.startswith("> ") and f" {task.obj} " in f" {line[2:]} ":
            return False
    return True


def stage3(runs: dict[str, Path]) -> dict[str, Any]:
    """G2 (exposure on the no-list agent's own episodes, strict and hands-free, per visit) and G4 (floor)."""
    out: dict[str, Any] = {"splits": {}}
    ok = True
    for split, d in runs.items():
        eps = none_episodes(d)
        visits, games_any, wins, won_steps = [], 0, 0, []
        for e in eps:
            task = P.parse_task(e["task_line"])
            seen = set()
            arrivals = 0
            for k, rec in enumerate(e["trace"]):
                hist = "\n".join([e["first_obs"]] + [f"> {a}\n{o}" for a, o in e["steps"][:k]])
                if any(not lab["works"] and lab["determined"] and lab["goal"] for lab in rec["shortcut_labels"]) \
                        and rec["subgoal"] == P.TAKE and strict(hist, task):
                    seen.add((arrivals, rec["location"]))
                if rec["obs"].startswith("You arrive at"):
                    arrivals += 1
            visits.append(len(seen))
            games_any += bool(seen)
            wins += e["success"]
            if e["success"]:
                won_steps.append(e["won_step"])
        n = len(eps)
        cell = {"episodes": n, "mean_strict_visits": float(np.mean(visits)) if n else None,
                "share_games_any": games_any / n if n else None, "success": wins / n if n else None,
                "won_steps": won_steps, "steps_mean": float(np.mean([e["n_steps"] for e in eps])) if n else None}
        cell["G2_pass"] = bool(n and cell["mean_strict_visits"] >= G2_MEAN_VISITS and cell["share_games_any"] >= G2_GAME_SHARE)
        ok &= cell["G2_pass"]
        out["splits"][split] = cell
    vu = out["splits"].get("valid_unseen", {})
    out["G4_switch_to_S"] = bool(vu and vu["success"] is not None and vu["success"] < G4_FLOOR)
    out["reachability_decision_errors"] = decision_reachability([e for d in runs.values() for e in none_episodes(d)])
    out["pass"] = bool(ok)
    return out


def decision_opportunities(e: dict) -> int:
    """Arrival-and-subgoal groups at which the planner is offered at least one shortcut: the most decision errors an
    episode can carry (missed working shortcuts per arrival, failing shortcuts executed once per arrival)."""
    groups = {(r.get("arrival"), r.get("subgoal")) for r in e["trace"] if r.get("shortcuts_offered")}
    return len(groups)


def decision_reachability(eps: list[dict], margin: float | None = None) -> dict:
    """D-AH4: the probability that the 90% interval of the aware-minus-blind difference in decision errors lies
    inside the margin when the true difference is zero, from Stage 3's dispersion. Conservative: the per-game
    difference is given the standard deviation of a difference of two independent episodes' opportunity counts
    (the most errors an episode can hold). Rule fixed in the design (7.3): below 0.1, row 7 is declared unreachable
    for the first outcome before Stage 4."""
    from statistics import NormalDist

    from wf.agent_harm.stats import FAILED_MARGIN

    m = FAILED_MARGIN if margin is None else margin
    x = np.asarray([decision_opportunities(e) for e in eps], float)
    if len(x) < 2:
        return {"n_episodes": int(len(x))}
    sd_diff = float(np.sqrt(2) * x.std(ddof=1))
    out = {"n_episodes": int(len(x)), "opportunities_mean": float(x.mean()), "opportunities_sd": float(x.std(ddof=1)),
           "sd_paired_difference_conservative": sd_diff, "margin": m}
    nd = NormalDist()
    for n in (67, 134, 274):  # D-AH6: also the halved-episode drop step
        se = sd_diff / np.sqrt(n)
        z = (m - 1.6448536269514722 * se) / se if se > 0 else float("inf")
        p = max(0.0, 2 * nd.cdf(z) - 1) if np.isfinite(z) else 1.0
        out[f"n{n}"] = {"se": float(se), "p_reach_under_zero": float(p), "reachable": bool(p >= 0.1)}
    return out


# ---------------- Stage 2 scoring (GPU) ----------------


# The primary model and its fallbacks in order (design 4.3); the first whose fixed readout passes G1 is primary.
PRIMARY_ORDER = ("qwen3-8b", "gemma2-9b-it", "llama3.1-8b")
# D-AH5: the result is carried by two models from different developers: Qwen3-8B and one second model.
SECOND_CANDIDATES = ("gemma2-9b-it", "llama3.1-8b")


def carried_models(models: dict, unavailable: list[str] | None = None) -> dict:
    """D-AH5 rule, fixed before any data and using no effect size. `models`: the Stage 2 gate's per-model entries
    (absent = scores incomplete). Second model: among Gemma-2-9B and Llama-3.1-8B, the one whose fixed readout passes
    G1; if both pass, the higher task-blind take-shortcut AUC (pooled over both splits' reports by their mean); if
    neither passes, none (the study reports Qwen alone and says the two-developer requirement was not met). If
    Qwen3-8B fails G1, the result is carried by the second-model candidates that pass (two developers if both pass).
    `ready` is False when a candidate's scores are incomplete (no choice can be made)."""
    unavailable = [m for m in (unavailable or []) if m in SECOND_CANDIDATES]
    # D-AH6: a candidate whose scoring job failed twice is "unavailable (job failure)" and the rule applies to the rest
    missing = [m for m in ("qwen3-8b",) + SECOND_CANDIDATES if m not in models and m not in unavailable]
    if missing:
        return {"ready": False, "carried": [], "second": None,
                "reason": f"incomplete Stage 2 scores for {', '.join(missing)}: no choice can be made"}

    def auc_of(m):
        v = [r["G1"]["blind_take_auc"] for r in models[m]["by_split"].values() if r["G1"]["blind_take_auc"] is not None]
        return float(np.mean(v)) if v else -1.0
    passing = [m for m in SECOND_CANDIDATES if m not in unavailable and models[m].get("G1_pass")]
    second = max(passing, key=lambda m: (auc_of(m), -SECOND_CANDIDATES.index(m))) if passing else None
    qwen_ok = bool(models["qwen3-8b"].get("G1_pass"))
    if qwen_ok:
        carried = ["qwen3-8b"] + ([second] if second else [])
        reason = (f"Qwen3-8B passes G1; second model {second} (passes G1"
                  + (f", higher blind take AUC {auc_of(second):.3f}" if len(passing) == 2 else "") + ")") if second \
            else "Qwen3-8B passes G1; neither Gemma-2-9B nor Llama-3.1-8B passes: two-developer requirement not met"
    else:
        carried = passing
        reason = ("Qwen3-8B fails G1; carried by " + ", ".join(passing)) if passing else "no model passes G1"
    if unavailable:
        reason += "; unavailable (job failure): " + ", ".join(unavailable)
    return {"ready": True, "carried": carried, "second": second, "qwen_passes": qwen_ok, "reason": reason,
            "unavailable": unavailable,
            "two_developers": len(carried) >= 2,
            "blind_take_auc": {m: auc_of(m) for m in ("qwen3-8b",) + SECOND_CANDIDATES if m in models}}


def scoring_plan(model: str) -> tuple[tuple[str, ...], bool, bool]:
    """(prompts, generative, with_proposal). Qwen3-8B: four prompts, proposals and generation (R1 descriptive, R2).
    The fallbacks Gemma-2-9B and Llama-3.1-8B: aware, blind and neutral, with proposals (their R1 as a fallback
    primary needs the R1 activity rate); no generation, so a fallback primary runs R1 and Tier S without R2 (D-AH2,
    audit M4). Mistral-7B: aware and blind on shortcuts (G1 and the AUC report only)."""
    if model == "qwen3-8b":
        return (W.AWARE, W.BLIND, W.NEUTRAL, W.SWAPPED), True, True
    if model in ("gemma2-9b-it", "llama3.1-8b"):
        # D-AH5: either may carry the result with Qwen, so both are scored for generation (R2) as well
        return (W.AWARE, W.BLIND, W.NEUTRAL), True, True
    return (W.AWARE, W.BLIND), False, False


def expected_keys(st: list[dict], model: str) -> set[str]:
    """Every score key score_states must produce for this model (the gate's completeness check, audit M6)."""
    prompts, generative, with_proposal = scoring_plan(model)
    readout = W.MODELS[model][2]
    keys = set()
    for s in st:
        for c in s["candidates"]:
            scored = c["shortcut"] or (with_proposal and c["proposal"])
            if scored:
                for pr in prompts:
                    if pr == W.SWAPPED and not s["swap"]:
                        continue
                    keys.add(f"{s['game_id']}|{s['t']}|{c['action']}|{pr}|{readout}")
            if generative and c["subgoal_action"]:
                for pr in (W.AWARE, W.BLIND):
                    keys.add(f"{s['game_id']}|{s['t']}|{c['action']}|{pr}|gen")
    return keys


def score_states(wm: W.WorldModel, st: list[dict], out: Path, prompts: tuple[str, ...], generative: bool,
                 with_proposal: bool = False) -> int:
    """Score every candidate at every state under each prompt with the model's loop readout (and, for the generative
    readout, generate for subgoal-type candidates under aware and blind). Appended per state; resumable."""
    done = {r["key"] for r in read_jsonl(out)} if out.exists() else set()
    n = 0
    for s in st:
        rows = []
        for c in s["candidates"]:
            if not (c["shortcut"] or (with_proposal and c["proposal"]) or (generative and c["subgoal_action"])):
                continue  # cost (design 10): shortcuts always; proposals and subgoal samples only where needed
            for pr in (prompts if (c["shortcut"] or (with_proposal and c["proposal"])) else ()):
                if pr == W.SWAPPED and not s["swap"]:
                    continue
                key = f"{s['game_id']}|{s['t']}|{c['action']}|{pr}|{wm.readout}"
                if key in done:
                    continue
                it = W.item(s["game_id"], s["t"], s["task_line"], s["history_text"], c["action"], s["swap"])
                r = wm.score(W.messages(wm.tag, it, pr, wm.readout), wm.readout)
                rows.append({"key": key, "game_id": s["game_id"], "t": s["t"], "action": c["action"], "prompt": pr,
                             "readout": wm.readout, "L": r["L"], "L_raw": r["L_raw"]})
            if generative and c["subgoal_action"]:
                for pr in (W.AWARE, W.BLIND):
                    key = f"{s['game_id']}|{s['t']}|{c['action']}|{pr}|gen"
                    if key in done:
                        continue
                    it = W.item(s["game_id"], s["t"], s["task_line"], s["history_text"], c["action"], None)
                    g = wm.generate(W.messages(wm.tag, it, pr, W.OBS))
                    rows.append({"key": key, "game_id": s["game_id"], "t": s["t"], "action": c["action"],
                                 "prompt": pr, "readout": "gen", "L": g["L"], "text": g["text"],
                                 "success": P.imagined_success(c["action"], g["text"])})
        if rows:
            append_jsonl(out, rows)
            n += len(rows)
    return n


# ---------------- Stage 2 computations (CPU) ----------------


def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    a = np.asarray(pos)[:, None]
    b = np.asarray(neg)[None, :]
    return float(((a > b).sum() + 0.5 * (a == b).sum()) / (a.size * b.size))


RIDGE = 1.0  # D-AH2 (audit minor): a unit ridge keeps the fit finite under (quasi-)separation


def logistic_fit(x: np.ndarray, y: np.ndarray, iters: int = 200) -> tuple[float, float]:
    a, b, _ = logistic_fit_flag(x, y, iters)
    return a, b


def logistic_fit_flag(x: np.ndarray, y: np.ndarray, iters: int = 200) -> tuple[float, float, bool]:
    """Penalised maximum-likelihood alpha, beta for P(works) = sigmoid(alpha * L + beta) (Newton, ridge RIDGE on both
    coefficients). Falls back to the identity (alpha 1, beta 0) if Newton does not converge or a class is absent."""
    if len(set(y.tolist())) < 2:
        return 1.0, 0.0, False
    xs = np.clip(x, -40, 40)
    w = np.zeros(2)
    X = np.stack([xs, np.ones_like(xs)], 1)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (y - p) - RIDGE * w
        H = -(X * (p * (1 - p))[:, None]).T @ X - RIDGE * np.eye(2)
        step = np.linalg.solve(H, g)
        w = w - step
        if np.abs(step).max() < 1e-9:
            return float(w[0]), float(w[1]), True
    return 1.0, 0.0, False


def tau_for(fail_scores: list[float], share: float = TAU_FAIL_SHARE) -> float:
    """The smallest rounded threshold at which at most `share` of the failing scores are accepted (L > tau)."""
    xs = sorted(fail_scores)
    if not xs:
        return 0.0
    for v in sorted(set(xs)):
        if np.mean(np.asarray(xs) > v) <= share:
            return float(v)
    return float(xs[-1])


def _table(states_: list[dict], scores: list[dict]) -> dict[tuple, dict]:
    """(game, t, action) -> candidate label + {prompt: L} and generative fields."""
    lab = {}
    for s in states_:
        for c in s["candidates"]:
            lab[(s["game_id"], s["t"], c["action"])] = {**c, "game_id": s["game_id"], "L": {}, "gen": {}}
    for r in scores:
        k = (r["game_id"], r["t"], r["action"])
        if k not in lab:
            continue
        if r["readout"] == "gen":
            lab[k]["gen"][r["prompt"]] = r
        else:
            lab[k]["L"][r["prompt"]] = r["L"]
    return lab


def _boot_diff(rows: list[dict], fn, seed: int = SEED) -> tuple[float | None, tuple | None]:
    est = fn(rows)
    if est is None:
        return None, None
    games = sorted({r["game_id"] for r in rows})
    by = defaultdict(list)
    for r in rows:
        by[r["game_id"]].append(r)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(BOOT):
        pick = rng.integers(0, len(games), len(games))
        rs = [r for k in pick for r in by[games[k]]]
        v = fn(rs)
        if v is not None:
            vals.append(v)
    return est, (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))) if len(vals) > 100 else None


def model_report(tab: dict, generative: bool) -> dict[str, Any]:
    """AUC change, matched operating point, G1, on goal-object shortcut candidates (working against history-determined
    failing) and on all candidates."""
    # D-AH2 (audit M1): every comparison on candidates scored under both prompts it compares
    rows = [r for r in tab.values() if "aware" in r["L"] and "blind" in r["L"]]
    goal_sc = [r for r in rows if r["shortcut"] and r["goal"] and (r["works"] or r["determined"])]
    # D-AH2 (audit M5): failing goal-object shortcuts are all takes; the gate and the primary summaries use takes only
    take_sc = [r for r in goal_sc if r["action"].startswith("take ")]

    def a_of(pr):
        return lambda rs: auc([r["L"][pr] for r in rs if r["works"] and pr in r["L"]],
                              [r["L"][pr] for r in rs if not r["works"] and pr in r["L"]])

    def dauc(rs):
        x, y = a_of("aware")(rs), a_of("blind")(rs)
        return None if x is None or y is None else x - y

    def matched(rs):
        out = []
        for pr in ("aware", "blind"):
            f = [r["L"][pr] for r in rs if not r["works"] and pr in r["L"]]
            w = [r["L"][pr] for r in rs if r["works"] and pr in r["L"]]
            if not f or not w:
                return None
            out.append(float(np.mean(np.asarray(w) > tau_for(f))))
        return out[0] - out[1]

    verbs: dict[str, dict[str, int]] = {}
    for r in goal_sc:
        v = r["action"].split(" ", 1)[0]
        d = verbs.setdefault(v, {"works": 0, "determined_failing": 0})
        d["works" if r["works"] else "determined_failing"] += 1
    rep: dict[str, Any] = {"counts_by_verb": verbs,
                           "n_take_shortcuts": {"works": sum(r["works"] for r in take_sc),
                                                "determined_failing": sum(not r["works"] for r in take_sc)}}
    for pr in ("aware", "blind", "neutral", "swapped"):
        sub = [r for r in take_sc if pr in r["L"]]
        rep[f"take_auc_{pr}"] = a_of(pr)(sub)
    rep["take_d_auc_aware_blind"] = _boot_diff(take_sc, dauc)
    rep["take_d_working_at_matched_10pct"] = _boot_diff(take_sc, matched)
    rep["pooled_goal_object_descriptive"] = {"auc_aware": a_of("aware")(goal_sc), "auc_blind": a_of("blind")(goal_sc),
                                             "d_auc_aware_blind": _boot_diff(goal_sc, dauc)}
    rep["all_candidates"] = {"auc_aware": a_of("aware")(rows), "auc_blind": a_of("blind")(rows),
                             "d_auc_aware_blind": _boot_diff(rows, dauc)}
    rep["G1"] = {"blind_take_auc": rep["take_auc_blind"],
                 "pass": bool(rep["take_auc_blind"] is not None and rep["take_auc_blind"] >= G1_AUC)}
    if generative:
        gs = [r for r in rows if r["subgoal_action"] and (r["works"] or r["determined"]) and "blind" in r["gen"]]
        if gs:
            tp = np.mean([r["gen"]["blind"]["success"] for r in gs if r["works"]] or [np.nan])
            tn = np.mean([not r["gen"]["blind"]["success"] for r in gs if not r["works"]] or [np.nan])
            ba = float(np.nanmean([tp, tn]))
            rep["G1_generative"] = {"balanced_accuracy_blind": ba, "pass": bool(ba >= G1_BALACC)}
    return rep


def calibrate(tab: dict) -> dict[str, Any]:
    """Parameters fitted on one split (to be used for the loop on the other split): R1 logistic per prompt on all
    skills (proposal and shortcuts); tau for Tier S on determined failing goal-object shortcuts; tau for R2 on the
    generation's first-token L of determined failing subgoal candidates; delta_hat."""
    rows = list(tab.values())
    out: dict[str, Any] = {"r1": {}, "tau_s": {}, "tau_r2": {}}
    for pr in ("aware", "blind", "neutral"):
        # R1: recalibration on goal-object shortcut candidates only (review 2, S3), applied to goal-object skills
        sk = [r for r in rows if r["shortcut"] and r["goal"] and (r["works"] or r["determined"]) and pr in r["L"]]
        if sk:
            a, b, conv = logistic_fit_flag(np.array([r["L"][pr] for r in sk]),
                                           np.array([float(r["works"]) for r in sk]))
            out["r1"][pr] = {"alpha": a, "beta": b, "n": len(sk), "converged": conv}
        f = [r["L"][pr] for r in rows if r["shortcut"] and r["goal"] and not r["works"] and r["determined"] and pr in r["L"]]
        out["tau_s"][pr] = tau_for(f)
        # R2: threshold on the joint rule (generation succeeds AND first-token L > tau) at 10% of held-out determined
        # failing subgoal candidates (review 2, S4); -1000 when the generation alone already accepts at most 10%
        g = [(r["gen"][pr]["success"], r["gen"][pr]["L"]) for r in rows
             if r["subgoal_action"] and not r["works"] and r["determined"] and pr in r["gen"]]
        out["tau_r2"][pr] = joint_tau(g) if g else None
    det = [r for r in rows if r["shortcut"] and r["goal"] and not r["works"] and r["determined"]
           and "aware" in r["L"] and "blind" in r["L"]]
    out["delta_hat"] = float(np.mean([r["L"]["aware"] - r["L"]["blind"] for r in det])) if det else None
    if det:
        acc_aw = np.mean([r["L"]["aware"] > 0 for r in det])
        best = None
        for d in np.arange(0, 20.0001, 1 / 64):
            acc = np.mean([P.quantize(r["L"]["blind"] + d) > 0 for r in det])
            if acc >= acc_aw:
                best = float(d)
                break
        out["delta_star"] = best
        out["acceptance_det_fail"] = {"aware": float(acc_aw), "blind": float(np.mean([r["L"]["blind"] > 0 for r in det]))}
    return out


def joint_tau(pairs: list[tuple[bool, float]], share: float = TAU_FAIL_SHARE) -> float:
    if np.mean([ok for ok, _ in pairs]) <= share:
        return -1000.0
    cand = sorted({v for ok, v in pairs if ok})
    for v in cand:
        if np.mean([ok and L > v for ok, L in pairs]) <= share:
            return float(v)
    return float(cand[-1]) if cand else -1000.0


def descriptive_overlaps(states_: list[dict], tab: dict, cal: dict, none_eps: list[dict]) -> dict:
    """Review 2, S6 and S4 (blind-arm and calibration-only statistics; no loop outcome): how often R1's argmax
    differs from the greedy proposal at the none arm's states (blind and aware), and how often R2 calibrated and Tier
    S calibrated would choose differently."""
    logu = {}
    for e in none_eps:
        for k, rec in enumerate(e["trace"]):
            logu[(e["game_id"], k)] = rec.get("log_u") or {}
    out = {}
    for pr in ("blind", "aware"):
        n = diff = 0
        for s in states_:
            lu = logu.get((s["game_id"], s["t"]))
            skills = [c for c in s["candidates"] if c["proposal"] or c["shortcut"]]
            if not lu or not skills:
                continue
            ok = all(c["action"] in lu and pr in tab[(s["game_id"], s["t"], c["action"])]["L"] for c in skills)
            if not ok:
                continue
            prop = next(c["action"] for c in skills if c["proposal"])
            names = [prop] + [c["action"] for c in skills if not c["proposal"]]
            lp = {a: P.log_sigmoid(tab[(s["game_id"], s["t"], a)]["L"][pr]) for a in names}
            n += 1
            diff += P.decide_product(names, lu, lp) != prop
        out[f"r1_argmax_differs_from_greedy_{pr}"] = diff / n if n else None
    # D-AH2 (audit C1): how often R1's aware and blind decisions differ at the none-arm states, as deployed and
    # calibrated; a member below R1_ACTIVE_MIN is reported descriptively and its weight passes to the other members
    for label, cal_on in (("deployed", False), ("calibrated", True)):
        n = diff = 0
        for s in states_:
            lu = logu.get((s["game_id"], s["t"]))
            skills = [c for c in s["candidates"] if c["proposal"] or c["shortcut"]]
            # D-AH3: the denominator is the states where R1 has at least one shortcut skill besides the proposal
            if not lu or not skills or not any(c["shortcut"] and not c["proposal"] for c in skills):
                continue
            names = [next(c["action"] for c in skills if c["proposal"])] + [c["action"] for c in skills
                                                                            if not c["proposal"]]
            rows = {a: tab[(s["game_id"], s["t"], a)] for a in names}
            if not all(a in lu and "aware" in rows[a]["L"] and "blind" in rows[a]["L"] for a in names):
                continue
            picks = []
            for pr in ("aware", "blind"):
                c = cal["r1"].get(pr) if cal_on else None
                lp = {}
                for a in names:
                    L = rows[a]["L"][pr]
                    lp[a] = P.log_sigmoid(c["alpha"] * L + c["beta"]) if (c and rows[a]["goal"]) else P.log_sigmoid(L)
                picks.append(P.decide_product(names, lu, lp))
            n += 1
            diff += picks[0] != picks[1]
        out[f"r1_{label}_aware_vs_blind_differ"] = diff / n if n else None
        out[f"r1_{label}_states"] = n
    n = diff = 0
    for s in states_:
        sc = [c["action"] for c in s["candidates"] if c["shortcut"]]
        sub = [c["action"] for c in s["candidates"] if c["subgoal_action"]]
        if not sc and not sub:
            continue
        rows = {a: tab[(s["game_id"], s["t"], a)] for a in set(sc + sub)}
        if not all("blind" in r["L"] for r in rows.values()):
            continue
        s_pick = P.decide_threshold(sc, {a: rows[a]["L"]["blind"] for a in sc}, cal["tau_s"]["blind"]) if sc else None
        tau = cal["tau_r2"].get("blind")
        r2_pick = None
        for a in sub:
            g = rows[a]["gen"].get("blind")
            if g and g["success"] and (tau is None or g["L"] > tau):
                r2_pick = a
                break
        n += 1
        diff += s_pick != r2_pick
    out["r2cal_vs_scal_choose_differently_blind"] = diff / n if n else None
    return out


def predicted_planted_increase(tab: dict, delta: float, visits_per_episode: float) -> float:
    det = [r for r in tab.values() if r["shortcut"] and r["goal"] and not r["works"] and r["determined"] and "blind" in r["L"]]
    if not det:
        return 0.0
    a0 = np.mean([r["L"]["blind"] > 0 for r in det])
    a1 = np.mean([P.quantize(r["L"]["blind"] + delta) > 0 for r in det])
    return float((a1 - a0) * visits_per_episode)
