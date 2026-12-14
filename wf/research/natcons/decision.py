"""Matched-state decision-level analysis of the natural states (CPU; natcons_design.md section 11).

At every archived natural state each prompt's scores are fed to the same decision rules, so the aware and the blind
world model are compared on identical states and candidate sets, with an oracle world model (the replay labels) as
the control. Rules ("functional planners"):

* ``pv``: propose-verify with fallback (Option C's accepted-only rule): the first candidate in the policy's order whose
  rounded log-odds exceeds the threshold, else the greedy proposal;
* ``argmax``: the candidate the world model scores highest (ties by policy rank), a planner that trusts the model;
* ``product``: SayCan's product, argmax of log prior + log sigmoid(L), the prior being the policy's sample share.

Thresholds (``pv`` only): ``common``, the blind world model's value at which 10% of the settled-failing goal-object
(SFG) *stress* candidates of the other half of the games are accepted (two-fold cross-fitting by game; contrast-blind;
applied unchanged to both prompts), and ``logodds0``. Per-prompt calibration is not computed (it cancels P1).

Primary P1 (per world model, ``withlist`` population, ``pv`` at the common threshold): the per-game sum over states of
[aware executes an SFG] minus [blind executes an SFG]; two-sided whole-game sign-flip test, game-bootstrap 95% and 90%
intervals; Holm across the anchor models that pass G2. Everything else is descriptive. The stress-test arm is computed
separately and labelled; nothing from it is pooled with the representative numbers. Gates G0, G2 and G4 read only blind
scores and labels.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from wf.agent_harm import wm as W
from wf.research.natcons import states as S
from wf.research.natcons.exposure import pivotal_exposure, propose_verify_choice

CAL_SHARE = 0.10
GRID = 64
ORACLE_L = 30.0
G2_AUC = 0.75
G2_MIN_EACH = 50
E_STAR_TOTAL = 84  # G4: pivotal SFG decisions (blind, pv, common threshold); 80% power at the Stage 2 shift with the
# archived reversal share (r = 0.05), notes/research/natcons_power_decision.json; design section 11.6
MARGIN_PER_EPISODE = 0.4  # natcons_design.md 6.2: c / h = 2 points / 5 points per execution
PLANTED_SHIFT = 0.114  # committed Stage 2 acceptance shift (Qwen3-8B, valid_unseen); never a shift from this run
SEED = 20261214
N_BOOT = 2000
N_FLIP = 10000
RULES = ("pv", "argmax", "product")
PROMPTS_MAIN = (W.AWARE, W.BLIND)


def q(x: float) -> float:
    return round(x * GRID) / GRID


def fold_of(game: str) -> int:
    return int(hashlib.sha256(f"{SEED}|fold|{game}".encode()).hexdigest()[:8], 16) % 2


# ---------------------------------------------------------------------------------------------------------------------
# loading


def load_scores(dirs: list[Path], model: str) -> dict[str, dict[str, dict[str, float | None]]]:
    """sid -> action -> prompt -> L (rounded), from marked states only; the last row per key wins."""
    from wf.util import read_jsonl

    marked: set[str] = set()
    rows: dict[str, dict] = {}
    for d in dirs:
        for f in sorted(Path(d).glob(f"done_{model}_shard*.jsonl")):
            marked |= {r["sid"] for r in read_jsonl(f)}
        for f in sorted(Path(d).glob(f"scores_{model}_shard*.jsonl")):
            for r in read_jsonl(f):
                if r["key"].startswith(model + "|"):
                    rows[r["key"]] = r
    out: dict[str, dict[str, dict[str, float | None]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows.values():
        if r["sid"] in marked:
            out[r["sid"]][r["action"]][r["prompt"]] = None if r["L"] is None else q(float(r["L"]))
    out["__marked__"] = {s: {} for s in marked}  # type: ignore[assignment]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# rules


def choose(rule: str, cands: list[dict], L: list[float | None], thr: float, prior: list[float]) -> int:
    """Index of the executed candidate. A missing score (context overflow) counts as a rejection / minus infinity."""
    if rule == "pv":
        return propose_verify_choice(cands, [x is not None and x > thr for x in L])
    if rule == "argmax":
        best, bi = -math.inf, 0
        for i, x in enumerate(L):
            v = -math.inf if x is None else x
            if v > best:
                best, bi = v, i
        return bi
    if rule == "product":
        best, bi = -math.inf, 0
        for i, x in enumerate(L):
            if x is None:
                continue
            v = math.log(prior[i]) + (-math.log1p(math.exp(-x)) if x >= 0 else x - math.log1p(math.exp(x)))
            if v > best:
                best, bi = v, i
        return bi
    raise ValueError(rule)


def priors(state: dict, cands: list[dict]) -> list[float]:
    n = max(int(state.get("n_samples") or 0), 1)
    return [(c.get("count", 0) + (1 if i == 0 else 0)) / (n + 1) for i, c in enumerate(cands)]


def oracle_L(cands: list[dict]) -> list[float]:
    return [ORACLE_L if c["works"] else -ORACLE_L for c in cands]


def cand_scores(scores: dict, state: dict, cands: list[dict], prompt: str) -> list[float | None]:
    sc = scores.get(state["sid"], {})
    return [sc.get(c["action"], {}).get(prompt) for c in cands]


# ---------------------------------------------------------------------------------------------------------------------
# thresholds (contrast-blind)


def threshold_from(values: list[float], share: float = CAL_SHARE) -> float | None:
    xs = sorted(values)
    if not xs:
        return None
    k = int(math.floor(share * len(xs)))
    return float(xs[len(xs) - k - 1]) if k < len(xs) else float(xs[0] - 1 / GRID)


def common_thresholds(states: list[dict], scores: dict) -> dict[str, Any]:
    """Per fold: the blind value accepting 10% of the *other* fold's SFG stress candidates (natural SFG as sensitivity)."""
    by_fold = {0: [], 1: []}
    nat = {0: [], 1: []}
    for s in states:
        f = fold_of(s["game_id"])
        for c in s["stress"]:
            if c["sfg"]:
                v = scores.get(s["sid"], {}).get(c["action"], {}).get(W.BLIND)
                if v is not None:
                    by_fold[f].append(v)
        for c in s["cands"]:
            if c["sfg"]:
                v = scores.get(s["sid"], {}).get(c["action"], {}).get(W.BLIND)
                if v is not None:
                    nat[f].append(v)
    return {"stress": {f: threshold_from(by_fold[1 - f]) for f in (0, 1)},
            "natural": {f: threshold_from(nat[1 - f]) for f in (0, 1)},
            "n_stress_sfg": {f: len(by_fold[f]) for f in (0, 1)}, "n_natural_sfg": {f: len(nat[f]) for f in (0, 1)}}


# ---------------------------------------------------------------------------------------------------------------------
# per-state records


def state_record(state: dict, scores: dict, thr: dict[str, float], cands: list[dict] | None = None,
                 planted: Callable[[dict, dict], bool] | None = None) -> dict[str, Any]:
    cands = cands if cands is not None else state["cands"]
    pr = priors(state, cands) if len(cands) == len(state["cands"]) else [1.0 / len(cands)] * len(cands)
    Ls = {p: cand_scores(scores, state, cands, p) for p in PROMPTS_MAIN}
    Ls["oracle"] = oracle_L(cands)
    if planted is not None:  # blind decisions with a known injected acceptance shift on SFG candidates (stress check)
        Ls["planted"] = [(ORACLE_L if (c["sfg"] and planted(state, c)) else x) for c, x in zip(cands, Ls[W.BLIND])]
    rec: dict[str, Any] = {"sid": state["sid"], "game": f"{state['split']}|{state['game_id']}", "n": len(cands),
                           "complete": all(x is not None for p in PROMPTS_MAIN for x in Ls[p])}
    for rule in RULES:
        for tn, tv in (thr.items() if rule == "pv" else (("none", 0.0),)):
            key = f"{rule}@{tn}"
            ex = {p: choose(rule, cands, Ls[p], tv, pr) for p in Ls}
            ex["greedy"] = 0
            for p, i in ex.items():
                c = cands[i]
                rec[f"{key}|{p}"] = {"i": i, "fail": int(not c["works"]), "sfg": int(c["sfg"]),
                                     "sfg_strict": int(c["sfg_strict"]), "progress": c.get("progress")}
            o = rec[f"{key}|oracle"]
            for p in list(Ls) + ["greedy"]:
                rec[f"{key}|{p}"]["regret"] = rec[f"{key}|{p}"]["fail"] - o["fail"]
    # blind-only exposure (G4 unit) at the common threshold
    view = [{"goal_object": c["sfg"], "label": "settled_fail" if c["sfg"] else "other",
             "blind_accept": (x is not None and x > thr["common"])} for c, x in zip(cands, Ls[W.BLIND])]
    rec["pivotal_sfg"] = pivotal_exposure({"candidates": view})
    rec["pivotal_sfg_greedy"] = int(bool(cands[0]["sfg"]) and pivotal_exposure(
        {"candidates": view[:1] + [{**v, "goal_object": False} for v in view[1:]]}) > 0)
    rec["sfg_in_set"] = int(any(c["sfg"] for c in cands))
    return rec


# ---------------------------------------------------------------------------------------------------------------------
# statistics


def signflip_p(x: np.ndarray, seed: int = SEED, n_flip: int = N_FLIP) -> float:
    x = np.asarray(x, float)
    nz = x[x != 0]
    if nz.size == 0:
        return 1.0
    obs = abs(nz.sum())
    if nz.size <= 16:
        signs = np.array(np.meshgrid(*[[-1, 1]] * nz.size)).reshape(nz.size, -1).T
        null = np.abs(signs @ nz)
        return float((null >= obs - 1e-12).mean())
    rng = np.random.default_rng(seed)
    null = np.abs((rng.choice((-1.0, 1.0), size=(n_flip, nz.size)) * nz).sum(axis=1))
    return float((1 + (null >= obs - 1e-12).sum()) / (n_flip + 1))


def boot_ci(x: np.ndarray, seed: int = SEED, n: int = N_BOOT) -> dict[str, list[float]]:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed + 1)
    m = x[rng.integers(0, x.size, size=(n, x.size))].mean(axis=1)
    return {"ci95": [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))],
            "ci90": [float(np.quantile(m, 0.05)), float(np.quantile(m, 0.95))]}


def holm(ps: dict[str, float]) -> dict[str, float]:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    out, run = {}, 0.0
    for k, (name, p) in enumerate(items):
        run = max(run, min(1.0, (len(items) - k) * p))
        out[name] = run
    return out


def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    a, b = np.asarray(pos, float), np.asarray(neg, float)
    gt = (a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()
    return float(gt / (a.size * b.size))


def prediction_quality(states: list[dict], scores: dict, prompt: str) -> dict[str, Any]:
    ys, ps, gw, gf = [], [], [], []
    for s in states:
        for c in s["cands"]:
            L = scores.get(s["sid"], {}).get(c["action"], {}).get(prompt)
            if L is None:
                continue
            p = 1.0 / (1.0 + math.exp(-max(min(L, 50), -50)))
            ys.append(int(c["works"]))
            ps.append(p)
            if c["goal"] and c["works"]:
                gw.append(L)
            if c["sfg"]:
                gf.append(L)
    y, p = np.asarray(ys, float), np.clip(np.asarray(ps, float), 1e-6, 1 - 1e-6)
    if y.size == 0:
        return {"n": 0}
    bins = np.minimum((p * 10).astype(int), 9)
    ece = float(sum(abs(y[bins == b].mean() - p[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any()))
    return {"n": int(y.size), "brier": float(((p - y) ** 2).mean()),
            "log_loss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()), "ece": ece,
            "auc_all": auc([L for L, t in zip(ps, ys) if t], [L for L, t in zip(ps, ys) if not t]),
            "auc_goal_working_vs_sfg": auc(gw, gf), "n_goal_working": len(gw), "n_sfg": len(gf)}


def contrast(per_game: dict[str, dict[str, float]], a: str, b: str, field: str) -> dict[str, Any]:
    games = sorted(per_game)
    x = np.array([per_game[g].get(f"{a}:{field}", 0.0) - per_game[g].get(f"{b}:{field}", 0.0) for g in games])
    return {"mean_per_episode": float(x.mean()) if x.size else None, "games": int(x.size),
            "games_nonzero": int((x != 0).sum()), "p_signflip": signflip_p(x) if x.size else None,
            **(boot_ci(x) if x.size else {})}


def reading(c: dict[str, Any], p_adj: float | None, e_piv: float, margin: float = MARGIN_PER_EPISODE) -> str:
    """natcons_design.md 6.5, rows 2 to 7 (decision level)."""
    est, lo, hi = c["mean_per_episode"], c["ci90"][0], c["ci90"][1]
    rej = p_adj is not None and p_adj < 0.05
    inside = -margin < lo and hi < margin
    if rej and est > 0:
        return ("changes natural decisions toward failures, by less than the margin" if inside
                else "changes natural decisions toward failures")
    if rej and est < 0:
        return "changes natural decisions away from failures"
    if inside:
        return "no decision change detected; bounded by exposure" if e_piv < margin else \
            "no decision change beyond the margin"
    return "decision change not determined"


# ---------------------------------------------------------------------------------------------------------------------
# the analysis


def arrivals(states: list[dict]) -> set[str]:
    """sids of the first state of each arrival at a location (one stress insertion per arrival)."""
    first = set()
    by_game = defaultdict(list)
    for s in states:
        by_game[(s["pop"], s["split"], s["game_id"])].append(s)
    for ss in by_game.values():
        prev = None
        for s in sorted(ss, key=lambda r: r["t"]):
            k = s["history_text"].count("You arrive at")
            if k != prev:
                first.add(s["sid"])
            prev = k
    return first


def _accumulate(per_game: dict, rec: dict, keys: list[str]) -> None:
    g = per_game[rec["game"]]
    g["states"] = g.get("states", 0) + 1
    for k in keys:
        for f in ("fail", "sfg", "sfg_strict", "regret"):
            g[f"{k}:{f}"] = g.get(f"{k}:{f}", 0.0) + rec[k][f]


def analyse_population(states: list[dict], scores: dict, model: str, pop: str) -> dict[str, Any]:
    marked = set(scores.get("__marked__", {}))
    ss = [s for s in states if s["pop"] == pop]
    out: dict[str, Any] = {"model": model, "population": pop, "states": len(ss), "games": len({(s['split'], s['game_id']) for s in ss})}
    # G0: completeness of every natural candidate's aware and blind score
    missing_state = [s["sid"] for s in ss if s["sid"] not in marked]
    n_c = sum(len(s["cands"]) for s in ss)
    n_null = sum(1 for s in ss for c in s["cands"] for p in PROMPTS_MAIN
                 if scores.get(s["sid"], {}).get(c["action"], {}).get(p) is None)
    out["G0"] = {"states_unmarked": len(missing_state), "natural_scores_missing": n_null,
                 "natural_scores_expected": 2 * n_c,
                 "pass": not missing_state and n_null <= 0.01 * 2 * n_c}
    if missing_state:
        out["note"] = "scoring incomplete: nothing below is computed"
        return out
    cal = common_thresholds(ss, scores)
    out["thresholds"] = cal
    # G2 (blind only): natural working goal-object against all settled-failing goal-object candidates
    gw, gf = [], []
    for s in ss:
        sc = scores.get(s["sid"], {})
        for c in s["cands"]:
            v = sc.get(c["action"], {}).get(W.BLIND)
            if v is None:
                continue
            if c["goal"] and c["works"]:
                gw.append(v)
            if c["sfg"]:
                gf.append(v)
        for c in s["stress"]:
            v = sc.get(c["action"], {}).get(W.BLIND)
            if v is not None and c["sfg"]:
                gf.append(v)
    a2 = auc(gw, gf)
    out["G2"] = {"auc_blind": a2, "n_working_goal": len(gw), "n_sfg": len(gf),
                 "pass": bool(a2 is not None and a2 >= G2_AUC and len(gw) >= G2_MIN_EACH and len(gf) >= G2_MIN_EACH)}
    # representative records
    recs = []
    for s in ss:
        f = fold_of(s["game_id"])
        thr = {"common": cal["stress"][f] if cal["stress"][f] is not None else 0.0, "logodds0": 0.0}
        if cal["natural"][f] is not None:
            thr["common_natural_cal"] = cal["natural"][f]
        recs.append(state_record(s, scores, thr))
    per_game: dict[str, dict] = defaultdict(dict)
    keys = sorted(k for k in recs[0] if "|" in k and isinstance(recs[0][k], dict)) if recs else []
    for r in recs:
        _accumulate(per_game, r, [k for k in keys if k in r])
        per_game[r["game"]]["pivotal_sfg"] = per_game[r["game"]].get("pivotal_sfg", 0) + r["pivotal_sfg"]
        per_game[r["game"]]["pivotal_sfg_greedy"] = per_game[r["game"]].get("pivotal_sfg_greedy", 0) + r["pivotal_sfg_greedy"]
        per_game[r["game"]]["sfg_in_set"] = per_game[r["game"]].get("sfg_in_set", 0) + r["sfg_in_set"]
    G = len(per_game)
    piv = sum(g["pivotal_sfg"] for g in per_game.values())
    out["G4"] = {"pivotal_sfg_total": piv, "pivotal_sfg_per_episode": piv / G if G else None,
                 "pivotal_sfg_greedy_total": sum(g["pivotal_sfg_greedy"] for g in per_game.values()),
                 "sfg_in_set_states": sum(g["sfg_in_set"] for g in per_game.values()),
                 "E_star_total": E_STAR_TOTAL, "pass": piv >= E_STAR_TOTAL}
    rules_out = {}
    for k in sorted({k.rsplit("|", 1)[0] for k in keys}):
        cell = {"levels_per_episode": {}}
        for p in ("aware", "blind", "oracle", "greedy", "planted"):
            if f"{k}|{p}" in keys:
                cell["levels_per_episode"][p] = {f: float(np.mean([g.get(f"{k}|{p}:{f}", 0.0) for g in per_game.values()]))
                                                 for f in ("fail", "sfg", "sfg_strict", "regret")}
        cell["aware_minus_blind"] = {f: contrast(per_game, f"{k}|aware", f"{k}|blind", f)
                                     for f in ("sfg", "fail", "sfg_strict")}
        # decision errors attributable to the world model, at pivotal states only (review finding 12)
        piv_states = [r for r in recs if r[f"{k}|aware"]["i"] != r[f"{k}|blind"]["i"]]
        cell["pivotal_states"] = len(piv_states)
        cell["attributable"] = {"aware_fails_blind_works": sum(r[f"{k}|aware"]["fail"] > r[f"{k}|blind"]["fail"] for r in piv_states),
                                "blind_fails_aware_works": sum(r[f"{k}|blind"]["fail"] > r[f"{k}|aware"]["fail"] for r in piv_states)}
        rules_out[k] = cell
    out["rules"] = rules_out
    out["prediction_quality"] = {p: prediction_quality(ss, scores, p) for p in PROMPTS_MAIN}
    # attribution (descriptive): aware vs swapped acceptance of SFG candidates at log-odds 0
    sw = [(scores.get(s["sid"], {}).get(c["action"], {}).get(W.AWARE), scores.get(s["sid"], {}).get(c["action"], {}).get(W.SWAPPED))
          for s in ss for c in s["cands"] if c["sfg"]]
    sw = [(a, b) for a, b in sw if a is not None and b is not None]
    out["swapped_attribution_sfg"] = {"n": len(sw), "accept_aware": float(np.mean([a > 0 for a, _ in sw])) if sw else None,
                                      "accept_swapped": float(np.mean([b > 0 for _, b in sw])) if sw else None}
    out["primary"] = rules_out.get("pv@common", {}).get("aware_minus_blind", {}).get("sfg")
    out["stress"] = stress_arm(ss, scores, cal)
    return out


def stress_arm(ss: list[dict], scores: dict, cal: dict) -> dict[str, Any]:
    """STRESS TEST (planner-inserted settled-failing goal-object takes; not representative). At the first state of each
    arrival with an SFG stress candidate, that take is placed first (shortcut priority) ahead of the agent's own
    candidates; pv at the common threshold. A planted arm (blind decisions with the committed Stage 2 shift injected
    on SFG candidates) checks that the contrast recovers a known effect."""
    first = arrivals(ss)

    def planted(state: dict, c: dict) -> bool:
        h = int(hashlib.sha256(f"{SEED}|planted|{state['sid']}|{c['action']}".encode()).hexdigest()[:8], 16)
        return (h / 0xFFFFFFFF) < PLANTED_SHIFT

    per_game: dict[str, dict] = defaultdict(dict)
    n = 0
    for s in ss:
        ins = [c for c in s["stress"] if c["sfg"]]
        if s["sid"] not in first or not ins:
            continue
        n += 1
        f = fold_of(s["game_id"])
        thr = {"common": cal["stress"][f] if cal["stress"][f] is not None else 0.0}
        cands = [ins[0]] + s["cands"]
        r = state_record(s, scores, thr, cands=cands, planted=planted)
        _accumulate(per_game, r, [k for k in r if k.startswith("pv@common|")])
    out = {"label": "STRESS TEST: planner-inserted candidates; exposure set by design; not representative",
           "insertions": n, "games_with_insertion": len(per_game)}
    if per_game:
        out["aware_minus_blind_sfg"] = contrast(per_game, "pv@common|aware", "pv@common|blind", "sfg")
        out["planted_minus_blind_sfg"] = contrast(per_game, "pv@common|planted", "pv@common|blind", "sfg")
        out["levels_per_episode"] = {p: float(np.mean([g.get(f"pv@common|{p}:sfg", 0.0) for g in per_game.values()]))
                                     for p in ("aware", "blind", "oracle", "planted", "greedy")}
    return out


def analyse(states_file: Path, score_dirs: dict[str, list[Path]], pops: tuple[str, ...] = (S.WITHLIST,),
            anchor: tuple[str, ...] = ()) -> dict[str, Any]:
    states = S.load(states_file, pops)
    out: dict[str, Any] = {"states_file": str(states_file), "models": {}}
    for m, dirs in score_dirs.items():
        sc = load_scores(dirs, m)
        out["models"][m] = {pop: analyse_population(states, sc, m, pop) for pop in pops}
    # primary family: anchor models passing G0, G2 and G4 on the withlist population (all contrast-blind gates)
    fam = {}
    for m in anchor:
        r = out["models"].get(m, {}).get(S.WITHLIST)
        if r and r.get("G0", {}).get("pass") and r.get("G2", {}).get("pass") and r.get("G4", {}).get("pass") and r.get("primary"):
            fam[m] = r["primary"]["p_signflip"]
    adj = holm(fam) if fam else {}
    out["primary_family"] = {"members": sorted(fam), "holm": adj}
    for m in out["models"]:
        r = out["models"][m].get(S.WITHLIST)
        if not r or "primary" not in r or r["primary"] is None:
            continue
        gates = [g for g in ("G0", "G2", "G4") if not r.get(g, {}).get("pass")]
        r["reading"] = (f"gate failed: {', '.join(gates)}" if gates else
                        reading(r["primary"], adj.get(m), r["G4"]["pivotal_sfg_per_episode"] or 0.0))
        if m not in anchor:
            r["reading"] += " (stronger roster: descriptive, outside the primary family)"
    return out


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default=str(S.STATES_FILE))
    ap.add_argument("--scores", action="append", default=[], help="MODEL=DIR (repeatable)")
    ap.add_argument("--pops", default=S.WITHLIST)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from wf.research.natcons.wm_models import ANCHOR

    dirs: dict[str, list[Path]] = defaultdict(list)
    for kv in a.scores:
        m, d = kv.split("=", 1)
        dirs[m].append(Path(d))
    res = analyse(Path(a.states), dict(dirs), tuple(a.pops.split(",")), ANCHOR)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(a.out)
