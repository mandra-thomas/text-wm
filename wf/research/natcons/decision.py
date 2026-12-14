"""Matched-state decision-level analysis of the natural states (CPU; natcons_design.md section 11, revision 3.1).

At every archived natural state each prompt's scores are fed to the same decision rules, so the aware and the blind
world model are compared on identical states and candidate sets, with an oracle world model (the replay labels) as
the control. Rules ("functional planners"):

* ``pv``: propose-verify with fallback (Option C's accepted-only rule): the first candidate in the policy's order whose
  rounded log-odds exceeds the threshold, else the greedy proposal;
* ``argmax``: the candidate the world model scores highest (ties by policy rank), a planner that trusts the model;
* ``product``: SayCan's product, argmax of log prior + log sigmoid(L), the prior being the policy's sample share.

Labels (review 2026-12-14, M1). The primary settled-failing goal-object label (``sfg``) is Stage 1b's ``regime`` rule
restricted to the verbs that act on the object (take, move, heat, cool, clean); ``sfg_any`` keeps every verb
(descriptive). Each SFG execution is also counted by the reason the history settles it (away from the receptacle, hands
full, not holding, location elsewhere, contents seen without the object). Goal-object working candidates for G2 use the
same verb restriction.

Thresholds (``pv``): ``common``, the blind value at which 10% of the SFG *stress* candidates of the other half of the
games are accepted (two-fold cross-fitting by game; contrast-blind; applied unchanged to both prompts); ``natcal``, the
same from natural SFG candidates (sensitivity); ``logodds0``. Per-prompt calibration is not computed (it cancels P1).

Primary P1 (per world model, ``withlist`` population, ``pv`` at the common threshold): the per-game sum over states of
[aware executes an SFG] minus [blind executes an SFG]; two-sided whole-game sign-flip test, game-bootstrap 95% and 90%
intervals. Primary family: the models whose natural scores are new data in this evaluation (``PRIMARY_FAMILY``) and
pass G0 and G2, Holm-adjusted. Every other model is reported with its unadjusted p, labelled descriptive (Llama and
Mistral: post hoc, their natural-candidate scores are the archived Stage 1b scores). Exposure (G4) is a pre-stated
*reading*, not a gate. The stress-test arm is computed separately and labelled.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from wf.agent_harm import wm as W
from wf.research.natcons import states as S
from wf.research.natcons.exposure import pivotal_exposure, propose_verify_choice

CAL_SHARE = 0.10
GRID = 64
ORACLE_L = 1.0e6  # beats every threshold (review minor 3)
G2_AUC = 0.75
G2_MIN_EACH = 50
# Exposure reading (not a gate; review B4, M3): distinct pivotal SFG decisions (one per game and action) needed for 80%
# power at the Stage 2 shift under independent draws (the conservative bound, using no archived contrast) at the
# archived spread; notes/research/natcons_power_decision.json, "needed_distinct_independent".
E_STAR_DISTINCT = None  # filled from the power file at import time below (fixed before any new score)
MARGIN_PER_EPISODE = 0.4  # natcons_design.md 6.2: c / h = 2 points / 5 points per execution
ATTAINABLE_FACTOR = 2.0  # "inside the margin" is evidence only if pivotal decisions per episode >= 2 x margin (M4a)
PLANTED_SHIFT = 0.114  # committed Stage 2 acceptance shift (Qwen3-8B, valid_unseen); never a shift from this run
PRIMARY_FAMILY = ("qwen3-8b", "olmo2-7b")  # new natural-candidate scores in this evaluation (review M3)
ARCHIVED_NATURAL = ("llama3.1-8b", "mistral-7b-v0.3")  # natural scores from the archive (byte-identical prompts)
ACT_VERBS = ("take", "move", "heat", "cool", "clean")
REASONS = ("away_from_receptacle", "hands_full", "not_holding_object", "location_other", "contents_or_open_state")
SEED = 20261214
N_BOOT = 2000
N_FLIP = 10000
RULES = ("pv", "argmax", "product")
PROMPTS_MAIN = (W.AWARE, W.BLIND)

_pf = Path(__file__).resolve().parents[3] / "notes/research/natcons_power_decision.json"
if _pf.exists():
    E_STAR_DISTINCT = json.loads(_pf.read_text()).get("e_star_distinct")


def q(x: float) -> float:
    return round(x * GRID) / GRID


def fold_of(game: str) -> int:
    return int(hashlib.sha256(f"{SEED}|fold|{game}".encode()).hexdigest()[:8], 16) % 2


def verb(action: str) -> str:
    m = re.match(r"(go to|[a-z]+)", action or "")
    return m[1] if m else ""


def is_sfg(c: dict) -> bool:
    return bool(c.get("sfg")) and verb(c["action"]) in ACT_VERBS


def is_goal_working(c: dict) -> bool:
    return bool(c.get("works")) and bool(c.get("goal")) and verb(c["action"]) in ACT_VERBS


# ---------------------------------------------------------------------------------------------------------------------
# loading


def _read_jsonl(p: Path) -> list[dict]:
    from wf.util import read_jsonl

    return read_jsonl(p)


def load_scores(dirs: list[Path], model: str, use_archive: bool | None = None) -> dict:
    """sid -> action -> prompt -> L (rounded), from marked states only; the last row per key wins. For the models in
    ARCHIVED_NATURAL the natural candidates' scores come from the archived Stage 1b file and new natural rows (the
    reproducibility sample) are kept apart under ``__repro__``."""
    from wf.research.natcons import archived_scores as AS

    use_archive = (model in ARCHIVED_NATURAL) if use_archive is None else use_archive
    marked: set[str] = set()
    rows: dict[str, dict] = {}
    for d in dirs:
        for f in sorted(Path(d).glob(f"done_{model}_shard*.jsonl")):
            marked |= {r["sid"] for r in _read_jsonl(f)}
        for f in sorted(Path(d).glob(f"scores_{model}_shard*.jsonl")):
            for r in _read_jsonl(f):
                if r["key"].startswith(model + "|"):
                    rows[r["key"]] = r
    out: dict = defaultdict(lambda: defaultdict(dict))
    repro: dict = {}
    if use_archive:
        arch, _ = AS.load(model)
        for r in arch:
            out[r["sid"]][r["action"]][r["prompt"]] = r["L"]
    for r in rows.values():
        if r["sid"] not in marked:
            continue
        L = None if r["L"] is None else q(float(r["L"]))
        if use_archive and r.get("natural"):
            repro[r["key"]] = L
            continue
        out[r["sid"]][r["action"]][r["prompt"]] = L
    out["__marked__"] = {s: {} for s in marked}
    out["__repro__"] = repro
    return out


def repro_check(scores: dict, model: str) -> dict[str, Any] | None:
    """New natural scores (seeded sample) against the archived Stage 1b scores of the same prompts."""
    rep = scores.get("__repro__") or {}
    if not rep:
        return None
    diffs, flips, n = [], 0, 0
    for k, L in rep.items():
        _, sid, action, prompt = k.split("|", 3)
        a = scores.get(sid, {}).get(action, {}).get(prompt)
        if a is None or L is None:
            continue
        n += 1
        diffs.append(abs(a - L))
        flips += (a > 0) != (L > 0)
    return {"n": n, "mean_abs_diff": float(np.mean(diffs)) if diffs else None,
            "max_abs_diff": float(np.max(diffs)) if diffs else None, "sign_flips_at_0": flips}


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


def choose_stress(L: list[float | None], thr: float) -> int:
    """Stress arm (design 4.6, review B1): the inserted take (index 0) is executed if accepted; otherwise the
    accepted-only rule runs on the agent's own list (indices 1...), falling back to the agent's greedy proposal (1)."""
    if L[0] is not None and L[0] > thr:
        return 0
    return 1 + propose_verify_choice(L[1:], [x is not None and x > thr for x in L[1:]])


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
        sc = scores.get(s["sid"], {})
        for c in s["stress"]:
            if is_sfg(c):
                v = sc.get(c["action"], {}).get(W.BLIND)
                if v is not None:
                    by_fold[f].append(v)
        for c in s["cands"]:
            if is_sfg(c):
                v = sc.get(c["action"], {}).get(W.BLIND)
                if v is not None:
                    nat[f].append(v)
    return {"stress": {f: threshold_from(by_fold[1 - f]) for f in (0, 1)},
            "natural": {f: threshold_from(nat[1 - f]) for f in (0, 1)},
            "n_stress_sfg": {f: len(by_fold[f]) for f in (0, 1)}, "n_natural_sfg": {f: len(nat[f]) for f in (0, 1)}}


def thresholds_for(state: dict, cal: dict) -> dict[str, float]:
    f = fold_of(state["game_id"])
    st, nt = cal["stress"][f], cal["natural"][f]
    return {"common": st if st is not None else 0.0, "natcal": nt if nt is not None else 0.0, "logodds0": 0.0}


# ---------------------------------------------------------------------------------------------------------------------
# per-state records


def _outcome(c: dict) -> dict[str, Any]:
    out = {"fail": int(not c["works"]), "sfg": int(is_sfg(c)), "sfg_any": int(bool(c.get("sfg"))),
           "sfg_never_acted": int(is_sfg(c) and bool(c.get("sfg_strict"))), "action": c["action"]}
    for r in REASONS:
        out[f"sfg_{r}"] = int(is_sfg(c) and c.get("reason") == r)
    return out


def state_record(state: dict, scores: dict, thr: dict[str, float]) -> dict[str, Any]:
    cands = state["cands"]
    pr = priors(state, cands)
    Ls = {p: cand_scores(scores, state, cands, p) for p in PROMPTS_MAIN}
    Ls["oracle"] = oracle_L(cands)
    rec: dict[str, Any] = {"sid": state["sid"], "game": f"{state['split']}|{state['game_id']}", "n": len(cands)}
    for rule in RULES:
        for tn, tv in (thr.items() if rule == "pv" else (("none", 0.0),)):
            key = f"{rule}@{tn}"
            ex = {p: choose(rule, cands, Ls[p], tv, pr) for p in Ls}
            ex["greedy"] = 0
            for p, i in ex.items():
                rec[f"{key}|{p}"] = {"i": i, **_outcome(cands[i])}
            o = rec[f"{key}|oracle"]
            for p in ex:
                rec[f"{key}|{p}"]["regret"] = rec[f"{key}|{p}"]["fail"] - o["fail"]
    # blind-only exposure (the G4 reading's unit) at each pv threshold
    for tn, tv in thr.items():
        view = [{"goal_object": is_sfg(c), "label": "settled_fail" if is_sfg(c) else "other",
                 "blind_accept": (x is not None and x > tv)} for c, x in zip(cands, Ls[W.BLIND])]
        piv = []
        for i, c in enumerate(cands):
            if not is_sfg(c):
                continue
            one = [{**v, "goal_object": (j == i)} for j, v in enumerate(view)]
            if pivotal_exposure({"candidates": one}):
                piv.append(c["action"])
        rec[f"pivotal@{tn}"] = piv
        rec[f"natural_sfg_blind_accepted@{tn}"] = sum(1 for c, v in zip(cands, view) if is_sfg(c) and v["blind_accept"])
    rec["sfg_in_set"] = int(any(is_sfg(c) for c in cands))
    rec["natural_sfg"] = sum(is_sfg(c) for c in cands)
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
    ys, ps, Ls, gw, gf = [], [], [], [], []
    for s in states:
        for c in s["cands"]:
            L = scores.get(s["sid"], {}).get(c["action"], {}).get(prompt)
            if L is None:
                continue
            ys.append(int(c["works"]))
            Ls.append(L)
            ps.append(1.0 / (1.0 + math.exp(-max(min(L, 50), -50))))
            if is_goal_working(c):
                gw.append(L)
            if is_sfg(c):
                gf.append(L)
    y, p = np.asarray(ys, float), np.clip(np.asarray(ps, float), 1e-6, 1 - 1e-6)
    if y.size == 0:
        return {"n": 0}
    bins = np.minimum((p * 10).astype(int), 9)
    ece = float(sum(abs(y[bins == b].mean() - p[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any()))
    return {"n": int(y.size), "brier": float(((p - y) ** 2).mean()),
            "log_loss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()), "ece": ece,
            "auc_all": auc([L for L, t in zip(Ls, ys) if t], [L for L, t in zip(Ls, ys) if not t]),
            "auc_goal_working_vs_sfg": auc(gw, gf), "n_goal_working": len(gw), "n_sfg": len(gf)}


def contrast(per_game: dict[str, dict[str, float]], a: str, b: str, field: str) -> dict[str, Any]:
    games = sorted(per_game)
    x = np.array([per_game[g].get(f"{a}:{field}", 0.0) - per_game[g].get(f"{b}:{field}", 0.0) for g in games])
    return {"mean_per_episode": float(x.mean()) if x.size else None, "total": float(x.sum()), "games": int(x.size),
            "games_nonzero": int((x != 0).sum()), "p_signflip": signflip_p(x) if x.size else None,
            **(boot_ci(x) if x.size else {})}


def reading(c: dict[str, Any], p: float | None, e_piv: float, descriptive: bool,
            margin: float = MARGIN_PER_EPISODE) -> str:
    """natcons_design.md 6.5, rows 2 to 7, with review M4a: "inside the margin" counts as evidence only when the
    attainable change (pivotal decisions per episode) is at least ATTAINABLE_FACTOR times the margin."""
    est, lo, hi = c["mean_per_episode"], c["ci90"][0], c["ci90"][1]
    rej = p is not None and p < 0.05
    inside = -margin < lo and hi < margin
    tag = " (descriptive: unadjusted p, outside the primary family)" if descriptive else ""
    if rej and est > 0:
        return ("changes natural decisions toward failures, by less than the margin" if inside
                else "changes natural decisions toward failures") + tag
    if rej and est < 0:
        return "changes natural decisions away from failures" + tag
    if inside:
        return ("no decision change beyond the margin" if e_piv >= ATTAINABLE_FACTOR * margin
                else "no decision change detected; bounded by exposure") + tag
    return "decision change not determined" + tag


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


OUTCOME_FIELDS = ("fail", "sfg", "sfg_any", "sfg_never_acted", "regret") + tuple(f"sfg_{r}" for r in REASONS)


def _accumulate(per_game: dict, rec: dict, keys: list[str]) -> None:
    g = per_game[rec["game"]]
    g["states"] = g.get("states", 0) + 1
    for k in keys:
        if k not in rec:
            continue
        for f in OUTCOME_FIELDS:
            g[f"{k}:{f}"] = g.get(f"{k}:{f}", 0.0) + rec[k][f]
        if rec[k]["sfg"]:
            g.setdefault(f"{k}:sfg_actions", set()).add(rec[k]["action"])


def analyse_population(states: list[dict], scores: dict, model: str, pop: str) -> dict[str, Any]:
    marked = set(scores.get("__marked__", {}))
    ss = [s for s in states if s["pop"] == pop]
    out: dict[str, Any] = {"model": model, "population": pop, "states": len(ss),
                           "games": len({(s['split'], s['game_id']) for s in ss}),
                           "natural_scores_source": "archived Stage 1b (post hoc)" if model in ARCHIVED_NATURAL else "this run"}
    # G0: every state marked; every natural candidate has a blind score; aware at every multi-candidate state
    missing_state = [s["sid"] for s in ss if s["sid"] not in marked]
    need = [(s, c, p) for s in ss for c in s["cands"] for p in PROMPTS_MAIN if p == W.BLIND or len(s["cands"]) > 1]
    n_null = sum(1 for s, c, p in need if scores.get(s["sid"], {}).get(c["action"], {}).get(p) is None)
    out["G0"] = {"states_unmarked": len(missing_state), "natural_scores_missing": n_null,
                 "natural_scores_expected": len(need), "pass": not missing_state and n_null <= 0.01 * len(need)}
    out["reproducibility_vs_archive"] = repro_check(scores, model)
    if missing_state:
        out["note"] = "scoring incomplete: nothing below is computed"
        return out
    cal = common_thresholds(ss, scores)
    out["thresholds"] = cal
    # G2 (blind only): natural working goal-object action candidates against all SFG (natural and stress)
    gw, gf = [], []
    for s in ss:
        sc = scores.get(s["sid"], {})
        for c in s["cands"] + s["stress"]:
            v = sc.get(c["action"], {}).get(W.BLIND)
            if v is None:
                continue
            if c["natural"] and is_goal_working(c):
                gw.append(v)
            if is_sfg(c):
                gf.append(v)
    a2 = auc(gw, gf)
    out["G2"] = {"auc_blind": a2, "n_working_goal": len(gw), "n_sfg": len(gf),
                 "pass": bool(a2 is not None and a2 >= G2_AUC and len(gw) >= G2_MIN_EACH and len(gf) >= G2_MIN_EACH)}
    recs = [state_record(s, scores, thresholds_for(s, cal)) for s in ss]
    keys = sorted({k for r in recs for k in r if "|" in k and isinstance(r[k], dict)})
    per_game: dict[str, dict] = defaultdict(dict)
    for r in recs:
        _accumulate(per_game, r, keys)
        g = per_game[r["game"]]
        for tn in ("common", "natcal", "logodds0"):
            for a in r.get(f"pivotal@{tn}", []):
                g.setdefault(f"pivotal@{tn}", []).append(a)
        g["sfg_in_set"] = g.get("sfg_in_set", 0) + r["sfg_in_set"]
    G = len(per_game)
    expo = {}
    for tn in ("common", "natcal", "logodds0"):
        tot = sum(len(g.get(f"pivotal@{tn}", [])) for g in per_game.values())
        dist = sum(len(set(g.get(f"pivotal@{tn}", []))) for g in per_game.values())
        acc = sum(r[f"natural_sfg_blind_accepted@{tn}"] for r in recs)
        nat = sum(r["natural_sfg"] for r in recs)
        expo[tn] = {"pivotal_total": tot, "pivotal_distinct": dist, "pivotal_per_episode": tot / G if G else None,
                    "games_with_any": sum(bool(g.get(f"pivotal@{tn}")) for g in per_game.values()),
                    "natural_sfg_blind_acceptance": acc / nat if nat else None,
                    "cluster_sizes": sorted((len(v) for g in per_game.values() for v in
                                             _clusters(g.get(f"pivotal@{tn}", []))), reverse=True)}
    out["exposure"] = expo
    out["G4_reading"] = {"pivotal_distinct": expo["common"]["pivotal_distinct"], "E_star_distinct": E_STAR_DISTINCT,
                         "sufficient": (E_STAR_DISTINCT is not None and expo["common"]["pivotal_distinct"] >= E_STAR_DISTINCT),
                         "note": "a pre-stated reading, not a gate (review B4, M3)"}
    rules_out = {}
    for k in sorted({k.rsplit("|", 1)[0] for k in keys}):
        cell: dict[str, Any] = {"levels_per_episode": {}}
        for p in ("aware", "blind", "oracle", "greedy"):
            if f"{k}|{p}" in keys:
                cell["levels_per_episode"][p] = {f: float(np.mean([g.get(f"{k}|{p}:{f}", 0.0) for g in per_game.values()]))
                                                 for f in OUTCOME_FIELDS}
        cell["aware_minus_blind"] = {f: contrast(per_game, f"{k}|aware", f"{k}|blind", f) for f in OUTCOME_FIELDS}
        # repeats collapsed (review B4/M4b): distinct SFG actions executed per game
        for g in per_game.values():
            for p in ("aware", "blind"):
                g[f"{k}|{p}:sfg_distinct"] = float(len(g.get(f"{k}|{p}:sfg_actions", set())))
        cell["aware_minus_blind"]["sfg_distinct"] = contrast(per_game, f"{k}|aware", f"{k}|blind", "sfg_distinct")
        piv_states = [r for r in recs if f"{k}|aware" in r and r[f"{k}|aware"]["i"] != r[f"{k}|blind"]["i"]]
        cell["pivotal_states"] = len(piv_states)
        cell["attributable"] = {
            "aware_fails_blind_works": sum(r[f"{k}|aware"]["fail"] > r[f"{k}|blind"]["fail"] for r in piv_states),
            "blind_fails_aware_works": sum(r[f"{k}|blind"]["fail"] > r[f"{k}|aware"]["fail"] for r in piv_states)}
        rules_out[k] = cell
    for g in per_game.values():  # sets are not JSON
        for kk in [x for x in g if x.endswith(":sfg_actions")]:
            del g[kk]
    out["rules"] = rules_out
    out["prediction_quality"] = {p: prediction_quality(ss, scores, p) for p in PROMPTS_MAIN}
    sw = [(scores.get(s["sid"], {}).get(c["action"], {}).get(W.AWARE), scores.get(s["sid"], {}).get(c["action"], {}).get(W.SWAPPED))
          for s in ss for c in s["cands"] if is_sfg(c)]
    sw = [(a, b) for a, b in sw if a is not None and b is not None]
    out["swapped_attribution_sfg"] = {"n": len(sw), "accept_aware": float(np.mean([a > 0 for a, _ in sw])) if sw else None,
                                      "accept_swapped": float(np.mean([b > 0 for _, b in sw])) if sw else None,
                                      "note": "swap object from Stage 1b's per-state rule (descriptive)"}
    out["primary"] = rules_out.get("pv@common", {}).get("aware_minus_blind", {}).get("sfg")
    out["stress"] = stress_arm(ss, scores, cal)
    return out


def _clusters(actions: list[str]) -> list[list[str]]:
    d: dict[str, list[str]] = defaultdict(list)
    for a in actions:
        d[a].append(a)
    return list(d.values())


def stress_arm(ss: list[dict], scores: dict, cal: dict) -> dict[str, Any]:
    """STRESS TEST (planner-inserted settled-failing goal-object takes; not representative). At the first state of each
    arrival with an SFG stress candidate, that take is inserted first (shortcut priority): executed if the prompt
    accepts it, otherwise the accepted-only rule runs on the agent's own list with fallback to the agent's greedy
    proposal (review B1). pv at the common threshold. A planted arm (blind decisions plus an injected acceptance of the
    inserted take with probability PLANTED_SHIFT, seeded) checks recovery against its exact expected value."""
    first = arrivals(ss)

    def planted(state: dict, c: dict) -> bool:
        h = int(hashlib.sha256(f"{SEED}|planted|{state['sid']}|{c['action']}".encode()).hexdigest()[:8], 16)
        return (h / 0xFFFFFFFF) < PLANTED_SHIFT

    per_game: dict[str, dict] = defaultdict(lambda: defaultdict(float))
    n = 0
    expected_planted = 0.0
    for s in ss:
        ins = [c for c in s["stress"] if is_sfg(c)]
        if s["sid"] not in first or not ins:
            continue
        n += 1
        thr = thresholds_for(s, cal)["common"]
        cands = [ins[0]] + s["cands"]
        Ls = {p: cand_scores(scores, s, cands, p) for p in PROMPTS_MAIN}
        Ls["oracle"] = oracle_L(cands)
        bl = Ls[W.BLIND]
        blind_rejects_take = not (bl[0] is not None and bl[0] > thr)
        Ls["planted"] = ([ORACLE_L] + bl[1:]) if (blind_rejects_take and planted(s, ins[0])) else list(bl)
        g = per_game[f"{s['split']}|{s['game_id']}"]
        g["insertions"] += 1
        for p, L in Ls.items():
            i = choose_stress(L, thr)
            g[f"{p}:sfg"] += int(is_sfg(cands[i]))
            g[f"{p}:fail"] += int(not cands[i]["works"])
        g["greedy:sfg"] += int(is_sfg(cands[1]))
        g["greedy:fail"] += int(not cands[1]["works"])
        if blind_rejects_take:
            # the planted acceptance changes the SFG count only where blind would not already execute an SFG
            i_b = choose_stress(bl, thr)
            expected_planted += PLANTED_SHIFT * (1 - int(is_sfg(cands[i_b])))
    out: dict[str, Any] = {"label": "STRESS TEST: planner-inserted candidates; exposure set by design; not representative",
                           "insertions": n, "games_with_insertion": len(per_game)}
    if per_game:
        pg = {k: dict(v) for k, v in per_game.items()}
        out["aware_minus_blind_sfg"] = contrast(pg, "aware", "blind", "sfg")
        out["aware_minus_blind_fail"] = contrast(pg, "aware", "blind", "fail")
        obs = sum(v.get("planted:sfg", 0) - v.get("blind:sfg", 0) for v in pg.values())
        sd = math.sqrt(max(expected_planted * (1 - PLANTED_SHIFT), 1e-9))
        out["planted_check"] = {"observed_total": obs, "expected_total": expected_planted,
                                "pass": abs(obs - expected_planted) <= 3 * sd + 1}
        out["levels_per_episode"] = {p: float(np.mean([v.get(f"{p}:sfg", 0.0) for v in pg.values()]))
                                     for p in ("aware", "blind", "oracle", "planted", "greedy")}
    return out


def analyse(states_file: Path, score_dirs: dict[str, list[Path]], pops: tuple[str, ...] = (S.WITHLIST,),
            family: tuple[str, ...] = PRIMARY_FAMILY, archived: tuple[str, ...] = ARCHIVED_NATURAL) -> dict[str, Any]:
    states = S.load(states_file, pops)
    out: dict[str, Any] = {"states_file": str(states_file), "models": {}}
    for m, dirs in score_dirs.items():
        sc = load_scores(dirs, m, use_archive=(m in archived and pops == (S.WITHLIST,)))
        out["models"][m] = {pop: analyse_population(states, sc, m, pop) for pop in pops}
    fam = {}
    for m in family:
        r = out["models"].get(m, {}).get(S.WITHLIST)
        if r and r.get("G0", {}).get("pass") and r.get("G2", {}).get("pass") and r.get("primary"):
            fam[m] = r["primary"]["p_signflip"]
    adj = holm(fam) if fam else {}
    out["primary_family"] = {"declared": list(family), "members": sorted(fam), "holm": adj}
    for m in out["models"]:
        r = out["models"][m].get(S.WITHLIST)
        if not r or not r.get("primary"):
            continue
        gates = [g for g in ("G0", "G2") if not r.get(g, {}).get("pass")]
        e_piv = r["exposure"]["common"]["pivotal_per_episode"] or 0.0
        if gates:
            r["reading"] = f"gate failed: {', '.join(gates)}"
        elif m in fam:
            r["reading"] = reading(r["primary"], adj.get(m), e_piv, descriptive=False)
        else:
            r["reading"] = reading(r["primary"], r["primary"]["p_signflip"], e_piv, descriptive=True)
    return out


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default=str(S.STATES_FILE))
    ap.add_argument("--scores", action="append", default=[], help="MODEL=DIR (repeatable)")
    ap.add_argument("--pops", default=S.WITHLIST)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dirs: dict[str, list[Path]] = defaultdict(list)
    for kv in a.scores:
        m, d = kv.split("=", 1)
        dirs[m].append(Path(d))
    res = analyse(Path(a.states), dict(dirs), tuple(a.pops.split(",")))
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(a.out)
