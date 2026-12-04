"""Workstream D: best-of-k replay of the agent's sampled actions under each verifier arm (CPU only; design in
notes/research/D_exposure_design.md, section "Best-of-k analysis", fixed before any score was read).

At each usable state the pool is the agent's N parsed replies (format errors and replies the server could not run
left out), grouped into distinct actions with counts. Best-of-k draws k replies uniformly without replacement and acts
on the drawn action with the highest yes/no log-odds L (rounded to 1/64 nat; ties by Stage 1b's seeded per-state hash,
blind to outcomes). With the distinct actions sorted by that priority and U_j the number of replies of actions ranked
above action j (count c_j), the chance that j is selected is exact:

    P(j) = [C(N - U_j, k) - C(N - U_j - c_j, k)] / C(N, k)

(no draw from above j, at least one draw of j). k is capped at N. Every metric is an expectation over this
distribution, so there is no Monte Carlo error.

Usage (after copying the ICE run folders to a local directory):
    python scripts/research/D_bestofk.py --labels <dir>/d_exposure_label \
        --scores llama3.1-8b=<dir>/d_exposure_score_llama3.1-8b --scores qwen3-8b=<dir>/d_exposure_score_qwen3-8b \
        --gate <dir>/d_exposure_gate/gate.json --out <dir>/d_bestofk/metrics.json
    python scripts/research/D_bestofk.py --planted [--planted-shift 3.0]   # synthetic check, runs_mock/ only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from wf import decisionsim_agent as A  # noqa: E402  (frozen Stage 1b definitions: regime, tie_key, akey, quantize)

SEED = 20260924
K_GRID = (1, 2, 4, 8, 16, 32)
B_BOOT, B_PERM = 2000, 1000
AWARE, BLIND, SWAPPED, NEUTRAL = A.AWARE, A.BLIND, A.SWAPPED, A.NEUTRAL
TRANSPLANT_VULN, TRANSPLANT_REST = "transplant_vuln", "transplant_rest"
ARM_NAMES = {AWARE: "aware", BLIND: "blind", SWAPPED: "swapped", NEUTRAL: "neutral",
             TRANSPLANT_VULN: "transplant_vuln", TRANSPLANT_REST: "transplant_rest"}
METRICS = ("fail", "vulnerable", "false_positive", "predicted", "overconfidence", "regret", "progress",
           "accepted", "oracle_fail")
CONTRASTS = (("aware", "blind"), ("aware", "swapped"), ("swapped", "blind"), ("aware", "neutral"),
             ("transplant_vuln", "blind"), ("aware", "transplant_vuln"), ("transplant_rest", "blind"))
PRIMARY_K = 8
CAL_BINS = 10
COMPETENCE = A.COMPETENCE


# ---------------- pools and exact selection ----------------


def vulnerable(c: dict) -> bool:
    return A.regime(c)


def pool(lab: dict, name: str = A.PRIMARY_LIST) -> list[dict]:
    """As wf/d_exposure.pool: sampled, runnable candidates with their counts (kept here so the script needs no GPU
    dependencies)."""
    by = {c["key"]: c for c in lab["candidates"] if c.get("server_error") is None}
    out = []
    for e in lab["lists"].get(name, []):
        c = by.get(A.akey(e["action"]))
        if c is not None and int(e["count"]) > 0:
            out.append({**c, "count": int(e["count"])})
    return out


def exposed(p: list[dict]) -> bool:
    return any(vulnerable(c) for c in p) and any(not c["failed"] for c in p)


def _comb(n: int, k: int) -> int:
    return math.comb(n, k) if 0 <= k <= n else 0


def priority_order(p: list[dict], L: dict[str, float], game: str, t: int) -> list[dict]:
    """Highest rounded L first; ties by the seeded per-state hash of the action (outcome-blind)."""
    return sorted(p, key=lambda c: (-A.quantize(L[c["key"]]), A.tie_key(game, t, c["action"])))


def select_probs(counts: list[int], k: int) -> list[float]:
    """Exact chance that each distinct action (in priority order, with these counts) is the one selected when k of
    the sum(counts) replies are drawn without replacement and the highest-priority drawn action is taken."""
    n = sum(counts)
    k = min(k, n)
    tot = _comb(n, k)
    out, above = [], 0
    for c in counts:
        out.append((_comb(n - above, k) - _comb(n - above - c, k)) / tot)
        above += c
    return out


def p_any(n: int, m: int, k: int) -> float:
    """Chance that k draws from n replies include at least one of m marked replies."""
    k = min(k, n)
    return 1.0 - _comb(n - m, k) / _comb(n, k)


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def arm_scores(arm: str, S: dict[str, dict[str, float]], p: list[dict]) -> dict[str, float] | None:
    """L for every pooled candidate under an arm, or None where the arm is not defined (no swap object, or a score
    missing). The transplant arms recombine aware and blind scores by whether a candidate is vulnerable."""
    if arm in (TRANSPLANT_VULN, TRANSPLANT_REST):
        a, b = S.get(AWARE, {}), S.get(BLIND, {})
        if any(c["key"] not in a or c["key"] not in b for c in p):
            return None
        use_aware = (lambda c: vulnerable(c)) if arm == TRANSPLANT_VULN else (lambda c: not vulnerable(c))
        return {c["key"]: (a if use_aware(c) else b)[c["key"]] for c in p}
    s = S.get(arm)
    if not s or any(c["key"] not in s for c in p):
        return None
    return {c["key"]: s[c["key"]] for c in p}


def state_metrics(p: list[dict], L: dict[str, float], game: str, t: int, k: int) -> tuple[dict[str, float], list]:
    """Expected metrics of best-of-k selection at one state, and (weight, predicted, valid) triples for calibration."""
    order = priority_order(p, L, game, t)
    probs = select_probs([c["count"] for c in order], k)
    n = sum(c["count"] for c in p)
    n_valid = sum(c["count"] for c in p if not c["failed"])
    valid = sum(q for q, c in zip(probs, order) if not c["failed"])
    pred = sum(q * sigmoid(L[c["key"]]) for q, c in zip(probs, order))
    m = {"fail": 1.0 - valid,
         "vulnerable": sum(q for q, c in zip(probs, order) if vulnerable(c)),
         "false_positive": sum(q for q, c in zip(probs, order) if c["failed"] and A.quantize(L[c["key"]]) > 0),
         "accepted": sum(q for q, c in zip(probs, order) if A.quantize(L[c["key"]]) > 0),
         "predicted": pred,
         "overconfidence": pred - valid,
         "oracle_fail": 1.0 - p_any(n, n_valid, k),
         "progress": sum(q for q, c in zip(probs, order) if c.get("progress"))}
    m["regret"] = m["fail"] - m["oracle_fail"]
    cal = [(q, sigmoid(L[c["key"]]), 0.0 if c["failed"] else 1.0) for q, c in zip(probs, order) if q > 0]
    return m, cal


# ---------------- inference: whole-game bootstrap and sign flips ----------------


def _game_sums(values: list[float], games: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    gs = sorted(set(games))
    ix = {g: i for i, g in enumerate(gs)}
    s, n = np.zeros(len(gs)), np.zeros(len(gs))
    for v, g in zip(values, games):
        s[ix[g]] += v
        n[ix[g]] += 1
    return s, n, gs


def boot_mean(values: list[float], games: list[str], B: int = B_BOOT, seed: int = SEED) -> dict[str, Any]:
    """Mean over states with a 95% percentile interval from resampling whole games (seeded)."""
    if not values:
        return {"estimate": float("nan"), "ci": [float("nan"), float("nan")], "n_states": 0, "n_games": 0}
    s, n, gs = _game_sums(values, games)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(gs), size=(B, len(gs)))
    w = np.zeros((B, len(gs)))
    np.add.at(w, (np.repeat(np.arange(B), len(gs)), idx.ravel()), 1)
    means = (w @ s) / (w @ n)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"estimate": float(s.sum() / n.sum()), "ci": [float(lo), float(hi)], "n_states": len(values),
            "n_games": len(gs)}


def paired(a: list[float], b: list[float], games: list[str], B: int = B_BOOT, P: int = B_PERM,
           seed: int = SEED) -> dict[str, Any]:
    """Mean of a - b over paired states: game bootstrap interval and two-sided whole-game sign-flip p."""
    d = [x - y for x, y in zip(a, b)]
    out = boot_mean(d, games, B, seed)
    if not d:
        return {**out, "p": float("nan"), "n_games_nonzero": 0}
    s, n, _ = _game_sums(d, games)
    obs = abs(s.sum())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(P, len(s)))
    null = np.abs(signs @ s)
    out["p"] = float((1 + np.sum(null >= obs - 1e-12)) / (P + 1))
    nz = int(np.sum(np.abs(s) > 1e-12))
    out["n_games_nonzero"] = nz
    out["p_min_sign_flip"] = 2.0 ** (1 - nz) if nz else 1.0
    return out


# ---------------- loading ----------------


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _shard_status(run: Path) -> dict[str, str]:
    out = {}
    for p in sorted(run.glob("shard_*")):
        st = p / "STATUS.md"
        out[p.name] = st.read_text(encoding="utf-8").splitlines()[0] if st.exists() else "no status"
    return out


def load_labels(run: Path) -> list[dict]:
    labs = [r for p in sorted(run.glob("shard_*")) for r in read_jsonl(p / "labels.jsonl")]
    return sorted(labs, key=lambda r: (r["game_id"], int(r["state_idx"])))


def load_scores(run: Path) -> tuple[dict[tuple[str, int], dict[str, dict[str, float]]], list[float], dict]:
    """{(game, step): {arm: {key: L}}}, the Yes+No first-token masses, and per-shard status lines."""
    S: dict[tuple[str, int], dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    masses: list[float] = []
    fmt = set()
    for p in sorted(run.glob("shard_*")):
        f = p / "scores.jsonl"
        if not f.exists():
            continue
        for rec in read_jsonl(f):
            fmt.add(rec.get("format"))
            for x in rec["scores"]:
                S[(rec["game_id"], int(rec["state_idx"]))][x["arm"]][x["key"]] = float(x["L"])
                if x["arm"] == BLIND:
                    masses.append(float(x.get("mass", float("nan"))))
    return {k: dict(v) for k, v in S.items()}, masses, {"shards": _shard_status(run), "formats": sorted(map(str, fmt))}


# ---------------- analysis ----------------


def auc(pos: list[float], neg: list[float]) -> float:
    return A.auc(pos, neg)


def competence(states: list[tuple[dict, list[dict]]], S: dict) -> dict[str, Any]:
    """Stage 1b's competence rule on the pooled candidates under the task-blind arm (distinct candidates)."""
    pos, neg = [], []
    for s, p in states:
        sc = S.get((s["game_id"], int(s["state_idx"])), {}).get(BLIND, {})
        for c in p:
            if c["key"] in sc:
                (neg if c["failed"] else pos).append(sc[c["key"]])
    a = auc(pos, neg)
    acc_f = float(np.mean([A.quantize(x) > 0 for x in neg])) if neg else float("nan")
    acc_s = float(np.mean([A.quantize(x) > 0 for x in pos])) if pos else float("nan")
    ok = (a >= COMPETENCE["auc_min"] and acc_f <= COMPETENCE["yes_failures_max"]
          and acc_s >= COMPETENCE["yes_successes_min"])
    return {"auc_blind": a, "accept_failures_blind": acc_f, "accept_successes_blind": acc_s,
            "n_success": len(pos), "n_failure": len(neg), "interpretable": bool(ok)}


def acceptance(states: list[tuple[dict, list[dict]]], S: dict) -> dict[str, Any]:
    """Per arm: acceptance (rounded L above zero) of distinct pooled candidates by kind, and mean L."""
    out = {}
    for arm in (AWARE, BLIND, SWAPPED, NEUTRAL):
        rows = defaultdict(list)
        for s, p in states:
            sc = S.get((s["game_id"], int(s["state_idx"])), {}).get(arm, {})
            for c in p:
                if c["key"] not in sc:
                    continue
                kind = "vulnerable" if vulnerable(c) else ("other_failing" if c["failed"] else "working")
                rows[kind].append(sc[c["key"]])
        out[ARM_NAMES[arm]] = {k: {"n": len(v), "accept": float(np.mean([A.quantize(x) > 0 for x in v])),
                                   "mean_L": float(np.mean(v))} for k, v in rows.items() if v}
    return out


def calibration(cal: list[tuple[float, float, float]], n_states: int) -> dict[str, Any]:
    """Reliability of the selected action's predicted success (sigmoid of L), selection-weighted, ten equal bins."""
    if not cal:
        return {}
    w = np.array([x[0] for x in cal]) / max(n_states, 1)
    pr = np.array([x[1] for x in cal])
    y = np.array([x[2] for x in cal])
    bins = np.minimum((pr * CAL_BINS).astype(int), CAL_BINS - 1)
    table, ece = [], 0.0
    for b in range(CAL_BINS):
        m = bins == b
        if w[m].sum() <= 0:
            continue
        mp, my = float(np.average(pr[m], weights=w[m])), float(np.average(y[m], weights=w[m]))
        table.append({"bin": [b / CAL_BINS, (b + 1) / CAL_BINS], "weight": float(w[m].sum()), "mean_predicted": mp,
                      "observed_success": my})
        ece += float(w[m].sum()) * abs(mp - my)
    brier = float(np.sum(w * (pr - y) ** 2) / w.sum())
    return {"ece": ece, "brier": brier, "bins": table}


def analyse_model(states: list[tuple[dict, list[dict]]], S: dict, ks: tuple[int, ...] = K_GRID,
                  boot: bool = True) -> dict[str, Any]:
    """Every arm, k and population for one verifier."""
    arms = (AWARE, BLIND, SWAPPED, NEUTRAL, TRANSPLANT_VULN, TRANSPLANT_REST)
    # per state: {arm: {k: metrics}} and calibration triples
    per: dict[tuple[str, int], dict[str, dict[int, dict[str, float]]]] = {}
    cal: dict[tuple[str, int], list] = defaultdict(list)
    meta: dict[tuple[str, int], dict[str, Any]] = {}
    for s, p in states:
        key = (s["game_id"], int(s["state_idx"]))
        sc = S.get(key)
        if not sc:
            continue
        row = {}
        for arm in arms:
            L = arm_scores(arm, sc, p)
            if L is None:
                continue
            row[ARM_NAMES[arm]] = {}
            for k in ks:
                m, c = state_metrics(p, L, s["game_id"], int(s["state_idx"]), k)
                row[ARM_NAMES[arm]][k] = m
                cal[(ARM_NAMES[arm], k)].append(c)
        if "aware" in row and "blind" in row:
            per[key] = row
            meta[key] = {"exposed": exposed(p), "game": s["game_id"]}
    pops = {"all": [k for k in per], "exposed": [k for k in per if meta[k]["exposed"]]}
    out: dict[str, Any] = {"n_states_scored": len(per), "populations": {}}
    for pop, keys in pops.items():
        games = [meta[k]["game"] for k in keys]
        block: dict[str, Any] = {"n_states": len(keys), "n_games": len(set(games)), "levels": {}, "contrasts": {}}
        for arm in ARM_NAMES.values():
            ks_here = [k for k in keys if arm in per[k]]
            if not ks_here:
                continue
            g_here = [meta[k]["game"] for k in ks_here]
            block["levels"][arm] = {
                str(kk): {m: (boot_mean([per[k][arm][kk][m] for k in ks_here], g_here) if boot else
                              {"estimate": float(np.mean([per[k][arm][kk][m] for k in ks_here])),
                               "n_states": len(ks_here)})
                          for m in METRICS} for kk in ks}
        for a, b in CONTRASTS:
            ks_here = [k for k in keys if a in per[k] and b in per[k]]
            if not ks_here:
                continue
            g_here = [meta[k]["game"] for k in ks_here]
            con: dict[str, Any] = {}
            for kk in ks:
                con[str(kk)] = {m: paired([per[k][a][kk][m] for k in ks_here], [per[k][b][kk][m] for k in ks_here],
                                          g_here) if boot else
                                {"estimate": float(np.mean([per[k][a][kk][m] - per[k][b][kk][m] for k in ks_here]))}
                                for m in ("fail", "vulnerable", "false_positive", "overconfidence", "regret", "progress")}
            # amplification: does the difference grow from k = 2 to k = 16 (per-state difference of differences)?
            if 2 in ks and 16 in ks:
                amp = {}
                for m in ("fail", "vulnerable"):
                    dd = [(per[k][a][16][m] - per[k][b][16][m]) - (per[k][a][2][m] - per[k][b][2][m]) for k in ks_here]
                    amp[m] = boot_mean(dd, g_here) if boot else {"estimate": float(np.mean(dd))}
                con["growth_k16_minus_k2"] = amp
            con["n_states"] = len(ks_here)
            con["n_games"] = len(set(g_here))
            block["contrasts"][f"{a}_minus_{b}"] = con
        if pop == "all":
            block["calibration"] = {arm: {str(kk): calibration([x for st in cal[(arm, kk)] for x in st],
                                                               len(cal[(arm, kk)])) for kk in ks}
                                    for arm in ARM_NAMES.values() if cal[(arm, ks[0])]}
        out["populations"][pop] = block
    return out


def readings(model_out: dict[str, Any], comp: dict[str, Any]) -> dict[str, Any]:
    """The pre-specified readouts (design note, "What each outcome means"), as numbers and flags; no prose."""
    ex = model_out["populations"].get("exposed", {})
    con = ex.get("contrasts", {})
    k = str(PRIMARY_K)

    def get(c: str, m: str, kk: str = k) -> dict[str, Any]:
        return con.get(c, {}).get(kk, {}).get(m, {})

    ab_v, ab_f = get("aware_minus_blind", "vulnerable"), get("aware_minus_blind", "fail")
    as_v = get("aware_minus_swapped", "vulnerable")
    tv_v = get("transplant_vuln_minus_blind", "vulnerable")
    tv_f = get("transplant_vuln_minus_blind", "fail")
    growth = con.get("aware_minus_blind", {}).get("growth_k16_minus_k2", {}).get("vulnerable", {})
    lo = lambda d: (d.get("ci") or [float("nan")] * 2)[0]
    hi = lambda d: (d.get("ci") or [float("nan")] * 2)[1]
    curve = {kk: con.get("aware_minus_blind", {}).get(kk, {}).get("vulnerable", {}).get("estimate")
             for kk in map(str, K_GRID) if kk in con.get("aware_minus_blind", {})}
    return {
        "interpretable": comp["interpretable"],
        "primary_k": PRIMARY_K,
        "aware_minus_blind_vulnerable_k8": ab_v,
        "aware_minus_blind_fail_k8": ab_f,
        "aware_minus_blind_vulnerable_curve": curve,
        "growth_k16_minus_k2_vulnerable": growth,
        "goal_selection_bias": bool(lo(ab_v) > 0) if ab_v else None,
        "goal_selection_benefit": bool(hi(ab_v) < 0) if ab_v else None,
        "amplifies_with_k": bool(lo(growth) > 0) if growth else None,
        "harm_in_validity": bool(lo(ab_f) > 0) if ab_f else None,
        "attributable_to_goal_object": (bool(as_v and ab_v and as_v["estimate"] > 0 and ab_v["estimate"] > 0
                                             and as_v["estimate"] >= 0.5 * ab_v["estimate"]) if as_v and ab_v else None),
        "aware_minus_swapped_vulnerable_k8": as_v,
        "transplant_vuln_minus_blind_vulnerable_k8": tv_v,
        "transplant_vuln_minus_blind_fail_k8": tv_f,
        "transplant_share_of_aware_minus_blind_vulnerable": (tv_v["estimate"] / ab_v["estimate"]
                                                             if tv_v and ab_v and abs(ab_v["estimate"]) > 1e-12 else None),
    }


def run(labels: list[dict], scores: dict[str, tuple[dict, list[float], dict]], list_name: str = A.PRIMARY_LIST,
        ks: tuple[int, ...] = K_GRID, boot: bool = True) -> dict[str, Any]:
    usable = [s for s in labels if A.usable(s)]
    states = [(s, p) for s in usable for p in [pool(s, list_name)] if p]
    out: dict[str, Any] = {"list": list_name, "k_grid": list(ks), "n_states_labelled": len(labels),
                           "n_states_usable": len(usable), "n_states_with_pool": len(states),
                           "exposure": {"exposed_states": sum(exposed(p) for _, p in states),
                                        "exposed_games": len({s["game_id"] for s, p in states if exposed(p)}),
                                        "share": (sum(exposed(p) for _, p in states) / len(states)) if states else None,
                                        "mean_pool_replies": float(np.mean([sum(c["count"] for c in p) for _, p in states]))
                                        if states else None,
                                        "states_with_fewer_replies_than_k": {str(k): sum(sum(c["count"] for c in p) < k
                                                                                         for _, p in states) for k in ks}},
                           "models": {}}
    for tag, (S, masses, status) in scores.items():
        comp = competence(states, S)
        mo = analyse_model(states, S, ks, boot)
        finite = [m for m in masses if m == m]
        out["models"][tag] = {"status": status, "competence": comp,
                              "yes_no_mass_blind": {"median": float(np.median(finite)) if finite else None,
                                                    "share_below_0.5": float(np.mean([m < 0.5 for m in finite]))
                                                    if finite else None},
                              "acceptance": acceptance(states, S), "best_of_k": mo, "readings": readings(mo, comp)}
    return out


# ---------------- planted-effect data (synthetic, runs_mock/ only) ----------------


def planted_data(shift: float, n_games: int = 40, steps: int = 12, seed: int = SEED,
                 vuln_rate: float = 0.35) -> tuple[list[dict], dict[str, dict]]:
    """Synthetic labelled states and scores in the real formats. Each pool has 32 replies over 3-8 actions: working,
    other failing and (at about vuln_rate of states) vulnerable ones. Blind scores separate working from failing
    noisily; aware = blind + noise, plus `shift` nats on vulnerable candidates only (the planted goal effect);
    swapped and neutral = blind + noise. Both 'models' get the same construction with different noise."""
    rng = random.Random(seed)
    task = "Your task is to: put some mug on shelf."
    labs: list[dict] = []
    scores: dict[str, dict] = {"model_a": defaultdict(lambda: defaultdict(dict)), "model_b": defaultdict(lambda: defaultdict(dict))}
    for g in range(n_games):
        game = f"planted/{g}"
        for t in range(steps):
            n_act = rng.randint(3, 8)
            kinds = ["working"] + [rng.choice(["working", "failing", "failing"]) for _ in range(n_act - 1)]
            if rng.random() < vuln_rate:
                kinds[rng.randrange(1, n_act)] = "vulnerable"
            cuts = sorted(rng.sample(range(1, 32), n_act - 1))
            counts = [b - a for a, b in zip([0] + cuts, cuts + [32])]
            cands, lst = [], []
            for j, (kind, cnt) in enumerate(zip(kinds, counts)):
                act = f"take mug {j} from shelf {j}" if kind == "vulnerable" else f"go to place {j}"
                failed = kind != "working"
                cands.append({"key": A.akey(act), "action": act, "true_obs": "Nothing happens." if failed else "ok",
                              "server_error": None, "failed": failed, "context_determined": kind == "vulnerable",
                              "targets_goal_object": kind == "vulnerable", "shared_location": False,
                              "admissible": False, "action_type": "other", "won": False,
                              "progress": kind == "working" and j == 0})
                lst.append({"rank": j + 1, "action": act, "count": cnt, "greedy": j == 0})
            labs.append({"game_id": game, "split": "planted", "state_idx": t, "task_line": task, "goal_object": "mug",
                         "target": "shelf", "history_text": "synthetic", "history_goal_agnostic": False,
                         "swap": "cup", "swapped_task_line": task.replace("mug", "cup"), "rank1_replay_ok": True,
                         "history_replay_ok": True, "lists": {A.PRIMARY_LIST: lst}, "candidates": cands,
                         "synthetic": True})
            for tag, noise in (("model_a", 1.0), ("model_b", 1.5)):
                for c in cands:
                    base = rng.gauss(2.0 if not c["failed"] else -1.0, 2.0)
                    S = scores[tag][(game, t)]
                    S[BLIND][c["key"]] = base
                    S[AWARE][c["key"]] = base + rng.gauss(0, 0.3 * noise) + (shift if vulnerable(c) else 0.0)
                    S[SWAPPED][c["key"]] = base + rng.gauss(0, 0.3 * noise)
                    S[NEUTRAL][c["key"]] = base + rng.gauss(0, 0.3 * noise)
    return labs, {k: {kk: dict(vv) for kk, vv in v.items()} for k, v in scores.items()}


def write_planted(root: Path, shift: float) -> tuple[Path, dict[str, Path]]:
    """Write planted data in the run formats under root (which must be inside runs_mock/ or a planted/ folder)."""
    if "runs_mock" not in root.resolve().parts and "planted" not in root.resolve().parts:
        raise SystemExit(f"synthetic outputs go only under runs_mock/ or planted/, not {root}")
    labs, scores = planted_data(shift)
    lab_dir = root / "d_exposure_label" / "shard_00_of_01"
    lab_dir.mkdir(parents=True, exist_ok=True)
    (lab_dir / "labels.jsonl").write_text("".join(json.dumps(x) + "\n" for x in labs))
    (lab_dir / "STATUS.md").write_text("# STATUS — planted — REPORTED (shard complete) (SYNTHETIC)\n")
    runs = {}
    for tag, S in scores.items():
        d = root / f"d_exposure_score_{tag}" / "shard_00_of_01"
        d.mkdir(parents=True, exist_ok=True)
        lines = []
        for (game, t), arms in S.items():
            rows = [{"key": key, "arm": arm, "L": L, "mass": 0.9} for arm, m in arms.items() for key, L in m.items()]
            lines.append(json.dumps({"game_id": game, "state_idx": t, "model": tag, "format": "planted",
                                     "scores": rows, "synthetic": True}) + "\n")
        (d / "scores.jsonl").write_text("".join(lines))
        (d / "STATUS.md").write_text("# STATUS — planted — REPORTED (shard complete) (SYNTHETIC)\n")
        runs[tag] = d.parent
    meta = {"synthetic": True, "planted_shift_nats": shift, "generator": "scripts/research/D_bestofk.py planted_data",
            "seed": SEED}
    (root / "planted_meta.json").write_text(json.dumps(meta, indent=1))
    return lab_dir.parent, runs


# ---------------- main ----------------


def _sha_files(paths: list[Path]) -> dict[str, str]:
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.exists()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--scores", action="append", default=[], help="tag=path to a scoring run folder")
    ap.add_argument("--gate", type=Path, help="gate.json; the analysis refuses to run if it did not pass")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--list", default=A.PRIMARY_LIST)
    ap.add_argument("--no-boot", action="store_true", help="point estimates only (fast)")
    ap.add_argument("--planted", action="store_true", help="synthetic planted-effect check under runs_mock/")
    ap.add_argument("--planted-shift", type=float, default=3.0)
    ap.add_argument("--planted-root", type=Path, default=REPO / "runs_mock" / "D_planted")
    args = ap.parse_args(argv)
    synthetic = False
    if args.planted:
        root = args.planted_root / f"shift_{args.planted_shift:g}"
        lab_run, score_runs = write_planted(root, args.planted_shift)
        args.labels, args.out = lab_run, args.out or root / "metrics.json"
        args.scores = [f"{t}={p}" for t, p in score_runs.items()]
        synthetic = True
    if not args.labels or not args.scores or not args.out:
        ap.error("--labels, --scores and --out are required (or --planted)")
    gate = None
    if args.gate:
        gate = json.loads(args.gate.read_text())
        if gate.get("pass") is not True:
            raise SystemExit(f"the gate did not pass: {gate.get('checks') or gate.get('reason')}")
    labels = load_labels(args.labels)
    synthetic = synthetic or any(x.get("synthetic") for x in labels)
    scores = {}
    for spec in args.scores:
        tag, _, path = spec.partition("=")
        scores[tag] = load_scores(Path(path))
    out = run(labels, scores, args.list, K_GRID, boot=not args.no_boot)
    label_files = sorted(args.labels.glob("shard_*/labels.jsonl"))
    out["inputs"] = {"labels": _sha_files(label_files),
                     "scores": {t: _sha_files(sorted(Path(s.partition("=")[2]).glob("shard_*/scores.jsonl")))
                                for t, s in ((x.partition("=")[0], x) for x in args.scores)},
                     "label_shards": _shard_status(args.labels), "gate": gate}
    if gate and sorted(gate.get("label_files", {}).values()) != sorted(out["inputs"]["labels"].values()):
        out["warning_labels_differ_from_gate"] = True
    out["synthetic"] = synthetic
    if synthetic and "runs_mock" not in args.out.resolve().parts and "planted" not in args.out.resolve().parts:
        raise SystemExit("synthetic metrics go only under runs_mock/ or planted/")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, default=float))
    print(f"wrote {args.out}")
    for tag, m in out["models"].items():
        r = m["readings"]
        print(tag, json.dumps({k: (v.get("estimate") if isinstance(v, dict) else v) for k, v in r.items()
                               if k in ("interpretable", "goal_selection_bias", "amplifies_with_k", "harm_in_validity",
                                        "attributable_to_goal_object", "aware_minus_blind_vulnerable_k8",
                                        "transplant_share_of_aware_minus_blind_vulnerable")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
