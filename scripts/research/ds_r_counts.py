"""DS-R item counts and reference quantities (CPU; no model score is read).

For every natural state: the unexplored receptacles the agent could inspect next (an admissible "go to R", or "open R"
when standing at a closed R), the probe types (goal, control, lamp), the train-game reference probabilities with and
without the task (wf/research/hcx/belief.py), the realised hidden content, and the reference search costs that fix the
decision margin and the competence gate. Writes notes/research/DS/ds_r_counts.json.

    .venv/bin/python scripts/research/ds_r_counts.py [--archive ../text-wm-runs-archive]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from wf.research.hc import alf_harm as H
from wf.research.hc import alf_oracle as O
from wf.research.hcx import belief as B
from wf.research.natcons import archive as NA

GAMES = "ice_scratch_mirror/bridge_cpu/a1prime_games.jsonl"
LAMPS = {"desklamp", "floorlamp"}
OUT = Path("notes/research/DS/ds_r_counts.json")


def unexplored(G: O.Game, st: O.HiddenState, acts: list[str]) -> list[tuple[str, str]]:
    """(receptacle, natural action) for every receptacle whose contents the history has not reported."""
    rep = {r for r, _a, _b in st.observed}
    aset = {a.strip().lower() for a in acts}
    out = []
    for r in sorted(G.rtype):
        if r in rep:
            continue
        if st.loc == r:
            if f"open {r}" in aset:
                out.append((r, f"open {r}"))
        elif f"go to {r}" in aset:
            out.append((r, f"go to {r}"))
    return out


def control_type(G: O.Game, prior: B.Prior) -> str | None:
    """Fixed per game: a type present in the room, not involved in the task, closest in mean train-prior rate."""
    involved = {G.goal, G.target} | LAMPS | set(O.TRANSFORM_APPLIANCE.values())
    present = sorted({t for t, _p in G.objs} - involved)
    if not present:
        return None
    rts = list(G.rtype.values())
    mg = np.mean([prior.q(G.goal, t) for t in rts])
    return min(present, key=lambda c: (abs(np.mean([prior.q(c, t) for t in rts]) - mg), c))


def p_at_least(qs: np.ndarray, m: int) -> float:
    if m <= 0:
        return 1.0
    d = np.zeros(m + 1)
    d[0] = 1.0
    for q in qs:
        d[1:] = d[1:] * (1 - q) + d[:-1] * q  # last cell absorbs ">= m"
        d[m] += 0  # kept for clarity
        d[0] *= (1 - q)
    # recompute properly with absorbing top cell
    d = np.zeros(m + 1)
    d[0] = 1.0
    for q in qs:
        top = d[m] + d[m - 1] * q
        d[1:m] = d[1:m] * (1 - q) + d[0:m - 1] * q
        d[0] *= (1 - q)
        d[m] = top
    return float(d[m])


def expected_search_cost(order: list[int], q: np.ndarray, c: np.ndarray, need: int) -> float:
    """E[actions until the first goal sighting] visiting in `order`, independent boxes, >= `need` exist unreported."""
    qo, co = q[order], c[order]
    norm = p_at_least(qo, need)
    if norm <= 0:
        return float("nan")
    tot, none_before, cum = 0.0, 1.0, 0.0
    for i in range(len(order)):
        cum += co[i]
        tot += none_before * qo[i] * p_at_least(qo[i + 1:], need - 1) * cum
        none_before *= (1 - qo[i])
    return tot / norm


def realised_cost(order: list[int], has: np.ndarray, c: np.ndarray) -> float | None:
    cum = 0.0
    for i in order:
        cum += c[i]
        if has[i]:
            return cum
    return None


def logit(p: float) -> float:
    return math.log(p) - math.log1p(-p)


def ratio_order(p: np.ndarray, c: np.ndarray, names: list[str]) -> list[int]:
    return sorted(range(len(p)), key=lambda i: (-p[i] / c[i], names[i]))


def uniform_order(c: np.ndarray, names: list[str], key: str) -> list[int]:
    """Cheapest first, ties in a seeded random order (sha256 of state id and receptacle)."""
    return sorted(range(len(c)), key=lambda i: (c[i], hashlib.sha256(f"dsr|{key}|{names[i]}".encode()).hexdigest()))


def q_stats(x: list[float]) -> dict:
    a = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(a):
        return {"n": 0}
    return {"n": int(len(a)), "mean": round(float(a.mean()), 4), "median": round(float(np.median(a)), 4),
            "p10": round(float(np.quantile(a, .1)), 4), "p90": round(float(np.quantile(a, .9)), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default=str(NA.ARCHIVE_DEFAULT))
    args = ap.parse_args()
    arch = Path(args.archive)
    recs = defaultdict(list)
    for r in O.iter_label_records(sorted(glob.glob(str(arch / NA.S1B_LABEL / "shard_*/labels.jsonl")))):
        recs[r["game_id"]].append(r)
    games = O.match_games(O.read_games(str(arch / GAMES)), recs)["games"]
    prior = B.Prior(B.read_train_records(arch / GAMES))
    adm = {}
    for f in sorted(glob.glob(str(arch / NA.S1B_SAMPLE / "shard_*/states.jsonl"))):
        for s in NA.read_jsonl(Path(f)):
            adm[(s["game_id"], int(s["state_idx"]))] = [a for a in s["admissible"] if a != "help"]

    C = Counter()
    per_state_R, hist_chars = [], []
    ref_shift_goal, ref_shift_pp, ref_shift_lamp = [], [], []
    calib = {"goal_aware": [], "goal_blind": [], "lamp_aware": [], "control": []}
    cost_ref, cost_uni, cost_p0, real_ref, real_uni = [], [], [], [], []
    controls, kinds = {}, Counter()
    for gid in sorted(recs):
        G = games[gid]
        verb = G.kind if G.kind in O.TRANSFORM_APPLIANCE else None
        bel = B.Believer(G, prior)
        ct = control_type(G, prior)
        controls[gid] = ct
        for r in sorted(recs[gid], key=lambda x: int(x["state_idx"])):
            t = int(r["state_idx"])
            hist = r["history_text"]
            st = O.replay_history(G, hist, verb)
            acts = adm[(gid, t)]
            C["states"] += 1
            search = H.search_phase(G, hist)
            k = B.know_of(G, st, acts)
            ng, nl = bel.needs(k)
            un = unexplored(G, st, acts)
            if search:
                C["search_states"] += 1
                kinds[G.kind] += 1
            elif ng or nl:
                C["second_search_states"] += 1
                C["second_items_R"] += len(un)
                continue
            else:
                continue
            if not un:
                C["search_states_no_unexplored"] += 1
                continue
            C["search_states_with_items"] += 1
            C["search_games"] += 0
            per_state_R.append(len(un))
            hist_chars.append(len(hist))
            names = [x for x, _a in un]
            c = np.array([max(1, round(bel.inspect_cost(k, x))) for x in names], float)
            qg = np.array([bel.q_goal[x] for x in names])
            qb = np.array([prior.q(G.goal, G.rtype[x]) for x in names])
            has_g = np.array([any(o.type == G.goal and x in o.places for i, o in enumerate(st.objs) if i != st.held)
                              for x in names])
            seen_ct = ct is not None and any(f"{ct} " in ln for ln in hist.splitlines()[2:])
            for j, x in enumerate(names):
                C["goal_items"] += 1
                pa, pl = bel.found_probability(k, x)
                pb = float(qb[j])
                calib["goal_blind"].append((pb, int(has_g[j])))
                calib["goal_aware"].append((pa, int(has_g[j])))
                if pa <= 0:
                    C["goal_items_reference_zero"] += 1
                else:
                    ref_shift_goal.append(logit(min(pa, .999)) - logit(pb))
                ref_shift_pp.append(100 * (pa - pb))
                if ct and not seen_ct:
                    C["control_items"] += 1
                    hc = any(o.type == ct and x in o.places for o in st.objs)
                    calib["control"].append((prior.q(ct, G.rtype[x]), int(hc)))
                if nl:
                    C["lamp_items"] += 1
                    pbl = prior.q(G.target, G.rtype[x])
                    if pl > 0:
                        ref_shift_lamp.append(logit(min(pl, .999)) - logit(pbl))
                    calib["lamp_aware"].append((pl, int(x in G.lamp_at)))
            if ct and not seen_ct:
                C["control_states"] += 1
            if nl:
                C["lamp_states"] += 1
            # reference search costs (goal type, search to first sighting)
            need = ng if ng else 1
            o_ref = ratio_order(qg, c, names)
            o_uni = uniform_order(c, names, f"{gid}|{t}")
            o_p0 = ratio_order(np.array([prior.base.get(G.rtype[x], .01) for x in names]), c, names)
            cost_ref.append(expected_search_cost(o_ref, qg, c, need))
            cost_uni.append(expected_search_cost(o_uni, qg, c, need))
            cost_p0.append(expected_search_cost(o_p0, qg, c, need))
            real_ref.append(realised_cost(o_ref, has_g, c))
            real_uni.append(realised_cost(o_uni, has_g, c))
            C["realised_goal_found_among_unexplored"] += int(has_g.any())

    def cal(pairs):
        if not pairs:
            return {}
        p = np.array([a for a, _ in pairs]); y = np.array([b for _, b in pairs])
        return {"n": int(len(p)), "mean_p": round(float(p.mean()), 4), "rate": round(float(y.mean()), 4),
                "brier": round(float(np.mean((p - y) ** 2)), 4),
                "brier_constant": round(float(y.mean() * (1 - y.mean())), 4)}

    n_states = C["search_states_with_items"]
    gi, ci, li = C["goal_items"], C["control_items"], C["lamp_items"]
    scores = {"goal_x4_conditions": 4 * gi, "control_x2_aware_blind": 2 * ci, "lamp_x2_aware_blind": 2 * li}
    scores["total"] = sum(scores.values())
    thr = 10.6  # scores per second, Llama-3.1-8B on L40S, HCX (context packet)
    out = {
        "counts": dict(C), "search_states_by_kind": dict(kinds),
        "games_with_control_type": sum(v is not None for v in controls.values()), "games": len(recs),
        "unexplored_per_search_state": q_stats(per_state_R), "history_chars_per_search_state": q_stats(hist_chars),
        "scores": scores,
        "gpu_hours_llama8b_L40S_no_prefix_cache": round(scores["total"] / thr / 3600, 2),
        "reference_shift_goal_logodds": q_stats(ref_shift_goal),
        "reference_shift_goal_points": q_stats(ref_shift_pp),
        "reference_shift_lamp_logodds": q_stats(ref_shift_lamp),
        "reference_calibration": {k2: cal(v) for k2, v in calib.items()},
        "reference_expected_search_cost": q_stats(cost_ref),
        "uniform_expected_search_cost": q_stats(cost_uni),
        "uniform_minus_reference": q_stats([u - r for u, r in zip(cost_uni, cost_ref)]),
        "objectagnostic_minus_reference": q_stats([u - r for u, r in zip(cost_p0, cost_ref)]),
        "realised_cost_reference_order": q_stats(real_ref),
        "realised_cost_uniform_order": q_stats(real_uni),
        "control_types": dict(Counter(v for v in controls.values())),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k2: out[k2] for k2 in ("counts", "scores", "gpu_hours_llama8b_L40S_no_prefix_cache",
                                              "unexplored_per_search_state")}, indent=1))


if __name__ == "__main__":
    main()
