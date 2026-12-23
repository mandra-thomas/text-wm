"""CLX pilot analysis (CPU, goal-blind; CLX_PILOT_SPEC.md section 8). Reads the run folders, writes one JSON.

  python -m wf.research.clx.pilot_analysis --runs DIR [DIR ...] --sizing clx_v4_sizing.json --out metrics.json

Per proposer: parse failures; list lengths and single-candidate share; success per rung for both arms; headroom
H = interactions(no verifier) - interactions(list-oracle) with SD and intra-goal correlation per plan stratum;
regret of every candidate (exact integer-program cost-to-go); consequential pivotal decisions per episode under
seeded simulated acceptance at the stand-in operating points; projection to the plan 5-14 window by linear
interpolation in plan length between the two strata (an interpolation across a gap the pilot never samples);
P_G1 and P_G2 (exposure part) by parametric simulation of the development design; the updated joint probability.
Unsuccessful episodes count the rung budget as their interactions (censoring at the rung).

Pre-analysis fixes (deviation "CLX pilot D2", before any analysis output existed): bootstrap draws relabel each
drawn goal as its own cluster (a goal drawn twice was merged into one group, biasing the ICC); the share of episodes
with at least one consequential decision is the share within each acceptance draw (it was the share of episodes
whose expected count was >= 1); the G2 projection and the joint probability are reported at both G2 floors and,
for the lower value, with each proposer's own G2 projection; the cost-to-go cache can be filled in parallel.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import math
import random
import statistics as S
from collections import defaultdict
from pathlib import Path

from wf.research.clx import ctg, pilot

STANDINS = {"qwen3.5-9b_dspa": (0.91, 0.12), "gemma_dspa": (0.97, 0.10)}
G1_FLOOR, G1_LB, SUCC_NV, SUCC_LO = 2.123069129138571, 1.0, 0.60, 0.85   # clx_v4_sizing.json G1_floor at 68 dev goals
G2_FLOORS = (1.797966234696851, 2.747921712436427)                         # M3_flag_and_G2_floor (two SD sources)
G2_SHARE = 0.60
DEV_GOALS, DEV_EPISODES = 68, 240
DEV_PLAN_DIST = {5: 87, 6: 47, 7: 32, 8: 35, 9: 20, 10: 17, 11: 9, 12: 4, 13: 2}   # CLX_v4_pool.json survivors (approx)
N_SIM, N_BOOT, SEED = 200, 400, 20261223
N_DRAWS = 20   # seeded acceptance draws per no-verifier episode


def rung_budget(plan: int, b: float) -> int:
    return int(b * plan + 6)


def interactions(rec: dict, b: float) -> tuple[int, bool]:
    B = rung_budget(rec["plan"], b)
    ok = rec["status"] == "success" and rec["n_steps"] <= B
    return (rec["n_steps"] if ok else B), ok


class Costs:
    def __init__(self):
        self.c = {}

    def __call__(self, goal: str, inv: dict) -> int | None:
        k = (goal, tuple(sorted((i, n) for i, n in inv.items() if n > 0)))
        if k not in self.c:
            self.c[k] = ctg.ilp_cost_to_go(goal, dict(k[1]))
        return self.c[k]

    def prefill(self, items: list, workers: int) -> None:
        """Solve the integer program for many (goal, inventory) pairs in parallel (same values as serial)."""
        keys = sorted({(g, tuple(sorted((i, n) for i, n in inv.items() if n > 0))) for g, inv in items} - set(self.c))
        if workers <= 1 or len(keys) < 50:
            for g, kv in keys:
                self(g, dict(kv))
            return
        with mp.get_context("spawn").Pool(workers) as pool:
            for k, v in zip(keys, pool.map(_solve, keys, chunksize=16)):
                self.c[k] = v


def _solve(key):
    return ctg.ilp_cost_to_go(key[0], dict(key[1]))


def regrets(goal: str, st: dict, cost: Costs) -> dict:
    c0 = cost(goal, st["inv"])
    out = {}
    for a, lab in st["labels"].items():
        if not lab["feasible"]:
            out[a] = 1
        elif lab["terminal"]:
            out[a] = 1 - c0 if c0 is not None else None
        else:
            ca = cost(goal, lab["inv_after"])
            out[a] = None if (ca is None or c0 is None) else 1 + ca - c0
    return out


def pivots(lst: list[str], st: dict, r: dict, t: float, f: float, rng: random.Random) -> int:
    """1 if the state has at least one consequential pivotal candidate in this acceptance draw (v4 definition)."""
    if not lst:
        return 0
    acc = [rng.random() < (t if st["labels"][a]["feasible"] else f) for a in lst]

    def ex(ac):
        return next((a for a, x in zip(lst, ac) if x), lst[0])
    e0 = ex(acc)
    for i in range(len(lst)):
        flip = list(acc); flip[i] = not flip[i]
        if r.get(ex(flip)) != r.get(e0):
            return 1
    return 0


def icc(groups: dict) -> float:
    """One-way ANOVA intra-class correlation (truncated at 0)."""
    gs = [v for v in groups.values() if len(v) >= 2]
    if len(gs) < 2:
        return float("nan")
    k = len(gs); n = sum(len(v) for v in gs); grand = sum(map(sum, gs)) / n
    msb = sum(len(v) * (S.mean(v) - grand) ** 2 for v in gs) / (k - 1)
    msw = sum(sum((x - S.mean(v)) ** 2 for x in v) for v in gs) / (n - k)
    n0 = (n - sum(len(v) ** 2 for v in gs) / n) / (k - 1)
    return max(0.0, (msb - msw) / (msb + (n0 - 1) * msw)) if (msb + (n0 - 1) * msw) > 0 else 0.0


def load(run: Path) -> tuple[list, dict]:
    eps = [json.loads(p.read_text()) for p in sorted((run / "episodes").glob("*.json"))]
    states = {}
    for p in (run / "states").glob("*.jsonl"):
        for ln in p.read_text().splitlines():
            if ln.strip():
                s = json.loads(ln); states[(p.stem, s["hkey"])] = s
    return eps, states


def stratum_stats(pairs: list[dict], b: float) -> dict:
    by_goal = defaultdict(list)
    d, ilo, snv, slo = [], [], [], []
    for pr in pairs:
        inv, okn = interactions(pr["nv"], b); ilo_, okl = interactions(pr["lo"], b)
        by_goal[pr["goal"]].append(inv - ilo_)
        d.append(inv - ilo_); ilo.append(ilo_); snv.append(okn); slo.append(okl)
    return {"n": len(d), "goals": len(by_goal), "plan_mean": S.mean(p["plan"] for p in pairs),
            "H": S.mean(d), "sd": S.stdev(d) if len(d) > 1 else float("nan"), "icc": icc(by_goal),
            "I_lo": S.mean(ilo), "succ_nv": S.mean(snv), "succ_lo": S.mean(slo)}


def interp(x4: float, xl: float, p4: float, pl: float, p: float) -> float:
    return x4 + (xl - x4) * (p - p4) / (pl - p4)


def project(st4: dict, stl: dict) -> dict:
    """Pool-mean projection over DEV_PLAN_DIST: H via headroom per oracle action; SD via SD per oracle action."""
    w = sum(DEV_PLAN_DIST.values())
    out = defaultdict(float)
    for p, n in DEV_PLAN_DIST.items():
        r_lo = interp(st4["I_lo"] / st4["plan_mean"], stl["I_lo"] / stl["plan_mean"], st4["plan_mean"], stl["plan_mean"], p)
        I_lo = r_lo * p
        h = interp(st4["H"] / st4["I_lo"], stl["H"] / stl["I_lo"], st4["plan_mean"], stl["plan_mean"], p)
        sd = interp(st4["sd"] / st4["I_lo"], stl["sd"] / stl["I_lo"], st4["plan_mean"], stl["plan_mean"], p)
        for k, v in (("H", h * I_lo), ("sd2", (sd * I_lo) ** 2),
                     ("succ_nv", interp(st4["succ_nv"], stl["succ_nv"], st4["plan_mean"], stl["plan_mean"], p)),
                     ("succ_lo", interp(st4["succ_lo"], stl["succ_lo"], st4["plan_mean"], stl["plan_mean"], p))):
            out[k] += n / w * v
    icc_ = S.mean([x for x in (st4["icc"], stl["icc"]) if not math.isnan(x)] or [0.3])
    return {"H": out["H"], "sd": math.sqrt(out["sd2"]), "icc": icc_,
            "succ_nv": min(1, max(0, out["succ_nv"])), "succ_lo": min(1, max(0, out["succ_lo"]))}


def sim_g1(proj: dict, rng: random.Random) -> float:
    """Share of simulated development runs (68 goals, 240 episodes) that pass G1 at this rung."""
    sizes = [DEV_EPISODES // DEV_GOALS + (1 if i < DEV_EPISODES % DEV_GOALS else 0) for i in range(DEV_GOALS)]
    sb, sw = math.sqrt(proj["icc"]) * proj["sd"], math.sqrt(1 - proj["icc"]) * proj["sd"]
    ok = 0
    for _ in range(N_SIM):
        gm = [proj["H"] + rng.gauss(0, sb) for _ in sizes]
        means = [S.mean([m + rng.gauss(0, sw) for _ in range(n)]) for m, n in zip(gm, sizes)]
        h = sum(m * n for m, n in zip(means, sizes)) / DEV_EPISODES
        se = S.stdev(means) / math.sqrt(DEV_GOALS)
        snv = sum(rng.random() < proj["succ_nv"] for _ in range(DEV_EPISODES)) / DEV_EPISODES
        slo = sum(rng.random() < proj["succ_lo"] for _ in range(DEV_EPISODES)) / DEV_EPISODES
        ok += h >= G1_FLOOR and h - 1.96 * se > G1_LB and snv >= SUCC_NV and slo >= SUCC_LO
    return ok / N_SIM


def analyse_model(run: Path, workers: int = 1) -> dict:
    eps, states = load(run)
    cost = Costs()
    items = []
    for (stem, _h), s in states.items():
        g = "minecraft:" + stem.rsplit("__", 1)[0]
        items.append((g, s["inv"]))
        items += [(g, lab["inv_after"]) for lab in s["labels"].values() if lab["feasible"] and not lab["terminal"]]
    cost.prefill(items, workers)
    rng = random.Random(SEED)
    pairs = defaultdict(dict)
    for e in eps:
        pairs[(e["goal"], e["k"])]["nv" if e["arm"] == "no_verifier" else "lo"] = e
    prs = [{"goal": g, "k": k, "plan": v["nv"]["plan"], "stratum": v["nv"]["stratum"], **v}
           for (g, k), v in pairs.items() if "nv" in v and "lo" in v]
    samples = [x for s in states.values() for x in s["parsed"]]
    l8 = [len(s["list8"]) for s in states.values()]
    res = {"n_pairs": len(prs), "n_states": len(states), "unparsed_share": sum(x is None for x in samples) / max(1, len(samples)),
           "list8_len_hist": {str(k): l8.count(k) for k in sorted(set(l8))},
           "single_candidate_share_8": sum(x == 1 for x in l8) / max(1, len(l8)),
           "single_candidate_share_12": sum(len(s["list12"]) == 1 for s in states.values()) / max(1, len(states)),
           "status": {a: {st: sum(1 for p in prs if p[a]["status"] == st) for st in ("success", "budget", "empty_list")}
                      for a in ("nv", "lo")},
           "s_per_new_state": S.mean([s["wall_s"] for s in states.values()]) if states else None}
    for (stem, _h), s in states.items():  # regret of every candidate in every logged state
        s["regret"] = regrets("minecraft:" + stem.rsplit("__", 1)[0], s, cost)
    # exposure on the no-verifier trajectory states
    expo = {}
    for name, (t, f) in STANDINS.items():
        for lab, key, cap in (("8s_cap5", "list8", 5), ("8s_cap8", "list8", 8), ("12s_cap5", "list12", 5), ("12s_cap8", "list12", 8)):
            per_ep, per_ep_share, per_ep_old = defaultdict(list), defaultdict(list), defaultdict(list)
            for p in prs:
                stem = f"{p['goal'].split(':')[1]}__{p['k']}"
                ss = [states[(stem, step["hkey"])] for step in p["nv"]["steps"]]
                for s in ss:
                    if "regret" not in s:
                        s["regret"] = regrets(p["goal"], s, cost)
                draws = [sum(pivots(s[key][:cap], s, s["regret"], t, f, rng) for s in ss) for _ in range(N_DRAWS)]
                per_ep[p["stratum"]].append(S.mean(draws))
                per_ep_share[p["stratum"]].append(S.mean(d >= 1 for d in draws))
                per_ep_old[p["stratum"]].append(S.mean(draws) >= 1)
            expo[f"{name}_{lab}"] = {st: {"mean": S.mean(v), "share_ge1": S.mean(per_ep_share[st]),
                                          "share_meancount_ge1": S.mean(per_ep_old[st]), "n": len(v)}
                                     for st, v in per_ep.items()}
    res["consequential_pivots_per_episode"] = expo
    rr = [r for s in states.values() for r in s.get("regret", {}).values()]
    res["regret_hist"] = {str(k): rr.count(k) for k in sorted(set(x for x in rr if x is not None))}
    res["regret_none"] = sum(r is None for r in rr)
    # per-rung strata, projection, P_G1 with goal-cluster bootstrap of the pilot
    by = {st: [p for p in prs if p["stratum"] == st] for st in ("plan4", "long")}
    res["rungs"] = {}
    for b in pilot.RUNGS:
        if not (by["plan4"] and by["long"]):
            break
        st4, stl = stratum_stats(by["plan4"], b), stratum_stats(by["long"], b)
        res["rungs"][str(b)] = {"plan4": st4, "long": stl, "projection": project(st4, stl)}
    if res["rungs"]:
        goals = {st: sorted({p["goal"] for p in v}) for st, v in by.items()}
        pg1, pg2 = [], {f: [] for f in G2_FLOORS}
        for _ in range(N_BOOT):
            bs = {st: [{**p, "goal": f"{g}#{j}"} for j, g in enumerate(rng.choices(goals[st], k=len(goals[st])))
                       for p in by[st] if p["goal"] == g] for st in by}
            passed = 0.0
            for b in pilot.RUNGS:  # the rung is the smallest with simulated no-verifier success >= 0.60
                try:
                    pj = project(stratum_stats(bs["plan4"], b), stratum_stats(bs["long"], b))
                except (ZeroDivisionError, S.StatisticsError):
                    continue
                if pj["succ_nv"] >= SUCC_NV or b == pilot.RUNGS[-1]:
                    passed = sim_g1(pj, rng) if pj["sd"] > 0 else float(pj["H"] >= G1_FLOOR)
                    break
            pg1.append(passed)
        res["P_G1"] = S.mean(pg1)
        res["P_G1_boot_sd"] = S.stdev(pg1) if len(pg1) > 1 else float("nan")
        res["rung_selected_point"] = next((b for b in pilot.RUNGS if res["rungs"][str(b)]["projection"]["succ_nv"] >= SUCC_NV),
                                          pilot.RUNGS[-1])
        pl = res["rungs"]["3.0"]["long"]["plan_mean"]
        w = sum(DEV_PLAN_DIST.values())

        def proj_expo(e, fld):
            return sum(interp(e["plan4"][fld], e["long"][fld], 4, pl, p) * n for p, n in DEV_PLAN_DIST.items()) / w
        res["exposure_projection_all"] = {lab: {"exposure_mean": proj_expo(e, "mean"), "share_ge1": proj_expo(e, "share_ge1")}
                                          for lab, e in expo.items() if "plan4" in e and "long" in e}
        if "qwen3.5-9b_dspa_8s_cap5" in res["exposure_projection_all"]:
            g = res["exposure_projection_all"]["qwen3.5-9b_dspa_8s_cap5"]
            m, sh = g["exposure_mean"], g["share_ge1"]
            res["G2_projection"] = {"exposure_mean": m, "share_ge1": sh,
                                    "P_G2_exposure": {str(round(f, 3)): float(m >= f and sh >= G2_SHARE) for f in G2_FLOORS},
                                    "note": "point projection; the bootstrap is over P_G1 only"}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--sizing", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    out = {"models": {Path(r).name: analyse_model(Path(r), a.workers) for r in a.runs}}
    J = json.loads(Path(a.sizing).read_text())["joint_probability"]
    upd = {}
    ms = out["models"]
    for fl in G2_FLOORS:
        fk = str(round(fl, 3))
        g2 = {k: m.get("G2_projection", {}).get("P_G2_exposure", {}).get(fk, 0.0) for k, m in ms.items()}
        pg1 = {k: m.get("P_G1", 0.0) for k, m in ms.items()}
        best = max(ms, key=lambda k: (pg1[k] * g2[k], pg1[k])) if ms else None
        for lab in ("low", "central", "high"):
            j = J[lab]
            any_ver = j["P_any_confirmatory_contrast"] / (j["P_G1"] * j["P_G2_and_AUROC"] * j["P_G3conf"])
            # lower: the best single proposer with its own G2 projection; upper: independence over proposers
            # (1 - prod(1 - P_G1,k * P_G2,k)); spec_literal: pooled P_G1 times the best G2 (the pre-fix reading).
            ways = {"best_single_lower": (pg1[best] * g2[best]) if best else 0.0,
                    "pool_independent_upper": 1 - math.prod(1 - pg1[k] * g2[k] for k in ms),
                    "spec_literal_pooledG1_x_maxG2": (1 - math.prod(1 - x for x in pg1.values())) * max(g2.values() or [0.0])}
            for name, pg12 in ways.items():
                pg12a = pg12 * j["P_G2_and_AUROC"]  # the v4 judgement value now read as the AUROC part alone
                upd[f"floor{fk}_{lab}_{name}"] = {"P_G1xG2exp": pg12, "best_single": best, "P_G1_G2_AUROC": pg12a,
                                                  "P_any_confirmatory_contrast": pg12a * any_ver * j["P_G3conf"],
                                                  "P_primary_transfer": pg12a * j["P_qwen_G3"] * j["P_G3conf"]}
    out["joint_probability_updated"] = upd
    out["prior_joint_probability"] = J
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: {kk: v.get(kk) for kk in ("n_pairs", "unparsed_share", "P_G1")} for k, v in out["models"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
