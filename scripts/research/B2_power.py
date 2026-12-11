"""Power and precision for B2 from B's seed-level values (notes/research/B2_design.md, section 9). CPU only.

    python scripts/research/B2_power.py B_ANALYSIS_DIR OUT.json [--sims 4000]

B_ANALYSIS_DIR holds B's B_postprocess.json and B_metrics.json (text-wm-runs-archive/research_2026-12/B/analysis/).
Reads only B's per-seed values of the quantities B2 tests; B2's own data do not exist when this runs.

Planning SD per test. B has 3 seeds per generator. The per-generator SDs of the seed-paired contrast are pooled
(4 degrees of freedom). The generator-averaged contrast that B2 tests has SD sigma * sqrt((1 + rho) / 2), where rho is
the correlation between the two generators' contrasts within a seed index; rho cannot be estimated from 3 seeds, so
the plan takes rho = 1 (no variance reduction from averaging, the conservative end). The 80% upper confidence bound on
the SD (chi-square, 4 df) is reported beside the point value; the design is judged on both.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

_HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("B2A", _HERE / "B2_analysis.py")
B2A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B2A)

BASE = "OLMo-2-0425-1B"
TYPE_KEY = {"retry": "G_set_retry_p0", "locked": "G_set_locked_p0", "carried": "G_set_carried_p0",
            "elsewhere": "G_set_other_p0"}


def b_values(adir: Path) -> dict:
    post = json.load(open(adir / "B_postprocess.json"))
    met = json.load(open(adir / "B_metrics.json"))
    prs = post["per_run_settled"]
    out = {}
    for tid, label, kind, x, y, typ in B2A.PRIMARY + B2A.SECONDARY:
        if kind == "settled":
            k = TYPE_KEY[typ]
            per_gen = {g: [prs[f"{BASE}|{g}|{x}|seed{s}"]["int|all"][k] - prs[f"{BASE}|{g}|{y}|seed{s}"]["int|all"][k]
                           for s in range(3)] for g in B2A.GENS}
            out[tid] = {"label": label, "per_gen": per_gen,
                        "gen_avg": [0.5 * (a + b) for a, b in zip(per_gen["LR1"], per_gen["LR9"])]}
        else:
            G = lambda g, a, s: met["runs"][f"{BASE}|{g}|{a}|seed{s}"]["int|all"]["G_und"]      # noqa: E731
            d = [(G("LR9", x, s) - G("LR1", x, s)) - (G("LR9", y, s) - G("LR1", y, s)) for s in range(3)]
            out[tid] = {"label": label, "values": d}
    return out


def planning_sd(v: dict) -> dict:
    if "per_gen" in v:
        sds = [float(np.std(v["per_gen"][g], ddof=1)) for g in B2A.GENS]
        pooled = math.sqrt(sum(s * s for s in sds) / 2)
        df = 4
    else:
        pooled = float(np.std(v["values"], ddof=1))
        df = 2
    up80 = pooled * math.sqrt(df / stats.chi2.ppf(0.20, df))
    return {"sd_point": pooled, "sd_upper80": up80, "df": df}


def sd_thresholds(margin_legit: float) -> dict:
    """For each kind, the largest SD at which B2A.n_needed returns n or fewer (n = 3..N_MAX), by bisection. n_needed is
    monotone in the SD, so looking a SD up here gives min(n_needed, N_MAX + 1) without the slow search."""
    out = {}
    alpha = B2A.ALPHA / len(B2A.PRIMARY)
    for kind in ("settled", "legit"):
        th = []
        for n in range(3, B2A.N_MAX + 1):
            lo, hi = 1e-4, 10.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                ok = (B2A.power_diff(n, B2A.SESOI_NATS, mid, alpha) if kind == "settled"
                      else B2A.prob_equiv(n, mid, margin_legit)) >= B2A.POWER_TARGET
                lo, hi = (mid, hi) if ok else (lo, mid)
            th.append((n, lo))
        out[kind] = th
    return out


def lookup_n(th: list, sd: float) -> int:
    for n, t in th:
        if sd <= t:
            return n
    return B2A.N_MAX + 1


def simulate(sds: dict, deltas: dict, margin_legit: float, sims: int, rng) -> dict:
    """The two-stage procedure with Holm on the 7 primary tests: stage 1 = 6 seeds, gate rule (B2A.n_needed on the
    stage-1 SDs of the expansion tests, cap 12), then the final family on all seeds. Returns the family-wise rate of
    'difference' readings among true nulls, per-test 'difference' rates, and the distribution of total seeds."""
    ids = [t[0] for t in B2A.PRIMARY]
    kinds = {t[0]: t[2] for t in B2A.PRIMARY}
    rej = {i: 0 for i in ids}
    equiv = {i: 0 for i in ids}
    fwer = 0
    ntot = []
    n1 = len(B2A.STAGE1_SEEDS)
    th = sd_thresholds(margin_legit)
    for _ in range(sims):
        data = {i: rng.normal(deltas[i], sds[i], B2A.N_MAX) for i in ids}
        needs = []
        for i in B2A.EXPANSION_TESTS:
            sd1 = float(np.std(data[i][:n1], ddof=1))
            needs.append(lookup_n(th[kinds[i]], sd1))
        n = int(min(B2A.N_MAX, max(n1, max(needs))))
        ntot.append(n)
        tests = [B2A.paired_test(data[i][:n]) for i in ids]
        adj = B2A.holm([t["p"] for t in tests])
        any_false = False
        for i, t, a in zip(ids, tests, adj):
            if a <= B2A.ALPHA:
                rej[i] += 1
                if deltas[i] == 0:
                    any_false = True
            m = margin_legit if kinds[i] == "legit" else B2A.MARGIN_NATS
            if -m <= t["ci90"][0] and t["ci90"][1] <= m and a > B2A.ALPHA:
                equiv[i] += 1
        fwer += any_false
    return {"fwer": fwer / sims, "difference_rate": {i: rej[i] / sims for i in ids},
            "no_difference_rate": {i: equiv[i] / sims for i in ids},
            "n_total_distribution": {str(k): int(v) for k, v in zip(*np.unique(ntot, return_counts=True))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adir"); ap.add_argument("out")
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--margin-legit", type=float, default=None,
                    help="test 7 margin; default one third of B's exact legitimate effect 0.479")
    a = ap.parse_args()
    rng = np.random.default_rng(20261211)
    vals = b_values(Path(a.adir))
    m_legit = a.margin_legit if a.margin_legit is not None else 0.479 / 3
    res = {"inputs": str(a.adir), "sesoi_nats": B2A.SESOI_NATS, "margin_settled": B2A.MARGIN_NATS,
           "margin_legit": m_legit, "tests": {}}
    alpha_bonf = B2A.ALPHA / len(B2A.PRIMARY)
    for tid, v in vals.items():
        kind = next(t[2] for t in B2A.PRIMARY + B2A.SECONDARY if t[0] == tid)
        sd = planning_sd(v)
        row = {"label": v["label"], "b_values": v, **sd, "power": {}}
        for which in ("sd_point", "sd_upper80"):
            s = sd[which]
            row["power"][which] = {}
            for n in (3, 6, 8, 10, 12, 14):
                if kind == "settled":
                    row["power"][which][n] = {
                        "power_sesoi_bonferroni": B2A.power_diff(n, B2A.SESOI_NATS, s, alpha_bonf),
                        "power_sesoi_alpha05": B2A.power_diff(n, B2A.SESOI_NATS, s, B2A.ALPHA),
                        "p_no_difference_if_zero": B2A.prob_equiv(n, s, B2A.MARGIN_NATS)}
                else:
                    row["power"][which][n] = {"p_equivalence_if_zero": B2A.prob_equiv(n, s, m_legit),
                                              "power_diff_one_margin_bonf": B2A.power_diff(n, m_legit, s, alpha_bonf)}
            if kind == "settled":
                # smallest effect detectable with power 0.8 at n = 12 under the Bonferroni step
                lo, hi = 0.0, 20.0
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if B2A.power_diff(B2A.N_MAX, mid, s, alpha_bonf) < 0.8 else (lo, mid)
                row["mde_n12_bonferroni"] = row.get("mde_n12_bonferroni", {}) | {which: hi}
            row["n_needed_by_gate_rule"] = row.get("n_needed_by_gate_rule", {}) | {which: B2A.n_needed(kind, s, m_legit)}
        res["tests"][tid] = row
    prim = [t[0] for t in B2A.PRIMARY]
    for which in ("sd_point", "sd_upper80"):
        sds = {i: res["tests"][i][which] for i in prim}
        res[f"sim_null_{which}"] = simulate(sds, {i: 0.0 for i in prim}, m_legit, a.sims, rng)
        alt = {i: (B2A.SESOI_NATS if res["tests"][i]["b_values"].get("gen_avg") is not None else 0.0) for i in prim}
        res[f"sim_sesoi_{which}"] = simulate(sds, alt, m_legit, a.sims, rng)
    json.dump(res, open(a.out, "w"), indent=1, sort_keys=True, default=str)
    for tid, row in res["tests"].items():
        print(tid, row["label"], "sd", round(row["sd_point"], 3), "up80", round(row["sd_upper80"], 3),
              "n_needed", row["n_needed_by_gate_rule"], "mde12", row.get("mde_n12_bonferroni"))
        for which in ("sd_point", "sd_upper80"):
            print("   ", which, {n: {k: round(x, 3) for k, x in d.items()} for n, d in row["power"][which].items()
                                 if n in (6, 12)})
    for k in [k for k in res if k.startswith("sim_")]:
        print(k, json.dumps(res[k]))


if __name__ == "__main__":
    main()
