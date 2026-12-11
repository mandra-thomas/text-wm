"""Power and precision for B2 from B's seed-level values (notes/research/B2_design.md, section 9). CPU only.

    python scripts/research/B2_power.py B_ANALYSIS_DIR OUT.json [--sims 4000]

B_ANALYSIS_DIR holds B's B_postprocess.json and B_metrics.json (text-wm-runs-archive/research_2026-12/B/analysis/).
Reads only B's per-seed values of the quantities B2 tests; B2's own data do not exist when this runs.

Planning SD per test. B has 3 seeds per generator. The per-generator SDs of the seed-paired contrast are pooled
by root mean square. The generator-averaged contrast that B2 tests has SD sigma * sqrt((1 + rho) / 2), where rho is
the correlation between the two generators' contrasts within a seed index; rho cannot be estimated from 3 seeds, so
the plan takes rho = 1 (no variance reduction from averaging, the conservative end). Under rho = 1 the two generators
carry the same information, so the 80% upper confidence bound on the SD uses 2 degrees of freedom (chi-square). Both are
reported; the design is judged on both.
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
N = len(B2A.STAGE1_SEEDS) + len(B2A.STAGE2_SEEDS)        # 12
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
        df = 2          # rho = 1: the generators are not independent evidence about the SD
    else:
        pooled = float(np.std(v["values"], ddof=1))
        df = 2
    up80 = pooled * math.sqrt(df / stats.chi2.ppf(0.20, df))
    return {"sd_point": pooled, "sd_upper80": up80, "df": df}


def simulate(sds: dict, deltas: dict, margin_legit: float, sims: int, rng) -> dict:
    """Holm on the 7 primary tests with the planned 12 seeds (tests simulated as independent)."""
    ids = [t[0] for t in B2A.PRIMARY]
    kinds = {t[0]: t[2] for t in B2A.PRIMARY}
    rej, equiv, fwer = {i: 0 for i in ids}, {i: 0 for i in ids}, 0
    for _ in range(sims):
        tests = [B2A.paired_test(rng.normal(deltas[i], sds[i], N)) for i in ids]
        adj = B2A.holm([t["p"] for t in tests])
        fwer += any(a <= B2A.ALPHA and deltas[i] == 0 for i, a in zip(ids, adj))
        for i, t, a in zip(ids, tests, adj):
            m = margin_legit if kinds[i] == "legit" else B2A.MARGIN_NATS
            rej[i] += a <= B2A.ALPHA
            equiv[i] += a > B2A.ALPHA and -m <= t["ci90"][0] and t["ci90"][1] <= m
    return {"fwer": fwer / sims, "difference_rate": {i: rej[i] / sims for i in ids},
            "no_difference_rate": {i: equiv[i] / sims for i in ids}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adir"); ap.add_argument("out")
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--margin-legit", type=float, default=None,
                    help="test 7 margin; default one third of the exact legitimate effect on B2's probes, 0.476")
    a = ap.parse_args()
    rng = np.random.default_rng(20261211)
    vals = b_values(Path(a.adir))
    m_legit = a.margin_legit if a.margin_legit is not None else 0.4757520952508436 / 3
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
                    lo, hi = (mid, hi) if B2A.power_diff(N, mid, s, alpha_bonf) < 0.8 else (lo, mid)
                row["mde_n12_bonferroni"] = row.get("mde_n12_bonferroni", {}) | {which: hi}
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
              "mde12", row.get("mde_n12_bonferroni"))
        for which in ("sd_point", "sd_upper80"):
            print("   ", which, {n: {k: round(x, 3) for k, x in d.items()} for n, d in row["power"][which].items()
                                 if n in (6, 12)})
    for k in [k for k in res if k.startswith("sim_")]:
        print(k, json.dumps(res[k]))


if __name__ == "__main__":
    main()
