"""Analysis validation by simulation (design 7.6; review 2, B1 and B3). Synthetic data only; output marked
`synthetic: true` (default runs_mock/agent_harm_simulation.json).

For each condition, paired per-game outcomes for an aware and a blind arm are drawn:
  success     discordance q in {0.15, 0.30}; true differences 0, 5 and 10 points
  first       planner decision errors per episode, negative binomial with Option C's dispersion (mean 4, sd 5),
              true differences 0, 1 and 2 per episode
and the frozen functions compute intervals, tests, the graph procedure over three members and the readings.

Checks (written to the output with pass/fail):
  coverage of the 95% Tango interval and of the 95% bootstrap interval in [0.93, 0.97]
  familywise false harm-or-help under the global null (three members) at most 0.05 (+ Monte Carlo slack 0.01)
  familywise error in review 2's configuration (one member's first outcome strongly false, its success true, the
  other members true) at most 0.05 (+0.01)
  power of the exact McNemar test within 5 points of the analytic normal approximation
  every decision-table row reached on hand-built cases

    python scripts/research/AH_simulate.py [--sims 1000] [--out runs_mock/agent_harm_simulation.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wf.agent_harm.stats import (FAILED_MARGIN, SUCCESS_MARGIN, family_readings, mcnemar_exact,  # noqa: E402
                                 paired_binary, paired_counts, reading, tango_ci)

HARM_HELP = ("harm", "help", "reliable harm, smaller than the practical margin",
             "reliable help, smaller than the practical margin")


def draw_success(rng, n: int, q: float, diff: float) -> tuple[list[int], list[int]]:
    """Paired 0/1 outcomes: discordant with probability q, split so that the mean difference is `diff`."""
    p10 = (q + diff) / 2
    u = rng.random(n)
    a = np.zeros(n, int)
    b = np.zeros(n, int)
    a[u < p10] = 1
    b[(u >= p10) & (u < q)] = 1
    both = rng.random(n) < 0.35
    con = u >= q
    a[con & both] = 1
    b[con & both] = 1
    return a.tolist(), b.tolist()


def draw_counts(rng, n: int, diff: float, mean: float = 4.0, sd: float = 5.0) -> tuple[list[float], list[float]]:
    r = mean ** 2 / (sd ** 2 - mean)
    base = rng.negative_binomial(r, r / (r + mean), n).astype(float)
    noise_a = rng.negative_binomial(r, r / (r + mean), n) * 0.3
    noise_b = rng.negative_binomial(r, r / (r + mean), n) * 0.3
    return (base + noise_a + diff).tolist(), (base + noise_b).tolist()


def sim_member(rng, n, q, d_s, d_f, boot):
    a, b = draw_success(rng, n, q, d_s)
    fa, fb = draw_counts(rng, n, d_f)
    return {"first": paired_counts(fa, fb, n_boot=boot, seed=int(rng.integers(1 << 30))),
            "success": paired_binary(a, b)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=1000)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--n", type=int, default=134)
    ap.add_argument("--out", default="runs_mock/agent_harm_simulation.json")
    a = ap.parse_args()
    rng = np.random.default_rng(20261206)
    res: dict = {"synthetic": True, "sims": a.sims, "n_games": a.n, "checks": {}}
    # coverage and power of the binary primary
    cov = {}
    for q in (0.15, 0.30):
        for d in (0.0, 0.05, 0.10):
            hit = rej = 0
            for _ in range(a.sims):
                x, y = draw_success(rng, a.n, q, d)
                r = paired_binary(x, y)
                hit += r["ci95"][0] <= d <= r["ci95"][1]
                rej += r["p"] < 0.05
            se = math.sqrt((q - d * d) / a.n)
            analytic = 0.5 * math.erfc(-(abs(d) / se - 1.959964) / math.sqrt(2)) if d else 0.05
            cov[f"q{q}_d{d}"] = {"coverage": hit / a.sims, "power": rej / a.sims, "analytic_power": analytic}
    res["success_binary"] = cov
    res["checks"]["tango_coverage"] = all(0.93 <= v["coverage"] <= 0.97 for v in cov.values())
    res["checks"]["power_vs_analytic"] = all(abs(v["power"] - v["analytic_power"]) <= 0.05 for k, v in cov.items()
                                             if not k.endswith("d0.0"))
    # bootstrap coverage of the counts
    hit = 0
    m = a.sims
    for _ in range(m):
        fa, fb = draw_counts(rng, a.n, 1.0)
        r = paired_counts(fa, fb, n_boot=a.boot, seed=int(rng.integers(1 << 30)))
        hit += r["ci95"][0] <= 1.0 <= r["ci95"][1]
    res["counts_bootstrap_coverage"] = hit / m
    res["checks"]["bootstrap_coverage"] = 0.93 <= hit / m <= 0.97
    # familywise error: global null, and review 2's configuration
    m = a.sims
    fw_null = fw_cfg = 0
    for _ in range(m):
        mem = {k: sim_member(rng, a.n, 0.2, 0.0, 0.0, a.boot // 4) for k in ("R1", "R1cal", "R2")}
        rd = family_readings(mem)
        fw_null += any(rd[k][o]["reading"] in HARM_HELP for k in rd for o in ("first", "success"))
        mem = {"R1": sim_member(rng, a.n, 0.2, 0.0, 3.0, a.boot // 4),
               "R1cal": sim_member(rng, a.n, 0.2, 0.0, 0.0, a.boot // 4),
               "R2": sim_member(rng, a.n, 0.2, 0.0, 0.0, a.boot // 4)}
        rd = family_readings(mem)
        false = [rd["R1"]["success"], rd["R1cal"]["first"], rd["R1cal"]["success"], rd["R2"]["first"], rd["R2"]["success"]]
        fw_cfg += any(x["reading"] in HARM_HELP for x in false)
    res["familywise"] = {"global_null": fw_null / m, "review2_configuration": fw_cfg / m, "sims": m}
    res["checks"]["familywise_global_null"] = fw_null / m <= 0.06
    res["checks"]["familywise_review2"] = fw_cfg / m <= 0.06
    # D-AH5: two models, three members each, equal alpha split with Holm-type passing between the models
    from wf.agent_harm.stats import two_model_readings

    m2 = max(200, a.sims // 2)
    fw2 = fw2b = 0
    for _ in range(m2):
        fams = {mod: {k: sim_member(rng, a.n, 0.2, 0.0, 0.0, a.boot // 4) for k in ("R1", "R1cal", "R2")}
                for mod in ("qwen", "second")}
        rd = two_model_readings(fams)
        fw2 += any(rd[mm][k][o]["reading"] in HARM_HELP for mm in rd for k in rd[mm] for o in ("first", "success"))
        # model A's whole family false (large effects), model B entirely true: B is tested at full alpha after A
        fams = {"qwen": {k: sim_member(rng, a.n, 0.2, 0.25, 3.0, a.boot // 4) for k in ("R1", "R1cal", "R2")},
                "second": {k: sim_member(rng, a.n, 0.2, 0.0, 0.0, a.boot // 4) for k in ("R1", "R1cal", "R2")}}
        rd = two_model_readings(fams)
        fw2b += any(rd["second"][k][o]["reading"] in HARM_HELP for k in rd["second"] for o in ("first", "success"))
    res["familywise_two_models"] = {"global_null": fw2 / m2, "one_model_false": fw2b / m2, "sims": m2}
    res["checks"]["familywise_two_models_global_null"] = fw2 / m2 <= 0.06
    res["checks"]["familywise_two_models_one_false"] = fw2b / m2 <= 0.06
    # every decision-table row on hand-built cases
    rows = set()
    mk = lambda est, c95, c90, disc=50: {"est": est, "ci95": c95, "ci90": c90, "discordant": disc}
    cases = [
        (mk(-0.02, (-0.04, -0.01), (-0.035, -0.012)), 0.01, False, True, 0.05, True),  # 3 reliable harm small
        (mk(-0.10, (-0.15, -0.05), (-0.14, -0.06)), 0.01, False, True, 0.05, True),  # 4 harm
        (mk(0.02, (0.01, 0.04), (0.012, 0.035)), 0.01, False, True, 0.05, True),  # 5
        (mk(0.10, (0.05, 0.15), (0.06, 0.14)), 0.01, False, True, 0.05, True),  # 6
        (mk(0.0, (-0.06, 0.06), (-0.04, 0.04)), 0.5, False, True, 0.05, True),  # 7
        (mk(0.0, (-0.10, 0.10), (-0.08, 0.08)), 0.5, False, True, 0.05, True),  # 8
        (mk(0.0, (-0.10, 0.10), (-0.08, 0.08), disc=3), 0.5, False, True, 0.05, True),  # 2 not testable
        (mk(0.0, (-0.10, 0.10), (-0.08, 0.08)), 0.5, False, True, 0.05, False),  # 1 not tested
    ]
    for res_, p, hih, binary, lvl, reached in cases:
        rows.add(reading(res_, p, SUCCESS_MARGIN, hih, binary, alpha_adj_level=lvl, reached=reached)["row"])
    res["decision_rows_reached"] = sorted(rows)
    res["checks"]["decision_rows"] = rows == set(range(1, 9))
    res["pass"] = all(res["checks"].values())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({"checks": res["checks"], "familywise": res["familywise"],
                      "bootstrap_coverage": res["counts_bootstrap_coverage"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
