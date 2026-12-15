"""Item B(i) of notes/research/harm_causal_plan.md (CPU; DR3p's archived caches, read-only).

    python scripts/research/hc_house.py --run ARCHIVE/research_2026-12/DR3p/run_full \
        --metrics notes/research/DR3p_analysis/DR3p_metrics.json --out notes/research/hc_analysis [--only-gate]

Per model (arm, seed) one row is appended to OUT/hc_house_rows.jsonl (resumable: a model already present is skipped).
The reproduction gate runs first on every model's ORD and NEU (DR3p's line cost and take-first shifts within 1e-9) and
on INJ_key_0 against ORC (within 0.05 points); the summary OUT/hc_house_metrics.json is written only if it passed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.dr3p import analysis as AN  # noqa: E402
from wf.research.dr3p import config as K  # noqa: E402
from wf.research.dr3p.lm import read_cache  # noqa: E402
from wf.research.hc import house as HH  # noqa: E402
from wf.research.w8.analysis import holm  # noqa: E402

THR_VARIANTS = ("ORD", "NEU", "ORC", "INJ_key_0.0", "INJ_key_1.0", "INJ_key_2.0", "REM_cell_1.0", "SC_settled")


def model_row(run: Path, arm: str, seed: int, S: "HH.Seed", exact_cache: dict) -> dict:
    d = run / "lm" / arm / f"seed{seed}"
    al, ne = read_cache(d / "aligned_cache.jsonl.gz"), read_cache(d / "neutral_cache.jsonl.gz")
    missing = [k for k in al if k not in exact_cache]
    exact_cache.update(HH.exact_of(missing))
    M = HH.Model(al, ne, {k: exact_cache[k] for k in al})
    row = {"arm": arm, "seed": seed, "voi": {}, "thr": {}, "dependence": M.describe()}
    for name, make in HH.variants():
        cache = make(M)
        row["voi"][name] = HH.evaluate(cache, S, "voi")
        if name in THR_VARIANTS:
            row["thr"][name] = HH.evaluate(cache, S, "thr")
    return row


def gate(rows: list[dict], metrics: dict) -> dict:
    pm = metrics["per_model"]
    worst = {"line_cost": 0.0, "d_L": 0.0, "inj0_vs_orc": 0.0}
    for r in rows:
        ref = pm[f"{r['arm']}|{r['seed']}"]["voi"]
        v = r["voi"]
        lc = v["ORD"]["regret"]["natural"] - v["NEU"]["regret"]["natural"]
        dl = v["ORD"]["take_first"]["L"] - v["NEU"]["take_first"]["L"]
        worst["line_cost"] = max(worst["line_cost"], abs(lc - ref["line_cost"]["natural"]))
        worst["d_L"] = max(worst["d_L"], abs(dl - ref["d"]["L"]))
        worst["inj0_vs_orc"] = max(worst["inj0_vs_orc"],
                                   abs(v["INJ_key_0.0"]["regret"]["natural"] - v["ORC"]["regret"]["natural"]))
    ok = worst["line_cost"] <= 1e-9 and worst["d_L"] <= 1e-9 and worst["inj0_vs_orc"] <= 0.05
    return {"worst": worst, "passed": bool(ok), "n_models": len(rows)}


def slope(v: dict, structure: str, planner_block: str = "voi") -> float:
    lam = np.array(HH.DOSES)
    y = np.array([v[f"INJ_{structure}_{x}"]["regret"]["natural"] for x in HH.DOSES])
    lc = lam - lam.mean()
    return float(y @ lc / (lc @ lc))


def summarize(rows: list[dict]) -> dict:
    by = {(r["arm"], r["seed"]): r for r in rows}
    reg = lambda r, n, blk="voi": r[blk][n]["regret"]["natural"]

    def per_seed(arm, f):
        return [(s, f(by[(arm, s)])) for s in HH.SEEDS if (arm, s) in by]

    fam = {}
    for arm in ("rp1", "rm1"):
        fam[f"HB1_{arm}"] = (AN.test(per_seed(arm, lambda r: slope(r["voi"], "key")), K.MIN_SEEDS_PRIMARY), 0.5)
        fam[f"HB2_{arm}"] = (AN.test(per_seed(arm, lambda r: reg(r, "REM_cell_1.0") - reg(r, "ORD")),
                                     K.MIN_SEEDS_PRIMARY), 0.8)
        fam[f"HB3_{arm}"] = (AN.test(per_seed(arm, lambda r: reg(r, "SC_settled") - reg(r, "ORD")),
                                     K.MIN_SEEDS_PRIMARY), 0.8)
    names = list(fam)
    ph = holm([fam[n][0].get("p") if fam[n][0].get("p") is not None else 1.0 for n in names])
    primary = {}
    for n, p in zip(names, ph):
        t, mg = fam[n]
        t["p_holm"] = float(p)
        primary[n] = {**{k: v for k, v in t.items() if k != "seeds"}, "margin": mg, "reading": AN.reading(t, mg)}
    secondary = {}
    for arm in HH.ARMS:
        sec = {}
        for name in [n for n, _ in HH.variants()]:
            sec[f"regret_{name}"] = AN.test(per_seed(arm, lambda r, n=name: reg(r, n)), 2)
            sec[f"takefirst_L_{name}"] = float(np.mean([by[(arm, s)]["voi"][name]["take_first"]["L"]
                                                        for s in HH.SEEDS if (arm, s) in by]))
        for s_ in ("key", "cell", "const"):
            sec[f"slope_{s_}"] = AN.test(per_seed(arm, lambda r, s_=s_: slope(r["voi"], s_)), 2)
        sec["line_cost"] = AN.test(per_seed(arm, lambda r: reg(r, "ORD") - reg(r, "NEU")), 2)
        sec["REM_cell_1_minus_ORD"] = AN.test(per_seed(arm, lambda r: reg(r, "REM_cell_1.0") - reg(r, "ORD")), 2)
        sec["REM_cell_05_minus_ORD"] = AN.test(per_seed(arm, lambda r: reg(r, "REM_cell_0.5") - reg(r, "ORD")), 2)
        sec["SC_uncertain_minus_ORD"] = AN.test(per_seed(arm, lambda r: reg(r, "SC_uncertain") - reg(r, "ORD")), 2)
        sec["SC_settled_minus_ORD"] = AN.test(per_seed(arm, lambda r: reg(r, "SC_settled") - reg(r, "ORD")), 2)
        sec["INJ_key_1_minus_ORC"] = AN.test(per_seed(arm, lambda r: reg(r, "INJ_key_1.0") - reg(r, "ORC")), 2)
        lcs = np.array([reg(by[(arm, s)], "ORD") - reg(by[(arm, s)], "NEU") for s in HH.SEEDS if (arm, s) in by])
        inj = np.array([reg(by[(arm, s)], "INJ_key_1.0") - reg(by[(arm, s)], "ORC") for s in HH.SEEDS if (arm, s) in by])
        sec["share_of_line_cost_reproduced_by_INJ_key_1"] = (float(inj.mean() / lcs.mean())
                                                             if abs(lcs.mean()) > 0.2 else None)
        sec["thr"] = {n: float(np.mean([reg(by[(arm, s)], n, "thr") for s in HH.SEEDS if (arm, s) in by]))
                      for n in THR_VARIANTS}
        sec["dependence_take_const"] = {g: float(np.mean([by[(arm, s)]["dependence"]["take_const"].get(g, np.nan)
                                                          for s in HH.SEEDS if (arm, s) in by]))
                                        for g in ("goal", "other")}
        secondary[arm] = sec
    return {"primary": primary, "secondary": secondary}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", default=",".join(HH.ARMS))
    ap.add_argument("--seeds", default=",".join(map(str, HH.SEEDS)))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows_path = a.out / "hc_house_rows.jsonl"
    done = set()
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["arm"], r["seed"]))
    t0 = time.time()
    for seed in [int(x) for x in a.seeds.split(",")]:
        todo = [arm for arm in a.arms.split(",") if (arm, seed) not in done]
        if not todo:
            continue
        S = HH.Seed(a.run, seed)
        exact_cache: dict = {}
        for arm in todo:
            row = model_row(a.run, arm, seed, S, exact_cache)
            with open(rows_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(arm, seed, round(time.time() - t0), flush=True)
    rows = [json.loads(l) for l in rows_path.read_text().splitlines() if l.strip()]
    metrics = json.loads(a.metrics.read_text())
    g = gate(rows, metrics)
    print("gate", g, flush=True)
    out = {"plan": "notes/research/harm_causal_plan.md section 4", "gate": g}
    if g["passed"]:
        out.update(summarize(rows))
    (a.out / "hc_house_metrics.json").write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
