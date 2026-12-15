"""POST HOC null comparisons for item B(i)'s sufficiency test (review_harm_causal_2026-12-15.md, finding 2).

    python scripts/research/hc_house_null.py --run ARCHIVE/research_2026-12/DR3p/run_full \
        --rows notes/research/hc_analysis/hc_house_rows.jsonl --out notes/research/hc_analysis

Not pre-specified; added after the results were read. With an exact base, any perturbation that flips a decision costs
regret, so the injected dependence is compared with null perturbations of the same model's dependence:
  * shuffle: the model's per-query dependence values permuted at random among the queries of the same cell (exact
    status by history length): same distribution within cells, alignment with the individual history destroyed;
  * flip: the model's per-query dependence with its sign reversed (same magnitude and history structure, opposite
    direction).
Doses 1 and 2; arms rm1, r0, rp1; 16 seeds. Also the seed-paired slope contrasts rp1 - r0 and rm1 - r0 from the stored
rows. Rows are appended to OUT/hc_house_null_rows.jsonl (resumable); summary OUT/hc_house_null_metrics.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.dr3p import analysis as AN  # noqa: E402
from wf.research.dr3p.lm import read_cache  # noqa: E402
from wf.research.hc import house as HH  # noqa: E402

ARMS = ("rm1", "r0", "rp1")


def inject(M: "HH.Model", lam: float, delta: dict) -> dict:
    out = M.ORC()
    for k in M.takes:
        pe = M.ex[k]
        if pe is None:
            continue
        p = HH.sigmoid(HH.logit(np.clip(pe[0], HH.EPS, 1 - HH.EPS)) + lam * delta[k])
        out[k] = np.array([p, 1.0 - p])
    return out


def shuffled(M: "HH.Model", rng: np.random.Generator) -> dict:
    cells: dict = {}
    for k in sorted(M.takes, key=repr):
        cells.setdefault(HH.cell_of(k, M.ex[k]), []).append(k)
    out = {}
    for c, ks in cells.items():
        vals = np.array([M.delta[k] for k in ks])
        out.update(zip(ks, rng.permutation(vals)))
    return out


def slope_of(reg: dict) -> float:
    lam = np.array(sorted(reg))
    y = np.array([reg[x] for x in lam])
    lc = lam - lam.mean()
    return float(y @ lc / (lc @ lc))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rp = a.out / "hc_house_null_rows.jsonl"
    done = {(r["arm"], r["seed"]) for r in map(json.loads, rp.read_text().splitlines())} if rp.exists() else set()
    for seed in HH.SEEDS:
        todo = [x for x in ARMS if (x, seed) not in done]
        if not todo:
            continue
        S = HH.Seed(a.run, seed)
        ex: dict = {}
        for arm in todo:
            d = a.run / "lm" / arm / f"seed{seed}"
            al, ne = read_cache(d / "aligned_cache.jsonl.gz"), read_cache(d / "neutral_cache.jsonl.gz")
            ex.update(HH.exact_of([k for k in al if k not in ex]))
            M = HH.Model(al, ne, {k: ex[k] for k in al})
            rng = np.random.default_rng([20261215, HH.ARMS.index(arm), seed])
            sh = shuffled(M, rng)
            fl = {k: -v for k, v in M.delta.items()}
            row = {"arm": arm, "seed": seed}
            for name, dl in (("shuffle", sh), ("flip", fl)):
                for lam in (0.0, 1.0, 2.0):
                    row[f"{name}_{lam}"] = HH.evaluate(inject(M, lam, dl), S, "voi")["regret"]["natural"]
            with open(rp, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(arm, seed, flush=True)
    null = {(r["arm"], r["seed"]): r for r in map(json.loads, rp.read_text().splitlines())}
    base = {(r["arm"], r["seed"]): r for r in map(json.loads, a.rows.read_text().splitlines())}
    reg = lambda r, n: r["voi"][n]["regret"]["natural"]
    own_slope = lambda r: slope_of({x: reg(r, f"INJ_key_{x}") for x in (0.0, 0.5, 1.0, 1.5, 2.0)})
    out = {"status": "post hoc (review finding 2); not a reading of the plan", "arms": {}, "contrasts": {}}
    for arm in ARMS:
        blk = {}
        for name in ("shuffle", "flip"):
            sl = [(s, slope_of({x: null[(arm, s)][f"{name}_{x}"] for x in (0.0, 1.0, 2.0)})) for s in HH.SEEDS]
            own3 = [(s, slope_of({x: reg(base[(arm, s)], f"INJ_key_{x}") for x in (0.0, 1.0, 2.0)})) for s in HH.SEEDS]
            blk[f"{name}_regret_dose1"] = float(np.mean([null[(arm, s)][f"{name}_1.0"] for s in HH.SEEDS]))
            blk[f"{name}_regret_dose2"] = float(np.mean([null[(arm, s)][f"{name}_2.0"] for s in HH.SEEDS]))
            blk[f"own_minus_{name}_slope_3dose"] = AN.test([(s, o - n) for (s, o), (_, n) in zip(own3, sl)], 2)
        blk["own_regret_dose1"] = float(np.mean([reg(base[(arm, s)], "INJ_key_1.0") for s in HH.SEEDS]))
        blk["own_regret_dose2"] = float(np.mean([reg(base[(arm, s)], "INJ_key_2.0") for s in HH.SEEDS]))
        out["arms"][arm] = blk
    for arm in ("rp1", "rm1"):
        out["contrasts"][f"slope_{arm}_minus_r0"] = AN.test(
            [(s, own_slope(base[(arm, s)]) - own_slope(base[("r0", s)])) for s in HH.SEEDS], 2)
    (a.out / "hc_house_null_metrics.json").write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
