"""TG power inputs (notes/research/TG_design.md, section 9). CPU, from DR3's stored scores only (already read by DR3's
own analysis; no TG model exists). Computes, per DR3 run of r0, rp1 (LR1) and r0_LR9 at seeds 1401 to 1416: DR's excess
E, the learned fraction of rp1, and for r0_LR9 TG's legitimate coefficient a, inappropriate coefficient b and the two
KL divergences, then the seed SDs and the 90% half-widths at 8 and 16 seeds.

    python scripts/research/TG_power.py --dr3 ARCHIVE/DR3 --refs TG_refs_qwen.json --out notes/research/TG_power.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.dr import metrics as M  # noqa: E402

_s = importlib.util.spec_from_file_location("TGA", Path(__file__).with_name("TG_analysis.py"))
A = importlib.util.module_from_spec(_s)
_s.loader.exec_module(A)


def hw(sd: float, n: int) -> float:
    return float(stats.t.ppf(0.95, n - 1) * sd / np.sqrt(n))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dr3", type=Path, required=True)
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    refs = json.loads(a.refs.read_text())
    p3 = a.dr3 / "probes" / "probes.jsonl"
    pr1, pr9 = M.load_probes(p3, "LR1"), M.load_probes(p3, "LR9")
    seeds = list(range(1401, 1417))
    rows = {}
    for s in seeds:
        for arm in ("r0", "rp1", "r0_LR9"):
            sc = M.read_scores(a.dr3 / "runs" / "D" / arm / f"seed{s}" / "scores_final.jsonl")
            if arm == "r0_LR9":
                rows[(arm, s)] = A.lr9_metrics(sc, pr9, refs)
                rows[(arm, s)]["competent"] = A.competence(sc, pr9)["competent"]
            else:
                rows[(arm, s)] = A.lr1_metrics(sc, pr1, {k: refs[k][arm] for k in pr1})
                rows[(arm, s)]["competent"] = A.competence(sc, pr1)["competent"]
    estar = 1.5878449368744958
    f = np.array([(rows[("rp1", s)]["E"] - rows[("r0", s)]["E"]) / estar for s in seeds])
    out = {"seeds": seeds, "competent": {f"{k[0]}|{k[1]}": v["competent"] for k, v in rows.items()},
           "rp1_learned_fraction": {"mean": float(f.mean()), "sd": float(f.std(ddof=1))}}
    for k in ("E", "legit_slope", "inapp_coef", "kl_off", "kl_on"):
        x = np.array([rows[("r0_LR9", s)][k] for s in seeds])
        out[f"r0_LR9_{k}"] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1))}
    sd_q1 = float(np.sqrt(2) * out["rp1_learned_fraction"]["sd"])
    sd_p2 = float(np.sqrt(2) * out["r0_LR9_E"]["sd"])
    sd_p3 = float(np.sqrt(2) * out["r0_LR9_legit_slope"]["sd"])
    out["assumed_difference_sd"] = {"Q1": sd_q1, "P2": sd_p2, "P3": sd_p3,
                                    "note": "two independent arms of DR3's measured per-seed SD (sqrt 2 times)"}
    out["half_width_90"] = {k: {"8": hw(v, 8), "16": hw(v, 16)} for k, v in
                            (("Q1", sd_q1), ("P2", sd_p2), ("P3", sd_p3))}
    a.out.write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
