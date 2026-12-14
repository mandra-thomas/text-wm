"""Exact privileged-share curve of B's house world (Proposition D; theory_agent_experience.md section 5). CPU, seconds.

    python scripts/research/theory_mixture_curve.py --probes PROBES.jsonl --out notes/research/theory_ae_mixture_curve.json

PROBES.jsonl is a frozen house probe file (B's probes/probes.jsonl, or B2's) with each probe's exact references
(interventional 'int', observational 'obs_S', 'obs_M25', 'obs_M50', 'obs_M75', 'obs_P'). The source likelihood ratio is
identified from M50; M25 and M75 are then predicted per probe (a check of Proposition D on B's references), and the curve
is evaluated on a fine grid of shares. No model output is read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.theory_ae import mixture as MX  # noqa: E402

GRID = [round(x, 3) for x in np.linspace(0, 1, 21)] + [0.01, 0.02, 0.1 / 3]


def rows_of(path: Path, gen: str) -> list:
    rows = []
    for line in open(path):
        p = json.loads(line)
        if p["gen"] != gen or p["set"] != "int" or p["determined"]:
            continue
        rows.append({ln: p["cues"][ln]["ref"] for ln in ("aligned", "other")})
    return rows


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = {}
    for gen in ("LR1", "LR9"):
        rows = rows_of(Path(a.probes), gen)
        stored = {}
        for eta, key in ((0.0, "obs_S"), (0.25, "obs_M25"), (0.5, "obs_M50"), (0.75, "obs_M75"), (1.0, "obs_P")):
            ex = []
            for r in rows:
                d_int = MX.logit(r["aligned"]["int"]) - MX.logit(r["other"]["int"])
                cl = lambda p: min(max(p, 1e-9), 1 - 1e-9)           # noqa: E731
                ex.append(MX.logit(cl(r["aligned"][key])) - MX.logit(cl(r["other"][key])) - d_int)
            stored[eta] = float(np.mean(ex))
        # per-probe check: M25 and M75 predicted from M50's source ratio
        err = []
        for r in rows:
            for ln in ("aligned", "other"):
                c = r[ln]
                rr = MX.source_ratio(c["obs_P"], c["obs_S"], c["obs_M50"], 0.5)
                for eta, key in ((0.25, "obs_M25"), (0.75, "obs_M75")):
                    err.append(abs(MX.p_mix(c["obs_P"], c["obs_S"], rr, eta) - c[key]))
        curve = MX.excess_curve(rows, sorted(set(GRID)))
        full = curve[1.0]
        out[gen] = {"n_probes": len(rows), "stored_refs_excess": stored,
                    "prop_D_check_max_abs_prob_error": float(max(err)),
                    "curve": curve, "curve_fraction_of_P": {k: v / full for k, v in curve.items()},
                    "relative": {k: (v - curve[0.0]) / (full - curve[0.0]) for k, v in curve.items()}}
    json.dump(out, open(a.out, "w"), indent=1)
    return out


if __name__ == "__main__":
    o = main()
    for g, v in o.items():
        print(g, v["n_probes"], {k: round(x, 3) for k, x in v["stored_refs_excess"].items()},
              "check", v["prop_D_check_max_abs_prob_error"])
