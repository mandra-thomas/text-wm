"""LS power by simulation (design note, section 9): planted effects in synthetic scores (wf.research.ls.synth), the
primary estimands and readings computed exactly as the analysis computes them (wf.research.ls.analysis.readings), over
item counts and item-level noise. Writes notes/research/paperA_ls_power.json.

    python scripts/research/ls_power.py [--reps 100]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.ls import analysis as A  # noqa: E402
from wf.research.ls import stats as S  # noqa: E402
from wf.research.ls import synth as Y  # noqa: E402
from wf.research.ls import world as W  # noqa: E402

NS = (64, 96, 128)
SDS = (0.3, 0.6, 1.0)


def primary(sc: list[dict]) -> dict:
    return A.primary_estimands(sc, True)


def _t(**kw):
    base = {"slope": {**Y._arms(0.0), "goal": 0.2, "label": 0.2, "undesired": 0.2}}
    for k, v in kw.items():
        if isinstance(v, dict):
            base[k] = {**Y._arms(0.0), **base.get(k, {}), **v}
        else:
            base[k] = v
    return base


SCENARIOS = {
    "full_use_rational": (_t(), "type I; kappa about 1; phi about 0 (rational)"),
    "content_blind": (_t(slope={"goal": 0.0}, zero={"goal": 0.4}), "kappa about 0; phi about 1"),
    "partial_plus_boost": (_t(slope={"goal": 0.1}, zero={"goal": 0.25}), "kappa, phi between 0 and 1"),
    "settled_0.25": (_t(settled={"goal": 0.25}), "detect P3, P4"),
    "settled_success_-0.25": (_t(settled_success={"goal": -0.25}), "detect P7"),
}


def run(reps: int) -> dict:
    out = {}
    gate = {"margin_nats": 0.15, "calibration_assessable": True, "readout": "polarity_avg", "provenance_assessable": True}
    for name, (kw, what) in SCENARIOS.items():
        for sd in SDS:
            for n in NS:
                cnt: dict = {}
                for r in range(reps):
                    t = Y.Truth(**kw, sd_item=sd, sd_prompt=0.3)  # noqa
                    sc = [x["scores"] for x in Y.records(t, "evaluation", n, seed=10_000 * n + 100 * r + int(10 * sd))]
                    e = primary(sc)
                    rd = A.readings(e, gate)
                    for k in A.PRIMARY:
                        cnt.setdefault(f"rejected:{k}", 0)
                        cnt[f"rejected:{k}"] += int(rd["family"][k]["rejected"])
                    for k in ("kappa", "phi", "announced_random", "settled_failure", "settled_success",
                              "goal_specific_settled_failure"):
                        cnt.setdefault(f"{k}:{rd[k].split(' (')[0]}", 0)
                        cnt[f"{k}:{rd[k].split(' (')[0]}"] += 1
                out[f"{name}|sd{sd}|n{n}"] = {"what": what, "reps": reps, **{k: v / reps for k, v in sorted(cnt.items())}}
                print(name, sd, n, {k: round(v / reps, 2) for k, v in sorted(cnt.items())}, flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--out", default="notes/research/paperA_ls_power.json")
    a = ap.parse_args()
    res = {"assumptions": {"sd_prompt": 0.3, "margin_nats": 0.15, "label_slope": 0.2, "evidence_scale": 0.3,
                           "sd_item_grid": SDS, "n_grid": NS,
                           "basis": "bayesenv item SDs of within-item contrasts 0.10 to 0.34 nats with fixed objects "
                                    "(notes/bayesenv_metrics.json); LS items also vary the object pair and wording, so "
                                    "0.3 to 1.0 is assumed"},
           "results": run(a.reps)}
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
