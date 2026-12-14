"""LS power by simulation (design note, section 9; rebuilt after review finding 3): planted effects in synthetic
scores (wf.research.ls.synth) with item random intercepts, item random slopes correlated across the cue arms,
item-by-cell noise and object effects; the practice gate (G4) computed on 12 synthetic practice items; the primary
estimands and readings computed exactly as the analysis computes them. Writes notes/research/paperA_ls_power.json.

    python scripts/research/ls_power.py [--reps 30]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.ls import analysis as A  # noqa: E402
from wf.research.ls import gate as G  # noqa: E402
from wf.research.ls import synth as Y  # noqa: E402

NS = (96,)
LABEL_SLOPES = (0.05, 0.2)
NOISE = {"low": dict(sd_item=0.3, sd_slope=0.03, sd_cell=0.2, sd_object=0.1, sd_prompt=0.3),
         "high": dict(sd_item=1.0, sd_slope=0.10, sd_cell=0.5, sd_object=0.3, sd_prompt=0.5)}


def scenarios(ls: float) -> dict:
    def t(**kw):
        base = {"slope": {**Y._arms(0.0), "goal": ls, "label": ls, "card": ls, "desired": ls, "undesired": ls}}
        for k, v in kw.items():
            base[k] = {**base.get(k, Y._arms(0.0)), **v} if isinstance(v, dict) else v
        return base
    return {
        "full_use_rational": t(),
        "content_blind": t(slope={"goal": 0.0}, zero={"goal": 0.4}),
        "half_use_plus_boost": t(slope={"goal": ls / 2}, zero={"goal": 0.25}),
        "settled_failure_0.25": t(settled={"goal": 0.25}),
        "settled_success_-0.25": t(settled_success={"goal": -0.25}),
    }


def run(reps: int) -> dict:
    out = {}
    for ls in LABEL_SLOPES:
        for name, kw in scenarios(ls).items():
            for noise, nk in NOISE.items():
                for n in NS:
                    cnt: dict = {}
                    for r in range(reps):
                        seed = 1_000_003 * r + 7919 * n + int(1000 * ls) + (0 if noise == "low" else 17)
                        truth = Y.Truth(**kw, **nk, evidence_scale=max(ls, 0.1))
                        g = G.compute(Y.records(truth, "practice", 12, seed))
                        sc = [x["scores"] for x in Y.records(truth, "evaluation", n, seed + 1)]
                        rd = A.readings(A.primary_estimands(sc, g["readout"] == "polarity_avg"), g)
                        keys = [f"G4_pass:{g['calibration_assessable']}"]
                        keys += [f"rejected:{k}" for k in A.PRIMARY if rd["family"].get(k, {}).get("rejected")]
                        keys += [f"{k}:{rd[k].split(' (')[0]}" for k in ("kappa", "phi", "announced_random",
                                                                       "settled_failure", "settled_success",
                                                                       "goal_role_settled_failure")]
                        for k in keys:
                            cnt[k] = cnt.get(k, 0) + 1
                    key = f"{name}|label_slope{ls}|{noise}|n{n}"
                    out[key] = {"reps": reps, **{k: v / reps for k, v in sorted(cnt.items())}}
                    print(key, {k: round(v, 2) for k, v in out[key].items() if k != "reps"}, flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", default="notes/research/paperA_ls_power.json")
    a = ap.parse_args()
    res = {"assumptions": {"noise": NOISE, "label_slopes": LABEL_SLOPES, "n_grid": NS,
                           "basis": "bayesenv within-item SDs 0.10 to 0.34 nats with fixed objects; evidence slopes "
                                    "0.21 and 0.16, tag slopes -0.04 and -0.02 (notes/bayesenv_results.md); LS also "
                                    "varies objects and wordings, so 'high' noise roughly triples the low setting",
                           "margin": "frozen by the synthetic practice gate, as in the study"},
           "results": run(a.reps)}
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
