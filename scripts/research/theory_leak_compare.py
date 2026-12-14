"""Proposition F (exposure-weighted history-blind leak) against DR3 and B2 (theory_agent_experience.md section 4.4).
CPU, under a second. Not blind: the observed values were known to the author before the prediction was derived.

    python scripts/research/theory_leak_compare.py --dr3-metrics DR3_metrics.json \
        --out notes/research/theory_ae_leak_compare.json

Inputs (copied unchanged into notes/research/theory_ae_inputs/): DR_datastats.json (origin/research/DR3x, blob
4ed8a44; DR's exact training-set counts, seeds 0 to 7, the same generator as DR3's data) and B2_exposure.json
(origin/research/B2-replication, blob 8c6e981; B2's training-set counts, seeds 3 to 8). DR3's observed per-run
settled-retry effects are read from DR3's committed metrics (origin/research/DR3,
notes/research/DR3_analysis/DR3_metrics.json, field per_run[arm|seed].G_retry).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.theory_ae import leak as LK  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
INP = ROOT / "notes" / "research" / "theory_ae_inputs"
ARMS = ("rm1", "rmh", "r0", "rph", "rp1")
# B2's observed settled-retry contrasts, nats, mean of the two worlds (B2_results.md, sections 3 and 5; key control on
# seeds 3 to 8). Quoted, not recomputed.
B2_OBSERVED = {"P-PR": 2.31, "P-PR|LR1": 1.88, "P-PR|LR9": 2.75, "P-S": 2.26, "P-PRm (seeds 3-8)": 1.67,
               "P-PR (seeds 3-8)": 1.89, "PRm-PR (seeds 3-8)": 0.23, "S-PR": 0.05}


def ci(v):
    v = np.asarray(v, float)
    m, se = float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))
    return {"mean": m, "lo": m - 1.96 * se, "hi": m + 1.96 * se, "n": len(v)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dr3-metrics", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ds = json.load(open(INP / "DR_datastats.json"))["per_seed"]
    b2 = json.load(open(INP / "B2_exposure.json"))
    m3 = json.load(open(a.dr3_metrics))["per_run"]
    out = {"DR3": {}, "B2": {}}
    for arm in ARMS:
        rows = [v for k, v in ds.items() if k.split("|")[0] == arm]
        pred = LK.exposure_leak(LK.mean_counts(rows))
        offset = math.log(LK.mean_counts(rows)["take_success|aligned"] / LK.mean_counts(rows)["take_success|other"])
        obs = [v["G_retry"] for k, v in m3.items() if k.split("|")[0] == arm and v.get("G_retry") is not None]
        out["DR3"][arm] = {"predicted": pred, "offset_term": offset, "exposure_term": pred - offset,
                           "observed_retry_effect": ci(obs)}
    r0 = out["DR3"]["r0"]["predicted"]
    for arm in ARMS:
        out["DR3"][arm]["predicted_minus_r0"] = out["DR3"][arm]["predicted"] - r0
    pr = {}
    for gen in ("LR1", "LR9"):
        for arm in ("P", "PR", "PRm", "S"):
            rows = [v[arm] for k, v in b2.items() if k.startswith(gen + "|")]
            pr[(gen, arm)] = LK.exposure_leak(LK.mean_counts(rows))
            out["B2"][f"{arm}|{gen}"] = pr[(gen, arm)]
    for c1, c2 in (("P", "PR"), ("P", "S"), ("P", "PRm"), ("PRm", "PR"), ("S", "PR")):
        v = {g: pr[(g, c1)] - pr[(g, c2)] for g in ("LR1", "LR9")}
        out["B2"][f"{c1}-{c2}"] = {"LR1": v["LR1"], "LR9": v["LR9"], "mean": 0.5 * (v["LR1"] + v["LR9"])}
    out["B2"]["observed"] = B2_OBSERVED
    json.dump(out, open(a.out, "w"), indent=1)
    return out


if __name__ == "__main__":
    o = main()
    for arm in ARMS:
        d = o["DR3"][arm]
        print(arm, round(d["predicted_minus_r0"], 2), round(d["offset_term"], 2), round(d["exposure_term"], 2),
              {k: round(x, 2) for k, x in d["observed_retry_effect"].items()})
    for k, v in o["B2"].items():
        print(k, v if not isinstance(v, dict) else {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()})
