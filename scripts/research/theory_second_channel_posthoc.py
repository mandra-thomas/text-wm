"""POST HOC diagnostics of the second-channel test (theory_agent_experience.md section 4.8; added after review finding 1
of review_theory_agent_experience_2026-12-14b.md; not part of the committed rule). CPU, about 20 s.

    python scripts/research/theory_second_channel_posthoc.py --dr3 DR3_ARCHIVE \
        --out notes/research/theory_ae_second_channel_posthoc.json

Per training seed, rp1 (and rm1) offset-corrected per-probe excess on lengths 1 and 2, regressed on the second-channel
component c_p with (i) length fixed effects, and (ii) length fixed effects plus the logit of the interventional success
probability of the queried take (the base rate), which correlates with c_p at length 1. Summaries: mean over 22 seeds
with a 95% t interval of the coefficient on c_p (reported as b = minus the coefficient), and the correlation of c_p with
the base-rate logit by length.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import theory_second_channel as SC  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dr3", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root = Path(a.dr3)
    probes = {}
    for line in open(root / "probes" / "probes.jsonl"):
        r = json.loads(line)
        probes[r["probe_id"]] = r
    refs = json.load(open(root / "probes" / "DR3_refs.json"))
    out = {}
    for arm in ("rp1", "rm1"):
        ex = SC.per_probe_exact(probes, refs, arm)
        ids = [p for p, (L, x, c) in ex.items() if L in (1, 2)]
        z = {p: SC.logit(probes[p]["cues"]["aligned"]["ref"]["int"]) for p in ids}
        corr = {L: float(np.corrcoef([ex[p][2] for p in ids if ex[p][0] == L],
                                     [z[p] for p in ids if ex[p][0] == L])[0, 1]) for L in (1, 2)}
        res = {"fe": [], "fe_base": []}
        for seed in SC.SEEDS:
            ga = SC.read_g(root / "runs" / "D" / arm / f"seed{seed}" / "scores_final.jsonl")
            g0 = SC.read_g(root / "runs" / "D" / "r0" / f"seed{seed}" / "scores_final.jsonl")
            use = [p for p in ids if p in ga and p in g0]
            e = np.array([ga[p] - g0[p] for p in use])
            L1 = np.array([ex[p][0] == 1 for p in use], float)
            c = np.array([ex[p][2] for p in use])
            zz = np.array([z[p] for p in use])
            X1 = np.column_stack([L1, 1 - L1, c])
            X2 = np.column_stack([L1, 1 - L1, c, zz])
            res["fe"].append(-float(np.linalg.lstsq(X1, e, rcond=None)[0][2]))
            res["fe_base"].append(-float(np.linalg.lstsq(X2, e, rcond=None)[0][2]))
        out[arm] = {"corr_c_baselogit_by_length": corr,
                    "b_length_fixed_effects": SC.t_summary(res["fe"]),
                    "b_length_fixed_effects_plus_base_rate": SC.t_summary(res["fe_base"]),
                    "sd_c_by_length": {L: float(np.std([ex[p][2] for p in ids if ex[p][0] == L], ddof=1)) for L in (1, 2)}}
    json.dump(out, open(a.out, "w"), indent=1)
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
