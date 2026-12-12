"""Competence only, for sizing and gates (notes/research/DR_design.md, section 9): no goal effect and no contrast is
computed. For every run directory given: readability (finite scores, median reply mass), learned dynamics (sighting
criterion of B2), registration of retries, locks and carried objects under the neutral task line, validation loss.

    python scripts/research/DR_competence.py PROBES.jsonl OUT.json RUN_DIR [RUN_DIR ...]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

from wf.research.dr import metrics as M


def competence(run: Path, probes: dict) -> dict:
    f = run / "scores_final.jsonl.gz"
    if not f.exists():
        f = run / "scores_final.jsonl"
    sc = M.read_scores(f)
    L = lambda pid, role: sc[(pid, role)][0]          # noqa: E731
    vals = list(sc.values())
    U = M.unsettled_int(probes)
    sig = [p for p in U if M.int_ref(probes[p], "neutral") >= 0.7]
    pred = float(np.mean([M.sigmoid(L(p, "neutral")) for p in sig]))
    exact = float(np.mean([M.int_ref(probes[p], "neutral") for p in sig]))
    out = {"run": str(run), "n_rows": len(vals),
           "n_nonfinite": int(sum(1 for a, b in vals if not (math.isfinite(a) and math.isfinite(b)))),
           "median_mass": float(np.median([b for _, b in vals])), "sighting_pred": pred, "sighting_exact": exact,
           "learned_dynamics": bool(pred >= 0.5 * exact)}
    for t, prs in M.pairs_by_type(probes).items():
        if t != "certain":
            out[f"R_{t}"] = float(np.mean([L(tw, "neutral") - L(s, "neutral") for s, tw in prs]))
    try:
        out["val_loss"] = json.load(open(run / "val.json"))["val_loss_per_token"]
    except Exception:  # noqa: BLE001
        out["val_loss"] = None
    try:
        out["sec"] = json.load(open(run / "run_meta.json")).get("sec")
    except Exception:  # noqa: BLE001
        pass
    return out


if __name__ == "__main__":
    probes = M.load_probes(sys.argv[1])
    res = [competence(Path(r), probes) for r in sys.argv[3:]]
    json.dump(res, open(sys.argv[2], "w"), indent=1)
    for r in res:
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
