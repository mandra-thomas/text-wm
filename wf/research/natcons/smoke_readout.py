"""Contrast-blind readout of the natcons smoke (CPU): per model, G0, scores written, overflows and seconds per score,
and the full plan's projected GPU-hours from the measured rates. Reads no aware-minus-blind quantity and no decision.

  python -m wf.research.natcons.smoke_readout [--roster all|anchor|strong] /storage/ice1/2/1/gmat3/research/natcons/runs/smoke

``--roster anchor`` reads (and requires) the four anchor models only, ``strong`` the three stronger ones. For the
stronger models the node-local weight verification records in ``<root>/weights/`` are summarised too.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

from wf.research.natcons.cost_decision import plan


def readout(smoke: Path, roster: str = "all") -> dict:
    from wf.research.natcons.wm_models import ROSTER

    want = [m for m, s in ROSTER.items() if roster == "all" or s.roster == roster]
    out: dict = {"roster": roster, "models": {}}
    for d in sorted(Path(smoke).iterdir()):
        if not d.is_dir() or d.name not in want:
            continue
        g0 = [json.loads(Path(f).read_text()) for f in glob.glob(str(d / "g0_*.json"))]
        metas = [json.loads(Path(f).read_text()) for f in glob.glob(str(d / "run_meta_*.json"))]
        metas = [m for m in metas if m.get("status") in ("done", "partial")]
        done = sum(1 for f in glob.glob(str(d / "done_*.jsonl")) for _ in open(f))
        rows = [json.loads(x) for f in glob.glob(str(d / "scores_*.jsonl")) for x in open(f) if x.strip()]
        out["models"][d.name] = {
            "G0_pass": bool(g0) and all(g["pass"] for g in g0), "G0": g0,
            "states_done": done, "scores": len(rows), "scores_null": sum(r["L"] is None for r in rows),
            "seconds_per_score": [m.get("seconds_per_score") for m in metas],
            "gpu": [m.get("gpu") for m in metas], "packages": [m.get("packages", {}).get("transformers") for m in metas],
            "dirty_files": [m.get("dirty_files") for m in metas], "commit": [m.get("commit") for m in metas]}
    wdir = Path(smoke).parent.parent / "weights"
    out["weights_checks"] = {Path(f).name: json.loads(Path(f).read_text()).get("verify", {}).get("ok")
                             for f in sorted(glob.glob(str(wdir / "*.json")))} if wdir.is_dir() else {}
    out["missing_models"] = [m for m in want if m not in out["models"] or not out["models"][m]["G0"]
                             or not out["models"][m]["seconds_per_score"] or out["models"][m]["states_done"] == 0]
    out["projected_plan"] = plan(smoke_dir=Path(smoke))
    out["pass"] = (not out["missing_models"]) and all(v["G0_pass"] and v["scores_null"] == 0
                                                      for v in out["models"].values())
    return out


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--roster", default="all", choices=("all", "anchor", "strong"))
    ap.add_argument("smoke")
    a = ap.parse_args()
    print(json.dumps(readout(Path(a.smoke), a.roster), indent=1, default=str))
