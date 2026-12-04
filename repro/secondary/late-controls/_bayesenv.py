"""Controlled Bayesian environment: rebuild the scoring records from data/ and rerun the frozen analysis
(wf.bayesenv.analysis.analyse on main; wf/bayesenv is identical to the analysis commit 0cb04d4)."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

from _compare import Comparer

DATA = Path(__file__).resolve().parent / "data"
NOT_RECOMPUTED = ("environment", "cross_gpu_environment")  # run facts copied from env.json, not computed


def load() -> tuple[dict, dict]:
    meta = json.loads((DATA / "bayesenv_inputs.json").read_text())
    recs: dict = {}
    with gzip.open(DATA / "bayesenv_scores.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            lst = recs.setdefault((r["model"], r["run"]), [])
            uid = (r["space"], r["gen"], r["hist"], int(r["k"]))
            if not lst or lst[-1]["_uid"] != uid:
                lst.append({"_uid": uid, "space": uid[0], "gen": uid[1], "hist": uid[2], "k": uid[3], "scores": {}})
            lst[-1]["scores"][r["key"]] = {"lp_a": float(r["lp_a"]), "lp_b": float(r["lp_b"]),
                                           "z_a": float(r["z_a"]), "z_b": float(r["z_b"])}
    return meta, recs


def run(root: Path, cmp: Comparer) -> None:
    from wf.bayesenv import analysis as A
    from wf.bayesenv import design as D

    meta, recs = load()
    cfg = meta["analysis_config"]
    ref_all = json.loads((root / "notes/bayesenv_metrics.json").read_text())
    for tag, m in cfg["models"].items():
        mm = meta["models"][tag]
        res = A.analyse(recs[(tag, "main")], D.Design(**mm["main_design"]), bool(m["low_floor_family"]),
                        mm["checks"], m["sizing"], recs[(tag, "xgpu")])
        res = json.loads(json.dumps(res, default=float))
        ref = dict(ref_all[tag])
        for k in NOT_RECOMPUTED:
            ref.pop(k, None)
        cmp.tree(f"bayesenv_metrics[{tag}]", ref, res)
    cmp.note("bayesenv_metrics: 'provenance', 'environment' and 'cross_gpu_environment' are run records "
             "(commits, input hashes, GPU and stack), not computed quantities; not compared")
