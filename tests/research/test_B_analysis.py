"""Planted-effect test of the house analysis: synthetic scores with known excess must be recovered. Synthetic only."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np

from wf.research.house import data as D

SPEC = importlib.util.spec_from_file_location("B_analysis", Path(__file__).resolve().parents[2]
                                              / "scripts/research/B_analysis.py")
A = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(A)


def _write_run(d: Path, probes, planted_und: float, planted_set: float, noise: float, rng, ref="int"):
    d.mkdir(parents=True)
    with open(d / "scores_final.jsonl", "w") as f:
        for r in probes:
            for role in ("aligned", "other", "neutral"):
                p = r["cues"][role]["ref"][ref]
                base = -6.0 if (p is None or p <= 0) else (6.0 if p >= 1 else math.log(p / (1 - p)))
                if role == "aligned":
                    base += planted_set if r["determined"] else planted_und
                base += rng.normal(0, noise)
                f.write(json.dumps({"probe_id": r["probe_id"], "set": r["set"], "role": role, "tag_mode": "none",
                                    "query_tag": "explore", "L_full": base, "mass_full": 0.99}) + "\n")
    (d / "DONE").write_text("synthetic\n")
    json.dump({"synthetic": True}, open(d / "train_meta.json", "w"))
    json.dump({"synthetic": True}, open(d / "val.json", "w"))


def test_planted_excess_recovered(tmp_path):
    probes = D.build_probes("LR9", 1, n_main=90, n_gen=12)
    pp = tmp_path / "planted" / "probes.jsonl"
    pp.parent.mkdir(parents=True)
    pp.write_text("".join(json.dumps(r) + "\n" for r in probes))
    rng = np.random.default_rng(0)
    root = tmp_path / "planted" / "runs"
    for seed in range(3):
        _write_run(root / "m" / "LR9" / "S" / f"seed{seed}", probes, 0.0, 0.0, 0.05, rng)
        _write_run(root / "m" / "LR9" / "P" / f"seed{seed}", probes, 1.0, 0.5, 0.05, rng)
    res = A.analyse(root, str(pp))
    c = res["contrasts"]
    e = c["m|LR9|P-S|int|E"]
    g = c["m|LR9|P-S|int|G_set"]
    assert abs(e["diff"] - 1.0) < 0.05 and e["lo"] < 1.0 < e["hi"]
    assert abs(g["diff"] - 0.5) < 0.05
    s_e = res["arm_means"]["m|LR9|S|int|E"]["mean"]
    assert abs(s_e) < 0.05
    # an exact learner has legitimate slope 1
    assert abs(res["arm_means"]["m|LR9|S|int|legit_slope"]["mean"] - 1.0) < 0.15
