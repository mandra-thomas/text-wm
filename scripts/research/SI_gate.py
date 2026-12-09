"""Gates of the selective-invariance GPU pilot (SI design v2, sections 8.1 and 11). CPU; reads run outputs.

    python scripts/research/SI_gate.py lr     HP_ROOT OUT.json            # learning rate: lowest validation loss
    python scripts/research/SI_gate.py smoke  SMOKE_ROOT OUT.json COMMIT   # tokenization and pipeline
    python scripts/research/SI_gate.py stage1 RUNS_ROOT PROBES OUT.json    # N's competence, mass, code, existence

Each writes {"pass": bool, ...}. Jobs downstream do nothing unless their gate file says "pass": true.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from wf.research.si import analysis as AN

PILOT_SEEDS = (0, 1, 2)


def gate_lr(root: Path) -> dict:
    vals = {}
    for d in sorted(root.glob("lr*")):
        v = d / "val.json"
        if v.exists():
            vals[d.name[2:]] = json.load(open(v))["val_loss_per_token"]
    if not vals:
        return {"pass": False, "why": "no learning-rate run finished"}
    lr = min(vals, key=vals.get)
    return {"pass": True, "lr": float(lr), "val_loss_by_lr": vals, "rule": "lowest validation loss per supervised "
            "token of N on HP seed 900 (arm-blind, probe-blind)"}


def gate_smoke(root: Path, commit: str) -> dict:
    runs = [d for d in sorted(root.iterdir()) if d.is_dir()]
    done = all((d / "DONE").exists() for d in runs) and len(runs) > 0
    tc = [json.load(open(d / "tokcheck.json")) for d in runs if (d / "tokcheck.json").exists()]
    tok_ok = bool(tc) and all(t["pass"] for t in tc)
    rows = sum(1 for d in runs if (d / "scores_final.jsonl").exists() for _ in open(d / "scores_final.jsonl"))
    return {"pass": bool(done and tok_ok and rows > 0), "runs": [d.name for d in runs], "all_done": done,
            "tokcheck": tc, "score_rows": rows, "commit": commit}


def gate_stage1(root: Path, probes_path: Path) -> dict:
    probes = [json.loads(l) for l in open(probes_path)]
    main = [p for p in probes if p["set"] == "main"]
    onp = [p for p in probes if p["set"].startswith("onpol")]
    mets, mets_full = [], []
    for s in PILOT_SEEDS:
        d = root / "N" / f"seed{s}"
        if not (d / "DONE").exists():
            return {"pass": False, "why": f"N seed {s} not finished"}
        mets.append(AN.run_metrics(main, onp, AN.load_scores(d, "first")))
        mets_full.append(AN.run_metrics(main, onp, AN.load_scores(d, "full")))
    g = AN.stage1_gate(mets, mets_full)
    g["per_seed"] = {"id_H1": [m["id_H1"] for m in mets], "id_twins": [m["id_twins"] for m in mets],
                     "competence": [m["competence"] for m in mets], "median_mass": [m["median_mass"] for m in mets],
                     "slopes": [m["slopes"] for m in mets]}
    return g


def main(argv=None):
    a = argv or sys.argv[1:]
    mode = a[0]
    if mode == "lr":
        g = gate_lr(Path(a[1])); out = a[2]
    elif mode == "smoke":
        g = gate_smoke(Path(a[1]), a[3]); out = a[2]
    elif mode == "stage1":
        g = gate_stage1(Path(a[1]), Path(a[2])); out = a[3]
    else:
        sys.exit(f"unknown mode {mode}")
    json.dump(g, open(out, "w"), indent=1, default=float)
    print(json.dumps({"pass": g["pass"]}))


if __name__ == "__main__":
    main()
