"""SI2 gates (SI2 design, section 9). CPU; reads run outputs; writes {"pass": bool, ...}.

    python scripts/research/SI2_gate.py smoke  SMOKE_ROOT PROBES OUT.json COMMIT
    python scripts/research/SI2_gate.py stage1 RUNS_ROOT PROBES OUT.json
    python scripts/research/SI2_gate.py stage3 RUNS_ROOT STAGE1.json OUT.json

smoke : every smoke run DONE; tokenization checks pass (SI's plus assess and pair checks); no held-out settlement in
        any training data; every consistency pair aligned; each run scored every row its sets ask for; the
        measured wall time of each run is recorded (it sizes nothing automatically; see the design, section 11)
stage1: N seeds 0-2: competence, readout mass, template code, existence on the supported or the held-out twins
stage3: outcome-free release of the extension (analysis2.stage3_gate): stage 1 passed, N and each primary arm
        finished seeds 0-2; no score is read
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from wf.research.si2 import analysis2 as AN
from wf.research.si2 import data2 as D

SEEDS = (0, 1, 2)


def _probes(path):
    return [json.loads(l) for l in open(path)]


def expected_rows(probes: list, sets: set) -> int:
    return sum(len(D.SCORE_LINES[p["set"]]) for p in probes if p["set"] in sets)


def gate_smoke(root: Path, probes_path: Path, commit: str) -> dict:
    probes = _probes(probes_path)
    runs = [d for d in sorted(root.iterdir()) if d.is_dir()]
    rep = {}
    ok = bool(runs)
    for d in runs:
        r = {"done": (d / "DONE").exists()}
        tc = json.load(open(d / "tokcheck.json")) if (d / "tokcheck.json").exists() else None
        r["tokcheck_pass"] = bool(tc and tc["pass"])
        tm = json.load(open(d / "train_meta.json")) if (d / "train_meta.json").exists() else {}
        r["heldout_steps"] = tm.get("heldout_steps_in_training")
        r["leak_check"] = tm.get("leak_check")
        r["pairs_aligned_share"] = tm.get("pairs_aligned_share")
        cfg = json.load(open(d / "config.json")) if (d / "config.json").exists() else {}
        sets = set(cfg.get("score_sets", "sup,ho,onpol").split(","))
        rows = set()
        if (d / "scores_final.jsonl").exists():
            for line in open(d / "scores_final.jsonl"):
                x = json.loads(line)
                rows.add((x["probe_id"], x["line"]))
        r["score_rows"], r["expected_rows"] = len(rows), expected_rows(probes, sets)
        meta = json.load(open(d / "run_meta.json")) if (d / "run_meta.json").exists() else {}
        r["wall_sec"], r["gpu"] = meta.get("wall_sec"), meta.get("gpu")
        r["pass"] = bool(r["done"] and r["tokcheck_pass"] and r["heldout_steps"] == 0
                         and (r["leak_check"] or {}).get("heldout_settled") == 0 and r["pairs_aligned_share"] in (None, 1.0) and r["score_rows"] == r["expected_rows"])
        ok = ok and r["pass"]
        rep[d.name] = r
    return {"pass": ok, "runs": rep, "commit": commit}


def n_metrics(root: Path, recs: list, readout: str) -> list:
    out = []
    for s in SEEDS:
        d = root / "N" / f"seed{s}"
        sc = AN.SA.load_scores(d, readout)
        out.append(AN.run_metrics(recs, sc))
    return out


def gate_stage1(root: Path, probes_path: Path) -> dict:
    recs = _probes(probes_path)
    for s in SEEDS:
        if not (root / "N" / f"seed{s}" / "DONE").exists():
            return {"pass": False, "why": f"N seed {s} not finished"}
    mf, mu = n_metrics(root, recs, "first"), n_metrics(root, recs, "full")
    g = AN.stage1_gate(mf, mu)
    g["per_seed"] = {k: [m[k] for m in mf] for k in ("id_sup", "id_ho", "id_reploc", "competence", "median_mass",
                                                       "slopes", "twin_auc")}
    return g


def gate_stage3(root: Path, stage1_path: Path) -> dict:
    s1 = json.load(open(stage1_path)) if stage1_path.exists() else {}
    done = {}
    for arm_dir in root.iterdir() if root.exists() else []:
        done[arm_dir.name] = [int(d.name[4:]) for d in arm_dir.glob("seed*") if (d / "DONE").exists()]
    return AN.stage3_gate(s1, done)


def main(argv=None):
    a = argv or sys.argv[1:]
    if a[0] == "smoke":
        g, out = gate_smoke(Path(a[1]), Path(a[2]), a[4]), a[3]
    elif a[0] == "stage1":
        g, out = gate_stage1(Path(a[1]), Path(a[2])), a[3]
    elif a[0] == "stage3":
        g, out = gate_stage3(Path(a[1]), Path(a[2])), a[3]
    else:
        sys.exit(f"unknown mode {a[0]}")
    json.dump(g, open(out, "w"), indent=1, default=float)
    print(json.dumps({"pass": g["pass"]}))


if __name__ == "__main__":
    main()
