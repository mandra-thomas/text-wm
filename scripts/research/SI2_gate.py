"""SI2 gates and run order (SI2 design, section 8). CPU; reads run outputs.

    python scripts/research/SI2_gate.py smoke  SMOKE_ROOT PROBES OUT.json COMMIT
    python scripts/research/SI2_gate.py stage1 RUNS_ROOT  PROBES OUT.json
    python scripts/research/SI2_gate.py order  STAGE1.json PART          # prints "ARM:SEED ..." for worker PART

smoke : the three smoke runs are all there and finished; tokenization checks pass; no held-out settlement in any
        training text; CON's pairs all aligned; every expected score row written with both readouts
stage1: the natural arm on seeds 0-2 (analysis2.stage1_gate)
order : the outcome-blind run order of a stage-2 worker: whole confirmatory seed blocks first, exploratory arms in
        between, as many as the job's time allows
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from wf.research.si2 import analysis2 as AN
from wf.research.si2 import data2 as D

SMOKE = {"CON": "all", "AUX": "ho", "SEL": "ho"}


def expected_rows(probes: list, sets=None) -> set:
    return {(p["probe_id"], k) for p in probes if sets is None or p["set"] in sets for k in D.SCORE_LINES[p["set"]]}


def _json(p: Path) -> dict:
    return json.load(open(p)) if p.exists() else {}


def gate_smoke(root: Path, probes_path: Path, commit: str) -> dict:
    probes = AN.read_probes(probes_path)
    rep = {}
    for arm, sets in SMOKE.items():
        d = root / arm
        tm, meta = _json(d / "train_meta.json"), _json(d / "run_meta.json")
        rows, undefined = set(), 0
        if (d / "scores_final.jsonl").exists():
            for line in open(d / "scores_final.jsonl"):
                x = json.loads(line)
                rows.add((x["probe_id"], x["line"]))
                undefined += x["L_first"] is None or x["straddle"]
        c = {"done": (d / "DONE").exists(), "tokcheck": bool(_json(d / "tokcheck.json").get("pass")),
             "no_heldout": tm.get("heldout_steps_in_training") == 0
             and (tm.get("leak_check") or {}).get("heldout_settled") == 0,
             "pairs": tm.get("pairs_aligned_share") == 1.0 if arm == "CON" else True,
             "rows": rows == expected_rows(probes, None if sets == "all" else {sets}), "readouts": undefined == 0}
        rep[arm] = {"checks": c, "pass": all(c.values()), "wall_sec": meta.get("wall_sec"), "gpu": meta.get("gpu")}
    return {"pass": all(r["pass"] for r in rep.values()), "runs": rep, "commit": commit}


def gate_stage1(root: Path, probes_path: Path) -> dict:
    recs = AN.read_probes(probes_path)
    _m, met, bad = AN.load_runs(root, recs, expected_rows(recs))
    have = [met[("N", s)] for s in AN.GATE_SEEDS if ("N", s) in met]
    if len(have) < len(AN.GATE_SEEDS):
        return {"pass": False, "why": "a natural run is missing or incomplete", "bad": bad}
    return {**AN.stage1_gate(have), "per_seed": have}


def run_order(stage1: dict, part: int) -> list:
    """Worker 0 takes seeds 3, 6, 7, 10, 11; worker 1 takes 4, 5, 8, 9, 12 (seed parity sets which code letter is the
    informative one, so both workers carry both). Three confirmatory blocks, the exploratory arms on the first seed, a
    fourth block, the exploratory arms on the second seed, then the rest."""
    seeds = [(3, 6, 7, 10, 11), (4, 5, 8, 9, 12)][part]
    blk = lambda s: [f"{a}:{s}" for a in stage1["blocks"]]
    exp = lambda s: [f"{a}:{s}" for a in stage1["exploratory"]]
    out = []
    for step in (blk(seeds[0]), blk(seeds[1]), blk(seeds[2]), exp(seeds[0]), blk(seeds[3]), exp(seeds[1]),
                 blk(seeds[4]), exp(seeds[2])):
        out += step
    return out


def main(argv=None):
    a = argv or sys.argv[1:]
    if a[0] == "order":
        print(" ".join(run_order(json.load(open(a[1])), int(a[2]))))
        return
    if a[0] == "smoke":
        g, out = gate_smoke(Path(a[1]), Path(a[2]), a[4]), a[3]
    elif a[0] == "stage1":
        g, out = gate_stage1(Path(a[1]), Path(a[2])), a[3]
    else:
        sys.exit(f"unknown mode {a[0]}")
    tmp = Path(out + ".tmp")
    tmp.write_text(json.dumps(g, indent=1, default=float))
    tmp.replace(out)                                   # never a half-written gate
    print(json.dumps({k: g.get(k) for k in ("pass", "checks", "existence_on", "why")}))


if __name__ == "__main__":
    main()
