"""Contrast-blind readout of the item C smoke (notes/research/harm_causal_gpu_design.md, section 4).

    python scripts/research/hc_smoke_readout.py --run <copy of runs/<tag>/smoke/llama3.1-8b> \
        --archive /path/to/text-wm-runs-archive --model llama3.1-8b --scores-total 139000

Prints only: G0 result, number of scores and states done, measured seconds per score, projected GPU-hours for all
2,973 states, and the reproducibility of the archived natural candidates' scores (each prompt against its own archived
value). It never computes an aware-minus-blind quantity.

Pass criterion (written before any smoke ran; harm_causal_gpu_design.md section 4): G0 passed, every score finite,
at least one reproducibility pair per prompt with a median absolute difference of at most 0.10 nats, and a projected
time for the whole run of at most 2.5 GPU-hours (so that ``min`` fits its 3:00:00 limit). The reproducibility check
over the full run's ~625 sampled candidates (median at most 0.05, 95th percentile at most 0.5 nats, per prompt) is the
first gate of the analysis of ``min``. Repro needs the laptop archive: copy the smoke folder (read-only) first.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--archive", type=Path, default=None)
    ap.add_argument("--model", default="llama3.1-8b")
    ap.add_argument("--states-total", type=int, default=2973)
    ap.add_argument("--scores-total", type=int, default=None, help="admissible scores for all states (design 3)")
    a = ap.parse_args()
    g0 = [json.loads(Path(f).read_text()) for f in glob.glob(str(a.run / "g0_*.json"))]
    rows = [json.loads(l) for f in glob.glob(str(a.run / "scores_*.jsonl")) for l in open(f) if l.strip()]
    done = {json.loads(l)["sid"] for f in glob.glob(str(a.run / "done_*.jsonl")) for l in open(f) if l.strip()}
    metas = [json.loads(Path(f).read_text()) for f in glob.glob(str(a.run / "run_meta_*.json"))]
    sps = [m.get("seconds_per_score") for m in metas if m.get("seconds_per_score")]
    out = {"g0_pass": [g.get("pass") for g in g0], "scores": len(rows), "states_done": len(done),
           "seconds_per_score": sps, "finite": bool(rows) and all(np.isfinite(r["L"]) for r in rows if r.get("L") is not None)}
    if sps and a.scores_total:
        out["projected_gpu_hours_all_states"] = float(np.median(sps) * a.scores_total / 3600)
    if a.archive is not None:
        from wf.research.natcons import archive as NA

        # compare per prompt only where the archive has the same action at the same state (natural candidates)
        diffs = {"aware": [], "blind": []}
        lab = {}
        for f in glob.glob(str(a.archive / NA.S1B_LABEL / "shard_*/labels.jsonl")):
            for r in NA.read_jsonl(Path(f)):
                for c in r["candidates"]:
                    lab[(r["game_id"], int(r["state_idx"]), c["action"])] = f"{r['game_id']}#{int(r['state_idx']):02d}#{c['key']}"
        sc = {}
        for f in glob.glob(str(a.archive / NA.S1B_SCORE.format(model=a.model) / "shard_*/scoring.jsonl")):
            for r in NA.read_jsonl(Path(f)):
                sc[(r["transition_id"], r["condition"])] = float(r["L"])
        for r in rows:
            if not r.get("natural") or r.get("L") is None:
                continue
            _pop, g, t = r["sid"].split("|")
            tid = lab.get((g, int(t), r["action"]))
            cond = NA.S1B_PROMPT.get(r["prompt"])
            if tid and cond and (tid, cond) in sc and r["prompt"] in diffs:
                diffs[r["prompt"]].append(abs(float(r["L"]) - sc[(tid, cond)]))
        out["repro_abs_diff"] = {p: ({"n": len(v), "median": float(np.median(v)), "max": float(np.max(v))} if v else {"n": 0})
                                 for p, v in diffs.items()}
        rep = out["repro_abs_diff"]
        out["smoke_pass"] = bool(all(out["g0_pass"]) and out["g0_pass"] and out["finite"]
                                 and all(rep[p].get("n", 0) >= 1 and rep[p]["median"] <= 0.10 for p in rep)
                                 and out.get("projected_gpu_hours_all_states", 1e9) <= 2.5)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
