"""Build the admissible-action states file for item C (notes/research/harm_causal_gpu_design.md) (CPU, read-only inputs).

    python scripts/research/hc_build_admissible.py --archive ../text-wm-runs-archive \
        --natural data/natcons/natural_states_v1.jsonl.gz --out data/hc/admissible_states_v1.jsonl.gz

One row per with-list natural state, in natcons' states format so that wf.research.natcons.score scores it unchanged:
``cands`` are the state's archived natural candidates (scored only at natcons' seeded 10% reproducibility sample under
``--subset stress+repro``), ``stress`` are every other admissible action of the state except ``help`` and except every labelled Stage 1b
candidate of the state, whose scores are archived (scored
everywhere; flagged ``natural: False``). ``swap`` is set to None so that no swapped prompt is scored. No model score and
no outcome selects anything: every state and every admissible action is kept, in the archive's order.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.natcons import archive as NA  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--natural", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    adm = {}
    for f in sorted(glob.glob(str(a.archive / NA.S1B_SAMPLE / "shard_*/states.jsonl"))):
        for s in NA.read_jsonl(Path(f)):
            adm[(s["game_id"], int(s["state_idx"]))] = s["admissible"]
    labelled = {}
    for f in sorted(glob.glob(str(a.archive / NA.S1B_LABEL / "shard_*/labels.jsonl"))):
        for r in NA.read_jsonl(Path(f)):
            labelled[(r["game_id"], int(r["state_idx"]))] = {c["action"] for c in r["candidates"]}
    rows, n_new = [], 0
    with gzip.open(a.natural, "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["pop"] != "withlist":
                continue
            have = {c["action"] for c in r["cands"]} | labelled.get((r["game_id"], int(r["t"])), set())
            extra = [x for x in adm[(r["game_id"], int(r["t"]))] if x != "help" and x not in have]
            n_new += len(extra)
            rows.append({**r, "swap": None,
                         "stress": [{"action": x, "goal": None, "natural": False, "works": None, "sfg": False,
                                     "sfg_strict": False, "progress": None, "reason": "admissible"} for x in extra]})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(a.out, "wb", mtime=0) as g:
        for r in rows:
            g.write((json.dumps(r, sort_keys=True) + "\n").encode())
    h = hashlib.sha256(a.out.read_bytes()).hexdigest()
    Path(str(a.out) + ".sha256").write_text(f"{h}  {a.out.name}\n")
    print(json.dumps({"states": len(rows), "admissible_extra_actions": n_new,
                      "natural_candidates": sum(len(r["cands"]) for r in rows), "sha256": h}))


if __name__ == "__main__":
    main()
