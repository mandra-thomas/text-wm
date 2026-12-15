"""States file of the HCX swapped-task job (CPU; no score is read).

    python scripts/research/hcx_build_swap_states.py

The same states and actions as data/hc/admissible_states_v1.jsonl.gz, restricted to the states that have a Stage 1b swap
object (its seeded per-state rule, read from natcons' natural states file, unchanged). Two fields differ, so that the
scorer (wf.research.natcons.score, unchanged) asks its third prompt of every action: ``swap`` holds the swap object, and
``goal`` is True for every action (the scorer reads it only as "score the swapped prompt here"; roles come from
the action table, never from this flag). Games are put in a seeded order, so that a run stopped early is a seeded
sample of whole games.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.natcons import states as S  # noqa: E402

SRC = ROOT / "data/hc/admissible_states_v1.jsonl.gz"
OUT = ROOT / "data/hc/admissible_states_swap_v1.jsonl.gz"


def rows() -> list[dict]:
    swap = {r["sid"]: r["swap"] for r in S.load(ROOT / S.STATES_FILE, (S.WITHLIST,))}
    out = [{**r, "swap": swap[r["sid"]], "cands": [{**c, "goal": True} for c in r["cands"]],
            "stress": [{**c, "goal": True} for c in r["stress"]]}
           for r in S.load(SRC, (S.WITHLIST,)) if swap[r["sid"]]]
    return sorted(out, key=lambda r: (hashlib.sha256(f"20261215|swap|{r['game_id']}".encode()).hexdigest(), r["t"]))


def main() -> None:
    R = rows()
    with gzip.GzipFile(OUT, "wb", mtime=0) as g:
        for r in R:
            g.write((json.dumps(r, sort_keys=True) + "\n").encode())
    h = hashlib.sha256(OUT.read_bytes()).hexdigest()
    Path(str(OUT) + ".sha256").write_text(f"{h}  {OUT.name}\n")
    from wf.research.natcons.score import jobs_for

    n = sum(p == "swapped" for r in R for _c, p in jobs_for(r, "stress+repro"))
    print(json.dumps({"states": len(R), "games": len({r["game_id"] for r in R}), "swapped_scores": n, "sha256": h}))


if __name__ == "__main__":
    main()
