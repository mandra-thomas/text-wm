"""Workstream E: build the frozen item file once (CPU, seconds, no tokenizer). Every scoring job checks its sha256.

    RUNS_DIR=<runs with rq12_transitions_s0..s2> python scripts/research/E_build_items.py --out <items_E.jsonl>

Items: lexsem's frozen 450 plus a seeded extension to 900 later and 300 step-0 items (wf.e_chain.draw), each with
its state question and twin (wf.mech.state_questions), control object (lexsem's rule) and condition task lines.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from wf import e_chain as E
    from wf import rq1x
    from wf.rq2 import load_items

    items = [E.annotate(t) for t in E.draw(rq1x.rq1x_sets(load_items())["primary"])]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(E.item_line(t) + "\n" for t in items).encode()
    out.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    out.with_suffix(".sha256").write_text(f"{sha}  {out.name}\n")
    print(json.dumps({"items": len(items), "sample_digest": E.sample_digest([t["id"] for t in items]),
                      "sha256": sha, "path": str(out)}))


if __name__ == "__main__":
    main()
