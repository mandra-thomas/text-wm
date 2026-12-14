"""Workstream C: build the frozen item file once (CPU, seconds). Every scoring job checks its sha256.

    RUNS_DIR=<runs with rq12_transitions_s0..s2> python scripts/research/C_build_items.py --out <items_C.jsonl>

The failures are lexsem's frozen sample of 450 (digest cc8da36181976edd); controls are chosen by lexsem's rule with the
Llama-3.1-8B tokenizer's token counts, as in lexsem and the post-training pilot, so every checkpoint of every lineage
sees byte-identical task lines. The successes are RQ2's 292 determined successes that have a swapped task.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--count-tokenizer", default="meta-llama/Llama-3.1-8B")
    ap.add_argument("--count-revision", default="d04e592bb4f6aa9cfee91e2e20afa771667e1d4b")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from wf import c_ladder as C
    from wf.rq2 import load_items

    tok = AutoTokenizer.from_pretrained(args.count_tokenizer, revision=args.count_revision)
    count = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])  # noqa: E731
    items = C.build_items(load_items(), count)
    C.check_items(items)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(t, sort_keys=True) + "\n" for t in items).encode()
    out.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    out.with_suffix(".sha256").write_text(f"{sha}  {out.name}\n")
    print(json.dumps({"items": len(items), "sha256": sha, "path": str(out)}))


if __name__ == "__main__":
    main()
