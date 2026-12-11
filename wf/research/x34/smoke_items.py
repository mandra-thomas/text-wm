"""Build the identity smoke's item file (CPU; notes/research/x34_smoke_design.md): the first IDENTITY_PAIRS pairs (sorted
pair id) of X2's two primary populations (TextWorld; ALFWorld one-object put-form stratum), success twin and
mention-matched failure, to be rendered with X2's own prompt through X34's code path (`x34_prompt = "x2"`) and compared
with X2's stored scores. No X3 or X4 item and no rules-stated prompt is included: none may be scored until the owner
rules (notes/research/x34_deviations.md, X34-D1).

    python -m wf.research.x34.smoke_items OUT.jsonl --x2-tw F --x2-tw-sha S --x2-alf F --x2-alf-sha S
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from wf.research import x1

IDENTITY_PAIRS = 20
PARTS = ("x2_identity_tw", "x2_identity_alf")


def build(x2_tw: str, x2_tw_sha: str, x2_alf: str, x2_alf_sha: str) -> list[dict]:
    from wf.research.x2.analysis import put_form_items

    rows = []
    for f, sha, part, keep in ((x2_tw, x2_tw_sha, PARTS[0], lambda x: x), (x2_alf, x2_alf_sha, PARTS[1], put_form_items)):
        by: dict[str, list[dict]] = {}
        for t in keep([t for t in x1.load_items(f, sha) if t["item_set"] in ("twin", "mfail")]):
            by.setdefault(t["pair_id"], []).append(t)
        pairs = sorted(p for p, v in by.items() if {t["item_set"] for t in v} == {"twin", "mfail"})[:IDENTITY_PAIRS]
        for p in pairs:
            for t in by[p]:
                r = {**t, "id": f"{part}:{t['id']}", "pair_id": f"{part}:{p}", "source_id": t["id"], "smoke_part": part,
                     "x34_prompt": "x2"}
                if x1.item_hash(r) != t["item_hash"]:
                    raise SystemExit(f"{t['id']}: item hash changed in the copy")
                rows.append(r)
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("duplicate smoke ids")
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.x34.smoke_items")
    ap.add_argument("out")
    for k in ("--x2-tw", "--x2-tw-sha", "--x2-alf", "--x2-alf-sha"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    rows = build(a.x2_tw, a.x2_tw_sha, a.x2_alf, a.x2_alf_sha)
    out = Path(a.out)
    out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".sha256").write_text(sha + "\n")
    print(json.dumps({"n": len(rows), "sha256": sha,
                      "by_part": Counter(f"{r['smoke_part']}/{r['item_set']}" for r in rows)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
