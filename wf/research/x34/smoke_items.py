"""Build the measurement-validation smoke's item file (CPU; notes/research/x34_smoke_design.md).

Parts (field `smoke_part`), each record a copy of its source item with an id prefixed by the part:
  x4_designed   every pair of the BabyAI smoke worlds (seeds from 3,000,000; disjoint from the test worlds), designed
                failure (twin plus one turn);
  x4_balanced   the same smoke worlds' pairs under the cue-balanced candidate revision;
  x3            every reserve pair (orders beyond each user's cap: not in the X3 item set), then X3 item-set pairs in
                sorted pair-id order up to X3_PAIRS pairs; twin, mention-matched failure and, where it exists, the
                cue-balanced twin;
  x2_identity_tw / x2_identity_alf
                the first IDENTITY_PAIRS pairs (sorted pair id) of X2's primary populations (TextWorld; ALFWorld
                one-object put-form stratum), twin and mention-matched failure, rendered with X2's own prompt through
                X34's code path (`x34_prompt = "x2"`), to be compared with X2's stored scores;
  rules_tw / rules_alf
                the same items under the rules-stated arm (`x34_prompt = "rules"`).

    python -m wf.research.x34.smoke_items OUT.jsonl --x4 F --x4-balanced F --x3 ITEMS --x3-reserve RESERVE \
        --x2-tw F --x2-tw-sha S --x2-alf F --x2-alf-sha S
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from wf.research import x1

X3_PAIRS = 30
IDENTITY_PAIRS = 20


def _read(p) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def _copy(t: dict, part: str, **extra) -> dict:
    r = {**t, **extra, "id": f"{part}:{t['id']}", "pair_id": f"{part}:{t['pair_id']}", "source_id": t["id"],
         "smoke_part": part}
    if x1.item_hash(r) != t["item_hash"]:
        raise SystemExit(f"{t['id']}: item hash changed in the copy")
    return r


def _pairs(items: list[dict], kinds=("twin", "mfail")) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for t in items:
        if t["item_set"] in kinds:
            out.setdefault(t["pair_id"], []).append(t)
    return {p: v for p, v in out.items() if {"twin", "mfail"} <= {t["item_set"] for t in v}}


def build(a) -> list[dict]:
    from wf.research.x2.analysis import put_form_items

    rows = []
    for part, f in (("x4_designed", a.x4), ("x4_balanced", a.x4_balanced)):
        for t in _read(f):
            rows.append(_copy(t, part))
    res, main = _pairs(_read(a.x3_reserve), ("twin", "mfail", "balanced_twin")), \
        _pairs(_read(a.x3), ("twin", "mfail", "balanced_twin"))
    chosen = [res[p] for p in sorted(res)] + [main[p] for p in sorted(main)]
    for grp in chosen[:X3_PAIRS]:
        rows += [_copy(t, "x3") for t in grp]
    tw = [t for t in x1.load_items(a.x2_tw, a.x2_tw_sha) if t["item_set"] in ("twin", "mfail")]
    alf = put_form_items([t for t in x1.load_items(a.x2_alf, a.x2_alf_sha) if t["item_set"] in ("twin", "mfail")])
    for src, suffix in ((tw, "tw"), (alf, "alf")):
        prs = _pairs(src)
        for p in sorted(prs)[:IDENTITY_PAIRS]:
            for t in prs[p]:
                rows.append(_copy(t, f"x2_identity_{suffix}", x34_prompt="x2"))
                rows.append(_copy(t, f"rules_{suffix}", x34_prompt="rules"))
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate smoke ids")
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.x34.smoke_items")
    ap.add_argument("out")
    for k in ("--x4", "--x4-balanced", "--x3", "--x3-reserve", "--x2-tw", "--x2-tw-sha", "--x2-alf", "--x2-alf-sha"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    rows = build(a)
    out = Path(a.out)
    out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".sha256").write_text(sha + "\n")
    from collections import Counter

    print(json.dumps({"n": len(rows), "sha256": sha, "by_part": Counter(r["smoke_part"] for r in rows),
                      "by_part_and_set": Counter(f"{r['smoke_part']}/{r['item_set']}" for r in rows)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
