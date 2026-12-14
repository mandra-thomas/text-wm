"""T1's second v1 construction: an evaluation build of v1's crossed (cue-balanced) BabyAI construction (CPU, no model).

v1's crossed construction (`wf.research.x34.babyai.crossed_in_world`, `crossed_records`, `build_crossed`; proposal
`notes/research/x34_constructions_2026-12-12.md` §3) has so far been built only from practice worlds. Its evaluation
seeds are v1's reserved span (`babyai.CROSSED_EVAL_SEED_OFFSET`, 1,500,000; X34-D4). This module calls v1's functions
unchanged, per level, then v1's engine audit (`audit_records`), removes any pair the audit flags (as v1's designed
builder does), and writes v1's cue-only baseline on the X items (C1's population, proposal §4) and on all items.

Size: SETS per level (one set = one world = four items: X twin, X failure, W twin, W failure). The owner's full plan
asks for 600 pairs on C1's population, i.e. 300 sets per level. The build does not match X2's history-length bands
(the constructions review's should-fix point; recorded in the report, not resolved here).

    python -m wf.research.x34v2.t1_crossed OUT_DIR --sets-per-level 300 [--max-worlds 3000]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

TAG = "crossedeval"


def main(argv=None) -> int:
    from wf.research.x34 import babyai as B
    from wf.research.x34 import cues as C
    from wf.research.x34 import rules

    ap = argparse.ArgumentParser(prog="wf.research.x34v2.t1_crossed")
    ap.add_argument("out")
    ap.add_argument("--sets-per-level", type=int, default=300)
    ap.add_argument("--max-worlds", type=int, default=3000)
    a = ap.parse_args(argv)
    if a.max_worlds > 500_000:
        raise SystemExit("the crossed evaluation span is 500,000 seeds")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {"construction": "crossed (v1 candidate, cue-balanced)", "seed_offset": B.CROSSED_EVAL_SEED_OFFSET,
           "tag": TAG, "sets_per_level": a.sets_per_level, "max_worlds": a.max_worlds, "versions": B.versions(),
           "renderer_sha256": B.renderer_sha256(),
           "paragraph_sha256": hashlib.sha256(rules.paragraph("babyai").encode()).hexdigest(),
           "bands_matched": False, "levels": {}}
    recs = []
    for lv in B.LEVELS:
        r = B.build_crossed(lv, a.sets_per_level, B.CROSSED_EVAL_SEED_OFFSET, TAG, max_worlds=a.max_worlds)
        recs += r["records"]
        rep["levels"][lv] = {"worlds_visited": r["worlds_visited"], "sets": len(r["records"]) // 4,
                             "shortfall": max(0, a.sets_per_level - len(r["records"]) // 4), "reasons": r["reasons"]}
        print(lv, rep["levels"][lv]["sets"], "sets from", r["worlds_visited"], "worlds", flush=True, file=sys.stderr)
    au = B.audit_records(recs)
    recs = [r for r in recs if r["pair_id"] not in au["bad_pairs"]]
    rep["audit"] = {**{k: v for k, v in au.items() if k != "bad_pairs"}, "pairs_removed": len(au["bad_pairs"]),
                    "removed_examples": dict(list(au["bad_pairs"].items())[:10])}
    ids = [r["id"] for r in recs]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate crossed item ids")
    f = out / f"items_x4_{TAG}.jsonl"
    f.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs))
    fact = lambda t: B.text_check(t["history_text"], t["action"])  # noqa: E731
    xs = [r for r in recs if r["pair_id"].endswith("_X")]
    rep["cues"] = {"x_items": C.baseline(xs, "twin", "mfail", fact), "all_items": C.baseline(recs, "twin", "mfail", fact)}
    tw = [r for r in recs if r["item_set"] == "twin"]
    rep["items"] = {"n_items": len(recs), "n_pairs": len(tw), "n_x_pairs": sum(r["pair_id"].endswith("_X") for r in tw),
                    "by_level": dict(collections.Counter(r["level"] for r in tw))}
    rep["sha256"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()}
    (out / f"x4_build_report_{TAG}.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(json.dumps({k: rep[k] for k in ("items", "sha256")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
