"""Build the practice item file (CPU; notes/research/x34_practice_design_2026-12-12.md).

Parts (field `smoke_part`), every record from the practice partition (wf/research/x34/practice.py) except the identity
parts, which are X2's own items:
  x3_designed     X3 pairs as designed, practice users only (up to 3 per user);
  x3_symmetric    X3 symmetric candidate, practice users only;
  x4_designed     X4 pairs as designed from practice worlds, PRACTICE_X4_PER_LEVEL per level (band quotas as X2);
  x4_crossed      X4 crossed candidate from practice worlds, PRACTICE_X4_PER_LEVEL worlds per level (4 items each);
  x2_identity_*   as the identity smoke.
It also checks, by hash, that the practice items are disjoint from the current evaluation item files.

    python -m wf.research.x34.practice_build OUT_DIR --x3-eval F --x3-sym-eval F --x4-eval F \
        --x2-tw F --x2-tw-sha S --x2-alf F --x2-alf-sha S
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

PRACTICE_X4_PER_LEVEL = 30


def _read(p) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def _tag(t: dict, part: str) -> dict:
    return {**t, "id": f"{part}:{t['id']}", "pair_id": f"{part}:{t['pair_id']}", "source_id": t["id"],
            "smoke_part": part, "practice": True}


def main(argv=None) -> int:
    from wf.research import x1
    from wf.research.x34 import babyai as B
    from wf.research.x34 import practice as PR
    from wf.research.x34 import smoke_items, tau_items as T, tau_symmetric as S

    ap = argparse.ArgumentParser(prog="wf.research.x34.practice_build")
    ap.add_argument("out")
    for k in ("--x3-eval", "--x3-sym-eval", "--x4-eval", "--x2-tw", "--x2-tw-sha", "--x2-alf", "--x2-alf-sha"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {"partition": {"seed": PR.PARTITION_SEED, "users": sorted(PR.practice_users()),
                         "x4_seeds": [PR.PRACTICE_SEED_OFFSET, PR.PRACTICE_SEED_OFFSET + PR.PRACTICE_SEED_SPAN]}}
    b = T.build(population="practice")
    x3d = [t for t in T.records(b["selected"]) if t["item_set"] in ("twin", "mfail")]
    x3s, rs = S.build(population="practice")
    x3s = [t for t in x3s if t["item_set"] in ("twin", "mfail")]
    x4d, x4c, x4rep = [], [], {}
    for lv in B.LEVELS:
        r = B.build_level(lv, 200, PRACTICE_X4_PER_LEVEL, PR.PRACTICE_SEED_OFFSET, "practice", max_worlds=400)
        x4d += r["records"]
        c = B.build_crossed(lv, PRACTICE_X4_PER_LEVEL, PR.PRACTICE_SEED_OFFSET + 500_000, "practice")
        x4c += c["records"]
        x4rep[lv] = {"designed": {k: v for k, v in r.items() if k != "records"},
                     "crossed": {k: v for k, v in c.items() if k != "records"}}
    for name, recs in (("x4_designed", x4d), ("x4_crossed", x4c)):
        au = B.audit_records(recs)
        if au["bad_pairs"] or any(v["mismatches"] for v in au["by_action"].values()):
            raise SystemExit(f"{name}: audit problems {list(au['bad_pairs'].items())[:2]}")
        rep[f"audit_{name}"] = {k: v for k, v in au.items() if k != "bad_pairs"}
    for t in x3d + x3s:
        if T.text_check(t) or any(r["mismatch"] or r["uncovered"] for r in T.engine_audit(t)):
            raise SystemExit(f"{t['id']}: a checker disagrees with the label")
    rep["disjointness"] = {
        "x3_designed": PR.disjointness(x3d, _read(a.x3_eval)),
        "x3_symmetric": PR.disjointness(x3s, _read(a.x3_sym_eval)),
        "x3_symmetric_vs_designed_eval": PR.disjointness(x3s, _read(a.x3_eval)),
        "x4_designed": PR.disjointness(x4d, _read(a.x4_eval)),
        "x4_crossed": PR.disjointness(x4c, _read(a.x4_eval)),
    }
    rep["evaluation_files_compared"] = {k: {"path": f, "sha256": hashlib.sha256(Path(f).read_bytes()).hexdigest()}
                                        for k, f in (("x3_designed", a.x3_eval), ("x3_symmetric", a.x3_sym_eval),
                                                     ("x4_designed", a.x4_eval))}
    if not all(v["disjoint"] for v in rep["disjointness"].values()):
        raise SystemExit(f"practice items are not disjoint from the evaluation items: {rep['disjointness']}")
    rows = []
    for part, recs in (("x3_designed", x3d), ("x3_symmetric", x3s), ("x4_designed", x4d), ("x4_crossed", x4c)):
        rows += [_tag(t, part) for t in recs]
    rows += smoke_items.build(a.x2_tw, a.x2_tw_sha, a.x2_alf, a.x2_alf_sha)
    for r in rows:
        if x1.item_hash(r) != r["item_hash"]:
            raise SystemExit(f"{r['id']}: item hash")
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("duplicate ids")
    f = out / "practice_items.jsonl"
    f.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    (out / "practice_items.sha256").write_text(sha + "\n")
    rep.update({"x4_levels": x4rep, "x3_symmetric_reasons": rs, "x3_designed_reasons": b["reasons"], "sha256": sha,
                "by_part": dict(collections.Counter(f"{r['smoke_part']}/{r['item_set']}" for r in rows)),
                "x3_users": {p: len({r["user"] for r in rows if r["smoke_part"] == p}) for p in ("x3_designed", "x3_symmetric")}})
    (out / "practice_build_report.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(json.dumps({k: rep[k] for k in ("by_part", "x3_users", "sha256")}, indent=1))
    print(json.dumps({k: v["disjoint"] for k, v in rep["disjointness"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
