"""Build the frozen item files of the synthetic study and check them (CPU, no model).

    python -m wf.research.syn.build --version competence|main|minimal --out DIR [--check-frozen]

Writes DIR/items_<version>.jsonl (one item per line, sorted keys) and DIR/items_<version>.sha256, after the checks
the run depends on: both oracles agree on every item with printed rules, every pair is word-identical with the
mention rule of its block, every undetermined item matches its shake control, events never single out one line's
object, ids are unique. With --check-frozen the file's SHA-256 must equal wf/research/syn/frozen.json's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from wf.research.syn import items as I

FROZEN = Path(__file__).with_name("frozen.json")


def build_version(version: str) -> tuple[list[dict], bytes]:
    items = I.build(I.specs(version), I.SPLIT[version])
    blob = "".join(json.dumps(t, sort_keys=True) + "\n" for t in items).encode()
    return items, blob


def checks(items: list[dict]) -> list[str]:
    problems = []
    for t in items:
        if t["prompt"] == "rules" and I.oracle_label(t) != t["label"]:
            problems.append(f"oracle disagrees: {t['id']}")
    for s, f in I.pairs(items):
        for p in I.check_pair(s, f):
            problems.append(f"pair {s['pair']}: {p}")
    for t in items:              # the policy block has failures only, so check_pair does not see its mentions
        if t["policy"] != "none":
            extra = {"X": 1, "Z": -1, "O": 0}[t["policy"]]
            if I.mention_count(t, t["goal"]) - I.mention_count(t, t["swap"]) != extra:
                problems.append(f"policy item {t['id']}: mentions")
    sc = I.check_shake_control(items)
    if sc["problems"]:
        problems.append(f"shake control: {sc}")
    cp = I.check_coupling(items)
    if not cp["events_symmetric_between_lines"] or cp["agent_actions_naming_X_or_Z"] or \
            cp["items_where_X_and_Z_are_not_shown_together"]:
        problems.append(f"hidden coupling: {cp}")
    if len({t["id"] for t in items}) != len(items):
        problems.append("duplicate ids")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.syn.build")
    ap.add_argument("--version", required=True, choices=("competence", "main", "minimal"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-frozen", action="store_true")
    a = ap.parse_args(argv)
    items, blob = build_version(a.version)
    pr = checks(items)
    if pr:
        print("\n".join(pr[:20]))
        return 1
    sha = hashlib.sha256(blob).hexdigest()
    if a.check_frozen and json.loads(FROZEN.read_text())["items_sha256"][a.version] != sha:
        print(f"{a.version}: built SHA-256 {sha} differs from frozen.json")
        return 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"items_{a.version}.jsonl").write_bytes(blob)
    (out / f"items_{a.version}.sha256").write_text(sha + "\n")
    print(f"{a.version}: {len(items)} items, sha256 {sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
