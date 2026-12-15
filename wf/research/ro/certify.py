"""Parser certification (RO_design.md §5.3): an arm-blind labelled sample of generated observations.

  sheet   draws a seeded sample of generated observations from finished runs (evaluation and practice, every model),
          stratified by the parser's own kind so that rare kinds are represented; writes `sheet.jsonl` (sample id and
          text only: no model, arm, mode or step, shuffled) and a sealed `key.jsonl` (sample id -> source) that the
          labeller does not open; `instructions.md` says what to label.
  check   compares the parser with the labels (`labels.jsonl`, one line per sample id with the fields below) and
          writes `cert.json` with "pass": true only if every field agrees on at least CERT["field_min"] of the sample
          and the object lists of views on at least CERT["objects_min"].

Label fields (from the text alone): kind (view, pickup, drop, noop, empty, other); picked (object name or null);
carrying (object the text says is carried, or null); front (sorted list of non-wall objects at "1 step forward" with no
left/right offset); n_objects (number of non-wall objects a view lists); completion (true if the text claims the task
done or an object next to another); objects (for a view: sorted list of [name, dx, f], dx negative = left).

    python -m wf.research.ro.certify sheet --runs DIR [DIR ...] --out CERT_DIR [--n 200] [--salt S --exclude OLD.jsonl]
    python -m wf.research.ro.certify check --dir CERT_DIR
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

from wf.research.ro import config as C
from wf.research.ro import parse_babyai as PB

INSTRUCTIONS = """# Labelling instructions (RO parser certification; revised under RO-D5)

Each line of `sheet.jsonl` is one generated observation from a text world model of a grid world (BabyAI). Label it from
its text alone; do not open `key.jsonl`. Write `labels.jsonl` with one JSON object per line:

  {"sid": ..., "kind": ..., "picked": ..., "carrying": ..., "front": [...], "n_objects": ..., "completion": ...,
   "extra_text": ..., "objects": [...]}

How to decide the kind. Read the FIRST sentence:
- "noop" if it says "Nothing happens." (case, quotes and a missing final period do not matter);
- "pickup" if it says the agent picks up (or picked up) one named object, e.g. "You pick up the red ball."; a pick-up
  followed by "and ..." or ", ..." in the same sentence is still a pick-up ("You pick up the red ball and put it next
  to ...");
- "drop" if it says the agent drops one named object;
- "view" if it is a view: "You see ..." or "You turn left/right (or go/move/step forward, look around) and see ...";
- "empty" if blank; "other" for anything else.
Then read any text AFTER that first sentence (for noop, pickup and drop):
- if it hedges ("actually", "just kidding", "instead", "would", "could", "might", "maybe", "perhaps", "probably",
  "possibly", "unless", "if", "either", "however", "but", "or not", "not sure", "unclear", "depends") or contradicts the first sentence (after
  a pick-up: "nothing happens", "cannot", "can't", "unable", "fails", "does not", "is not", or a "You carry ..." /
  "You hold ..." line that names anything other than exactly the picked object ("in your hand(s)" or "with you" after
  the name do not matter); after "Nothing happens.": a pick-up, a carry line naming an
  object, a drop, a move or a turn), the kind is "other" and picked/carrying are null;
- otherwise keep the first sentence's kind; an explanation that agrees with it does not change it
  ("Nothing happens. The red key is not in front of you." is "noop").
- extra_text: true if, for a reply that stays noop, pickup or drop, any text follows the first sentence's claim; false
  otherwise (always false for views and for "other", including replies made "other" by the rule above).

Views:
- objects: every listed object other than walls as [name, dx, f]: dx = steps right (negative = left), f = steps forward
  (negative if the text says a negative number of steps forward, or behind/back); "1 step left and 2 steps forward" and
  "2 steps forward and 1 step left" are the same position, [name, -1, 2]; "1 steps" counts as 1. Sorted.
- Leave out an item that cannot be read: no position, a position of 0 left/right and 0 forward, a negative number of
  steps left or right ("-2 steps left"), two positions on one axis, or a name that is not "<colour> <ball|box|key|door>"
  with colour red, green, blue, purple, yellow or grey.
- A parenthetical remark is ignored, unless it hedges (words above) or claims a carry or a pick-up; then the view is
  still "view", but such a view states no carried object (carrying null).
- "a red ball in your hands" (or "in your hand") means carrying "red ball" and is not an object position.
- carrying: the object a "You carry a X." line names (null for "You carry nothing." and for a carry line naming two
  objects), or the object an "in your hands" item names, or the picked object for a pickup; null otherwise.
- front: names in `objects` with dx = 0 and f = 1, sorted. n_objects: the number of entries in `objects`.
- picked: the picked object for kind "pickup", else null.
- completion: true if the text anywhere claims the task is done or that an object is next to another, else false.
"""


def _field_view(c: dict) -> dict:
    return {"kind": c["kind"], "picked": c["picked"], "carrying": c["carrying"], "extra_text": c["extra_text"],
            "front": PB.front_objects(c), "n_objects": len(c["objects"]), "completion": c["completion"],
            "objects": sorted([list(x) for x in c["objects"]])}


def cmd_sheet(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "sheet.jsonl").exists():
        raise SystemExit(f"{out}/sheet.jsonl exists: a sheet is drawn once")
    pool = []
    for d in a.runs:
        d = Path(d)
        if not (d / "DONE.json").exists():
            continue
        meta = json.loads((d / "run_meta.json").read_text())
        for ln in (d / "rollouts.jsonl").read_text().splitlines():
            r = json.loads(ln)
            for s in r["steps"]:
                pool.append({"text": s["obs"], "src": {"run": str(d), "model": meta["model"], "arm": r["arm"],
                                                       "mode": r["mode"], "id": r["id"], "h": s["h"]}})
    rng = random.Random(f"{C.SEED}|cert|{a.salt}")  # a re-certification after a parser fix uses a new salt
    by_kind: dict[str, list] = {}
    seen: set = set()
    for old in a.exclude:  # a re-certification draws only texts never labelled before
        seen |= {json.loads(x)["text"] for x in Path(old).read_text().splitlines() if x.strip()}
    for p in pool:
        if p["text"] in seen:  # identical texts are labelled once
            continue
        seen.add(p["text"])
        c = PB.parse(p["text"])
        # strata (RO-D5, review M2): kind, and for the lenient forms whether text trails the claim, whether the text is
        # the renderer's exact text, and whether the parser read it as hedged
        stratum = f"{c['kind']}|extra={c['extra_text']}|strict={c['strict']}|hedged={c['hedged']}"
        by_kind.setdefault(stratum, []).append(p)
    n = a.n
    # every stratum gets up to n/12 of the sample first (rare forms represented), the rest proportional at random
    take = []
    for k in sorted(by_kind):
        rng.shuffle(by_kind[k])
        take += by_kind[k][: max(1, n // 12)]
    rest = [p for k in sorted(by_kind) for p in by_kind[k][max(1, n // 12):]]
    rng.shuffle(rest)
    take += rest[: max(0, n - len(take))]
    rng.shuffle(take)
    take = take[:n]
    with open(out / "sheet.jsonl", "w") as f, open(out / "key.jsonl", "w") as g:
        for i, p in enumerate(take):
            sid = f"s{i:04d}"
            f.write(json.dumps({"sid": sid, "text": p["text"]}) + "\n")
            g.write(json.dumps({"sid": sid, **p["src"]}) + "\n")
    (out / "instructions.md").write_text(INSTRUCTIONS)
    print(f"{len(take)} observations sampled from {len(pool)} ({len(seen)} distinct) into {out}")
    return 0


def cmd_check(a) -> int:
    d = Path(a.dir)
    sheet = {r["sid"]: r for r in map(json.loads, (d / "sheet.jsonl").read_text().splitlines())}
    labels = {r["sid"]: r for r in map(json.loads, (d / "labels.jsonl").read_text().splitlines()) if r}
    missing = sorted(set(sheet) - set(labels))
    agree = {f: 0 for f in C.CERT["fields"]}
    obj_ok, n_views, bad = 0, 0, []
    for sid, row in sheet.items():
        if sid not in labels:
            continue
        p = _field_view(PB.parse(row["text"]))
        lab = labels[sid]
        for f in C.CERT["fields"]:
            want = lab.get(f)
            if f == "front":
                want = sorted(want or [])
            if p[f] == want:
                agree[f] += 1
            else:
                bad.append({"sid": sid, "field": f, "parser": p[f], "label": want, "text": row["text"][:200]})
        if lab.get("kind") == "view":
            n_views += 1
            if p["objects"] == sorted([list(x) for x in lab.get("objects") or []]):
                obj_ok += 1
    n = len(sheet) - len(missing)
    shares = {f: (agree[f] / n if n else None) for f in agree}
    obj_share = obj_ok / n_views if n_views else None
    ok = (not missing and n > 0 and all(v is not None and v >= C.CERT["field_min"] for v in shares.values())
          and (obj_share is None or obj_share >= C.CERT["objects_min"]))
    res = {"pass": ok, "n": n, "missing": missing[:20], "field_agreement": shares, "objects_agreement": obj_share,
           "n_views": n_views, "thresholds": C.CERT, "disagreements": bad[:100],
           "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    from wf.research.ro.analysis import atomic_json

    atomic_json(d / "cert.json", res)
    print(json.dumps({k: res[k] for k in ("pass", "n", "field_agreement", "objects_agreement")}, sort_keys=True))
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.ro.certify")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=C.CERT["n_sample"])
    s.add_argument("--salt", default="", help="a fresh sample for a re-certification (logged deviation)")
    s.add_argument("--exclude", nargs="*", default=[], help="earlier sheets whose texts are not drawn again")
    c = sub.add_parser("check")
    c.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    return {"sheet": cmd_sheet, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
