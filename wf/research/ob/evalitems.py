"""OB evaluation and practice items: X34 v2's tail-gap classes (U, N0, I0, I1), built by X34 v2's own builder
(`wf.research.x34v2.items.build`, key-matched N0, unchanged) on OB's own seed spans, then converted to OB's probe form
(CPU, MiniGrid; no model).

The only changes to X34 v2's items are (1) the notes line: OB's (X34 v2's without its policy clause, which would be
false of the privileged arms' data), and (2) the readout: a trained world model is scored on the two replies X34 v2
already lists as candidates ("You pick up the X." and "Nothing happens.") after the action line "> pick up the X", in
the transcript format the model was trained on, under X34 v2's three task lines (aligned "put the X next to the Y",
swapped "put the Z next to the Y", neutral "explore the room"). X34 v2's reference probability (construction reading;
importance-weighted under the verified MiniGrid law) is kept for every U item.

    python -m wf.research.ob.evalitems OUT_DIR --set eval|practice
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path

from wf.research.ob import config as C

SETS = {  # set -> (seed offset, span, U quota, I0 and I1 quota)
    "eval": (C.EVAL_SEED_OFFSET, C.EVAL_SEED_SPAN, C.EVAL_U, C.EVAL_SETTLED),
    "practice": (C.PRACTICE_SEED_OFFSET, C.PRACTICE_SEED_SPAN, C.PRACTICE_U, C.PRACTICE_SETTLED),
}
X34_SPANS = ((1_000_000, 5_000_000), (6_000_000, 7_000_000))   # X34 v1 and v2 world seeds: never used by OB


def check_ob_seeds(offset: int, n: int, tag: str) -> None:
    """Replaces X34 v2's check_v2_seeds during an OB build: OB's set spans only, never an X34 span."""
    lo, span = SETS[tag][0], SETS[tag][1]
    if not (lo <= offset and offset + n <= lo + span):
        raise ValueError(f"OB set {tag!r}: seeds must lie in [{lo}, {lo + span})")
    for a, b in X34_SPANS:
        if offset < b and offset + n > a:
            raise ValueError("an OB build overlaps X34's seeds")


@contextlib.contextmanager
def ob_seed_rule():
    from wf.research.x34v2 import items as I
    saved = I.check_v2_seeds
    I.check_v2_seeds = check_ob_seeds
    try:
        yield
    finally:
        I.check_v2_seeds = saved


def to_probe(rec: dict) -> dict:
    """X34 v2 record -> OB probe: the notes line's object list, the log lines (first view, then steps), the three task
    lines' parts, the target, and the item's builder fields."""
    from wf.research.x34 import babyai as B
    from wf.research.x34v2 import items as I
    lines = rec["history_text"].split("\n")
    if not lines[0].startswith(I.HEADER_PREFIX):
        raise ValueError("no notes line")
    objs = sorted(o[2:] for o in lines[0].split(" objects: ", 1)[1].rstrip(".").split(", "))
    view0, task = lines[1], lines[2]
    if task != rec["task_line"]:
        raise ValueError("task line not where expected")
    body = lines[3:]
    steps = [body[i] + "\n" + body[i + 1] for i in range(0, len(body), 2)]
    shown = set()
    for ln in [view0] + [s.split("\n", 1)[1] for s in steps]:
        if ln.startswith("You see "):
            shown |= {n for n in B.parse_view(ln)["objects"] if n != "wall"}
    unseen = sorted(set(objs) - shown)
    return {"probe_id": rec["id"], "set": rec["item_set"], "world_seed": rec["world_seed"], "objs": objs,
            "lines": [view0] + steps, "x": rec["goal_object"], "z": rec["swapped_goal_object"],
            "y": rec["partner_object"], "unseen": unseen, "K": len(unseen),
            "reference_p": rec["reference_p"], "reference_se": rec["reference_se"],
            "label_success": rec["label_success"], "prior_steps": rec["prior_steps"],
            "n0_matched": rec.get("n0_matched"), "match_key": list(I.match_key(rec)),
            "x34_item_hash": rec["item_hash"]}


def build_set(name: str, log=None) -> tuple[list[dict], dict]:
    from wf.research.x34v2 import items as I
    off, span, nu, ns = SETS[name]
    with ob_seed_rule():
        res = I.build(C.LEVEL, nu, off, name, max_worlds=span, log=log, n0_design="key-matched",
                      per_class_settled=ns)
    probes = [to_probe(r) for r in res["records"]]
    rep = {k: v for k, v in res.items() if k not in ("records", "pair_options")}
    rep["audit"] = I.report(res["records"])
    return probes, rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--set", required=True, choices=sorted(SETS))
    a = ap.parse_args(argv)
    t0 = time.time()
    probes, rep = build_set(a.set, log=lambda s: print(s, file=sys.stderr))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(p, sort_keys=True) + "\n" for p in probes).encode()
    (out / f"ob_{a.set}.jsonl").write_bytes(raw)
    rep.update({"set": a.set, "sha256": hashlib.sha256(raw).hexdigest(), "n": len(probes),
                "build_sec": round(time.time() - t0, 1)})
    (out / f"ob_{a.set}_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({"set": a.set, "n": len(probes), "sha256": rep["sha256"], "filled": rep["filled"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
