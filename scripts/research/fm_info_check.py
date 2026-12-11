"""FM information check on the real items (CPU; notes/research/FM_design.md section 3.4): for every scored item, line
and cell, the independent reader (wf/research/fm/parse.py) recovers from the rendered query exactly the item's history
lines with that task line and the queried action, and X2's text-only state reader returns the same state; the detected
banner and task-line position match the cell. Also: X2's cell gives X2's own messages, byte for byte, for every X2 item.

    python scripts/research/fm_info_check.py --items F --items-sha S --out notes/research/FM_info_check.json
"""
import argparse
import json
import sys

from wf.research import x1
from wf.research.fm import design as D
from wf.research.fm import parse as P
from wf.research.fm import render as R
from wf.research.fm.score import scored
from wf.research.x2 import prompts as X2P


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True); ap.add_argument("--items-sha", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    items = scored(x1.load_items(a.items, a.items_sha))
    rec, bad, n = {}, [], 0
    for c in D.cells_for(D.QWEN):  # Qwen's cells include every other model's
        f = c["fmt"]
        k = 0
        for t in items:
            for ln in D.LINES:
                q = R.chat_messages(t, ln, f)[-1]["content"] if f.wrapper == "chat" else R.plain_text(t, ln, f)
                want = t["history_text"].replace(t["task_line"], R.line_for(t, ln))
                try:
                    r = P.recover(q)
                    ok = (r["history_text"] == want and r["action"] == t["action"] and P.state_equal(r["history_text"], want)
                          and r["banner"] == (f.chrome == "tw") and r["task_positions"] == [f.task])
                except ValueError as e:
                    ok = False; print(e)
                k += ok
                if not ok:
                    bad.append((c["cell"], t["id"], ln))
        rec[c["cell"]] = {"n_ok": k, "n": len(items) * len(D.LINES)}
    arm = {"aligned": "yn_aligned", "swapped": "yn_swapped", "neutral": "yn_absent"}
    same = sum(R.chat_messages(t, ln, R.X2_FMT) == X2P.arm_messages(t, arm[ln]) for t in items for ln in D.LINES)
    n = len(items) * len(D.LINES)
    out = {"ok": not bad and same == n, "n_items": len(items), "cells": rec, "n_bad": len(bad), "bad": bad[:20],
           "x2_format_identical_messages": same, "x2_format_expected": n, "items_sha256": a.items_sha,
           "design_sha256": D.design_sha()}
    open(a.out, "w").write(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
