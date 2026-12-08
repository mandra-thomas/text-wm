"""X2N dry-run checks on the built items (notes/research/x2n_name_design.md, sections 2 and 12): within every pair and
naming condition, the swapped object's mention status in the history is equal in the twin and the mention-matched
failure, X and H are named in both histories, and the counts of X, Z and H in each history equal X2's counts of the
original names (relabelling is one-to-one).

    python scripts/research/x2n_dryrun_checks.py --items-dir DIR --x2-items F --out F.json
"""
import argparse
import collections
import json
import re
from pathlib import Path


def cnt(text, name):
    return len(re.findall(rf"\b{re.escape(name)}\b", text))


ap = argparse.ArgumentParser()
ap.add_argument("--items-dir", required=True); ap.add_argument("--x2-items", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
x2 = {t["id"]: t for t in map(json.loads, open(a.x2_items))}
rep = {}
for n in "abcd":
    rows = [json.loads(l) for l in open(Path(a.items_dir) / f"items_x2n_{n}.jsonl")]
    by_pair = collections.defaultdict(dict)
    bad = collections.Counter()
    for r in rows:
        by_pair[r["pair_id"]][r["item_set"]] = r
        o = x2[r["x2_id"]]
        h_new, h_old = r["action"].split(" from ", 1)[1], o["action"].split(" from ", 1)[1]
        for new, old in ((r["goal_object"], o["goal_object"]), (r["swapped_goal_object"], o["swapped_goal_object"])):
            if cnt(r["history_text"], new) != cnt(o["history_text"], old):
                bad["mention count changed by relabelling"] += 1
        if h_new != h_old:
            bad["receptacle renamed"] += 1
    swap_status, w_status = collections.Counter(), collections.Counter()
    for pid, p in by_pair.items():
        tw, mf = p["twin"], p["mfail"]
        z = tw["swapped_goal_object"]
        st = (cnt(tw["history_text"], z) > 0, cnt(mf["history_text"], z) > 0)
        swap_status[str(st)] += 1
        if st[0] != st[1]:
            bad["swap mention differs within pair"] += 1
        w = tw.get("control_object")
        if w:
            sw = (cnt(tw["history_text"], w) > 0, cnt(mf["history_text"], w) > 0)
            w_status[str(sw)] += 1
            if sw[0] != sw[1]:
                bad["control object mention differs within pair"] += 1
        for r in (tw, mf):
            h = r["action"].split(" from ", 1)[1]
            if cnt(r["history_text"], r["goal_object"]) == 0:
                bad["X not named in a history"] += 1
            if cnt(r["history_text"], h) == 0:
                bad["H not named in a history"] += 1
    rep[n] = {"n_pairs": len(by_pair), "problems": dict(bad), "swap_mentioned_(twin,mfail)": dict(swap_status),
              "control_mentioned_(twin,mfail)": dict(w_status)}
Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
print(json.dumps(rep, indent=1))
