"""Candidate X3 construction, NOT adopted: symmetric-write pairs (proposed by the methodological review of 2026-12-11).

For one user with two orders W and W3 of the same family, and goal item i of W:
  success twin   get_user_details, get_product_details(i), get_order_details(W),  a working swap on W3, get_order_details(W), A
  failure        get_user_details, get_product_details(i), get_order_details(W3), a working swap on W,  get_order_details(W), A
Both members hold the same sequence of tools, one working write made with the test call's own tool, one changed-status
string, two records of W and one of W3, and no error. What differs is which order was changed. The task lines and
the swapped product are the X3 design's. Nothing is scored; adoption is the owner's decision (flag F1).

    python -m wf.research.x34.tau_symmetric OUT_DIR
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import sys
from pathlib import Path

from wf.research.x34 import tau_items as T
from wf.tau import retail


def _swap_call(db: dict, w: str, item: dict) -> dict | None:
    v = T._variants(db, item["product_id"], item["item_id"], True)
    o = db["orders"][w]
    if not v:
        return None
    return T.call(T.FAM[o["status"]][0], {"order_id": w, "item_ids": [item["item_id"]], "new_item_ids": [v[0]],
                                         "payment_method_id": o["payment_history"][0]["payment_method_id"]})


def build_pair(db: dict, uid: str, w: str, reasons: collections.Counter) -> dict | None:
    o = db["orders"][w]
    tool, err = T.FAM[o["status"]]
    others = sorted(x for x in db["users"][uid]["orders"] if x != w and db["orders"].get(x, {}).get("status") == o["status"])
    names = [it["name"] for it in o["items"]]
    uniq = sorted((it for it in o["items"] if names.count(it["name"]) == 1), key=lambda it: it["product_id"])
    for w3 in others:
        for ii in uniq:
            A = _swap_call(db, w, ii)
            if A is None or ii["name"] in [x["name"] for x in db["orders"][w3]["items"]]:
                continue  # the goal product must be named by W's records only
            for ij in sorted(o["items"], key=lambda it: it["product_id"]):
                B = _swap_call(db, w, ij)
                if ij["product_id"] == ii["product_id"] or B is None:
                    continue
                ks = sorted({it["name"] for it in uniq if it["product_id"] not in (ii["product_id"], ij["product_id"])
                             and not T.words(it["name"]) & T.words(ii["name"])})
                if not ks:
                    continue
                for il in sorted(db["orders"][w3]["items"], key=lambda it: it["product_id"]):
                    D = _swap_call(db, w3, il)
                    if D is None:
                        continue
                    head = [T.call("get_user_details", {"user_id": uid}), T.call("get_product_details", {"product_id": ii["product_id"]})]
                    rd = lambda x: T.call("get_order_details", {"order_id": x})
                    seqs = {"twin": head + [rd(w), D, rd(w)], "mfail": head + [rd(w3), B, rd(w)]}
                    outs = {k: T.run(v + [A]) for k, v in seqs.items()}
                    if outs["twin"][3].startswith("Error") or outs["mfail"][3].startswith("Error"):
                        reasons["write_fails"] += 1
                        continue
                    if outs["twin"][-1].startswith("Error") or outs["mfail"][-1] != err:
                        reasons["outcome_not_as_designed"] += 1
                        continue
                    if not T._provable_success(seqs["twin"], outs["twin"], A):
                        reasons["success_not_provable_from_text"] += 1
                        continue
                    env = retail.fresh_env()
                    for c in seqs["mfail"]:
                        env.call(c["name"], c["arguments"])
                    mfs = env.call_bypassed(A["name"], A["arguments"], frozenset({"status"}))
                    if mfs.startswith("Error"):
                        reasons["mfail_has_second_cause"] += 1
                        continue
                    k = random.Random(f"{T.SEED}|sym|{uid}|{w}").choice(ks)
                    kid = next(it["product_id"] for it in uniq if it["name"] == k)
                    return {"user": uid, "order": w, "family": o["status"], "goal": ii["name"], "goal_item": ii["item_id"],
                            "goal_product_id": ii["product_id"], "j_item": ij["item_id"], "swap": k, "swap_product_id": kid,
                            "A": A, "error": err, "mfail_success_output": mfs,
                            "members": {m: {"calls": seqs[m], "outputs": outs[m]} for m in seqs}}
    reasons["no_pair_in_order"] += 1
    return None


def build(users: list[str] | None = None, population: str = "evaluation") -> tuple[list[dict], dict]:
    db = retail.base_db()
    reasons: collections.Counter = collections.Counter()
    pairs = []
    for uid in T.population_users(population, users):
        got = 0
        for w in T.user_order_draw(uid, T.candidate_orders(db, uid)):
            if got == T.CAP:
                break
            p = build_pair(db, uid, w, reasons)
            if p:
                pairs.append(p)
                got += 1
    recs = T.records(pairs)
    for r in recs:
        r["construction"] = "symmetric"
        if T.text_check(r) or any(x["mismatch"] or x["uncovered"] for x in T.engine_audit(r)):
            raise SystemExit(f"{r['id']}: a checker disagrees with the label")
    return recs, dict(reasons)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0])
    population = argv[1] if len(argv) > 1 else "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    recs, reasons = build(population=population)
    f = out / ("items_x3_symmetric.jsonl" if population == "evaluation" else f"items_x3_symmetric_{population}.jsonl")
    f.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs))
    tw = [r for r in recs if r["item_set"] == "twin"]
    print(json.dumps({"n_pairs": len(tw), "n_users": len({r["user"] for r in tw}), "reasons": reasons,
                      "by_family": collections.Counter(r["family"] for r in tw),
                      "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
