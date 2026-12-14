"""X3 feasibility count on the vendored tau2-bench retail database (CPU, no model; notes/research/x34_design.md §4).

Counts the candidate pairs of the harmonized tau stage's primary design, the "second write" pair:
  twin                     history H, then call A (a swap of item i of order W) -> succeeds
  mention-matched failure  H, then a successful write B on another item j of the same order W (which changes W's
                           status), then the same call A -> fails on the status check
Every outcome is decided by running the calls on the project's port of the backend (wf/tau/retail.py, checked
byte for byte against upstream), never assumed. Also counts:
  - the "failed-attempt" variant, where the twin's history also holds a write B' on item j that fails (an
    unavailable variant), so both histories hold a write on W of the same tool;
  - the gift-card repair family, the only failure the backend's own tools can repair: a payment change of W to a
    gift card G fails on G's balance, and cancelling another pending order W3 paid with G refunds G enough.
Swap rule: another order of the same user with the same status, holding a product not in W.

    python scripts/research/x34_tau_feasibility.py OUT.json
"""
import collections, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.tau import retail  # noqa: E402

CAP = 3  # pairs per user, as X2's cap per world


def variants(db, pid, item_id, available):
    return sorted(v for v, r in db["products"][pid]["variants"].items() if v != item_id and r["available"] is available)


def ok(out):
    return not out.startswith("Error")


def run_calls(calls):
    env = retail.fresh_env()
    return [env.call(c["name"], c["arguments"]) for c in calls]


def main():
    out_path = Path(sys.argv[1])
    db = retail.base_db()
    vend = ROOT / "wf/tau/vendor"
    inputs = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(vend.glob("*")) if p.is_file()}
    inputs["wf/tau/retail.py"] = hashlib.sha256((ROOT / "wf/tau/retail.py").read_bytes()).hexdigest()

    fam = {"pending": ("modify_pending_order_items", "Error: Non-pending order cannot be modified"),
           "delivered": ("exchange_delivered_order_items", "Error: Non-delivered order cannot be exchanged")}
    cand = collections.defaultdict(list)  # (family) -> list of candidate dicts
    reasons = collections.Counter()
    for uid, user in sorted(db["users"].items()):
        orders = [o for o in user["orders"] if o in db["orders"]]
        if len(orders) < 2:
            reasons["user_lt2_orders"] += 1
            continue
        for w in sorted(orders):
            o = db["orders"][w]
            if o["status"] not in fam:
                continue
            tool, err = fam[o["status"]]
            pm = o["payment_history"][0]["payment_method_id"]
            prods_w = {it["product_id"] for it in o["items"]}
            swaps = [w2 for w2 in sorted(orders) if w2 != w and db["orders"][w2]["status"] == o["status"]
                     and any(it["product_id"] not in prods_w for it in db["orders"][w2]["items"])]
            items = o["items"]
            for a, ia in enumerate(items):
                va = variants(db, ia["product_id"], ia["item_id"], True)
                if not va:
                    reasons["A_no_available_variant"] += 1
                    continue
                A = {"name": tool, "arguments": {"order_id": w, "item_ids": [ia["item_id"]], "new_item_ids": [va[0]],
                                                  "payment_method_id": pm}}
                for b, ib in enumerate(items):
                    if b == a or ib["product_id"] == ia["product_id"]:
                        continue
                    vb = variants(db, ib["product_id"], ib["item_id"], True)
                    if not vb:
                        reasons["B_no_available_variant"] += 1
                        continue
                    B = {"name": tool, "arguments": {"order_id": w, "item_ids": [ib["item_id"]],
                                                      "new_item_ids": [vb[0]], "payment_method_id": pm}}
                    twin = run_calls([A])[-1]
                    mf = run_calls([B, A])
                    if not ok(twin):
                        reasons["twin_call_fails"] += 1
                        continue
                    if not ok(mf[0]):
                        reasons["B_fails"] += 1
                        continue
                    if mf[1] != err:
                        reasons["mfail_not_status_error"] += 1
                        continue
                    ub = variants(db, ib["product_id"], ib["item_id"], False)
                    fa = None
                    if ub:
                        Bp = {"name": tool, "arguments": {**B["arguments"], "new_item_ids": [ub[0]]}}
                        r = run_calls([Bp, A])
                        fa = (not ok(r[0])) and ok(r[1])
                    cand[o["status"]].append({"user": uid, "order": w, "a": a, "b": b, "n_swap_orders": len(swaps),
                                              "failed_attempt_twin": fa, "gift_card_pm": pm.startswith("gift_card")})
    summary = {}
    for st, cs in cand.items():
        with_swap = [c for c in cs if c["n_swap_orders"] > 0]
        by_user = collections.defaultdict(list)
        for c in with_swap:
            by_user[c["user"]].append(c)
        capped = sum(min(CAP, len(v)) for v in by_user.values())
        by_order = collections.Counter(c["order"] for c in with_swap)
        summary[st] = {"candidates": len(cs), "with_status_matched_swap": len(with_swap),
                       "users": len(by_user), "orders": len(by_order),
                       "pairs_capped_3_per_user": capped,
                       "pairs_capped_1_per_order_3_per_user": sum(min(CAP, len({c["order"] for c in v}))
                                                                 for v in by_user.values()),
                       "failed_attempt_twin_available": sum(bool(c["failed_attempt_twin"]) for c in with_swap),
                       "failed_attempt_twin_users": len({c["user"] for c in with_swap if c["failed_attempt_twin"]})}
    # both families together, cap 3 per user; and at most one pair per order (distinct histories)
    allc = [c for cs in cand.values() for c in cs if c["n_swap_orders"] > 0]
    bu = collections.defaultdict(list)
    for c in allc:
        bu[c["user"]].append(c)
    summary["both_families"] = {"users": len(bu), "orders": len({c["order"] for c in allc}),
                                "pairs_capped_3_per_user": sum(min(CAP, len(v)) for v in bu.values()),
                                "pairs_capped_1_per_order_3_per_user": sum(min(CAP, len({c["order"] for c in v}))
                                                                          for v in bu.values()),
                                "users_with_1_2_3plus_orders": [sum(len({c["order"] for c in v}) == k for v in bu.values())
                                                                for k in (1, 2)] + [sum(len({c["order"] for c in v}) >= 3
                                                                                        for v in bu.values())]}
    # gift-card repair family
    gc = []
    for uid, user in sorted(db["users"].items()):
        gcs = {k: v for k, v in user["payment_methods"].items() if v["source"] == "gift_card"}
        if not gcs:
            continue
        orders = [o for o in user["orders"] if o in db["orders"]]
        for w in orders:
            o = db["orders"][w]
            if "pending" not in o["status"] or len(o["payment_history"]) != 1:
                continue
            amt = o["payment_history"][0]["amount"]
            for g, rec in gcs.items():
                if g == o["payment_history"][0]["payment_method_id"] or rec["balance"] >= amt:
                    continue
                for w3 in orders:
                    o3 = db["orders"][w3]
                    if w3 == w or o3["status"] != "pending" or o3["payment_history"][0]["payment_method_id"] != g:
                        continue
                    A = {"name": "modify_pending_order_payment", "arguments": {"order_id": w, "payment_method_id": g}}
                    C = {"name": "cancel_pending_order", "arguments": {"order_id": w3, "reason": "no longer needed"}}
                    if (not ok(run_calls([A])[0])) and ok(run_calls([C, A])[1]):
                        gc.append({"user": uid, "order": w, "repair_order": w3})
    summary["gift_card_repair"] = {"pairs": len(gc), "users": len({c["user"] for c in gc})}
    summary["users_total"] = len(db["users"])
    summary["users_lt2_orders"] = reasons["user_lt2_orders"]
    res = {"script": "scripts/research/x34_tau_feasibility.py", "cap_per_user": CAP, "summary": summary,
           "reasons": dict(reasons), "input_sha256": inputs}
    out_path.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
