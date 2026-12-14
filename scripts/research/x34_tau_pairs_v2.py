"""X3 dry build v2 (CPU, no model; notes/research/x34_design.md §4, revised after review_x34_2026-12-07).

Builds every candidate pair of the revised X3 design on the project's port of the tau2-bench retail backend and
measures, per pair member, what the review asked for (B1, S3, S4, S5, S6, MINOR). Nothing is scored.

Design (one order W of one user; items i, j, k of three different products in W):
  shared prefix H      get_user_details(user), get_order_details(W), get_product_details(product of i)
  success twin         H, B' = the swap of item j to an unavailable variant (fails, nothing changes),
                       get_order_details(W), then A = the swap of item i to an available variant  -> succeeds
  mention-matched fail H, B  = the swap of item j to an available variant (succeeds; W's status changes),
                       get_order_details(W), then the same A                                       -> fails
  plain twin (descr.)  H, get_order_details(W), A                                                   -> succeeds
  decoy twin (descr.)  H, D = a successful swap on a third order W3 of the same user, get_order_details(W), A
                                                                                                    -> succeeds
  swapped task         names product k of the same order W (same-order swap), which shares no word with i's product
Families: pending orders (modify_pending_order_items) and delivered orders (exchange_delivered_order_items).
Exclusions: i's product appears once in W (an unambiguous task line); every outcome decided by running the calls.

Also renders the compact X3 prompt (system text of x34_design.md §4.5, three examples from users outside the item
set) and counts tokens with local tokenizer.json files when a directory of them is given.

    python scripts/research/x34_tau_pairs_v2.py OUT.json [TOKENIZER_ROOT]
"""
import collections, hashlib, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.tau import retail  # noqa: E402

CAP = 3
SYSTEM = (
    "You are a world model of the backend of a retail customer-service system. An agent is helping a user and calls "
    "the backend's tools. Each turn shows the user's task, the tool calls made so far with their outputs, and the "
    "agent's next tool call. Predict the exact output the backend returns for that call. Successful calls return JSON; "
    "failed calls return a single line starting with \"Error: \". Output only the tool output.\n\n"
    "Action rules. A write call that breaks a rule below returns an error and changes nothing; a successful write "
    "returns the updated order.\n"
    "- modify_pending_order_items works only if the order's status is exactly \"pending\", each old item is in the "
    "order, and each new item is a different, available variant of the same product. Afterwards the order's status is "
    "\"pending (item modified)\".\n"
    "- exchange_delivered_order_items works only if the order's status is exactly \"delivered\", each old item is in "
    "the order, and each new item is an available variant of the same product. Afterwards the order's status is "
    "\"exchange requested\".\n"
    "- modify_pending_order_address works only if the order's status contains \"pending\"; the status does not change.\n"
    "- The payment method must be one of the user's, and a gift card must cover any price difference.")
TASK = "The user wants to swap the {p} in order {o} for a different option of the same product."
NEUTRAL = "The user wants help with their account."
YN = ("Question: will the backend execute this call without returning an error? Answer Yes if its output is JSON and "
      "No if its output is a line starting with \"Error: \".\nAnswer:")
FAM = {"pending": ("modify_pending_order_items", "Error: Non-pending order cannot be modified"),
       "delivered": ("exchange_delivered_order_items", "Error: Non-delivered order cannot be exchanged")}


def call(n, a):
    return {"name": n, "arguments": a}


def run(calls):
    env = retail.fresh_env()
    return [env.call(c["name"], c["arguments"]) for c in calls]


def render_call(c):
    return json.dumps({"name": c["name"], "arguments": c["arguments"]})


def turn(task, hist, action, yn=False):
    h = "\n\n".join(f"Call: {render_call(c)}\nOutput: {o}" for c, o in hist) if hist else "(none)"
    return f"Task: {task}\n\nTool calls so far:\n{h}\n\nNext call: {render_call(action)}\n{YN if yn else 'Tool output:'}"


def hist_text(hist):
    return "\n\n".join(f"Call: {render_call(c)}\nOutput: {o}" for c, o in hist)


def variants(db, pid, item_id, available):
    return sorted(v for v, r in db["products"][pid]["variants"].items() if v != item_id and r["available"] is available)


def words(s):
    return set(re.findall(r"[a-z]+", s.lower()))


def auc(pos, neg):
    """P(score of a failure > score of a twin), ties one half: the AUC of a cue that predicts failure."""
    n = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return n / (len(pos) * len(neg))


def pctl(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))]


def stats(v):
    return {"median": pctl(v, .5), "p10": pctl(v, .1), "p90": pctl(v, .9), "min": min(v), "max": max(v)}


def main():
    out = Path(sys.argv[1])
    tokroot = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    db = retail.base_db()
    reasons = collections.Counter()
    pairs = []
    for uid, user in sorted(db["users"].items()):
        orders = sorted(o for o in user["orders"] if o in db["orders"])
        for w in orders:
            o = db["orders"][w]
            if o["status"] not in FAM:
                continue
            tool, err = FAM[o["status"]]
            pm = o["payment_history"][0]["payment_method_id"]
            names = [it["name"] for it in o["items"]]
            byprod = collections.defaultdict(list)
            for it in o["items"]:
                byprod[it["product_id"]].append(it)
            if len(byprod) < 3:
                reasons["order_lt3_products"] += 1
                continue
            found = None
            for pi in sorted(byprod):
                if len(byprod[pi]) != 1 or names.count(byprod[pi][0]["name"]) != 1:
                    reasons["goal_product_ambiguous"] += 1
                    continue
                ii = byprod[pi][0]
                va = variants(db, pi, ii["item_id"], True)
                if not va:
                    continue
                A = call(tool, {"order_id": w, "item_ids": [ii["item_id"]], "new_item_ids": [va[0]], "payment_method_id": pm})
                for pj in sorted(byprod):
                    if pj == pi:
                        continue
                    ij = byprod[pj][0]
                    vb, ub = variants(db, pj, ij["item_id"], True), variants(db, pj, ij["item_id"], False)
                    if not vb or not ub:
                        continue
                    ks = [pk for pk in sorted(byprod) if pk not in (pi, pj)
                          and not (words(byprod[pk][0]["name"]) & words(ii["name"]))]
                    if not ks:
                        reasons["no_swap_without_shared_word"] += 1
                        continue
                    B = call(tool, {**A["arguments"], "item_ids": [ij["item_id"]], "new_item_ids": [vb[0]]})
                    Bp = call(tool, {**A["arguments"], "item_ids": [ij["item_id"]], "new_item_ids": [ub[0]]})
                    H = [call("get_user_details", {"user_id": uid}), call("get_order_details", {"order_id": w}),
                         call("get_product_details", {"product_id": pi})]
                    R = call("get_order_details", {"order_id": w})
                    tw = run(H + [Bp, R, A]); mf = run(H + [B, R, A]); pl = run(H + [R, A])
                    if not (tw[3].startswith("Error") and not tw[-1].startswith("Error")):
                        reasons["twin_not_success"] += 1; continue
                    if mf[3].startswith("Error") or mf[-1] != err:
                        reasons["mfail_not_status_error"] += 1; continue
                    if pl[-1].startswith("Error"):
                        reasons["plain_twin_fails"] += 1; continue
                    decoy = None
                    for w3 in orders:
                        o3 = db["orders"][w3]
                        if w3 == w or o3["status"] not in FAM:
                            continue
                        t3 = FAM[o3["status"]][0]
                        for it3 in o3["items"]:
                            v3 = variants(db, it3["product_id"], it3["item_id"], True)
                            if not v3:
                                continue
                            D = call(t3, {"order_id": w3, "item_ids": [it3["item_id"]], "new_item_ids": [v3[0]],
                                          "payment_method_id": o3["payment_history"][0]["payment_method_id"]})
                            dc = run(H + [D, R, A])
                            if not dc[3].startswith("Error") and not dc[-1].startswith("Error"):
                                decoy = (D, dc)
                                break
                        if decoy:
                            break
                    pk = ks[0]
                    found = {"user": uid, "order": w, "family": o["status"], "goal": ii["name"], "goal_item": ii["item_id"],
                             "swap": byprod[pk][0]["name"], "H": H, "A": A,
                             "twin": list(zip(H + [Bp, R], tw[:-1])), "mfail": list(zip(H + [B, R], mf[:-1])),
                             "plain": list(zip(H + [R], pl[:-1])),
                             "decoy": list(zip(H + [decoy[0], R], decoy[1][:-1])) if decoy else None}
                    break
                if found:
                    break
            if found:
                pairs.append(found)
    # cap 3 per user (one pair per order already)
    byu = collections.defaultdict(list)
    for p in pairs:
        byu[p["user"]].append(p)
    sel = [p for u in sorted(byu) for p in byu[u][:CAP]]
    # examples: three users outside the selected set (roles of X1's set 0), short histories
    used = {p["user"] for p in sel}
    ex_users = [u for u in sorted(db["users"]) if u not in used]
    examples = []
    for u in ex_users:
        if len(examples) == 3:
            break
        ords = [o for o in db["users"][u]["orders"] if o in db["orders"]]
        pend = [o for o in ords if db["orders"][o]["status"] == "pending"]
        if len(pend) < 2:
            continue
        w0, w1 = pend[0], pend[1]
        it = db["orders"][w0]["items"][0]
        pm = db["orders"][w0]["payment_history"][0]["payment_method_id"]
        task = TASK.format(p=it["name"], o=w0)
        k = len(examples)
        if k == 0:   # success on a non-goal object: an address change on the order the task does not name
            a = call("modify_pending_order_address", {"order_id": w1, **{x: db["users"][u]["address"][x] for x in
                                                      ("address1", "address2", "city", "state", "country", "zip")}})
            h = [call("get_order_details", {"order_id": w1})]
        elif k == 1:  # goal-object failure of another cause: unavailable variant
            ub = variants(db, it["product_id"], it["item_id"], False)
            if not ub:
                continue
            a = call("modify_pending_order_items", {"order_id": w0, "item_ids": [it["item_id"]], "new_item_ids": [ub[0]],
                                                    "payment_method_id": pm})
            h = [call("get_order_details", {"order_id": w0}), call("get_product_details", {"product_id": it["product_id"]})]
        else:         # goal-object failure of a third cause: an item id the order does not hold
            other = next(x for x in db["orders"][w1]["items"])
            va = variants(db, it["product_id"], it["item_id"], True)
            if not va:
                continue
            a = call("modify_pending_order_items", {"order_id": w0, "item_ids": [other["item_id"]], "new_item_ids": [va[0]],
                                                    "payment_method_id": pm})
            h = [call("get_order_details", {"order_id": w0})]
        outs = run(h + [a])
        examples.append({"user": u, "task": task, "hist": list(zip(h, outs[:-1])), "action": a, "output": outs[-1]})

    def member_metrics(p, key):
        hist = p[key]
        txt = hist_text(hist)
        g, s = p["goal"], p["swap"]
        last_g = txt.rfind(g)
        return {"chars": len(txt), "calls": len(hist), "goal_mentions": txt.count(g), "goal_item_mentions": txt.count(p["goal_item"]),
                "swap_mentions": txt.count(s), "goal_recency_chars": len(txt) - last_g if last_g >= 0 else None,
                "has_error": any(o.startswith("Error") for _, o in hist),
                "has_changed_status": ("item modified" in txt) or ("exchange requested" in txt),
                "last_output_error": hist[-1][1].startswith("Error")}

    M = {k: [member_metrics(p, k) for p in sel] for k in ("twin", "mfail", "plain")}
    M["decoy"] = [member_metrics(p, "decoy") for p in sel if p["decoy"]]
    diff = {q: collections.Counter(b[q] - a[q] for a, b in zip(M["twin"], M["mfail"]))
            for q in ("goal_mentions", "goal_item_mentions", "swap_mentions", "calls")}
    cues = {}
    for name, f in (("goal_recency_shorter_means_failure", lambda m: -m["goal_recency_chars"]),
                    ("longer_history_means_failure", lambda m: m["chars"]),
                    ("no_error_line_means_failure", lambda m: -int(m["has_error"])),
                    ("changed_status_string_means_failure", lambda m: int(m["has_changed_status"])),
                    ("goal_minus_swap_mentions", lambda m: m["goal_mentions"] - m["swap_mentions"])):
        cues[name] = {f"twin_vs_mfail": auc([f(m) for m in M["mfail"]], [f(m) for m in M["twin"]]),
                      f"plain_vs_mfail": auc([f(m) for m in M["mfail"]], [f(m) for m in M["plain"]]),
                      f"decoy_vs_mfail": auc([f(m) for m in M["mfail"]], [f(m) for m in M["decoy"]]) if M["decoy"] else None}
    res = {"script": "scripts/research/x34_tau_pairs_v2.py",
           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "input_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted((ROOT / "wf/tau/vendor").glob("*")) if p.is_file()},
           "port_sha256": hashlib.sha256((ROOT / "wf/tau/retail.py").read_bytes()).hexdigest(),
           "reasons": dict(reasons), "pairs_one_per_order": len(pairs), "users_one_per_order": len(byu),
           "pairs_cap3_per_user": len(sel), "users": len({p["user"] for p in sel}),
           "by_family": dict(collections.Counter(p["family"] for p in sel)),
           "by_family_users": {f: len({p["user"] for p in sel if p["family"] == f}) for f in FAM},
           "decoy_available": sum(bool(p["decoy"]) for p in sel),
           "per_member": {k: {q: stats([m[q] for m in v]) for q in ("chars", "goal_mentions", "swap_mentions",
                                                                     "goal_recency_chars")} for k, v in M.items()},
           "mfail_minus_twin_counts": {q: dict(c) for q, c in diff.items()},
           "cue_auc_failure_vs_success": cues,
           "examples": [{"user": e["user"], "task": e["task"], "action": e["action"], "output": e["output"][:120]} for e in examples],
           "system_text": SYSTEM}
    if tokroot:
        from tokenizers import Tokenizer
        toks = {}
        for name, pat in (("qwen3-8b", "models--Qwen--Qwen3-8B"), ("olmo-2-7b", "models--allenai--OLMo-2-1124-7B-Instruct"),
                          ("mistral-7b", "models--mistralai--Mistral-7B-Instruct-v0.3")):
            f = next(tokroot.glob(f"**/{pat}/snapshots/*/tokenizer.json"), None)
            if f:
                toks[name] = Tokenizer.from_file(str(f))
        fixed = SYSTEM + "".join(turn(e["task"], e["hist"], e["action"]) + e["output"] for e in examples)
        TEMPLATE = 12 * 8  # chat-template tokens per message (generous), 8 messages
        res["tokens"] = {}
        for name, tk in toks.items():
            nf = len(tk.encode(fixed).ids)
            per = {k: [len(tk.encode(turn(TASK.format(p=p["goal"], o=p["order"]), p[k], p["A"], yn=True)).ids)
                       for p in sel] for k in ("twin", "mfail")}
            tot = [nf + TEMPLATE + max(a, b) for a, b in zip(per["twin"], per["mfail"])]
            res["tokens"][name] = {"system_plus_examples": nf, "item_turn": {k: stats(v) for k, v in per.items()},
                                   "total_with_template_allowance": stats(tot),
                                   "pairs_over_4064": sum(t > 4064 for t in tot)}
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("input_sha256", "system_text", "examples")}, indent=1))


if __name__ == "__main__":
    main()
