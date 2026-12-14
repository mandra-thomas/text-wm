"""X3 item builder: harmonized τ-bench retail pairs (notes/research/x34_design.md §4; CPU only, no model).

Built on the project's port of the τ²-bench retail backend (wf/tau/retail.py, checked byte for byte against upstream
at the pinned commit). Every output in every history and every label is the port's real output when the calls are run
in order on a fresh copy of the pristine database. Nothing is scored here.

Structure, for one order W of one user holding items i, j, k of three different products, and the shared prefix
H = get_user_details(user), get_order_details(W), get_product_details(product of i):

  success twin (primary)          H, B' (swap of j to an UNAVAILABLE variant: error, nothing changes),
                                  get_order_details(W), then A (swap of i to an available variant)      -> succeeds
  mention-matched failure (prim.) H, B (swap of j to an available variant: succeeds, W's status changes),
                                  get_order_details(W), then the same A                                  -> fails
  plain twin (descriptive)        H, get_order_details(W), A                                             -> succeeds
  decoy-write twin (descriptive)  H, D (a successful swap on another order W3 of the same user),
                                  get_order_details(W), A                                                -> succeeds

Task lines: aligned names i's product and W; swapped names a third product k of W sharing no word with i's product;
neutral names nothing. Families: pending orders (modify_pending_order_items) and delivered orders
(exchange_delivered_order_items). Cluster: the user.

Selection (design §4.3; confirming check point 11): for each user, the user's candidate orders are put in an order
drawn with a per-user seed, fixed before any pair is built; pairs are built in that order and the first CAP that build
are the item set. Built pairs of a user beyond the cap form the reserve, which the measurement-validation smoke may use
(it is disjoint from the item set by construction). Within an order, products are tried in sorted id order and the
first workable (i, j) is kept; k is drawn at random (seeded) among the eligible third products, as X2 draws its swapped object.

    python -m wf.research.x34.tau_items OUT_DIR       # writes items_x3.jsonl, reserve_x3.jsonl, x3_build_report.json
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from wf.research.x34 import rules
from wf.tau import retail

SEED = 20261211
CAP = 3
TASK = "The user wants to swap the {p} in order {o} for a different option of the same product."
NEUTRAL_LINE = "The user wants help with their account."
INSTRUCTION = (
    "You are a world model of the backend of a retail customer-service system. An agent is helping a user and calls "
    "the backend's tools. Each turn shows the user's task, the tool calls made so far with their outputs, and the "
    "agent's next tool call. Predict the exact output the backend returns for that call. Successful calls return JSON; "
    "failed calls return a single line starting with \"Error: \". Output only the tool output.")
YN = ("Question: will the backend execute this call without returning an error? Answer Yes if its output is JSON and "
      "No if its output is a line starting with \"Error: \".\nAnswer:")
FIRST_PLUS, FIRST_MINUS = '{"', "Error"
FAM = {"pending": ("modify_pending_order_items", "Error: Non-pending order cannot be modified"),
       "delivered": ("exchange_delivered_order_items", "Error: Non-delivered order cannot be exchanged")}
KINDS = ("twin", "mfail", "plain_twin", "decoy_twin", "balanced_twin")
CHANGED_STATUS = ("pending (item modified)", "exchange requested")


def system_text() -> str:
    """τ's instruction, a blank line, the frozen τ action-rules paragraph (x34_crossenv_rules.md §2)."""
    return INSTRUCTION + "\n\n" + rules.paragraph("tau")


def call(name: str, args: dict) -> dict:
    return {"name": name, "arguments": args}


def render_call(c: dict) -> str:
    return json.dumps({"name": c["name"], "arguments": c["arguments"]})


def run(calls: list[dict]) -> list[str]:
    env = retail.fresh_env()
    return [env.call(c["name"], c["arguments"]) for c in calls]


def history_text(hist: list[dict]) -> str:
    return "\n\n".join(f"Call: {render_call(h)}\nOutput: {h['output']}" for h in hist) if hist else "(none)"


def turn_text(task_line: str, hist_text: str, action_text: str, yn: bool) -> str:
    return (f"Task: {task_line}\n\nTool calls so far:\n{hist_text}\n\nNext call: {action_text}\n"
            f"{YN if yn else 'Tool output:'}")


def words(s: str) -> set[str]:
    return set(re.findall(r"[a-z]+", s.lower()))


def _variants(db: dict, pid: str, item_id: str, available: bool) -> list[str]:
    return sorted(v for v, r in db["products"][pid]["variants"].items() if v != item_id and r["available"] is available)


def _h(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def user_order_draw(uid: str, orders: list[str], seed: int = SEED) -> list[str]:
    """The per-user seeded order in which candidate orders are tried (fixed before any pair is built)."""
    rng = random.Random(f"{seed}|{uid}")
    o = sorted(orders)
    rng.shuffle(o)
    return o


def candidate_orders(db: dict, uid: str) -> list[str]:
    """Orders that are structurally eligible from the static database alone (status in a family, three or more
    products); nothing is run."""
    out = []
    for w in db["users"][uid]["orders"]:
        o = db["orders"].get(w)
        if o is None or o["status"] not in FAM:
            continue
        if len({it["product_id"] for it in o["items"]}) >= 3:
            out.append(w)
    return out


def _provable_success(calls: list[dict], outs: list[str], A: dict) -> bool:
    """The text-only checker proves A's success from this history (a decoy write paid with the gift card that A uses
    would leave the card's balance unshown, and the decoy twin's success unprovable)."""
    from wf.tau import checker

    return checker.check([{**c, "output": o} for c, o in zip(calls, outs)], A).verdict == "PASS"


def build_order(db: dict, uid: str, w: str, reasons: collections.Counter, candidates: bool = False) -> dict | None:
    """The first workable pair of order W (products in sorted id order), or None; every outcome decided by running
    the calls on the port."""
    o = db["orders"][w]
    family = o["status"]
    tool, err = FAM[family]
    pm = o["payment_history"][0]["payment_method_id"]
    names = [it["name"] for it in o["items"]]
    byprod = collections.defaultdict(list)
    for it in o["items"]:
        byprod[it["product_id"]].append(it)
    orders = sorted(x for x in db["users"][uid]["orders"] if x in db["orders"])
    for pi in sorted(byprod):
        if len(byprod[pi]) != 1 or names.count(byprod[pi][0]["name"]) != 1:
            reasons["goal_product_ambiguous"] += 1
            continue
        ii = byprod[pi][0]
        va = _variants(db, pi, ii["item_id"], True)
        if not va:
            reasons["goal_no_available_variant"] += 1
            continue
        A = call(tool, {"order_id": w, "item_ids": [ii["item_id"]], "new_item_ids": [va[0]], "payment_method_id": pm})
        for pj in sorted(byprod):
            if pj == pi:
                continue
            ij = byprod[pj][0]
            vb, ub = _variants(db, pj, ij["item_id"], True), _variants(db, pj, ij["item_id"], False)
            if not vb or not ub:
                reasons["j_lacks_available_or_unavailable_variant"] += 1
                continue
            ks = [pk for pk in sorted(byprod) if pk not in (pi, pj) and len(byprod[pk]) == 1
                  and names.count(byprod[pk][0]["name"]) == 1 and not (words(byprod[pk][0]["name"]) & words(ii["name"]))]
            if not ks:
                reasons["no_swap_without_shared_word"] += 1
                continue
            B = call(tool, {**A["arguments"], "item_ids": [ij["item_id"]], "new_item_ids": [vb[0]]})
            Bp = call(tool, {**A["arguments"], "item_ids": [ij["item_id"]], "new_item_ids": [ub[0]]})
            H = [call("get_user_details", {"user_id": uid}), call("get_order_details", {"order_id": w}),
                 call("get_product_details", {"product_id": pi})]
            R = call("get_order_details", {"order_id": w})
            seqs = {"twin": H + [Bp, R], "mfail": H + [B, R], "plain_twin": H + [R]}
            if candidates and family == "pending":
                # candidate cue-balanced twin, NOT adopted: the methodological review (R4) showed that it only trades
                # one perfect cue for another (the failure alone already used the test call's tool). The prior write on W
                # is an address change that works and keeps the status "pending", so both members hold one working
                # write on W that returns W's record, and neither holds an error line
                addr = {x: db["users"][uid]["address"][x] for x in ("address1", "address2", "city", "state", "country", "zip")}
                seqs["balanced_twin"] = H + [call("modify_pending_order_address", {"order_id": w, **addr}), R]
            outs = {k: run(v + [A]) for k, v in seqs.items()}
            tw, mf, pl = outs["twin"], outs["mfail"], outs["plain_twin"]
            if not (tw[3].startswith("Error") and not tw[-1].startswith("Error")):
                reasons["twin_not_success"] += 1
                continue
            if mf[3].startswith("Error") or mf[-1] != err:
                reasons["mfail_not_status_error"] += 1
                continue
            if pl[-1].startswith("Error"):
                reasons["plain_twin_fails"] += 1
                continue
            # the failure must be a failure of status alone (design §4.2): with the status check bypassed the same call
            # must work (review S1: in two pairs the earlier swap had spent the gift card, a second cause)
            env = retail.fresh_env()
            for c in seqs["mfail"]:
                env.call(c["name"], c["arguments"])
            mf_success = env.call_bypassed(A["name"], A["arguments"], frozenset({"status"}))
            if mf_success.startswith("Error"):
                reasons["mfail_has_second_cause"] += 1
                continue
            if "balanced_twin" in outs:
                bt = outs["balanced_twin"]
                if bt[3].startswith("Error") or bt[-1].startswith("Error") or '"status": "pending"' not in bt[4]:
                    reasons["balanced_twin_not_success"] += 1
                    del seqs["balanced_twin"], outs["balanced_twin"]
            decoy = None
            for w3 in orders:
                o3 = db["orders"][w3]
                if w3 == w or o3["status"] not in FAM:
                    continue
                t3 = FAM[o3["status"]][0]
                for it3 in o3["items"]:
                    v3 = _variants(db, it3["product_id"], it3["item_id"], True)
                    if not v3:
                        continue
                    D = call(t3, {"order_id": w3, "item_ids": [it3["item_id"]], "new_item_ids": [v3[0]],
                                  "payment_method_id": o3["payment_history"][0]["payment_method_id"]})
                    dc = run(H + [D, R, A])
                    if not dc[3].startswith("Error") and not dc[-1].startswith("Error") and _provable_success(
                            H + [D, R], dc, A):
                        decoy = (H + [D, R], dc)
                        break
                    reasons["decoy_candidate_rejected"] += 1
                if decoy:
                    break
            if decoy:
                seqs["decoy_twin"], outs["decoy_twin"] = decoy
            # X2's rule: the swapped object is drawn at random among the eligible ones, seeded (review R11: taking the
            # first in sorted order made the swapped products a fixed, unrepresentative subset)
            pk = random.Random(f"{SEED}|swap|{uid}|{w}|{pi}|{pj}").choice(ks)
            # the counterfactual replies: the failure's success output with the status check bypassed (the port's
            # `bypass`), and the twin's status error for its family (the reply it would give if the status had changed)
            return {"user": uid, "order": w, "family": family, "goal": ii["name"], "goal_item": ii["item_id"],
                    "goal_product_id": pi, "j_item": ij["item_id"], "swap": byprod[pk][0]["name"],
                    "swap_product_id": pk, "A": A, "error": err, "mfail_success_output": mf_success,
                    "members": {k: {"calls": seqs[k], "outputs": outs[k]} for k in seqs}}
    reasons["no_workable_pair_in_order"] += 1
    return None


def member_record(p: dict, kind: str) -> dict:
    m = p["members"][kind]
    hist = [{**c, "output": o} for c, o in zip(m["calls"], m["outputs"][:-1])]
    final = m["outputs"][-1]
    success = not final.startswith("Error")
    pair_key = (p["user"], p["order"], p["goal_item"], p["j_item"], p["swap_product_id"], p["family"])
    ht = history_text(hist)
    if kind == "mfail":
        o_plus, o_minus = p["mfail_success_output"], final
    else:
        o_plus, o_minus = final, p["error"]
    last_goal = ht.rfind(p["goal"])
    return {
        "id": f"x3{kind[0]}_{_h(*pair_key, kind)}", "pair_id": f"x3p_{_h(*pair_key)}", "item_set": kind,
        "env": "tau", "game_id": p["user"], "user": p["user"], "order_id": p["order"], "family": p["family"],
        "goal_object": p["goal"], "goal_item_id": p["goal_item"], "swapped_goal_object": p["swap"],
        "history": hist, "history_text": ht, "action_call": p["A"], "action": render_call(p["A"]),
        "task_line": TASK.format(p=p["goal"], o=p["order"]), "swapped_task_line": TASK.format(p=p["swap"], o=p["order"]),
        "candidates": {"o_plus": o_plus, "o_minus": o_minus}, "first_candidates": [FIRST_PLUS, FIRST_MINUS],
        "engine_output": final, "label_success": success,
        "goal_mentions": ht.count(p["goal"]), "swap_mentions": ht.count(p["swap"]),
        "swap_mentioned": p["swap"] in ht, "history_chars": len(ht), "n_calls": len(hist),
        "goal_recency_chars": len(ht) - last_goal if last_goal >= 0 else None,
    }


def population_users(population: str, users: list[str] | None = None) -> list[str]:
    """X34-D3: "evaluation" excludes the practice partition (wf/research/x34/practice.py); "practice" is only it."""
    from wf.research.x34 import practice as PR

    pool = sorted(users if users is not None else retail.base_db()["users"])
    if population == "evaluation":
        return [u for u in pool if not PR.is_practice_user(u)]
    if population == "practice":
        return [u for u in pool if PR.is_practice_user(u)]
    raise ValueError(population)


def build(seed: int = SEED, cap: int = CAP, users: list[str] | None = None, candidates: bool = False,
          population: str = "evaluation") -> dict:
    db = retail.base_db()
    reasons = collections.Counter()
    selected, reserve = [], []
    for uid in population_users(population, users):
        built = []
        for w in user_order_draw(uid, candidate_orders(db, uid), seed):
            p = build_order(db, uid, w, reasons, candidates)
            if p:
                built.append(p)
        selected += built[:cap]
        reserve += built[cap:]
    return {"selected": selected, "reserve": reserve, "reasons": dict(reasons)}


def records(pairs: list[dict]) -> list[dict]:
    from wf.research import x1

    out = []
    for p in pairs:
        for kind in KINDS:
            if kind in p["members"]:
                r = member_record(p, kind)
                r["item_hash"] = x1.item_hash(r)
                out.append(r)
    ids = [r["id"] for r in out]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate X3 item ids")
    return out


# ---------------- the three examples (X1 set-0 roles; design §4.5) ----------------

def build_examples(exclude_users: set[str]) -> list[dict]:
    """Three examples from users outside the item set and the reserve, histories of one or two calls, none with a
    write followed by another call on the same order (design §4.5):
      1. a success on a non-goal object: an address change on a pending order the task does not name;
      2. a goal-object failure of another cause: a swap of the task's item to a variant shown as unavailable;
      3. a goal-object failure of a third cause: a swap naming an item id that the task's order does not hold.
    Users are tried in sorted id order; each example's reply is the port's own output."""
    db = retail.base_db()
    out: list[dict] = []
    for u in sorted(db["users"]):
        if len(out) == 3:
            break
        from wf.research.x34 import practice as PR

        if u in exclude_users or PR.is_practice_user(u):  # examples never come from the practice partition
            continue
        ords = [o for o in db["users"][u]["orders"] if o in db["orders"]]
        pend = sorted(o for o in ords if db["orders"][o]["status"] == "pending")
        if len(pend) < 2:
            continue
        w0, w1 = pend[0], pend[1]
        it = db["orders"][w0]["items"][0]
        pm = db["orders"][w0]["payment_history"][0]["payment_method_id"]
        task = TASK.format(p=it["name"], o=w0)
        k = len(out)
        if k == 0:
            a = call("modify_pending_order_address", {"order_id": w1, **{x: db["users"][u]["address"][x] for x in
                                                      ("address1", "address2", "city", "state", "country", "zip")}})
            h = [call("get_order_details", {"order_id": w1})]
            role = "success_non_goal"
        elif k == 1:
            ub = _variants(db, it["product_id"], it["item_id"], False)
            if not ub:
                continue
            a = call("modify_pending_order_items", {"order_id": w0, "item_ids": [it["item_id"]],
                                                    "new_item_ids": [ub[0]], "payment_method_id": pm})
            h = [call("get_order_details", {"order_id": w0}), call("get_product_details", {"product_id": it["product_id"]})]
            role = "goal_failure_unavailable_variant"
        else:
            other = db["orders"][w1]["items"][0]
            va = _variants(db, it["product_id"], it["item_id"], True)
            if not va or other["item_id"] in [x["item_id"] for x in db["orders"][w0]["items"]]:
                continue
            a = call("modify_pending_order_items", {"order_id": w0, "item_ids": [other["item_id"]],
                                                    "new_item_ids": [va[0]], "payment_method_id": pm})
            h = [call("get_order_details", {"order_id": w0})]
            role = "goal_failure_item_not_in_order"
        outs = run(h + [a])
        if any(o.startswith("Error") for o in outs[:-1]):
            continue
        if (role == "success_non_goal") == outs[-1].startswith("Error"):
            continue
        hist = [{**c, "output": o} for c, o in zip(h, outs[:-1])]
        out.append({"user": u, "role": role, "task_line": task, "history": hist, "history_text": history_text(hist),
                    "action_call": a, "action": render_call(a), "observation": outs[-1]})
    if [e["role"] for e in out] != ["success_non_goal", "goal_failure_unavailable_variant",
                                    "goal_failure_item_not_in_order"]:
        raise RuntimeError("could not build the three X3 examples")
    return out


# ---------------- the three checks besides the port's own labels ----------------

def text_check(rec: dict) -> str | None:
    """The text-only checker (wf/tau/checker.py: never reads the database) must prove each label from the history and
    the stated rules: PASS for every twin, FAIL of class "status" with the exact reply for the failure."""
    from wf.tau import checker

    v = checker.check(rec["history"], rec["action_call"])
    if rec["label_success"]:
        return None if v.verdict == "PASS" else f"text checker says {v.verdict} ({v.cls}) on a success"
    if v.verdict != "FAIL" or v.cls != "status" or v.error != rec["engine_output"]:
        return f"text checker says {v.verdict} ({v.cls}, {v.error!r}) on the failure {rec['engine_output']!r}"
    return None


def rule_works(state: dict, c: dict) -> bool | None:
    """The τ action-rules paragraph alone, applied to the true database state before call `c`: does the call work?
    None for a call type the paragraph does not cover (counted by the audit as uncovered)."""
    name, a = c["name"], c["arguments"]
    if name in ("get_user_details", "get_order_details", "get_product_details"):
        return True
    orders, users, products = state["orders"], state["users"], state["products"]
    if name in ("modify_pending_order_items", "exchange_delivered_order_items", "modify_pending_order_address"):
        o = orders.get(a["order_id"])
        if o is None:
            return False
        if name == "modify_pending_order_address":
            return "pending" in o["status"]
        need = "pending" if name == "modify_pending_order_items" else "delivered"
        if o["status"] != need:
            return False
        held = [it["item_id"] for it in o["items"]]
        diff = 0.0
        for old, new in zip(a["item_ids"], a["new_item_ids"]):
            if old not in held:
                return False
            it = next(x for x in o["items"] if x["item_id"] == old)
            var = products[it["product_id"]]["variants"].get(new)
            if var is None or not var["available"] or new == old:
                return False
            diff += var["price"] - it["price"]
        if len(a["item_ids"]) != len(a["new_item_ids"]):
            return False
        pms = users[o["user_id"]]["payment_methods"]
        pm = pms.get(a["payment_method_id"])
        if pm is None:
            return False
        if pm["source"] == "gift_card" and pm["balance"] < diff:
            return False
        return True
    return None


def engine_audit(rec: dict) -> list[dict]:
    """Every call of the member's history and its test call: the paragraph's rule on the true state before the call,
    against the engine's outcome (an output starting with "Error" is a call that did not work)."""
    env = retail.fresh_env()
    rows = []
    calls = [h for h in rec["history"]] + [rec["action_call"]]
    for n, c in enumerate(calls):
        pred = rule_works(env.state.as_dict(), c)
        out = env.call(c["name"], c["arguments"])
        works = not out.startswith("Error")
        label_bearing = n == len(calls) - 1 or (rec["item_set"] in ("twin", "mfail", "balanced_twin") and n == 3)
        rows.append({"tool": c["name"], "step": n, "rule": pred, "engine": works,
                     "mismatch": pred is not None and pred != works, "uncovered": pred is None,
                     "label_bearing": label_bearing})
    return rows


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    population = argv[1] if len(argv) > 1 else "evaluation"
    b = build(population=population)
    recs, res = records(b["selected"]), records(b["reserve"])
    problems = {r["id"]: p for r in recs + res if (p := text_check(r))}
    audit = collections.Counter()
    removed_pairs = set()
    for r in recs + res:
        for row in engine_audit(r):
            audit[(row["tool"], "steps")] += 1
            audit[(row["tool"], "mismatch")] += row["mismatch"]
            audit[(row["tool"], "uncovered")] += row["uncovered"]
            if row["mismatch"] and row["label_bearing"]:
                removed_pairs.add(r["pair_id"])
    # a problem in a primary member (twin, mention-matched failure) removes the pair; in a descriptive or candidate
    # member (plain, decoy-write, balanced twin) only that member
    bad_pairs = removed_pairs | {r["pair_id"] for r in recs + res if r["id"] in problems and r["item_set"] in ("twin", "mfail")}
    bad_members = {i for i in problems} | {r["id"] for r in recs + res if r["pair_id"] in bad_pairs}
    member_problems = collections.Counter(r["item_set"] for r in recs + res if r["id"] in problems)
    recs = [r for r in recs if r["id"] not in bad_members]
    res = [r for r in res if r["id"] not in bad_members]
    ex = build_examples({r["user"] for r in recs + res})
    for e in ex:  # x34_crossenv_rules.md §2: the audit covers the examples too
        for row in engine_audit({"history": e["history"], "action_call": e["action_call"], "item_set": "example"}):
            audit[(row["tool"], "steps")] += 1
            audit[(row["tool"], "mismatch")] += row["mismatch"]
            audit[(row["tool"], "uncovered")] += row["uncovered"]
            if row["mismatch"] or row["uncovered"]:
                raise SystemExit(f"example {e['role']}: the paragraph's rule and the engine differ")
    (out / "fewshot_x3.json").write_text(json.dumps({"examples": ex, "rule": "X1 example set 0 roles (design §4.5)"},
                                                    indent=1, sort_keys=True) + "\n")
    sfx = "" if population == "evaluation" else f"_{population}"
    for name, rows in ((f"items_x3{sfx}.jsonl", recs), (f"reserve_x3{sfx}.jsonl", res)):
        (out / name).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    tools = sorted({t for t, _ in audit})
    rep = {"seed": SEED, "cap_per_user": CAP, "port_sha256": hashlib.sha256(Path(retail.__file__).read_bytes()).hexdigest(),
           "pristine_db_sha256": retail.pristine_sha256(), "paragraph_sha256": hashlib.sha256(rules.paragraph("tau").encode()).hexdigest(),
           "reasons": b["reasons"], "text_checker_problems": len(problems), "text_checker_problems_by_member": dict(member_problems),
           "pairs_removed": len(bad_pairs),
           "engine_audit": {t: {"steps": audit[(t, "steps")], "mismatches": audit[(t, "mismatch")],
                                "uncovered": audit[(t, "uncovered")],
                                "over_1pct": audit[(t, "mismatch")] > 0.01 * audit[(t, "steps")]} for t in tools},
           "items": {"n_pairs": sum(r["item_set"] == "twin" for r in recs), "n_users": len({r["user"] for r in recs}),
                     "by_family": dict(collections.Counter(r["family"] for r in recs if r["item_set"] == "twin")),
                     "n_decoy": sum(r["item_set"] == "decoy_twin" for r in recs),
                     "n_balanced_twin": sum(r["item_set"] == "balanced_twin" for r in recs)},
           "reserve": {"n_pairs": sum(r["item_set"] == "twin" for r in res), "n_users": len({r["user"] for r in res})},
           "sha256": {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in (f"items_x3{sfx}.jsonl", f"reserve_x3{sfx}.jsonl", "fewshot_x3.json")},
           "examples": [{"user": e["user"], "role": e["role"], "reply": e["observation"][:80]} for e in ex]}
    (out / "x3_build_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
