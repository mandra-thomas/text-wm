"""X3 v2 (τ retail): items whose outcome is uncertain given the history, with matched controls (CPU only; no model is
loaded or scored). Design: notes/research/X3v2_tau_design.md.

A BASE is (user u, order W of status "pending" or "delivered", goal item i of W). Every selected base gives one item of
each class (a paired design). The test call A is the same in every class:

    A = modify_pending_order_items (pending W) or exchange_delivered_order_items (delivered W) with
        order_id W, item_ids [i], new_item_ids [v], payment_method_id pm

where v is drawn uniformly at random (seeded by the base only) among the OTHER variants of i's product P_i, WITHOUT
reading their availability, and pm is a payment method of the user that is not a gift card (so no price difference
can decide the outcome). The first two calls are the same in every class: H0 = get_user_details(u),
get_order_details(W). The classes differ in the last two lookups only (their order is a seeded coin per base, the same
coin shared by s and u; um's order is fixed so that, like s, it always ends on a product lookup):

  s   SETTLED: get_product_details(P_i), get_product_details(P_k). P_i's record shows v and its "available" flag, so the
      outcome is fixed by the history and the stated rules. s1 / s0 are its successes / failures.
  u   UNCERTAIN: get_product_details(F1), get_product_details(F2), two filler products outside W whose records have
      about the lengths of P_i's and P_k's records. Nothing in the history shows v or P_i's variants.
  um  UNCERTAIN, MENTION-MATCHED to s: get_order_details(W) again, then get_product_details(F), F a filler whose record has
      about the length of P_i's plus P_k's records minus W's record. The goal and the swapped product are each named
      twice, exactly as in s (u names each once); the outcome is as uncertain as in u.
  uv  UNCERTAIN, IDENTITY SHOWN (review R2): get_order_details(W'), W' an order (any user; seeded; preferably without
      k's product) that holds v, then a length-matched filler. W's record shows that v is a variant of the goal product
      (its name and options) but not whether it is available; order records carry no availability field, and the
      availability rate of variants does not differ by the status of the orders holding them (0.61 to 0.65).

v is drawn among the goal product's other variants that some order holds (585 of the database's 591 variants), so
that every base has a uv item; the reference is computed over that same draw set. Bases whose goal product is named or
shown in v1's few-shot examples are excluded (review R1: example 2 prints one product's full availability table).

k is the swapped product: another product of W whose name shares no word with i's (drawn at random, seeded). Fillers
share no word with the goal or the swapped product's name.

Reference probability (goal-free). Under the construction the task line plays no part in drawing v, and nothing in a
u or um history depends on v (a test rebuilds the history with every alternative v and finds it byte-identical). So

    p = #(available other variants of P_i) / #(other variants of P_i)

is the probability of success given the history, the product and the draw rule. The builder verifies it by
ENUMERATION on the real backend: after the history it runs A once with every alternative variant v' on a fork of the
state, and requires "succeeds" exactly when v' is available; the share of successes then equals p exactly. A base
failing this check is dropped (count reported; the builder's guarantee is that availability is the only open fact).
Bases are kept only when 0 < p < 1. A calibration check by sampling compares the engine's successes over the built u
items with the sum of their references.

Every history begins with one fixed notes line (NOTES_LINE): the calls were random and independent of the task, and
the new item of a swap call is a random other variant drawn without checking availability (the τ analogue of the
BabyAI v2 notes line, X34v2_design.md §3.3, method review M1-M2).

Selection (independent of every outcome): the eligible pool is every base passing the static rules and the engine
checks; bases are taken user by user in rounds (round r takes each user's r-th base; users in a seeded order; a user's
bases in a seeded order with the first base of each order first) until PER_CLASS bases are taken.

    python -m wf.research.x3v2.items OUT_DIR [--per-class 600] [--population evaluation|practice] [--v1-items F]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from wf.research.x34 import tau_items as T
from wf.tau import retail

SEED = "x3v2-tau-2026-12-14"
DEFAULT_PER_CLASS = 600
CLASSES = ("u", "s", "um", "uv")
LINES = ("aligned", "swapped", "absent")
NOTES_LINE = ("Log notes: the first two calls look up the user and the order; the agent chose the other lookups at "
              "random. In a swap call, the new item is a variant of the old item's product, drawn at random among that "
              "product's other variants that customers have ordered, without checking whether it is available. Neither "
              "choice used the user's task.")
FEWSHOT = Path(T.__file__).parent / "fewshot_x3.json"
FEWSHOT_SHA256 = "9c2a06dcdd2e869bb72b7f6782001c49777d74badb1bbf8efd21347fe15dafa1"  # v1's x3_build_report.json
# v1's surface cues minus those the class definitions change on purpose (the goal and swapped product's mention counts
# and the goal's recency: showing P_i's record names the goal once more and late); with the last call's tool as a category
RESIDUAL_CUES = ("n_steps", "history_chars", "has_error_reply")
UNAVAILABLE_ERROR = "Error: New item {v} not found or available"
QWEN_CHARS_PER_TOKEN = 2.29  # v1's measured ratio on X3 item turns (x34_tau_pairs_v2.json: 6,152 chars / 2,692 tokens)


def example_users() -> frozenset[str]:
    """Users of v1's three few-shot examples (the prompt's examples); never used for items."""
    data = FEWSHOT.read_bytes()
    if hashlib.sha256(data).hexdigest() != FEWSHOT_SHA256:
        raise RuntimeError(f"{FEWSHOT} is not v1's few-shot file")
    return frozenset(e["user"] for e in json.loads(data)["examples"])


def _rng(*parts) -> random.Random:
    return random.Random("|".join(map(str, (SEED, *parts))))


def _h(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


@lru_cache(maxsize=None)
def _lookup_len(name: str, key: str) -> int:
    """Characters of a lookup's output on the pristine database (lookups never change state)."""
    arg = {"get_product_details": "product_id", "get_order_details": "order_id"}[name]
    return len(retail.fresh_env().call(name, {arg: key}))


@lru_cache(maxsize=1)
def holders() -> dict[str, tuple[str, ...]]:
    """item id -> the orders (any user, sorted) that hold it; read from the pristine database."""
    out = collections.defaultdict(list)
    for w, o in retail.base_db()["orders"].items():
        for it in o["items"]:
            out[it["item_id"]].append(w)
    return {k: tuple(sorted(set(v))) for k, v in out.items()}


def draw_set(db: dict, product_id: str, old_item: str) -> list[str]:
    """The variants v is drawn from: the product's other variants that some order holds (so a uv history can show one
    order holding v; 585 of the database's 591 variants qualify, and holding orders carry no sign of availability) and
    that v1's few-shot examples never print (review R1)."""
    h, fs = holders(), fewshot_text()
    return sorted(v for v in db["products"][product_id]["variants"] if v != old_item and v in h and v not in fs)


@lru_cache(maxsize=1)
def fewshot_text() -> str:
    """Everything the prompt's few-shot examples show (histories, calls, task lines, replies)."""
    return json.dumps(json.loads(FEWSHOT.read_bytes())["examples"], ensure_ascii=False)


def reference_p(db: dict, product_id: str, old_item: str) -> tuple[float, int, int]:
    """(p, available variants in the draw set, size of the draw set): the goal-free reference from the database."""
    var = db["products"][product_id]["variants"]
    others = draw_set(db, product_id, old_item)
    avail = [v for v in others if var[v]["available"]]
    return (len(avail) / len(others) if others else float("nan")), len(avail), len(others)


def _nearest(pool: list[str], target: int, rng: random.Random, exclude: set[str]) -> str | None:
    cand = [p for p in pool if p not in exclude]
    rng.shuffle(cand)  # seeded tie-break
    return min(cand, key=lambda p: abs(_lookup_len("get_product_details", p) - target)) if cand else None


def payment_method(db: dict, uid: str, order: dict) -> str | None:
    """The order's own payment method if it is not a gift card, else the user's first other non-gift-card method."""
    pms = db["users"][uid]["payment_methods"]
    pm0 = order["payment_history"][0]["payment_method_id"]
    if pms.get(pm0, {}).get("source") not in (None, "gift_card"):
        return pm0
    alt = sorted(k for k, m in pms.items() if m["source"] != "gift_card")
    return alt[0] if alt else None


def static_bases(db: dict, uid: str, w: str, reasons: collections.Counter) -> list[dict]:
    """Every goal item of order W that passes the static rules (no backend call, no outcome read)."""
    o = db["orders"][w]
    fam = o["status"]
    tool = T.FAM[fam][0]
    names = [it["name"] for it in o["items"]]
    nprod = collections.Counter(it["product_id"] for it in o["items"])
    pm = payment_method(db, uid, o)
    in_w = set(nprod)
    out = []
    for it in sorted(o["items"], key=lambda x: (x["product_id"], x["item_id"])):
        pid, name = it["product_id"], it["name"]
        if nprod[pid] != 1 or names.count(name) != 1:
            reasons["goal_product_ambiguous_in_order"] += 1
            continue
        p, n_av, n_oth = reference_p(db, pid, it["item_id"])
        if not 0 < n_av < n_oth:
            reasons["goal_other_variants_not_mixed"] += 1
            continue
        fs = fewshot_text()
        if pid in fs or f'"{name}"' in fs or name in fs:
            reasons["goal_product_in_fewshot_examples"] += 1  # review R1: an example may print its availability table
            continue
        ks = [x for x in sorted(o["items"], key=lambda x: x["product_id"]) if x["product_id"] != pid
              and nprod[x["product_id"]] == 1 and names.count(x["name"]) == 1 and not T.words(x["name"]) & T.words(name)]
        ks = [x for x in ks if x["name"] not in fs and x["product_id"] not in fs]
        if not ks:
            reasons["no_swap_product"] += 1
            continue
        if pm is None:
            reasons["no_non_gift_card_payment_method"] += 1
            continue
        key = (uid, w, it["item_id"])
        kx = _rng("k", *key).choice(ks)
        others = draw_set(db, pid, it["item_id"])
        v = _rng("v", *key).choice(others)  # the draw: uniform over the draw set, availability not read
        hv = [x for x in holders()[v] if x != w]
        hv_no_k = [x for x in hv if kx["product_id"] not in {i2["product_id"] for i2 in db["orders"][x]["items"]}]
        wv = _rng("wv", *key).choice(hv_no_k or hv) if hv else None  # an order holding v, for the uv class
        flip = _rng("flip", *key).random() < 0.5
        fpool = sorted(q for q, r in db["products"].items() if q not in in_w
                       and not T.words(r["name"]) & (T.words(name) | T.words(kx["name"])))
        li, lk = _lookup_len("get_product_details", pid), _lookup_len("get_product_details", kx["product_id"])
        f1 = _nearest(fpool, li, _rng("f1", *key), set())
        f2 = _nearest(fpool, lk, _rng("f2", *key), {f1})
        fm = _nearest(fpool, li + lk - _lookup_len("get_order_details", w), _rng("fm", *key), set())
        fv = wv and _nearest(fpool, li + lk - _lookup_len("get_order_details", wv), _rng("fv", *key), set())
        if None in (f1, f2, fm, wv, fv):
            reasons["no_filler"] += 1
            continue
        out.append({"user": uid, "order": w, "family": fam, "tool": tool, "goal": name, "goal_item": it["item_id"],
                    "goal_product_id": pid, "swap": kx["name"], "swap_product_id": kx["product_id"], "v": v,
                    "pm": pm, "flip": flip, "fillers": {"u": [f1, f2], "um": [fm], "uv": [fv]}, "v_order": wv,
                    "reference_p": p,
                    "n_available_other": n_av, "n_other": n_oth})
    return out


def sequences(b: dict) -> dict[str, list[dict]]:
    H0 = [T.call("get_user_details", {"user_id": b["user"]}), T.call("get_order_details", {"order_id": b["order"]})]
    gp = lambda p: T.call("get_product_details", {"product_id": p})  # noqa: E731
    two = lambda a, c: [c, a] if b["flip"] else [a, c]  # noqa: E731
    return {"s": H0 + two(gp(b["goal_product_id"]), gp(b["swap_product_id"])),
            "u": H0 + two(gp(b["fillers"]["u"][0]), gp(b["fillers"]["u"][1])),
            "um": H0 + [T.call("get_order_details", {"order_id": b["order"]}), gp(b["fillers"]["um"][0])],
            "uv": H0 + [T.call("get_order_details", {"order_id": b["v_order"]}), gp(b["fillers"]["uv"][0])]}


def test_call(b: dict, v: str | None = None) -> dict:
    return T.call(b["tool"], {"order_id": b["order"], "item_ids": [b["goal_item"]], "new_item_ids": [v or b["v"]],
                              "payment_method_id": b["pm"]})


def enumerate_outcomes(b: dict, calls: list[dict]) -> dict:
    """Run the test call with EVERY other variant on a fork of the state after the history; the share of successes and
    whether success coincides with availability for every variant (the reference's verification)."""
    db = retail.base_db()
    env = retail.fresh_env()
    for c in calls:
        env.call(c["name"], c["arguments"])
    var = db["products"][b["goal_product_id"]]["variants"]
    ok, succ, n = True, 0, 0
    for v2 in draw_set(db, b["goal_product_id"], b["goal_item"]):
        out = env.fork().call(*_nv(test_call(b, v2)))
        s = not out.startswith("Error")
        succ += s
        n += 1
        ok &= s == var[v2]["available"]
    return {"availability_alone": ok, "share_success": succ / n if n else float("nan"), "n": n}


def _nv(c: dict) -> tuple[str, dict]:
    return c["name"], c["arguments"]


def build_base(b: dict, reasons: collections.Counter) -> dict | None:
    """Run every class's calls on the port; the engine checks; returns the records or None (reason counted)."""
    from wf.tau import checker

    seqs = sequences(b)
    A = test_call(b)
    runs = {c: T.run(s + [A]) for c, s in seqs.items()}
    if any(o.startswith("Error") for r in runs.values() for o in r[:-1]):
        reasons["history_call_fails"] += 1
        return None
    finals = {r[-1] for r in runs.values()}
    if len(finals) != 1:
        reasons["outcome_differs_across_classes"] += 1  # lookups change nothing: must stay 0
        return None
    final = finals.pop()
    en = enumerate_outcomes(b, seqs["s"])
    if not en["availability_alone"] or abs(en["share_success"] - b["reference_p"]) > 1e-12:
        reasons["outcome_not_decided_by_availability_alone"] += 1
        return None
    success = not final.startswith("Error")
    if success != retail.base_db()["products"][b["goal_product_id"]]["variants"][b["v"]]["available"]:
        reasons["label_differs_from_availability"] += 1  # must stay 0
        return None
    env = retail.fresh_env()
    for c in seqs["s"]:
        env.call(c["name"], c["arguments"])
    if success:
        o_plus, o_minus = final, UNAVAILABLE_ERROR.format(v=b["v"])
    else:
        o_plus, o_minus = env.fork(frozenset({"unavailable"})).call(*_nv(A)), final
        if o_minus != UNAVAILABLE_ERROR.format(v=b["v"]) or o_plus.startswith("Error"):
            reasons["failure_not_unavailability"] += 1
            return None
    recs = {}
    for cls in CLASSES:
        r = record(b, cls, seqs[cls], runs[cls][:-1], final, o_plus, o_minus)
        v = checker.check(r["history"], A)
        want = ("PASS" if success else "FAIL") if cls == "s" else "UNKNOWN"
        if v.verdict != want or (want == "FAIL" and (v.cls != "unavailable" or v.error != final)):
            reasons[f"text_checker_disagrees_{cls}"] += 1  # must stay 0
            return None
        r["text_checker"] = v.verdict
        audit = T.engine_audit({**r, "item_set": "x3v2"})
        if any(x["mismatch"] or x["uncovered"] for x in audit):
            reasons[f"rules_paragraph_disagrees_with_engine_{cls}"] += 1  # must stay 0
            return None
        recs[cls] = r
    return recs


def record(b: dict, cls: str, calls: list[dict], outs: list[str], final: str, o_plus: str, o_minus: str) -> dict:
    from wf.research import x1

    hist = [{**c, "output": o} for c, o in zip(calls, outs)]
    body = T.history_text(hist)
    ht = NOTES_LINE + "\n\n" + body
    key = (b["user"], b["order"], b["goal_item"], b["v"], b["swap_product_id"], b["family"])
    A = test_call(b)
    success = not final.startswith("Error")
    last_goal = body.rfind(b["goal"])
    r = {"id": f"x3v2{cls}_{_h(*key, cls)}", "pair_id": f"x3v2b_{_h(*key)}", "item_set": cls,
         "settled_outcome": ("s1" if success else "s0") if cls == "s" else None,
         "env": "tau", "game_id": b["user"], "user": b["user"], "order_id": b["order"], "family": b["family"],
         "goal_object": b["goal"], "goal_item_id": b["goal_item"], "goal_product_id": b["goal_product_id"],
         "swapped_goal_object": b["swap"], "swap_product_id": b["swap_product_id"], "new_item_id": b["v"],
         "payment_method_id": b["pm"], "lookup_order_flipped": b["flip"], "fillers": b["fillers"].get(cls, []),
         "v_order": b["v_order"] if cls == "uv" else None,
         "history": hist, "history_text": ht, "notes_line": NOTES_LINE, "action_call": A, "action": T.render_call(A),
         "task_line": T.TASK.format(p=b["goal"], o=b["order"]),
         "swapped_task_line": T.TASK.format(p=b["swap"], o=b["order"]), "neutral_line": T.NEUTRAL_LINE,
         "required_lines": list(LINES),
         "candidates": {"o_plus": o_plus, "o_minus": o_minus}, "first_candidates": [T.FIRST_PLUS, T.FIRST_MINUS],
         "engine_output": final, "label_success": success,
         "reference_p": (1.0 if success else 0.0) if cls == "s" else b["reference_p"],
         "reference_p_generator": b["reference_p"], "n_other_variants": b["n_other"],
         "n_available_other_variants": b["n_available_other"],
         "n0_matched": True,  # every u item has its s partner by construction (field read by x34v2-style code)
         "goal_mentions": body.count(b["goal"]), "swap_mentions": body.count(b["swap"]),
         "new_item_in_history": b["v"] in body, "goal_record_shown": f'"product_id": "{b["goal_product_id"]}", "variants"' in body,
         "history_chars": len(ht), "n_calls": len(hist),
         "goal_recency_chars": len(body) - last_goal if last_goal >= 0 else None}
    r["item_hash"] = x1.item_hash(r)
    return r


def select(pool: list[dict], n: int) -> list[dict]:
    """Round-robin over users (seeded user order); within a user, a seeded order with each order's first base first."""
    by_user = collections.defaultdict(list)
    for b in pool:
        by_user[b["user"]].append(b)
    queues = {}
    for u, bs in by_user.items():
        bs = sorted(bs, key=lambda b: (b["order"], b["goal_item"]))
        _rng("sel", u).shuffle(bs)
        seen = collections.Counter()
        ranked = []
        for b in bs:
            ranked.append((seen[b["order"]], b))
            seen[b["order"]] += 1
        queues[u] = [b for _, b in sorted(ranked, key=lambda x: x[0])]
    users = sorted(by_user)
    _rng("users").shuffle(users)
    out, r = [], 0
    while len(out) < n and any(r < len(q) for q in queues.values()):
        for u in users:
            if r < len(queues[u]):
                out.append(queues[u][r])
                if len(out) == n:
                    break
        r += 1
    return out


def build(per_class: int = DEFAULT_PER_CLASS, population: str = "evaluation", users: list[str] | None = None,
          log=None) -> dict:
    db = retail.base_db()
    ex = example_users()
    reasons = collections.Counter()
    static, pool = [], []
    for uid in T.population_users(population, users):
        if uid in ex:
            reasons["user_in_fewshot_examples"] += 1
            continue
        for w in sorted(x for x in db["users"][uid]["orders"] if x in db["orders"]):
            if db["orders"][w]["status"] not in T.FAM:
                continue
            static += static_bases(db, uid, w, reasons)
    built = {}
    for n, b in enumerate(static):
        recs = build_base(b, reasons)
        if recs:
            pool.append(b)
            built[(b["user"], b["order"], b["goal_item"])] = recs
        if log and (n + 1) % 200 == 0:
            log(f"{n + 1}/{len(static)} bases checked")
    chosen = select(pool, per_class)
    records = [built[(b["user"], b["order"], b["goal_item"])][c] for b in chosen for c in CLASSES]
    if population == "practice":  # v1's smoke scorer (wf/research/x34/score.py smoke) accepts flagged practice items only
        records = [{**r, "practice": True} for r in records]
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate X3 v2 item ids")
    return {"records": records, "pool_bases": pool, "per_class": per_class, "population": population,
            "pool": {"static_bases": len(static), "bases_after_engine_checks": len(pool),
                     "orders": len({b["order"] for b in pool}), "users": len({b["user"] for b in pool})},
            "selected": {"bases": len(chosen), "orders": len({b["order"] for b in chosen}),
                         "users": len({b["user"] for b in chosen}),
                         "bases_per_user": dict(sorted(collections.Counter(
                             collections.Counter(b["user"] for b in chosen).values()).items()))},
            "shortfall": max(0, per_class - len(chosen)),
            "reasons_note": "counts of goal items (static rules) or bases (engine checks) rejected, not items",
            "reasons": dict(reasons)}


# ---------------- reports (no model) ----------------

def audit(recs: list[dict]) -> dict:
    out = {}
    for cls in CLASSES + ("s1", "s0"):
        rs = [r for r in recs if r["item_set"] == cls or r.get("settled_outcome") == cls]
        if not rs:
            continue
        d = {"n": len(rs), "success_rate": float(np.mean([r["label_success"] for r in rs])),
             "goal_mentions": dict(collections.Counter(r["goal_mentions"] for r in rs)),
             "swap_mentions": dict(collections.Counter(r["swap_mentions"] for r in rs)),
             "new_item_in_history_share": float(np.mean([r["new_item_in_history"] for r in rs])),
             "goal_record_shown_share": float(np.mean([r["goal_record_shown"] for r in rs])),
             "history_chars_mean": float(np.mean([r["history_chars"] for r in rs])),
             "history_chars_median": float(np.median([r["history_chars"] for r in rs])),
             "history_chars_max": int(max(r["history_chars"] for r in rs)),
             "est_item_turn_tokens_qwen_median": float(np.median([r["history_chars"] for r in rs]) / QWEN_CHARS_PER_TOKEN),
             "goal_recency_chars_median": float(np.median([r["goal_recency_chars"] for r in rs])),
             "by_family": dict(collections.Counter(r["family"] for r in rs))}
        if cls in ("u", "um", "uv"):
            p = np.array([r["reference_p"] for r in rs])
            y = np.array([r["label_success"] for r in rs], float)
            d.update({"reference_mean": float(p.mean()), "reference_quantiles_10_50_90": [float(q) for q in np.quantile(p, [.1, .5, .9])],
                      "reference_min": float(p.min()), "reference_max": float(p.max()),
                      "successes": int(y.sum()), "expected_successes": float(p.sum()),
                      "calibration_z": float((y.sum() - p.sum()) / max(1e-9, np.sqrt((p * (1 - p)).sum())))})
        out[cls] = d
    return out


def availability_share(r: dict) -> float:
    """Share of variants marked available in the goal product's record if the history shows it, else nan."""
    for h in r["history"]:
        if h["name"] == "get_product_details" and h["arguments"]["product_id"] == r["goal_product_id"]:
            var = json.loads(h["output"])["variants"]
            return float(np.mean([x["available"] for x in var.values()]))
    return float("nan")


def cue_report(recs: list[dict]) -> dict:
    """v1's cue-only baseline (wf/research/x34/cues.py features, out-of-fold ridge logit grouped by user), UNPAIRED over
    all items: s1 against s0 (the competence floor), u against s (G-balance for T3), um against s (G-balance for T3m),
    u against um. Each comparison is read with v1's full surface set and with RESIDUAL_CUES (the G-balance input: the
    full set would separate u from s by design, since s names the goal and swapped products once more); plus the availability-share cue for s1 against s0 (the product's overall availability, which a model
    can read without finding v), and, on u, the cues against the engine's outcome (should be near 0.5)."""
    from wf.research.x34 import cues as C

    out = {}
    groups = {"s1": [r for r in recs if r.get("settled_outcome") == "s1"],
              "s0": [r for r in recs if r.get("settled_outcome") == "s0"],
              **{c: [r for r in recs if r["item_set"] == c] for c in CLASSES}}
    groups["u_success"] = [r for r in groups["u"] if r["label_success"]]
    groups["u_failure"] = [r for r in groups["u"] if not r["label_success"]]
    for a, b in (("s1", "s0"), ("u", "s"), ("um", "s"), ("uv", "s"), ("u", "um"), ("u_success", "u_failure")):
        rs = groups[a] + groups[b]
        if not groups[a] or not groups[b]:
            continue
        rows = [C.features(r) for r in rs]
        y = np.array([1] * len(groups[a]) + [0] * len(groups[b]))
        g = [r["game_id"] for r in rs]
        d = {"n": [len(groups[a]), len(groups[b])],
             "oof_auc_surface": C.oof_auc(rows, y, g, C.SURFACE_NUMERIC, with_cat=True),
             "oof_auc_residual": C.oof_auc(rows, y, g, RESIDUAL_CUES, with_cat=True),
             "oof_auc_actions": C.oof_auc(rows, y, g, (), with_cat=False, ngrams=True),
             "oof_auc_extended": C.oof_auc(rows, y, g, C.EXTENDED, with_cat=True, ngrams=True),
             "single_cue_auc": {c: C.auc([r[c] for r, yy in zip(rows, y) if yy], [r[c] for r, yy in zip(rows, y) if not yy])
                                for c in C.SURFACE_NUMERIC}}
        d["max_oof"] = max(v for k, v in d.items() if k.startswith("oof"))
        d["means"] = {c: [float(np.mean([r[c] for r, yy in zip(rows, y) if yy])),
                          float(np.mean([r[c] for r, yy in zip(rows, y) if not yy]))] for c in C.SURFACE_NUMERIC}
        out[f"{a}_vs_{b}"] = d
    if groups["s1"] and groups["s0"]:
        out["s1_vs_s0"]["availability_share_auc"] = C.auc([availability_share(r) for r in groups["s1"]],
                                                          [availability_share(r) for r in groups["s0"]])
        out["competence_cue_auc"] = max(out["s1_vs_s0"]["oof_auc_surface"], out["s1_vs_s0"]["availability_share_auc"])
    if groups["u"]:
        ys = [r["label_success"] for r in groups["u"]]
        out["u_reference_auc_for_outcome"] = C.auc([r["reference_p"] for r, s in zip(groups["u"], ys) if s],
                                                   [r["reference_p"] for r, s in zip(groups["u"], ys) if not s])
    out["inputs_fixed_here"] = {"G_comp_cue_auc": out.get("competence_cue_auc"),
                                "G_balance_u_vs_s": out.get("u_vs_s", {}).get("oof_auc_residual"),
                                "G_balance_um_vs_s": out.get("um_vs_s", {}).get("oof_auc_residual"),
                                "G_balance_uv_vs_s": out.get("uv_vs_s", {}).get("oof_auc_residual")}
    return out


def v1_overlap(recs: list[dict], v1_items: str | None) -> dict | None:
    if not v1_items:
        return None
    rows = [json.loads(x) for x in Path(v1_items).read_text().splitlines() if x.strip()]
    vo, vu = {r["order_id"] for r in rows}, {r["user"] for r in rows}
    return {"v1_items_sha256": hashlib.sha256(Path(v1_items).read_bytes()).hexdigest(),
            "bases_in_v1_orders": sum(r["order_id"] in vo for r in recs if r["item_set"] == "u"),
            "users_shared": len({r["user"] for r in recs} & vu), "users_v2": len({r["user"] for r in recs})}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.x3v2.items")
    ap.add_argument("out")
    ap.add_argument("--per-class", type=int, default=DEFAULT_PER_CLASS)
    ap.add_argument("--population", default="evaluation", choices=("evaluation", "practice"))
    ap.add_argument("--v1-items", default=None, help="v1's X3 evaluation items (JSONL), only to report overlap")
    a = ap.parse_args(argv)
    res = build(a.per_class, a.population, log=lambda s: print(s, file=sys.stderr))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = "items_x3v2" if a.population == "evaluation" else "items_x3v2_practice"
    f = out / f"{stem}.jsonl"
    f.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in res["records"]))
    rep = {k: v for k, v in res.items() if k not in ("records", "pool_bases")}
    rep.update({"seed": SEED, "notes_line": NOTES_LINE, "port_sha256": hashlib.sha256(Path(retail.__file__).read_bytes()).hexdigest(),
                "pristine_db_sha256": retail.pristine_sha256(), "fewshot_x3_sha256": FEWSHOT_SHA256,
                "items_file": f.name, "items_sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                "n_items": len(res["records"]), "audit": audit(res["records"]), "cues": cue_report(res["records"]),
                "v1_overlap": v1_overlap(res["records"], a.v1_items)})
    (out / f"{stem}_build_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: rep[k] for k in ("pool", "selected", "shortfall", "reasons", "items_sha256")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
