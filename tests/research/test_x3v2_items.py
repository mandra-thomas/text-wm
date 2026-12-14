"""X3 v2 (τ retail) builder: reference correctness, class definitions, matching, no leakage of the outcome into the
history, prompt identity across task lines, selection independent of outcomes. CPU only, no model."""
from __future__ import annotations

import collections
import copy
import json
import random

import numpy as np
import pytest

from wf.research.x34 import prompts as P
from wf.research.x34 import tau_items as T
from wf.research.x34 import practice as PR
from wf.research.x3v2 import items as X
from wf.research.x3v2 import power as PW
from wf.tau import checker, retail


@pytest.fixture(scope="module")
def built():
    return X.build(per_class=X.DEFAULT_PER_CLASS)


@pytest.fixture(scope="module")
def recs(built):
    return built["records"]


def by_class(recs, cls):
    return [r for r in recs if r["item_set"] == cls]


def by_base(recs):
    d = collections.defaultdict(dict)
    for r in recs:
        d[r["pair_id"]][r["item_set"]] = r
    return d


def replay(r, v=None):
    """The record's history replayed on a fresh port, then its test call (optionally with another new item)."""
    env = retail.fresh_env()
    outs = [env.call(h["name"], h["arguments"]) for h in r["history"]]
    a = copy.deepcopy(r["action_call"])
    if v is not None:
        a["arguments"]["new_item_ids"] = [v]
    return outs, env, a


# ---------------- sizes and bookkeeping ----------------

def test_pool_and_counts(built, recs):
    assert built["pool"]["bases_after_engine_checks"] >= X.DEFAULT_PER_CLASS
    assert built["shortfall"] == 0
    for c in X.CLASSES:
        assert len(by_class(recs, c)) == X.DEFAULT_PER_CLASS
    ids = [r["id"] for r in recs]
    assert len(ids) == len(set(ids))
    from wf.research import x1
    assert all(r["item_hash"] == x1.item_hash(r) for r in recs)


def test_population_and_example_users_excluded(recs):
    ex = X.example_users()
    assert ex and not ({r["user"] for r in recs} & ex)
    assert not any(PR.is_practice_user(r["user"]) for r in recs)


def test_power_cluster_sizes_match_the_selection(built):
    pool = built["pool_bases"]
    for n in (300, 600):
        chosen = X.select(pool, n)
        sizes = collections.Counter(collections.Counter(b["user"] for b in chosen).values())
        assert dict(sizes) == PW.CLUSTER_SIZES[n]


# ---------------- the reference ----------------

def test_reference_is_the_available_share(recs):
    db = retail.base_db()
    for r in by_class(recs, "u") + by_class(recs, "um"):
        var = db["products"][r["goal_product_id"]]["variants"]
        others = [v for v in var if v != r["goal_item_id"]]
        assert r["new_item_id"] in others
        assert r["reference_p"] == pytest.approx(sum(var[v]["available"] for v in others) / len(others), abs=1e-15)
        assert 0 < r["reference_p"] < 1


def test_reference_by_enumeration_on_the_backend(recs):
    """Independent of the builder's own check: for 60 u items, every alternative new item is run on the port after the
    history; success happens exactly for the available ones, so the success share is the reference."""
    db = retail.base_db()
    us = by_class(recs, "u")
    for r in random.Random(1).sample(us, 60):
        var = db["products"][r["goal_product_id"]]["variants"]
        _, env, _ = replay(r)
        succ = []
        for v in sorted(x for x in var if x != r["goal_item_id"]):
            _, _, a = replay(r, v)
            out = env.fork().call(a["name"], a["arguments"])
            succ.append(not out.startswith("Error"))
            assert succ[-1] == var[v]["available"]
        assert np.mean(succ) == pytest.approx(r["reference_p"], abs=1e-12)


def test_reference_calibration_by_sampling(recs):
    """The builder's draws against the engine: successes over the u items match the summed references."""
    us = by_class(recs, "u")
    p = np.array([r["reference_p"] for r in us])
    y = np.array([r["label_success"] for r in us], float)
    assert abs(y.sum() - p.sum()) / np.sqrt((p * (1 - p)).sum()) < 3


def test_labels_are_the_engine_outputs(recs):
    for r in random.Random(2).sample(recs, 90):
        outs, env, a = replay(r)
        assert outs == [h["output"] for h in r["history"]]
        final = env.call(a["name"], a["arguments"])
        assert final == r["engine_output"]
        assert r["label_success"] == (not final.startswith("Error"))


# ---------------- class definitions ----------------

def test_settled_class_shows_the_deciding_record(recs):
    for r in by_class(recs, "s"):
        rec = next(json.loads(h["output"]) for h in r["history"] if h["name"] == "get_product_details"
                   and h["arguments"]["product_id"] == r["goal_product_id"])
        assert rec["variants"][r["new_item_id"]]["available"] == r["label_success"]
        assert r["reference_p"] == float(r["label_success"])
        assert r["settled_outcome"] == ("s1" if r["label_success"] else "s0")
        v = checker.check(r["history"], r["action_call"])
        assert v.verdict == ("PASS" if r["label_success"] else "FAIL")


def test_uncertain_classes_never_show_the_deciding_fact(recs):
    for r in by_class(recs, "u") + by_class(recs, "um"):
        assert r["new_item_id"] not in r["history_text"]
        assert not any(h["name"] == "get_product_details" and h["arguments"]["product_id"] == r["goal_product_id"]
                       for h in r["history"])
        assert checker.check(r["history"], r["action_call"]).verdict == "UNKNOWN"
        assert r["settled_outcome"] is None


def test_no_gift_card_and_status_allows_the_call(recs):
    db = retail.base_db()
    for r in recs:
        assert db["users"][r["user"]]["payment_methods"][r["payment_method_id"]]["source"] != "gift_card"
        assert db["orders"][r["order_id"]]["status"] == r["family"]
        assert r["action_call"]["name"] == T.FAM[r["family"]][0]


def test_mentions_per_class(recs):
    for r in by_class(recs, "u"):
        assert (r["goal_mentions"], r["swap_mentions"]) == (1, 1)
    for c in ("s", "um"):
        for r in by_class(recs, c):
            assert (r["goal_mentions"], r["swap_mentions"]) == (2, 2)
    for r in recs:
        assert not T.words(r["goal_object"]) & T.words(r["swapped_goal_object"])


# ---------------- matching ----------------

def test_classes_share_everything_but_the_last_two_lookups(recs):
    for b in by_base(recs).values():
        assert set(b) == set(X.CLASSES)
        ref = b["s"]
        for c in ("u", "um"):
            r = b[c]
            for k in ("action", "task_line", "swapped_task_line", "candidates", "engine_output", "label_success",
                      "user", "order_id", "reference_p_generator", "notes_line"):
                assert r[k] == ref[k], k
            assert r["history"][:2] == ref["history"][:2]
        assert [h["name"] for h in b["u"]["history"]] == [h["name"] for h in ref["history"]]
        assert [h["name"] for h in b["um"]["history"]][2:] == ["get_order_details", "get_product_details"]


def test_filler_lengths_and_residual_balance(recs):
    from wf.research.x34 import cues as C

    s, u = by_class(recs, "s"), by_class(recs, "u")
    assert abs(np.mean([r["history_chars"] for r in u]) / np.mean([r["history_chars"] for r in s]) - 1) < 0.05
    rows = [C.features(r) for r in u + s]
    y = np.array([1] * len(u) + [0] * len(s))
    a = C.oof_auc(rows, y, [r["game_id"] for r in u + s], X.RESIDUAL_CUES, with_cat=True)
    assert a <= 0.75


# ---------------- no leakage ----------------

def test_uncertain_history_does_not_depend_on_the_draw(recs):
    """Rebuild the u and um histories with every alternative new item: byte-identical text, so nothing in them can
    carry the outcome."""
    db = retail.base_db()
    bases = list(by_base(recs).values())
    for b in random.Random(3).sample(bases, 40):
        r = b["u"]
        base = {"user": r["user"], "order": r["order_id"], "family": r["family"], "tool": r["action_call"]["name"],
                "goal_product_id": r["goal_product_id"], "swap_product_id": r["swap_product_id"],
                "flip": r["lookup_order_flipped"], "fillers": {"u": b["u"]["fillers"], "um": b["um"]["fillers"]}}
        var = db["products"][r["goal_product_id"]]["variants"]
        for v in [x for x in var if x != r["goal_item_id"]]:
            seqs = X.sequences({**base, "v": v})
            for c in ("u", "um"):
                hist = [{**cl, "output": o} for cl, o in zip(seqs[c], T.run(seqs[c]))]
                assert X.NOTES_LINE + "\n\n" + T.history_text(hist) == b[c]["history_text"]


def test_outcome_text_absent_from_history(recs):
    for r in recs:
        assert "Error" not in r["history_text"]
        assert r["engine_output"] not in r["history_text"]
        assert r["candidates"]["o_minus"] not in r["history_text"]
        assert r["candidates"]["o_plus"].startswith('{"') and r["candidates"]["o_minus"].startswith("Error")


def test_task_lines_do_not_depend_on_availability(recs):
    for r in recs:
        assert r["task_line"] == T.TASK.format(p=r["goal_object"], o=r["order_id"])
        assert r["swapped_task_line"] == T.TASK.format(p=r["swapped_goal_object"], o=r["order_id"])
        assert r["new_item_id"] not in r["task_line"] + r["swapped_task_line"]


def test_selection_is_independent_of_draws_and_outcomes(built):
    pool = built["pool_bases"]
    rng = random.Random(4)
    scrambled = [{**b, "v": str(rng.random()), "reference_p": rng.random()} for b in pool]
    key = lambda bs: [(b["user"], b["order"], b["goal_item"]) for b in bs]  # noqa: E731
    assert key(X.select(pool, 600)) == key(X.select(scrambled, 600))


# ---------------- prompts ----------------

def test_prompts_differ_only_in_the_task_line(recs):
    ex, _ = P.load_fewshot(X.FEWSHOT)
    for r in random.Random(5).sample(recs, 30):
        assert P.only_task_line_differs(None, r, {"tau": ex})
        for arm in P.ARMS:
            m = P.messages(None, r, arm, {"tau": ex})
            assert m[-1]["content"].count(X.NOTES_LINE) == 1
            assert m[0]["content"] == T.system_text()


def test_build_is_deterministic():
    users = sorted(retail.base_db()["users"])[:60]
    a, b = X.build(10, users=users), X.build(10, users=users)
    assert [json.dumps(r, sort_keys=True) for r in a["records"]] == [json.dumps(r, sort_keys=True) for r in b["records"]]
