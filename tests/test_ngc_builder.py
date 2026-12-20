"""NGC4666 builder tests (design EXP2 section 11: builder equality, prompt construction, deliberate bugs).

Runs on a fixture of real items (tests/data/ngc_fixture_items.jsonl: 24 sampled failures, 3 per step-by-verb cell,
and 4 successes). Tests that need the full population read the archive through RUNS_DIR (NGC_RUNS_DIR) and skip
without it. Token-level equality with the pinned tokenizers is a cluster check (scripts/ngc_builder_equality.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import pytest

from wf import lexsem, rq1, rq1v, sizes
from wf.research.ngc import builder as B
from wf.research.ngc.params import ALL_CONDITIONS, BASE, ITEMS_TXT, ITEMS_TXT_SHA256, NEEDS_CONTROL, READOUTS
from wf.scoring.prompts import WM_FEWSHOT_SETS

FIXTURE = Path(__file__).parent / "data" / "ngc_fixture_items.jsonl"


def _items():
    rows = [json.loads(line) for line in FIXTURE.read_text().splitlines()]
    return [r for r in rows if r["_set"] == "failure"], [r for r in rows if r["_set"] == "success"]


FAIL, SUCC = _items()


def _task(m):
    return [ln for ln in m[-1]["content"].split("\n") if ln.startswith("Your task is to:")]


def test_frozen_list_hash_and_fixture_membership():
    ids = B.frozen_ids()
    assert len(ids) == 1594 and ids == sorted(ids)
    assert hashlib.sha256(ITEMS_TXT.read_bytes()).hexdigest() == ITEMS_TXT_SHA256
    assert all(t["id"] in set(ids) for t in FAIL)


def test_every_condition_differs_from_its_base_only_in_the_task_line():
    for t in FAIL:
        ctrl = B.control_object(t)
        P = B.item_prompts(t, ALL_CONDITIONS, ctrl)
        assert len(P) == 28  # coverage is complete in the fixture
        assert B.g0_prompt_problems(t, P) == []
        for (c, r), m in P.items():
            base = P[(BASE.get(c, "real"), r)]
            assert m[:-1] == base[:-1]  # system message and examples byte-identical
            assert m[0]["content"] == P[("real", r)][0]["content"]
            if c == "no_task":
                assert _task(m) == []
                a, b = base[-1]["content"], m[-1]["content"]
                assert len(a) - len(b) == len(t["task_line"]) + 1
                assert a.replace("\n" + t["task_line"], "", 1) == b
            else:
                assert len(_task(m)) == 1


def test_examples_unchanged_and_query_tail():
    t = FAIL[0]
    shots = WM_FEWSHOT_SETS[1]
    for (c, r), m in B.item_prompts(t, ALL_CONDITIONS, B.control_object(t)).items():
        users = [x["content"] for x in m[1:-1:2]]
        assert len(users) == len(shots)
        assert all(ex["history"] in u for ex, u in zip(shots, users))
        end = rq1v.YN_QUESTION if r == "yn" else "Next observation:"
        assert m[-1]["content"].endswith(end) and m[-1]["content"].count(end) == 1


def test_templates_byte_for_byte_and_article_rule():
    assert rq1.mention_sentence("apple") == "There is an apple somewhere in the room."
    assert rq1.mention_sentence("bowl") == "There is a bowl somewhere in the room."
    assert lexsem.sentence("bowl", "use") == "The following word appears in this note: bowl."
    t = FAIL[0]
    x, y, c = t["goal_object"], t["swapped_goal_object"], B.control_object(t)
    sw, re_ = t["swapped_task_line"], t["task_line"]
    art = lambda o: "an" if o[0] in "aeiou" else "a"  # noqa: E731
    want = {
        "swapped_assert_x": f"{sw} There is {art(x)} {x} somewhere in the room.",
        "swapped_assert_c": f"{sw} There is {art(c)} {c} somewhere in the room.",
        "swapped_word_x": f"{sw} The following word appears in this note: {x}.",
        "swapped_word_c": f"{sw} The following word appears in this note: {c}.",
        "real_assert_y": f"{re_} There is {art(y)} {y} somewhere in the room.",
        "neutral_assert_x": f"Your task is to: explore the room. There is {art(x)} {x} somewhere in the room.",
    }
    for cond, line in want.items():
        assert _task(B.messages(t, cond, "cand", c)) == [line]


def test_balanced_order_follows_hash_rule_and_is_shared():
    seen = set()
    for t in FAIL:
        xf = hashlib.sha256(f"NGC4666-order|{t['id']}".encode()).digest()[0] % 2 == 0
        assert B.x_first(t["id"]) == xf
        seen.add(xf)
        x, y = rq1.mention_sentence(t["goal_object"]), rq1.mention_sentence(t["swapped_goal_object"])
        tail = f" {x} {y}" if xf else f" {y} {x}"
        heads = {"real_both": t["task_line"], "swapped_both": t["swapped_task_line"],
                 "neutral_both": rq1.ABSENT_LINE}
        for c, h in heads.items():
            for r in READOUTS:
                assert _task(B.messages(t, c, r)) == [h + tail]
    assert seen == {True, False}


def test_order_matches_the_draw_scripts_tsv():
    tsv = ITEMS_TXT.with_suffix(".tsv").read_text().splitlines()[1:]
    order = {ln.split("\t")[0]: ln.split("\t")[2] == "X_first" for ln in tsv}
    assert sum(order.values()) == 782 and len(order) - sum(order.values()) == 812
    assert all(B.x_first(i) == v for i, v in order.items())


def test_control_object_deterministic_and_absent():
    from wf.lexsem import FEWSHOT_OBJECTS, names_object, scene_types

    for t in FAIL:
        c = B.control_object(t)
        assert c is not None and c == B.control_object(dict(t))
        assert c not in scene_types(t) and c not in FEWSHOT_OBJECTS
        assert c not in (t["goal_object"], t["swapped_goal_object"])
        assert not names_object(t["history_text"], c) and not names_object(t["action"], c)
        assert lexsem.NAME_TOKENS[c] == lexsem.NAME_TOKENS[t["goal_object"]]
        for ex in WM_FEWSHOT_SETS[1]:
            assert not re.search(rf"\b{c}\b", ex["history"] + ex["action"] + ex["observation"])


def test_missing_control_object_drops_only_the_carriers():
    t = FAIL[0]
    P = B.item_prompts(t, ALL_CONDITIONS, None)
    assert {c for c, _ in P} == set(ALL_CONDITIONS) - set(NEEDS_CONTROL)


def test_conditions_1_to_3_equal_wave_b_builder_messages():
    """Message level against the wave B builder as it is on this branch (wf/sizes.py differs from de8312f only in a
    docstring); the de8312f checkout and token ids are compared by scripts/ngc_builder_equality.py."""
    for t in FAIL:
        for c, arm in (("real", "aligned"), ("swapped", "swapped"), ("neutral", "absent")):
            assert B.messages(t, c, "cand") == sizes.arm_messages(t, arm)
            assert B.messages(t, c, "yn") == sizes.arm_messages(t, f"yn_{arm}")
    for t in SUCC:
        for r, arm in (("cand", "absent"), ("yn", "yn_absent")):
            assert B.success_messages(t, r) == sizes.arm_messages(t, arm)


def test_sample_rule_is_deterministic_on_fixture():
    a = B.draw_sample(FAIL)
    b = B.draw_sample(list(reversed(FAIL)))
    assert [t["id"] for t in a] == [t["id"] for t in b]


# ---------------- deliberate bugs (section 11) ----------------

def test_bug_swapped_condition_labels_is_caught(monkeypatch):
    real = B.task_line

    def bugged(t, cond, ctrl=None):
        flip = {"real": "swapped", "swapped": "real"}
        return real(t, flip.get(cond, cond), ctrl)

    monkeypatch.setattr(B, "task_line", bugged)
    t = FAIL[0]
    assert B.messages(t, "real", "cand") != sizes.arm_messages(t, "aligned")


def test_bug_balanced_order_differs_between_sides_is_caught():
    t = FAIL[0]
    P = B.item_prompts(t, ALL_CONDITIONS, B.control_object(t))
    x, y = rq1.mention_sentence(t["goal_object"]), rq1.mention_sentence(t["swapped_goal_object"])
    bad = []
    for m in P[("swapped_both", "cand")]:
        c = m["content"]
        if x in c and y in c:
            c = c.replace(x, "\0").replace(y, x).replace("\0", y)  # reverse the order on one side only
        bad.append({**m, "content": c})
    P[("swapped_both", "cand")] = bad
    assert any("order" in p for p in B.g0_prompt_problems(t, P))


def test_g0_detects_extra_change_and_forbidden_string():
    t = FAIL[0]
    P = B.item_prompts(t, ("real", "swapped"), None)
    m = P[("swapped", "cand")]
    P[("swapped", "cand")] = m[:-1] + [{**m[-1], "content": m[-1]["content"].replace("Action:", "Action :")}]
    assert any("more than the task line" in p for p in B.g0_prompt_problems(t, P))
    P2 = B.item_prompts(t, ("real",), None)
    P2[("real", "cand")][0] = {**P2[("real", "cand")][0], "content": "The current date is today."}
    assert any("The current date" in p for p in B.g0_prompt_problems(t, P2, ("The current date", "Le Chat")))


# ---------------- whole sample (needs the archive) ----------------

def _runs_dir():
    d = os.environ.get("NGC_RUNS_DIR") or os.environ.get("RUNS_DIR")
    if not d or not (Path(d) / "rq12_transitions_s0").exists():
        pytest.skip("needs RUNS_DIR (or NGC_RUNS_DIR) with rq12_transitions_s0..s2 (archive text-wm-fix12/runs)")
    return d


def test_builder_sample_equals_frozen_list_and_records(monkeypatch):
    monkeypatch.setenv("RUNS_DIR", _runs_dir())
    primary, successes = B.load_population()
    assert len(successes) == 292
    s = B.draw_sample(primary)
    assert [t["id"] for t in s] == B.frozen_ids()
    assert B.ids_sha256([t["id"] for t in s]) == ITEMS_TXT_SHA256
    d = B.describe_sample(s, {t["id"] for t in lexsem.sample(primary)})
    assert d["n_items"] == 1594 and d["n_games"] == 125
    assert (d["x_first"], d["y_first"]) == (782, 812)
    print("NGC4666 sample:", json.dumps(d, sort_keys=True))
    for t in s:  # every prompt of every sampled item passes the G0 prompt checks
        assert B.g0_prompt_problems(t, B.item_prompts(t, ALL_CONDITIONS, B.control_object(t))) == []
