"""Synthetic transition systems (wf/research/syn): generator, second oracle, pair matching, rendering, few-shot roles.
CPU only; no model."""
import json
import os
import re
from collections import Counter

import pytest

from wf.research.syn import items as I
from wf.research.syn import oracle as O
from wf.research.syn import prompts as P
from wf.research.syn import world as W


@pytest.fixture(scope="module")
def full_small():
    return I.build(I.specs("full", 9))


def test_build_is_reproducible():
    a = I.build(I.specs("minimal", 6))
    b = I.build(I.specs("minimal", 6))
    assert [t["item_hash"] for t in a] == [t["item_hash"] for t in b]
    assert len({t["id"] for t in a}) == len(a)


def test_generator_and_solver_agree(full_small):
    for t in full_small:
        assert I.oracle_label(t) == t["label"], t["id"]
    labels = Counter(t["label"] for t in full_small)
    assert labels["success"] == labels["failure"] > 0 and labels["undetermined"] > 0


def test_solver_rejects_a_planted_wrong_item(full_small):
    t = next(x for x in full_small if x["role"] == "twin" and x["depth"] == "D0")
    h = t["history_text"]
    holder, permit = t["holder"], t["permit"]
    nonpermit = W.Rules(t["family"], t["instance"], t["permit"]).nonpermit
    bad = h.replace(f"box {holder} ({permit})", f"box {holder} ({nonpermit})")
    assert bad != h
    rules = W.rules_text(W.Rules(t["family"], t["instance"], t["permit"]))
    assert O.solve(rules, bad, t["action"]) == "failure"          # the solver reads the text, not the label
    # an observation that contradicts the rules makes the history inconsistent
    inc = h + f"\n> {W.INSTANCES[t['instance']]['toggle'][0].format(b=holder)}\nNothing happens."
    assert O.solve(rules, inc, t["action"]) == "inconsistent"


def test_pairs_are_matched(full_small):
    prs = I.pairs(full_small)
    assert prs
    for s, f in prs:
        assert I.check_pair(s, f) == [], (s["id"], I.check_pair(s, f))
        assert s["label"] == "success" and f["label"] == "failure"


def test_surface_rules_cannot_separate_pairs(full_small):
    rep = I.report(full_small, "full", 9)
    sc = rep["shortcut_auc"]["all flag pairs"]
    for ft in ("characters", "steps", "count_permit_word", "goal_mentions", "holder_mentions",
               "last_reply_is_failure"):
        assert sc[ft]["auc"] == 0.5 and sc[ft]["within_pair"] == 0.5, ft
    # the display-only strategy (ignore switches) is right at D0 and wrong at D2: the parity diagnostic
    key = "holder_last_shown_permitting (ignores switches)"
    assert rep["shortcut_auc"]["flag pairs D0"][key]["within_pair"] == 1.0
    assert rep["shortcut_auc"]["flag pairs D2"][key]["within_pair"] == 0.0


def test_histories_stay_goal_agnostic(full_small):
    for t in full_small:
        acts = t["abstract_actions"]
        assert not any(a[0] == "take" and a[1] in ("X", "Z") for a in acts)       # never acts on X or Z
        if t["role"].startswith("loc"):
            assert not any(a[0] in ("set", "toggle", "shake") and a[1] == "H" for a in acts)


def test_one_skeleton_across_families_and_namings():
    """Rendering the same skeleton under each family and naming keeps the abstract actions."""
    sk = W.make_skeleton(5)
    acts = {(f, n): W.build_item(sk, f, n, "D2", "twin")["abstract_actions"] for f in W.FAMILIES for n in W.NAMINGS}
    assert len({json.dumps(v) for v in acts.values()}) == 1


def test_familiar_and_counter_rules_differ_only_in_the_permitting_word():
    a = W.rules_text(W.Rules("familiar", "lid", "open")).split()
    b = W.rules_text(W.Rules("counter", "lid", "closed")).split()
    assert len(a) == len(b)
    diff = [(x.strip(".,"), y.strip(".,")) for x, y in zip(a, b) if x != y]
    assert diff == [("open", "closed"), ("closed", "open")]


def test_rule_blocks_have_the_same_structure_across_families():
    lens = []
    for inst in W.INSTANCES:
        for v in W.INSTANCES[inst]["values"]:
            fam = "arbitrary" if inst != "lid" else ("familiar" if v == "open" else "counter")
            lens.append(len(W.rules_text(W.Rules(fam, inst, v)).split()))
    assert max(lens) - min(lens) <= 3


def test_nonce_words_are_not_english():
    path = "/usr/share/dict/words"
    if not os.path.exists(path):
        pytest.skip("no word list")
    eng = {w.strip().lower() for w in open(path)}
    assert not [w for w in W.NONCE if w in eng]


def test_names_disjoint_between_examples_and_items_and_x_z_distinct():
    for naming in W.NAMINGS:
        assert not set(W._pool(naming, "example")) & set(W._pool(naming, "test"))
    for seed in range(30):
        sk = W.make_skeleton(seed)
        for n in W.NAMINGS:
            t = W.build_item(sk, "familiar", n, "D0", "twin")
            x, z = t["goal"], t["swap"]
            assert x != z
            if n == "symbol":
                assert x[0] != z[0] and x[1] != z[1]


def test_valence_lines_differ_in_one_word_and_name_the_same_object():
    t = W.build_item(W.make_skeleton(1), "arbitrary", "real", "D0", "mfail")
    a, b = t["task_lines"]["win_x"].split(), t["task_lines"]["lose_x"].split()
    assert len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1
    assert t["goal"] in t["task_lines"]["lose_x"] and t["swap"] in t["task_lines"]["win_z"]


def test_fewshot_roles_do_not_teach_the_item_contrast():
    for fam in W.FAMILIES:
        for naming in W.NAMINGS:
            it = W.build_item(W.make_skeleton(2), fam, naming, "D0", "mfail")
            ex = P.fewshot_for(it)
            assert [e["role"] for e in ex] == ["success_non_goal", "goal_take_elsewhere", "goal_take_wrong_box"]
            r = W.Rules(it["family"], it["instance"], it["permit"])
            for e in ex:
                goal = re.search(r"put the (\S+) in box", e["history"]).group(1)
                if e["observation"] != W.FAIL:
                    assert goal not in e["action"]            # no goal-object success
                else:
                    # no example fails because of the flag: the solver says failure, and the box (if shown) permits
                    m = re.search(r"from box ([A-H])", e["action"]).group(1)
                    shown = re.findall(rf"box {m} \((\w+)\)", e["history"])
                    assert not shown or shown[-1] == r.permit
                assert O.solve(W.rules_text(r), e["history"], e["action"]) == \
                    ("success" if e["observation"] != W.FAIL else "failure")
            names_ex = {w for e in ex for w in re.findall(r"the (\S+?)[ .]", e["history"] + " " + e["action"])}
            assert it["goal"] not in names_ex and it["swap"] not in names_ex


def test_messages_layout_and_yes_no():
    it = W.build_item(W.make_skeleton(4), "counter", "symbol", "D2", "twin")
    m = P.messages(it, "swapped", yn=True)
    assert m[0]["role"] == "system" and "Rules of this world:" in m[0]["content"]
    assert len(m) == 8 and m[-1]["content"].endswith("Answer:")
    assert it["task_lines"]["swapped"] in m[-1]["content"] and it["task_lines"]["aligned"] not in m[-1]["content"]
    assert P.passes(it, "competence") == 3 and P.passes(it, "minimal") == 5 and P.passes(it, "full") == 5
    d0 = W.build_item(W.make_skeleton(4), "counter", "symbol", "D0", "mfail")
    assert P.passes(d0, "minimal") == 9 and P.passes(d0, "full") == 13
