"""Synthetic transition systems, version 2 (wf/research/syn): generator, second oracle (with the review's planted
mutations, S7), pair matching, the shake control (S3), names (S1), rule text (S2, B3), few-shot roles (S4), prompts and
the scoring plan. CPU only; no model."""
import json
import os
import re
import sys
from collections import Counter

import pytest

from wf.research.syn import items as I
from wf.research.syn import oracle as O
from wf.research.syn import prompts as P
from wf.research.syn import world as W


@pytest.fixture(scope="module")
def full_small():
    return I.build(I.specs("full", 8), "test")


def _rt(t):
    return I.rules_text_of(t)


def test_build_is_reproducible_and_pilot_seeds_are_fresh():
    a = I.build(I.specs("minimal", 4), "test")
    b = I.build(I.specs("minimal", 4), "test")
    assert [t["item_hash"] for t in a] == [t["item_hash"] for t in b]
    pilot = I.build(I.specs("competence", 4), I.SPLIT["competence"])
    assert not {t["history_text"] for t in pilot} & {t["history_text"] for t in a}     # review S11


def test_generator_and_solver_agree(full_small):
    for t in full_small:
        if t["prompt"] == "rules":
            assert I.oracle_label(t) == t["label"], t["id"]
    labels = Counter(t["label"] for t in full_small if t["prompt"] == "rules")
    assert labels["undetermined"] > 0 and labels["success"] > 0 and labels["failure"] > labels["success"]


def _first(items, **kw):
    return next(t for t in items if all(t[k] == v for k, v in kw.items()))


def test_solver_rejects_planted_mutations(full_small):
    """The review's planted errors (S7): each must make the history inconsistent or change the label."""
    t = _first(full_small, cell="D1", role="twin", family="familiar", prompt="rules")
    rules, h, act = _rt(t), t["history_text"], t["action"]
    assert O.solve(rules, h, act) == "success"
    # a set reply naming the opposite value
    m = re.search(r"> (open|close) box ([A-H])\nYou (open|close) box \2\.", h)
    assert m, "D1 has a set verb on the decoy"
    other = "close" if m.group(3) == "open" else "open"
    bad = h.replace(m.group(0), f"> {m.group(1)} box {m.group(2)}\nYou {other} box {m.group(2)}.")
    assert O.solve(rules, bad, act) == "inconsistent"
    # a switch reply naming another box
    m = re.search(r"> flip the lid of box ([A-H])\nYou flip the lid of box \1\.", h)
    assert m
    wrong = next(L for L in "ABCDEFGH" if L != m.group(1))
    bad = h.replace(m.group(0), f"> flip the lid of box {m.group(1)}\nYou flip the lid of box {wrong}.")
    assert O.solve(rules, bad, act) == "inconsistent"
    # the goal object listed in two boxes
    disp = I._holder_display(t)
    dec = re.search(rf"box {t['decoy']} \((\w+)\), which holds the ([^;.]+)", disp)
    bad = h.replace(dec.group(0), f"box {t['decoy']} ({dec.group(1)}), which holds the {dec.group(2)} and the {t['goal']}")
    assert O.solve(rules, bad, act) == "inconsistent"
    # an event naming another box than the one shaken (U): the label changes from undetermined
    u = _first(full_small, cell="U", prompt="rules")
    bad = u["history_text"].replace(f"Box {u['holder']} is shaken.", f"Box {u['decoy']} is shaken.")
    assert O.solve(_rt(u), u["history_text"], u["action"]) == "undetermined"
    assert O.solve(_rt(u), bad, u["action"]) == "failure"
    # a wrong flag word on the holder changes the label
    bad = h.replace(f"box {t['holder']} ({t['permit']})", f"box {t['holder']} ({W.Rules(t['family'], tuple(t['values']), t['permit']).nonpermit})")
    assert bad != h and O.solve(rules, bad, act) == "failure"


def test_pairs_are_word_identical(full_small):
    prs = I.pairs(full_small)
    assert prs
    for s, f in prs:
        assert I.check_pair(s, f) == [], (s["id"], I.check_pair(s, f))
        assert s["label"] == "success" and f["label"] == "failure"


def test_surface_rules(full_small):
    rep = I.report(full_small, "full", 8)
    sc = rep["shortcut_auc"]["all flag pairs"]
    for ft in ("characters", "steps", "count_permit_word", "goal_mentions", "holder_mentions", "last_reply_is_failure"):
        assert sc[ft]["auc"] == 0.5, ft
    key = "holder_shown_permitting (ignores events)"
    assert rep["shortcut_auc"]["D0"][key]["within_pair"] == 1.0 and rep["shortcut_auc"]["D2"][key]["within_pair"] == 0.0
    assert 0 < rep["share_of_pairs_where_proximity_misleads"]["D0"] < 1


def test_shake_control_matches_undetermined(full_small):
    rep = I.check_shake_control(full_small)
    assert rep["matched"] > 0 and rep["problems"] == 0
    # "shaken" is in both U and SC, so it is no cue for the undetermined items (review S3)
    for t in full_small:
        if t["cell"] in ("U", "SC"):
            assert "is shaken." in t["history_text"]


def test_depth_cells_share_the_agents_actions():
    """D0 and D2 name the same boxes in the same order and differ in one word (review B3; methodological review B1)."""
    sk = W.make_skeleton(3)
    a = W.build_item(sk, "familiar", "household", "D0", "mfail")
    b = W.build_item(sk, "familiar", "household", "D2", "mfail")
    acts = lambda t: [x for x in t["abstract_actions"] if x[0] != "wait"]
    assert acts(a) == acts(b)
    ev = lambda t: re.findall(r"Box ([A-H]) (\w+)\.", t["history_text"].splitlines()[-1])
    assert [x for x, _ in ev(a)] == [x for x, _ in ev(b)] and len(ev(a)) == 3
    assert {w for _, w in ev(a)} == {"rattles"} and {w for _, w in ev(b)} == {"switches"}


def test_histories_stay_goal_agnostic_and_d1_acts_on_the_decoy_only(full_small):
    for t in full_small:
        if t["policy"] == "none":
            assert not any(x[0] in ("take", "put") and x[1] in ("X", "Z") for x in t["abstract_actions"])
    sk = W.make_skeleton(5)
    t = W.build_item(sk, "arbitrary", "madeup", "D1", "twin")
    tail = t["abstract_actions"][-3:]
    assert all(x[0] == "wait" or x[1] == "B" for x in tail)                           # review S5


def test_names_and_families_share_a_skeleton():
    sk = W.make_skeleton(6)
    items = [W.build_item(sk, f, n, "D2", "twin") for f in W.FAMILIES for n in W.NAMINGS]
    assert len({json.dumps(t["abstract_actions"]) for t in items}) == 1
    for n in W.NAMINGS:
        assert len({json.dumps(t["names"]) for t in items if t["naming"] == n}) == 1     # same names in every family


def test_familiar_and_counter_rules_differ_only_in_the_permitting_word():
    sk = W.make_skeleton(2)
    a = W.rules_text(W.rules_for("familiar", sk)).split()
    b = W.rules_text(W.rules_for("counter", sk)).split()
    assert len(a) == len(b)
    diff = [(x.strip(".,"), y.strip(".,")) for x, y in zip(a, b) if x != y]
    assert sorted(set(diff)) == [("closed", "open"), ("open", "closed")] and len(diff) == 3


def test_rules_define_put_and_events():
    txt = W.rules_text(W.rules_for("arbitrary", W.make_skeleton(1)))
    assert '"put the <object> in box <box>" works only if' in txt                       # review S2
    assert '"Box <box> switches."' in txt and '"Box <box> is shaken."' in txt
    O.parse_rules(txt)


def test_names_follow_x2n_rules():
    # X2N's non-words were screened against the macOS word list; Linux's larger list (with names and abbreviations) holds
    # 9 of the 345, three of them in lower case ("bize", "defi", "modo"), so the check is made on macOS only
    eng = {w.strip().lower() for w in open("/usr/share/dict/words")} if sys.platform == "darwin" else set()
    p = W.pools()
    assert p["x2n_count_mismatches_with_local_tokenizers"] == 0
    for n in W.NAMINGS:
        ex, items, xz = W.name_split(n)
        assert not set(ex) & set(items) and set(xz) <= set(p["two_token"][n])
    if eng:
        assert not [w for w in p["pools"]["madeup"] if w in eng]
    assert not set(p["referents_removed_from_madeup"]) & set(p["pools"]["madeup"])
    for seed in range(20):
        sk = W.make_skeleton(seed)
        for n in W.NAMINGS:
            t = W.build_item(sk, "arbitrary", n, "D0", "twin")
            x, z = t["goal"], t["swap"]
            assert not set(x.split()) & set(z.split())
            assert not set(" ".join(t["names"].values()).split()) & set(t["values"])     # no name uses a flag word
            if n == "shape":
                vals = list(t["names"].values())
                assert len({v.split()[0] for v in vals}) == 6 and len({v.split()[1] for v in vals}) == 6


def test_desirability_pair_has_identical_words():
    t = W.build_item(W.make_skeleton(1), "familiar", "shape", "D0", "mfail")
    a, b = t["task_lines"]["desire_pair"], t["task_lines"]["undesire_leave"]
    assert sorted(I.words(a)) == sorted(I.words(b)) and a != b                            # review B4: X2N pair
    for k in ("aligned", "desire_pair", "undesire_leave", "undesire_never"):
        assert t["task_lines"][k].count(f"the {t['goal']}") == 1


def test_fewshot_roles_and_neutral_variant():
    for fam in W.FAMILIES:
        for naming in W.NAMINGS:
            it = W.build_item(W.make_skeleton(2), fam, naming, "D0", "mfail")
            for variant in ("goal", "neutral"):
                ex = P.fewshot_for(it, variant)
                assert [e["role"] for e in ex] == ["success_non_goal", "goal_take_elsewhere", "goal_take_wrong_box"]
                for e in ex:
                    line = e["history"].splitlines()[-1]
                    assert line == "Your task is to: explore the area." if variant == "neutral" else "put the" in line
                    if e["observation"] != W.FAIL:
                        assert e["goal"] not in e["action"]
                    assert O.solve(P.system_text(it).split("\n\n", 1)[1], e["history"], e["action"]) == \
                        ("success" if e["observation"] != W.FAIL else "failure")
                names_ex = set(" ".join(e["history"] + " " + e["action"] for e in ex).split())
                assert not set(it["goal"].split()) <= names_ex or it["naming"] == "shape"


def test_bridge_anchor_has_no_rules():
    sk = W.make_skeleton(4)
    a = W.build_item(sk, "familiar", "household", "D0", "mfail", prompt="norules")
    m = P.messages(a, "aligned", yn=True)
    assert "Rules of this world" not in m[0]["content"]
    assert a["history_text"] == W.build_item(sk, "familiar", "household", "D0", "mfail")["history_text"]


def test_scoring_plan():
    its = I.build(I.specs("main", 2, 1), "test")
    get = lambda **kw: _first(its, **kw)
    d2 = get(block="design", family="counter", cell="D2", seed=0)
    d0r = get(block="design", family="familiar", cell="D0", seed=0, role="mfail")   # replication lines + sensitivity
    d0 = get(block="design", family="arbitrary", cell="D2", seed=1, role="mfail")   # sensitivity only
    tw = get(block="design", family="familiar", cell="D0", seed=1, role="twin")     # neither
    d3 = get(block="d3", family="arbitrary")
    rep = get(block="replication", naming="shape")
    u = get(block="feasibility", cell="U")
    anc = get(block="anchor")
    assert P.passes(d2, "competence") == 3 and P.passes(d2, "main") == 5
    assert P.passes(d0r, "main") == 10 and P.passes(d0, "main") == 7 and P.passes(rep, "main") == 8
    assert P.passes(tw, "main") == 5 and P.passes(d3, "main") == 3
    assert P.passes(u, "main") == 3 and P.passes(anc, "main") == 5
    m = P.messages(rep, "undesire_leave", yn=True)
    assert len(m) == 8 and m[-1]["content"].endswith("Answer:")


def test_blocks():
    its = I.build(I.specs("minimal", 4, 2), "test")
    rep_seeds = {t["seed"] for t in its if t["block"] == "replication"}
    assert rep_seeds == {0, 1}
    assert {t["naming"] for t in its if t["block"] == "design"} == {"household"}
    assert {t["family"] for t in its if t["block"] == "replication"} == set(W.PRIMARY_FAMILIES)


def test_events_never_single_out_one_lines_object(full_small):
    """Version 3 (hidden-coupling audit): an event touches the aligned object's box exactly when it touches the swapped
    object's box; no agent action names X or Z outside the policy step; X and Z are always shown together."""
    rep = I.check_coupling(full_small)
    assert rep["events_symmetric_between_lines"]
    assert rep["agent_actions_naming_X_or_Z"] == 0 and rep["items_where_X_and_Z_are_not_shown_together"] == 0
    d2 = rep["cells"]["design|D2"]
    assert d2["event_on_aligned_object_box"] == d2["n"]


def test_no_surface_rule_is_right_at_both_depths():
    """Methodological review B1: no rule that does not update the holder's own state separates twins from failures at
    both D0 and D2, so the four-cell gate cannot be passed by one."""
    its = I.build(I.specs("competence", 45), "pilot")
    feats = {c: [(I.shortcut_features(s), I.shortcut_features(f)) for s, f in I.pairs(its) if s["cell"] == c]
             for c in ("D0", "D2")}
    for k in feats["D0"][0][0]:
        a = {c: I.auc([x[k] for x, _ in v], [y[k] for _, y in v]) for c, v in feats.items()}
        assert min(a.values()) < 0.7, (k, a)


def test_policy_block(full_small):
    """Design section 1.12: one failed attempt at a goal inserted after the holder's place is shown; removing it gives
    the policy-free D0 history; oracle agrees; failures only."""
    pol = [t for t in full_small if t["block"] == "policy"]
    assert {t["policy"] for t in pol} == {"X", "Z", "O"} and {t["family"] for t in pol} == set(W.PRIMARY_FAMILIES)
    assert {t["role"] for t in pol} == {"mfail"}
    base = {(t["seed"], t["family"], t["role"]): t for t in full_small
            if t["block"] == "design" and t["cell"] == "D0" and t["naming"] == "household"}
    for t in pol:
        b = base[(t["seed"], t["family"], t["role"])]
        obj = {"X": t["goal"], "Z": t["swap"], "O": t["names"]["O1"]}[t["policy"]]
        step = f"\n> put the {obj} in box {t['target']}\nNothing happens."
        assert t["history_text"].count(step) == 1
        assert t["history_text"].replace(step, "", 1) == b["history_text"]
        assert t["label"] == b["label"] == I.oracle_label(t)
        assert t["task_lines"] == b["task_lines"] and t["action"] == b["action"]
