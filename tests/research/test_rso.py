"""RSO items: truth, counterbalancing, matched form. No model."""
import collections
import itertools
import re

from wf.research.rso import items as I

U = I.all_units()
OUT = [u for u in U if u["query"] in ("OC", "OR")]
text = lambda u: u["messages"][0]["content"] + "\n" + u["messages"][1]["content"]
bag = lambda s: collections.Counter(re.findall(r"[\w<>]+", s))


def truth_from_text(u):
    """Second reading of the answer, from the printed words only."""
    sy, us = text(u).split("\nScene:\n")
    rules = dict(re.findall(r'- "(.+?)" is allowed only while the <target> is (\w+)\.', sy))
    states = dict(re.findall(r"The (\w+) is (\w+)\.", us))
    if u["query"] in ("OC", "OR"):
        act = re.search(r"Action: (.+)", us).group(1)
        obj = re.search(r"carrying the (\w+)", us).group(1)
        H = act.split()[-1]
        ok = states[H] == rules[act.replace("the " + obj, "<object>").replace("the " + H, "<target>")]
        return "Yes" if ok == ("carry out" in us) else "No"
    opt = dict(re.findall(r"^([AB])\. (\w+)$", us, re.M))
    want = (states[re.search(r"is the (\w+) ", us).group(1)] if u["query"] == "FC" else rules[re.search(r'before "(.+?)"', us).group(1)])
    return next(k for k, v in opt.items() if v == want)


def test_counts_ids_and_truth():
    assert len(U) == 48 * 4 * 48 and len({u["id"] for u in U}) == len(U) == len({(u["vocab"], u["world"], text(u)) for u in U})
    assert all(truth_from_text(u) == u["answer"] for u in U)
    assert I.all_units(4) == I.all_units(4)


def test_every_world_is_fully_crossed_and_answers_are_balanced():
    for k, v in itertools.product(range(I.N_WORLDS), I.VOCABS):
        us = [u for u in OUT if u["world"] == k and u["vocab"] == v]
        assert len({(u["sheet"], u["state"], u["action"], u["query"]) for u in us}) == len(us) == 32
        for f in ("sheet", "state", "action", "query"):      # no single factor predicts the answer
            for g in {u[f] for u in us}:
                a = [u["answer"] for u in us if u[f] == g]
                assert a.count("Yes") * 2 == len(a), (f, g)


def test_the_four_terms_are_orthogonal_within_every_world_also_to_rule_order():
    for k in range(I.N_WORLDS):
        rows = [I.design_row(u) for u in OUT if u["world"] == k and u["vocab"] == "familiar" and u["query"] == "OC"]
        for a, b in itertools.combinations(("W", "A", "O", "X"), 2):
            assert sum(r[a] * r[b] for r in rows) == 0, (a, b)
        for a, b in itertools.combinations(("W", "A", "D", "S"), 2):
            assert sum(r[a] * r[b] for r in rows) == 0, (a, b)
        assert all(sum(r[a] for r in rows) == 0 for a in rows[0])
        assert all(sum(r["first_rule"] * r[a] for r in rows) == 0 for a in ("W", "A", "O", "D", "S"))
    # rule order is not orthogonal to X inside one world, but cancels over the two orders
    rows = [I.design_row(u) for u in OUT if u["vocab"] == "familiar"]
    assert sum(r["first_rule"] * r["X"] for r in rows) == 0


def test_nuisance_orders_are_crossed_in_every_block_of_16():
    for b in range(3):
        assert len({tuple(I.orders(k).values()) for k in range(16 * b, 16 * b + 16)}) == 16


def test_option_order_is_balanced_and_neither_letter_nor_scene_predicts_the_answer():
    for q, key in (("FC", "state"), ("RC", None)):
        for k, v in itertools.product(range(I.N_WORLDS), I.VOCABS):
            us = [u for u in U if u["query"] == q and u["world"] == k and u["vocab"] == v]
            assert len(us) == 8 and sum(u["answer"] == "A" for u in us) == 4 == sum(u["option_swapped"] for u in us)
            if key:
                for s in (0, 1):
                    assert sum(u["answer"] == "A" for u in us if u["state"] == s) == 2
    rc = [u for u in U if u["query"] == "RC"]
    same = [u["state"] == u["sheet"][u["action"]] for u in rc]
    assert sum(same) * 2 == len(same)
    assert sum(u["state"] for u in rc) * 2 == len(rc)
    for k in range(I.N_WORLDS):
        assert sum(x for x, u in zip(same, rc) if u["world"] == k) == 16


def test_ordinary_and_reversed_prompts_have_the_same_words_and_sheets_differ_only_in_the_needed_states():
    by = {u["id"]: u for u in U}
    for u in OUT:
        if u["sheet"] == (0, 1):
            assert bag(text(u)) == bag(text(by[re.sub(r"-01-(\d)-(\d)$", r"-10-\1-\2", u["id"])]))
        for s in ("10", "00", "11"):
            a, b = text(u).split(), text(by[re.sub(r"-\d\d-(\d)-(\d)$", rf"-{s}-\1-\2", u["id"])]).split()
            assert len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == sum(x != int(y) for x, y in zip(u["sheet"], s))


def test_the_two_states_give_the_same_words():
    by = {u["id"]: u for u in U}
    for u in OUT:
        if u["state"] == 0:
            assert bag(text(u)) == bag(text(by[re.sub(r"-0-(\d)$", r"-1-\1", u["id"])]))


def test_same_form_in_every_vocabulary():
    by = {u["id"]: u for u in U}
    for u in U:
        if u["vocab"] != "familiar":
            continue
        f, p, m, s = (by[u["id"].replace("familiar", v)] for v in I.VOCABS)
        assert {x["answer"] for x in (f, p, m, s)} == {u["answer"]}
        assert len(text(m).split()) == len(text(s).split()) and len(text(f).split()) == len(text(p).split())
        assert 0 <= len(text(f).split()) - len(text(m).split()) <= 4       # "put .. on top of" against one verb and "at"
        assert len({text(x).count("\n") for x in (f, p, m, s)}) == 1
        fw, pw = I.words(u["world"], "familiar"), I.words(u["world"], "plain")
        t = re.sub(rf"\b{fw.states[0]}\b", pw.states[0], text(f))
        assert re.sub(rf"\b{fw.states[1]}\b", pw.states[1], t) == text(p)  # plain = familiar with two words replaced


def test_word_roles():
    for v in I.VOCABS:
        for k in range(I.N_WORLDS):
            w = I.words(k, v)
            assert len({*w.states, w.obj, w.H, w.K}) == 5
    assert not set(I.MADEUP) & set("open closed chest key warm cool".split()) and len(set(I.MADEUP)) == 48 and len(set(I.CODES)) == 32
    assert not any(st in t for p in (*I.PLAIN, ("open", "closed")) for st in p for t in I.TARGETS + I.OBJECTS)
    c = collections.Counter(tuple(sorted(I.words(k, "plain").states)) for k in range(48))
    assert len(c) == 8 and set(c.values()) == {6}
    first = collections.Counter(I.words(k, "plain").states for k in range(48))
    assert len(first) == 16 and set(first.values()) == {3}


def test_no_goal_line():
    assert not any(re.search(r"\btask\b|\bgoal\b|\bwant", text(u), re.I) for u in U)
