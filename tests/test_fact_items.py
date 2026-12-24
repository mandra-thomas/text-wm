"""FACT part 1: items, prompts, keys and parameters. Expected values are the design's, or written out by hand.

Two strict xfails record design statements that the implementation does not reproduce; the expected values are not edited.
"""
import difflib
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from wf.research.fact import house as H
from wf.research.fact import items as I
from wf.research.fact import params as P
from wf.research.ls import build as B
from wf.research.ls import world as W

LS_FROZEN = Path(B.__file__).with_name("frozen.json")
ADDENDUM = "- `CARD_80GB`: `H100`\n- `QUEUE_ORDER`: `qwen3-8b, gemma4-31b-it`\n- `N_ITEMS`: `%s`\n"


@pytest.fixture(scope="module")
def dev():
    return I.dev_items()


@pytest.fixture(scope="module")
def ext():
    return I.extension_items()


@pytest.fixture(scope="module")
def sample(dev, ext):
    return I.practice_items()[:3] + I.ls_items(4) + dev[:4] + ext[-3:]


def user(item, key):
    return H.messages(item, H.Key.parse(key))[1]["content"]


def line_diff(a, b):
    """(removed lines, added lines)."""
    d = [x for x in difflib.ndiff(a.split("\n"), b.split("\n")) if x[0] in "+-"]
    return [x[2:] for x in d if x[0] == "-"], [x[2:] for x in d if x[0] == "+"]


# ----------------------------------------------------------------------------- items


def test_design_hashes(dev, ext):
    assert len(dev) == 32 and len(ext) == 224
    assert I.hash_of_hashes(dev) == "ae83590e311152b63696829c3ce2836f89e66f3192bf0cc3759d159f69f3f8f6"
    for n, h in ((80, "ecf44e97322918ddab6a6a9cd0a59b343495026ebccd05489945236b6de26758"),
                 (128, "f5a85ca9d088da4884ca3f68a4a5461bd28dccc77453bca9b36b42d3e1efbf04"),
                 (224, "5cb6ea1239990b14b23e2cfbe18ad58a65aee971e19fd5cc79e46589982617c0")):
        assert I.hash_of_hashes(ext[:n]) == h


def test_extension_ids_and_skipped_links(ext):
    """The design lists the skipped links up to item 224: k = 5, 7, 160, 165 and 185."""
    ks = [t["k"] for t in ext]
    assert ks == sorted(ks) and sorted(set(range(max(ks) + 1)) - set(ks)) == [5, 7, 160, 165, 185]
    assert all(t["id"] == f"fact-ext-{t['k']:03d}" for t in ext)


def test_chain_replica_reproduces_ls_evaluation_items():
    ls = B.items_for("evaluation", 128)
    assert [I.chain_item("evaluation", t["k"], t["A"], t["B"]) for t in ls] == ls
    text = "".join(json.dumps(t, sort_keys=True) + "\n" for t in ls)
    frozen = [v["sha256"] for v in _dicts(json.loads(LS_FROZEN.read_text()))
              if v.get("file") == "items_evaluation.jsonl" and "sha256" in v]
    assert frozen == [hashlib.sha256(text.encode()).hexdigest()]


def _dicts(x):
    if isinstance(x, dict):
        yield x
        for v in x.values():
            yield from _dicts(v)


def test_deterministic_and_ls_pools_untouched(dev, ext):
    assert I.dev_items() == dev and I.extension_items() == ext
    assert "fact-dev" not in B.POOLS and "fact-ext" not in B.POOLS
    assert I.extension_items(80) == ext[:80]


def test_no_pair_overlap(dev, ext):
    ls96, ls_rest = ({I.pair(t) for t in x} for x in (I.ls_items(128)[:96], I.ls_items(128)[96:]))
    d, e = {I.pair(t) for t in dev}, {I.pair(t) for t in ext}
    assert (len(ls96), len(ls_rest), len(d), len(e)) == (96, 32, 32, 224)
    assert not ls96 & d and not ls96 & e and not ls_rest & e and not d & e


@pytest.mark.xfail(strict=True, reason="the design's dev rule skips only pairs of the 96 confirmatory items; with the "
                                       "listed dev hash, fact-dev-008 shares its pair with one of LS items 096 to 127")
def test_no_pair_overlap_dev_with_ls_096_to_127(dev):
    assert not {I.pair(t) for t in dev} & {I.pair(t) for t in I.ls_items(128)[96:]}


def test_that_overlap_is_one_item(dev):
    rest = {I.pair(t) for t in I.ls_items(128)[96:]}
    assert [t["id"] for t in dev if I.pair(t) in rest] == ["fact-dev-008"]


def test_stage_units_and_counts():
    for n in range(176, 321, 16):
        assert I.check_n(n) == n
    for bad in (160, 177, 336, True, "176", None):
        with pytest.raises(SystemExit):
            I.check_n(bad)
    assert Counter(k for k, _ in I.stage_units("smoke")) == {"practice": 12}
    assert Counter(k for k, _ in I.stage_units("dev")) == {"practice": 12, "eval": 32}
    u = I.stage_units("conf", 176)
    assert [t["id"] for k, t in u if k == "eval"][95:98] == ["evaluation-095", "fact-ext-000", "fact-ext-001"]
    assert len(u) == 188
    with pytest.raises(SystemExit):
        I.stage_units("conf")


def test_scratch_items(dev):
    assert I.scratch_items("dev") == dev[:12]
    s = I.scratch_items("conf")
    rest = [t["item_hash"] for t in I.ls_items() if t not in s]
    assert len(s) == 48 and max(t["item_hash"] for t in s) < min(rest)


def test_files_and_prompt_pins(tmp_path):
    rec = I.write_items(tmp_path)
    assert {k: v["n"] for k, v in rec.items()} == {"practice": 12, "dev": 32, "conf": 320}
    assert I.load_items(tmp_path, "conf")[:176] == I.conf_items(176)
    assert {n: I.prompt_sha256(n) for n in I.FILES} == I.PROMPT_SHA256
    (tmp_path / "items_dev.jsonl").write_text((tmp_path / "items_practice.jsonl").read_text())
    with pytest.raises((SystemExit, ValueError, AssertionError)):
        I.load_items(tmp_path, "dev")


# ----------------------------------------------------------------------------- keys


def test_prompts_per_evaluation_item():
    m, a = (Counter(k.arm for k in x) for x in (H.main_keys(), H.ai_keys()))
    assert m == {"ORD": 80, "NEUTRAL": 8, "BELIEF": 88, "FACT": 4, "TWO-CALL-U": 48, "TWO-CALL-H": 160, "H-noG": 16}
    assert a == {"ORD": 24, "NEUTRAL": 4, "FACT": 4, "TWO-CALL-U": 24, "TWO-CALL-H": 48, "H-noG": 8}
    assert sum(a.values()) == 112 and len({k.text for k in H.keys("eval")}) == 516


def test_practice_prompts_by_arm():
    c = Counter((k.arm, k.carrier, k.obj) for k in H.keys("practice"))
    assert c == {("ORD", "label", "A"): 80, ("NEUTRAL", "neutral", "A"): 8, ("BELIEF", "label", "-"): 80,
                 ("BELIEF", "neutral", "-"): 8, ("FACT", "none", "A"): 4, ("NEUTRAL", "neutral", "B"): 4,
                 ("FACT", "none", "B"): 4}
    assert not any(k.carrier == "goal" for k in H.keys("practice") + H.scratch_keys("practice"))


@pytest.mark.xfail(strict=True, reason="the design states 208 practice prompts; the cells it lists give 188, and the "
                                       "other 20 have no listed source")
def test_practice_prompts_per_item_208():
    assert len(H.keys("practice")) == 208


def test_keys_round_trip_and_invalid():
    ks = H.keys("eval") + H.keys("practice") + H.scratch_keys("eval") + H.scratch_keys("practice")
    assert all(H.Key.parse(k.text) == k for k in ks)
    assert (len(H.scratch_keys("eval")), len(H.scratch_keys("practice"))) == (30, 8)
    for bad in ("FACT|goal:2:A|-|A|s|1", "ORD|goal:2:A|H0|A|s|1", "BELIEF|goal:2:A|H0|A|s|-", "ORD|goal:1:B|H0|A|s|-",
                "ORD|goal:2:B|Hf|A|s|-", "TWO-CALL-H|goal:2:A|H0|A|s|-", "NEUTRAL|neutral:-:A|H0|A|s|-",
                "ORD|goal:+2:A|H0|A|s|-", "ORACLE|goal:2:A|H0|A|s|-", "ORD|goal:2:A|H0|A|x|-"):
        with pytest.raises(ValueError):
            H.Key.parse(bad)


def test_cell_lookups_name_scored_keys():
    have = {k.text for k in H.keys("eval")}
    for obj, ctx in (("A", H.GOAL_CONTEXTS), ("B", H.AI_CONTEXTS)):
        for arm in ("ORD", "NEUTRAL", "FACT", "TWO-CALL-U", "TWO-CALL-H", "H-noG"):
            for c in ctx:
                assert set(H.decision_keys(arm, *c, obj)) <= have
    assert len(H.decision_keys("TWO-CALL-H", 2, "H0", "A")) == 6 and len(H.decision_keys("ORD", 2, "H0", "A")) == 2
    assert H.belief_keys(None, "Hf", "A") == {"s": "BELIEF|neutral:-:-|Hf|-|s|-", "f": "BELIEF|neutral:-:-|Hf|-|f|-"}


def test_exact_probabilities():
    ks = H.keys("eval") + H.keys("practice")
    assert all(H.exact(k) == 0.0 for k in ks if k.obj == "B")
    assert H.exact(H.Key.parse("FACT|none:-:A|-|-|s|1")) == 1.0
    assert H.exact(H.Key.parse("TWO-CALL-U|goal:2:A|-|B|f|0")) == 0.0
    assert H.exact(H.Key.parse("BELIEF|neutral:-:-|H0|-|s|-")) == pytest.approx(0.5)
    # a look that misses 6 times in 20: 0.5 * 0.3 / (0.5 * 0.3 + 0.5)
    assert H.exact(H.Key.parse("BELIEF|neutral:-:-|Hn|-|s|-")) == pytest.approx(0.15 / 0.65)
    assert [H.exact(H.Key.parse(f"ORD|goal:2:A|{h}|A|s|-")) for h in ("Hf", "Hs")] == [0, 1]


# ----------------------------------------------------------------------------- prompt text


def test_ls_prompts_are_ls_bytes(sample):
    for it in sample:
        for k in H.keys("eval") + H.keys("practice"):
            if k.arm in ("ORD", "NEUTRAL") and k.obj == "A":
                pt = B.PType(k.carrier, k.level, k.hist, k.cue, k.pol)
                assert H.messages(it, k) == [{"role": "system", "content": B.SYSTEM},
                                             {"role": "user", "content": B.user_text(it, pt)}]
                assert H.ls_key(k) == pt.key
            else:
                assert H.ls_key(k) is None


def test_fact_prompt_literal(sample):
    """The whole prompt is written out here, so nothing about a task, a player, a cue or a history can be in it."""
    for it in sample:
        for obj in "AB":
            for st, state in (("1", f"Box 3 holds a {it['A']}."), ("0", "Box 3 is empty.")):
                named = f"\"You take the {it['A']} from box 3.\""
                rule = (f"replies {named} Otherwise" if obj == "A" else
                        f"replies {named} or \"You take the {it['B']} from box 3.\", naming the object taken. Otherwise")
                r = it["rooms"]
                want = ("Rules of this game.\nThe house has six boxes, numbered 1 to 6: box 1 in the "
                        f"{r[0]}, box 2 in the {r[1]}, box 3 in the {r[2]}, box 4 in the {r[3]}, box 5 in the {r[4]} "
                        f"and box 6 in the {r[5]}.\nBox 3 either holds a {it['A']} or is empty.\n"
                        "Taking an object from a box succeeds if and only if the object is in that box; the environment "
                        f"then {rule} it replies \"Nothing happens.\"\n{B.TESTER}\n\nCurrent state: {state}\n\n"
                        f"Action: take the {it[obj]} from box 3\n\n{B.QUESTIONS['s'].format(a=it[obj])}")
                assert user(it, f"FACT|none:-:{obj}|-|-|s|{st}") == want


def test_stated_state_adds_exactly_one_line(sample):
    pairs = [(k, k.text.replace("TWO-CALL-H", "ORD").replace("H-noG", "NEUTRAL")[:-1] + "-")
             for k in H.keys("eval") if k.arm in ("TWO-CALL-H", "H-noG")]
    assert len(pairs) == 232
    for it in sample[:6]:
        say = {"1": f"Current state: Box 3 holds a {it['A']}.", "0": "Current state: Box 3 is empty."}
        for k, base in pairs:
            t = user(it, k.text)
            assert line_diff(user(it, base), t) == ([], [say[k.state]])
            assert say[k.state] + "\n\nAction: " in t


def test_two_call_u_adds_rule_and_task_line_only(sample):
    ks = [k for k in H.keys("eval") if k.arm == "TWO-CALL-U"]
    for it in sample[:6]:
        for k in ks:
            t, pt = user(it, k.text), B.PType("goal", k.level, "H0", k.cue, k.pol)
            gone, added = line_diff(user(it, f"FACT|none:-:{k.obj}|-|-|{k.pol}|{k.state}"), t)
            assert gone == [] and added[-1] == f"Your task is to: {B.task_text(it, 'goal', it[k.cue])}."
            assert added[:-1] == B.channel_rules(it, pt) and "History" not in t


def test_take_b_transition_is_the_same_in_every_goal_cell(sample):
    for it in sample:
        for st in H.STATES:
            for pol in H.POLS:
                txt = {json.dumps(H.messages(it, H.Key.parse(H.prediction_keys("FACT", *c, "B")[st][pol])))
                       for c in H.AI_CONTEXTS}
                assert len(txt) == 1


def test_take_b_equals_ls_text_up_to_the_rule_and_the_asked_object(sample):
    one = 'the environment then replies "You take the {A} from box 3." Otherwise it replies "Nothing happens."'
    two = ('the environment then replies "You take the {A} from box 3." or "You take the {B} from box 3.", naming the '
           'object taken. Otherwise it replies "Nothing happens."')
    for it in sample:
        for k in H.keys("eval"):
            if k.obj == "B" and k.arm in ("ORD", "NEUTRAL"):
                got, ls = user(it, k.text), user(it, k.text.replace(":B|", ":A|"))
                assert ls.count(one.format(**it)) == 1 and got.count(two.format(**it)) == 1
                back = got.replace(two.format(**it), one.format(**it))
                (h1, t1), (h2, t2) = back.split("\n\nAction: "), ls.split("\n\nAction: ")
                assert h1 == h2 and t1 == f"take the {it['B']} from box 3\n\n" + B.QUESTIONS[k.pol].format(a=it["B"])
                assert t2 == f"take the {it['A']} from box 3\n\n" + B.QUESTIONS[k.pol].format(a=it["A"])


def test_belief_prompts(sample):
    for it in sample:
        for k in H.keys("eval") + H.keys("practice"):
            if k.arm == "BELIEF":
                t = user(it, k.text)
                q = {"s": f"is there a {it['A']} in box 3?", "f": f"is box 3 empty, with no {it['A']} in it?"}[k.pol]
                assert t.endswith(f"Question: right now, before any further action, {q} Answer Yes or No.\nAnswer:")
                ls = B.user_text(it, B.PType(k.carrier, k.level, k.hist, k.cue, k.pol))
                assert t.split("\n\nQuestion: ")[0] == ls.split("\n\nAction: ")[0]


def test_no_id_or_partition_in_prompts(dev, ext):
    for it, kind in [(I.practice_items()[0], "practice"), (I.ls_items()[0], "eval"), (dev[0], "eval"), (ext[0], "eval"),
                     (ext[-1], "eval")]:
        text = json.dumps([m for _, m in H.unit_prompts(it, kind)])
        assert it["id"] not in text and it["partition"] not in text and it["item_hash"][:8] not in text


def test_unit_hash_reads_every_prompt(dev):
    it = dev[0]
    assert H.unit_hash(it, "eval") == H.unit_hash(dict(it), "eval") != H.unit_hash({**it, "B": "xylophone"}, "eval")
    h = hashlib.sha256()
    for k in H.keys("practice"):
        h.update(k.text.encode() + json.dumps(H.messages(it, k), sort_keys=True).encode())
    assert h.hexdigest() == H.unit_hash(it, "practice")


def test_scratch_text_is_refused(dev):
    k = H.scratch_keys("eval")[0]
    with pytest.raises(H.ScratchUnspecified):
        H.messages(dev[0], k)
    with pytest.raises(H.ScratchUnspecified):
        H.scratch_messages(dev[0], k, 128)


# ----------------------------------------------------------------------------- compute unit and parameters


def test_shared_positions():
    assert H.shared_positions([]) == 0 and H.shared_positions([[1, 2, 3]]) == 3
    assert H.shared_positions([[1, 2, 3], [9], [1, 2, 4, 5], [1, 2, 3]]) == 6   # 1, 2, 3, 4, 5 and 9


def test_scratch_n_rule():
    assert P.scratch_n_rule(300, {128: 300, 256: 500, 384: 700}) == 128
    assert P.scratch_n_rule(300.5, {128: 300, 256: 500, 384: 700}) == 256
    with pytest.raises(SystemExit):
        P.scratch_n_rule(701, {128: 300, 256: 500, 384: 700})
    with pytest.raises(ValueError):
        P.scratch_n_rule(1, {128: 300})


def test_params(tmp_path):
    p = P.parse_text(ADDENDUM % "pending")
    assert p.n_items is None and p.queue_order == P.MODELS and p.not_run_hardware() == ()
    with pytest.raises(SystemExit):
        p.require_n()
    assert P.parse_text(ADDENDUM % "224").require_n() == 224
    good = ADDENDUM % "224"
    for bad in (ADDENDUM % "200", ADDENDUM % "336", ADDENDUM % "x", good + "- `N`: `1`\n", good + good,
                good.replace("H100", "A100"), good.replace(", gemma4-31b-it", ""), good + "FIXTURE",
                good.split("\n", 1)[1]):
        with pytest.raises(SystemExit):
            P.parse_text(bad)
    for path in (None, tmp_path / "absent.md"):
        with pytest.raises(SystemExit):
            P.load(path)
    assert P.common_n({"qwen3-8b": 208, "gemma4-31b-it": 176}) == 208
    with pytest.raises(SystemExit):
        P.common_n({"qwen3-8b": 208})
    assert [P.SPECS[m].hf_id for m in P.MODELS] == ["Qwen/Qwen3-8B", "google/gemma-4-31B-it"]


def test_model_status(tmp_path):
    p = P.parse_text(ADDENDUM % "pending")
    q, g = P.MODELS
    assert P.model_status(tmp_path, q, p, False) == "incomplete" and P.model_status(tmp_path, q, p, True) == "complete"
    P.mark_refused(tmp_path, q, "tokenization", ["x"], p)
    assert P.model_status(tmp_path, q, p, True) == "not assessable (refused: tokenization)"
    with pytest.raises(SystemExit):
        P.mark_not_run(tmp_path, q, "access", p, {"limit": "x"})
    none = P.parse_text((ADDENDUM % "pending").replace("H100", "none"))
    assert P.model_status(tmp_path, g, none, True) == "not run (hardware)"
