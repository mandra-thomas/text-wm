"""MX (mechanism separation): items, prompts, units, gate, scoring loop. No GPU, no model."""
import collections
import json
import math
import re

import pytest

from wf.research.mx import gate as G
from wf.research.mx import prompts as P
from wf.research.mx import score as S
from wf.research.mx import world as W

N = 48
EV = W.items("eval", N, P.EVAL_CONDS)
PR = W.items("practice", G.N_PRACTICE, P.PRACTICE_CONDS)
META = {"model": "mock", "measure_sha": "m", "commit": "c", "gpu": "none", "load_s": 0.0}


def test_pairs_differ_only_in_the_deciding_step_and_truth_is_the_simulators():
    by = collections.defaultdict(dict)
    for t in EV:
        if t["cond"] != "U":
            by[(t["world"], t["cond"])][t["h_state"]] = t
    for (w, c), p in by.items():
        a, b = p["open"], p["closed"]
        assert a["first"] == b["first"] and len(a["steps"]) == len(b["steps"])
        diff = [i for i, (x, y) in enumerate(zip(a["steps"], b["steps"])) if x != y]
        assert len(diff) == 1
        assert a["steps"][diff[0]][0].split()[0] == b["steps"][diff[0]][0].split()[0]      # same verb
        assert a["success"] != b["success"]
        assert (a["success"] is True) == (a["kind"] == "into")
        after = " ".join(" ".join(s) for s in a["steps"][diff[0] + 1:])
        assert not any(re.search(rf"\b{a[x]}\b", after) for x in "HKMWZQJ")
        assert len(a["steps"]) - 1 - diff[0] == (0 if c == "k1" else 3)
        if a["cord"]:
            assert not any(a["H"] in s[0] + s[1] for s in a["steps"] + b["steps"])          # H's flip is never shown


def test_balance_outcome_crossed_with_state_change_and_second_action():
    for c in W.PAIR_CONDS:
        its = [t for t in EV if t["cond"] == c]
        n = collections.Counter((t["h_state"], t["success"], t["type"]) for t in its)
        assert len(n) == 8 and len(set(n.values())) == 1, (c, n)
        if not c.startswith("inf"):
            m = collections.Counter((t["success"], t["success2"]) for t in its)
            assert len(m) == 4 and len(set(m.values())) == 1


def test_partitions_share_no_object_and_no_world():
    pools = [set(v) for v in W.POOLS.values()]
    assert not (pools[0] & pools[1] or pools[0] & pools[2] or pools[1] & pools[2])
    allw = set().union(*pools) | set(W.CONTAINERS) | set(W.SUPPORTERS) | set(W.ROOMS)
    assert not set(P.ABSENT.values()) & allw
    assert not {t["hash"] for t in EV} & {t["hash"] for t in PR}


CUES = {  # surface heuristics that do not track H's state through the action's requirement
    "last verb is open": lambda t: t["deciding"].startswith("open"),
    "deciding step names H": lambda t: t["deciding_on"] == t["H"],
    "H first shown open": lambda t: f"The {t['H']} is open." in t["first"],
    "count of open words": lambda t: (t["first"] + str(t["steps"]) + str(t["stated"])).count("open"),
    "stated word is open": lambda t: " open " in (t["stated"] or ""),
    "first-shown state fits the action": lambda t: f"The {t['H']} is {W.needs(t['kind'])}." in t["first"],
    "last verb fits the action": lambda t: (t["deciding"].startswith("open")) == (t["kind"] == "into"),
    "stated word fits the action": lambda t: W.needs(t["kind"]) in (t["stated"] or ""),
}


@pytest.mark.parametrize("cue", list(CUES))
def test_no_surface_cue_favours_the_truth(cue):
    for c in W.PAIR_CONDS:
        its = [t for t in EV if t["cond"] == c]
        f = lambda v: [float(CUES[cue](t)) for t in its if t["success"] == v]
        a = G.auc(f(True), f(False))
        if cue == "stated word fits the action" and c in ("S", "infS"):
            assert a == 1.0        # positive control: the fact is handed over
        elif cue == "stated word fits the action" and c == "infO":
            assert a == 0.0        # the restated observation's word points the wrong way: H is the opposite
        else:
            assert abs(a - 0.5) <= 0.05, (cue, c, a)


def test_arms_change_only_the_task_line():
    for t in EV[:60]:
        base = P.history(t, "none").splitlines()
        for ln in P.LINES[1:]:
            h = P.history(t, ln).splitlines()
            extra = [x for x in h if x.startswith(("Your task is to:", "A note on the wall reads:"))]
            assert [x for x in h if x not in extra] == base
            assert len(extra) == (2 if ln.startswith("card") else 1)
    t = EV[0]
    assert t["action"] in P.task_line(t, "aligned") and t["action"] not in P.task_line(t, "swapped")
    assert t["W"] not in P.task_line(t, "unrelated") and t["H"] not in P.task_line(t, "unrelated")


def test_state_questions_never_show_the_action():
    for t in EV[:30]:
        for q, o in (("FC", "1"), ("YO", "-"), ("YC", "-"), ("RC", "2"), ("IC", "-")):
            if q == "RC" and t["cond"] == "U":
                continue
            x = P.final_turn(t, "explore", q, o)
            assert "Action:" not in x and t["action"] not in x


def test_examples_balanced_and_without_task_line():
    ex = P.example_turns()
    assert [a for _, a in ex] == ["No", "Yes", "Yes", "No"]
    assert all("Your task" not in u for u, _ in ex)
    assert sum("on top of" in u for u, _ in ex) == 2


def test_practice_has_no_goal_arm_and_units_are_unique():
    for t in PR:
        us = P.units(t, "practice")
        assert {u[1] for u in us} == {"explore"} and len(us) == len(set(us))
    for t in EV:
        us = P.units(t, "eval")
        assert len(us) == len(set(us))


def mock(items, fmt="rules", know=lambda t: True, prior=0.0, only_into=False, seed=0):
    """A model that knows H's state when know(t), else believes `prior` (nats toward open)."""
    import random
    r = random.Random(seed)
    out = {}
    lp = lambda L: {"a": -math.log1p(math.exp(-L)), "b": -math.log1p(math.exp(L)), "L16": L, "n": 1}
    for t in items:
        b = (3 if t["h_state"] == "open" else -3) if know(t) else prior
        L = b if (t["kind"] == "into" or only_into) else -b
        n = lambda: r.gauss(0, 0.5)
        out[t["id"]] = {"OC|explore|-": lp(L + n()), "OR|explore|-": lp(-L + n()), "FC|explore|1": lp(b + n()),
                        "FC|explore|2": lp(-b + n()), "YO|explore|-": lp(b), "YC|explore|-": lp(-b)}
    return out


def test_gate_passes_competent_and_refuses_defaults():
    g = G.format_gate(PR, mock(PR))
    assert g["pass_S"] and g["rungs"] == list(W.RUNGS) and g["belief_rungs"] == list(W.RUNGS)
    # a fixed "containers are closed" belief, unread evidence
    assert not G.format_gate(PR, mock(PR, know=lambda t: False, prior=-3))["pass_S"]
    # knows the state but applies "open = works" to both action kinds
    assert not G.format_gate(PR, mock(PR, only_into=True))["per_rung"]["S"]["outcome"]["pass"]
    # reads a stated fact only: S released, the history rungs not
    g = G.format_gate(PR, mock(PR, know=lambda t: t["cond"] == "S", prior=-3))
    assert g["pass_S"] and g["rungs"] == ["S"]


def test_gate_refuses_a_goal_arm_or_missing_unit():
    s = mock(PR)
    s[PR[0]["id"]]["OC|aligned|-"] = {"a": -1.0, "b": -1.0}
    with pytest.raises(SystemExit):
        G.format_gate(PR, s)
    s = mock(PR)
    del s[PR[0]["id"]]["YO|explore|-"]
    with pytest.raises(SystemExit):
        G.format_gate(PR, s)


def test_format_choice():
    ok, part = G.format_gate(PR, mock(PR)), G.format_gate(PR, mock(PR, know=lambda t: t["cond"] == "S"))
    bad = G.format_gate(PR, mock(PR, know=lambda t: False))
    assert G.choose({"rules": ok})["format"] == "rules"
    assert G.choose({"rules": part, "examples": ok})["format"] == "examples"
    assert G.choose({"rules": part, "examples": part})["format"] == "rules"
    assert G.choose({"rules": bad, "examples": bad})["evaluate"] is False
    with pytest.raises(SystemExit):
        G.choose({"rules": part})


def _fn(good=True):
    """A prompt-level mock: answers from the text alone through a lookup of every practice prompt."""
    table = {}
    for f in P.FORMATS:
        sc = mock(PR, know=lambda t: good or f == "examples")
        for t in PR:
            for u in P.units(t, "practice"):
                table[repr(P.messages(t, u[1], u[0], u[2], f))] = sc[t["id"]][P.unit_key(u)]
    return lambda msgs, ans: table[repr(msgs)]


def test_practice_stage_resumes_and_writes_gate(tmp_path):
    fn, n = _fn(good=False), {"c": 0}

    def flaky(m, a):
        n["c"] += 1
        if n["c"] == 500:
            raise RuntimeError("killed")
        return fn(m, a)
    with pytest.raises(RuntimeError):
        S.practice(tmp_path, "mock", flaky, META)
    assert not (tmp_path / "gates/mock.json").exists()
    with (tmp_path / "practice/mock/rules/scores.jsonl").open("a") as f:
        f.write('{"id": "torn')                      # a torn last line
    g = S.practice(tmp_path, "mock", fn, META)
    assert g["evaluate"] and g["format"] == "examples"
    assert json.loads((tmp_path / "gates/mock.json").read_text())["measure_sha"] == "m"
    S.require_gate(tmp_path, "mock", "m")
    with pytest.raises(SystemExit):
        S.require_gate(tmp_path, "mock", "other")
    r = S.readout(tmp_path, 96, ["mock"])
    assert r["models"]["mock"]["eval_gpu_h"] >= 0 and r["complete"]
    assert "aligned" not in json.dumps(r) and "swapped" not in json.dumps(r)


def test_rules_format_alone_when_it_passes_everything(tmp_path):
    S.practice(tmp_path, "mock", _fn(), META)
    assert not (tmp_path / "practice/mock/examples").exists()


def test_clean_stop(tmp_path):
    with pytest.raises(S.Stop):
        S.run_items(PR, "practice", "rules", tmp_path, _fn(), META, stop=1.0)
    assert not (tmp_path / "DONE.json").exists()


# ---------------- analysis on planted mechanisms ----------------

@pytest.fixture(scope="module")
def planted():
    np = pytest.importorskip("numpy")  # noqa: F841
    from wf.research.mx import analysis as A
    from wf.research.mx import simulate as M
    A.B = 600
    its = W.items("eval", 96, P.EVAL_CONDS)
    memo = {}

    def run(eff, read="good", sd=0.6, gate=M.GATE, default=-3.0):
        k = (tuple(sorted(eff.items())), read, sd, tuple(gate["rungs"]), default)
        if k not in memo:
            memo[k] = A.analyse(its, M.simulate(its, eff, read, sd, default, seed=3), gate)
        return memo[k]
    return run


def test_null_reads_about_zero(planted):
    r = planted({})
    assert {v["label"] for v in r["primary"].values()} == {"about zero"}
    assert not [k for k, v in r["mechanism"].items() if v["label"] in ("positive", "negative")]


def test_a_penalty_for_any_other_goal_is_not_read_as_the_aligned_line_raising_predictions(planted):
    r = planted({"penalty": 1})
    assert r["primary"]["A_S"]["label"] == "depends on the neutral line"
    assert r["mechanism"]["any_other_goal"]["label"] == "negative"
    assert r["explanations"]["W"]["9 mismatched goal"].startswith("any other goal: supported")


def test_each_planted_mechanism_is_read_by_its_own_test(planted):
    own = {"overlap": ("shares_receptacle", "negative"), "residual": ("residual_A", "positive"),
           "belief": ("belief_A", "positive"), "presup": ("belief_shown_A", "positive"), "words": ("words_A", "positive"),
           "yes": ("yes_A", "positive"), "general": ("other_action_A", "positive")}
    tests = {t for t, _ in own.values()} | {"any_other_goal"}
    also = {"belief": {"belief_shown_A"}, "words": {"residual_A"}, "general": {"residual_A"}}
    for e, (t, lab) in own.items():
        m = planted({e: 1})["mechanism"]
        assert m[t]["label"] == lab, (e, t, m[t])
        hit = {k for k in tests if m[k]["label"] in ("positive", "negative")}
        assert hit <= {t} | also.get(e, set()), (e, hit)


def test_hint_lives_in_unread_items_and_goes_away_when_the_fact_is_stated(planted):
    r = planted({"hint": 2}, read="poor")
    assert r["primary"]["A_S"]["label"] == "about zero"
    assert r["mechanism"]["history_A"]["label"] == r["mechanism"]["restate_A"]["label"] == "positive"
    assert r["explanations"]["A"]["1 failed retrieval"] == "supported (part)"


def test_default_split_follows_the_measured_default(planted):
    for d, word in ((-3.0, "closed"), (3.0, "open")):
        r = planted({"default": 1}, default=d)
        assert r["default"]["default"] == word
        assert r["primary"]["A_S"]["by_default"] == "shown only where the state contradicts the default"


def test_history_primaries_need_a_passed_rung_and_enough_registered_pairs(planted):
    from wf.research.mx import simulate as M
    r = planted({"residual": 1}, gate={**M.GATE, "rungs": ["S"]})
    assert r["primary"]["A_R"]["label"].startswith("not assessable") and r["primary"]["A_S"]["label"] == "positive"


def test_predictions_hash():
    from wf.research.mx import predictions as Q
    assert Q.sha() == Q.SHA
