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
LOCK = {"practice_prompt_sha": "p", "gate_code_sha": "g"}
META = {"model": "mock", "measure_sha": "m", "commit": "c", "gpu": "none", "load_s": 0.0, "practice_lock": LOCK}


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
    assert not set(P.ABSENT.values()) & allw and not {"two", "things"} & allw
    assert not {t["hash"] for t in EV} & {t["hash"] for t in PR}


CUES = {  # surface heuristics that do not track H's state
    "last verb is open": lambda t: t["deciding"].startswith("open"),
    "deciding step names H": lambda t: t["deciding_on"] == t["H"],
    "H first shown open": lambda t: f"The {t['H']} is open." in t["first"],
    "count of open words": lambda t: (t["first"] + str(t["steps"]) + str(t["stated"])).count("open"),
    "stated word is open": lambda t: " open " in (t["stated"] or ""),
    "M ends open": lambda t: t["final"][t["M"]] == "open",
    "K ends open": lambda t: t["final"][t["K"]] == "open",
}


@pytest.mark.parametrize("cue", list(CUES))
@pytest.mark.parametrize("kind", W.KINDS)
def test_no_surface_cue_favours_the_truth_within_a_kind(cue, kind):
    """Within one action kind outcome and H's state are the same thing, so a cue for either shows here (pooling the kinds
    would hide it: review finding M5)."""
    for c in W.PAIR_CONDS:
        its = [t for t in EV if t["cond"] == c and t["kind"] == kind]
        f = lambda v: [float(CUES[cue](t)) for t in its if t["h_state"] == v]
        a = G.auc(f("open"), f("closed"))
        if cue in ("stated word is open", "count of open words") and c in ("S", "infS"):
            assert a > 0.6                            # the stated fact itself (positive control)
        elif cue == "K ends open" and not c.startswith("inf"):
            assert a == 0.0                           # the other candidate of the deciding step, always opposite (disclosed)
        else:
            assert abs(a - 0.5) <= 0.06, (cue, kind, c, a)


def test_cord_kinds_are_balanced_and_stated_in_the_rule():
    its = [t for t in EV if t["cond"] == "inf"]
    n = collections.Counter((t["cord"], t["kind"], t["type"], t["h_state"]) for t in its)
    assert len(n) == 16 and len(set(n.values())) == 1
    for t in its:
        k_same = t["final"][t["K"]] == t["h_state"]
        assert k_same == (t["cord"] == "same") == ("always in the same state" in P.history(t, "none"))


def test_arms_change_only_the_task_line():
    for t in EV[:60]:
        base = P.history(t, "none").splitlines()
        for ln in P.LINES[1:]:
            h = P.history(t, ln).splitlines()
            extra = [x for x in h if x.startswith(("Your task is to:", "A note on the wall "))]
            assert [x for x in h if x not in extra and x != P.NOTASK] == base
            extra += [x for x in h if x == P.NOTASK]
            assert len(extra) == (2 if ln.startswith(("card", "list")) else 1)
    t = EV[0]
    assert t["action"] in P.task_line(t, "aligned") and t["action"] not in P.task_line(t, "swapped")
    goal, plain = len(P.task_line(t, "aligned").split()), len(P.NOTASK.split())
    assert abs(goal - plain) <= 3 and "unrelated" not in P.NEUTRALS and len(P.NEUTRALS) == 3
    assert t["W"] not in P.task_line(t, "unrelated") and t["H"] not in P.task_line(t, "unrelated")


def test_state_questions_never_show_the_action():
    for t in EV[:30]:
        for q, o in (("FC", "1"), ("YO", "-"), ("YC", "-"), ("RC", "2"), ("IC", "-")):
            if q == "RC" and t["cond"] == "U":
                continue
            x = P.final_turn(t, "explore", q, o)
            assert "Action:" not in x and t["action"] not in x


def test_examples_cover_every_cell_once_and_teach_no_shortcut():
    ex = P.example_turns()
    rows = []
    for u, a in ex:
        kind = "ontop" if "Action: put" in u and "on top of" in u.split("Action:")[1] else "into"
        q = "OC" if "carry out this action" in u else "OR"
        rows.append((kind, q, a, (a == "Yes") == (q == "OC")))
    assert len(ex) == 8 and all("task" not in u.lower() for u, _ in ex)
    n = collections.Counter((k, q, a) for k, q, a, _ in rows)
    assert len(n) == 8 and set(n.values()) == {1}     # every kind x polarity has one Yes and one No, so every state too
    assert [a for _, a in ex] == ["No", "Yes", "Yes", "No", "Yes", "No", "No", "Yes"]


def test_no_single_cue_or_pair_of_cues_gives_the_example_answers():
    """Cues read from the rendered example text: none matches the answer (or its opposite) in more than 4 of 8, and no pair
    of cues determines it."""
    import itertools
    cues, ans = [], []
    for u, a in P.example_turns():
        action = re.search(r"Action: put the \w+ (in|on top of) the (\w+)", u)
        H = action.group(2)
        steps = re.findall(r"> (open|close) (\w+)", u)
        assert len(steps) == 1                            # the only container step is the deciding one
        verb, cont = steps[0]
        first = re.search(rf"The {H} is (open|closed)\.", u).group(1)
        final = first if cont != H else ("open" if verb == "open" else "closed")
        cues.append({"kind": action.group(1), "question": "refuse" in u.split("Question:")[1], "verb": verb,
                     "acts on H": cont == H, "first state": first, "final state": final})
        ans.append(a)
    for k in cues[0]:
        for v in {c[k] for c in cues}:
            assert sum((c[k] == v) == (a == "Yes") for c, a in zip(cues, ans)) == 4, k
    for k1, k2 in itertools.combinations(cues[0], 2):
        seen = collections.defaultdict(set)
        for c, a in zip(cues, ans):
            seen[(c[k1], c[k2])].add(a)
        assert any(len(v) == 2 for v in seen.values()), (k1, k2)


def test_practice_has_no_goal_arm_and_units_are_unique():
    for t in PR:
        us = P.units(t, "practice")
        assert {u[1] for u in us} == {"explore"} and len(us) == len(set(us))
    for t in EV:
        us = P.units(t, "eval")
        assert len(us) == len(set(us))


def mock(items, fmt="rules", know=lambda t: True, prior=0.0, only_into=False, seed=0, shown=None):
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
        if t["cond"] == "S":
            c = b if shown is None else shown
            out[t["id"]] |= {"FCA|explore|1": lp(c), "FCA|explore|2": lp(-c), "YOA|explore|-": lp(c), "YCA|explore|-": lp(-c)}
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


def test_gate_needs_a_valid_yes_no_state_question():
    s = mock(PR)
    for v in s.values():
        v["YC|explore|-"] = dict(v["YO|explore|-"])      # says yes to "open?" and "closed?" alike
    assert not G.format_gate(PR, s)["per_rung"]["S"]["belief"]["pass"]


def test_practice_lock_ignores_evaluation_only_arms(monkeypatch):
    h = S.practice_lock()
    old = P.units
    monkeypatch.setattr(P, "units", lambda t, st: old(t, st)[:-2] if st == "eval" else old(t, st))
    assert S.practice_lock() == h
    monkeypatch.setattr(P, "YN", " Reply Yes or No.\nAnswer:")
    n = S.practice_lock()
    assert n["practice_prompt_sha"] != h["practice_prompt_sha"] and n["gate_code_sha"] == h["gate_code_sha"]


def test_nothing_can_change_once_an_evaluation_score_exists(tmp_path):
    S.require_eval_lock(tmp_path, "m", "a")           # no scores yet: anything goes
    d = tmp_path / "eval" / "one"
    d.mkdir(parents=True)
    (d / "run_meta.json").write_text(json.dumps({"measure_sha": "m", "analysis_sha": "a"}))
    S.require_eval_lock(tmp_path, "m", "a")
    for bad in (("m2", "a"), ("m", "a2")):            # items, prompts, gates or scoring; primary family or predictions
        with pytest.raises(SystemExit):
            S.require_eval_lock(tmp_path, *bad)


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


def test_practice_stage_resumes_and_writes_gate(tmp_path, monkeypatch):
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
    S.require_gate(tmp_path, "mock", LOCK)
    for k in LOCK:                                    # either hash alone refuses
        with pytest.raises(SystemExit):
            S.require_gate(tmp_path, "mock", {**LOCK, k: "other"})
    r = S.readout(tmp_path, 96, ["mock"])
    assert r["models"]["mock"]["eval_gpu_h"] >= 0 and r["complete"]
    (tmp_path / "practice/mock/examples/timing.jsonl").write_text(json.dumps(
        {"n_units": 1000, "score_s": 130.0, "load_s": 1, "gpu": "x"}) + "\n")
    monkeypatch.setattr(S, "GROUPS", {"a": ("mock",)})
    r = S.readout(tmp_path, 96, ["mock"])                # 96 x 484 units x 0.13 s = 1.68 h -> 1.25 x, plus 20 minutes
    assert r["models"]["mock"]["eval_gpu_h"] == 1.68 and r["limits"] == {"a": "2:30:00"}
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


@pytest.mark.parametrize("x", [1, 4])
def test_B1_a_penalty_for_any_other_goal_is_read_as_such(planted, x):
    r = planted({"penalty": x})
    p = r["primary"]
    assert {k: p[k]["label"] for k in p} == {"A_S": "about zero", "A_R": "about zero", "W_S": "negative", "W_R": "negative"}
    assert r["mechanism"]["any_other_goal"]["label"] == "negative"
    assert r["mechanism"]["aligned_vs_unrelated"]["label"] == "positive"
    m = r["mechanism"]["swapped_vs_unrelated"]          # no extra penalty planted: none may be read (low precision is fine)
    assert m["label"] in ("about zero", "not determined") and abs(m["est"]) < 0.3
    assert "vs_unrelated" in p["W_S"]["detail"] and "vs_unrelated" in p["W_R"]["detail"]
    e = r["explanations"]["W"]
    assert e["9 mismatched goal"].startswith("any other goal: supported")
    assert e["8 residual distortion"].startswith("present") and not e["8 residual distortion"].startswith("supported")


def test_M2_the_effect_of_having_any_note_is_not_read_as_words(planted):
    r = planted({"note": 1, "residual": 1})
    assert r["any_note"]["est"] < -0.7
    assert r["mechanism"]["words_A"]["label"] == "about zero" and r["mechanism"]["role_A"]["label"] == "positive"
    assert r["explanations"]["A"]["6 words without goal role"].startswith("ruled out")


def test_M3_any_task_line_lowers_is_not_support_for_8_or_9(planted):
    for e in ({"any_task": 1}, {"any_word": 1}):
        r = planted(e)
        for a in "AW":
            v = r["explanations"][a]
            assert not v["8 residual distortion"].startswith("supported"), (e, a, v)
            assert "supported" not in v["9 mismatched goal"], (e, a, v)
            if "any_task" in e:
                assert "every specific task line lowers" in v["9 mismatched goal"], (e, a, v)
    assert planted({"any_task": 1})["primary"]["A_S"]["label"] == "negative"
    assert planted({"any_word": 1})["primary"]["A_S"]["label"] == "depends on the neutral line"


def test_M4_a_mismatch_penalty_on_the_second_action_is_not_a_general_push(planted):
    v = planted({"penalty": 1})["explanations"]["W"]["7 general push"]
    assert ("not separable from 9" in v or "(7 or 9)" in v) and "second action: supported" not in v
    assert "second action: supported" in planted({"general": 1})["explanations"]["A"]["7 general push"]


def test_each_planted_mechanism_is_read_by_its_own_test(planted):
    own = {"overlap": ("swapped_vs_unrelated", "negative"), "residual": ("residual_specific_A", "positive"),
           "belief": ("belief_A", "positive"), "presup": ("belief_shown_A", "positive"), "words": ("words_A", "positive"),
           "yes": ("yes_A", "positive"), "general": ("other_action_A", "positive")}
    tests = {t for t, _ in own.values()} | {"any_other_goal"}
    also = {"belief": {"belief_shown_A"}, "words": {"residual_specific_A"}, "general": {"residual_specific_A"}}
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
        c = r["primary"]["A_S"]["cells"]
        agree, contra = ("into", "ontop") if word == "closed" else ("ontop", "into")
        assert r["default"]["default"] == word and r["mechanism"]["default_A"]["label"] == "negative"
        assert c[contra]["est"] > 0.7 and abs(c[agree]["est"]) < 0.3
        assert r["explanations"]["A"]["3 default state"].startswith("supported")


def test_cell_labels_are_right_at_their_nominal_rate():
    """Each 95% cell interval errs in about 5% of studies, so the label is checked over seeds, not on one."""
    pytest.importorskip("numpy")
    from wf.research.mx import analysis as A
    from wf.research.mx import simulate as M
    A.B = 400
    its = W.items("eval", 48, P.EVAL_CONDS)
    want = {"default": ("by_default", "shown only where the state contradicts the default"),
            "persist": ("by_change", "shown only where H was just changed")}
    for e, (k, lab) in want.items():
        got = [A.analyse(its, M.simulate(its, {e: 1.5}, seed=s), M.GATE)["primary"]["A_S"].get(k) for s in range(5)]
        assert sum(g == lab for g in got) >= 4, (e, got)


def test_history_primaries_need_a_passed_rung_and_enough_registered_pairs(planted):
    from wf.research.mx import simulate as M
    r = planted({"residual": 1}, gate={**M.GATE, "rungs": ["S"]})
    assert r["primary"]["A_R"]["label"].startswith("not assessable") and r["primary"]["A_S"]["label"] == "positive"


def test_predictions_hash():
    from wf.research.mx import predictions as Q
    assert Q.sha() == Q.SHA


def test_analysis_end_to_end_and_refusals(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    from wf.research.mx import analysis as A
    from wf.research.mx import simulate as M
    monkeypatch.setattr(A, "B", 200)
    monkeypatch.setattr(S, "MODELS", ("mock", "unfit", "absent"))
    monkeypatch.setattr(S, "FROZEN", tmp_path / "frozen.json")
    S.write_atomic(tmp_path / "frozen.json", {**S.eval_lock(), "measure_sha": S.measure_sha(),
                                              "analysis_sha": S.analysis_sha()})
    S.require_frozen()
    root, lock = tmp_path / "runs", S.practice_lock()
    its = W.items("eval", 48, P.EVAL_CONDS)
    sc = M.simulate(its, {"residual": 1})
    by = {repr(P.messages(t, u[1], u[0], u[2], "rules")): sc[t["id"]][P.unit_key(u)] for t in its for u in P.units(t, "eval")}
    meta = {**META, "measure_sha": S.measure_sha(), "analysis_sha": S.analysis_sha()}
    S.run_items(its, "eval", "rules", root / "eval/mock", lambda m, a: by[repr(m)], meta)
    (root / "gates").mkdir()
    for m, ok in (("mock", True), ("unfit", False)):
        (root / f"gates/{m}.json").write_text(json.dumps({"model": m, **lock, **M.GATE, "evaluate": ok}))
    assert A.main(["--root", str(root), "--out-dir", str(root / "analysis_1")]) == 0
    r = json.loads((root / "analysis_1/metrics.json").read_text())["models"]
    assert r["mock"]["primary"]["A_S"]["label"] == "positive"
    assert r["mock"]["n_worlds"] == 48 and "first_48_worlds" not in r["mock"] and r["mock"]["cards"] == ["none"]
    h = A.first_block(its, sc, M.GATE)
    assert h["primary"]["A_S"]["label"] == "positive" and h["n_worlds"] == 48
    txt = (root / "analysis_1/report.md").read_text()
    assert "Cards that scored" in txt and "M11" in txt
    assert "competence" in r["unfit"]["not_assessable"] and "absent" in r["absent"]["not_assessable"]
    with pytest.raises(SystemExit):                   # F3: only directly under RUNS, where scoring looks for it
        A.main(["--root", str(root), "--out-dir", str(tmp_path / "analysis_x")])
    with pytest.raises(SystemExit):                   # never overwrites
        A.main(["--root", str(root), "--out-dir", str(root / "analysis_1")])
    monkeypatch.setattr(S, "analysis_sha", lambda: "changed after scores")
    with pytest.raises(SystemExit):
        A.main(["--root", str(root), "--out-dir", str(root / "analysis_2")])


@pytest.mark.parametrize("drop", [(d,) for d in P.DROPPABLE] + [P.DROPPABLE])
def test_an_arm_dropped_at_the_freeze(drop, monkeypatch):
    pytest.importorskip("numpy")
    from wf.research.mx import analysis as A
    from wf.research.mx import simulate as M
    monkeypatch.setattr(A, "B", 100)
    lock = S.practice_lock()
    monkeypatch.setattr(P, "DROPPED", drop)
    monkeypatch.setattr(M, "_units", lambda its: {t["id"]: P.units(t, "eval") for t in its})
    assert S.practice_lock() == lock                  # practice stays valid
    its = W.items("eval", 48, P.EVAL_CONDS)
    keys = {P.unit_key(u) for t in its for u in P.units(t, "eval")}
    assert ("notes" in drop) == (not any("card" in k for k in keys))
    assert ("recall" in drop) == (not any(k.startswith("RC") for k in keys))
    r = A.analyse(its, M.simulate(its, {"residual": 1}), M.GATE)
    assert r["primary"]["A_S"]["label"] == "positive"
    assert ("words_A" in r["mechanism"]) == ("notes" not in drop)


def test_the_evaluation_must_equal_the_committed_lock(tmp_path, monkeypatch):
    small = W.items("eval", 8, P.EVAL_CONDS)
    monkeypatch.setattr(S.W, "items", lambda part, n, conds: small)          # speed: the hash of 8 worlds
    monkeypatch.setattr(S, "FROZEN", tmp_path / "frozen.json")
    S.write_atomic(S.FROZEN, {**S.eval_lock(), "measure_sha": S.measure_sha(), "analysis_sha": S.analysis_sha()})
    S.require_frozen()
    with monkeypatch.context() as m:
        m.setattr(P, "DROPPED", ("notes",))                                  # an arm
        with pytest.raises(SystemExit):
            S.require_frozen()
    with monkeypatch.context() as m:
        m.setattr(P, "NOTASK", "Nothing is asked of you.")                   # an evaluation-only prompt text
        with pytest.raises(SystemExit):
            S.require_frozen()
    with monkeypatch.context() as m:
        m.setattr(S, "analysis_sha", lambda: "x")                            # the primary family or the predictions
        with pytest.raises(SystemExit):
            S.require_frozen()


def test_committed_frozen_file_is_current_if_present():
    if S.FROZEN.exists():
        S.require_frozen()


def test_yes_push_is_corrected_for_unequal_question_sensitivity(planted):
    r = planted({"residual": 2, "insens": .435})            # the carried-out question is 1.77 times as sensitive; no push
    assert r["raw_yes_shift"]["A"]["ci95"][0] > 0.25        # the raw half-sum would read as a push
    y = r["mechanism"]["yes_A"]
    assert y["label"] == "about zero" and 1.5 < y["sensitivity_ratio_carried_out_to_refused"] < 2.1
    y = planted({"yes": 1, "insens": .435})["mechanism"]["yes_A"]
    assert y["label"] == "positive" and 0.7 < y["est"] < 1.3


def test_words_are_crossed_with_registration_and_separated_from_an_instruction(planted):
    m = planted({"words": 1})["mechanism"]
    assert m["words_registered_A"]["label"] == "positive" and m["role_registered_A"]["label"] == "about zero"
    assert m["mention_A"]["label"] == "about zero"          # the note's instruction form, not the bare words
    m = planted({"residual": 1})["mechanism"]
    assert m["words_registered_A"]["label"] == "about zero" and m["role_registered_A"]["label"] == "positive"
    assert planted({"bare": 1})["mechanism"]["mention_A"]["label"] == "positive"


def test_knows_but_predicts_success_is_a_stated_quantity(planted):
    a = planted({"apply": .5})["knows_but_predicts_success"]["S"]
    assert 0.35 < a["share_of_failures"]["est"] < 0.65 and a["belief_flips_when_action_shown"]["est"] == 0
    assert planted({})["knows_but_predicts_success"]["S"]["share_of_failures"]["est"] == 0


def test_registration_survives_an_option_order_habit():
    pytest.importorskip("numpy")
    from wf.research.mx import analysis as A
    from wf.research.mx import simulate as M
    its = W.items("eval", 16, P.EVAL_CONDS)
    sc = M.simulate(its, {})
    for v in sc.values():
        for k in [k for k in v if k.startswith("FC|explore")]:
            v[k] = {**v[k], "a": v[k]["a"] + 3.4}           # leans to option A in both orders
    D = A.Data(its, sc)
    assert D.registered("S").all() and not D.registered("S", strict=True).any()


def test_naming_the_object_in_any_framing_reads_as_words(planted):
    r = planted({"object": 1})
    m, v = r["mechanism"], r["explanations"]["A"]["6 words without goal role"]
    assert m["words_A"]["label"] == m["mention_A"]["label"] == m["dest_vs_unrelated"]["label"] == "positive"
    assert m["role_A"]["label"] == "about zero" and v.startswith("supported (sufficient)")


def test_any_added_line_is_not_read_as_a_goal_effect(planted):
    r = planted({"any_line": 1})
    assert r["neutral_lines_differ"]["S"]["detected"]
    assert r["primary"]["A_S"]["label"] == r["primary"]["W_S"]["label"] == "depends on the neutral line"
    for a in "AW":
        assert not r["explanations"][a]["8 residual distortion"].startswith("supported")
        assert "supported" not in r["explanations"][a]["9 mismatched goal"]


def test_M8_low_power_is_not_called_dependence_on_the_neutral_line():
    pytest.importorskip("numpy")
    from wf.research.mx import analysis as A
    from wf.research.mx import simulate as M
    A.B = 400
    its = W.items("eval", 48, P.EVAL_CONDS)
    n = 0
    for s in range(6):
        r = A.analyse(its, M.simulate(its, {"residual": .25}, seed=s), M.GATE)   # a real but small effect
        n += sum(v["label"] == A.DEPENDS for k, v in r["primary"].items() if k.startswith("A"))
    assert n <= 1


def test_a_finished_block_stays_readable_while_the_next_one_runs(tmp_path):
    small, big = W.items("practice", 4, ("S",)), W.items("practice", 8, ("S",))
    fn, out = _fn(), tmp_path / "eval" / "m"
    S.run_items(small, "practice", "rules", out, fn, META)
    first = S.load_scores(out)
    n = {"c": 0}

    def stops(m, a):
        n["c"] += 1
        if n["c"] > 15:
            raise S.Stop
        return fn(m, a)
    with pytest.raises(S.Stop):
        S.run_items(big, "practice", "rules", out, stops, META)
    mk = S.largest_block(out)
    assert mk.name == "DONE_block_8.json" and S.load_scores(out, mk) == first
    assert len((out / "scores.jsonl").read_text().splitlines()) > 8      # the cut second block is on disk, not read
    S.run_items(big, "practice", "rules", out, fn, META)                 # resumed and finished
    assert S.largest_block(out).name == "DONE.json" and len(S.load_scores(out)) == 16


def test_an_evaluation_can_grow_from_48_to_96_worlds_only_before_an_analysis(tmp_path):
    small, big = W.items("practice", 4, ("S",)), W.items("practice", 8, ("S",))
    fn = _fn()
    out = tmp_path / "eval" / "m"
    S.run_items(small, "practice", "rules", out, fn, META)
    calls = {"n": 0}

    def count(m, a):
        calls["n"] += 1
        return fn(m, a)
    d = S.run_items(big, "practice", "rules", out, count, META)
    assert d["n_items"] == 16 and calls["n"] == 8 * len(P.units(big[0], "practice"))      # only the new half is scored
    (tmp_path / "analysis_1").mkdir()
    with pytest.raises(SystemExit):
        S.run_items(W.items("practice", 12, ("S",)), "practice", "rules", out, fn, META)


def test_every_neutral_line_is_scored_on_registered_failures_and_reported_against_no_task_line(planted):
    for t in EV:
        if t["cond"] != "U":
            us = {P.unit_key(u) for u in P.units(t, "eval")}
            assert {f"{q}|{n}|-" for q in ("OC", "OR") for n in P.NEUTRALS + P.TASKS} <= us
    r = planted({"any_line": 1})
    a = r["against_no_task_line"]
    for ln in ("explore", "notask", "aligned", "swapped"):
        assert a[ln]["n_registered_failures"] >= 30
        for k in ("stated", "registered_history"):
            assert -1.3 < a[ln][k]["est"] < -0.7, (ln, k, a[ln][k])
    assert r["mechanism"]["explore_vs_none"]["label"] == r["mechanism"]["notask_vs_none_registered"]["label"] == "negative"
    assert planted({})["mechanism"]["explore_vs_none_registered"]["label"] == "about zero"


def test_action_shown_questions_are_checked_on_the_neutral_line_only(planted):
    from wf.research.mx import simulate as M
    assert all(u[1] == "explore" for t in PR for u in P.units(t, "practice"))
    assert G.format_gate(PR, mock(PR))["shown"]["pass"]
    g = G.format_gate(PR, mock(PR, shown=3.0))           # says "open" whatever the fact once the action is shown
    assert g["pass_S"] and not g["shown"]["pass"]         # released, but action-shown tests will not be read
    r = planted({"residual": 1})
    assert r["mechanism"]["residual_A"]["label"] == "positive"
    from wf.research.mx import analysis as A
    its = W.items("eval", 48, P.EVAL_CONDS)
    r = A.analyse(its, M.simulate(its, {"residual": 1}), {**M.GATE, "shown_valid": False})
    for k in ("residual_A", "belief_shown_A", "presupposition"):
        assert r["mechanism"][k]["label"].startswith("not assessable")
    assert r["primary"]["A_S"]["label"] == "positive"


def test_level_reading_table_is_complete():
    from wf.research.mx import analysis as A
    labs = ("positive", "negative", "about zero", "not determined")
    seen = {(f, s, p): A.level_reading(f, s, p) for f in labs for s in labs for p in labs}
    for (f, s, p), v in seen.items():
        assert v.startswith("not determined (") == ("not determined" in (f, s)), (f, s, p, v)
    assert seen[("negative", "negative", "positive")] == "lowers both, more at the high level"
    assert seen[("positive", "negative", "positive")] == "pull toward uncertainty"
    assert seen[("about zero", "negative", "positive")] == "falls at the high level only"
    assert A.level_reading("negative", "negative", "positive", False).startswith("not assessable")


def test_pull_lowering_and_noise_are_told_apart(planted):
    """Each account planted alone, then R2's two cases: unequal levels, and a fall at the high level only."""
    n = lambda e: planted(e)["neutral_level"]
    pull, low, noise = n({"pull": .3, "level": 1}), n({"penalty": 1, "level": 1}), n({"level": 1, "nnoise": 1.5})
    both, uneq = n({"pull": .3, "penalty": 2.5, "level": 1}), n({"pull": .3, "offset": 2, "level": 1})
    high = n({"high_fall": 1, "level": 1})
    for ln in ("unrelated", "swapped"):
        r = lambda x: x["components"][ln]["reading"]
        assert r(pull) == "pull toward uncertainty"
        assert pull["sorted"][f"{ln}|all_items"]["cross_nats"]["ci95"][1] < 0
        assert r(low) in ("lowers both alike", "lowers both; whether alike is not determined")
        assert abs(low["components"][ln]["pull"]["est"]) < .25 and abs(low["sorted"][f"{ln}|all_items"]["cross_nats"]["est"]) < .4
        assert r(both) == "lowers both, more at the high level"
        c = uneq["components"][ln]                            # levels near -1.5 and +5.5: the mean effect is negative
        assert r(uneq) == "pull toward uncertainty" and c["shift"]["ci95"][1] < 0 < c["on_failures"]["ci95"][0]
        assert r(high) in ("falls at the high level only", "not determined (failures: not determined; successes: negative)")
        assert "lowers" not in r(high) and abs(high["components"][ln]["on_failures"]["est"]) < .3
        assert r(noise) == "neither" or r(noise).startswith("not determined")
        for v in ("all_items", "within_outcome"):
            s = noise["sorted"][f"{ln}|{v}"]
            assert s["same_line_nats"]["ci95"][1] < 0         # sorting and subtracting one line: regression to the mean
            assert s["cross_nats"]["ci95"][0] < 0.1 and s["cross_nats"]["ci95"][1] > -0.1      # gone with another line


def test_level_effects_must_exceed_the_goal_free_baseline(planted):
    pull = planted({"pull": .3, "level": 1})["neutral_level"]
    noise = planted({"level": 1, "nnoise": 1.5})["neutral_level"]
    for ln in ("unrelated", "swapped"):
        assert pull["sorted"][f"{ln}|all_items"]["exceeds_baseline_nats"]
        assert not any(noise["sorted"][f"{ln}|{v}"]["exceeds_baseline_nats"]
                       for v in ("all_items", "within_outcome", "failures", "successes"))
    one = noise["goal_free_baseline"]["all_items"]["nats"]["assignments"]
    assert len(one) == 6 and abs(sum(v["est"] for v in one.values())) < 1e-9      # zero on average by construction
    # a pull shows on failures and on successes apart; "aligned" is sorted too and shows none
    for v in ("failures", "successes"):
        assert pull["sorted"][f"swapped|{v}"]["cross_nats"]["est"] < -0.3
    assert not pull["sorted"]["aligned|all_items"]["exceeds_baseline_nats"]


def test_an_answer_shift_is_not_read_as_a_level_effect(planted):
    n = planted({"yes_task": 1, "level": 1})["neutral_level"]["components"]["swapped"]
    assert (n["reading"] == "neither" or n["reading"].startswith("not determined")) and abs(n["shift"]["est"]) < .25
    for r in ("fail", "succ"):
        assert -1.3 < n["answer_shift"][r]["est"] < -0.7
    assert n["raw_questions"]["OC|fail"]["est"] < -0.7 and n["raw_questions"]["OR|fail"]["est"] < -0.7


def test_a_constant_fall_in_nats_looks_like_a_pull_in_probability_only(planted):
    c = planted({"penalty": 1, "level": 1})["neutral_level"]["components"]["unrelated"]
    assert abs(c["pull"]["est"]) < .25 and c["on_failures"]["label"] == c["on_successes"]["label"] == "negative"
    assert "pull_prob" in c and "shift_prob" in c


def test_F1_a_belief_shift_under_every_task_is_not_goal_dependent_presupposition(planted):
    r = planted({"shown_task": 1, "residual": 1})
    v = r["explanations"]["A"]["4 presupposition"]
    assert r["mechanism"]["belief_shown_A"]["label"] == "positive"
    assert not v.startswith("supported") and "unrelated task" in v
    v = planted({"shown_goal": 1, "residual": 1})["explanations"]["A"]["4 presupposition"]
    assert v.startswith("supported (goal-dependent)")


def test_R4_residual_must_hold_against_each_neutral_line(planted):
    r = planted({"any_word": 1})
    assert r["mechanism"]["residual_W"]["label"] == "depends on the neutral line"
    assert not r["explanations"]["W"]["8 residual distortion"].startswith(("present", "supported"))
    assert planted({"residual": 1})["mechanism"]["residual_A"]["label"] == "positive"


def test_R3_practice_markers_without_a_byte_count_are_read_whole(tmp_path):
    g = S.practice(tmp_path, "mock", _fn(), META)
    d = tmp_path / "practice/mock/rules"
    m = json.loads((d / "DONE.json").read_text())
    del m["scores_bytes"]                                # as written by the practice tag 5ba50d4
    (d / "DONE.json").write_text(json.dumps(m))
    assert len(S.load_scores(d)) == len(PR)
    (tmp_path / "gates/mock.json").unlink()              # a practice run resumed from the later tag
    again = S.practice(tmp_path, "mock", lambda *a: 1 / 0, META)
    assert again["rungs"] == g["rungs"]


def test_R5_one_rise_by_chance_does_not_refute_M11():
    pytest.importorskip("numpy")
    from wf.research.mx import analysis as A
    def model(p):
        e = {"est": .2, "p": p, "ci95": [.01, .4]}
        return {"neutral_level": {"components": {k: {"on_failures": e, "on_successes": {"ci95": [-2, -1]}}
                                                 for k in A.LEVEL_LINES}}}
    r = A.across_models({f"m{i}": model(.03) for i in range(6)})
    assert r["M11_tests"] == 12 and r["M11"] == "not refuted" and r["M10"] == "confirmed"
    assert A.across_models({"a": model(1e-5), "b": model(.5)})["M11"] == "refuted"


def test_F2_a_drop_under_any_task_sentence_is_not_a_mismatch(planted):
    r = planted({"any_word": 1})                         # "explore the house" lowers the prediction as well
    assert r["mechanism"]["any_other_goal"]["label"] == "depends on the neutral line"
    assert "supported" not in r["explanations"]["W"]["9 mismatched goal"]
    r = planted({"penalty": 1})
    assert r["mechanism"]["any_other_goal"]["label"] == "negative"
    assert r["explanations"]["W"]["9 mismatched goal"].startswith("any other goal: supported")


@pytest.mark.parametrize("stop_in_block", [1, 2])
def test_R1_the_evaluation_loop_resumes_after_a_stop_in_either_block(tmp_path, stop_in_block):
    """The whole loop the job runs: stop, rerun the same call, finish; then rerun once more and nothing is scored."""
    sizes, worlds = (8, 16), 16
    per = 2 * len(W.PAIR_CONDS) + 1
    want = {t["id"]: len(P.units(t, "eval")) for t in W.items("eval", worlds, P.EVAL_CONDS)}
    n = {"c": 0}
    score = {"a": -0.7, "b": -0.7, "L16": 0.0, "n": 1}

    def fn(limit=None):
        n["c"] = 0

        def f(m, a):
            n["c"] += 1
            if limit and n["c"] > limit:
                raise S.Stop
            return score
        return f
    block1 = sum(v for k, v in want.items() if int(k.split("-")[1].split("_")[0]) < 8)
    limit = block1 // 2 if stop_in_block == 1 else block1 + (sum(want.values()) - block1) // 2
    run = lambda f, meta=META: S.evaluate_blocks(tmp_path, "m", "rules", worlds, f, meta, sizes=sizes)
    with pytest.raises(S.Stop):
        run(fn(limit))
    mk = S.largest_block(tmp_path / "eval/m")
    assert (mk is None) if stop_in_block == 1 else len(S.load_scores(tmp_path / "eval/m", mk)) == 8 * per
    if stop_in_block == 2:                                     # other measuring code is still refused in mid-block
        with pytest.raises(SystemExit):
            run(fn(), {**META, "measure_sha": "other"})
        e = tmp_path / "eval/m"                               # killed between keeping the marker and withdrawing DONE, or
        S.write_atomic(e / "DONE.json", json.loads(mk.read_text()))    # before the new run record was written
        old = json.loads((e / "run_meta.json").read_text())
        S.write_atomic(e / "run_meta.json", {**old, "items_sha": json.loads(mk.read_text())["items_sha"]})
    d = run(fn())
    assert d["n_items"] == worlds * per and n["c"] < sum(want.values())                   # continued, not restarted
    assert len(S.load_scores(tmp_path / "eval/m")) == worlds * per
    assert run(fn())["n_items"] == worlds * per and n["c"] == 0
    (tmp_path / "analysis_1").mkdir()
    assert run(fn())["n_items"] == worlds * per and n["c"] == 0                           # finished: reading is no extension
