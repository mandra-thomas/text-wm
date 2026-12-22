"""PB-OB2 smoke 3 tests (CPU, light; no MiniGrid, no model)."""
import collections
import itertools
import json
import os
import re

import numpy as np
import pytest

from wf.research.ob2 import data as D
from wf.research.ob2 import smoke3 as S


def ep(cls="unseen", front="L", front_obj=None, wid="t_0", tail=("turn left", "go forward")):
    objs = ["blue ball", "green key", "grey box", "red key"]
    return {"nx": 4, "ny": 4, "objs": objs, "unseen": objs[:2], "cls": cls, "front": front, "front_obj": front_obj,
            "p": 0.3, "views": [["O", "N", ["B", "N"], [["red key", "C"]]], ["N", "M", ["M", "I"], [["grey box", "E"]]]],
            "acts": ["go forward"], "tail": list(tail), "poses": [["N", "J"], ["J", front]], "goal": None,
            "u_goal": 0.3, "u_other": 0.6, "id": wid}


def test_stated_is_old_plus_one_unsupervised_line():
    e = ep()
    old, so = D.render(e, None, "blue ball", False); st, ss = S.render(e, "stated", "blue ball", False)
    line = S.stated_line(e)
    assert line == "Shown empty: B I M N O. Shown holding an object: red key at C, grey box at E. Never shown: A D F G H J K L P."
    assert st.replace(line + "\n", "", 1) == old and st.index(line) < st.index(S.TASK)
    assert [st[a:b] for a, b, _ in ss] == [old[a:b] for a, b, _ in so]          # the same supervised lines
    assert line not in "".join(st[a:b] for a, b, _ in ss)
    assert S.render(e, "old") == D.render(e, None)
    with pytest.raises(ValueError):
        S.render({**e, "goal": "blue ball"}, "stated")


def test_swap_moves_only_the_front_cell():
    u, n0 = ep("unseen", "L"), ep("empty", "M")
    assert S.stated_line(u, swap=True) == ("Shown empty: B I L M N O. Shown holding an object: red key at C, grey box at E. "
                                           "Never shown: A D F G H J K P.")
    assert S.stated_line(n0, swap=True) == ("Shown empty: B I N O. Shown holding an object: red key at C, grey box at E. "
                                            "Never shown: A D F G H J K L M P.")
    a, b = S.item_prompt({**u, "x": "blue ball"}, "stated"), S.item_prompt({**u, "x": "blue ball"}, "stated", swap=True)
    assert a[0].replace(S.stated_line(u), S.stated_line(u, swap=True)) == b[0] and a[1:] == b[1:]
    with pytest.raises(ValueError):
        S.stated_line(ep("object", "C", "red key"), swap=True)
    with pytest.raises(ValueError):
        S.render(u, "old", swap=True)


def test_reader_uses_text_only():
    e = {**ep("empty", "M"), "x": "blue ball"}
    for fmt in S.FORMATS:
        t = S.read(S.item_prompt(e, fmt)[0])
        assert t["front"] == "M" and t["x"] == "blue ball" and t["n_steps"] == 1 and t["tail_a"] == ("turn left", "go forward")
        assert S.key_exact_views(t) == ("views", "empty", False, False)
        assert (t["line"] is None) == (fmt == "old")
    sw = S.read(S.item_prompt(e, "stated", swap=True)[0])
    assert S.key_exact_line(sw)[1] == "never" and S.key_exact_views(sw)[1] == "empty"
    assert S.key_shortcut_b(sw) == S.key_shortcut_b(S.read(S.item_prompt(e, "stated")[0]))   # blind to the swap


def test_matched_pairs_share_everything_after_the_record():
    other_views = [["O", "N", ["B", "N", "F"], [["red key", "C"]]], ["N", "M", ["M", "I"], [["grey box", "E"]]]]
    pool = [ep("unseen", "L", wid="a"), ep("empty", "L", wid="b"), ep("empty", "L", wid="c"),
            ep("unseen", "L", wid="d", tail=("turn right", "go forward")), ep("object", "L", "red key", wid="e"),
            {**ep("unseen", "L", wid="f"), "views": other_views}]           # one never-shown cell fewer: not paired
    pool = [{**x, "world": x["id"]} for x in pool]
    assert S.n_never(pool[5]) == S.n_never(pool[0]) - 1
    pr = S.matched_pairs(pool)
    assert [(a["id"], b["id"]) for a, b in pr] == [("a", "b")]
    a, b = pr[0]
    assert a["set"] == "u" and b["set"] == "n0" and a["x"] in a["unseen"] and S.match_key(a) == S.match_key(b)
    assert S.n_never(a) == S.n_never(b) == len(S.stated_line(a).split("Never shown: ")[1].rstrip(".").split())


def _items(n=60):
    """n logs, four items each; log k has k % 3 recorded steps."""
    its = []
    for k in range(n):
        for s in ("u", "n0", "i0", "i1"):
            its.append({"set": s, "p": 0.3, "log": k, "acts": ["go forward"] * (k % 3)})
    return its


def _L(items, gap, gap0=None):
    """Log-odds: u at the exact value, n0 lower by gap (by gap0 on zero-step logs if given), settled items far out."""
    out = []
    for i in items:
        g = gap if gap0 is None or len(i["acts"]) else gap0
        out.append({"u": np.log(0.3 / 0.7), "n0": np.log(0.3 / 0.7) - g, "i0": -9.0, "i1": 9.0}[i["set"]])
    return out


def _g(its, L, fmt, sw, d, psteps=None):
    psteps = psteps if psteps is not None else [1 + (k % 2) for k in range(len(d))]
    return S.gate6([i["set"] for i in its], L, [0.3] * sum(i["set"] == "u" for i in its), fmt, sw, d,
                   [len(i["acts"]) for i in its], psteps)


def test_gate6_exact_passes_shortcuts_fail_and_6b_never_gates():
    its = _items(); L = _L(its, 7.0)
    uv = [x for x, i in zip(L, its) if i["set"] in ("u", "n0")]; sub = [i["set"] for i in its if i["set"] in ("u", "n0")]
    sw_exact = [uv[k] - 7.0 if s == "u" else uv[k] + 7.0 for k, s in enumerate(sub)]
    sw_recon = [uv[k] - 7.0 if s == "u" else uv[k] for k, s in enumerate(sub)]
    g = _g(its, L, "stated", sw_exact, [7.0] * 200)
    assert g["competent"] and g["line_reliance"] == pytest.approx(1.0) and len(g["pass_each"]) == 6
    assert g["swap_shift_u"] == pytest.approx(-7.0) and g["swap_shift_n0"] == pytest.approx(7.0)
    assert {k: v["source"][:7] for k, v in g["step_strata"].items()} == {"0": "practic", "1": "matched", "2": "matched"}
    # 6b is descriptive: a view reader (R = 0) and the reconciler (R = 0.5) are competent in the stated format
    g = _g(its, L, "stated", uv, [7.0] * 200)
    assert g["competent"] and g["line_reliance"] == pytest.approx(0.0)
    g = _g(its, L, "stated", sw_recon, [7.0] * 200)
    assert g["competent"] and g["line_reliance"] == pytest.approx(0.5) and g["swap_shift_n0"] == pytest.approx(0.0)
    # the shortcut: the same gap, 0 within matched pairs
    g = _g(its, L, "stated", uv, [0.0] * 200)
    assert g["five_competent"] and not g["competent"] and g["specificity_each"]["6a_matched_gap"] is False
    # old format: the same check 6
    assert _g(its, L, "old", None, [7.0] * 200)["competent"]
    assert not _g(its, L, "old", None, [1.4] * 200)["competent"]
    # zero-step positional: exact where pairs exist, gap 0.3 on zero-step logs: 6a passes, 6c fails
    g = _g(its, _L(its, 7.0, gap0=0.3), "old", None, [7.0] * 200)
    assert g["specificity_each"] == {"6a_matched_gap": True, "6c_step_strata": False} and not g["competent"]
    assert g["step_strata"]["0"]["gap_nats"] == pytest.approx(0.3)
    # a step count with too few pairs falls back to the practice gap there (here: two-step pairs only 10)
    ps = [1] * 190 + [2] * 10
    g = _g(its, _L(its, 7.0), "old", None, [7.0] * 190 + [0.0] * 10, ps)
    assert g["step_strata"]["2"]["source"].startswith("practice") and g["competent"]
    # a small gap: R undefined (not divided), and nothing fails because of it
    g = _g(its, _L(its, 0.3), "stated", uv, [7.0] * 200)
    assert g["line_reliance"] is None and g["specificity_each"]["6a_matched_gap"]
    with pytest.raises(ValueError):
        S.gate6([i["set"] for i in its], L, [0.3] * 60, "old", None, [7.0] * 200)       # no steps


def test_sensitivity_and_intervals_are_reported():
    its = _items(); L = _L(its, 1.6)
    for i in its:
        i.update(nx=4, views=[["A", "B", [], []]], front="F", tail=["turn left"], unseen=["a", "b"], p=0.3)
    pairs = [(dict(its[0]), dict(its[1]))] * 100
    for a, _ in pairs:
        a["acts"] = ["go forward"]
    m = []
    for _ in pairs:
        m += [1.6, 0.0]
    g = S.gate_from_scores("old", its, L + m, (len(its), 0, len(m)), pairs, boot=50)
    assert g["competent"] and g["sensitivity"]["1.25"]["competent"] and not g["sensitivity"]["1.75"]["competent"]
    lo, hi, n = g["ci95"]["gap_nats"]
    assert lo == pytest.approx(1.6) and hi == pytest.approx(1.6) and n == 50
    assert set(g["breakdowns"]) == {"steps", "tail_length", "last_tail_action", "never_shown_objects",
                                    "distance_to_front", "p_tercile"}
    assert g["breakdowns"]["steps"]["0"]["gap_nats"] == pytest.approx(1.6) and g["breakdowns"]["steps"]["1"]["pairs"] == 100


# ------------------------------------------------------------------------------------------------ the pass rule

def _rec(status):
    """A run record for each run status the rule can see."""
    return {"competent": _run(True), "five": _run(False, True), "not": _run(False, False),
            "crash2": {"crashed": 2}, "straddle": {**_run(True), "score_straddle": 3},
            "crash1": {"crashed": 1}, "missing": None}[status]


def _run(ok, five=True, R=None):
    return {"competent": ok, "five_competent": five or ok, "score_straddle": 0, "line_reliance": R,
            "sensitivity": {str(x): {"competent": ok, "five_competent": five or ok} for x in S.SENSITIVITY_GAPS}}


STATUSES = ("competent", "five", "not", "crash2", "straddle", "crash1", "missing")
ORACLE = {("C", "C"): "old", ("C", "N"): "stated", ("N", "C"): "old", ("N", "N"): "next"}   # clean truth table


def _token(r, rung):
    if r["go"] is None:
        return "incomplete" if r["reading"].startswith(f"incomplete at rung {rung}") else "other"
    return {"GO, old": "old", "GO, sta": "stated", "no GO b": "na", "DROP th": "drop"}[r["go"][:7]]


def _expected(combo):
    """combo: {(fmt, seed): status}. The oracle: incomplete if anything is missing or crashed once; otherwise every
    completion of the not-assessable runs (as competent or not) is read with the clean table, and the rule must give
    that outcome if all completions agree, and 'not assessable' otherwise."""
    if any(v in ("missing", "crash1") for v in combo.values()):
        return "incomplete"
    na = [k for k, v in combo.items() if v in ("crash2", "straddle")]
    outs = set()
    for fill in itertools.product("CN", repeat=len(na)):
        c = {k: ("C" if v == "competent" else "N") for k, v in combo.items()} | dict(zip(na, fill))
        f = {fmt: "C" if all(c[(fmt, s)] == "C" for s in S.SEEDS) else "N" for fmt in S.FORMATS}
        outs.add(ORACLE[(f["stated"], f["old"])])
    return outs.pop() if len(outs) == 1 else "na"


def test_rule_enumerates_every_combination_of_run_statuses():
    keys = [(f, s) for f in S.FORMATS for s in S.SEEDS]
    nn = {k: "not" for k in keys}
    n_checked = collections.Counter()
    for vals in itertools.product(STATUSES, repeat=4):
        combo = dict(zip(keys, vals))
        # rung 1 alone (rung 2 not run): 'next' shows as incomplete at rung 2
        runs = {("D3",) + k: _rec(v) for k, v in combo.items()}
        e = _expected(combo); r = S.apply_rule(runs, {"valid": True})
        assert _token(r, "R2" if e == "next" else "D3") == ("incomplete" if e == "next" else e), (combo, r)
        # rung 2 after a clean 'next' at rung 1: the same oracle, 'next' at rung 2 is DROP
        runs = {("D3",) + k: _rec(v) for k, v in nn.items()} | {("R2",) + k: _rec(v) for k, v in combo.items()}
        r = S.apply_rule(runs, {"valid": True})
        assert _token(r, "R2") == {"next": "drop"}.get(e, e), (combo, r)
        if e == "drop" or e == "next":
            assert "at these two recipes" in r["go"]
        n_checked[e] += 1
    assert sum(n_checked.values()) == 7 ** 4 and set(n_checked) == {"old", "stated", "next", "na", "incomplete"}
    # runs of rung 2 are ignored when rung 1 already decided
    runs = {("D3",) + k: _rec("competent") for k in keys} | {("R2",) + k: _rec("not") for k in keys}
    assert S.apply_rule(runs, {"valid": True})["go"].startswith("GO, old format")


def test_rule_review_cases_and_reliance_wording():
    keys = [(f, s) for f in S.FORMATS for s in S.SEEDS]
    def rule(st, old, **kw):
        c = dict(zip(keys, st + old))
        return S.apply_rule({("D3",) + k: _rec(v) for k, v in c.items()}, {"valid": True}, **kw)
    assert rule(("not", "not"), ("competent", "straddle"))["go"].startswith("no GO by rule")      # review M2 case 1
    assert rule(("competent", "competent"), ("competent", "crash2"))["go"].startswith("no GO by rule")   # case 2
    r = rule(("not", "straddle"), ("not", "not"))                                                # case 3: rung 2
    assert r["go"] is None and r["reading"].startswith("incomplete at rung R2") and r["decisions"]["D3"] == "next"
    assert rule(("crash2", "competent"), ("competent", "competent"))["go"].startswith("GO, old format")
    for R, word in (((0.9, 0.8), "supports H-aggregation"), ((0.9, 0.5), "channel is not identified"),
                    ((0.9, None), "channel is not identified")):
        runs = {("D3", "stated", s): _run(True, R=x) for s, x in zip(S.SEEDS, R)} | \
               {("D3", "old", s): _run(False) for s in S.SEEDS}
        r = S.apply_rule(runs, {"valid": True})
        assert r["go"].startswith("GO, stated format") and word in r["reading"] and "Narrower conclusion" in r["go"]
    assert S.apply_rule({}, {"valid": False})["go"] is None and S.apply_rule({}, None)["go"] is None
    # sensitivity variant: read from the run's sensitivity record, never from the main pass/fail
    runs = {("D3",) + k: {**_run(False), "sensitivity": {"1.25": {"competent": True, "five_competent": True},
                                                         "1.75": {"competent": False, "five_competent": False}}}
            for k in keys}
    assert S.apply_rule(runs, {"valid": True})["decisions"]["D3"] == "next"
    assert S.apply_rule(runs, {"valid": True}, variant="1.25")["go"].startswith("GO, old format")


def _done(root, rung, fmt, seed, commit, gate):
    d = S.run_dir(root, rung, fmt, seed); d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"commit": commit, "gate": gate, "score_straddle": 0}))
    (d / "DONE").write_text(commit)


def test_crashed_twice_is_reachable_with_real_folders(tmp_path):
    c = S.git_commit()
    (tmp_path / "check.json").write_text(json.dumps({"valid": True, "commit": c}))
    for f, s in [("stated", 1), ("old", 1), ("old", 2)]:
        _done(tmp_path, "D3", f, s, c, _run(True))
    out = S.run_dir(tmp_path, "D3", "stated", 2)
    out.mkdir(parents=True)                                       # job 1: the run crashed, its folder unfinished
    assert S.crash_count(out) == 1
    S.cmd_summary(tmp_path)
    sm = json.loads((tmp_path / "summary.json").read_text())
    assert sm["per_run"]["D3_stated_seed2"].startswith("crashed once") and sm["go"] is None
    os.replace(out, out.parent / f"{out.name}.interrupted1"); out.mkdir()   # job 2: set aside, redone, crashed again
    assert S.crash_count(out) == 2
    S.cmd_summary(tmp_path)
    sm = json.loads((tmp_path / "summary.json").read_text())
    assert sm["per_run"]["D3_stated_seed2"] == S.NA_CRASH and sm["go"].startswith("GO, old format")
    assert set(sm["sensitivity"]) == {"gap thresholds 1.25 nats", "gap thresholds 1.75 nats", "R cut 0.65", "R cut 0.85"}
    # a finished run of another commit is refused
    _done(tmp_path, "R2", "old", 1, "0" * 40, _run(True))
    assert S.RUNGS["R2"]["lr"] == 1e-3 and S.RUNGS["R2"]["n"] == 60_000 and S.RUNGS["R2"]["micro_bs"] == 32
    with pytest.raises(SystemExit):
        S.cmd_summary(tmp_path)


def test_commit_guards(tmp_path, monkeypatch):
    assert re.fullmatch(r"[0-9a-f]{40}", S.git_commit())
    with pytest.raises(Exception):
        S.git_commit(cwd=tmp_path)                                # not a checkout: raises, never "unknown"
    (tmp_path / "check.json").write_text(json.dumps({"valid": True, "commit": "f" * 40}))
    with pytest.raises(SystemExit):
        S.cmd_summary(tmp_path)                                   # check.json of another commit than the checkout


def test_invalid_check_stops_the_job(tmp_path, monkeypatch):
    (tmp_path / "check.json").write_text(json.dumps({"valid": False, "commit": S.git_commit()}))
    with pytest.raises(SystemExit) as e:
        S.cmd_check(tmp_path)
    assert e.value.code == 5
    (tmp_path / "check.json").write_text(json.dumps({"valid": True, "commit": "another"}))
    with pytest.raises(SystemExit) as e:
        S.cmd_check(tmp_path)
    assert e.value.code != 0
    # a check that computes invalid exits 5 after writing check.json
    (tmp_path / "check.json").unlink()
    monkeypatch.setattr(S, "load_inputs", lambda root: ([], []))
    monkeypatch.setattr(S.E, "load", lambda p: [])
    monkeypatch.setattr(S, "leak_check", lambda *a: {"pass": False, "z": 0.0})
    monkeypatch.setattr(S, "score_tables", lambda *a: {})
    monkeypatch.setattr(S, "validity", lambda res: (False, ["forced"]))
    with pytest.raises(SystemExit) as e:
        S.cmd_check(tmp_path)
    assert e.value.code == 5 and json.loads((tmp_path / "check.json").read_text())["valid"] is False


def test_validity_flags_a_shortcut_passing_check6():
    good = {"pass_each": [True] * 6, "competent": True}; bad6 = {"pass_each": [True] * 5 + [False], "competent": False}
    by = {f: {n: (good if n in S.MUST_PASS[f] else bad6) for n in S.LEARNERS} for f in S.FORMATS}
    res = {"leak": {"pass": True}, "matched_pairs": 400, "learners": {"seed1": by},
           "practice_step_strata": [(0, 63, 63), (1, 55, 55), (2, 32, 32)]}
    assert S.validity(res)[0]
    for n in S.MUST_FAIL6:                                       # every must-fail learner is guarded, in both formats
        for f in S.FORMATS:
            by2 = json.loads(json.dumps(by)); by2[f][n] = good
            assert not S.validity({**res, "learners": {"seed1": by2}})[0]
    for f in S.FORMATS:
        for n in S.MUST_PASS[f]:
            by2 = json.loads(json.dumps(by)); by2[f][n] = bad6
            assert not S.validity({**res, "learners": {"seed1": by2}})[0]
    assert "zero_step_positional" in S.MUST_FAIL6 and "shortcut_count" in S.MUST_FAIL6 and "reconcile" in S.MUST_PASS["stated"]
    assert not S.validity({**res, "matched_pairs": 10})[0]
    assert not S.validity({**res, "practice_step_strata": [(0, 63, 63), (1, 55, 55), (2, 12, 12)]})[0]


def test_reconciler_and_zero_step_learner_read_text_only():
    u = {**ep("unseen", "L"), "x": "blue ball"}; n0 = {**ep("empty", "M"), "x": "blue ball"}
    for it, plain, swapped in ((u, "never", "empty"), (n0, "empty", "empty")):
        assert S.key_reconcile(S.read(S.item_prompt(it, "stated")[0]))[1] == plain
        assert S.key_reconcile(S.read(S.item_prompt(it, "stated", swap=True)[0]))[1] == swapped
    z = {**u, "acts": [], "views": u["views"][:1]}
    assert S.key_zero_step_positional(S.read(S.item_prompt(z, "old")[0])) == S.key_shortcut_b(S.read(S.item_prompt(z, "old")[0]))
    assert S.key_zero_step_positional(S.read(S.item_prompt(u, "old")[0]))[0] == "views"


def test_go_limits_written_by_the_code():
    """Review N1: low breakdown gaps outside the gated step strata, and the rung-2 zero-step caveat, are in the GO."""
    keys = [(f, s) for f in S.FORMATS for s in S.SEEDS]
    bd = {"steps": {"0": {"gap_nats": 0.2, "matched_gap_nats": None}},              # gated stratum: never a limit
          "tail_length": {"1": {"gap_nats": 1.4, "matched_gap_nats": 2.0}, "2": {"gap_nats": 3.0, "matched_gap_nats": 3.0}},
          "p_tercile": {"0": {"gap_nats": 2.0, "matched_gap_nats": None}}}
    old_ok = {("D3",) + k: {**_run(k[0] == "old"), "breakdowns": bd} for k in keys}
    r = S.go_limits(S.apply_rule(old_ok, {"valid": True}), old_ok)
    assert r["go"].startswith("GO, old format") and S.ZERO_STEP_LIMIT not in r["go"] and r["limits"]["zero_step"] is None
    low = r["limits"]["breakdown_gaps_below_threshold"]
    assert len(low) == 4 and {(c["factor"], c["level"], c["statistic"], c["value"]) for c in low} == {
        ("tail_length", "1", "gap_nats", 1.4)}
    assert {c["run"] for c in low} == {f"D3_{f}_seed{s}" for f, s in keys} and "1.5 nats" in r["limits"]["note"]
    assert {(c["factor"], c["statistic"]) for c in r["limits"]["breakdown_gaps_not_computable"]} == {
        ("p_tercile", "matched_gap_nats")}
    # rung-2 GO: the zero-step caveat is appended to the GO text
    nn = {("D3",) + k: _run(False) for k in keys}
    r2 = nn | {("R2",) + k: {**_run(k[0] == "old"), "breakdowns": {}} for k in keys}
    r = S.go_limits(S.apply_rule(r2, {"valid": True}), r2)
    assert r["go"].startswith("GO, old format") and r["go"].endswith(S.ZERO_STEP_LIMIT)
    assert r["limits"]["zero_step"] == S.ZERO_STEP_LIMIT and r["limits"]["breakdown_gaps_below_threshold"] == []
    # anything other than a GO is unchanged
    for runs in (nn, {}):
        a = S.apply_rule(runs, {"valid": True}); assert S.go_limits(a, runs) == a
    drop = nn | {("R2",) + k: _run(False) for k in keys}
    a = S.apply_rule(drop, {"valid": True}); assert a["go"].startswith("DROP") and S.go_limits(a, drop) == a
