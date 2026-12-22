"""PB-OB2 smoke 3 tests (CPU, light; no MiniGrid, no model)."""
import json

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
    pool = [ep("unseen", "L", wid="a"), ep("empty", "L", wid="b"), ep("empty", "L", wid="c"),
            ep("unseen", "L", wid="d", tail=("turn right", "go forward")), ep("object", "L", "red key", wid="e")]
    pool = [{**x, "world": x["id"]} for x in pool]
    pr = S.matched_pairs(pool)
    assert [(a["id"], b["id"]) for a, b in pr] == [("a", "b")]
    a, b = pr[0]
    assert a["set"] == "u" and b["set"] == "n0" and a["x"] in a["unseen"] and S.match_key(a) == S.match_key(b)


def _items(n=20):
    its = []
    for k in range(n):
        for s in ("u", "n0", "i0", "i1"):
            its.append({"set": s, "p": 0.3})
    return its


def _L(items, gap):
    v = {"u": np.log(0.3 / 0.7), "n0": np.log(0.3 / 0.7) - gap, "i0": -9.0, "i1": 9.0}
    return [v[i["set"]] for i in items]


def test_gate6_exact_passes_shortcut_fails():
    its = _items(); sets = [i["set"] for i in its]; ref = [0.3] * 20
    L = _L(its, 7.0); uv = [x for x, i in zip(L, its) if i["set"] in ("u", "n0")]
    sub = [i["set"] for i in its if i["set"] in ("u", "n0")]
    sw_exact = [uv[k] - 7.0 if s == "u" else uv[k] + 7.0 for k, s in enumerate(sub)]
    g = S.gate6(sets, L, ref, "stated", sw_exact, [7.0] * 200)
    assert g["competent"] and g["line_reliance"] == pytest.approx(1.0) and len(g["pass_each"]) == 6
    # the shortcut: the same gap, blind to the swap, 0 within matched pairs
    g = S.gate6(sets, L, ref, "stated", uv, [0.0] * 200)
    assert g["five_competent"] and not g["competent"] and g["specificity_each"] == {"6a_matched_gap": False, "6b_line_reliance": False}
    # old format: check 6 is 6a alone
    assert S.gate6(sets, L, ref, "old", None, [7.0] * 200)["competent"]
    assert not S.gate6(sets, L, ref, "old", None, [1.4] * 200)["competent"]
    # a non-positive gap fails 6b without dividing by it
    g = S.gate6(sets, _L(its, -1.0), ref, "stated", uv, [7.0] * 200)
    assert g["line_reliance"] is None and not g["pass_each"][5]


def _run(ok, five=True):
    return {"competent": ok, "five_competent": five, "score_straddle": 0}


@pytest.mark.parametrize("st,old,go", [((1, 1), (1, 1), "GO, old format"), ((1, 1), (0, 1), "GO, stated format"),
                                       ((1, 1), (0, 0), "GO, stated format"), ((0, 1), (1, 1), "GO, old format"),
                                       ((0, 1), (0, 1), "DROP"), ((0, 0), (0, 0), "DROP")])
def test_rule(st, old, go):
    runs = {("stated", s): _run(bool(v)) for s, v in zip(S.SEEDS, st)} | {("old", s): _run(bool(v)) for s, v in zip(S.SEEDS, old)}
    assert S.apply_rule(runs, {"valid": True})["go"].startswith(go)


def test_rule_missing_crashed_invalid():
    full = {r: _run(True) for r in S.RUNS}
    assert S.apply_rule(full, {"valid": False})["go"] is None
    assert S.apply_rule(full, None)["go"] is None
    one = dict(full); one[("stated", 1)] = None
    assert S.apply_rule(one, {"valid": True})["reading"].startswith("incomplete")
    one[("stated", 1)] = {"crashed": 1}
    assert S.apply_rule(one, {"valid": True})["reading"].startswith("incomplete")
    one[("stated", 1)] = {"crashed": 2}
    r = S.apply_rule(one, {"valid": True})
    assert r["per_run"]["stated_seed1"].startswith("not assessable") and r["go"].startswith("GO, old format")
    one = dict(full); one[("stated", 2)] = {**_run(True), "score_straddle": 3}
    one[("old", 1)] = _run(False)
    assert S.apply_rule(one, {"valid": True})["go"].startswith("no GO")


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
    by = {f: {n: (good if n.startswith("exact") else bad6) for n in S.LEARNERS} for f in S.FORMATS}
    res = {"leak": {"pass": True}, "matched_pairs": 400, "learners": {"seed1": by}}
    assert S.validity(res)[0]
    by2 = json.loads(json.dumps(by)); by2["old"]["shortcut_b_front_tail"] = good
    assert not S.validity({**res, "learners": {"seed1": by2}})[0]
    assert not S.validity({**res, "matched_pairs": 10})[0]
