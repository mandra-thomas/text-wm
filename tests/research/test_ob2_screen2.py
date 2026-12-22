"""PB-OB2 screen 2 tests (CPU, light). MiniGrid tests are skipped where MiniGrid is absent."""
import copy

import pytest

from wf.research.ob2 import data as D
from wf.research.ob2 import screen2 as S2


def ep(front_obj=None, cls="unseen", front="L"):
    objs = ["blue ball", "green key", "grey box", "red key"]
    return {"nx": 4, "ny": 4, "objs": objs, "unseen": objs[:2], "cls": cls, "front": front, "front_obj": front_obj,
            "p": 0.3, "views": [["O", "N", ["B", "N"], [["red key", "C"]]], ["N", "M", ["M", "I"], [["grey box", "E"]]]],
            "acts": ["go forward"], "ego": ["You see a red key 2 steps left.", "You see a grey box 1 step right."],
            "tail": ["turn left", "go forward"], "poses": [["N", "J"], ["J", front]], "goal": None, "u_goal": 0.3,
            "u_other": 0.6, "id": "t_0"}


def test_stated_line_lists_only_the_recorded_views():
    r = S2.small_rec(ep())
    line = S2.stated_line(r["steps"], r["cells"])
    assert line == ("Shown empty: B I M N O. Shown holding an object: red key at C, grey box at E. "
                    "Never shown: A D F G H J K L P.")
    e, o, n = S2.parse_stated(line)
    assert set(e) | set(o) | set(n) == set(r["cells"]) and not set(o.values()) & set(r["unseen"])
    # the line is a function of the recorded steps and the cell names only
    assert S2.stated_line(copy.deepcopy(r["steps"]), r["cells"]) == line


@pytest.mark.parametrize("fmt", S2.FORMATS2)
def test_hidden_fields_do_not_change_the_text(fmt):
    a, b = S2.small_rec(ep(None, "unseen")), S2.small_rec(ep("blue ball", "unseen"))
    b.update(p=0.9, unseen=["green key"], cls="object")
    ta, tb = S2.render2(a, fmt)[0], S2.render2(b, fmt)[0]
    assert ta == tb
    assert "blue ball at" not in ta and "green key at" not in ta


def test_cell_format_is_screen1_cell_plus_the_stated_line():
    e = ep(); r = S2.small_rec(e)
    t, sp = S2.render2(r, "cell", "red key", False)
    old, osp = D.render(e, None, "red key", False)
    line = S2.stated_line(r["steps"], r["cells"]) + "\n"
    assert t.replace(line, "") == old
    sup = [t[a:b] for a, b, _ in sp]
    assert line not in sup and not any(s.startswith(("Shown", "Task", "Room", ">")) for s in sup)
    assert len(sp) == len(osp)


def test_stated_format_drops_view_lists_and_ego_keeps_ego_text():
    r = S2.small_rec(ep())
    st, eg = S2.render2(r, "stated")[0], S2.render2(r, "ego")[0]
    assert "Empty:" not in st and "At O, facing N.\n" in st
    assert "You see a red key 2 steps left.\n" in eg and "Empty:" not in eg
    for t in (st, eg):
        assert "At J, facing L. View not recorded.\n" in t


@pytest.mark.parametrize("fmt", S2.FORMATS2)
def test_text_reading_and_exact_key(fmt):
    for fo, cls, front, x, want in ((None, "unseen", "L", "blue ball", ("never", "never", False)),
                                    (None, "empty", "B", "blue ball", ("empty", "never", False)),
                                    ("red key", "object", "C", "red key", ("object", "shown", True)),
                                    ("red key", "object", "C", "grey box", ("object", "shown", False))):
        r = S2.small_rec(ep(fo, cls, front))
        t = S2.read_text(S2.render2(r, fmt, x, fo == x)[0])
        assert t["front"] == front and t["x"] == x and t["success"] == (fo == x)
        assert S2.key_stated(t) == want
        assert S2.key_blind(t) == ((x in ("red key", "grey box")) and fmt != "stated",)


def test_pass_rule():
    ids = [S2.cell_id(*c) for c in S2.CELLS]
    ok = {"valid": True}
    mk = lambda n, gap=3.0: {c: {"5000": {"competent": i < n, "gap_nats": gap}} for i, c in enumerate(ids)}
    assert S2.apply_rule(mk(S2.K_PASS), ok)["reading"].startswith("pass")
    assert S2.apply_rule(mk(S2.K_PASS - 1), ok)["reading"].startswith("fail, not determined")
    assert S2.apply_rule(mk(0, 0.1), ok)["reading"].startswith("fail: these learners")
    assert S2.apply_rule(mk(2, 0.4), ok)["reading"].startswith("fail: these learners")
    assert S2.apply_rule(mk(24), {"valid": False})["reading"].startswith("not assessable")
    c = mk(24); c.pop(ids[0])
    assert S2.apply_rule(c, ok)["reading"].startswith("incomplete")
    assert len(set(ids)) == 24 and S2.K_PASS == 12


def test_new_seeds():
    from wf.research.ob2 import screen as S1
    assert not set(S2.OB_RUN_SEEDS2) & set(S1.OB_RUN_SEEDS) and not set(S2.MODEL_SEEDS) & {0, 1}
    assert S2.SMALL_SEED != 0 and S2.SMALL_ITEMS_SEED != 0


def test_small_world_built_episodes_and_items():
    pytest.importorskip("minigrid")
    from wf.research.ob2 import episodes as E
    recs = [S2.small_rec(e) for e in E.build_episodes("screen", S2.SMALL_SEED, 60, 1.0)[0]]
    items = [S2.small_rec(e) for e in E.build_items("screen_items", S2.SMALL_ITEMS_SEED, 6)]
    for r in recs + items:                          # the class read from the stated line is the generator's class
        e, o, n = S2.stated_sets(r["steps"], r["cells"])
        want = "object" if r["front"] in o else "empty" if r["front"] in e else "unseen"
        assert want == r["cls"] and (r["cls"] != "object" or o[r["front"]] == r["front_obj"])
    lk = S2.leak_check(recs, items)
    assert lk["n_fails"] == 0 or all("uncertain success" in f for f in lk["fails"]), lk["fails"]
    assert lk["n"]["logs_with_more_than_one_line"] == 0
