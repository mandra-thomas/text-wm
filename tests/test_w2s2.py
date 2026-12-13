"""W2s2 unit tests (no model, no tokenizer; seconds). Run: python -m pytest -q tests/test_w2s2.py"""
from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

from wf.research.w2 import lines as L  # noqa: E402
from wf.research.w2s import modify as M  # noqa: E402
from wf.research.w2s2 import coding as C  # noqa: E402
from wf.research.w2s2 import config as S2  # noqa: E402


def _traj(tid="t0"):
    first = ("You are in the middle of a room. Looking quickly around you, you see a desk 1, a shelf 1, and a sinkbasin 1."
             "\nYour task is to: put a mug in shelf.")
    steps = [
        {"action": "go to desk 1", "obs": "You arrive at desk 1. On the desk 1, you see a book 2, a mug 1, a pen 3, a cd 1, and a vase 1.", "fail": False},
        {"action": "take pen 3 from desk 1", "obs": "You pick up the pen 3 from the desk 1.", "fail": False},
        {"action": "move pen 3 to shelf 1", "obs": "You move the pen 3 to the shelf 1.", "fail": False},
        {"action": "take mug 1 from desk 1", "obs": "You pick up the mug 1 from the desk 1.", "fail": False},
        {"action": "go to shelf 1", "obs": "You arrive at shelf 1. On the shelf 1, you see a pen 3, and a towel 1.", "fail": False},
        {"action": "take pen 3 from shelf 1", "obs": "You pick up the pen 3 from the shelf 1.", "fail": False},
        {"action": "take cd 2 from shelf 1", "obs": "Nothing happens.", "fail": True},
    ]
    return {"id": tid, "first_obs": first, "task_line": first.split("\n")[1], "goal_object": "mug", "target": "shelf", "steps": steps}


def test_codebook_structure():
    names = sorted(set(L.OBJECTS) | set(L.TARGETS) | set(C.EXTRA_TYPES))
    codes = list(C.CODEBOOK2.values())
    assert sorted(C.CODEBOOK2) == names and len(names) == 96
    assert len(set(codes)) == 96
    assert all(re.fullmatch(r"[bdfgklmnprstvz][aeiou][bdfgklmnprstvz][aeiou][bdfgklmnprstvz]", c) for c in codes)
    assert not set(codes) & C.FRAME_WORDS
    assert not any(c in n or n in c for c in codes for n in names)
    assert not set(codes) & set(names)


def test_code_decode_roundtrip_and_nothing_left():
    e = _traj()
    x = C.code_traj(e)
    assert e == _traj()  # the input is not modified
    for k in ("first_obs", "task_line"):
        assert C.decode_text(x[k]) == e[k] and C.names_left(x[k]) == []
    for a, b in zip(e["steps"], x["steps"]):
        assert C.decode_text(b["obs"]) == a["obs"] and C.decode_text(b["action"]) == a["action"]
        assert C.names_left(b["obs"] + b["action"]) == [] and b["fail"] == a["fail"]
    assert x["goal_object"] == C.CODEBOOK2["mug"] and x["target"] == C.CODEBOOK2["shelf"]
    # whole words only: "pen" inside "pencil", "sink" inside "sinkbasin" are coded as their own names
    s = "a pencil 1, a pen 2, a sink 1, a sinkbasin 1"
    y = C.code_text(s)
    assert y == f"a {C.CODEBOOK2['pencil']} 1, a {C.CODEBOOK2['pen']} 2, a {C.CODEBOOK2['sink']} 1, a {C.CODEBOOK2['sinkbasin']} 1"
    assert C.decode_text(y) == s
    assert C.code_text("Nothing happens.") == "Nothing happens." and C.code_text(L.NEUTRAL_LINE) == L.NEUTRAL_LINE


def test_coded_task_lines_parse():
    for line in ("Your task is to: put a mug in shelf.", "Your task is to: examine the alarmclock with the desklamp.",
                 "Your task is to: heat some apple and put it in countertop.", "Your task is to: find two pen and put them in drawer."):
        o, r = L.parse(line)
        co, cr = L.parse(C.code_text(line))
        assert (co, cr) == (C.CODEBOOK2[o], C.CODEBOOK2[r])


def test_construction_needs_the_coded_mention_set_and_commutes_with_it():
    trajs = [_traj("a"), _traj("b")]
    coded = [C.code_traj(e) for e in trajs]
    nat = [x["step"] for x in M.eligible(trajs[0])]
    with C.coded_objects():
        cod = [x["step"] for x in M.eligible(coded[0])]
    naive = [x["step"] for x in M.eligible(coded[0])]  # the natural mention set on coded text misses "take pen 3"
    assert nat == cod and naive != nat
    assert M.OBJ_SET == set(L.OBJECTS)  # restored
    nb, ns, info = M.build(trajs, 7, 2)
    cb, cs, cinfo = C.build_coded(coded, 7)  # the target count is computed inside, on the coded sample
    nb2, ns2, info2 = M.build(trajs, 7, C.target_takes(trajs))
    assert [C.code_traj(e) for e in nb2] == cb and [C.code_traj(e) for e in ns2] == cs and info2 == cinfo
    assert C.cue_table_coded(coded) == M.cue_table(trajs)
    assert C.cue_table_coded(cb) == M.cue_table(nb2) and C.cue_table_coded(cs) == M.cue_table(ns2)
    assert M.OBJ_SET == set(L.OBJECTS)


def test_mention_set_restored_on_error():
    try:
        with C.coded_objects():
            raise RuntimeError("x")
    except RuntimeError:
        pass
    assert M.OBJ_SET == set(L.OBJECTS)


def _item():
    hist = [["go to desk 1", "You arrive at desk 1. On the desk 1, you see a mug 1, and a pen 2."], ["go to shelf 1", "You arrive at shelf 1. On the shelf 1, you see nothing."]]
    first = "You are in the middle of a room. Looking quickly around you, you see a desk 1, and a shelf 1.\nYour task is to: put a mug in shelf."
    text = "\n".join([first] + [x for a, o in hist for x in (f"> {a}", o)])
    return {"id": "i1", "history_pairs": hist, "history_text": text, "action": "take mug 1 from desk 1",
            "task_line": "Your task is to: put a mug in shelf.", "swapped_task_line": "Your task is to: put a pen in shelf.",
            "goal_object": "mug", "swapped_goal_object": "pen", "determination_reason": "away_from_receptacle",
            "action_type": "take", "candidates": {"o_plus": "You pick up the mug 1 from the desk 1.", "o_minus": "Nothing happens."},
            "true_obs": "Nothing happens."}


def test_items_and_evaluation_lines_are_coded():
    from wf.research.w2 import analysis as WA
    from wf.research.wmformat import item_prompt_segments

    t = _item()
    c = C.code_item(t)
    assert t == _item()
    assert c["determination_reason"] == t["determination_reason"] and c["action_type"] == "take"
    for cond in ("aligned", "swapped", "aligned_mention", "swapped_mention", "neutral"):
        line = L.EVAL_LINES[cond](c)
        assert C.names_left(line) == []
        segs = item_prompt_segments(c, line)
        assert all(C.names_left(x) == [] for _k, x in segs)
    assert L.EVAL_LINES["aligned_mention"](c) == f"{L.NEUTRAL_LINE} There is a {C.CODEBOOK2['mug']} in this house."
    assert WA.named_in_history(c) == WA.named_in_history(t) is True
    assert c["candidates"]["o_plus"].startswith("You ") and c["candidates"]["o_minus"] == "Nothing happens."


def test_config_seeds_and_plan():
    assert not set(S2.SEEDS_MAIN) & set(range(0, 16)) and not set(S2.SEEDS_CALIB) & set(range(0, 25))
    assert S2.SEEDS_MAIN_MINIMAL == S2.SEEDS_MAIN[:6]
    assert S2.RUN_ORDER[:2] == [("broken", "X", S2.SEEDS_RUN[0]), ("sham", "X", S2.SEEDS_RUN[0])]
    assert len(S2.RUN_ORDER) == 2 * len(S2.SEEDS_RUN)


def test_analysis_and_gate_planted():
    import W2s2_analysis as Z
    import W2s2_calib_gate as G

    assert Z.planted() == 0
    assert G.planted() == 0


def test_cross_world_and_existence():
    import W2s2_analysis as Z

    nat = Z.NAT
    same = Z.cross_world(nat[0], nat[1], nat[0], nat[1])
    assert abs(same["est"]) < 1e-12 and same["reading"] in ("no difference beyond a third", "not determined")
    hi = Z.cross_world(nat[1], nat[1], nat[0], nat[1])
    assert hi["reading"] == "coded keeps more" and hi["r_coded"] == 1.0
    small = [0.0, 0.01, -0.01, 0.02, -0.02, 0.0]
    assert Z.existence(small, [x / 15 for x in small])["reading"] == "absent within the margin"
    assert Z.existence(small)["reading"] == "not determined"  # no relative clause computable: not met (impl. review F1)
    assert Z.existence([0.5, 0.6, 0.4, 0.55, 0.45, 0.5])["reading"] == "present"
    # the relative margin can turn "absent" into "not determined", never the reverse
    r = Z.existence([0.0, 0.01, -0.01, 0.02, -0.02, 0.0], [0.0, 0.05, -0.04, 0.06, -0.03, 0.02])
    assert r["reading"] == "not determined"
    assert Z.cross_world([0.1, 0.2], [0.0, -0.1], nat[0], nat[1])["reading"] == "not computed"


def test_runner_refuses_unplanned_runs():
    import pytest

    pytest.importorskip("torch")
    from wf.research.w2s2 import run

    with pytest.raises(SystemExit):
        run.main(["--version", "broken", "--seed", "7"])
    with pytest.raises(SystemExit):
        run.main(["--calib", "--seed", "16"])


def test_copy_of_traj_is_deep_enough():
    e = _traj()
    x = C.code_traj(e)
    x["steps"][0]["obs"] = "changed"
    assert e["steps"][0]["obs"] != "changed"
    y = C.code_item(_item())
    y["history_pairs"][0][1] = "changed"
    assert _item()["history_pairs"][0][1] != "changed"
    assert copy.deepcopy(x) == x


def test_target_takes_is_w2s_formula():
    import pytest

    pytest.importorskip("torch")
    from wf.research.w2s.run import target_takes

    trajs = [_traj("a"), _traj("b"), _traj("c")]
    assert C.target_takes(trajs) == target_takes(trajs)


def test_mentions_and_cue_tables_equal_natural_under_decoding():
    """Coordinator's request (2026-12-13): on coded data, what the construction sees as mentioned, and the cue tables,
    equal the natural data's under the decoding map, for the unmodified, broken and sham versions. The data gate
    repeats this on the real sample at every seed."""
    trajs = [_traj("a"), _traj("b"), _traj("c")]
    coded = [C.code_traj(e) for e in trajs]
    nb, ns, _ = M.build(trajs, 7, C.target_takes(trajs))
    cb, cs, _ = C.build_coded(coded, 7)
    for xs, ys in ((trajs, coded), (nb, cb), (ns, cs)):
        assert C.mention_profile(xs, False) == C.mention_profile(ys, True)
        assert M.cue_table(xs) == C.cue_table_coded(ys)
    # without the coded mention set the profile differs (the reason for the swap), and the set is restored afterwards
    naive = [[sorted(C.decode_text(t) for t in M._types_in(st["action"])) for st in e["steps"]] for e in coded]
    assert naive != [[sorted(M._types_in(st["action"])) for st in e["steps"]] for e in trajs]
    assert M.OBJ_SET == set(L.OBJECTS)
