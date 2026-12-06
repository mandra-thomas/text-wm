"""X1 (wf/research/x1.py): selection, the strict success checker, the twin builder on the mock environment, mock
scoring with resume, and planted analysis outcomes."""
import json
import os
import random

os.environ["WF_MOCK_ENV"] = "1"

import numpy as np
import pytest

from wf.research import x1


def _fail_item(client, game="train/0", prefix=("go to countertop 1",), swap="pen"):
    from wf.env.replay import history_text_from_state, replay, step_counterfactual
    from wf.env.sim import world_for_game

    w = world_for_game(0)
    h = replay(client, game, list(prefix))
    hist = history_text_from_state(h.state)
    action = f"take {w.goal} 1 from drawer 1"
    obs, _ = step_counterfactual(replay(client, game, list(prefix)), action)
    assert obs == x1.NOOP
    return {"id": "t_000001", "game_id": game, "split": "train", "prefix_actions": list(prefix), "history_text": hist,
            "history_pairs": [list(p) for p in h.state.history], "history_len": len(prefix), "action": action,
            "action_type": "take", "task_line": h.state.task_line, "goal_object": w.goal,
            "swapped_goal_object": swap, "swapped_task_line": h.state.task_line.replace(w.goal, swap),
            "true_obs": obs, "candidates": {"o_plus": f"You pick up the {w.goal} 1 from the drawer 1.", "o_minus": x1.NOOP},
            "determination_reason": "away_from_receptacle",
            "scene_locations": {f"{w.goal} 1": ["drawer 1"], "pen 1": ["drawer 1", "sinkbasin 1"]}}


def test_success_checker():
    room = "You are in the middle of a room. Looking quickly around you, you see a drawer 1, and a countertop 1.\n" \
           "Your task is to: put a mug in coffeemachine."
    at_closed = room + "\n> go to drawer 1\nYou arrive at drawer 1. The drawer 1 is closed."
    opened = at_closed + "\n> open drawer 1\nYou open the drawer 1. The drawer 1 is open. In it, you see a mug 1."
    assert not x1.success_determined(room, "take mug 1 from drawer 1")
    assert not x1.success_determined(at_closed, "take mug 1 from drawer 1")
    assert x1.success_determined(opened, "take mug 1 from drawer 1")
    assert not x1.success_determined(opened, "take pen 1 from drawer 1")  # not seen there
    assert x1.success_determined(at_closed, "open drawer 1")
    holding = opened + "\n> take mug 1 from drawer 1\nYou pick up the mug 1 from the drawer 1."
    assert not x1.success_determined(holding, "take mug 1 from drawer 1")


def test_selection_rule_and_cap():
    items = []
    for g in range(5):
        for k in range(6):
            at = k % 2 == 0
            items.append({"id": f"t_{g}_{k}", "game_id": f"g{g}", "history_len": k, "action": f"take mug 1 from drawer {k}",
                          "scene_locations": {"mug 1": [f"drawer {k}"] if at else ["shelf 1"]}})
    sel = x1.select_failures(items)
    assert all(x1.eligible(t) for t in sel)
    assert all(t["history_len"] > 0 for t in sel)
    per = {}
    for t in sel:
        per[t["game_id"]] = per.get(t["game_id"], 0) + 1
    assert max(per.values()) <= x1.PER_GAME
    assert [t["id"] for t in sel] == [t["id"] for t in x1.select_failures(list(reversed(items)))]  # order-free


def test_twin_builder_mock():
    from wf.env.server import AlfworldClient

    c = AlfworldClient()
    t = _fail_item(c)
    twin, why = x1.build_twin(c, t)
    assert why == "ok", why
    assert twin["repair_actions"] == ["go to drawer 1", "open drawer 1"]
    assert twin["history_text"].startswith(t["history_text"])
    assert twin["true_obs"].startswith("You pick up")
    assert x1.success_determined(twin["history_text"], t["action"])
    assert twin["action"] == t["action"] and twin["task_line"] == t["task_line"]
    assert twin["swapped_task_line"] == t["swapped_task_line"] and twin["pair_id"] == t["id"]
    assert twin["o_plus_matches_failure"]


def test_twin_builder_refuses_mismatched_prefix():
    from wf.env.server import AlfworldClient

    c = AlfworldClient()
    t = _fail_item(c)
    t["history_text"] += "\n> look\nsomething else"
    assert x1.build_twin(c, t) == (None, "prefix_replay_mismatch")


def test_twin_builder_frees_hands():
    from wf.env.server import AlfworldClient

    c = AlfworldClient()
    t = _fail_item(c, prefix=("go to countertop 1", "take apple 1 from countertop 1"), swap="plate")
    twin, why = x1.build_twin(c, t)
    assert why == "ok", why
    assert twin["repair_actions"][0] == "move apple 1 to countertop 1"


def _items_file(tmp_path, c):
    t = _fail_item(c)
    twin, _ = x1.build_twin(c, t)
    rows = [x1.failure_record(t, "ok"), twin]
    for r in rows:
        r["item_hash"] = x1.item_hash(r)
    p = tmp_path / "items.jsonl"
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    return p, x1._sha(p)


def test_mock_scoring_and_resume(tmp_path, monkeypatch):
    from wf.env.server import AlfworldClient

    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "runs_mock"))
    p, sha = _items_file(tmp_path, AlfworldClient())
    out = tmp_path / "out"
    args = ["score-chat", "--model", "llama3.1-8b", "--items", str(p), "--items-sha", sha, "--out-root", str(out)]
    assert x1.main(args) == 0
    sp = out / "runs/chat/llama3.1-8b/scores.jsonl"
    n1 = len(sp.read_text().splitlines())
    assert n1 == 2 * len(x1.ARMS)
    assert x1.main(args) == 0  # resume: nothing rescored
    assert len(sp.read_text().splitlines()) == n1
    meta = json.loads((out / "runs/chat/llama3.1-8b/run_meta.json").read_text())
    assert meta["synthetic"] is True and meta["items_sha256"] == sha and len(meta["jobs"]) == 2
    with pytest.raises(SystemExit):
        x1.main(["score-chat", "--model", "llama3.1-8b", "--items", str(p), "--items-sha", "0" * 64,
                 "--out-root", str(out)])


def test_torn_line_dropped(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text('{"a": 1}\n{"a": 2')
    assert x1._read_jsonl(p) == [{"a": 1}]
    assert p.read_text() == '{"a": 1}\n'


def _planted(shift_fail, shift_twin, n_games=120, per=3, seed=0, sd=1.0):
    rng = random.Random(seed)
    fail, twin = [], []
    for g in range(n_games):
        ge = rng.gauss(0, 0.3)
        for _ in range(per):
            base_f = rng.gauss(-3, 1.5)
            fail.append((f"g{g}", base_f + shift_fail + ge + rng.gauss(0, sd), base_f))
            base_t = rng.gauss(2, 1.5)
            twin.append((f"g{g}", base_t + shift_twin + ge + rng.gauss(0, sd), base_t))
    return fail, twin


def _read(c):
    p = x1.tests_for(c)
    return x1.readings(c, p)  # unadjusted (one test)


@pytest.mark.parametrize("sf,st,want_c2", [(3.0, 0.0, "discrimination cost"), (0.0, 3.0, "favours successes"),
                                           (1.0, 1.0, None)])
def test_planted_readings(sf, st, want_c2):
    f, t = _planted(sf, st)
    c = x1.cell(f, t, b=400)
    r = _read(c)
    if sf > 0.5:
        assert r["c1"] == "positive"
    if want_c2:
        assert r["c2"] == want_c2
    else:
        assert r["c2"] in ("no cost at this resolution", "not determined")
        assert r["c2"] not in ("discrimination cost", "favours successes")


def test_planted_null_c1_about_zero():
    f, t = _planted(0.0, 0.0, n_games=400, per=3, sd=1.0)
    c = x1.cell(f, t, b=400)
    assert _read(c)["c1"] in ("about zero", "not determined")
    assert abs(c["dz_fail"]["est"]) < 0.1


def test_auc_change_sign_is_discrimination():
    # failures pushed up, twins not: aligned AUC lower than swapped
    f, t = _planted(2.0, 0.0)
    c = x1.cell(f, t, b=100)
    assert c["dAUC"]["est"] < 0 and c["D"]["est"] > 0


def test_holm_monotone():
    adj = x1.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)


def test_random_effects_identical_estimates():
    r = x1.random_effects([0.5, 0.5, 0.5], [0.1, 0.1, 0.1])
    assert r["est"] == pytest.approx(0.5) and r["tau2"] == 0


def test_c_item_render():
    from wf import c_ladder as C
    from wf.env.server import AlfworldClient

    c = AlfworldClient()
    t = _fail_item(c)
    twin, _ = x1.build_twin(c, t)
    for it in (x1.failure_record(t, "ok"), twin):
        ci = x1.to_c_item(it)
        a = C.render(ci, ci["task_lines"]["aligned"], "tx")
        s = C.render(ci, ci["task_lines"]["swapped"], "tx")
        assert a.endswith(f"> {it['action']}\n")
        diff = [i for i, (x, y) in enumerate(zip(a.split("\n"), s.split("\n"))) if x != y]
        assert len(diff) == 1


def test_analyse_end_to_end_mock(tmp_path, monkeypatch):
    from wf.env.server import AlfworldClient

    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "runs_mock"))
    p, sha = _items_file(tmp_path, AlfworldClient())
    out = tmp_path / "out"
    x1.main(["score-chat", "--model", "llama3.1-8b", "--items", str(p), "--items-sha", sha, "--out-root", str(out)])
    items = x1.load_items(str(p), sha)
    rows = x1._read_jsonl(out / "runs/chat/llama3.1-8b/scores.jsonl")
    vals = x1.chat_values(rows)
    assert {"full", "first", "cont", "yn"} <= set(vals)
    comp = x1.competence(vals, [t for t in items if t["item_set"] == "failure"],
                         [t for t in items if t["item_set"] == "twin"])
    assert "auc_neutral_full" in comp
