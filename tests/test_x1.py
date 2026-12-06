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


def _planted(shift_fail, shift_twin, n_games=120, per=3, seed=0, sd=1.0, sep=5.0):
    rng = random.Random(seed)
    rows = []
    for g in range(n_games):
        ge = rng.gauss(0, 0.3)
        for _ in range(per):
            bf = rng.gauss(-sep / 2, 1.5)
            bt = rng.gauss(sep / 2, 1.5)
            rows.append((f"g{g}", bf + shift_fail + ge + rng.gauss(0, sd), bf, bf + rng.gauss(0, 0.5),
                         bt + shift_twin + ge + rng.gauss(0, sd), bt, bt + rng.gauss(0, 0.5)))
    return rows


def _cell(rows, b=400):
    games = sorted({r[0] for r in rows})
    gi = {g: i for i, g in enumerate(games)}
    return x1.joint_bootstrap({"m": x1.Pairs(rows, gi)}, len(games), b=b)["m"]


def _read(c):
    return x1.readings(c, x1.tests_for(c))  # one test: unadjusted


@pytest.mark.parametrize("sf,st,want_c2", [(3.0, 0.0, "discrimination cost"), (0.0, 3.0, "favours successes"),
                                           (1.0, 1.0, None)])
def test_planted_readings(sf, st, want_c2):
    c = _cell(_planted(sf, st, sep=2.0))
    assert c["auc_swapped"]["est"] < x1.AUC_CEILING
    r = _read(c)
    if sf > 0.5:
        assert r["c1"] == "positive"
    if want_c2:
        assert r["c2"] == want_c2
    else:
        assert r["c2"] in ("no cost at this resolution", "not determined")


def test_ceiling_rule():
    c = _cell(_planted(3.0, 0.0, sep=12.0))
    assert c["auc_swapped"]["est"] >= x1.AUC_CEILING
    assert _read(c)["c2"] == "C2 at AUC ceiling"
    assert c["pair_margin_change_nats"]["est"] < 0  # the within-pair margin still shows the narrowing


def test_planted_null_c1():
    c = _cell(_planted(0.0, 0.0, n_games=400, sep=2.0))
    assert _read(c)["c1"] in ("about zero", "not determined")
    assert abs(c["dz_fail"]["est"]) < 0.1


def test_auc_change_sign_is_discrimination():
    c = _cell(_planted(2.0, 0.0, sep=2.0), b=100)
    assert c["dAUC"]["est"] < 0 and c["D"]["est"] > 0 and c["pair_margin_change_nats"]["est"] < 0


def test_joint_bootstrap_shares_draws():
    rows = _planted(1.0, 0.0, sep=2.0)
    games = sorted({r[0] for r in rows})
    gi = {g: i for i, g in enumerate(games)}
    res = x1.joint_bootstrap({"a": x1.Pairs(rows, gi), "b": x1.Pairs(rows, gi)}, len(games), b=50)
    assert np.array_equal(res["a"]["dz_fail"]["_draws"], res["b"]["dz_fail"]["_draws"])


def test_two_part_label_takes_larger_p():
    c = _cell(_planted(2.0, 0.0, sep=2.0), b=200)
    t = x1.tests_for(c)
    assert t["c2_cost"] == max(x1._p_above(-c["dAUC"]["_draws"], 0.0), x1._p_above(c["D"]["_draws"], 0.0))


def test_holm_monotone():
    adj = x1.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)


def test_ineligible_reasons():
    assert x1.ineligible_reason({"history_len": 0, "action": "take a 1 from b 1"}) == "step_0"
    assert x1.ineligible_reason({"history_len": 2, "action": "move a 1 to b 1"}).startswith("verb_move")
    assert x1.ineligible_reason({"history_len": 2, "action": "take a 1 from b 1",
                                 "scene_locations": {"a 1": ["c 1"]}}) == "object_not_at_receptacle_needs_carrying"
    assert x1.ineligible_reason({"history_len": 2, "action": "take a 1 from b 1",
                                 "scene_locations": {"a 1": ["b 1"]}}) is None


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


def test_mentions_recorded():
    from wf.env.server import AlfworldClient

    c = AlfworldClient()
    t = _fail_item(c)
    twin, _ = x1.build_twin(c, t)
    assert twin["goal_mentions"] >= 1 and twin["failure_goal_mentions"] == x1.mention_count(t["history_text"], t["goal_object"])


def test_analyse_end_to_end_mock(tmp_path, monkeypatch):
    from wf.env.server import AlfworldClient

    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "runs_mock"))
    p, sha = _items_file(tmp_path, AlfworldClient())
    out = tmp_path / "out"
    for m in ("llama3.1-8b", "qwen3-8b"):
        x1.main(["score-chat", "--model", m, "--items", str(p), "--items-sha", sha, "--out-root", str(out)])
    assert x1.main(["analyse", "--items", str(p), "--items-sha", sha, "--out-root", str(out),
                    "--out", str(tmp_path / "m.json")]) == 0
    m = json.loads((tmp_path / "m.json").read_text())
    assert m["synthetic"] is True and m["n_pairs"] == 1 and set(m["chat"]) == {"llama3.1-8b", "qwen3-8b"}


def test_mfail_builder_mock():
    from wf.env.server import AlfworldClient

    c = AlfworldClient()
    t = _fail_item(c)
    t["scene_receptacles"] = ["countertop 1", "drawer 1", "cabinet 1", "sinkbasin 1"]
    twin, _ = x1.build_twin(c, t)
    m, why = x1.build_mfail(c, t, twin)
    assert why == "ok", why
    assert m["true_obs"] == x1.NOOP and m["action"] == t["action"] and m["item_set"] == "mfail"
    assert m["added_actions"][:2] == ["go to drawer 1", "open drawer 1"] and m["away_to"] == "countertop 1"
    assert m["goal_mentions"] >= 1 and m["history_text"].startswith(t["history_text"])


def test_summary_excludes_ceiling_models():
    rows_low = _planted(2.0, 0.0, sep=2.0)             # a real cost, below the ceiling
    rows_ceil = _planted(2.0, 0.0, sep=14.0, seed=3)   # same shift, at the AUC ceiling
    games = sorted({r[0] for r in rows_low} | {r[0] for r in rows_ceil})
    gi = {g: i for i, g in enumerate(games)}
    res = x1.joint_bootstrap({"low": x1.Pairs(rows_low, gi), "ceil": x1.Pairs(rows_ceil, gi)}, len(games), b=200)
    assert res["ceil"]["auc_swapped"]["est"] >= x1.AUC_CEILING > res["low"]["auc_swapped"]["est"]
    below = x1._mean_block([res["low"]])
    allm = x1._mean_block([res["low"], res["ceil"]])
    r = x1.readings(allm, {**x1.tests_for(allm), **{k: v for k, v in x1.tests_for(below).items() if k.startswith("c2_")}},
                    ceiling_from=below)
    assert r["c2"] == "discrimination cost" and r["c2_margin"] == "margin narrows"
    assert x1.readings(allm, x1.tests_for(allm), ceiling_from={"_empty": True})["c2"] == "all models at AUC ceiling"


def test_p_above_and_holm_handle_nan():
    assert np.isnan(x1._p_above(np.array([np.nan, np.nan]), 0.1))
    assert x1._p_above(np.array([0.0, 0.5, np.nan]), 0.1) == 0.5
    adj = x1.holm({"a": float("nan"), "b": 0.01})
    assert adj["a"] == 1.0 and adj["b"] == pytest.approx(0.02)


def test_incomplete_model_excluded(tmp_path, monkeypatch):
    from wf.env.server import AlfworldClient

    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "runs_mock"))
    p, sha = _items_file(tmp_path, AlfworldClient())
    out = tmp_path / "out"
    x1.main(["score-chat", "--model", "llama3.1-8b", "--items", str(p), "--items-sha", sha, "--out-root", str(out)])
    items = x1.load_items(str(p), sha)
    rows = x1._read_jsonl(out / "runs/chat/llama3.1-8b/scores.jsonl")
    assert x1.completeness(rows, items, "chat")["complete"]
    assert not x1.completeness(rows[:-1], items, "chat")["complete"]
    m = x1.analyse(items, {"llama3.1-8b": rows[:-1]}, {}, b=20)
    assert m["chat"]["llama3.1-8b"]["competence"]["completeness"]["complete"] is False
    assert all(v["models"] == [] for v in m["summary_across_models"]["vs_failure"].values())


def test_analyse_refuses_foreign_items(tmp_path, monkeypatch):
    from wf.env.server import AlfworldClient

    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "runs_mock"))
    p, sha = _items_file(tmp_path, AlfworldClient())
    out = tmp_path / "out"
    x1.main(["score-chat", "--model", "llama3.1-8b", "--items", str(p), "--items-sha", sha, "--out-root", str(out)])
    meta = out / "runs/chat/llama3.1-8b/run_meta.json"
    m = json.loads(meta.read_text()); m["items_sha256"] = "0" * 64; meta.write_text(json.dumps(m))
    with pytest.raises(SystemExit):
        x1.main(["analyse", "--items", str(p), "--items-sha", sha, "--out-root", str(out), "--out", str(tmp_path / "m.json")])


def test_smoke_gate_counts(tmp_path, monkeypatch):
    import subprocess, sys
    from pathlib import Path
    from wf.env.server import AlfworldClient

    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "runs_mock"))
    p, sha = _items_file(tmp_path, AlfworldClient())
    out = tmp_path / "out"
    x1.main(["score-chat", "--model", "llama3.1-8b", "--items", str(p), "--items-sha", sha, "--out-root", str(out),
             "--limit", "10"])
    script = Path(__file__).resolve().parents[1] / "scripts/research/x1_smoke_readout.py"
    run = lambda: subprocess.run([sys.executable, str(script), str(out), "--items", str(p), "--items-sha", sha,
                                  "--limit", "10", "--gate", str(tmp_path / "g.json"), "--expect-chat", "llama3.1-8b"],
                                 capture_output=True, text=True, env={**os.environ})
    r = run()
    assert r.returncode == 0, r.stderr
    assert json.loads((tmp_path / "g.json").read_text())["pass"] is True
    sp = out / "smoke/chat/llama3.1-8b/scores.jsonl"
    sp.write_text("".join(sp.read_text().splitlines(keepends=True)[:-1]))  # drop one record
    run()
    g = json.loads((tmp_path / "g.json").read_text())
    assert g["pass"] is False and g["chat_models"] == ["llama3.1-8b"]
