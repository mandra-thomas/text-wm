"""CLX proposer-only pilot: grammar, cost-to-go, episodes, mock end-to-end run with resume and shared lists."""
import json

import pytest

pytest.importorskip("scipy")

from wf.research.clx import ctg, episode as E, grammar as G, pilot, proposer as P
from wf.textcraft import world as W


def test_canonical_form_and_env_reply():
    a = "craft 1 golden carrot using 8 gold nugget, 1 carrot"
    b = "CRAFT  01 minecraft:golden carrot using 1  carrot,8 gold nugget"
    assert G.canonical(a) == G.canonical(b) == "craft 1 golden carrot using 1 carrot, 8 gold nugget"
    assert G.parse("Action: get 8 gold nugget.") == "get 8 gold nugget"
    assert G.parse("Thought: first get nuggets") is None and G.parse("") is None
    g = "minecraft:golden_carrot"
    ep = E.Episode(g, list(W.recipe_tree(g)))
    ep.step("get 8 gold nugget"); ep.step("get 1 carrot")
    assert ep.label(a)["reply"] == ep.label(G.canonical(b))["reply"] == "Crafted 1 minecraft:golden_carrot"
    assert ep.label(G.canonical(b))["terminal"]


def test_ilp_equals_bfs_small():
    sel = pilot.select_goals()
    for r in sel["plan4"][:6]:
        b = ctg.bfs_cost_to_go(r["iid"], {}, node_cap=200_000)
        assert b[1] and b[0] == ctg.ilp_cost_to_go(r["iid"], {}) == 4


def test_selection_rule():
    sel = pilot.select_goals()
    pool = pilot.v4_pool()
    ids = [r["iid"] for r in sel["plan4"] + sel["long"]]
    assert len(sel["plan4"]) == 27 and len(sel["long"]) == 20 and not set(ids) & pool
    assert all(r["plan"] == 4 for r in sel["plan4"]) and all(15 <= r["plan"] and pilot.budget(r["plan"]) <= 90 for r in sel["long"])
    assert [r["plan"] for r in sel["long_excluded_by_cap"]] == [48]
    assert len(pilot.plan_episodes()) == 27 * 5 + 20 * 4


def test_lines_deterministic_and_complete():
    g = "minecraft:bookshelf"
    s = E.episode_seed(g, 1)
    a, b = E.episode_lines(g, s), E.episode_lines(g, s)
    assert a == b and set(W.recipe_tree(g)) <= set(a) and len(a) <= len(W.recipe_tree(g)) + 10


def test_prompt_and_rank():
    assert P.ONE_LINE in P.SYSTEM and "Thought:" not in P.SYSTEM
    m = P.messages("Crafting commands:\nx\n\nGoal: craft y.")
    assert m[1]["content"].endswith("\n\nNext action:")
    assert P.rank(["b", "a", "a", None, "c"]) == ["b", "a", "c"]
    assert P.rank([None, "a", "c", "c"]) == ["c", "a"]
    assert P.PROPOSERS["qwen3-32b"].revision.startswith("9216db57")


def test_mock_run_resume_and_shared_lists(tmp_path, monkeypatch):
    eps = pilot.plan_episodes()
    small = [e for e in eps if e["stratum"] == "plan4"][:2]
    monkeypatch.setattr(pilot, "plan_episodes", lambda: small)
    args = ["run", "--model", "qwen3-32b", "--out", str(tmp_path), "--mock"]
    assert pilot.main(args) == 0
    recs = {p.name: json.loads(p.read_text()) for p in (tmp_path / "episodes").glob("*.json")}
    assert len(recs) == 4
    for r in recs.values():
        assert r["status"] in ("success", "budget", "empty_list") and r["n_steps"] <= r["budget"]
    e0 = small[0]
    nv, lo = (recs[pilot.ep_name(e0, a)] for a in pilot.ARMS)
    assert nv["steps"][0]["hkey"] == lo["steps"][0]["hkey"] and lo["steps"][0]["cached"]
    assert pilot.main(["done", "--model", "qwen3-32b", "--out", str(tmp_path)]) == 0
    p = tmp_path / "episodes" / pilot.ep_name(e0, "list_oracle")
    before = json.loads(p.read_text()); p.unlink()
    assert pilot.main(["done", "--model", "qwen3-32b", "--out", str(tmp_path)]) == 1
    assert pilot.main(args) == 0
    after = json.loads(p.read_text())
    assert [s["action"] for s in after["steps"]] == [s["action"] for s in before["steps"]]
    assert all(s["cached"] for s in after["steps"])
    st = [json.loads(x) for x in (tmp_path / "states" / f"{e0['goal'].split(':')[1]}__0.jsonl").read_text().splitlines()]
    for s in st:
        assert len(s["raw"]) == 12 and set(s["list8"]) <= set(s["list12"]) and set(s["labels"]) == set(s["list12"])


def test_analysis_on_mock(tmp_path, monkeypatch):
    from wf.research.clx import pilot_analysis as A
    eps = pilot.plan_episodes()
    small = [e for e in eps if e["stratum"] == "plan4"][:3] + [e for e in eps if e["stratum"] == "long" and e["plan"] == 15][:3]
    monkeypatch.setattr(pilot, "plan_episodes", lambda: small)
    monkeypatch.setattr(A, "N_BOOT", 3); monkeypatch.setattr(A, "N_SIM", 3)
    run = tmp_path / "qwen3-32b"
    assert pilot.main(["run", "--model", "qwen3-32b", "--out", str(run), "--mock"]) == 0
    sizing = tmp_path / "s.json"
    jp = {"P_G1": 0.5, "P_G2_and_AUROC": 0.85, "P_G3conf": 0.85, "P_qwen_G3": 0.25, "P_any_confirmatory_contrast": 0.3,
          "P_primary_transfer": 0.09}
    sizing.write_text(json.dumps({"joint_probability": {k: jp for k in ("low", "central", "high")}}))
    assert A.main(["--runs", str(run), "--sizing", str(sizing), "--out", str(tmp_path / "m.json")]) == 0
    m = json.loads((tmp_path / "m.json").read_text())["models"]["qwen3-32b"]
    assert m["n_pairs"] == 6 and 0 <= m["P_G1"] <= 1 and m["regret_none"] == 0
    # regret: an infeasible candidate costs exactly one interaction
    st = [json.loads(x) for p in (run / "states").glob("*.jsonl") for x in p.read_text().splitlines()]
    s = next(s for s in st if any(not l["feasible"] for l in s["labels"].values()))
    r = A.regrets(_goal_of(s, run), s, A.Costs())
    assert all(r[a] == 1 for a, l in s["labels"].items() if not l["feasible"])


def _goal_of(state, run):
    for p in (run / "states").glob("*.jsonl"):
        if state["hkey"] in p.read_text():
            return "minecraft:" + p.stem.rsplit("__", 1)[0]


def test_frozen_goal_record_matches_rule():
    rec = json.loads((pilot.POOL_FILE.parent / "pilot_goals.json").read_text())
    assert [tuple(x) for x in rec["episodes"]] == [(e["goal"], e["k"], e["seed"]) for e in pilot.plan_episodes()]
