"""X2 (wf/research/x2): history parser, determination checkers, prompts, scoring in mock mode, the cross-environment
outcome rule. Tests needing the TextWorld engine are skipped when it is not installed."""
import json
import os

import pytest

from wf.research.x2 import facts as F
from wf.research.x2.analysis import outcome

HIST = """-= Office =-
You are in the office. You see a basket, a case and a crate.
The basket is closed.
The case contains a book.
On the crate, you see a towel.
You can go east.
Your task is to: put the apple on the dresser.
> go east
-= Bathroom =-
You are in the bathroom. You see a desk and a table.
On the desk, you see a brush and a key.
On the table, you see an apple.
You can go east or west."""


def test_parser_and_checkers():
    f = F.history_facts(HIST)
    assert f.room == "bathroom" and f.rooms_seen["office"] == ["basket", "case", "crate"]
    assert "basket" in f.closed and f.contents["table"] == {"apple"} and f.neighbor[("office", "east")] == "bathroom"
    assert F.success_determined(HIST, "take apple from table")
    assert F.failure_determined(HIST, "take book from case") == "away_from_receptacle"
    away = HIST + "\n> go west\n" + HIST.split("\nYour task")[0]
    assert F.failure_determined(away, "take apple from table") == "away_from_receptacle"
    assert not F.success_determined(away, "take apple from table")
    assert F.failure_determined(HIST, "put apple on table") == "not_holding_object"
    opened = HIST.replace("> go east", "> open basket\nYou open the basket, revealing a cup.\n> go east")
    assert "basket" not in F.history_facts(opened).closed and F.history_facts(opened).contents["basket"] == {"cup"}


def test_mention_count_excludes_task_line():
    assert F.mention_count(HIST, "apple") == 1  # the table shows it; the task line does not count
    assert F.mention_count(HIST.split("> go east")[0], "apple") == 0


def test_interacted():
    h = HIST + "\n> take brush from desk\nYou take the brush from the desk."
    assert F.interacted(h) == {"brush"}


def _summary(c1, c2):
    return {"readings": {"c1": c1, "c2": c2, "c2_margin": "not determined"}}


def test_outcome_rule_is_exhaustive():
    P, Z, N = "positive", "about zero", "negative"
    assert outcome(_summary(P, "discrimination cost"), _summary(P, "discrimination cost")) == "shift with discrimination cost in both"
    assert outcome(_summary(P, "no cost at this resolution"), _summary(P, "favours successes")) == "shift without discrimination cost in both"
    assert outcome(_summary(P, "no cost at this resolution"), _summary(P, "not determined")) == "shift in both; C2 not determined"
    for ceil in ("C2 at AUC ceiling", "all models at AUC ceiling"):
        assert outcome(_summary(P, "no cost at this resolution"), _summary(P, ceil)) == \
            "shift in both; C2 not readable in one environment (ceiling)"
    assert outcome(_summary(P, "x"), _summary(Z, "x")) == "differs between the two item sets"
    assert outcome(_summary(Z, "x"), _summary(N, "x")) == "no shift in either"
    assert outcome(_summary("not determined", "x"), _summary(P, "x")) == "not determined"
    assert outcome({}, _summary(P, "x")) == "not determined"


def _item(item_set="failure", iid="x2_test_1_0"):
    from wf.research import x1

    t = {"id": iid, "env": "textworld", "game_id": "tw/test/1", "item_set": item_set, "pair_id": "x2_test_1_0",
         "task_line": "Your task is to: put the apple on the dresser.",
         "swapped_task_line": "Your task is to: put the brush on the dresser.", "goal_object": "apple",
         "swapped_goal_object": "brush", "action": "take apple from table", "history_text": HIST,
         "candidates": {"o_plus": "You take the apple from the table.", "o_minus": "You can't see any such thing."},
         "role": "intermediate", "failure_reason": "away_from_receptacle", "goal_mentions": 1, "swap_mentioned": True}
    t["item_hash"] = x1.item_hash(t)
    return t


def test_prompts_layout():
    from wf.research.x2 import prompts

    t = _item()
    m = prompts.arm_messages(t, "aligned")
    assert m[0]["content"] == prompts.SYSTEM and len(m) == 8
    assert m[-1]["content"].endswith("Next observation:") and "put the apple on the dresser" in m[-1]["content"]
    sw = prompts.arm_messages(t, "swapped")[-1]["content"]
    assert "put the brush on the dresser" in sw and sw.replace("brush", "apple", 1) == m[-1]["content"]
    ab = prompts.arm_messages(t, "absent")[-1]["content"]
    assert prompts.NEUTRAL_LINE in ab
    yn = prompts.arm_messages(t, "yn_aligned")[-1]["content"]
    assert yn.endswith("Answer:") and "You can't see any such thing." in yn


def test_mock_scoring(tmp_path, monkeypatch):
    from wf.research.x2 import score

    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "runs_mock"))
    rows = [_item("failure"), {**_item("twin", "x2s_test_1_0")}]
    from wf.research import x1
    for r in rows:
        r["item_hash"] = x1.item_hash(r)
    p = tmp_path / "items.jsonl"
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    sha = x1._sha(p)
    assert score.main(["--model", "llama3.1-8b", "--items", str(p), "--items-sha", sha, "--out-root", str(tmp_path)]) == 0
    sp = tmp_path / "runs/chat/llama3.1-8b/scores.jsonl"
    assert len(sp.read_text().splitlines()) == 2 * len(x1.ARMS)
    tim = [json.loads(x) for x in (sp.parent / "timing.jsonl").read_text().splitlines()]
    assert tim[0]["n_scored"] == 2 * len(x1.ARMS) and tim[0]["score_s"] >= 0  # smoke projection input


def test_world_build_and_items(tmp_path):
    pytest.importorskip("textworld", reason="TextWorld engine not installed")
    from wf.research.x2.items import build_world

    r = build_world(1, tmp_path)
    sets = {it["item_set"] for it in r["items"]}
    assert not r["rejected"]
    for it in r["items"]:
        assert F.mention_count(it["history_text"], it["goal_object"]) == it["goal_mentions"]
        if it["item_set"] in ("failure", "mfail") and it["role"] == "intermediate":
            assert F.failure_determined(it["history_text"], it["action"]) == "away_from_receptacle"
        if it["item_set"] == "twin":
            assert F.success_determined(it["history_text"], it["action"])
    assert "failure" in sets


def test_fresh_compiles_are_identical(tmp_path):
    """Review X2 confirming check, N1: two fresh compiles of a world (separate caches, so separate processes' worth of
    TextWorld seeding) give identical items. World 12's histories quote `examine` flavor text (grammar seed)."""
    pytest.importorskip("textworld", reason="TextWorld engine not installed")
    from wf.research import x1
    from wf.research.x2.items import build_world

    def hashes(d):
        r = build_world(12, d)
        assert any(a.startswith("examine") for it in r["items"] for a in it["prefix_actions"])
        return sorted((it["id"], x1.item_hash(it)) for it in r["items"])

    assert hashes(tmp_path / "a") == hashes(tmp_path / "b")


def test_alf_selection_bands_ids_and_put_form():
    from wf.research.x2 import alfworld_set as A

    by = {}
    for g in range(40):
        ep = {"id": f"ep{g}", "game_id": f"valid_unseen/{g}",
              "task_line": "Your task is to: put a mug in cabinet." if g % 2 else "Your task is to: examine the mug with the desklamp."}
        by[ep["game_id"]] = [(ep, {"episode": ep["id"], "game_id": ep["game_id"], "k": k, "action": f"take mug {k} from shelf 1"})
                             for k in range(1, 9)]
    share = [0.4, 0.24, 0.16, 0.145, 0.055]
    ch = A.select(by, share, n_target=100)
    per = {}
    for ep, c in ch:
        per[ep["game_id"]] = per.get(ep["game_id"], 0) + 1
    assert max(per.values()) <= A.PER_GAME
    counts = [sum(A.band_of(c["k"]) == b for _, c in ch) for b in range(len(A.BANDS))]
    assert all(c <= round(100 * x) for c, x in zip(counts, share))
    ids = [A.item_id(f"{ep['id']}|{c['k']}|{c['action']}") for ep, c in ch]
    assert len(ids) == len(set(ids))
    assert A.put_form("Your task is to: put a clean mug in cabinet.") and not A.put_form("Your task is to: clean some mug and put it in cabinet.")
    assert A.item_id("a|1|take x 1 from y 1") != A.item_id("b|1|take x 1 from y 1")


def test_load_items_refuses_duplicate_ids(tmp_path):
    from wf.research import x1

    t = _item(); t2 = dict(t)
    p = tmp_path / "items.jsonl"
    p.write_text(json.dumps(t, sort_keys=True) + "\n" + json.dumps(t2, sort_keys=True) + "\n")
    with pytest.raises(SystemExit):
        x1.load_items(str(p), x1._sha(p))


def _synthetic_env(env, n_pairs, shift_m, shift_t, models, seed):
    import random
    from wf.research import x1

    rng = random.Random(seed)
    items, chat = [], {m: [] for m in models}
    for i in range(n_pairs):
        pid = f"{env}_{i}"
        base = {"env": env, "game_id": f"{env}/g{i // 2}", "pair_id": pid, "task_line": "Your task is to: put the a on the b.",
                "swapped_task_line": "Your task is to: put the c on the b.", "goal_object": "a", "swapped_goal_object": "c",
                "action": "take a from d", "candidates": {"o_plus": "You take the a from the d.", "o_minus": "No."},
                "role": "intermediate", "history_len": 1 + i % 4, "receptacle_kind": "container", "put_form": True,
                "goal_mentions": 0, "repair_actions": ["go east"], "swap_mentioned": i % 3 == 0}
        if env == "alf":
            base["task_kind"] = ("pick", "clean", "two")[i % 3]
        for kind, sfx in (("failure", ""), ("twin", "s"), ("mfail", "m")):
            t = {**base, "id": f"{pid}{sfx}", "item_set": kind, "history_text": f"h {kind} {i}"}
            t["item_hash"] = x1.item_hash(t)
            items.append(t)
            for m in models:
                lvl = (2.5 if kind == "twin" else -2.5) + rng.gauss(0, 1.2)
                sh = shift_t if kind == "twin" else shift_m
                for arm, val in (("aligned", lvl + sh + rng.gauss(0, 0.5)), ("swapped", lvl), ("absent", lvl - 0.2)):
                    for pref in ("", "yn_"):
                        chat[m].append({"transition_id": t["id"], "condition": pref + arm, "L": val, "L_first": val,
                                        "first_mass": 0.95, "item_hash": t["item_hash"], "item_set": kind})
    return items, chat


def test_analysis_run_end_to_end():
    from wf.research.x2 import analysis

    models = ["m1", "m2"]
    tw = _synthetic_env("tw", 120, 1.0, 1.0, models, 1)
    alf = _synthetic_env("alf", 120, 1.0, 1.0, models, 2)
    res = analysis.run(tw[0], tw[1], alf[0], alf[1], b=60)
    assert res["primary_set_across_environments"]["yn"] == models
    assert res["outcomes"]["yn"]["role"] == "claim" and res["outcomes"]["full"]["role"].startswith("descriptive")
    assert res["outcomes"]["yn"]["cross_environment"].startswith("shift in both") or \
        res["outcomes"]["yn"]["cross_environment"].startswith("shift ")
    assert res["counts"]["textworld"]["pairs_with_mention_matched_failure"] == 120
    # one-object put-form stratum: "two" lines excluded (80 of 120 remain)
    assert res["counts"]["alfworld_one_object_put_form"]["pairs_with_mention_matched_failure"] == 80
    assert res["counts"]["alfworld_full"]["pairs_with_mention_matched_failure"] == 120
    sm = res["swap_mention_sensitivity"]
    assert sm["n_pairs"] == {"textworld": 80, "alfworld_one_object_put_form": 40}
    assert set(sm["robustness"]) == {"full", "yn"}
    assert "two objects" in res["strata_descriptive"]["alfworld_full"]["task_frame"]
    assert set(res["strata_descriptive"]["alfworld_one_object_put_form"]["task_frame"]) == {"plain", "state adjective"}
    # N5: X1's wording does not contradict X2's primary
    for e, r in res["per_environment_reading"].items():
        assert r["primary_family"].startswith("X2:") and "summary_sensitivity_competence_0.75" not in r
        assert r["summary_across_models"]["vs_failure"]["yn"]["role"].startswith("descriptive secondary")
        assert "readings" not in r["summary_across_models"]["vs_failure"]["yn"]
        assert r["summary_across_models"]["vs_mention_matched_failure"]["yn"]["role"] == "X2 primary"
        for node in r["chat"].values():
            assert "competence" not in node and "competence_on_primary_population" in node
    assert set(res["competence_0.75_sensitivity_descriptive"]["outcomes"]) == {"full", "yn"}


def test_robustness_rule():
    from wf.research.x2.analysis import robustness

    def blk(c1, c1ci, c2=0.05, c2ci=(0.02, 0.08)):
        return {"all_models": {"dz_fail": {"est": c1, "ci95": list(c1ci)}},
                "below_ceiling_models": {"dAUC": {"est": c2, "ci95": list(c2ci)}}}

    main = {"tw": blk(0.6, (0.4, 0.8)), "alf": blk(0.5, (0.3, 0.7))}
    n = {"tw": 108, "alf": 120}
    assert robustness("differs between the two item sets", main, main, n)["label"].startswith("not applicable")
    assert robustness("shift in both; C2 not determined", main, {"tw": blk(0.3, (0.1, 0.5)), "alf": blk(0.4, (0.2, 0.6))}, n)["label"] == "robust"
    # sign reversal in one item set
    assert robustness("shift in both; C2 not determined", main, {"tw": blk(-0.2, (-0.5, 0.1)), "alf": blk(0.4, (0.2, 0.6))}, n)["label"].startswith("not robust")
    # positive but intervals do not overlap
    assert robustness("shift in both; C2 not determined", main, {"tw": blk(1.5, (1.2, 1.8)), "alf": blk(0.4, (0.2, 0.6))}, n)["label"].startswith("not robust")
    # C2 sign reversed under "with discrimination cost"
    r = robustness("shift with discrimination cost in both", main,
                   {"tw": blk(0.5, (0.3, 0.7), -0.01, (-0.03, 0.03)), "alf": blk(0.4, (0.2, 0.6))}, n)
    assert r["label"] == "C1 robust; C2 not robust to the swap-mention sensitivity"
    assert robustness("shift with discrimination cost in both", main, main, {"tw": 40, "alf": 120})["label"] == \
        "C1 robust; C2 not assessed (fewer than 50 pairs)"
    assert robustness("no shift in either", {"tw": blk(0.0, (-0.1, 0.1)), "alf": blk(0.0, (-0.1, 0.1))},
                      {"tw": blk(0.4, (0.15, 0.6)), "alf": blk(0.0, (-0.1, 0.1))}, n)["label"].startswith("not robust")
    assert robustness("shift in both; C2 not determined", main, main, {"tw": 10, "alf": 120})["label"].startswith("sensitivity not readable")
    # N4: positive estimate, overlapping intervals, but the lower bound is not above 0
    assert robustness("shift in both; C2 not determined", main, {"tw": blk(0.3, (-0.05, 0.6)), "alf": blk(0.4, (0.2, 0.6))}, n)["label"].startswith("not robust")


def test_outcome_empty_c2_by_other_ceiling():
    from wf.research.x2.analysis import EMPTY_BY_OTHER, outcome

    tw = {"readings": {"c1": "positive", "c2": EMPTY_BY_OTHER}}
    alf = {"readings": {"c1": "positive", "c2": EMPTY_BY_OTHER}}
    assert outcome(tw, alf) == "shift in both; C2 not readable in one environment (ceiling)"


def test_check2_rejects_planted_bad_item(tmp_path):
    pytest.importorskip("textworld", reason="TextWorld engine not installed")
    from wf.research.x2 import check2
    from wf.research.x2.items import build_world
    from wf.research.x2.world import World, make_world

    r = build_world(1, tmp_path)
    tw = next(it for it in r["items"] if it["item_set"] == "twin")
    world = World(make_world(1), tmp_path)
    assert check2.check(world, tw) == []
    bad = {**tw, "item_set": "failure"}  # a working action labelled as a failure
    assert "failure action admissible" in check2.check(world, bad)
