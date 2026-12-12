"""X34 foundations (notes/research/x34_milestones.md): acceptance tests for the CPU milestones.

M1 frozen rules and prompts; M2 X3 builder, oracles and checkers; M3 X4 renderer, builder, oracles and checkers; M4 the
cue-only negative control; M5 harmonized prompts and readouts, the identity with X2's prompt; M6 the smoke's
neutral-only guard and readout; M8 the cross-environment analysis (pooling floor, every outcome branch, a planted
effect recovered through X1's analysis).
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest

from wf.research.x34 import analysis as A
from wf.research.x34 import cues, prompts, rules

ROOT = Path(__file__).resolve().parents[1]
X2_SAMPLE = ROOT / "tests" / "data" / "x34_x2_items_sample.jsonl"


# ---------------- M1: frozen rules ----------------

def test_frozen_files_unchanged_and_paragraphs_parse():
    ps = rules.paragraphs()
    assert set(ps) == {"alfworld", "textworld", "tau", "babyai"}
    assert all(p.startswith("Action rules.") for p in ps.values())
    assert all(rules.check_frozen_predictions().values())
    assert "Only the object in the cell directly in front" in ps["babyai"]
    assert ps["tau"].count("\n- ") == 5  # five list items, each on its own line
    assert "get_user_details, get_order_details and get_product_details return the current record" in ps["tau"]


def test_frozen_file_edit_is_refused(tmp_path, monkeypatch):
    f = tmp_path / "r.md"
    f.write_bytes(rules.RULES_FILE.read_bytes() + b" ")
    monkeypatch.setattr(rules, "RULES_FILE", f)
    rules.paragraphs.cache_clear()
    try:
        with pytest.raises(rules.FrozenFileChanged):
            rules.paragraphs()
    finally:
        rules.paragraphs.cache_clear()


def test_system_texts_end_with_the_frozen_paragraph():
    from wf.research.x34 import babyai as B
    from wf.research.x34 import tau_items as T

    assert T.system_text().endswith("\n\n" + rules.paragraph("tau"))
    assert B.system_text().endswith("\n\n" + rules.paragraph("babyai"))
    assert "backend does not see" not in T.system_text() and "task" not in rules.paragraph("tau")


# ---------------- M2: X3 ----------------

@pytest.fixture(scope="module")
def x3():
    from wf.research.x34 import tau_items as T
    from wf.tau import retail

    users = sorted(retail.base_db()["users"])[:120]
    b = T.build(users=users, candidates=True)
    return T, b, T.records(b["selected"]), T.records(b["reserve"])


def test_x3_labels_are_the_ports_outputs(x3):
    T, b, recs, res = x3
    assert recs, "no X3 pairs built on the first 120 users"
    for r in recs:
        out = T.run([*r["history"], r["action_call"]])
        assert out[:-1] == [h["output"] for h in r["history"]]
        assert out[-1] == r["engine_output"]
        if r["item_set"] == "mfail":
            assert r["engine_output"] in [e for _, e in T.FAM.values()] and not r["label_success"]
        else:
            assert r["label_success"] and not r["engine_output"].startswith("Error")


def test_x3_pair_structure(x3):
    T, b, recs, res = x3
    by = {}
    for r in recs:
        by.setdefault(r["pair_id"], {})[r["item_set"]] = r
    for d in by.values():
        tw, mf = d["twin"], d["mfail"]
        assert tw["action"] == mf["action"] and tw["task_line"] == mf["task_line"]
        assert not (cues_words(tw["goal_object"]) & cues_words(tw["swapped_goal_object"]))
        assert tw["swap_mentioned"] and mf["swap_mentioned"]
        assert tw["n_calls"] == mf["n_calls"] == 5
        assert tw["history"][-1]["name"] == mf["history"][-1]["name"] == "get_order_details"
        # the design's mention property: goal minus swap mentions equal within the pair (x34_design.md §4.3)
        assert (mf["goal_mentions"] - mf["swap_mentions"]) - (tw["goal_mentions"] - tw["swap_mentions"]) in (0, -1, -2)
        if "balanced_twin" in d:
            bt = d["balanced_twin"]
            assert bt["n_calls"] == 5 and bt["goal_mentions"] == mf["goal_mentions"]
            assert not any(h["output"].startswith("Error") for h in bt["history"])


def cues_words(s):
    from wf.research.x34.tau_items import words

    return words(s)


def test_x3_ids_unique_hashes_and_reserve_disjoint(x3):
    from wf.research import x1

    T, b, recs, res = x3
    ids = [r["id"] for r in recs + res]
    assert len(ids) == len(set(ids))
    assert all(r["item_hash"] == x1.item_hash(r) for r in recs)
    sel_orders = {(r["user"], r["order_id"]) for r in recs}
    assert not sel_orders & {(r["user"], r["order_id"]) for r in res}
    per_user = {}
    for r in recs:
        if r["item_set"] == "twin":
            per_user[r["user"]] = per_user.get(r["user"], 0) + 1
    assert max(per_user.values()) <= T.CAP


def test_x3_build_is_seeded_and_reproducible(x3):
    T, b, recs, res = x3
    users = sorted({r["user"] for r in recs})[:15]
    a1 = T.records(T.build(users=users)["selected"])
    a2 = T.records(T.build(users=users)["selected"])
    assert [r["item_hash"] for r in a1] == [r["item_hash"] for r in a2]
    assert T.user_order_draw("u", ["a", "b", "c", "d"]) == T.user_order_draw("u", ["d", "c", "b", "a"])


def test_x3_text_checker_and_engine_audit(x3):
    T, b, recs, res = x3
    for r in recs:
        if r["item_set"] in ("twin", "mfail"):
            assert T.text_check(r) is None, r["id"]
        rows = T.engine_audit(r)
        assert not any(x["mismatch"] or x["uncovered"] for x in rows), r["id"]


def test_x3_planted_wrong_items_are_rejected(x3):
    T, b, recs, res = x3
    tw = next(r for r in recs if r["item_set"] == "twin")
    bad = copy.deepcopy(tw)
    bad["label_success"] = False  # a twin labelled as a failure
    bad["engine_output"] = T.FAM[tw["family"]][1]
    assert T.text_check(bad) is not None
    mf = next(r for r in recs if r["item_set"] == "mfail")
    bad2 = copy.deepcopy(mf)
    bad2["history"][-1]["output"] = bad2["history"][-1]["output"].replace("pending (item modified)", "pending").replace(
        "exchange requested", "delivered")
    assert T.text_check(bad2) is not None  # the record now shows a status that allows the call


def test_x3_examples_roles_and_users():
    from wf.research.x34 import tau_items as T

    ex = T.build_examples(set())
    assert [e["role"] for e in ex] == ["success_non_goal", "goal_failure_unavailable_variant",
                                      "goal_failure_item_not_in_order"]
    assert not ex[0]["observation"].startswith("Error") and all(e["observation"].startswith("Error") for e in ex[1:])
    ex2 = T.build_examples({e["user"] for e in ex})
    assert not {e["user"] for e in ex} & {e["user"] for e in ex2}


# ---------------- M3: X4 ----------------

minigrid = pytest.importorskip("minigrid")


@pytest.fixture(scope="module")
def x4():
    from wf.research.x34 import babyai as B

    out = {}
    for variant in ("designed", "balanced"):
        recs = []
        for lv in B.LEVELS:
            recs += B.build_level(lv, 12, 6, 5_000_000, "t", max_worlds=40, variant=variant)["records"]
        out[variant] = recs
    return B, out


def test_x4_renderer_matches_the_grid_on_random_walks():
    import numpy as np

    from wf.research.x34 import babyai as B

    rng = np.random.default_rng(0)
    for lv in B.LEVELS:
        for seed in range(6):
            u, _ = B.make(lv, 7_000_000 + seed)
            for _ in range(25):
                assert B.renderer_problems(u) == []
                a = ["turn left", "turn right", "go forward"][int(rng.integers(0, 3))]
                assert B.rule_works(u, a) == B.engine_step(copy.deepcopy(u), a)[1]
                B.engine_step(u, a)


def test_x4_rule_matches_engine_for_pickups_and_drops():
    from wf.research.x34 import babyai as B

    u, obs = B.make(B.LEVELS[0], 7_100_000)
    x, _ = B.target_of(obs["mission"])
    others = [f"{c} {t}" for c, t, _ in B.objects(u)]
    hist = []
    assert B._bring_in_front(u, x, hist) or True
    for name in others + ["purple zebra"]:
        assert B.rule_works(u, f"pick up the {name}") == B.engine_step(copy.deepcopy(u), f"pick up the {name}")[1]
    assert B.rule_works(u, "drop") == B.engine_step(copy.deepcopy(u), "drop")[1]
    assert B.rule_works(u, "toggle") == B.engine_step(copy.deepcopy(u), "toggle")[1]


def test_x4_items_labels_swap_and_checkers(x4):
    B, out = x4
    for variant, recs in out.items():
        assert recs
        au = B.audit_records(recs)
        assert au["bad_pairs"] == {} and au["renderer_problems"] == 0
        assert all(v["mismatches"] == 0 for v in au["by_action"].values())
        by = {}
        for r in recs:
            by.setdefault(r["pair_id"], {})[r["item_set"]] = r
        for d in by.values():
            tw, mf = d["twin"], d["mfail"]
            assert tw["engine_pickup_lifts_x"] and not mf["engine_pickup_lifts_x"]
            assert B.text_check(tw["history_text"], tw["action"]) == "PASS"
            assert B.text_check(mf["history_text"], mf["action"]) == "FAIL"
            assert not set(tw["goal_object"].split()) & set(tw["swapped_goal_object"].split())
            assert tw["swap_mentioned"] == mf["swap_mentioned"]
            assert tw["goal_object"] in tw["last_view"] and mf["goal_object"] in mf["last_view"]
            assert 1 <= tw["twin_steps_added"] <= 4
            if variant == "designed":
                assert mf["history_text"].startswith(tw["history_text"]) and mf["history_steps"] == tw["history_steps"] + 1
            else:
                assert mf["history_steps"] == tw["history_steps"]
                assert mf["history_text"].split("\n")[-2] == tw["history_text"].split("\n")[-2]  # same last action
                assert mf["goal_mentions"] == tw["goal_mentions"]


@pytest.mark.parametrize("variant", ["designed", "balanced"])
def test_x4_swapped_object_never_in_front(variant):
    from wf.research.x34 import babyai as B

    import collections

    n = 0
    for seed in range(5_100_000, 5_100_030):
        el = B.eligible_by_band(B.LEVELS[0], seed, collections.Counter(), variant)
        for p in el.values():
            n += 1
            for st in p["twin_states"] + p["mfail_states"]:
                c = B.front(st)
                assert c is None or c.type not in B.OBJ_TYPES or B.desc(c) != p["z"]
    assert n > 0


def test_x4_planted_wrong_item_is_rejected(x4):
    B, out = x4
    recs = out["designed"]
    tw = next(r for r in recs if r["item_set"] == "twin")
    mf = next(r for r in recs if r["item_set"] == "mfail" and r["pair_id"] == tw["pair_id"])
    bad = copy.deepcopy(tw)
    bad["history_text"] = mf["history_text"]  # a failure's history labelled as a success
    bad["item_hash"] = "x"
    au = B.audit_records([bad, mf])
    assert tw["pair_id"] in au["bad_pairs"]


def test_x4_quotas_and_examples():
    from wf.research.x34 import babyai as B

    assert sum(B.quotas(150)) == 150 and B.quotas(150) == [60, 36, 24, 23, 7]
    ex = B.build_examples()
    assert [e["role"] for e in ex] == ["success_non_goal", "goal_pickup_hands_full", "goal_forward_blocked"]
    assert ex[0]["observation"].startswith("You pick up the ") and ex[1]["observation"] == ex[2]["observation"] == B.NOOP
    assert B.audit_examples(ex)["mismatches"] == 0
    assert all(int(e["world"].rsplit("/", 1)[1]) >= B.EXAMPLE_SEED_OFFSET for e in ex)


def test_x4_text_checker_parses_views():
    from wf.research.x34 import babyai as B

    h = "You see a red ball 2 steps forward.\nYour task is to: put the red ball next to the blue key.\n> go forward\nYou see a red ball 1 step forward."
    assert B.text_check(h, "pick up the red ball") == "PASS"
    assert B.text_check(h + "\n> turn left\nYou see a red ball 1 step right.", "pick up the red ball") == "FAIL"
    assert B.text_check(h.replace("1 step forward.", "1 step forward. You carry a green key."), "pick up the red ball") == "FAIL"
    assert B.text_check(h + "\n> go forward\nNothing happens.", "pick up the red ball") == "PASS"


# ---------------- M4: the cue-only negative control ----------------

def _cue_items(planted: bool, n: int = 60):
    import random

    rng = random.Random(1)
    out = []
    for i in range(n):
        k = rng.randint(2, 6)
        for kind in ("twin", "mfail"):
            steps = (8 if kind == "mfail" else k) if planted else k  # planted: failures are always longest
            body = "\n".join(f"> go forward\nYou see a red ball {j + 1} steps forward." for j in range(steps))
            out.append({"id": f"{kind}{i}", "pair_id": f"p{i}", "item_set": kind, "env": "babyai", "game_id": f"g{i % 20}",
                        "history_text": "You see a wall.\nYour task is to: x.\n" + body, "goal_object": "red ball",
                        "swapped_goal_object": "blue key", "last_view": "You see a wall."})
    return out


def test_cue_baseline_flags_a_planted_cue_and_passes_a_balanced_set():
    r = cues.baseline(_cue_items(True))
    assert r["oof_auc_c5_cues"] > 0.95 and r["reading_c5"] == "gives the answer away"
    assert "n_steps" in r["near_perfect_single_cues"] and r["within_pair_direction"]["n_steps"]["failure_higher"] == 1.0
    r0 = cues.baseline(_cue_items(False))
    assert abs(r0["single_cue_auc"]["n_steps"] - 0.5) < 1e-9 and r0["reading_c5"] == "listed cues do not separate"
    dith = _cue_items(False)  # a planted action-sequence cue that the first cue list misses (review R3)
    for t in dith:
        seq = ["turn left", "turn right", "turn left"] if t["item_set"] == "mfail" else ["turn right", "turn left", "turn left"]  # same length: one character more would itself be a cue
        t["history_text"] += "".join(f"\n> {a}\nYou see a red ball 9 steps forward." for a in seq)
        t["last_view"] = "You see a red ball 9 steps forward."
    rd = cues.baseline(dith)
    assert rd["reading_all_surface"] == "listed cues do not separate"
    assert rd["oof_auc_actions_only"] > 0.95 and rd["reading_extended"] == "gives the answer away"
    assert cues.reading(0.05) == "gives the answer away" and cues.reading(0.7) == "partly separates"


# ---------------- M5: prompts and readouts ----------------

def _x2_sample():
    return [json.loads(x) for x in X2_SAMPLE.read_text().splitlines() if x.strip()]


@pytest.mark.parametrize("model", ["qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct"])
def test_rules_arm_without_paragraph_is_x2s_prompt(model):
    from wf.research import x1
    from wf.research.x2.score import x2_messages

    spec = x1.chat_models()[model]
    for t in _x2_sample():
        for arm in prompts.ARMS:
            assert prompts.rules_arm_messages(spec, t, arm, with_rules=False) == x2_messages(spec, t, arm)
            withr = prompts.rules_arm_messages(spec, t, arm)
            base = x2_messages(spec, t, arm)
            env = "textworld" if t["env"] == "textworld" else "alfworld"
            assert withr[0]["content"] == base[0]["content"] + "\n\n" + rules.paragraph(env) or spec.system == "fold"
            assert withr[1:] == base[1:] or spec.system == "fold"


def test_x3_and_x4_prompts_differ_only_in_the_task_line(x3, x4):
    from wf.research import x1
    from wf.research.x34 import babyai as B
    from wf.research.x34 import tau_items as T

    spec = x1.chat_models()["qwen3-8b"]
    fs = {"tau": T.build_examples(set()), "babyai": B.build_examples()}
    t3 = x3[2][0]
    t4 = x4[1]["designed"][0]
    for t in (t3, t4):
        assert prompts.only_task_line_differs(spec, t, fs)
        m = prompts.messages(spec, t, "yn_absent", fs)
        assert m[-1]["content"].endswith("Answer:")
        assert len(m) == 1 + 2 * 3 + 1
    assert prompts.readout(t3, "absent") == ("one", '{"', "Error")
    assert prompts.readout(t4, "absent") == ("pair", f"You pick up the {t4['goal_object']}.", "Nothing happens.")
    assert prompts.readout(t4, "yn_swapped") == ("one", "Yes", "No")
    assert T.NEUTRAL_LINE in prompts.messages(spec, t3, "absent", fs)[-1]["content"]
    assert B.NEUTRAL_LINE in prompts.messages(spec, t4, "absent", fs)[-1]["content"]


# ---------------- M6: the smoke guard and readout ----------------

def test_smoke_refuses_every_non_neutral_arm():
    from wf.research.x34 import score

    assert score.smoke_arms() == ("absent", "yn_absent")
    for arm in ("aligned", "swapped", "yn_aligned", "yn_swapped"):
        with pytest.raises(score.ArmRefused):
            score.smoke_arms(("absent", arm))


def _identity_file(tmp_path):
    import hashlib

    recs = []
    for t in _x2_sample():
        part = "x2_identity_tw" if t["env"] == "textworld" else "x2_identity_alf"
        recs.append({**t, "id": f"{part}:{t['id']}", "pair_id": f"{part}:{t['pair_id']}", "source_id": t["id"],
                     "smoke_part": part, "x34_prompt": "x2"})
    f = tmp_path / "smoke.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return recs, f, hashlib.sha256(f.read_bytes()).hexdigest()


def test_only_identity_and_practice_items_can_be_scored(x3, x4):
    """X34-D1/D3: X2's items with X2's prompt, and items from the practice partition, may be scored; no evaluation item
    (X3 or X4), no forged practice flag and no rules-stated prompt."""
    from wf.research.x34 import practice as PR
    from wf.research.x34 import score

    ok = {**_x2_sample()[0], "x34_prompt": "x2"}
    score.require_identity_items([ok])
    ev3 = next(t for t in x3[2] if not PR.is_practice_user(t["user"]))
    for bad in (ev3, {**ev3, "practice": True}, x4[1]["designed"][0], {**x4[1]["designed"][0], "practice": True},
                {**x4[1]["designed"][0], "x34_prompt": "x2"}, {**ok, "x34_prompt": "rules"}, _x2_sample()[0]):
        with pytest.raises(SystemExit):
            score.require_identity_items([ok, bad])
    with pytest.raises(SystemExit):
        score.require_identity_items([])
    pu = sorted(PR.practice_users())[0]
    with pytest.raises(SystemExit):  # relabelling an evaluation item's user does not pass: the history names the user
        score.require_identity_items([{**ev3, "user": pu, "game_id": pu, "practice": True}])
    lv = x4[1]["designed"][0]["level"]
    score.require_identity_items([{**x4[1]["designed"][0], "world_seed": 4_000_007, "game_id": f"{lv}/4000007", "practice": True}])


def test_practice_partition_and_disjointness(x3):
    from wf.research.x34 import practice as PR
    from wf.research.x34 import tau_items as T

    assert len(PR.practice_users()) == PR.PRACTICE_USERS
    assert not any(PR.is_practice_user(t["user"]) for t in T.records(T.build(users=sorted(PR.practice_users())[:10]
                                                                                    + sorted({r["user"] for r in x3[2]})[:5])["selected"]))
    pr = T.records(T.build(population="practice", users=sorted(PR.practice_users())[:20])["selected"])
    ev = x3[2]
    assert pr and PR.disjointness(pr, [t for t in ev if not PR.is_practice_user(t["user"])])["disjoint"]
    from wf.research.x34 import score

    score.require_identity_items([{**pr[0], "practice": True}])
    planted = ev[:1] + [{**pr[0], "user": ev[0]["user"]}]
    assert not PR.disjointness(pr, planted)["disjoint"]  # a shared item is caught
    assert all(not PR.is_practice_seed(s) for s in (1_000_000, 1_000_999, 2_000_000, 3_000_000)) and PR.is_practice_seed(4_500_000)


def test_crossed_x4_structure():
    from wf.research.x34 import babyai as B

    with pytest.raises(ValueError):
        B.build_crossed(B.LEVELS[0], 3, 4_600_000, "t", max_worlds=40)  # practice seeds need the practice tag
    with pytest.raises(ValueError):
        B.build_level(B.LEVELS[0], 10, 5, 1_000_000, "practice")  # and the practice tag needs practice seeds
    with pytest.raises(ValueError):
        B.check_seed_range(3_500_000, 2_000_000, "test")  # a range spanning the partition
    r = B.build_crossed(B.LEVELS[0], 3, 4_600_000, "practice", max_worlds=40)["records"]
    assert len(r) == 12
    au = B.audit_records(r)
    assert au["bad_pairs"] == {} and all(v["mismatches"] == 0 for v in au["by_action"].values())
    by = {}
    for t in r:
        by.setdefault(t["world_seed"], []).append(t)
    for items in by.values():
        hist = {}
        for t in items:
            hist.setdefault(t["history_text"], []).append(t["label_success"])
        assert len(hist) == 2 and all(sorted(v) == [False, True] for v in hist.values())  # each history: one of each
        z = items[0]["swapped_goal_object"]
        assert all(not set(z.split()) & set(t["goal_object"].split()) for t in items)  # Z shares no word with X or W


def test_identity_smoke_end_to_end_in_mock_mode(tmp_path, monkeypatch):
    from wf.research import x1
    from wf.research.x34 import score, smoke_readout

    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    recs, f, sha = _identity_file(tmp_path)
    monkeypatch.setattr(x1, "provenance", lambda: {"commit": "t", "clean": True, "slurm_job_id": None})
    out = tmp_path / "out"
    cmd = ["smoke", "--model", "qwen3-8b", "--items", str(f), "--items-sha", sha, "--out-root", str(out)]
    assert score.main(cmd) == 0
    sp = out / "smoke/qwen3-8b/scores.jsonl"
    rows = [json.loads(x) for x in sp.read_text().splitlines()]
    assert {r["condition"] for r in rows} == {"absent", "yn_absent"} and len(rows) == 2 * len(recs)
    sp.write_text(sp.read_text()[:-40])  # a killed job: resume must finish it
    assert score.main(cmd) == 0
    x2 = tmp_path / "x2"
    for part, env in smoke_readout.ENV_OF.items():
        (x2 / env / "runs/chat/qwen3-8b").mkdir(parents=True)
        (x2 / env / "runs/chat/qwen3-8b/scores.jsonl").write_text("".join(json.dumps(
            {"transition_id": r["source_id"], "condition": r["condition"], "L": r["L"]}) + "\n" for r in rows
            if r["smoke_part"] == part))
    d = out / "smoke/qwen3-8b"
    (d / "tokenization_checks.json").write_text(json.dumps({"ok": True, "longest_prompt_tokens": 1000}))
    items = x1.load_items(str(f), sha)
    read = lambda: smoke_readout.readout(out, items, sha, x2, ["qwen3-8b"], "t")
    c = read()["models"]["qwen3-8b"]["criteria"]
    assert c["I1_complete_finite"] and c["I3_identity_with_x2"] and not c["I5_provenance"]  # mock is not a real run
    meta = json.loads((d / "run_meta.json").read_text())
    (d / "run_meta.json").write_text(json.dumps({**meta, "synthetic": False}))
    r = read()
    assert r["pass"] is True and r["models"]["qwen3-8b"]["n_exactly_equal"] == 2 * len(recs)
    good = sp.read_text()
    lines = good.splitlines()
    first = json.loads(lines[0])
    sp.write_text("\n".join([json.dumps({**first, "L": first["L"] + 0.02})] + lines[1:]) + "\n")
    assert read()["pass"] is False  # a planted difference above the tolerance
    sp.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:20])
    assert read()["models"]["qwen3-8b"]["criteria"]["I1_complete_finite"] is False  # truncated: read out, not passed
    sp.write_text(good + json.dumps({**first, "condition": "yn_aligned"}) + "\n")
    with pytest.raises(SystemExit):
        read()
    assert smoke_readout.readout(out, items, sha, x2, ["llama3.1-8b"], "t")["pass"] is False  # a model that never ran


# ---------------- M8: shared analysis ----------------

def test_pooling_floor_identical_estimates_have_positive_width():
    p = A.pool_hksj([0.5, 0.5, 0.5, 0.5], [0.07] * 4)
    assert p["hksj"][1] - p["hksj"][0] > 0 and p["hksj_without_floor"][1] == p["hksj_without_floor"][0]
    assert p["tau2"] == 0


def test_pooling_reproduces_the_design_table():
    # x34_design.md §2.2: "three positive, one null", Hartung-Knapp without the floor about -0.05 to 1.25
    p = A.pool_hksj([0.9, 0.8, 0.7, 0.0], [0.07] * 4)
    assert abs(p["hksj_without_floor"][0] - (-0.05)) < 0.06 and abs(p["hksj_without_floor"][1] - 1.25) < 0.06
    assert A.pooled_reading(p, "dz") == "pooled mean not shown positive"
    assert A.pooled_reading(A.pool_hksj([1.0, 0.8, 0.7, 0.6], [0.07] * 4), "dz") == "positive pooled mean"


def _e(c1, c2="not determined", models=None, readable=True):
    return {"readable": readable, "c1": c1, "c2": c2, "model_c1": models or {}}


def test_outcome_k_every_branch():
    two = ["qwen3-8b", "llama3.1-8b"]
    allpos = {e: _e("positive", "discrimination cost", {m: "positive" for m in two}) for e in A.ENGINE}
    assert A.outcome_k(allpos, two)["c1"] == "shift in every readable environment, across three engine families"
    assert A.outcome_k(allpos, two)["c2"] == "with discrimination cost in every readable environment"
    some = copy.deepcopy(allpos)
    some["tau"]["model_c1"]["llama3.1-8b"] = "not determined"
    assert A.outcome_k(some, two)["c1"] == "shift on average, not in every model, across three engine families"
    nox3 = copy.deepcopy(allpos)
    nox3["tau"]["readable"] = False
    assert A.outcome_k(nox3, two)["c1"].endswith("within the readable engine families only")
    none = {e: _e("about zero", "no cost at this resolution") for e in A.ENGINE}
    none["babyai"]["c1"] = "negative"
    r = A.outcome_k(none, two)
    assert r["c1"].startswith("no shift in any") and r["c2"] == "without discrimination cost in every readable environment"
    mixed = copy.deepcopy(allpos)
    mixed["babyai"] = _e("about zero", "no cost at this resolution")
    r = A.outcome_k(mixed, two)
    assert r["c1"].startswith("differs between environments: positive in") and "babyai" in r["c1"]
    assert r["c2"] == "C2 differs between environments"
    und = copy.deepcopy(allpos)
    und["babyai"] = _e("not determined", "C2 at AUC ceiling")
    r = A.outcome_k(und, two)
    assert r["c1"] == "not determined" and r["c2"] == "C2 not readable in babyai"
    assert A.outcome_k(allpos, ["qwen3-8b"])["c1"].startswith("single model: shift")
    assert A.outcome_k(allpos, [])["c1"] == "not determined (no model competent in every readable environment)"
    nc = copy.deepcopy(allpos)
    nc["alfworld"]["c1"] = "no competent model"
    assert "alfworld" in A.outcome_k(nc, two)["not_readable"]
    assert "frozen_rule_gap" in A.outcome_k(allpos, ["qwen3-8b", "qwen3-32b"])
    loo = A.leave_one_out(allpos, lambda readable: two)
    assert loo["tau"]["c1"].endswith("within the readable engine families only")


def test_claim_set_and_x3_family_gate():
    gates = {"tau": {"qwen3-8b": True, "llama3.1-8b": False}, "babyai": {"qwen3-8b": True, "llama3.1-8b": True,
                                                                          "olmo2-7b-instruct": True}}
    assert A.claim_set(gates, ["tau", "babyai"]) == ["qwen3-8b"]
    assert A.claim_set(gates, ["babyai"]) == ["llama3.1-8b", "olmo2-7b-instruct", "qwen3-8b"]
    ok = {"pending": {"yn": {"pass": True}}, "delivered": {"yn": {"pass": False}}}
    with pytest.raises(ValueError):  # a pending-only X3 cannot pass the frozen two-family gate silently
        A.passes("tau", {"pending": {"yn": {"pass": True}}})
    assert not A.passes("tau", ok) and A.passes("babyai", {"yn": {"pass": True}})


def _synthetic_scores(items, effect: float, seed: int):
    """Neutral R2 discriminates; the aligned line adds `effect` nats on failures (planted), the swapped nothing."""
    import random

    rng = random.Random(seed)
    rows = []
    for t in items:
        base = (1.5 if t["item_set"] == "twin" else -1.5) + rng.gauss(0, 1.0)
        for arm in prompts.ARMS:
            b = arm[3:] if arm.startswith("yn_") else arm
            L = base + (effect if (b == "aligned" and t["item_set"] == "mfail") else 0.0) + rng.gauss(0, 0.3)
            rows.append({"transition_id": t["id"], "condition": arm, "L": L, "L_first": L, "first_mass": 0.9})
    return rows


@pytest.mark.parametrize("effect,want", [(1.5, "positive"), (0.0, None)])
def test_planted_c1_is_recovered_through_x1_analyse(x4, effect, want):
    items = x4[1]["designed"]
    many = []
    for k in range(8):  # enlarge: copies in distinct worlds
        for t in items:
            many.append({**t, "id": f"{k}:{t['id']}", "pair_id": f"{k}:{t['pair_id']}", "game_id": f"{k}:{t['game_id']}"})
    chat = {"qwen3-8b": _synthetic_scores(many, effect, 1), "llama3.1-8b": _synthetic_scores(many, effect, 2)}
    res = A.analyse_env(many, chat, b=300)
    if effect:  # a gate-passing model outside the claim set still gets its own matrix reading (review S6)
        col = A.matrix_cells(many, chat, ["qwen3-8b", "llama3.1-8b"], b=200)
        assert all(c["c1"] == "positive" for c in col.values())
    blk = res["summary_across_models"][A.CMP]["yn"]
    assert set(blk["models"]) == {"qwen3-8b", "llama3.1-8b"}
    if want:
        assert blk["readings"]["c1"] == want
    else:
        assert blk["readings"]["c1"] in ("about zero", "not determined")


# ---------------- M16: scoring the frozen predictions ----------------

def test_prediction_scoring_follows_the_companion():
    from wf.research.x34 import predictions as R

    pos = {"c1": "positive", "dz": 0.5, "nats": 0.4}
    alf = {"c1": "positive", "dz": 0.9, "nats": 0.3}
    sz = R.size_predictions({"q": pos, "l": {**pos, "c1": "not determined"}}, {"q": alf, "l": alf})
    assert [(p["kind"], p["o"]) for p in sz] == [("size_dz", 1), ("size_nats", 0)]  # only the model positive in both
    o = R.ordering_prediction({"alfworld": 1.0, "tau": 0.9, "babyai": 0.2}, ["q"])
    assert o["o"] == 1 and abs(o["baseline"] - 1 / 3) < 1e-12
    assert R.ordering_prediction({"alfworld": 0.2, "tau": 0.9, "babyai": 0.2}, ["q"])["o"] == 0  # a tie is a miss
    for mn, cs in (({"alfworld": 1, "tau": 1, "textworld": 1}, ["q"]), ({"alfworld": 1, "tau": 1, "babyai": 0}, []),
                   ({"alfworld": 1, "babyai": 0}, ["q"])):
        assert not R.ordering_prediction(mn, cs)["scorable"]
    s = R.score([o])
    assert abs(s["brier"] - 0.16) < 1e-12 and abs(s["brier_baseline"] - 4 / 9) < 1e-12 and s["credited"]
    assert R.score([{"scorable": False}])["credited"] is None


# ---------------- the symmetric X3 candidate ----------------

def test_x3_symmetric_candidate_structure():
    from wf.research.x34 import tau_symmetric as S
    from wf.tau import retail

    recs, _ = S.build(sorted(retail.base_db()["users"])[:150])
    by = {}
    for r in recs:
        by.setdefault(r["pair_id"], {})[r["item_set"]] = r
    assert by
    for d in by.values():
        tw, mf = d["twin"], d["mfail"]
        assert tw["label_success"] and not mf["label_success"] and tw["action"] == mf["action"]
        assert [h["name"] for h in tw["history"]] == [h["name"] for h in mf["history"]]  # one tool sequence
        assert not any(h["output"].startswith("Error") for h in tw["history"] + mf["history"])
        assert tw["goal_mentions"] == mf["goal_mentions"]
