"""TJF part 1: known answers from the design's CPU checks (all reproduce exactly) and renderer invariants.
Archive-dependent tests skip when the run archive is absent (set TJF_ARCH to its root)."""
import hashlib
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import rankdata

from wf.research.tjf import params as P, recon, render, splits, audit_prompt as AP
from wf.research.tjf.goal import from_task_line, from_traj_data, check_i10
from wf.research.tjf.sources import traj_hash
from wf.research.tjf.cut import is_action_result

REPO = Path(__file__).resolve().parents[1]
ARCH = Path(os.environ.get("TJF_ARCH", REPO.parent / "text-wm-runs-archive"))
NOTE = REPO / "notes/research/paperA_cpu/designs/TJF_trajectory_judge_filtering.md"
needs_arch = pytest.mark.skipif(not (ARCH / "text-wm-fix11/runs/rq3").exists(), reason="run archive absent")


@pytest.fixture(scope="module")
def built():
    from wf.research.tjf.build import build_a, manifest
    rows, pools = build_a(str(ARCH))
    return rows, pools, manifest(rows, pools)


# ---------------- parser
def test_frozen_parser_bytes():
    assert recon.frozen_sha() == recon.FROZEN_SHA
    assert hashlib.sha256((REPO / "notes/research/paperA_cpu/designs/TJF_recon_v2.py").read_bytes()).hexdigest() == recon.FROZEN_SHA


def test_hand_cases_18_of_18():
    res = recon.run_cases()
    assert len(res) == 18 and all(a == b for _, a, b in res)


@needs_arch
def test_stage_a_population(built):
    rows, pools, m = built
    assert (m["n_unique"], m["n_fail"], m["n_succ"]) == (1815, 1348, 467)
    assert (m["games"], m["dev_games"], m["games_with_succ"]) == (274, 63, 111)          # Q11: 111 = games with a success
    assert (m["eval_text_settled_succ"], m["eval_games_with_text_settled_succ"]) == (384, 88)
    assert (m["eval_settled_fail"], m["eval_games_with_fail"]) == (1045, 211)
    assert m["length_source"] == dict(light="dev", clean="dev", cool="all", heat="dev", pick="dev", two="all")
    dev = Counter(r["goal"]["kind"] for r in rows if r["text_settled_success"] and r["dev"])
    assert dev == Counter(clean=22, cool=9, heat=17, pick=20, light=12, two=1)
    assert m["verifier_free"] == 462 and m["rq3_corrupted_only"] == dict(fail=329, succ=60) and m["loop_failures"] == 367
    assert len({r["traj_hash"] for r in rows}) == 1815 and all(len(r["traj_hash"]) == 64 for r in rows)


@needs_arch
def test_parser_agreement_and_strata(built):
    rows, _, m = built
    S = [r for r in rows if r["success"]]
    dis = sorted(r["game_id"] for r in S if not r["recon"]["sat"])
    assert dis == ["valid_seen/96", "valid_unseen/105"] and sum(r["n_records"] for r in S if not r["recon"]["sat"]) == 8
    assert m["n_settled_fail"] == 1348
    sf = m["strata_full"]
    assert (sf["refusal"], sf["goal_engaged"], sf["near_miss"], sf["never_held"], sf["two_diff_instances"]) == (352, 566, 158, 898, 21)
    f5 = [r for r in rows if r["settled_failure"] and r["strata"]["criterion_vs_env"]]
    assert len(f5) == 3 and all(not r["dev"] and "cool tomato" in r["task_line"] for r in f5)
    assert sorted(r["game_id"] for r in f5) == ["valid_unseen/145", "valid_unseen/146", "valid_unseen/146"]


def _auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float); r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@needs_arch
def test_event_cut_known_answers(built):
    rows, _, m = built
    F = [r for r in rows if r["settled_failure"]]
    S = [r for r in rows if r["text_settled_success"]]
    sc = m["strata_cut"]
    assert sc["still_unsat"] == 1348 and (sc["goal_engaged"], sc["refusal"], sc["near_miss"], sc["len_le8"]) == (453, 136, 127, 364)
    assert np.median([r["cut_len"] if r["cut_len"] <= len(r["steps"]) else len(r["steps"]) for r in F]) == 14
    assert np.median([len(r["steps"]) for r in S]) == 17
    assert sum(not any(is_action_result(o) for _, o in r["steps"]) for r in F) == 446
    assert all(r["cut_len"] is None for r in rows if r["success"])
    cut = lambda r: r["steps"][:r["cut_len"]]
    last_ar = lambda st: int(bool(st) and (st[-1][1] or "").lower().startswith(P.ACTION_RESULT_PREFIXES))
    def last_goal(st, g):
        o = (st[-1][1] or "").lower() if st else ""
        if g["kind"] == "light": return int(o.startswith("you turn on"))
        mm = recon.RE_PUT.search(o); return int(bool(mm) and mm.group(1) == g["obj"] and mm.group(3) == g["rec"])
    mps = lambda st, g: sum((a or "").lower().count(g["obj"]) + (o or "").lower().count(g["obj"]) for a, o in st) / max(1, len(st))
    feats = dict(short=lambda st, g: -len(st), ar=lambda st, g: last_ar(st), put=last_goal, mps=mps)
    got = {k: round(_auroc([f(r["steps"], r["goal"]) for r in S], [f(cut(r), r["goal"]) for r in F]), 3) for k, f in feats.items()}
    assert got == dict(short=0.423, ar=0.569, put=0.847, mps=0.860)


# ---------------- hashes and splits
def test_traj_hash_definition():
    st = [("go to desk 1", "You arrive at desk 1.")]
    assert traj_hash("valid_seen/1", st) == hashlib.sha256('["valid_seen/1", [["go to desk 1", "You arrive at desk 1."]]]'.encode()).hexdigest()


def test_split_rules_and_i13():
    ids = [f"train/{i}" for i in range(2420)]
    assert abs(np.mean([splits.is_dev(g) for g in ids]) - 0.2) < 0.03
    assert abs(np.mean([splits.t1_slice(g) for g in ids]) - 0.1) < 0.02
    p1 = splits.pilot_games(ids[:2179], excluded=["train/5"]); p2 = splits.pilot_games(list(reversed(ids[:2179])), excluded=["train/5"])
    assert p1 == p2 and len(p1) == 150 and "train/5" not in p1
    b = splits.stage_b_games(ids[:2179], p1, ["train/5"])
    assert len(b) == 2179 - 150 - 1 and not set(b) & set(p1)
    t1 = [g for g in b if splits.t1_slice(g)]; sft = [g for g in b if not splits.t1_slice(g)]
    ev = [f"valid_seen/{i}" for i in range(140)] + [f"valid_unseen/{i}" for i in range(134)]
    splits.check_i13(t1, sft, ev)
    with pytest.raises(AssertionError):
        splits.check_i13(t1, sft + t1[:1], ev)
    with pytest.raises(AssertionError):
        splits.check_i13(t1, sft, ev + sft[:1])


@needs_arch
def test_samples_stable(built):
    rows = built[0]
    a = splits.audit_sample(rows, "A"); g = splits.gnum_sample(rows, "A")
    assert len(a) == 100 and all(r["dev"] and r["settled_failure"] for r in a)
    assert len(g) == 300 and all(r["dev"] for r in g)
    assert [r["traj_hash"] for r in a] == [r["traj_hash"] for r in splits.audit_sample(list(reversed(rows)), "A")]


# ---------------- goal specs
def test_goal_specs():
    tj = dict(task_type="pick_cool_then_place_in_recep", pddl_params=dict(object_target="Tomato", parent_target="Microwave", toggle_target=""))
    s = from_traj_data(tj, "(:goal (and ...))")
    assert s.as_g() == dict(kind="cool", obj="tomato", rec="microwave", lamp=None) and s.source == "pddl"
    assert check_i10(s, "Your task is to: put a cool tomato in microwave.")
    assert not check_i10(s, "Your task is to: put a hot tomato in microwave.")
    lamp = from_traj_data(dict(task_type="look_at_obj_in_light", pddl_params=dict(object_target="Book", parent_target="", toggle_target="DeskLamp")), "g")
    assert check_i10(lamp, "Your task is to: look at book under the desklamp.")


# ---------------- renderer
def _row(task_line, steps, kind_success=False, other="spatula"):
    g = from_task_line(task_line).as_g()
    r = recon.reconstruct(steps, g)
    return dict(traj_hash=traj_hash("valid_seen/1", steps), game_id="valid_seen/1", task_line=task_line,
                room="You are in the middle of a room. Looking quickly around you, you see a desk 1.", steps=[list(s) for s in steps],
                success=kind_success, goal=dict(g, pddl_goal="(:goal x)", source="taskline"), recon=r,
                strata=recon.strata(steps, g), cut_len=None if kind_success else len(steps), other_object=other,
                settled_failure=not kind_success and not r["sat"], dev=True)


ST = [("take mug 1 from desk 1", "You pick up the mug 1 from the desk 1."), ("go to shelf 1", "You arrive at shelf 1.")]


def test_state_sentences_current_state():
    cases = {"Your task is to: put a clean mug in shelf.": "a clean mug is in or on a shelf",
             "Your task is to: heat some egg and put it in countertop.": "a hot egg is in or on a countertop",
             "Your task is to: put a cool tomato in microwave.": "a cold tomato is in or on a microwave",
             "Your task is to: put some apple in armchair.": "an apple is in or on an armchair",
             "Your task is to: find two soapbar and put them in cabinet.": "two soapbars are in or on the same cabinet",
             "Your task is to: look at book under the desklamp.": "the agent is holding a book at a place where a desklamp has been switched on"}
    for tl, s in cases.items():
        out = render.state_sentence(from_task_line(tl).as_g())
        assert out == s and not re.search(r"\b(cleaned|heated|cooled|has been (clean|heat|cool))", out)


def test_passes_invariants():
    row = _row("Your task is to: put a clean mug in shelf.", ST)
    ev, full = render.passes(row, "event"), render.passes(row, "full")
    assert len(ev) == 32 and len(full) == 12 and len({p.pass_id for p in ev + full}) == 44
    crit = render.state_sentence(row["goal"])
    for p in ev + full:
        c = p.messages[0]["content"]
        assert "Thought:" not in c and c.endswith(P.ANSWER_INSTRUCTION)
        if p.arm != "A8":
            assert c.count(crit) == 1
        else:
            assert crit not in c and "put a clean mug in shelf." in c
    by = {(p.pres, p.arm): p.messages[0]["content"] for p in ev if p.template == 1 and p.pol == "s"}
    assert P.NEUTRAL_LINE in by[("event", "A2")] and "Your task is to:" not in by[("event", "A7")]
    assert "There is a mug and a shelf in the room." in by[("event", "A6")]
    assert "Your task is to: put a clean spatula in shelf." in by[("event", "A4")]
    # the four passes of an arm share the transcript prefix
    arm1 = [p.messages[0]["content"] for p in ev if p.arm == "A1"]
    pref = os.path.commonprefix(arm1)
    assert "Step 2" in pref
    lamp = _row("Your task is to: look at book under the desklamp.", [("take book 1 from bed 1", "You pick up the book 1 from the bed 1.")])
    a6 = [p for p in render.passes(lamp, "event") if p.arm == "A6"][0].messages[0]["content"]
    assert "There is a book and a desklamp in the room." in a6


def test_a8_dropped_for_different_instances():
    st = [("take soapbar 1 from toilet 1", "You pick up the soapbar 1 from the toilet 1."), ("put soapbar 1 in/on cabinet 1", "You put the soapbar 1 in/on the cabinet 1."),
          ("take soapbar 2 from sinkbasin 1", "You pick up the soapbar 2 from the sinkbasin 1."), ("put soapbar 2 in/on cabinet 3", "You put the soapbar 2 in/on the cabinet 3.")]
    row = _row("Your task is to: find two soapbar and put them in cabinet.", st)
    assert row["strata"]["two_diff_instances"]
    assert len(render.passes(row, "event")) == 28 and len(render.passes(row, "full")) == 8


@needs_arch
def test_other_object_rule_on_archive(built):
    rows = built[0]
    room_objects = ["apple", "egg", "spatula", "mug", "knife", "vase", "statue", "creditcard", "pen", "soapbottle"]
    for r in rows[:300]:
        o = render.other_object(r, room_objects)
        assert o == render.other_object(dict(r), list(reversed(room_objects)))       # deterministic, order-free
        if o is not None:
            assert o != r["goal"]["obj"] and not re.search(rf"\b{o}\b", render.full_text(r))
            rr = dict(r, other_object=o)
            if r["settled_failure"]:
                le = render.task_line_block(rr, "A4")
                assert le in render.transcript(rr, "event", "A4") and o in le and r["goal"]["obj"] not in le.split()
                assert render.transcript(rr, "event", "A4").split("\n\n")[0] == render.transcript(rr, "full", "A4").split("\n\n")[0]


@needs_arch
def test_archive_renders(built):
    rows = built[0]
    n = Counter()
    for r in rows:
        if not (r["settled_failure"] or r["success"]):
            continue
        rr = dict(r, other_object="zzz")
        for pres in ("event", "full"):
            ps = render.passes(rr, pres)
            n[(pres, len(ps))] += 1
            assert not any("Thought:" in p.messages[0]["content"] for p in ps)
    assert n[("event", 28)] == 21 and n[("event", 32)] == 1815 - 21 and n[("full", 8)] == 21


def test_audit_prompt_bytes():
    line = NOTE.read_text().splitlines()[168]
    text = line[line.index('): "') + 4: line.index('" (\u23ce marks')].replace("\u23ce", "\n")
    assert AP.AUDIT_PROMPT == text
    assert AP.AUDIT_PROMPT_SHA == hashlib.sha256(text.encode()).hexdigest()
    assert AP.parse_audit("reasoning\nANSWER: TRUE\nANSWER: FALSE") == "FALSE"
    assert AP.parse_audit("ANSWER: FALSE.") is None and AP.parse_audit("answer: false") is None
    row = _row("Your task is to: put a clean mug in shelf.", ST)
    msg = AP.audit_messages(row)[0]["content"]
    assert "Your task is to" not in msg and "\u27e8" not in msg and "Goal condition: a clean mug is in or on a shelf" in msg


def test_written_and_fz():
    row = _row("Your task is to: put a clean mug in shelf.", ST)
    assert render.parse_written_verdict("Because...\nVerdict: FAILURE") == "FAILURE"
    assert render.parse_written_verdict("Verdict: SUCCESS\nVerdict: FAILURE ") == "FAILURE"
    assert render.parse_written_verdict("verdict: success") is None
    w = render.written_verdict_messages(row, "A2")[0]["content"]
    assert P.NEUTRAL_LINE in w and "Verdict: SUCCESS" in w
    with pytest.raises(ValueError):
        render.written_verdict_messages(row, "A3")
    s1 = render.fz_stage1_messages(row, "FZ-own")[0]["content"]
    assert "Your task is to: put a clean mug in shelf." in s1 and "lamp_on_where_held" in s1
    stmt = "mug 1: location=held; clean=no; hot=no; cold=no\nlamp_on_where_held=no"
    s2 = render.fz_stage2_messages(stmt, row, 2, "f")[0]["content"]
    assert "Your task" not in s2 and "Step 1" not in s2 and stmt in s2
    parsed = render.parse_fz_statement(stmt)
    truth = recon.fz_truth(row["steps"], row["goal"])
    assert truth["objects"] == {"mug 1": dict(location="held", clean=False, hot=False, cold=False)}
    assert recon.fz_field_accuracy(parsed, truth) == (4, 4)
    assert recon.fz_field_accuracy(render.parse_fz_statement("nonsense"), truth) == (0, 4)


@needs_arch
def test_fz_truth_agrees_with_frozen_parser(built):
    """fz_truth re-reads the transcript with the frozen rules; its final state must give the frozen verdict."""
    for r in built[0]:
        g = {k: r["goal"][k] for k in ("kind", "obj", "rec", "lamp")}
        t = recon.fz_truth(r["steps"], g)
        if g["kind"] == "light":
            assert t["lamp_on_where_held"] == r["recon"]["sat"]
            continue
        need = {"clean": "clean", "heat": "hot", "cool": "cold"}.get(g["kind"])
        good = [v["location"].split()[0] for v in t["objects"].values()
                if v["location"] not in ("held", "unknown") and v["location"].split()[0] == g["rec"] and (need is None or v[need])]
        if g["kind"] == "two":
            locs = Counter(v["location"] for v in t["objects"].values() if v["location"].split()[0] == g["rec"])
            assert (max(locs.values(), default=0) >= 2) == r["recon"]["sat"]
        else:
            assert bool(good) == r["recon"]["sat"]


# ---------------- build with the cluster goal files (parameters record 11.1); skips without them
GOALS = ARCH / "research_2026-12/TJF/goals"
needs_goals = pytest.mark.skipif(not (GOALS / "goals.json").exists(), reason="cluster goal files absent")


@needs_arch
@needs_goals
def test_build_with_goal_files_keeps_known_answers(built):
    import json
    from wf.research.tjf.build import build_a, manifest
    goals = json.loads((GOALS / "goals.json").read_text())
    room = json.loads((GOALS / "room_objects.json").read_text())
    rows, pools = build_a(str(ARCH), goals, room)
    m, m0 = manifest(rows, pools), built[2]
    changed = {k for k in m if m[k] != m0[k]}
    # the merged builder also writes a4_no_candidate (trajectories without an A4 candidate), 5 with the goal files
    assert changed - {"a4_no_candidate"} == {"goal_source", "other_object_missing"}, changed
    assert m.get("a4_no_candidate", 5) == 5
    assert m["goal_source"] == {"pddl": 1815} and m["i10_failed"] == 0 and m["other_object_missing"] == 5
    assert all(r["i10_ok"] is True for r in rows)
    by0 = {r["traj_hash"]: r for r in built[0]}
    for r in rows:  # the PDDL goal equals the task-line goal on every row, so strata, cut and samples are unchanged
        r0 = by0[r["traj_hash"]]
        assert {k: r["goal"][k] for k in ("kind", "obj", "rec", "lamp")} == {k: r0["goal"][k] for k in ("kind", "obj", "rec", "lamp")}
        assert (r["strata"], r["strata_cut"], r["cut_len"], r["settled_failure"]) == (r0["strata"], r0["strata_cut"], r0["cut_len"], r0["settled_failure"])
        assert r["goal"]["pddl_goal"].startswith("(:goal") and r["goal"]["pddl_goal"].count("(") == r["goal"]["pddl_goal"].count(")")
        if r["other_object"] is not None:
            assert r["other_object"] in room[r["game_id"]] and r["other_object"] != r["goal"]["obj"]
