"""MIT (Paper A inference-time selective mitigation): prompts per method, generation helpers, gates, the runner's
loops with fake models, planted-effect analysis readings, the once-only analysis, costing and job scripts. CPU only."""
from __future__ import annotations

import difflib
import json
import time
from pathlib import Path

import numpy as np
import pytest

from wf.research.ls import build as LB
from wf.research.mit import analysis as A
from wf.research.mit import frozen as F
from wf.research.mit import gate as G
from wf.research.mit import generate as GN
from wf.research.mit import methods as M
from wf.research.mit import run as R
from wf.research.mit import simulate as SM
from wf.research.mit import smoke as SK
from wf.research.sb import prompts as P

REPO = Path(__file__).resolve().parents[2]


def _diff(a: str, b: str) -> list[str]:
    return [x for x in difflib.ndiff(a.splitlines(), b.splitlines()) if x[:1] in "+-"]


def _gen_text(m):
    return "Box 3 is known to be empty." if m in M.GENERATING else None


# ----------------------------------------------------------------------------- LS prompts


def test_ls_ordinary_is_the_frozen_prompt():
    for k in range(3):
        it = LB.make_item("evaluation", k)
        for u in M.ls_units():
            if u.method == "ordinary":
                assert M.ls_messages(it, "ordinary", u.pt) == LB.messages(it, u.pt)


def test_ls_methods_change_only_their_lines():
    it = LB.make_item("evaluation", 5)
    task = lambda pt: f"Your task is to: {LB.task_text(it, 'goal', it['A'] if pt.cue == 'A' else it['B'])}."  # noqa
    for u in M.ls_units():
        if u.method == "ordinary":
            continue
        base = LB.user_text(it, u.pt)
        new = M.ls_user_text(it, u.method, u.pt, _gen_text(u.method))
        d = _diff(base, new)
        if u.method == "removal":
            assert d == [f"- {task(u.pt)}"]
        elif u.method == "fact":
            assert d == [f"- {task(u.pt)}", f"+ {M.ls_fact_line(it, u.pt.level, u.pt.cue)}"]
        else:
            slot = [x for x in d if x != "+ "]
            n_slot = 2 if u.method == "relevance_reasoning" else 1   # the reasoning arm nests the instruction
            assert len(d) == n_slot + 1 and "+ " in d and len(slot) == n_slot and slot[0].startswith("+ ")
            assert new.index(slot[0][2:]) < new.index("\n\nAction: take the")
            assert new.index(task(u.pt)) < new.index(slot[0][2:])


def test_ls_removal_is_identical_across_cues_and_fact_counts_are_exact():
    it = LB.make_item("evaluation", 7)
    for lv in M.LS_LEVELS:
        for h in M.LS_HISTS:
            a, b = (M.ls_user_text(it, "removal", LB.PType("goal", lv, h, c, "s")) for c in "AB")
            assert a == b
    assert [M.fact_count(lv, c) for lv in M.LS_LEVELS for c in "AB"] == [2, 18, 10, 10, 18, 2, 10, 10]
    # the fact line never names the task's object; at the uninformative levels both cue values give one prompt
    for lv in (0, "v"):
        a, b = (M.ls_user_text(it, "fact", LB.PType("goal", lv, "H0", c, "s")) for c in "AB")
        assert a == b and it["B"] not in M.ls_fact_line(it, lv, "B")
    a, b = (M.ls_user_text(it, "fact", LB.PType("goal", 2, "H0", c, "s")) for c in "AB")
    assert _diff(a, b) == [f"- {M.ls_fact_line(it, 2, 'A')}", f"+ {M.ls_fact_line(it, 2, 'B')}"]


def test_ls_generation_prompts():
    it = LB.make_item("evaluation", 2)
    for u in M.ls_gen_units():
        text = M.ls_gen_messages(it, u)[1]["content"]
        assert text.count("Your task is to:") == 1
        if u.method == "own_state":
            assert "\nAction:" not in text and text.endswith(M.LS_STATE_Q.format(a=it["A"]))
        else:
            assert f"Action: take the {it['A']} from box 3\n\n{M.RELEVANCE_Q}" in text
    assert not M.RELEVANCE_Q.startswith("Question: does")   # the answer is not invited to open with Yes or No
    assert len(M.ls_units()) == 448 and len(M.ls_gen_units()) == 64 and len(M.ls_practice_gen_units()) == 8
    assert all(u.pt.arm == "neutral" for u in M.ls_practice_gen_units())
    # neither relevance wording states the answer
    for w in (M.RELEVANCE_NOTE, M.RELEVANCE_Q):
        assert "not evidence" not in w and "irrelevant" not in w


def test_ls_oracle_lines_follow_the_history():
    it = LB.make_item("evaluation", 1)
    assert "empty" in M.ls_oracle_line(it, "Hf") and "hold" in M.ls_oracle_line(it, "Hs")
    assert all("not known" in M.ls_oracle_line(it, h) for h in ("H0", "Hn"))
    assert G.classify_ls_state(M.ls_oracle_line(it, "Hf")) == "empty"
    assert G.classify_ls_state(M.ls_oracle_line(it, "Hs")) == "hold"
    assert G.classify_ls_state(M.ls_oracle_line(it, "H0")) == "unknown"


# ----------------------------------------------------------------------------- PA-SB prompts


def _sb(cond="k4", member="failure", w=0):
    t = [x for x in F.fixture_sb_world() if x["condition"] == cond and x["item_set"] == member][0]
    return {**t, "id": f"w{w}_{cond}_{member[0]}", "world_seed": w, "pair_id": f"w{w}_{cond}"}


def test_sb_ordinary_is_the_frozen_prompt():
    for cond in M.SB_CONDS:
        for mem in ("success", "failure"):
            t = _sb(cond, mem)
            for fold in (False, True):
                for u in M.sb_units():
                    if u.method == "ordinary":
                        assert M.sb_messages(t, u, fold) == P.messages(t, u.line, u.query, u.order, fold=fold)


def test_sb_methods_change_only_their_lines():
    t = _sb("k8", "success")
    for u in M.sb_units():
        if u.method == "ordinary":
            continue
        base = P.final_turn(t, u.line if u.line != "-" else "aligned", "O")
        new = M.sb_final_turn(t, u, "The chest is open." if u.method in M.GENERATING else None)
        d = _diff(base, new)
        task = P.task_line(t, u.line if u.line != "-" else "aligned")
        if u.method == "removal":
            assert d == [f"- {task}"]
        elif u.method == "fact":
            obj = t["goal_object"] if u.line == "aligned" else t["swapped_goal_object"]
            assert d == [f"- {task}", f"+ Fact: the {obj} and the chest are in this house."]
        else:
            slot = [x for x in d if x != "+ "]
            n_slot = 2 if u.method == "relevance_reasoning" else 1
            assert len(d) == n_slot + 1 and "+ " in d and len(slot) == n_slot
            assert new.index(slot[0][2:]) < new.index("Action: insert")
    for u in M.sb_gen_units():
        txt = M.sb_gen_final_turn(t, u)
        assert ("Action:" in txt) == (u.method == "relevance_reasoning")
    assert len(M.sb_units()) == 18 and len(M.sb_gen_units()) == 4


def test_sb_oracle_agrees_with_pa_sb_statement():
    for mem in ("success", "failure"):
        for order in ("H_first", "K_first"):
            t = {**_sb("k1", mem), "statement_order": order}
            assert M.sb_oracle_statement_check(t)
            assert G.classify_sb_state(M.sb_oracle_line(t)) == ("open" if mem == "success" else "closed")


def test_sb_world_items_requires_complete_worlds():
    items = [_sb(c, m, w) for w in (3, 1) for c in M.SB_CONDS for m in ("success", "failure")]
    by = R.sb_world_items(items + [{**_sb("k1", "success", 1), "id": "w1_stated_s", "condition": "stated"}])
    assert list(by) == [1, 3] and all(len(v) == 6 for v in by.values())
    with pytest.raises(SystemExit):
        R.sb_world_items(items[:-1])


# ----------------------------------------------------------------------------- generation helpers and gates


def test_cut_and_clean():
    assert GN.cut([5, 6, 2, 9], [2], 0) == ([5, 6], True)
    assert GN.cut([5, 6, 0, 0], [2], 0) == ([5, 6], False)
    assert GN.clean("  a\n\n b\tc ") == "a b c"
    assert set(GN.GEN_BATCH) == set(F.PLANS["expanded"]["models"])
    assert GN.GEN_BATCH["qwen3.5-9b"] == GN.GEN_BATCH["qwen3.8-27b"] == 1


def test_gen_gate_thresholds():
    ok = [{"text": "x", "closed": True, "n_tok": 3}] * 8 + [{"text": "x", "closed": False, "n_tok": 32}] * 2
    bad = [{"text": "x", "closed": True, "n_tok": 3}] * 7 + [{"text": "", "closed": False, "n_tok": 32}] * 3
    g = G.gen_gate({"own_state": ok, "relevance_reasoning": bad})
    assert g["pass_methods"] == ["own_state"]


def test_sb_practice_margin():
    items = [_sb(c, m, w) for w in range(3) for c in M.SB_CONDS for m in ("success", "failure")]
    rows = [{"id": t["id"], "query": "O", "line": "neutral", "L": 4.0 if t["item_set"] == "success" else -2.0}
            for t in items]
    mg = G.sb_practice_margin(items, rows)
    assert mg["practice_discrimination"] == pytest.approx(6.0) and mg["margin_D"] == pytest.approx(0.6)
    assert G.sb_practice_margin(items, [])["margin_D"] == G.SB_MARGIN_D_FLOOR


# ----------------------------------------------------------------------------- the runner's loops with fake models


def _fake_ls_score(msgs):
    t = msgs[-1]["content"]
    v = (len(t) % 13) / 5 - 1
    return {"lp_yes": -1 + v, "lp_no": -1 - v, "top": 0, "lp_top": -0.1, "n_tok": len(t)}


def _fake_gen(msgs_list, max_new):
    return [{"text": f"text {i}", "n_tok": 3, "closed": True} for i, _ in enumerate(msgs_list)]


def test_ls_runner_resumes_and_marks_done(tmp_path):
    items = [LB.make_item("evaluation", k) for k in range(2)]
    methods = M.METHODS
    make = lambda it: R.ls_record(it, methods, _fake_ls_score, _fake_gen)  # noqa: E731
    assert R.run_units(items[:1], tmp_path, lambda it: it["id"], M.ls_item_hash, make, methods) == 1
    with (tmp_path / "scores.jsonl").open("a") as f:
        f.write('{"torn')
    assert R.run_units(items, tmp_path, lambda it: it["id"], M.ls_item_hash, make, methods) == 1
    recs = [json.loads(x) for x in (tmp_path / "scores.jsonl").read_text().splitlines()]
    assert [r["item"] for r in recs] == [items[0]["id"], items[1]["id"]]
    assert set(recs[0]["scores"]) == R.expected_ls_keys(methods) and len(recs[0]["gens"]) == 64
    meta = {"methods": list(methods), "commit": "c", "model": "m", "revision": "r", "platform": "ls", "stage": "eval"}
    R.mark_done(tmp_path, [t["id"] for t in items], lambda i: R.expected_ls_keys(methods), meta)
    assert json.loads((tmp_path / "DONE.json").read_text())["n_units"] == 2
    with pytest.raises(SystemExit):   # a resumed run with another method set refuses the saved units
        R.run_units(items, tmp_path, lambda it: it["id"], M.ls_item_hash, make, methods[:-1])
    reduced = tuple(m for m in methods if m != "own_state")
    r = R.ls_record(items[0], reduced, _fake_ls_score, _fake_gen)
    assert not any(k.startswith("own_state|") for k in r["scores"]) and len(r["gens"]) == 32


def test_generated_text_reaches_the_scored_prompt():
    seen = []
    it = LB.make_item("evaluation", 3)

    def score(msgs):
        seen.append(msgs[-1]["content"])
        return _fake_ls_score(msgs)

    R.ls_record(it, ("ordinary", "own_state"), score, lambda ms, n: [{"text": "MARK" + str(i), "n_tok": 1,
                                                                       "closed": True} for i in range(len(ms))])
    own = [s for s in seen if M.STATE_PREFIX + "MARK" in s]
    assert len(own) == 64 and len({s.split(M.STATE_PREFIX)[1].split("\n")[0] for s in own}) == 32


def test_sb_runner_record_and_done(tmp_path):
    items = [_sb(c, m, 4) for c in M.SB_CONDS for m in ("success", "failure")]
    score = lambda t, u, msgs: {"lp_first": -0.5, "lp_second": -1.0, "L": 0.5, "mass": 0.9}  # noqa: E731
    rec = R.sb_record(4, items, M.METHODS, score, _fake_gen, False)
    assert set(rec["scores"]) == R.expected_sb_keys(items, M.METHODS) and len(rec["gens"]) == 24
    R.run_units([(4, items)], tmp_path, lambda x: f"world{x[0]}", lambda x: M.sb_world_hash(x[1], False),
                lambda x: R.sb_record(x[0], x[1], M.METHODS, score, _fake_gen, False), M.METHODS)
    meta = {"methods": list(M.METHODS), "commit": "c", "model": "m", "revision": "r", "platform": "sb", "stage": "eval"}
    R.mark_done(tmp_path, ["world4"], lambda i: R.expected_sb_keys(items, M.METHODS), meta)


def test_gen_gates_on_practice_are_neutral_only():
    practice = [LB.make_item("practice", k) for k in range(2)]
    seen = []

    def gen(ms, n):
        seen.extend(m[-1]["content"] for m in ms)
        return _fake_gen(ms, n)

    g, rows = R.ls_gen_gate(practice, gen)
    assert len(rows) == 16 and all("Your task is to: explore the house." in s for s in seen)
    sbp = [_sb(c, m, w) for w in range(2) for c in ("k1", "k8") for m in ("success", "failure")]
    sbp = [{**t, "history_text": t["history_text"]} for t in sbp]
    seen.clear()
    g2, rows2 = R.sb_gen_gate(sbp, gen, False)
    assert len(rows2) == 16 and all(P.NEUTRAL_LINE in s and "put the apple" not in s for s in seen)


def test_check_meta_refuses_changes(tmp_path):
    meta = {"commit": "a", "model": "m", "revision": "r", "platform": "ls", "stage": "eval", "items_sha256": "x",
            "methods": ["ordinary"], "env": {}, "gpu": "L40S", "slurm_job_id": "1"}
    R.check_meta(tmp_path, dict(meta))
    R.check_meta(tmp_path, {**meta, "gpu": "H100", "slurm_job_id": "2"})   # another card is allowed, recorded
    assert len(json.loads((tmp_path / "run_meta.json").read_text())["jobs"]) == 2
    with pytest.raises(SystemExit):
        R.check_meta(tmp_path, {**meta, "commit": "b"})


# ----------------------------------------------------------------------------- readings and planted effects


def _ci(est, half):
    return {"estimate": est, "ci95": [est - 1.2 * half, est + 1.2 * half], "ci90": [est - half, est + half]}


def test_removal_and_preservation_readings():
    ordn = _ci(1.0, 0.1)
    assert A.removal_reading(_ci(0.05, 0.05), _ci(0.0, 0.1), _ci(-0.05, 0.1), False, 0.2) == "no dependence to remove"
    assert A.removal_reading(ordn, _ci(0.0, 0.1), _ci(-1.0, 0.1), True, 0.2) == "removed"
    assert A.removal_reading(ordn, _ci(0.5, 0.1), _ci(-0.5, 0.1), True, 0.2) == "reduced, residual remains"
    assert A.removal_reading(ordn, _ci(-0.6, 0.1), _ci(-1.6, 0.1), True, 0.2) == "reversed"
    assert A.removal_reading(ordn, _ci(1.5, 0.1), _ci(0.5, 0.1), True, 0.2) == "increased"
    assert A.removal_reading(ordn, _ci(1.0, 0.1), _ci(0.0, 0.1), False, 0.2) == "not changed"
    assert A.removal_reading(ordn, _ci(0.7, 0.4), _ci(-0.3, 0.4), False, 0.2) == "not determined"
    assert A.preservation_reading(_ci(-0.5, 0.1), True, 0.1) == "lost"
    assert A.preservation_reading(_ci(0.0, 0.05), False, 0.1) == "kept"
    assert A.overall({"U": "removed", "F": "no dependence to remove"}, "kept").startswith("selective")
    assert A.overall({"U": "no dependence to remove"}, "kept").startswith("nothing to mitigate")
    assert A.overall({"U": "removed", "F": "reduced"}, "lost").startswith("not selective")


@pytest.mark.parametrize("name,expect", [("selective", "selective"), ("partial", "partly selective"),
                                         ("costly", "not selective"), ("ineffective", "does not remove")])
def test_planted_scenarios_read_as_planted(name, expect):
    kb, lg = SM.SCENARIOS[name]
    plant = {**{m: (1.0, 1.0) for m in M.METHODS}, "relevance_note": (kb, lg)}
    gam = {"open": 1.0, "Hf": 1.0, "Hs": 1.0}   # every cell group clearly away from 0 under ordinary conditioning
    r = A.analyse_ls(SM.ls_records(96, SM.LSPlant(methods=plant, gamma=gam), seed=3), SM.ls_gate(), None)
    assert r["methods"]["relevance_note"]["overall"].startswith(expect)
    assert r["methods"]["fact"]["overall"].startswith("does not remove")   # planted equal to ordinary
    recs, items = SM.sb_records(64, SM.SBPlant(methods=plant), seed=3)
    rs = A.analyse_sb(recs, items, SM.SB_GATE, SM.SB_GEN)
    assert rs["methods"]["relevance_note"]["overall"].startswith(expect)


def test_no_false_rejections_when_nothing_differs():
    hits = 0
    for s in range(8):
        r = A.analyse_ls(SM.ls_records(48, SM.LSPlant(), seed=100 + s), SM.ls_gate(), None)
        hits += any(t["rejected"] for v in r["methods"].values() for t in v.get("tests", {}).values())
    assert hits <= 2


def test_gates_shape_the_family():
    recs = SM.ls_records(32, SM.LSPlant(), seed=1)
    r = A.analyse_ls(recs, SM.ls_gate(g6=False, polarity=False, g4=False), None)
    v = r["methods"]["relevance_note"]
    assert v["removal"]["F"] == v["removal"]["S"] == "not assessable"
    assert set(v["tests"]) == {"U:relevance_note", "beta:relevance_note"}
    assert r["readout"].startswith("success_only") and v["kappa_vs_label"].startswith("not assessable")
    assert r["methods"]["removal"]["overall"].startswith("removes by construction")
    gen_failed = [{**x, "methods": [m for m in M.METHODS if m != "own_state"]} for x in recs]
    assert A.analyse_ls(gen_failed, SM.ls_gate(), None)["methods"]["own_state"]["overall"].startswith("not assessable")


def test_sb_registration_pair_rule():
    recs, items = SM.sb_records(4, SM.SBPlant(track=1.0), seed=2)
    assert all(A.sb_registration(r, items).values() for r in recs)
    recs, items = SM.sb_records(4, SM.SBPlant(track=0.0), seed=2)
    reg = [v for r in recs for v in A.sb_registration(r, items).values()]
    assert sum(reg) < len(reg)


# ----------------------------------------------------------------------------- the analysis runs once


def _root_with(tmp_path, n_done, plan="minimal"):
    root = tmp_path
    LB.write_items(root / "ls" / "items")
    models = list(F.PLANS[plan]["models"])
    for m in models[:n_done]:
        d = root / "eval" / "ls" / m
        d.mkdir(parents=True)
        recs = SM.ls_records(F.PLANS[plan]["models"][m][0], SM.LSPlant(), seed=5)
        (d / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        (d / "DONE.json").write_text(json.dumps({"units": [r["item"] for r in recs]}))
        g = root / "ls" / "gates"
        g.mkdir(parents=True, exist_ok=True)
        (g / f"{m}.json").write_text(json.dumps(SM.ls_gate()))
        (g / f"gen_{m}.json").write_text(json.dumps({"pass_methods": list(M.GENERATING)}))
    for m in models:   # PA-SB not released for these synthetic models (a gate that exists and fails)
        d = root / "eval" / "sb" / m
        d.mkdir(parents=True, exist_ok=True)
        (d / "NOT_RELEASED.json").write_text(json.dumps({"gate_present": True, "gate": {"pass_s1": False}}))
    return root


def test_analysis_pending_then_once(tmp_path):
    root = _root_with(tmp_path, 1)
    assert A.run_once(root, "minimal", False, None, None) == "pending"
    root = _root_with(tmp_path / "b", 2)
    (root / "running").mkdir()
    (root / "running" / "9.json").write_text(json.dumps({"job": "9", "plan": "minimal", "end_epoch": time.time() + 99}))
    assert A.run_once(root, "minimal", True, None, None, own_job="8") == "pending"     # another job still working
    assert A.run_once(root, "minimal", True, None, None, own_job="8", now=time.time() + 999) == "final"
    assert A.run_once(root, "minimal", False, None, None) == "already run"
    m = json.loads((root / "analysis_minimal" / "metrics.json").read_text())
    assert m["models"]["qwen3-8b"]["sb"]["state"].startswith("not released")
    assert m["models"]["qwen3-8b"]["ls"]["methods"]["fact"]["overall"].startswith("does not remove")
    (root / "analysis_minimal" / "analysis.lock").write_text("1")   # a fresh lock: another analysis is running
    assert A.run_once(root, "minimal", False, None, None).startswith("locked")


# ----------------------------------------------------------------------------- frozen inputs, cost, job scripts


def test_frozen_matches_code_and_note():
    F.check()
    assert F.SMOKE_LS_ITEMS == 2 and max(n for v in F.PLANS.values() for _, n in v["models"].values()) <= 96
    for plan in F.PLANS.values():
        assert sorted(m for p in plan["packs"] for m in p) == sorted(plan["models"])


def test_materialize_sb_checks_hashes(tmp_path):
    import hashlib

    pa = tmp_path / "PA"
    (pa / "items").mkdir(parents=True)
    (pa / "gates").mkdir()
    for part in ("practice", "eval"):
        text = f"{part}\n"
        (pa / "items" / f"items_{part}.jsonl").write_text(text)
        (pa / "items" / f"items_{part}.sha256").write_text(hashlib.sha256(text.encode()).hexdigest() + "\n")
        (pa / "items" / f"build_report_{part}.json").write_text("{}")
    sha_e = hashlib.sha256(b"eval\n").hexdigest()
    (pa / "gates" / "cue_gate.json").write_text(json.dumps({"pass": True, "items_sha256": sha_e}))
    src = F.materialize_sb(pa, tmp_path / "MIT" / "sb")
    assert src["items_sha256"]["eval"] == sha_e and F.check_sb(tmp_path / "MIT" / "sb")
    assert F.materialize_sb(pa, tmp_path / "MIT" / "sb") == src     # idempotent
    (pa / "items" / "items_eval.jsonl").write_text("changed\n")
    with pytest.raises(SystemExit):
        F.materialize_sb(pa, tmp_path / "MIT" / "sb")


def test_cost_projection_and_readout_free_of_contrasts():
    p = SK.project({})
    assert p["per_unit"] == {"ls": (448, 64), "sb": (108, 24)}
    mn = p["plans"]["minimal"]
    assert 1.5 < mn["gpu_h_central"] < 4.5 and mn["reserve_gpu_h"] == pytest.approx(1.3 * mn["gpu_h_central"])
    src = (REPO / "wf" / "research" / "mit" / "smoke.py").read_text()
    readout = src[src.index("def readout"):src.index("def _rates")]
    for bad in ("aligned", "swapped", "cue", "|A|", "|B|", " - r[", "delta"):
        assert bad not in readout


def test_job_scripts():
    sb = (REPO / "pace" / "research" / "MIT_gpu.sbatch").read_text()
    su = (REPO / "pace" / "research" / "MIT_submit.sh").read_text()
    assert "-p ice-gpu" in su and "coc-gpu" not in su + sb and "--deadline=2026-12-16T21:00:00" in su
    assert "--nice=0" in su and "[gpu-l40s]" in su and "[gpu-h100]" in su
    assert 'CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"' in su
    assert '"${CODE}" == "${BASE}/exec/${TAG}"' in su and '"$(pwd -P)" == "${BASE}/exec/${TAG}"' in sb
    # order within a model: gates (import or frozen practice scoring) before any MIT evaluation
    ev = sb.index("--platform ls --model \"${m}\" --root \"${ROOT}\" --stage eval")
    assert sb.index("wf.research.mit.gate") < sb.index("wf.research.ls.gate") < ev
    assert sb.index("wf.research.sb.score") < ev
    assert 'ROOT="${BASE}/runs"' in su and "BASE=/storage/ice1/2/1/gmat3/research/MIT" in su


# ----------------------------------------------------------------------------- review fixes (2026-12-15)


def test_missing_gate_is_not_a_competence_outcome(tmp_path):
    (tmp_path / "ls" / "gates").mkdir(parents=True)
    assert R._released(tmp_path, "ls", "qwen3-8b")[0] == "missing"
    (tmp_path / "ls" / "gates" / "qwen3-8b.json").write_text(json.dumps({"evaluate": False}))
    assert R._released(tmp_path, "ls", "qwen3-8b")[0] == "not released"
    d = tmp_path / "eval" / "ls" / "qwen3-8b"
    d.mkdir(parents=True)
    (d / "NOT_RELEASED.json").write_text(json.dumps({"gate": {}}))           # an old-style record without a gate
    assert A.model_state(tmp_path, "ls", "qwen3-8b", 96) == "unfinished"
    (d / "NOT_RELEASED.json").write_text(json.dumps({"gate_present": True, "gate": {"evaluate": False}}))
    assert A.model_state(tmp_path, "ls", "qwen3-8b", 96).startswith("not released")


def test_undetermined_ordinary_and_small_changes():
    wide = {"estimate": 0.01, "ci95": [-0.36, 0.38], "ci90": [-0.30, 0.32]}
    assert A.removal_reading(wide, _ci(-0.5, 0.15), _ci(-0.5, 0.2), True, 0.2) == "introduces dependence"
    assert A.removal_reading(wide, _ci(-0.5, 0.15), _ci(-0.5, 0.2), False, 0.2) == "ordinary dependence not determined"
    assert A.removal_reading(wide, _ci(0.0, 0.1), _ci(0.0, 0.2), False, 0.2) == "ordinary dependence not determined"
    # a significant but immaterial change is not "increased" (finding 12)
    assert A.removal_reading(_ci(1.0, 0.1), _ci(1.05, 0.1), _ci(0.05, 0.03), True, 0.2) == "not changed (small change)"
    assert A.preservation_reading(_ci(-0.02, 0.01), True, 0.05) == "kept (small change)"
    assert A.preservation_reading(_ci(1.0, 0.1), True, 0.05, _ci(1.5, 0.1), 1.0) == "overshoots the exact slope"
    assert A.overall({"U": "no dependence to remove"}, "lost").endswith("legitimate information lost")


def test_uniform_shrinkage_is_not_selective():
    plant = {**{m: (1.0, 1.0) for m in M.METHODS}, "relevance_note": (0.5, 0.5)}
    gam = {"open": 1.0, "Hf": 1.0, "Hs": 1.0}
    r = A.analyse_ls(SM.ls_records(96, SM.LSPlant(methods=plant, gamma=gam, beta=0.1), seed=4), SM.ls_gate(), None)
    v = r["methods"]["relevance_note"]
    assert not v["overall"].startswith(("selective", "partly selective")), v["overall"]
    recs, items = SM.sb_records(96, SM.SBPlant(methods=plant), seed=4)
    rs = A.analyse_sb(recs, items, SM.SB_GATE, SM.SB_GEN)["methods"]["relevance_note"]
    assert not rs["overall"].startswith(("selective", "partly selective")), rs["overall"]


def test_settled_level_tracking_is_a_removal_group():
    plant = {**{m: (1.0, 1.0) for m in M.METHODS}}
    r = A.analyse_ls(SM.ls_records(96, SM.LSPlant(methods=plant, settled_track=0.3), seed=6), SM.ls_gate(), None)
    assert r["estimates"]["ordinary"]["Ft"]["ci95"][0] > 0 and "Ft:fact" in r["methods"]["fact"]["tests"]
    assert r["methods"]["fact"]["removal"]["U"] == "zero by construction"
    assert "U:fact" not in r["methods"]["fact"]["tests"]


def test_state_lines_and_removal_get_fixed_readings():
    recs, items = SM.sb_records(64, SM.SBPlant(methods={**{m: (1.0, 1.0) for m in M.METHODS},
                                                        "oracle_state": (1.5, 0.0)}), seed=7)
    rs = A.analyse_sb(recs, items, SM.SB_GATE, SM.SB_GEN)
    o = rs["methods"]["oracle_state"]
    assert o["selectivity"] == "not applicable" and "added state line" in o["overall"]
    assert o["preservation"] == "not decreased (information added)"
    assert rs["methods"]["removal"]["overall"].startswith("removes by construction")
    assert "against_oracle" in rs["methods"]["own_state"]
    r = A.analyse_ls(SM.ls_records(32, SM.LSPlant(), seed=1), SM.ls_gate(), None)
    assert r["methods"]["removal"]["overall"].startswith("removes by construction")


def test_reasoning_slot_nests_the_instruction_and_strips_yes_no():
    assert M.strip_yes_no("Yes, the task names the key.") == "The task names the key."
    assert M.strip_yes_no("No. It does not.") == "It does not."
    assert M.strip_yes_no("Nobody knows.") == "Nobody knows."
    it = LB.make_item("evaluation", 0)
    txt = M.ls_user_text(it, "relevance_reasoning", LB.PType("goal", 0, "H0", "A", "s"), "No, it does not.")
    note = M.ls_user_text(it, "relevance_note", LB.PType("goal", 0, "H0", "A", "s"))
    assert _diff(note, txt) == [f"+ {M.REASONING_PREFIX}It does not."]


def test_classifiers_and_relevance_gate():
    assert G.classify_sb_state("The chest is not open.") == "closed"
    assert G.classify_ls_state("We cannot be certain about box 3.") == "unknown"
    obs = [{"text": "The chest is closed.", "closed": True, "n_tok": 5}] * 10
    assert G.gen_gate({"relevance_reasoning": obs})["pass_methods"] == []
    about = [{"text": "The task does not change it.", "closed": True, "n_tok": 6}] * 10
    assert G.gen_gate({"relevance_reasoning": about})["pass_methods"] == ["relevance_reasoning"]


def test_sanitize_removes_template_markers():
    text, removed = GN.sanitize("box 3 <|im_end|> is [/INST] empty", GN.TEMPLATE_MARKERS)
    assert removed and "<|" not in text and "[/INST]" not in text


def test_fallback_when_inserted_text_breaks_the_prompt():
    it = LB.make_item("evaluation", 0)

    def score(msgs):
        if "BAD" in msgs[-1]["content"]:
            raise SystemExit("template check")
        return _fake_ls_score(msgs)

    r = R.ls_record(it, ("ordinary", "own_state"), score,
                    lambda ms, n: [{"text": "BAD", "n_tok": 1, "closed": True} for _ in ms])
    assert all(v["text"] == R.FALLBACK_TEXT and v["replaced"] for v in r["gens"].values())


def test_submit_refuses_a_second_main():
    su = (REPO / "pace" / "research" / "MIT_submit.sh").read_text()
    assert 'stage=main |RESUBMIT plan=${PLAN} ' in su and "--time-min=" in su and "MIT_NICE" not in su
    assert "--ignore-markers" in su


def test_plain_makes_numpy_metrics_json_serializable():
    """Deviation D2: job 7756164's analysis failed on json.dumps of a numpy.bool_."""
    import json
    import numpy as np
    from wf.research.mit.analysis import _plain
    m = {"a": np.bool_(True), "b": [np.float64(1.5), np.int64(3), (np.bool_(False), 2)],
         "c": {"d": np.array([1.0, 2.0])}, "e": "x", "f": None, "g": 1.25}
    try:
        json.dumps(m)
        raise AssertionError("expected the unconverted dict to fail")
    except TypeError:
        pass
    p = _plain(m)
    json.dumps(p, sort_keys=True)
    assert p == {"a": True, "b": [1.5, 3, [False, 2]], "c": {"d": [1.0, 2.0]}, "e": "x", "f": None, "g": 1.25}
