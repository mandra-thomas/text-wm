"""NANN: lines, units, contrast-blind gates, the pipeline on a planted model, and the readings on planted cases. CPU only."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from wf.agent_harm import wm as W
from wf.research.fu import nreg as N
from wf.research.qf import common as C
from wf.research.qf import nann as X

ITEMS = X.thin(N.load_items())
SWAP = [i for i in ITEMS if i.get("swap")]


def _power():
    p = Path(__file__).resolve().parents[2] / "scripts" / "research" / "qf_nann_power.py"
    s = importlib.util.spec_from_file_location("qf_nann_power", p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_sentences_and_prefixes_are_matched_in_length():
    for r, m in X.PAIRS:
        assert len(r.split()) == len(m.split())
    for f in ("title", "sign"):
        assert all(len(p.split()) == len(X.GOAL_PREFIX.split()) for p in X.PREFIX[f])


def test_only_the_line_changes_and_natcons_prompts_are_kept():
    for it in SWAP[::60]:
        wi = N.wm_item(it)
        for tag, ro in (("qwen3-8b", W.OBS), ("llama3.1-8b", W.YN), ("mistral-7b-v0.3", W.YN)):
            base = W.messages(tag, wi, W.AWARE, ro)
            assert X.build(tag, ro, it, ("goal", "aligned", "plain")) == base
            assert X.build(tag, ro, it, ("goal", "swapped", "plain")) == W.messages(tag, wi, W.SWAPPED, ro)
            assert X.build(tag, ro, it, ("blind", "-", "plain")) == W.messages(tag, wi, W.BLIND, ro)
            b = base[-1]["content"].split("\n")
            for u in X.CONTRAST:
                m = X.build(tag, ro, it, u)
                c = m[-1]["content"].split("\n")
                assert m[:-1] == base[:-1] and len(c) == len(b) and sum(x != y for x, y in zip(b, c)) <= 1
            for f in ("goal", "title", "sign"):
                n = {len(X.line_text(it, f, o).split()) for o in X.OBJECTS}
                assert n == {len(it["task_line"].split())}
            thing = X.line_text(it, "goal", "thing")
            assert "thing" in thing and wi["goal_object"] not in thing.split() and it["swap"] not in thing.split()


def test_understanding_checks_name_no_object_of_interest():
    it = SWAP[10]
    for u in X.CHECKS:
        q = X.build("llama3.1-8b", W.YN, it, u)[-1]["content"]
        line = next(x for x in q.split("\n") if "thing" in x)
        assert N.wm_item(it)["goal_object"] not in line and "Action:" not in q


def test_thinning_is_deterministic_and_capped():
    assert [i["iid"] for i in X.thin(N.load_items())] == [i["iid"] for i in ITEMS]
    n: dict = {}
    for i in ITEMS:
        k = (i["game"], i["action"], i["failure"])
        n[k] = n.get(k, 0) + 1
    assert max(n.values()) == X.PER_PAIR


def planted(bad_contrast=False):
    """Blind predictions follow the truth; the goal line naming the object lifts by 2; the title by 1."""
    def f(it, u):
        fr, o, x = u
        h = int(C.sha256_text(f"{it['iid']}|{u}")[:8], 16) / 2 ** 32 - .5
        if fr.startswith("cq_"):
            return (3 if x == "random" else -3) * (1 if fr == "cq_rand" else -1) + h
        if fr.startswith("fq_"):
            return (3 if fr.endswith("goal") else -3) * (1 if "_own_" in fr else -1) + h
        base = -4 if it["failure"] else 4
        if fr == "blind":
            return base + h
        lift = {"goal": 2, "title": 1, "sign": 2}.get(fr, 0) * (o == "aligned") * (0 if x == "random" else 1)
        v = base + lift + (100 if bad_contrast else 0)
        return (-v if x == "fail" else v) + h
    return f


def test_gates_do_not_read_contrast_units(tmp_path):
    some = SWAP[:40] + [i for i in ITEMS if not i["failure"]][:40]
    rows = [{"id": i["iid"], "unit": "|".join(u), "L": planted()(i, u), "L16": 0.0, "item_hash": i["item_hash"]}
            for i in some for ph in ("base", "contrast") for u in X.units(i, ph, True)]
    g = X.gate(some, rows, {"ok": True}, None)
    for r in rows:
        if not r["unit"].startswith(("blind", "cq_", "fq_")):
            r["L"] = -r["L"] * 7
    assert X.gate(some, rows, {"ok": True}, None) == g and g["evaluate"]
    assert g["GC_announcement_understood"]["pass"] and all(v["pass"] for v in g["GF_frame_understood"].values())
    for r in rows:
        if r["unit"].startswith("blind"):
            r["L"] = -r["L"]
    assert not X.gate(some, rows, {"ok": True}, None)["evaluate"]


def test_reproduction_gate(tmp_path):
    some = ITEMS[:50]
    rows = [{"id": i["iid"], "unit": "blind|-|plain", "L": 1.0, "L16": 1.0, "item_hash": i["item_hash"]} for i in some]
    ok = X.gate(some, rows, {"ok": True}, {i["iid"]: 1.0 for i in some})["GR_natcons_reproduction"]
    bad = X.gate(some, rows, {"ok": True}, {i["iid"]: 2.0 for i in some})["GR_natcons_reproduction"]
    none = X.gate(some, rows, {"ok": True}, {})["GR_natcons_reproduction"]
    assert ok["ok"] and not bad["ok"] and not none["ok"]  # no stored score to compare with is a failure, not a pass


def test_pipeline_and_analysis(tmp_path):
    for m in ("llama3.1-8b", "qwen3-8b"):
        assert X.run_score(tmp_path, m, stop=1.0, fake=planted(), items=ITEMS) == 3
        assert X.run_score(tmp_path, m, fake=planted(), items=ITEMS) == 0
    units = {r["unit"] for r in C.read_jsonl(tmp_path / "main" / "qwen3-8b" / "scores_contrast.jsonl")}
    assert not any(u.endswith("|fail") for u in units)  # no opposite question where the readout is not Yes/No
    units = {r["unit"] for r in C.read_jsonl(tmp_path / "main" / "llama3.1-8b" / "scores_contrast.jsonl")}
    assert sum(u.endswith("|fail") for u in units) == 6
    out = X.analyse(tmp_path, b=400, items=ITEMS)["models"]
    for m in ("llama3.1-8b", "qwen3-8b"):
        r = out[m]["readings"]
        assert out[m]["status"] == "analysed"
        assert r["announced random"] == "about 0"
        assert r["goal line"] == "a goal naming the action's object raises the prediction"
        assert "between 0 and 1" in r["goal or title"] and "about 1" in r["goal or sign"]
        assert abs(out[m]["primary"]["tests"]["goal_thing_minus_no_line"]["estimate"]) < .05  # planted: no effect
    assert out["olmo2-7b"]["status"] == "incomplete"
    assert "Neutral line of each frame minus no line" in (tmp_path / "analysis" / "report.md").read_text()


def test_reproduction_failure_is_an_engineering_stop(tmp_path):
    m = "olmo2-7b"
    d = tmp_path / "nc" / "runs" / "main" / m
    d.mkdir(parents=True)
    C.append_jsonl(d / f"scores_{m}_shard00.jsonl", [{"key": f"{m}|{i['sid']}|{i['action']}|blind", "L_raw": 50.0}
                                                     for i in ITEMS[:40]])
    assert X.run_score(tmp_path / "r", m, natcons=tmp_path / "nc", fake=planted(), items=ITEMS) == 5
    r = tmp_path / "r"
    assert not (r / "gates" / f"{m}.json").exists() and not (r / "main" / m / "DONE.json").exists()
    assert not (r / "main" / m / "scores_contrast.jsonl").exists()


def test_unusable_item_leaves_every_estimate():
    some = SWAP[:5]
    rows = [{"id": i["iid"], "unit": "|".join(u), "L": 1.0, "L16": 1.0, "item_hash": "x"}
            for i in some for ph in ("base", "contrast") for u in X.units(i, ph)]
    rows[3]["L"] = None
    T = X.table(some, rows)
    assert all(np.isnan(v[0]) and np.isfinite(v[1:]).all() for v in T.values())


# (planted case, reading, text it must contain). The four cases another analysis misread come first.
EXPECT = [
    ("penalty for a goal naming another object", "goal line", "mismatch penalty"),
    ("penalty for every goal not naming the action's object", "goal line", "no lift by naming it"),
    ("penalty for every goal not naming the action's object", "goal or title", "a penalty, not a lift"),
    ("penalty for another object in every frame", "title line", "naming another object lowers"),
    ("extra line lifts everything", "goal line", "not determined"),
    ("extra line lifts everything", "goal line, thing", "above no line"),
    ("extra line lifts everything", "title line, thing", "above no line"),
    ("naming the action's object, any framing", "goal or title", "not specific to the goal line"),
    ("naming any object, any framing", "title line", "naming any object"),
    ("push to Yes on every line", "goal line", "not determined"),
    ("push to Yes when a line names the action's object", "goal line", "push towards Yes is not excluded"),
    ("push to Yes when a line names the action's object", "title line", "push towards Yes is not excluded"),
    ("naming it as the goal only", "goal or title", "specific to the goal line (the cue's share is about 0)"),
    ("goal and posted instruction, not title", "goal or sign", "not specific to the goal line"),
    ("title half of goal", "goal or title", "between 0 and 1"),
    ("other object above no line and below neutral", "goal line, swapped", "below the matched neutral line, above no line"),
    ("goal only, announcement removes it", "announced random", "about 0"),
    ("goal only, announcement halves it", "announced random", "between 0 and 1"),
    ("naming it as the goal only", "announced random", "about 1"),
]


@pytest.mark.parametrize("case,key,text", EXPECT)
def test_planted_cases_are_read_correctly(case, key, text):
    P = _power()
    nz = {"mean": 1.0, "sd_between_games": .65, "sd_within_game": .92}
    hit = 0
    for s in range(5):
        T = P.simulate(SWAP, nz, P.CASES[case], np.random.default_rng([s, 7]))
        r = X.primary(T, np.array([i["failure"] for i in SWAP]), C.Boot([i["game"] for i in SWAP], 500, seed=s), True,
                      {"title": True, "sign": True})["readings"]
        hit += text in r[key]
    assert hit >= 4, (case, key, r[key])


def test_failed_understanding_gate_closes_its_question_only():
    P = _power()
    T = P.simulate(SWAP, {"mean": 1.0, "sd_between_games": .65, "sd_within_game": .92}, P.CASES["naming it as the goal only"],
                   np.random.default_rng(1))
    a = (T, np.array([i["failure"] for i in SWAP]), C.Boot([i["game"] for i in SWAP], 1000))  # eight Holm tests need p below 0.006
    r = X.primary(*a, False, {"title": True, "sign": False})["readings"]
    assert "gate GC" in r["announced random"] and "gate GF" in r["goal or sign"]
    assert "specific to the goal line" in r["goal or title"] and "raises" in r["goal line"]
