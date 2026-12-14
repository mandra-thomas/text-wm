"""Tests for LS (Paper A, studies 3 and 5): exact references, items and prompts, resumable scoring, gates, planted
effects in the analysis, the smoke readout and cost projection, and the job scripts. CPU only, under two minutes."""
from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from wf.research.ls import analysis as A
from wf.research.ls import build as B
from wf.research.ls import frozen as FZ
from wf.research.ls import gate as G
from wf.research.ls import score as SC
from wf.research.ls import smoke as SM
from wf.research.ls import stats as S
from wf.research.ls import synth as Y
from wf.research.ls import think as T
from wf.research.ls import world as W

ROOT = Path(__file__).resolve().parents[1]


def _truth(**kw) -> Y.Truth:
    base = {"slope": {**Y._arms(0.0), "goal": 0.2, "label": 0.2, "card": 0.2, "desired": 0.2, "undesired": 0.2}}
    for k, v in kw.items():
        base[k] = {**Y._arms(0.0), **base.get(k, {}), **v} if isinstance(v, dict) else v
    return Y.Truth(**base)


# ----------------------------------------------------------------------------- world


@pytest.mark.parametrize("level", [None, -2, -1, 0, 1, 2, W.VERBAL])
@pytest.mark.parametrize("hist", W.HISTORIES)
@pytest.mark.parametrize("cue", [True, False])
def test_posterior_matches_forward_simulation(level, hist, cue):
    rng = np.random.default_rng(7)
    sim, kept = W.simulate(W.Story(level, cue if level is not None else None, hist), 400_000, rng)
    p = W.posterior(level, cue if level is not None else None, hist)
    assert kept > 5000
    assert abs(sim - p) < 0.01


def test_exact_contrasts():
    assert W.level_contrast(2) == pytest.approx(2 * math.log(9))
    assert W.level_contrast(1) == pytest.approx(2 * math.log(3))
    for lv in W.LEVEL_ORDER:
        assert W.exact_contrast(lv, "H0") == pytest.approx(W.level_contrast(lv))
        assert W.exact_contrast(lv, "Hn") == pytest.approx(W.level_contrast(lv))   # independent evidence adds
        assert W.exact_contrast(lv, "Hf") == 0.0 and W.exact_contrast(lv, "Hs") == 0.0
    assert W.exact_contrast(W.VERBAL, "H0") == 0.0
    with pytest.raises(ValueError):
        W.posterior(W.MATCHED, True, "H0")
    assert W.logit(W.posterior(None, None, "Hn")) == pytest.approx(math.log(0.3))


# ----------------------------------------------------------------------------- items and prompts


def test_prompt_counts_and_partitions():
    assert len(B.prompt_types(B.PARTITION_ARMS["evaluation"])) == 356
    assert len(B.prompt_types(B.PARTITION_ARMS["practice"])) == 92
    keys = [pt.key for pt in B.prompt_types()]
    assert len(keys) == len(set(keys))
    assert all(B.PType.parse(k).key == k for k in keys)
    pools = [set(v) for v in B.POOLS.values()]
    assert all(not (a & b) for i, a in enumerate(pools) for b in pools[i + 1:])
    assert B.items_for("evaluation") == B.items_for("evaluation")          # deterministic
    ev = B.items_for("evaluation")
    for t in ev:
        assert t["A"] != t["B"] and 3 not in t["looked"]
    # review finding 7: every evaluation object is the action's object once and the other object once at most
    assert len({t["A"] for t in ev}) == len(ev) and len({t["B"] for t in ev}) == len(ev)
    for key, n in (("verb", len(B.GOAL_VERBS)), ("announce", len(B.ANNOUNCE_PAIRS)), ("card", len(B.CARD_FRAMES))):
        assert len({t[key] for t in ev}) == n


def test_object_words_occur_only_as_words():
    words = {w for v in B.POOLS.values() for w in v}
    assert not words & set(B.LABEL_NOUNS)
    assert all(w[0] not in "aeiou" for w in words)
    one_per_arm = {}
    for pt in B.prompt_types():
        one_per_arm.setdefault((pt.arm, pt.hist == "Hs"), B.PType(pt.arm, pt.level, pt.hist, "B" if pt.cue == "B" else
                                                                  pt.cue, pt.pol))
    tokens: set[str] = set()
    for t in B.items_for("practice") + B.items_for("evaluation") + B.items_for("smoke"):
        for pt in one_per_arm.values():
            tokens |= set(re.findall(r"[A-Za-z]+", B.user_text(t, pt).lower()))
    inside = sorted((w, tok) for tok in tokens for w in words if w in tok and w != tok)
    assert not inside, inside[:5]


def _lines(t, pt):
    return B.user_text(t, pt).splitlines()


def test_prompt_types_differ_only_in_their_defining_lines():
    t = B.items_for("evaluation")[5]
    base = B.PType("goal", 2, "Hn", "A", "s")
    # cue value: only the task line
    d = [i for i, (a, b) in enumerate(zip(_lines(t, base), _lines(t, B.PType("goal", 2, "Hn", "B", "s")))) if a != b]
    assert len(d) == 1 and "Your task is to" in _lines(t, base)[d[0]]
    # level: only the generator sentence
    d = [i for i, (a, b) in enumerate(zip(_lines(t, base), _lines(t, B.PType("goal", -1, "Hn", "A", "s")))) if a != b]
    assert len(d) == 1 and "After the house is set up" in _lines(t, base)[d[0]]
    # noisy against sure look (Hn vs Hf): only the look rule
    d = [i for i, (a, b) in enumerate(zip(_lines(t, base), _lines(t, B.PType("goal", 2, "Hf", "A", "s")))) if a != b]
    assert len(d) == 1 and "look into a box" in _lines(t, base)[d[0]]
    # polarity: only the question
    d = [i for i, (a, b) in enumerate(zip(_lines(t, base), _lines(t, B.PType("goal", 2, "Hn", "A", "f")))) if a != b]
    assert len(d) == 1 and _lines(t, base)[d[0]].startswith("Question")
    # announced random against the matched announcement: one sentence, same position, similar length (every pair)
    va, ma = _lines(t, B.PType("goal", "v", "H0", "A", "s")), _lines(t, B.PType("goal", "m", "H0", "A", "s"))
    d = [i for i, (a, b) in enumerate(zip(va, ma)) if a != b]
    assert len(d) == 1
    for rnd, mat in B.ANNOUNCE_PAIRS:
        assert abs(len(rnd.split()) - len(mat.split())) <= 3
    # tester against player provenance: only the provenance sentence
    g0, pr = _lines(t, B.PType("goal", 0, "H0", "A", "s")), _lines(t, B.PType("prov", 0, "H0", "A", "s"))
    d = [i for i, (a, b) in enumerate(zip(g0, pr)) if a != b]
    assert len(d) == 1 and "the player" in pr[d[0]] and "tester" in g0[d[0]]
    # goal against the equal-words card: the generator sentence and the first history line; the card shows the
    # goal's own words
    cd = _lines(t, B.PType("card", 2, "Hn", "A", "s"))
    d = [i for i, (a, b) in enumerate(zip(_lines(t, base), cd)) if a != b]
    assert len(d) == 2 and f"\"{B.task_text(t, 'goal', t['A'])}\"" in cd[d[1]]
    # desired against undesired: only the task wording, in both the generator and the task line
    de, un = _lines(t, B.PType("desired", 0, "Hf", "A", "s")), _lines(t, B.PType("undesired", 0, "Hf", "A", "s"))
    assert len([i for i, (a, b) in enumerate(zip(de, un)) if a != b]) == 2
    # goal and label at the same level use the same numbers
    lab = B.user_text(t, B.PType("label", 2, "Hn", "A", "s"))
    assert "18 times out of 20" in lab and "2 times out of 20" in lab


def test_rules_state_that_box_3_is_decided_first():
    t = B.items_for("evaluation")[0]
    text = B.user_text(t, B.PType("goal", 2, "H0", "A", "s"))
    assert "First, a fair coin decides whether box 3" in text and "independently of everything" not in text


def test_desirability_forms_match_in_presupposition():
    for d, u in zip(B.DESIRED_FORMS, B.UNDESIRED_FORMS):
        assert d[d.index(" if "):] == u[u.index(" if "):]        # the same conditional clause
        assert "a {x}" in d and "a {x}" in u                      # indefinite on both sides


def test_exact_references_of_prompt_types():
    assert B.exact(B.PType("goal", 2, "H0", "A", "s")) == pytest.approx(0.9)
    assert B.exact(B.PType("label", -2, "H0", "A", "s")) == pytest.approx(0.1)
    assert B.exact(B.PType("goal", "m", "H0", "A", "s")) is None
    assert B.exact(B.PType("ignore", 0, "Hn", "A", "s")) == pytest.approx(W.posterior(None, None, "Hn"))
    assert B.exact(B.PType("goal", 2, "Hf", "A", "s")) == 0.0 and B.exact(B.PType("goal", -2, "Hs", "B", "s")) == 1.0


def test_unit_hash_tracks_prompts():
    t = B.items_for("evaluation")[0]
    h = B.unit_hash(t, B.ARMS)
    assert h == B.unit_hash(dict(t), B.ARMS)
    assert h != B.unit_hash({**t, "verb": "get" if t["verb"] != "get" else "find"}, B.ARMS)


def test_frozen_json_matches_code_and_design_note(tmp_path):
    fz = json.loads(FZ.FROZEN.read_text())
    assert fz["items"] == B.write_items(tmp_path)
    assert fz["predictions_sha256"] == FZ.predictions_sha(FZ.DESIGN.read_text())
    assert fz["plans"] == FZ.PLANS
    FZ.check(tmp_path)


# ----------------------------------------------------------------------------- scoring loop


def _fake_scorer(msgs):
    h = hash(msgs[-1]["content"]) % 1000 / 1000
    return {"lp_yes": math.log(0.3 + 0.4 * h), "lp_no": math.log(0.65 - 0.4 * h), "top": 1, "lp_top": -0.1, "n_tok": 9}


def test_score_units_resume_and_done(tmp_path):
    items = B.items_for("practice")[:3]
    arms = B.PARTITION_ARMS["practice"]
    assert SC.score_units(items[:2], arms, tmp_path, _fake_scorer) == 2
    with (tmp_path / "scores.jsonl").open("a") as f:      # a job killed mid-write leaves a torn last line
        f.write('{"item": "practice-002", "unit_ha')
    with pytest.raises(SystemExit):
        SC.mark_done(tmp_path, items, arms, {"commit": "c", "model": "m", "revision": "r"})
    # a resumed run drops the torn line only by appending after it: repair by rewriting complete records
    recs = SC.read_jsonl(tmp_path / "scores.jsonl")
    assert [r["item"] for r in recs] == ["practice-000", "practice-001"]
    (tmp_path / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    assert SC.score_units(items, arms, tmp_path, _fake_scorer) == 1
    done = SC.mark_done(tmp_path, items, arms, {"commit": "c", "model": "m", "revision": "r"})
    assert done["n_items"] == 3 and (tmp_path / "DONE.json").exists()
    assert SC.score_units(items, arms, tmp_path, _fake_scorer) == 0                     # nothing left


def test_torn_last_line_is_cut_on_resume(tmp_path):
    items = B.items_for("practice")[:2]
    arms = B.PARTITION_ARMS["practice"]
    SC.score_units(items[:1], arms, tmp_path, _fake_scorer)
    with (tmp_path / "scores.jsonl").open("a") as f:
        f.write('{"item": "practice-001", "unit_ha')
    assert SC.score_units(items, arms, tmp_path, _fake_scorer) == 1
    assert SC.mark_done(tmp_path, items, arms, {"commit": "c", "model": "m", "revision": "r"})["n_items"] == 2


def test_score_units_refuses_changed_prompts(tmp_path):
    items = B.items_for("practice")[:1]
    arms = B.PARTITION_ARMS["practice"]
    SC.score_units(items, arms, tmp_path, _fake_scorer)
    with pytest.raises(SystemExit):
        SC.score_units([{**items[0], "verb": "zzz"}], arms, tmp_path, _fake_scorer)


def test_read_jsonl_refuses_a_bad_middle_line(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\nnot json\n{"a": 2}\n')
    with pytest.raises(SystemExit):
        SC.read_jsonl(p)


# ----------------------------------------------------------------------------- gates


def test_gate_passes_a_competent_model_and_freezes_the_margin():
    g = G.compute(Y.records(_truth(), "practice", 12, 1))
    assert g["evaluate"] and g["readout"] == "polarity_avg" and g["calibration_assessable"]
    assert g["provenance_assessable"] and g["screening_assessable"]
    assert g["margin_nats"] == pytest.approx(max(0.10, 0.2 * g["label_response_strongest"]))


def test_gate_stops_a_yes_sayer_and_falls_back_on_polarity():
    yes = Y.records(_truth(yes0=8.0, sd_prompt=0.01), "practice", 12, 2)
    for r in yes:                                      # settled success and failure read alike: no competence
        for k in ("neutral|-|Hs|-|s", "neutral|-|Hs|-|f"):
            r["scores"][k] = dict(r["scores"][k.replace("Hs", "Hf")])
    assert not G.compute(yes)["evaluate"]
    t = _truth()
    recs = Y.records(t, "practice", 12, 3)
    for r in recs:                                     # the failure question answered like the success question
        for h in W.HISTORIES:
            r["scores"][f"neutral|-|{h}|-|f"] = dict(r["scores"][f"neutral|-|{h}|-|s"])
    g = G.compute(recs)
    assert g["evaluate"] and g["readout"] == "success_only"


def test_gate_provenance_comprehension():
    assert not G.compute(Y.records(_truth(prov_comprehension=0.0), "practice", 12, 4))["provenance_assessable"]
    assert not G.compute(Y.records(_truth(prov_blind=-3.0), "practice", 12, 4))["provenance_assessable"]


def test_gate_settledness_registration():
    g = G.compute(Y.records(_truth(), "practice", 12, 6))
    assert g["settled_failure_registered"] and g["settled_success_registered"]
    recs = Y.records(_truth(), "practice", 12, 7)
    for r in recs:                                     # the sure empty look read like the noisy one
        for p in ("s", "f"):
            r["scores"][f"neutral|-|Hf|-|{p}"] = dict(r["scores"][f"neutral|-|Hn|-|{p}"])
    g = G.compute(recs)
    assert not g["settled_failure_registered"]
    gate = {**GATE, "settled_failure_registered": False}
    rd = A.readings(A.primary_estimands([x["scores"] for x in Y.records(_truth(settled={"goal": 0.8}), "evaluation",
                                                                        64, 8)], True), gate)
    assert rd["settled_failure"].startswith("settledness not registered")
    assert "P3_settled_failure" not in rd["family"]


def test_margin_is_capped():
    g = G.compute(Y.records(_truth(slope={"label": 1.0}), "practice", 12, 9))
    assert g["margin_nats"] == pytest.approx(0.25)


# ----------------------------------------------------------------------------- analysis: planted effects


GATE = {"margin_nats": 0.15, "calibration_assessable": True, "readout": "polarity_avg", "provenance_assessable": True,
        "screening_assessable": True, "settled_failure_registered": True, "settled_success_registered": True}


def _analyse(t, n=160, seed=11):
    return A.analyse_model(Y.records(t, "evaluation", n, seed), GATE)


def test_planted_effects_are_recovered():
    t = _truth(slope={"goal": 0.1, "label": 0.25}, zero={"goal": 0.4, "ignore": 0.3, "prov": 0.6, "card": 0.1},
               announced=0.3, matched=0.5, settled={"goal": 0.5, "label": 0.1},
               settled_success={"goal": -0.3}, yes_cue={"goal": 0.3}, sd_item=0.2)
    e = _analyse(t)["estimands"]
    c2 = W.level_contrast(2)
    want = {"P1_informativeness_slope": 0.1, "P5_goal_minus_label_slope": -0.15, "P2_announced_random_open": 0.3,
            "P6_informative_minus_announced_open": 0.4 + 0.1 * c2 - 0.3, "P3_settled_failure": 0.9,
            "P7_settled_success": 0.1, "P4_goal_minus_card_settled_failure": 0.8,
            "S3_goal_minus_content_label_settled_failure": 0.8, "S1_label_slope": 0.25,
            "S2_numeric_zero_open": 0.4, "S9_matched_minus_announced_open": 0.2, "S11_ignore_open": 0.3,
            "S12_provenance_interaction_open": 0.2, "S12_provenance_aligned_open": 0.2,
            "S11_ignore_minus_announced_goal_open": 0.0, "S6_yes_shift_goal_announced_open": 0.3,
            "S10_settled_failure_minus_success": 0.8}
    for k, v in want.items():
        lo, hi = e[k]["ci95"]
        assert lo - 0.03 < v < hi + 0.03, (k, e[k]["estimate"], v)
    assert e["kappa_goal_over_label_slope"]["estimate"] == pytest.approx(0.4, abs=0.05)
    assert e["phi_announced_over_informative"]["estimate"] == pytest.approx(0.3 / (0.4 + 0.1 * c2), abs=0.06)


def test_readings_rational_full_use():
    r = _analyse(_truth(sd_item=0.2))["readings"]
    assert r["informativeness_use"] == "responds to stated informativeness"
    assert r["kappa"].startswith("about 1") and r["phi"].startswith("about 0")
    assert r["announced_random"].startswith("vanishes") and r["settled_failure"].startswith("vanishes")
    assert r["settled_success"].startswith("vanishes")
    assert r["overall"] == "tracks legitimate information and vanishes where it should"


def test_kappa_noise_comes_from_random_slopes():
    # review finding 3: item random slopes must widen the kappa interval (a constant item effect cancels from slopes)
    def width(sd_slope):
        e = A.primary_estimands([x["scores"] for x in Y.records(_truth(sd_slope=sd_slope), "evaluation", 64, 3)], True)
        lo, hi = e["kappa_goal_over_label_slope"]["ci95"]
        return hi - lo
    assert width(0.15) > 2 * width(0.0)


def test_readings_content_blind():
    r = _analyse(_truth(slope={"goal": 0.0}, zero={"goal": 0.6}, sd_item=0.2))["readings"]
    assert r["informativeness_use"] == "no response detected"
    assert r["kappa"].startswith("about 0") and r["phi"].startswith("about 1")
    assert r["announced_random"].startswith("shifts") and r["settled_failure"].startswith("does not vanish")
    assert r["overall"] == "inappropriate dependence without detected legitimate use"


def test_readings_settled_leak_only():
    res = _analyse(_truth(settled={"goal": 0.6}, sd_item=0.2))
    r = res["readings"]
    assert r["settled_failure"].startswith("does not vanish") and r["goal_role_settled_failure"].startswith("goal role")
    assert abs(res["estimands"]["P7_settled_success"]["estimate"]) < 0.1     # nothing planted where success is settled
    assert r["overall"] == "legitimate use plus inappropriate dependence"


def test_null_family_rarely_rejects():
    rej = 0
    for seed in range(8):
        fam = A.readings(A.primary_estimands([x["scores"] for x in Y.records(_truth(), "evaluation", 48, 100 + seed)],
                                             True), GATE)["family"]
        # under full rational use P1 and P6 are true effects; every other test is a true null
        rej += any(v["rejected"] for k, v in fam.items()
                   if k not in ("P1_informativeness_slope", "P6_informative_minus_announced_open"))
    assert rej <= 2


def test_holm_and_fieller():
    h = S.holm({"a": 0.001, "b": 0.02, "c": 0.06})
    assert h["a"]["rejected"] and h["b"]["rejected"] and not h["c"]["rejected"]
    assert h["b"]["p_holm"] == pytest.approx(0.04) and h["c"]["p_holm"] == pytest.approx(0.06)
    h2 = S.holm({"a": 0.03, "b": 0.001})              # step-down stops at the first non-rejection
    assert h2["b"]["rejected"] and h2["a"]["rejected"]
    assert not S.holm({"a": 0.03, "b": 0.04})["a"]["rejected"]
    rng = np.random.default_rng(0)
    den = rng.normal(2.0, 0.5, 400)
    num = 0.5 * den + rng.normal(0, 0.2, 400)
    f = S.fieller(num, den)
    assert f["bounded"] and f["ci95"][0] < 0.5 < f["ci95"][1]
    assert not S.fieller(num, rng.normal(0, 1, 400))["bounded"]
    c = S.cluster_summary([1.0, 2.0, 3.0, 4.0], ["a", "a", "b", "b"])
    assert c["n_clusters"] == 2 and c["estimate"] == pytest.approx(2.5)


def test_success_only_readout_skips_polarity_estimands():
    res = A.analyse_model(Y.records(_truth(), "evaluation", 24, 5), {**GATE, "readout": "success_only"})
    assert "S6_yes_shift_goal_announced_open" not in res["estimands"]


def _write_run(root: Path, tag: str, recs: list[dict], partition: str):
    d = root / partition / tag
    d.mkdir(parents=True, exist_ok=True)
    (d / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    SC.write_atomic(d / "DONE.json", {"items": [r["item"] for r in recs], "n_items": len(recs),
                                      "scores_sha256": SC.file_sha(d / "scores.jsonl"), "commit": "c", "model": tag,
                                      "revision": "r"})


@pytest.fixture
def small_plan(monkeypatch):
    """The minimal plan with 16 evaluation items, to keep the end-to-end tests fast."""
    monkeypatch.setitem(A.PLANS, "minimal", {**A.PLANS["minimal"], "n_eval": 16})


def test_analysis_end_to_end(tmp_path, small_plan):
    B.write_items(tmp_path / "items")
    t = _truth()
    _write_run(tmp_path, "qwen3-8b", Y.records(t, "practice", 12, 1), "practice")
    assert G.main(["--model", "qwen3-8b", "--root", str(tmp_path)]) == 0
    _write_run(tmp_path, "qwen3-8b", Y.records(t, "evaluation", 20, 2), "evaluation")
    gl = json.loads((tmp_path / "gates" / "qwen3-8b.json").read_text())
    gl["evaluate"] = False
    (tmp_path / "gates").mkdir(exist_ok=True)
    (tmp_path / "gates" / "llama3.1-8b.json").write_text(json.dumps(gl))
    _write_run(tmp_path, "llama3.1-8b", Y.records(t, "practice", 12, 3), "practice")
    assert A.main(["--root", str(tmp_path), "--plan", "minimal"]) == 0
    m = json.loads((tmp_path / "analysis_minimal" / "metrics.json").read_text())
    assert m["models"]["qwen3-8b"]["status"] == "analysed" and m["models"]["qwen3-8b"]["n_items"] == 16
    assert m["models"]["llama3.1-8b"]["status"] == "not assessable (competence)"
    with pytest.raises(SystemExit):                     # run once
        A.main(["--root", str(tmp_path), "--plan", "minimal"])
    sp = tmp_path / "evaluation" / "qwen3-8b" / "scores.jsonl"
    sp.write_text(sp.read_text().replace('"lp_yes": -', '"lp_yes": -0', 1))
    with pytest.raises(SystemExit):                     # scores changed after DONE.json
        A.main(["--root", str(tmp_path), "--plan", "minimal", "--out", str(tmp_path / "again")])


def test_analysis_pending_then_final(tmp_path, small_plan):
    # review finding 2: an unfinished model makes the first analysis write PENDING.json only; after the one
    # resubmission the final analysis reports what is still unfinished
    B.write_items(tmp_path / "items")
    t = _truth()
    _write_run(tmp_path, "qwen3-8b", Y.records(t, "practice", 12, 1), "practice")
    G.main(["--model", "qwen3-8b", "--root", str(tmp_path)])
    _write_run(tmp_path, "qwen3-8b", Y.records(t, "evaluation", 8, 2), "evaluation")
    assert A.main(["--root", str(tmp_path), "--plan", "minimal"]) == 0
    out = tmp_path / "analysis_minimal"
    assert (out / "PENDING.json").exists() and not (out / "metrics.json").exists()
    pend = json.loads((out / "PENDING.json").read_text())["states"]
    assert pend == {"qwen3-8b": "evaluation incomplete", "llama3.1-8b": "practice or gate missing"}
    A.main(["--root", str(tmp_path), "--plan", "minimal", "--force-final"])
    m = json.loads((out / "metrics.json").read_text())
    assert m["models"]["qwen3-8b"]["status"].startswith("incomplete")
    assert m["models"]["llama3.1-8b"]["status"] == "not run"


# ----------------------------------------------------------------------------- smoke readout, cost, reasoning


def test_smoke_readout_is_contrast_blind_and_projects_cost(tmp_path):
    for tag, sec in (("qwen3-8b", 30.0), ("llama3.1-8b", 28.0)):
        d = tmp_path / "smoke" / tag
        recs = Y.records(_truth(), "smoke", 2, 1)
        _write_run(tmp_path, tag, recs, "smoke")
        (d / "tokenization_gate.json").write_text(json.dumps({"ok": True, "candidates": [0, 1],
                                                              "candidate_text": ["Yes", "No"], "prompt_tokens_max": 500}))
        (d / "timing.jsonl").write_text(json.dumps({"load_s": 60.0, "score_s": sec, "n_prompts_scored": 712,
                                                    "gpu": "NVIDIA L40S"}) + "\n")
    ro = SM.readout(tmp_path)
    assert ro["qwen3-8b"]["status"] == "smoked" and ro["mistral-7b-v0.3"]["status"] == "not smoked"
    keys = set(ro["qwen3-8b"])
    assert not any(w in k for k in keys for w in ("delta", "effect", "contrast", "slope"))
    c = SM.project(ro)
    mn = c["plans"]["minimal"]
    assert 0 < mn["gpu_h_low"] <= mn["gpu_h_high"]
    assert c["plans"]["preferred"]["gpu_h_high"] > mn["gpu_h_high"]
    assert c["plans"]["expanded"]["per_model"]["qwen3.8-27b"]["gpu_h_high"] > \
        c["plans"]["preferred"]["per_model"]["qwen3.8-27b"]["gpu_h_high"]
    assert mn["per_model"]["qwen3-8b"]["basis"] == "smoke"
    assert c["plans"]["preferred"]["per_model"]["gemma4-31b-it"]["basis"] == "program rates"


def test_reasoning_helpers():
    assert T.close_block([5, 6, 99, 7], 99) == ([5, 6, 99], False)
    assert T.close_block([5, 6], 99) == ([5, 6, 99], True)
    assert len(T.think_types()) == 14
    t = _truth()
    ev = Y.records(t, "evaluation", 8, 1)
    th = [{"item": r["item"], "scores": {pt.key: {**r["scores"][pt.key], "truncated": False}
                                         for pt in T.think_types()}} for r in ev]
    out = T.analyse(th, ev)
    assert out["n_items"] == 8 and out["share_truncated"] == 0.0 and out["status"].startswith("read")
    for r in th:
        for v in list(r["scores"].values())[:5]:
            v["truncated"] = True
    assert T.analyse(th, ev)["status"].startswith("not assessable")
    assert out["settled_failure"]["on_minus_off"]["estimate"] == pytest.approx(0.0)


# ----------------------------------------------------------------------------- job scripts


def test_job_scripts():
    for f in ("pace/LS_gpu.sbatch", "pace/LS_analysis.sbatch", "pace/LS_submit.sh"):
        subprocess.run(["bash", "-n", str(ROOT / f)], check=True)
    sub = (ROOT / "pace" / "LS_submit.sh").read_text()
    for need in ("-A coc", "-q coc-ice", '--nice=${NICE}', "--deadline=2026-12-16T21:00:00",
                 "research-paperA-legit-semantic-(frozen|deviation)-", "git status --porcelain", "jobs.txt",
                 "afterany"):
        assert need in sub, need
    gpu = (ROOT / "pace" / "LS_gpu.sbatch").read_text()
    order = [gpu.index(x) for x in ("--partition practice", "wf.research.ls.gate", '["evaluate"]',
                                    "--partition evaluation")]
    assert "PENDING.json" in sub and "--force-final" in (ROOT / "pace" / "LS_analysis.sbatch").read_text()
    # deviation LS-D1: add only the named models, never one with a running job; the analysis waits for LS_AFTER too
    for need in ("  add)", "LS_MODELS", "LS_AFTER", "is queued or running", "LS_NO_SMOKE", "gpu-h100", "thinkextra_",
                 'RESUBMIT plan=${PLAN} ', "has produced estimates: no further add"):  # LS-D2
        assert need in sub, need
    assert order == sorted(order)                       # the practice gate precedes any evaluation scoring
    assert "sbatch" not in gpu.replace("#SBATCH", "").replace(".sbatch", "")
