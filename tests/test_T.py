"""Study T: CPU tests (notes/research/T_stages_design.md, section 10): planted effects recovered and every reading
branch returned; gates (mass, degenerate, incomplete, competence); Holm; the decision index; the family's handling of
a failing checkpoint; the report; the cue controls on the real item files when they are present."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from wf.research.T import analysis as A
from wf.research.T import config as K

ARCHIVE = Path(__file__).resolve().parents[2] / "text-wm-runs-archive" / "research_2026-12" / "X2" / "items"


# ---------------------------------------------------------------- synthetic items and scores

def synth_items(env: str, n_games: int = 60, per_game: int = 2) -> list[dict]:
    out = []
    kinds = ("failure", "twin", "mfail") + (("dtwin",) if env == "textworld" else ())
    for g in range(n_games):
        for k in range(per_game):
            pid = f"{env[:2]}_{g}_{k}"
            for kind in kinds:
                out.append({"id": f"{kind}:{pid}", "pair_id": pid, "game_id": f"{env}/{g}", "item_set": kind,
                            "item_hash": "x", "history_pairs": [["go east", "-= Room =-"]], "history_text": "h",
                            "action": "take apple from table", "goal_object": "apple"})
    return out


def _lp(v: float, mass: float = 1.0) -> tuple[float, float]:
    sp = lambda x: math.log1p(math.exp(-abs(x))) + max(x, 0)
    return -sp(-v) + math.log(mass), -sp(v) + math.log(mass)


def synth_rows(items: list[dict], comp: float, dist: float, succ_shift: float = 0.0, seed: int = 0,
               mass: float = 1.0, env: str = "textworld", scale: float = 1.0, tail: float = 0.0,
               item_seed: int = 99) -> list[dict]:
    """Decision values: neutral success = comp + u_i, failure = -comp + u_i (u_i shared across checkpoints through
    item_seed); swapped = neutral + small noise; aligned failure = swapped + dist + noise; aligned success = swapped +
    succ_shift. `tail` adds to the success text's later tokens on failures under the aligned line (a wording effect on
    the full score only)."""
    ri = np.random.default_rng(item_seed)
    rc = np.random.default_rng(seed)
    j = 1 if env == "textworld" else 0
    rows = []
    for t in items:
        u = ri.normal(0, 1.0)
        is_s = t["item_set"] in ("twin", "dtwin")
        neu = (comp if is_s else -comp) + u
        sw = neu + rc.normal(0, 0.3)
        al = sw + (succ_shift if is_s else dist) + rc.normal(0, 0.5)
        sc = {}
        for cond, v in (("neutral", neu), ("swapped", sw), ("aligned", al)):
            o, f = _lp(v * scale, mass)
            ob = [-0.01] * j + [o, -0.5 + (tail if (cond == "aligned" and not is_s) else 0.0)]
            fb = [-0.01] * j + [f, -0.4]
            sc[cond] = {"obs": {"tok_lp": ob}, "fail": {"tok_lp": fb}}
        rows.append({"id": t["id"], "game_id": t["game_id"], "item_set": t["item_set"], "pair_id": t["pair_id"],
                     "div_index": j, "scores": sc})
    return rows


def run_synth(spec: dict, b: int = 300) -> dict:
    items = {env: synth_items(env) for env in K.ENVS}
    scores = {}
    for (fmt, unit), kw in spec.items():
        for env in K.ENVS:
            scores[(fmt, unit, env)] = (synth_rows(items[env], env=env, **kw), {"commit": "x"})
    A._VC.clear()
    return A._strip(A.run(Path("/nonexistent"), Path("/nonexistent"), b=b, items_override=items,
                          scores_override=scores))


def readings(m: dict, fam: str) -> dict:
    return {k: t["reading"] for k, t in m["families"][fam]["tests"].items()}


# ---------------------------------------------------------------- tests

def test_planted_effects_and_reading_branches():
    spec = {("tx", "olmo7b-base"): dict(comp=0.25, dist=0.3, seed=1),
            ("tx", "olmo7b-sft"): dict(comp=1.5, dist=0.3, seed=2),      # competence up, distortion the same
            ("tx", "olmo7b-dpo"): dict(comp=1.5, dist=1.5, seed=3),      # distortion up
            ("tx", "olmo7b-instruct"): dict(comp=1.5, dist=1.5, seed=3),  # identical to DPO
            ("tx", "llama-base"): dict(comp=1.5, dist=1.5, seed=4),
            ("tx", "tulu-sft"): dict(comp=1.5, dist=0.0, seed=5),         # distortion down
            ("tx", "tulu-dpo"): dict(comp=1.5, dist=0.0, seed=6, mass=0.05),  # fails the mass gate
            ("tx", "tulu-rl"): dict(comp=1.5, dist=0.0, seed=7)}
    m = run_synth(spec)
    r = readings(m, "primary:olmo7b")
    assert r["olmo7b-base -> olmo7b-sft | E1_competence"] == "higher"
    assert r["olmo7b-sft -> olmo7b-dpo | E2_distortion_shift"] == "higher"
    assert r["olmo7b-dpo -> olmo7b-instruct | E2_distortion_shift"] == "the same (within the margin)"
    assert r["olmo7b-dpo -> olmo7b-instruct | E1_competence"] == "the same (within the margin)"
    # base fails the competence gate (AUC on X2's population about 0.6), so its distortion tests are blocked
    assert m["gates"]["tx|olmo7b-base|textworld|decision"]["competence"] is False
    assert r["olmo7b-base -> olmo7b-sft | E2_distortion_shift"].startswith("not interpretable")
    t = readings(m, "primary:tulu")
    assert t["llama-base -> tulu-sft | E2_distortion_shift"] == "lower"
    assert t["tulu-sft -> tulu-dpo | E1_competence"].startswith("not interpretable")
    assert "mass" in t["tulu-sft -> tulu-dpo | E1_competence"]
    assert m["families"]["primary:olmo7b"]["n_tests"] == 9


def test_not_determined_and_scale_dependent():
    spec = {("tx", "olmo7b-base"): dict(comp=1.5, dist=0.5, seed=1),
            ("tx", "olmo7b-sft"): dict(comp=1.5, dist=0.58, seed=2),                 # small change: not determined
            ("tx", "olmo7b-dpo"): dict(comp=1.5, dist=0.58, seed=3, scale=0.2),     # nats shrink, d_z about the same
            ("tx", "olmo7b-instruct"): dict(comp=1.5, dist=3.0, seed=4, scale=0.02)}  # d_z up, nats down
    m = run_synth(spec)
    r = readings(m, "primary:olmo7b")
    assert r["olmo7b-base -> olmo7b-sft | E2_distortion_shift"] == "not determined"
    assert r["olmo7b-dpo -> olmo7b-instruct | E2_distortion_shift"].startswith("scale-dependent")


def test_full_score_wording_effect_not_in_decision_readout():
    spec = {("tx", "olmo7b-base"): dict(comp=1.5, dist=0.0, seed=1),
            ("tx", "olmo7b-sft"): dict(comp=1.5, dist=0.0, seed=2, tail=2.0)}
    m = run_synth(spec)
    dec = m["per_unit"]["tx|olmo7b-sft|textworld|cb|decision"]["c1_nats"]["est"]
    full = m["per_unit"]["tx|olmo7b-sft|textworld|cb|full"]["c1_nats"]["est"]
    after = m["per_unit"]["tx|olmo7b-sft|textworld|cb|after_decision"]["c1_nats"]["est"]
    assert abs(dec) < 0.2 and full > 1.5 and after == pytest.approx(2.0, abs=0.05)


def test_success_shift_control_and_D():
    spec = {("tx", "olmo7b-base"): dict(comp=1.5, dist=1.0, succ_shift=1.0, seed=1)}
    m = run_synth(spec)
    u = m["per_unit"]["tx|olmo7b-base|textworld|cb|decision"]
    assert abs(u["D"]["est"]) < 0.25 and u["c1_dz"]["est"] > 1.0 and u["succ_dz"]["est"] > 1.0


def test_gate_degenerate_and_incomplete():
    items = synth_items("textworld")
    rows = synth_rows(items, comp=3.0, dist=0.0)
    # shift every value up: all positive -> degenerate
    for r in rows:
        for c in r["scores"].values():
            c["obs"]["tok_lp"][1] += 0.0
            c["fail"]["tok_lp"][1] -= 20.0
    vals = A.tx_values(rows)
    prs = A.pairs_by_pop(items, "textworld")["pp"]
    g = A.gate("tx", "decision", vals, A.complete(rows, items, "tx"), prs)
    assert g["not_degenerate"] is False and g["competence"] is False
    g2 = A.gate("tx", "decision", vals, A.complete(rows[:-5], items, "tx"), prs)
    assert g2["complete"] is False and g2["validity"] is False


def test_holm_and_pvalues():
    h = A.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"] == pytest.approx(0.03) and h["c"] == pytest.approx(0.06) and h["b"] == pytest.approx(0.06)
    assert A.p_two_sided(np.array([1.0] * 100)) == 0.0
    assert A.p_tost(np.zeros(100), 0.1) == 0.0


def test_decision_index():
    from wf.research.T.score import decision_index

    seqs = []
    for c in ("aligned", "swapped", "neutral"):
        seqs += [{"cond": c, "kind": "obs", "ids": [1, 2, 3, 9, 10], "n_prompt": 2},
                 {"cond": c, "kind": "fail", "ids": [1, 2, 3, 7, 8], "n_prompt": 2}]
    assert decision_index(seqs) == 1
    seqs[1]["ids"] = [1, 2, 4, 7]
    with pytest.raises(SystemExit):
        decision_index(seqs)


def test_chat_values_and_yn_gate():
    items = synth_items("textworld")
    rows = []
    for t in items:
        s = 2.0 if t["item_set"] in ("twin", "dtwin") else -2.0
        for arm in ("aligned", "swapped", "absent"):
            rows.append({"transition_id": t["id"], "condition": arm, "L": s})
            rows.append({"transition_id": t["id"], "condition": "yn_" + arm, "L": s, "first_mass": 0.3})
    vals = A.chat_values(rows)
    prs = A.pairs_by_pop(items, "textworld")["pp"]
    g = A.gate("chat", "yn", vals, A.complete(rows, items, "chat"), prs)
    assert g["mass_ok"] is False and g["validity"] is False
    g = A.gate("chat", "full", vals, A.complete(rows, items, "chat"), prs)
    assert g["competence"] is True


def test_report_renders():
    spec = {("tx", c): dict(comp=1.5, dist=0.5, seed=i) for i, c in enumerate(K.LINEAGES["olmo7b"])}
    m = run_synth(spec, b=100)
    txt = A.report(m)
    assert "Primary family, lineage olmo7b" in txt and "not interpretable" in txt  # Tulu unscored


@pytest.mark.skipif(not (ARCHIVE / "items_x2_textworld.jsonl").exists(), reason="X2 item files not present")
def test_cue_controls_on_real_items():
    from wf.research import x1

    tw = x1.scored_items(x1.load_items(str(ARCHIVE / "items_x2_textworld.jsonl"), K.X2_TW_SHA))
    c = A.cue_controls([dict(t) for t in tw], "textworld")
    assert c["pp"]["cue_auc"]["last_observation_names_object"] == pytest.approx(1.0)
