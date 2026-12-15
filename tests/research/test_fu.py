"""Tests of the follow-up studies (wf/research/fu): frozen code untouched, predictions hashed, prompts change only what
each new arm defines, gates are contrast-blind, and planted effects are read as planted. CPU only, no model."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from wf.research.fu import common as C
from wf.research.fu import lsmech as LM
from wf.research.fu import nreg as NR
from wf.research.fu import sbmech as SM

REPO = Path(__file__).resolve().parents[2]
B = 300  # bootstrap draws in tests (the studies use 2,000)


# ----------------------------------------------------------------------------- shared


def test_frozen_files_unchanged():
    r = C.check_frozen()
    assert r["ok"], r["differ"]
    assert r["n_files"] >= 30


def test_predictions_hashed():
    for s in C.STUDIES:
        assert C.predictions_ok(s)
        assert "before any score" in C.predictions_text(s)


def test_holm_and_readings():
    adj = C.holm({"a": 0.01, "b": 0.04, "c": None})
    assert adj["a"] == pytest.approx(0.03) and adj["b"] == pytest.approx(0.08) and adj["c"] == 1.0
    s = {"estimate": 0.01, "ci90": [-0.05, 0.06]}
    assert C.residual_reading(s, 0.5, 0.25, "present", "absent").startswith("absent")
    assert C.residual_reading(s, 0.01, 0.25, "present", "absent").startswith("present")
    assert C.residual_reading(s, 0.5, 0.25, "p", "a", (False, "x")) == "not assessable (x)"


# ----------------------------------------------------------------------------- FU-SBM


def test_sb_new_arms_change_only_their_line():
    from wf.research.sb import prompts as P

    t = SM.synthetic_items(1)[3]
    for ln in ("aligned", "swapped", "neutral"):
        for q, o in (("O", None), ("FC", "open_first"), ("INFP", None), ("FCA", "closed_first")):
            assert SM.messages(t, ln, q, o) == P.messages(t, ln, q, o)  # frozen units: PA-SB's own prompts
    base = SM.messages(t, "aligned", "O")
    of = SM.messages(t, "aligned", "OF")
    assert base[:-1] == of[:-1] and of[-1]["content"].endswith(SM.OF_Q)
    assert of[-1]["content"][: -len(SM.OF_Q)] == base[-1]["content"][: -len(P.OUTCOME_Q)]
    ca, cs = SM.messages(t, "card_aligned", "O"), SM.messages(t, "card_swapped", "O")
    diff = [(a, b) for a, b in zip(ca[-1]["content"].splitlines(), cs[-1]["content"].splitlines()) if a != b]
    assert len(diff) == 1 and "apple" in diff[0][0] and "pear" in diff[0][1]
    assert "Your task is to: explore the house. A note on the wall reads: \"put the apple in the box\"." in \
        ca[-1]["content"]
    assert len(SM.eval_units(t)) == 30
    infp = SM.messages(t, "aligned", "INFP")
    infw = SM.messages(t, "aligned", "INFWP")
    assert infp[:-1] == infw[:-1] and infw[-1]["content"].endswith(SM.infw_question("apple", "box", "pos"))
    assert infw[-1]["content"][: -len(SM.infw_question("apple", "box", "pos"))] == \
        infp[-1]["content"][: -len(P.inference_question("box", "pos"))]


def _sb_run(**kw):
    its = SM.synthetic_items(120)
    rng = np.random.default_rng(1)
    p = {"k1": 0.8, "k2": 0.6, "k4": 0.4, "k8": 0.3, "stated": 0.9}
    rows = SM.synthetic_rows(its, SM.eval_units, rng, p, **kw)
    gate = {"GP_polarity": {"pass": True}, "readout": "polarity_avg"}
    return SM.analyse_model(its, rows, gate, b=B)


def test_sb_planted_priming_and_goal_role():
    r = _sb_run(g_reg=2.0, g_unreg=2.0, card_share=1.0)
    assert r["readings"]["S2 semantic priming (equal-words card over goal)"] == "about 1"
    r = _sb_run(g_reg=2.0, g_unreg=2.0, card_share=0.0)
    assert r["readings"]["S2 semantic priming (equal-words card over goal)"] == "about 0"


def test_sb_planted_yes_shift_and_residual():
    r = _sb_run(g_reg=2.0, g_unreg=2.0, yes_share=1.0)
    assert r["readings"]["S1 generic success bias (yes-shift part of the goal effect)"].startswith("yes-shift part present")
    assert r["readings"]["S3 residual goal effect on registered failures"] == \
        "no goal effect on unregistered items to compare with"  # a pure yes-shift leaves no content effect
    r = _sb_run(g_reg=0.0, g_unreg=2.0)
    assert r["readings"]["S3 residual goal effect on registered failures"].startswith("vanishes")
    assert r["readings"]["S1 generic success bias (yes-shift part of the goal effect)"].startswith("no yes-shift")
    r = _sb_run(g_reg=2.0, g_unreg=2.0)
    assert r["readings"]["S3 residual goal effect on registered failures"] == "persists on registered failures"
    assert r["readings"]["S4 outcome effect beyond the object-naming inference (registered failures)"].startswith(
        "outcome moved beyond")
    r = _sb_run(g_reg=2.0, g_unreg=2.0, inf_goal_share=1.0)
    assert r["readings"]["S4 outcome effect beyond the object-naming inference (registered failures)"].startswith(
        "outcome follows")


def test_sb_content_prior_creates_no_registration():
    its = SM.synthetic_items(60)
    rows = SM.synthetic_rows(its, SM.eval_units, np.random.default_rng(2), {c: 0.0 for c in SM.CONDS}, 0.0, 2.0)
    r = SM.analyse_model(its, rows, {"GP_polarity": {"pass": True}, "readout": "polarity_avg"}, b=B)
    assert r["n_registered_failures"] <= 0.02 * 240  # the pair rule keeps a fixed "closed" prior out; noise passes rarely
    assert r["readings"]["S3 residual goal effect on registered failures"].startswith("not assessable")


def test_sb_practice_gate_uses_frozen_gate_and_polarity():
    from wf.research.sb import prompts as P

    its = SM.synthetic_items(12)
    rows = SM.synthetic_rows(its, SM.practice_units, np.random.default_rng(3), {c: 1.0 for c in SM.CONDS}, 0, 0)
    g = SM.practice_gate(its, rows)
    assert g["GP_polarity"]["pass"] and g["evaluate"]
    bad = rows + [{**rows[0], "line": "aligned", "unit": "O|aligned|-"}]
    g2 = SM.practice_gate(its, bad)
    assert not g2["evaluate"]  # PA-SB's gate refuses a non-neutral line on practice
    assert all(u[1] == "neutral" for t in its for u in SM.practice_units(t))
    assert set(map(SM.unit_key, P.units(its[0], "practice"))) <= set(map(SM.unit_key, SM.practice_units(its[0])))


# ----------------------------------------------------------------------------- FU-LSM


def test_ls_items_rebuild_matches_frozen(tmp_path):
    rec = LM.prepare(tmp_path)
    assert rec["matches_ls_frozen"]


def test_ls_belief_prompts_change_only_the_question():
    from wf.research.ls import build as B_

    it = B_.items_for("evaluation", 1)[0]
    pt = LM.ptype("goal0A", "Hf", "s")
    orig = B_.messages(it, pt)[-1]["content"]
    st = LM.belief_messages(it, "STATE", "goal0A", "Hf", "p")[-1]["content"]
    sa = LM.belief_messages(it, "STATEA", "goal0A", "Hf", "p")[-1]["content"]
    head = orig.rpartition("\n\nAction: take the ")[0]
    assert st.startswith(head) and "Action:" not in st[len(head):]
    assert sa.startswith(orig.rpartition("\n\nQuestion: ")[0]) and "Action: take the" in sa
    assert st.endswith("is there a {} in box 3? Answer Yes or No.\nAnswer:".format(it["A"]))
    n = len(LM.unit_prompts(it, "evaluation"))
    assert n == 122
    keys = [k for k, _ in LM.unit_prompts(it, "evaluation")]
    assert len(keys) == len(set(keys))


def _ls_run(**kw):
    from wf.research.ls import build as B_

    its = B_.items_for("evaluation")
    recs = LM.synthetic_recs(its, "evaluation", np.random.default_rng(4), **kw)
    gate = {"readout": "polarity_avg", "margin_nats": 0.25, "registration_readable": True}
    return LM.analyse_model(its, recs, gate, b=B)


def test_ls_planted_residual_and_belief():
    r = _ls_run(p_reg=0.6, g_reg=0.0, g_unreg=2.0, sd=0.5)  # "vanishes" needs low item noise at 128 items
    assert r["readings"]["L1 residual distortion after registration (goal effect on the outcome, settled failure)"] \
        .startswith("vanishes")
    r = _ls_run(p_reg=0.6, g_reg=2.0, g_unreg=2.0, belief_share=0.0)
    assert r["readings"]["L1 residual distortion after registration (goal effect on the outcome, settled failure)"] \
        == "persists on registered items"
    l2 = r["readings"]["L2 outcome moved beyond the model's own belief"]
    assert l2.startswith("outcome beyond belief") and l2.endswith("(positive)")
    r = _ls_run(p_reg=0.6, g_reg=2.0, g_unreg=2.0, belief_share=1.0)
    assert r["readings"]["L2 outcome moved beyond the model's own belief"].startswith("outcome follows belief")
    r = _ls_run(p_reg=0.6, g_reg=2.0, g_unreg=2.0, card_share=1.0)
    assert r["readings"]["L4 goal role beyond equal words"].startswith("no goal-role part")
    r = _ls_run(p_reg=0.1, g_reg=2.0, g_unreg=2.0)
    assert r["readings"]["L4 goal role beyond equal words"].startswith("not assessable")


def test_ls_practice_gate_reads_practice_only():
    from wf.research.ls import build as B_

    its = B_.items_for("practice")
    recs = LM.synthetic_recs(its, "practice", np.random.default_rng(5), p_reg=1.0, g_reg=0, g_unreg=0)
    keys = set(recs[0]["scores"])
    assert not any(k.startswith(("goal|", "card|")) or "|goal" in k or "|card" in k for k in keys)
    g = LM.practice_gate(recs)
    assert g["BG_state_belief"]["pass"] and g["RG_recall"]["pass"]


# ----------------------------------------------------------------------------- FU-NREG


@pytest.fixture(scope="module")
def nreg_items():
    return NR.load_items()


def test_nreg_items(nreg_items):
    from collections import Counter

    c = Counter((i["failure"], i["reason"], bool(i.get("partner"))) for i in nreg_items)
    assert c[(True, "contents", True)] == 742 and c[(True, "closed", False)] == 482 and c[(False, "contents", False)] == 100


def test_nreg_belief_prompt_is_blind(nreg_items):
    from wf.research.natcons.wm_models import open_world_model

    wm = open_world_model("olmo2-7b", mock=True)
    it = next(i for i in nreg_items if i.get("partner"))
    q = NR.belief_questions(it["reason"], it["obj"], it["rec"])["ynp"][0]
    msgs = NR.belief_messages(wm, it, q)
    assert msgs[-1]["content"].endswith(q)
    assert it["task_line"] not in msgs[-1]["content"]
    assert "Action: " not in msgs[-1]["content"].rpartition("History:\n")[2]


def test_nreg_gate_is_contrast_blind(nreg_items):
    rows = NR.synthetic_rows(nreg_items, NR.synthetic_scorer(0.5, 2.0, 2.0))
    rows2 = [{**r, "L": -r["L"] * 7} if r["unit"] in ("out|aware", "out|swapped") else r for r in rows]
    g1 = NR.gate(nreg_items, rows, {"ok": True})  # the full rows, aware and swapped included
    g2 = NR.gate(nreg_items, rows2, {"ok": True})
    assert g1 == g2 and g1["evaluate"] and g1["registration_readable"]


def test_nreg_clamped_scores_leave_the_analysis(nreg_items):
    rows = NR.synthetic_rows(nreg_items, NR.synthetic_scorer(0.5, 0.0, 2.0))
    victim = next(i for i in nreg_items if i.get("partner"))
    rows = [{**r, "L": -1000.0} if (r["iid"] == victim["iid"] and r["unit"] == "out|blind") else r for r in rows]
    assert victim["iid"] not in {x["iid"] for x in NR.records(nreg_items, rows)}
    g = NR.gate(nreg_items, rows, {"ok": True})
    assert g["G0"]["overflow_or_clamped_share"] > 0


def test_nreg_prompts_match_natcons_tag():
    for m in ("qwen3-8b", "olmo2-7b"):
        assert NR.prompt_check(m)["ok"]


def test_nreg_planted(nreg_items):
    g = {"evaluate": True, "registration_readable": True}
    r = NR.analyse_model(nreg_items, NR.synthetic_rows(nreg_items, NR.synthetic_scorer(0.5, 2.0, 2.0)), g, b=B)
    assert r["readings"]["N1 goal effect (aware minus blind) on registered failures"] == "persists on registered failures"
    r = NR.analyse_model(nreg_items, NR.synthetic_rows(nreg_items, NR.synthetic_scorer(0.5, 0.0, 2.0)), g, b=B)
    assert r["readings"]["N1 goal effect (aware minus blind) on registered failures"] == "vanishes on registered failures"
    assert r["readings"]["N2 smaller on registered failures"] == "smaller on registered failures"


# ----------------------------------------------------------------------------- jobs


def test_job_scripts():
    for f in ("pace/research/FU_submit.sh", "pace/research/FU_job.sbatch", "pace/research/FU_env.sh"):
        p = REPO / f
        assert p.exists()
        assert subprocess.run(["bash", "-n", str(p)]).returncode == 0
    sub = (REPO / "pace/research/FU_submit.sh").read_text()
    for need in ("-A coc", "-q coc-ice", "-p ice-gpu", "--nice=0", "--deadline=2026-12-16T21:00:00",
                 "exec/", '--constraint="$(constraint_of', '"[gpu-l40s]"', "jobs.txt", "points-at"):
        assert need in sub, need
    assert "ice-cpu" not in sub
