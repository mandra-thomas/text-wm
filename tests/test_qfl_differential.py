"""QFL test 2 (design §8 item 2, §12): differential mock test against the frozen DS-CL runner.

With the same deterministic mock scorer, `run_episode_qfl` and the frozen `run_episode_all_conditions` give identical
episode records for all 13 DS-CL conditions and both shams on 60 episodes. With cross-scoring disabled the records are
identical field by field (query counts included); with cross-scoring on, everything but the query counts is identical
(cross-scores never change a decision). Plus: the correction logic of the frozen runner is byte-identical to DS-CL's tag
D3, and the 22 QFL arms run on both readouts with cross-scoring of the blind and true lines.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

from wf.research.ds.models import DSRModel
from wf.research.ds_pa.closed_loop_depdag import CONDITIONS, run_episode_all_conditions
from wf.research.qfl.loop import (
    QFL_ARMS,
    CacheMiss,
    PrefixCacheEnabled,
    ReplayModel,
    ScoreCache,
    dscl_arm,
    outcome_view,
    run_episode_qfl,
)
from wf.research.qfl.specs import SEED_DEV, qfl_specs

CONDS = list(CONDITIONS) + ["corr_sham_rand", "corr_sham_signflip"]
CAL = json.loads(Path("data/ds_pa/dscl_calib_v1.json").read_text())["models"]["qwen3.5-9b"]
TAU_SETS = {
    "calib": {ln: float(CAL[ln]["tau_fpr10"]) for ln in ("blind", "aware", "neutral", "swapped")},
    "zero": {"blind": 0.0, "aware": 0.0, "neutral": 0.0, "swapped": 0.0},
    "mixed": {"blind": -0.5, "aware": 0.9, "neutral": 0.2, "swapped": 1.2},
}
TRACE_FIELDS = ("t", "cands", "feas", "chosen_idx", "action", "ok", "fb")
QUERY_FIELDS = ("n_q_new", "n_q_cached")


def _wm(shift: float = 0.0) -> DSRModel:
    wm = DSRModel("qwen3.5-9b", mock=True, mock_goal_shift=shift)
    wm.use_prefix_cache = False
    return wm


def _nested(flat: dict[str, float]) -> dict:
    return {ro: {ln: {"tau_fpr10": v, "tau_fpr20": v - 0.5} for ln, v in flat.items()} for ro in ("yn", "out")}


@pytest.mark.parametrize("tau_name", sorted(TAU_SETS))
def test_identical_to_frozen_runner(tau_name):
    flat = TAU_SETS[tau_name]
    specs = qfl_specs(10, SEED_DEV, "dev")
    assert len(specs) == 60
    arms = [dscl_arm(c) for c in CONDS]
    n_changed_by_line = 0
    for sp in specs:
        ref = run_episode_all_conditions(sp, _wm(), flat, CONDS, log_trace=True)
        new = run_episode_qfl(sp, {"yn": _wm()}, _nested(flat), arms, cross_score=False)
        newx = run_episode_qfl(sp, {"yn": _wm()}, _nested(flat), arms, cross_score=True)
        assert [r["cond"] for r in ref] == [r["cond"] for r in new] == CONDS
        for r, n, x in zip(ref, new, newx):
            for k, v in r.items():
                if k == "trace":
                    for sr, sn, sx in zip(v, n["trace"], x["trace"]):
                        for f in TRACE_FIELDS:
                            assert sr[f] == sn[f] == sx[f], (sp.game_id, r["cond"], f)
                        assert sr["scores"] == sn["scores"]
                    assert len(v) == len(n["trace"]) == len(x["trace"])
                else:
                    assert n[k] == v, (sp.game_id, r["cond"], k)
                    if k not in QUERY_FIELDS:
                        assert x[k] == v, (sp.game_id, r["cond"], k)
        acts = {r["cond"]: [s["action"] for s in r["trace"]] for r in ref}
        n_changed_by_line += len({tuple(a) for c, a in acts.items() if c not in ("none", "oracle")}) > 1
    assert n_changed_by_line > 0  # not vacuous: scored conditions lead to different trajectories


def test_differential_detects_a_change():
    sp = qfl_specs(10, SEED_DEV, "dev")[7]
    flat = TAU_SETS["mixed"]
    ref = run_episode_all_conditions(sp, _wm(), flat, CONDS, log_trace=True)
    bad = {ro: {ln: dict(d) for ln, d in v.items()} for ro, v in _nested(flat).items()}
    bad["yn"]["blind"]["tau_fpr10"] += 3.0
    new = run_episode_qfl(sp, {"yn": _wm()}, bad, [dscl_arm(c) for c in CONDS], cross_score=False)
    assert any(r != {k: n[k] for k in r} for r, n in zip(ref, new))


def _corr_block(src: str) -> str:
    lines = src.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.lstrip().startswith('elif cond in ("corr_inflation"'))
    ind = len(lines[i]) - len(lines[i].lstrip())
    j = next(k for k in range(i + 1, len(lines))
             if re.match(r"\s*(elif|else)\b", lines[k]) and len(lines[k]) - len(lines[k].lstrip()) == ind)
    return "\n".join(lines[i:j])


def test_correction_logic_identical_to_dscl_tag_d3():
    tag = "research-DSPA-deviation-2026-12-17-D3"
    try:
        old = subprocess.run(["git", "show", f"{tag}:wf/research/ds_pa/closed_loop_depdag.py"], check=True,
                             capture_output=True, text=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip(f"tag {tag} not available")
    cur = Path("wf/research/ds_pa/closed_loop_depdag.py").read_text()
    a, b = _corr_block(old), _corr_block(cur)
    assert a == b and "n_infl_corrected" in a and "n_supp_corrected" in a


def test_qfl_arms_cross_scoring_and_cache():
    sp = qfl_specs(10, SEED_DEV, "dev")[13]
    wm = _wm(shift=0.8)
    wms = {"yn": wm, "out": outcome_view(wm)}
    cache = ScoreCache("qwen3.5-9b", "dev", SEED_DEV)
    rows = run_episode_qfl(sp, wms, _nested(TAU_SETS["calib"]), QFL_ARMS, cache,
                           context={"model": "qwen3.5-9b", "phase": "dev", "seed": SEED_DEV})
    assert [r["arm"] for r in rows] == [a.name for a in QFL_ARMS]
    assert sum(r["n_q_new"] for r in rows) == len(cache.rows) > 0
    keys = {(c["game_id"], c["history_sha256"], c["action"], c["readout"], c["line"]) for c in cache.rows}
    assert len(keys) == len(cache.rows)  # each query is scored once per episode (memo)
    for r in rows:
        for s in r["trace"]:
            if r["rule"] in ("none", "oracle") or len(s["cands"]) == 1:
                assert s["L"] == {} and s["tau"] == {}
            else:
                assert {"blind", "true"} <= set(s["L"]), r["arm"]
                assert bool(s["tau"]) == (r["rule"] != "a2"), r["arm"]
    lines_by_ro = {ro: {c["line"] for c in cache.rows if c["readout"] == ro} for ro in ("yesno", "outcome")}
    assert lines_by_ro["yesno"] == {"blind", "aware", "neutral"}
    assert lines_by_ro["outcome"] == {"blind", "aware", "neutral", "swapped"}
    assert {r["readout"] for r in rows} == {None, "outcome", "yesno"}
    by = {r["arm"]: r for r in rows}
    tc = _nested(TAU_SETS["calib"])["out"]
    assert all(s["tau"] == {"true": tc["blind"]["tau_fpr10"]} for s in by["out_true_tblind"]["trace"] if s["L"])
    assert all(s["tau"] == {"true": tc["aware"]["tau_fpr20"]} for s in by["out_true_r20"]["trace"] if s["L"])
    assert all(s["tau"] == {"true": tc["aware"]["tau_fpr10"], "blind": tc["blind"]["tau_fpr10"]}
               for s in by["out_corr_both"]["trace"] if s["L"])
    assert any(s["L"] for s in by["out_true_tblind"]["trace"])
    kinds = {k for r in rows for s in r["trace"] for k in s["kind"]}
    assert {"goal", "chain", "other"} <= kinds
    # self-replay from the cache reproduces every record exactly; a missing key raises
    rep = ReplayModel.from_cache_rows(cache.rows, "qwen3.5-9b", "dev", SEED_DEV)
    ctx = {"model": "qwen3.5-9b", "phase": "dev", "seed": SEED_DEV}
    again = run_episode_qfl(sp, rep, _nested(TAU_SETS["calib"]), QFL_ARMS, context=ctx)
    assert again == rows
    rep["out"].table.pop(next(iter(rep["out"].table)))
    with pytest.raises(CacheMiss):
        run_episode_qfl(sp, rep, _nested(TAU_SETS["calib"]), QFL_ARMS, context=ctx)
    # outcome and yes/no prompts give different mock scores (different prompt text)
    out_b = {(c["history_sha256"], c["action"]): c["L_raw"] for c in cache.rows if c["readout"] == "outcome" and c["line"] == "blind"}
    yn_b = {(c["history_sha256"], c["action"]): c["L_raw"] for c in cache.rows if c["readout"] == "yesno" and c["line"] == "blind"}
    common = set(out_b) & set(yn_b)
    assert common and any(out_b[k] != yn_b[k] for k in common)


def test_prefix_cache_on_refuses_before_scoring():
    sp = qfl_specs(10, SEED_DEV, "dev")[13]
    wm = _wm()
    wm.use_prefix_cache = True
    cache = ScoreCache("qwen3.5-9b", "dev", SEED_DEV)
    with pytest.raises(PrefixCacheEnabled):
        run_episode_qfl(sp, {"yn": wm, "out": outcome_view(_wm())}, _nested(TAU_SETS["calib"]), QFL_ARMS, cache)
    assert cache.rows == []
