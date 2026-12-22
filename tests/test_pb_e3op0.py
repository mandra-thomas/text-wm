"""Tests for PB-E3-OP0 (notes/research/PB_E3OP0_prediction_record.md, section 1, 'Unit tests fixed in advance').

Probe-file tests need B2's frozen probe file (PB_E3_PROBES, default: the local archive) and are skipped without it."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from wf.research.house import world as W
from wf.research.theory_ae import mixture_arms as MA
from wf.research.theory_ae import onpolicy as OP

ROOT = Path(__file__).resolve().parents[1]
PROBES = Path(os.environ.get("PB_E3_PROBES", str(ROOT.parent / "text-wm-runs-archive/research_2026-12/B2/probes/probes.jsonl")))
# imported by its own name from a path on sys.path, so that spawned worker processes can unpickle its job functions
sys.path.insert(0, str(ROOT / "scripts/research"))
import pb_e3op0_predictions as OP0  # noqa: E402

need_probes = pytest.mark.skipif(not PROBES.exists(), reason="B2 probe file not present")


@need_probes
def test_rand_reproduces_e3_values():
    """0.428 (TLD 10%), 0.308 (5%), 0.264 (matched pair) and 0.781 (step mixture) on B2's random-tester probes."""
    b2 = [json.loads(l) for l in open(PROBES)]
    pw = {}
    for g in OP0.GENS:
        pr = [p for p in b2 if p["gen"] == g and p["set"] == "int" and not p["determined"]]
        pw[g] = (OP0.excess_table(pr, 8), np.ones(len(pr)), np.array([p["hist_len"] for p in pr]))
    s = OP0.summarise_set(pw)["R_pooled"]
    assert round(s["ep10"]["overall"], 3) == 0.428
    assert round(s["ep05"]["overall"], 3) == 0.308
    assert round(s["ep10m"]["overall"], 3) == 0.264
    assert round(s["step10"]["overall"], 3) == 0.781
    assert round(s["ep10"]["len1to5"], 3) == 0.391 and round(s["ep10m"]["len1to5"], 3) == 0.230


def test_generator_properties():
    for gen in ("LR1", "LR9"):
        for kind in ("episode", "step"):
            recs, cnt = OP.build_onpolicy("t", gen, MA.episode_mix(0.1), kind, 150, [1, 2, 3])
            assert cnt["kept"] == 150 == len(recs)
            for p in recs:
                h, q = MA.probe_hist(p), tuple(p["query"])
                assert q[0] == "take" and not W.determined(h, q) and 0 <= len(h) <= 5
                assert p["cues"]["aligned"]["task"] == q[1] and p["cues"]["other"]["task"] == 1 - q[1]
                assert W.posterior_weights(gen, p["true_task"], h).sum() > 0      # the history is possible
            again, _ = OP.build_onpolicy("t", gen, MA.episode_mix(0.1), kind, 150, [1, 2, 3])
            assert again == recs                                                   # seeded


def test_privileged_share_among_episodes_with_a_take():
    """Among episodes with at least one take, the P share is 0.1 tau_P / (0.1 tau_P + 0.9 tau_S)."""
    rng = np.random.default_rng(7)
    n, k_take, k_p = 30000, 0, 0
    for _ in range(n):
        task, steps, comp = OP.run_mixed_episode("LR1", MA.episode_mix(0.1), "episode", rng)
        if any(a[0] == "take" for a, _ in steps):
            k_take += 1
            k_p += comp == 0
    tp = OP.take_rate("LR1", ("priv", 0.2), 20000, [8])
    ts = OP.take_rate("LR1", ("same", 0.2), 20000, [9])
    alpha = 0.1 * tp / (0.1 * tp + 0.9 * ts)
    se = np.sqrt(alpha * (1 - alpha) / k_take) + 0.01 * alpha
    assert abs(k_p / k_take - alpha) < 4 * se


@need_probes
def test_share_one_matches_stored_onpol_P_lengths():
    b2 = [json.loads(l) for l in open(PROBES)]
    for gen in ("LR1", "LR9"):
        stored = np.bincount([p["hist_len"] for p in b2 if p["gen"] == gen and p["set"] == "onpol_P" and not p["determined"]], minlength=6)
        recs, _ = OP.build_onpolicy("t", gen, [(1.0, ("priv", 0.2))], "episode", 3000, [5, OP.GEN_CODE[gen]])
        gen_ = np.bincount([p["hist_len"] for p in recs], minlength=6)
        exp = gen_ / gen_.sum() * stored.sum()
        ok = exp >= 5
        chi = (((stored - exp) ** 2 / exp)[ok]).sum() + 0.0
        assert stats.chi2.sf(chi, ok.sum() - 1) > 0.001, (stored, gen_)


def test_empty_history_episode_equals_step():
    recs, _ = OP.build_onpolicy("t", "LR9", MA.episode_mix(0.1), "episode", 300, [11])
    e = [p for p in recs if p["hist_len"] == 0]
    assert e
    for p in e:
        for comps in (MA.episode_mix(0.1), OP0.SOURCES["ep10m"][0]):
            assert abs(MA.probe_excess(p, comps, "episode") - MA.probe_excess(p, comps, "step")) < 1e-12
