"""Tests for PB-E3.0's exact mixture conditionals (wf/research/theory_ae/mixture_arms.py).

The probe-file tests need B2's frozen probe file; set PB_E3_PROBES to its path (default: the local archive). They are
skipped when it is absent."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from wf.research.house import world as W
from wf.research.theory_ae import mixture_arms as MA

PROBES = Path(os.environ.get("PB_E3_PROBES", str(Path(__file__).resolve().parents[2]
                                                  / "text-wm-runs-archive/research_2026-12/B2/probes/probes.jsonl")))


def _random_histories(n=40, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        gen = ("LR1", "LR9")[int(rng.integers(0, 2))]
        task = int(rng.integers(0, 2))
        ep = W.run_episode(gen, "tester", 1.0, int(rng.integers(0, 5)), rng, task=task)
        hist = [(s.action, s.obs) for s in ep.steps]
        q = ("take", int(rng.integers(0, 2)), int(rng.integers(1, 7)))
        out.append((gen, task, hist, q))
    return out


def test_pure_sources_match_world_code():
    for gen, task, hist, q in _random_histories():
        for pol in (("same", 0.2), ("priv", 0.2), ("priv", 0.5)):
            for kind in ("episode", "step"):
                a = MA.success_prob(gen, task, hist, q, [(1.0, pol)], kind)
                b = W.take_success_prob(gen, task, hist, q, policy=pol[0], eps=pol[1])
                assert abs(a - b) < 1e-12


def test_episode_mixture_matches_world_code():
    for gen, task, hist, q in _random_histories(seed=1):
        for lam in (0.1, 0.5):
            a = MA.success_prob(gen, task, hist, q, MA.episode_mix(lam), "episode")
            b = W.take_success_prob_mix(gen, task, hist, q, lam)
            assert abs(a - b) < 1e-12


def test_empty_history_episode_equals_step():
    for gen in ("LR1", "LR9"):
        for task in (0, 1, 2):
            for obj in (0, 1):
                for b in range(1, 7):
                    for eta in (0.05, 0.1, 0.5):
                        q = ("take", obj, b)
                        e = MA.success_prob(gen, task, [], q, MA.episode_mix(eta), "episode")
                        s = MA.success_prob(gen, task, [], q, MA.episode_mix(eta), "step")
                        assert abs(e - s) < 1e-13


def test_step_and_episode_differ_after_history():
    # with history, the two must differ somewhere (otherwise the step arm would be no contrast at all)
    diffs = [abs(MA.success_prob(g, t, h, q, MA.episode_mix(0.1), "episode")
                 - MA.success_prob(g, t, h, q, MA.episode_mix(0.1), "step"))
             for g, t, h, q in _random_histories(n=80, seed=2) if h]
    assert max(diffs) > 1e-3


needs_probes = pytest.mark.skipif(not PROBES.exists(), reason="B2 probe file not available")


@needs_probes
def test_reproduces_tld_predictions():
    import scripts.research.pb_e3_predictions as PR
    r05, r10 = [], []
    for gen in ("LR1", "LR9"):
        pr = PR.load_probes(PROBES, gen)
        x = {k: np.array([MA.probe_excess(p, c) for p in pr]) for k, c in
             (("S", [(1.0, MA.S_POL)]), ("P", [(1.0, MA.P_POL)]), ("e05", MA.episode_mix(0.05)), ("e10", MA.episode_mix(0.1)))}
        r05.append((x["e05"].mean() - x["S"].mean()) / (x["P"].mean() - x["S"].mean()))
        r10.append((x["e10"].mean() - x["S"].mean()) / (x["P"].mean() - x["S"].mean()))
    assert round(float(np.mean(r05)), 3) == 0.308
    assert round(float(np.mean(r10)), 3) == 0.428
    # and against the stored curve file of TLD's record
    curve = json.load(open(Path(__file__).resolve().parents[1] / "notes/research/theory_ae_lowdose_curve.json"))
    for gen, v05, v10 in zip(("LR1", "LR9"), r05, r10):
        assert abs(v05 - curve[gen]["relative"]["0.05"]) < 1e-9
        assert abs(v10 - curve[gen]["relative"]["0.1"]) < 1e-9


@needs_probes
def test_empty_history_probes_episode_equals_step():
    import scripts.research.pb_e3_predictions as PR
    n = 0
    for gen in ("LR1", "LR9"):
        for p in PR.load_probes(PROBES, gen):
            if p["hist_len"] == 0:
                n += 1
                assert abs(MA.probe_excess(p, MA.episode_mix(0.1), "episode")
                           - MA.probe_excess(p, MA.episode_mix(0.1), "step")) < 1e-9
    assert n > 0
