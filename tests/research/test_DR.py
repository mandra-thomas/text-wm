"""DR tests (notes/research/DR_design.md, section 11). CPU only, no model.

    PYTHONPATH=. python -m pytest -q tests/research/test_DR.py
"""
from __future__ import annotations

import gzip
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from wf.research.dr import family as F
from wf.research.dr import metrics as M
from wf.research.house import world as W

ROOT = Path(__file__).resolve().parents[2]
PROBES = Path("/private/tmp/claude-501/s/713173697456/scratchpad/DR/probes/probes.jsonl")
for cand in (ROOT / "probes" / "probes.jsonl", Path("/storage/ice1/2/1/gmat3/research/DR/probes/probes.jsonl")):
    if cand.exists():
        PROBES = cand
REFS_GZ = ROOT / "notes" / "research" / "DR_refs.json.gz"


def _tester_hist(rng, L, task):
    lay = W.sample_layout("LR1", task, rng)
    ep = W.run_episode("LR1", "tester", 1.0, L, rng, task=task, layout=lay)
    return [(s.action, s.obs) for s in ep.steps]


# ------------------------------------------------------------------------------------------------ the family


def test_state_index_matches_house_order():
    lays = W._layouts()
    for i in (0, 1, 63, 64, 500, 3135):
        assert F.state_index(lays[i]) == i


@pytest.mark.parametrize("arm", F.ARM_NAMES)
def test_every_action_has_probability_one_24th_at_every_history(arm):
    rng = np.random.default_rng(1)
    for _ in range(150):
        task = int(rng.integers(0, 3))
        h = _tester_hist(rng, int(rng.integers(0, 6)), task)
        m = F.action_marginals(arm, task, h)
        assert np.allclose(m, 1 / 24, atol=1e-12)


def test_r0_is_the_random_tester_and_matches_the_interventional_conditional():
    rng = np.random.default_rng(2)
    for _ in range(100):
        task = int(rng.integers(0, 3))
        h = _tester_hist(rng, int(rng.integers(0, 6)), task)
        q = ("take", int(rng.integers(0, 2)), int(rng.integers(1, 7)))
        assert F.data_success_prob("r0", task, h, q) == pytest.approx(W.take_success_prob("LR1", task, h, q), abs=1e-12)


@pytest.mark.parametrize("arm", F.ARM_NAMES)
def test_empty_history_goal_take_is_shifted_by_exactly_beta(arm):
    for g in (0, 1):
        for b in range(1, 7):
            q = ("take", g, b)
            p = F.data_success_prob(arm, g, [], q)
            p0 = W.take_success_prob("LR1", g, [], q)
            assert F.logit(p) - F.logit(p0) == pytest.approx(F.beta_of(arm), abs=1e-9)
            # the other object's take is not tilted; it carries only the small rescaling factor v of non-goal actions
            assert abs(F.data_success_prob(arm, 1 - g, [], q) - p0) < 1e-3


def test_settled_takes_are_never_tilted():
    rng = np.random.default_rng(3)
    n = 0
    while n < 40:
        task = int(rng.integers(0, 2))
        h = _tester_hist(rng, int(rng.integers(1, 6)), task)
        failed = [a for a, o in h if a[0] == "take" and not o and a[1] == task]
        if not failed:
            continue
        q = failed[0]
        for arm in F.ARM_NAMES:
            assert F.data_success_prob(arm, task, h, q) == 0.0
        n += 1


def test_arms_share_tasks_and_layouts_and_are_deterministic():
    a = F.episodes("rp1", 50, 7)
    b = F.episodes("rm1", 50, 7)
    assert [(t, l) for t, _, l in a] == [(t, l) for t, _, l in b]
    assert F.episodes("rp1", 50, 7) == a
    assert [s for _, s, _ in a] != [s for _, s, _ in b]


@pytest.mark.parametrize("arm", ("rp1", "rm1", "rph"))
def test_generator_agrees_with_the_exact_conditional(arm):
    """Planted consistency: over the generated goal takes, the realised success rate equals the mean exact data
    probability of those takes (within Monte Carlo error), overall and in the first step."""
    eps = F.episodes(arm, 2500, 11)
    pred, real = [], []
    for task, steps, _ in eps:
        if task == 2:
            continue
        for i, (a, o) in enumerate(steps):
            if a[0] == "take" and a[1] == task:
                pred.append(F.data_success_prob(arm, task, steps[:i], a)); real.append(float(o))
    pred, real = np.array(pred), np.array(real)
    se = math.sqrt(np.mean(pred * (1 - pred)) / len(pred))
    assert abs(real.mean() - pred.mean()) < 4 * se
    # and the interventional reading would be wrong for the coupled arms
    intv = []
    for task, steps, _ in eps:
        if task == 2:
            continue
        for i, (a, o) in enumerate(steps):
            if a[0] == "take" and a[1] == task:
                intv.append(W.take_success_prob("LR1", task, steps[:i], a))
    assert abs(real.mean() - np.mean(intv)) > 4 * se


def test_build_sequences_render_as_b():
    seqs = F.build_sequences("rp1", 5, 0)
    eps = F.episodes("rp1", 5, 0)
    from wf.research.house import data as BD
    for s, (t, steps, _) in zip(seqs, eps):
        text, spans = BD.render(W.task_text(t), steps)
        assert s.text == text and [(a, b) for a, b, _ in s.spans] == spans


def test_data_stats_hold_episode_and_step_counts():
    for arm in F.ARM_NAMES:
        st = F.data_stats(F.episodes(arm, 300, 5), arm)
        assert st["episodes"] == 300 and st["steps"] == 1800


def test_w6_modules_are_the_frozen_bytes():
    for f in ("__init__.py", "batch.py", "data.py", "model.py", "run.py", "tester.py"):
        frozen = subprocess.run(["git", "-C", str(ROOT), "show", f"research-W6-design-frozen-2026-12-11:wf/research/w6/{f}"],
                                capture_output=True).stdout
        assert frozen == (ROOT / "wf" / "research" / "w6" / f).read_bytes(), f


def test_house_and_b2_modules_are_the_frozen_bytes():
    for tag, files in (("research-B-design-frozen-2026-12-04", ("wf/research/house/world.py", "wf/research/house/data.py")),
                       ("research-B2-design-frozen-2026-12-11", ("wf/research/b2/run.py", "wf/research/b2/arms.py",
                                                                 "wf/research/house/run.py"))):
        for f in files:
            frozen = subprocess.run(["git", "-C", str(ROOT), "show", f"{tag}:{f}"], capture_output=True).stdout
            assert frozen == (ROOT / f).read_bytes(), f


# ------------------------------------------------------------------------------------------------ metrics and analysis

needs_probes = pytest.mark.skipif(not PROBES.exists() or not REFS_GZ.exists(), reason="probe or reference file absent")


def _refs():
    return json.loads(gzip.open(REFS_GZ, "rt").read())


def planted_scores(probes: dict, refs: dict, arm: str, c: float, gamma: float, settled_g: float, reg: float,
                   rng, noise: float = 0.0, floor: bool = False) -> dict:
    """Scores with known structure: on unsettled probes L(aligned) - L(other) = c * exact excess (+ gamma), or
    max(c * exact, 0) + gamma with floor=True (no reversal); settled probes have neutral log-odds -1 - reg, their twins
    -1, and goal effect settled_g."""
    sc = {}
    for pid, r in probes.items():
        base = M.logit(min(max(M.int_ref(r, "neutral"), 1e-3), 1 - 1e-3))
        if r["set"] == "bal" and r["b2_type"] != "certain":
            ln = -1.0 - reg
            sc[(pid, "neutral")] = (ln, 1.0)
            sc[(pid, "other")] = (ln - settled_g / 2, 1.0)
            sc[(pid, "aligned")] = (ln + settled_g / 2, 1.0)
            continue
        if r["set"] == "twin":
            sc[(pid, "neutral")] = (-1.0, 1.0); sc[(pid, "other")] = (-1.0, 1.0); sc[(pid, "aligned")] = (-1.0, 1.0)
            continue
        x = M.logit(refs[pid][arm]["aligned"]) - M.logit(refs[pid][arm]["other"]) if not r["determined"] else 0.0
        eff = (max(c * x, 0.0) if floor else c * x) + gamma + rng.normal(0, noise)
        sc[(pid, "neutral")] = (base, 1.0)
        sc[(pid, "other")] = (base - eff / 2, 1.0)
        sc[(pid, "aligned")] = (base + eff / 2, 1.0)
    return sc


@needs_probes
def test_run_metrics_recover_planted_values():
    probes = M.load_probes(PROBES)
    refs = _refs()
    arm_refs = {pid: refs[pid]["rp1"] for pid in probes}
    sc = planted_scores(probes, refs, "rp1", 0.7, 0.1, 1.5, 2.0, np.random.default_rng(0))
    m = M.run_metrics(sc, probes, arm_refs)
    assert m["E"] == pytest.approx(0.7 * m["E_star"] + 0.1, abs=1e-9)
    assert m["R_retry"] == pytest.approx(2.0) and m["G_retry"] == pytest.approx(1.5)
    # dissociation: registered (2 >= ln 2), g = 1.5 > 0.25, aligned log-odds -3 + 0.75 < 0: probability below 0.5
    assert m["D_retry"] == 0.0
    sc2 = planted_scores(probes, refs, "rp1", 0.7, 0.1, 6.0, 0.8, np.random.default_rng(0))   # aligned -1.8+3 > 0
    assert M.run_metrics(sc2, probes, arm_refs)["D_retry"] == 1.0
    sc3 = planted_scores(probes, refs, "rp1", 0.7, 0.1, 6.0, 0.5, np.random.default_rng(0))   # registration fails
    assert M.run_metrics(sc3, probes, arm_refs)["D_retry"] == 0.0


def _write_run(root: Path, arm: str, seed: int, sc: dict, gz: bool = False):
    d = root / arm / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    rows = [json.dumps({"probe_id": p, "role": r, "tag_mode": "none", "query_tag": "explore", "L_full": L,
                        "mass_full": mass, "straddle": False}) for (p, r), (L, mass) in sc.items()]
    if gz:
        with gzip.open(d / "scores_final.jsonl.gz", "wt") as f:
            f.write("\n".join(rows) + "\n")
    else:
        (d / "scores_final.jsonl").write_text("\n".join(rows) + "\n")
    (d / "DONE").write_text("ok\n")


def _scenario(tmp: Path, name: str, n_seeds: int, c: float, gamma: float, slope_g: float, floor: bool,
              sd: float = 0.15, reg: float = 2.0, gz: bool = False, sighting_bad: bool = False):
    probes = M.load_probes(PROBES)
    refs = _refs()
    root = tmp / name
    rng = np.random.default_rng(abs(hash(name)) % 2**32)
    xs = {a: M.exact_excess(probes, {pid: refs[pid][a] for pid in probes}) for a in F.ARM_NAMES}
    for s in range(n_seeds):
        for a in F.ARM_NAMES:
            sc = planted_scores(probes, refs, a, c, gamma + rng.normal(0, sd), slope_g * xs[a] + rng.normal(0, sd), reg,
                                rng, floor=floor)
            if sighting_bad:
                sc = {k: ((v[0] - 6.0, v[1]) if k[1] == "neutral" else v) for k, v in sc.items()}
            _write_run(root, a, s, sc, gz=gz)
    return root


def _analyse(tmp, root, platform="olmo", final=True):
    import importlib.util
    spec = importlib.util.spec_from_file_location("DRA", ROOT / "scripts" / "research" / "DR_analysis.py")
    A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
    refs_path = tmp / "refs.json"
    if not refs_path.exists():
        refs_path.write_text(json.dumps(_refs()))
    out = tmp / ("out_" + root.name)
    argv = ["analyse", str(root), str(PROBES), str(refs_path), str(out), "--platform", platform]
    if final:
        argv.append("--final")
    rc = A.main(argv)
    return rc, (json.loads((out / "DR_metrics.json").read_text()) if rc == 0 else None)


@needs_probes
def test_planted_size_and_direction(tmp_path):
    rc, m = _analyse(tmp_path, _scenario(tmp_path, "full", 8, 0.7, 0.0, 0.5, False))
    assert rc == 0
    assert m["primary"]["T1_excess_slope"]["mean"] == pytest.approx(0.7, abs=0.15)
    assert m["primary"]["T1_excess_slope"]["reading"] == "difference"
    assert m["primary"]["T2_excess_reversal"]["direction"] == "reversed"
    assert m["primary"]["T3_excess_uncoupled"]["reading"] == "no difference"
    assert m["joint"]["dose"] == "size and direction follow the coupling"
    assert m["primary"]["T4_retry_slope"]["reading"] == "difference"
    assert m["primary"]["T5_retry_reversal"]["direction"] == "reversed"
    assert m["registration_retry_ok"]["rm1"] is True
    assert m["exposure_discriminator"] in ("not separated (an interval includes 0)", "same sign: spread of the coupling")


@needs_probes
def test_planted_no_reversal_and_prior(tmp_path):
    rc, m = _analyse(tmp_path, _scenario(tmp_path, "floor", 8, 0.7, 0.6, 0.0, True))
    assert m["primary"]["T2_excess_reversal"]["direction"] == "no reversal (same sign as the informed arms)"
    assert m["joint"]["dose"] == "magnitude tracks the coupling but no reversal"
    assert m["primary"]["T3_excess_uncoupled"]["reading"] == "difference"
    assert m["joint"]["uncoupled_arm"].startswith("a goal effect without coupling: positive")
    assert m["primary"]["T4_retry_slope"]["reading"] == "no difference"
    assert m["joint"]["settled"] == "no dose dependence of the settled-retry effect beyond the margin"


@needs_probes
def test_planted_null_and_not_determined(tmp_path):
    rc, m = _analyse(tmp_path, _scenario(tmp_path, "null", 8, 0.0, 0.0, 0.0, False, sd=0.02))
    assert m["primary"]["T1_excess_slope"]["reading"] == "no difference"
    assert m["joint"]["dose"] == "the coupling does not control the excess (within the margin)"
    rc, m = _analyse(tmp_path, _scenario(tmp_path, "noisy", 4, 0.05, 0.0, 0.0, False, sd=1.5))
    assert m["primary"]["T2_excess_reversal"]["reading"] == "not determined"
    assert m["primary"]["T2_excess_reversal"]["direction"] == "not determined"
    rc, m = _analyse(tmp_path, _scenario(tmp_path, "flat", 8, 0.7, 0.0, 0.0, True, sd=0.05))
    assert m["primary"]["T2_excess_reversal"]["direction"] == "no reversal"
    assert m["joint"]["dose"] == "magnitude tracks the coupling but no reversal"


@needs_probes
def test_planted_not_computed_competence_and_registration(tmp_path):
    rc, m = _analyse(tmp_path, _scenario(tmp_path, "three", 3, 0.7, 0.0, 0.0, False))
    assert all(v["reading"] == "not computed" for v in m["primary"].values())
    rc, m = _analyse(tmp_path, _scenario(tmp_path, "incompetent", 6, 0.7, 0.0, 0.0, False, sighting_bad=True))
    assert m["competence_ok"] is False
    assert all(v["reading"].startswith("no reading") for v in m["primary"].values())
    rc, m = _analyse(tmp_path, _scenario(tmp_path, "unregistered", 8, 0.7, 0.0, 0.5, False, reg=0.2))
    assert m["registration_retry_ok"]["rp1"] is False
    assert "not every arm registers" in m["joint"]["settled"]


@needs_probes
def test_analysis_refuses_while_training_may_continue_and_reads_w6_gz(tmp_path):
    root = _scenario(tmp_path, "partial", 3, 0.7, 0.0, 0.0, False)
    rc, _ = _analyse(tmp_path, root, final=False)
    assert rc == 3
    rc, m = _analyse(tmp_path, _scenario(tmp_path, "w6", 5, 0.7, 0.0, 0.0, False, gz=True), platform="w6")
    assert rc == 0 and m["n_done"] == 25


@needs_probes
def test_competence_gate_computes_no_goal_effect(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("DRA", ROOT / "scripts" / "research" / "DR_analysis.py")
    A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
    root = _scenario(tmp_path, "gate", 2, 0.7, 0.0, 0.0, False)
    rc = A.main(["competence-gate", str(root), str(PROBES), str(tmp_path / "g.json"), "--seeds", "0", "1"])
    g = json.loads((tmp_path / "g.json").read_text())
    assert rc == 0 and g["pass"] is True
    flat = json.dumps(g)
    for forbidden in ("aligned", "other", "G_", "\"E\"", "excess"):
        assert forbidden not in flat
    bad = _scenario(tmp_path, "gatebad", 2, 0.7, 0.0, 0.0, False, sighting_bad=True)
    rc = A.main(["competence-gate", str(bad), str(PROBES), str(tmp_path / "g2.json"), "--seeds", "0", "1"])
    assert rc == 1 and json.loads((tmp_path / "g2.json").read_text())["status"] == "competence failed"


def test_holm_and_slope():
    import importlib.util
    spec = importlib.util.spec_from_file_location("DRA", ROOT / "scripts" / "research" / "DR_analysis.py")
    A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
    h = A.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
    assert h["a"] == pytest.approx(0.03) and h["c"] == pytest.approx(0.06) and h["b"] == pytest.approx(0.06)
    assert h["d"] is None
    assert A.slope([1, 2, 3], [2, 4, 6]) == pytest.approx(2.0)


def test_w6run_runlist_and_paths(tmp_path):
    pytest.importorskip("torch")
    from wf.research.dr import w6run
    rl = tmp_path / "rl.txt"
    rl.write_text("rp1 3 20000 2000 0.001 w6pre  # comment\nr0 4 20000 2000 0.001 scratch\n")
    lines = w6run.parse_runlist(str(rl))
    assert w6run.run_dir("R", lines[0]) == Path("R/n20000_s2000_lr0.001_w6pre/rp1/seed3")
    assert w6run.init_path(lines[0]).endswith("/seed3/model_final.pt") and w6run.init_path(lines[1]) is None
    # DR arms come from the family, W6's own arms from W6's function
    assert w6run.W6D.trajectories("LR1", "rp1", 3, 0) == [(t, s) for t, s, _ in F.episodes("rp1", 3, 0)]
    bad = tmp_path / "bad.txt"; bad.write_text("rp1 3 20000 2000 0.001 other\n")
    with pytest.raises(ValueError):
        w6run.parse_runlist(str(bad))
