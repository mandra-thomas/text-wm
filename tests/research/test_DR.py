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
    rng = np.random.default_rng(__import__("zlib").crc32(name.encode()))   # stable across processes (DR2 review)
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
    assert m["exposure_discriminator"].startswith(("not separated", "both positive"))
    assert m["joint"]["account"] == "A1"
    assert m["secondary_readings"]["history_dependence"].startswith("the model tracks")


@needs_probes
def test_planted_no_reversal_and_prior(tmp_path):
    rc, m = _analyse(tmp_path, _scenario(tmp_path, "floor", 8, 0.7, 0.6, 0.0, True))
    assert m["primary"]["T2_excess_reversal"]["direction"] == "no reversal (same sign as the informed arms)"
    assert m["joint"]["dose"] == "magnitude tracks the coupling but no reversal"
    assert m["primary"]["T3_excess_uncoupled"]["reading"] == "difference"
    assert m["joint"]["uncoupled_arm"].startswith("a goal effect without coupling: positive")
    assert m["primary"]["T4_retry_slope"]["reading"] == "no difference"
    assert m["joint"]["settled"] == "no dose dependence of the settled-retry effect beyond the margin"
    assert m["joint"]["account"].startswith("A2 or A3")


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
    from wf.research.dr import w6run
    rl = tmp_path / "rl.txt"
    rl.write_text("rp1 3 20000 2000 0.001 w6pre  # comment\nr0 4 20000 2000 0.001 scratch\n")
    lines = w6run.parse_runlist(str(rl))
    assert w6run.run_dir("R", lines[0]) == Path("R/n20000_s2000_lr0.001_w6pre/rp1/seed3")
    assert w6run.init_path(lines[0]).endswith("/seed3/model_final.pt") and w6run.init_path(lines[1]) is None
    bad = tmp_path / "bad.txt"; bad.write_text("rp1 3 20000 2000 0.001 other\n")
    with pytest.raises(ValueError):
        w6run.parse_runlist(str(bad))


def test_w6run_routes_dr_arms_to_the_family():
    pytest.importorskip("torch")
    from wf.research.dr import w6run
    W6D, _ = w6run.install()
    assert W6D.trajectories("LR1", "rp1", 3, 0) == [(t, s) for t, s, _ in F.episodes("rp1", 3, 0)]
    assert W6D.trajectories("LR1", "P", 2, 0) == w6run._W6_TRAJECTORIES("LR1", "P", 2, 0)


def test_side_channel_odds_factor_of_non_goal_choices():
    """Review finding 1: at the empty history, choosing a non-goal action multiplies the odds that the task's object can
    be taken by about 0.76 (rp1) and 1.05 (rm1)."""
    for arm, want in (("rp1", 0.76), ("rm1", 1.05)):
        task = 0
        w = W.prior_vector("LR1", task)
        f = F.Factors(task, set(), w / w.sum(), F.theta_of(arm))
        takeable = F.SUCC[0].any(axis=0)
        ratio = np.average(f.v, weights=w * takeable) / np.average(f.v, weights=w * ~takeable)
        assert ratio == pytest.approx(want, abs=0.01)


def test_goal_take_only_reference_is_beta():
    for arm in F.ARM_NAMES:
        assert F.beta_of(arm) == pytest.approx(F.ARMS[arm] * math.log(8))


def _A():
    import importlib.util
    spec = importlib.util.spec_from_file_location("DRA", ROOT / "scripts" / "research" / "DR_analysis.py")
    A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
    return A


@needs_probes
def test_incomplete_gate_writes_no_verdict_and_stopped_gate_blocks_readings(tmp_path):
    A = _A()
    root = _scenario(tmp_path, "inc", 2, 0.7, 0.0, 0.0, False)
    import shutil
    shutil.rmtree(root / "rm1")                                   # an arm with no usable run: infrastructure
    rc = A.main(["competence-gate", str(root), str(PROBES), str(tmp_path / "g.json"), "--seeds", "0", "1"])
    assert rc == 2 and not (tmp_path / "g.json").exists() and (tmp_path / "g.json.incomplete").exists()
    # a gate file that stopped the study for competence: the analysis runs but no test carries a reading
    root2 = _scenario(tmp_path, "stopped", 2, 0.7, 0.0, 0.0, False)
    gate = tmp_path / "stop.json"
    gate.write_text(json.dumps({"pass": False, "status": "competence failed"}))
    refs_path = tmp_path / "refs.json"; refs_path.write_text(json.dumps(_refs()))
    rc = A.main(["analyse", str(root2), str(PROBES), str(refs_path), str(tmp_path / "o"), "--platform", "olmo",
                 "--gate", str(gate)])
    m = json.loads((tmp_path / "o" / "DR_metrics.json").read_text())
    assert rc == 0 and all(v["reading"].startswith("no reading") for v in m["primary"].values())
    assert (tmp_path / "o" / "DR_report.md").exists()
    # an infrastructure gate file (not a competence failure) does not unlock the analysis
    gate.write_text(json.dumps({"pass": False, "status": "incomplete"}))
    rc = A.main(["analyse", str(root2), str(PROBES), str(refs_path), str(tmp_path / "o2"), "--platform", "olmo",
                 "--gate", str(gate)])
    assert rc == 3


def test_direction_labels_and_discriminator_and_cross_platform():
    A = _A()
    s = {"mean": -0.1, "ci90": [-0.15, -0.05]}
    assert A.direction_class(s, "difference (negligible)", 0.25) == "reversal smaller than the margin"
    assert A.direction_class({"mean": 0.1, "ci90": [-0.2, 0.4]}, "not determined", 0.25) == "no reversal"
    assert A.direction_class({"mean": -0.1, "ci90": [-0.6, 0.4]}, "not determined", 0.25) == "not determined"
    pos, neg, zero = {"ci95": [0.1, 0.3]}, {"ci95": [-0.3, -0.1]}, {"ci95": [-0.1, 0.1]}
    D = lambda r, c: A.exposure_discriminator({"T4_retry_slope": r}, {"slope|G_carried": c})   # noqa: E731
    assert D(pos, pos).startswith("both positive")
    assert D(pos, neg).startswith("carried slope consistent with exposure")
    assert D(pos, zero).startswith("not separated")
    assert D(neg, neg).startswith("retry slope negative")
    nr, rv = "magnitude tracks the coupling but no reversal", "size and direction follow the coupling"
    def fake(dose):
        sec = {k: {"mean": 0.0, "ci95": [0, 0]} for k in ("asymmetry_model_minus_exact", "fraction_learned_rp1",
                                                         "fraction_learned_rm1")}
        return {"joint": {"dose": dose, "account": "x"}, "secondary": sec,
                "primary": {"T3_excess_uncoupled": {"mean": 0, "reading": "no difference"},
                            "T1_excess_slope": {"mean": 0.6, "ci95": [0.5, 0.7]}}}
    assert "specific to the OLMo setup" in A.cross_platform(fake(nr), fake(rv))["interpretation"]
    assert "not specific" in A.cross_platform(fake(nr), fake(nr))["interpretation"]


@needs_probes
def test_provenance_check_removes_foreign_runs(tmp_path):
    A = _A()
    run = tmp_path / "rp1" / "seed0"; run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"git_commit": "a" * 40, "probes_sha": "p"}))
    (run / "run_meta.json").write_text(json.dumps({"git_dirty": False}))
    prov = {"platform": "olmo", "commits": {"a" * 40}, "probes_sha": "p", "w6_init": {}}
    assert A.provenance_problem(run, prov) is None
    assert A.provenance_problem(run, {**prov, "commits": {"b" * 40}}).startswith("provenance: commit")
    (run / "run_meta.json").write_text(json.dumps({"git_dirty": True}))
    assert A.provenance_problem(run, prov) == "provenance: dirty tree"
    (run / "config.json").write_text(json.dumps({"git_commit": "a" * 40, "probes_sha": "p", "init_sha": "h"}))
    assert A.provenance_problem(run, {**prov, "platform": "w6", "w6_init": {0: "h"}}) is None
    assert A.provenance_problem(run, {**prov, "platform": "w6", "w6_init": {0: "g"}}).startswith("provenance: starting")


@needs_probes
def test_analysis_refuses_when_provenance_removes_every_run(tmp_path):
    A = _A()
    root = _scenario(tmp_path, "prov", 4, 0.7, 0.0, 0.0, False)          # planted runs have no config.json
    (tmp_path / "C").write_text("a" * 40 + "\n")
    refs_path = tmp_path / "refs.json"; refs_path.write_text(json.dumps(_refs()))
    rc = A.main(["analyse", str(root), str(PROBES), str(refs_path), str(tmp_path / "o"), "--platform", "olmo",
                 "--final", "--check-provenance", "--commit-file", str(tmp_path / "C")])
    assert rc == 4 and not (tmp_path / "o" / "SHA256SUMS").exists()


def test_secondary_rules_are_not_fooled_by_an_offset_or_a_common_fall_off():
    """Confirming review N1 and N2: a pure offset with both sides learned alike reads 'alike'; a constant task-line
    offset learner with a common fall-off over history length and different fractions per side does not read as
    tracking the history-dependent conditional."""
    A = _A()
    rng = np.random.default_rng(5)
    xs = {"rp1": 1.592, "rm1": -1.941}
    xlen = {"rp1": [2.08, 1.9, 1.72, 1.56, 1.40, 1.20], "rm1": [-2.08, -2.05, -2.0, -1.93, -1.87, -1.82]}
    def met_for(kind):
        met = {}
        for s in range(30):
            for a in ("rp1", "rm1", "r0"):
                m = {}
                for k in range(6):
                    if kind == "offset_alike":        # 0.65 of the exact excess at every length, plus 0.3 nats
                        base = 0.65 * xlen[a][k] if a != "r0" else 0.0
                    else:                             # constant offset per side, fractions 0.65 / 0.30, common fall-off
                        frac = {"rp1": 0.65, "rm1": 0.30, "r0": 0.0}[a]
                        base = frac * (xs[a] if a != "r0" else 0.0) * (0.94 ** k)
                    m[f"E_len{k}"] = base + 0.3 + rng.normal(0, 0.03)
                m["E"] = float(np.mean([m[f"E_len{k}"] for k in range(6)]))
                met[(a, s)] = m
        return met
    for kind, want_sides, want_hist in (("offset_alike", "A2: an offset, both sides learned alike", None),
                                         ("fall_off", None, "the model tracks")):
        met = met_for(kind)
        sec = {}
        oc = list(range(30))
        C = lambda a, s: met[(a, s)]["E"] - met[("r0", s)]["E"]          # noqa: E731
        beta = {"rp1": 2.0794, "rm1": -2.0794}
        sec["oc_excess_rp1"] = A.t_summary([C("rp1", s) for s in oc])
        sec["oc_excess_rm1"] = A.t_summary([C("rm1", s) for s in oc])
        x_m = {a: float(np.mean(xlen[a])) for a in xlen}
        sec["oc_asymmetry_vs_exact"] = A.t_summary([C("rp1", s) + C("rm1", s) - (x_m["rp1"] + x_m["rm1"]) for s in oc])
        sec["oc_asymmetry_vs_beta"] = A.t_summary([C("rp1", s) + C("rm1", s) for s in oc])
        sec["oc_fraction_diff_vs_exact"] = A.t_summary([C("rp1", s) / x_m["rp1"] - C("rm1", s) / x_m["rm1"] for s in oc])
        sec["oc_fraction_diff_vs_beta"] = A.t_summary([C("rp1", s) / beta["rp1"] - C("rm1", s) / beta["rm1"] for s in oc])
        vals = []
        for s in oc:
            ks, ys = [], []
            for k in range(6):
                up = met[("rp1", s)][f"E_len{k}"] - met[("r0", s)][f"E_len{k}"]
                dn = met[("rm1", s)][f"E_len{k}"] - met[("r0", s)][f"E_len{k}"]
                if up > 0.05 and dn < -0.05:
                    ks.append(k); ys.append(math.log(up / -dn))
            vals.append(A.slope(ks, ys))
        sec["log_ratio_slope"] = A.t_summary(vals)
        exact = A.slope(list(range(6)), [math.log(abs(xlen["rp1"][k]) / abs(xlen["rm1"][k])) for k in range(6)])
        prim = {"T3_excess_uncoupled": {"reading": "difference", "mean": 0.3}}
        r = A.secondary_readings(sec, prim, exact)
        if want_sides:
            assert r["two_sides"].startswith(want_sides), r
        if want_hist:
            assert not r["history_dependence"].startswith(want_hist), r
        if kind == "offset_alike":
            assert r["history_dependence"].startswith("the model tracks"), r
