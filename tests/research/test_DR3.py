"""DR3 tests (notes/research/DR3_design.md, section 12). CPU only, no model, no torch import needed.

    PYTHONPATH=. python -m pytest -q tests/research/test_DR3.py
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from wf.research.dr import metrics as M
from wf.research.dr3 import config as C

ROOT = Path(__file__).resolve().parents[2]
P_DIR = Path("/private/tmp/claude-501/s/713173697456/scratchpad/dr3/probes")
if not (P_DIR / "probes.jsonl").exists():
    P_DIR = Path("/storage/ice1/2/1/gmat3/research/DR3/probes")
PROBES, REFS, CPROBES = P_DIR / "probes.jsonl", P_DIR / "DR3_refs.json", P_DIR / "probes_calib.jsonl"
needs = pytest.mark.skipif(not (PROBES.exists() and REFS.exists() and CPROBES.exists()), reason="probe files absent")


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def A3():
    return _mod("DR3A_test", ROOT / "scripts" / "research" / "DR3_analysis.py")


T2 = _mod("T_DR2_helpers", ROOT / "tests" / "research" / "test_DR2.py")       # DR2's planted-score helpers
_scores_for, _write = T2._scores_for, T2._write


# ------------------------------------------------------------------------------------------------ frozen code, copies


def _fn_source(path: Path, name: str) -> str:
    src = path.read_text()
    tree = ast.parse(src)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(src, node)


def test_scorer_is_Bs_with_only_the_roles_changed():
    ours = _fn_source(ROOT / "wf/research/dr3/score.py", "score_probes").splitlines()
    frozen = _fn_source(ROOT / "wf/research/house/run.py", "score_probes").splitlines()
    import difflib
    changed = [l for l in difflib.unified_diff(frozen, ours, lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    assert sorted(changed) == sorted([
        '-def score_probes(model, tok, probes, arm, device, out_path: Path, bs: int = 32):',
        '+def score_probes(model, tok, probes, arm, device, out_path: Path, bs: int = 32,',
        '+                 roles=("aligned", "other", "neutral")):',
        '-        for role in ("aligned", "other", "neutral"):',
        '+        for role in roles:'])


def test_training_loop_is_DR2s_with_only_the_scorer_changed():
    ours = _fn_source(ROOT / "wf/research/dr3/run.py", "train").splitlines()
    frozen = _fn_source(ROOT / "wf/research/dr2/run.py", "train").splitlines()
    import difflib
    changed = [l for l in difflib.unified_diff(frozen, ours, lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    assert all(("score_probes" in l or "roles=ROLES" in l or '"""' in l) for l in changed), changed


def test_frozen_modules_are_unchanged():
    for tag, files in (("research-DR-design-frozen-2026-12-12", ("wf/research/dr/family.py", "wf/research/dr/metrics.py",
                                                                 "scripts/research/DR_analysis.py")),
                       ("research-DR2-design-frozen-2026-12-12", ("wf/research/dr2/run.py", "wf/research/dr2/data.py",
                                                                  "scripts/research/DR2_analysis.py")),
                       ("research-FAM-design-frozen-2026-12-12", ("wf/research/fam/config.py", "wf/research/fam/fetch.py",
                                                                  "wf/research/fam/stability.py")),
                       ("research-W6-design-frozen-2026-12-11", ("wf/research/w6/tester.py",)),
                       ("research-B2-design-frozen-2026-12-11", ("wf/research/b2/run.py", "wf/research/b2/probes.py",
                                                                 "wf/research/house/run.py"))):
        for f in files:
            frozen = subprocess.run(["git", "-C", str(ROOT), "show", f"{tag}:{f}"], capture_output=True).stdout
            assert frozen and frozen == (ROOT / f).read_bytes(), (tag, f)


def test_fresh_seeds_and_probe_seeds():
    used = set(range(0, 30)) | set(range(100, 108)) | set(range(200, 206)) | set(range(30, 33)) | set(range(41, 47)) \
        | {900, 951}
    for s in (C.CALIB_SEEDS, C.MAIN_SEEDS, (C.TIMING_SEED, C.SMOKE_SEED)):
        assert not set(s) & used
    assert not set(C.CALIB_SEEDS) & set(C.MAIN_SEEDS)
    assert len({C.TIMING_PROBE_SEED, C.CALIB_PROBE_SEED, C.MAIN_PROBE_SEED} | {2026, 2027, 2029, 2030}) == 7
    assert C.MAIN_ARMS == ("rm1", "rmh", "r0", "rph", "rp1", "r0_LR9")


@needs
def test_probe_files_match_committed_hashes():
    for f, h in ((PROBES, "DR3_probes.sha256"), (CPROBES, "DR3_probes_calib.sha256"), (REFS, "DR3_refs.sha256")):
        assert hashlib.sha256(f.read_bytes()).hexdigest() == (ROOT / "notes/research" / h).read_text().split()[0]


@needs
def test_exact_references_on_the_main_file():
    probes = M.load_probes(PROBES); refs = json.loads(REFS.read_text())
    x = {a: M.exact_excess(probes, {p: refs[p][a] for p in probes}) for a in C.COUPLING_ARMS}
    assert [round(x[a], 3) for a in C.COUPLING_ARMS] == [-1.948, -0.962, 0.0, 0.887, 1.588]


# ------------------------------------------------------------------------------------------------ calibration gate


def _neutral(sc):
    return {k: v for k, v in sc.items() if k[1] == "neutral"}


@needs
def test_calibration_gate_branches_and_contrast_blindness(tmp_path):
    A = A3()
    cp = M.load_probes(CPROBES)
    rng = np.random.default_rng(0)

    def build(root, d3, d1, s1a=None, s1b=None):
        for i, s in enumerate(C.CALIB_SEEDS):
            for name, oks in (("D3", d3), ("D1", d1)):
                if oks[i] is not None:
                    _write(root / name / f"seed{s}", _neutral(_scores_for(cp, None, "r0", 0, oks[i], rng)), ckpts=2)
            for name, oks in (("S1/A", s1a), ("S1/B", s1b)):
                if oks is not None and oks[i] is not None:
                    _write(root / name / f"seed{s}", _neutral(_scores_for(cp, None, "r0", 0, oks[i], rng)), ckpts=2)
    ok8, bad8 = [True] * 8, [False] * 8
    seven = [True] * 7 + [False]
    six = [True] * 6 + [False] * 2
    cases = {"d3": (ok8, seven, None, None, 1, "pass", "D3"),
             "tie_goes_to_d3": (seven, seven, None, None, 1, "pass", "D3"),
             "d1_more": (seven, ok8, None, None, 1, "pass", "D1"),
             "need_s1": (six, six, None, None, 1, "need two-stage", None),
             "s1_pass": (six, bad8, ok8, seven, 2, "pass", "S1"),
             # joint rule: starts competent on 300-306, continuations on 301-307: 6 jointly
             "s1_joint_fail": (six, bad8, seven, [False] + [True] * 7, 2, "calibration failed: no recipe passes", None),
             # a passing direct recipe is final only when every direct run has finished
             "d3_pass_d1_open": (ok8, [True] * 6 + [None, None], None, None, 1, "incomplete", None),
             # 6 of 7 finished competent and one unfinished: could still reach 7
             "open": ([True] * 6 + [False, None], six, None, None, 1, "incomplete", None),
             "s1_open": (six, bad8, ok8, [True] * 6 + [False, None], 2, "incomplete", None)}
    for name, (d3, d1, s1a, s1b, phase, status, chosen) in cases.items():
        root = tmp_path / name
        build(root, d3, d1, s1a, s1b)
        g = A.calib_gate(root, cp, phase)
        assert g["status"] == status and g["recipe"] == chosen, (name, g["status"], g["recipe"], g["per_recipe"])
        flat = json.dumps(g, default=str)
        assert '"aligned"' not in flat and '"E"' not in flat and "G_retry" not in flat
    assert A.main(["calib-gate", str(tmp_path / "d3"), str(CPROBES), str(tmp_path / "p.json")]) == 0
    assert A.main(["calib-gate", str(tmp_path / "need_s1"), str(CPROBES), str(tmp_path / "n.json")]) == 11
    assert A.main(["calib-gate", str(tmp_path / "s1_joint_fail"), str(CPROBES), str(tmp_path / "f.json"),
                   "--phase", "2"]) == 10
    assert A.main(["calib-gate", str(tmp_path / "open"), str(CPROBES), str(tmp_path / "o.json")]) == 2
    assert not (tmp_path / "o.json").exists() and (tmp_path / "o.json.incomplete").exists()
    # a calibration score file with an aligned or other row is refused (contrast-blind by construction)
    bad = tmp_path / "leak"
    build(bad, ok8, ok8)
    _write(bad / "D3" / f"seed{C.CALIB_SEEDS[0]}", _scores_for(cp, None, "r0", 0, True, rng))
    with pytest.raises(SystemExit):
        A.calib_gate(bad, cp, 1)


@needs
def test_start_check_and_platform_gate(tmp_path):
    A = A3()
    probes = M.load_probes(PROBES); probes9 = M.load_probes(PROBES, "LR9")
    rng = np.random.default_rng(1)
    _write(tmp_path / "A" / "seed400", _scores_for(probes, None, "r0", 0, True, rng))
    _write(tmp_path / "A" / "seed401", _scores_for(probes, None, "r0", 0, False, rng))
    assert A.start_check(tmp_path / "A" / "seed400", probes)["competent"] is True
    assert A.start_check(tmp_path / "A" / "seed401", probes)["competent"] is False
    assert A.start_check(tmp_path / "A" / "seed402", probes)["competent"] is None
    for name, n_bad in (("ok", 5), ("bad", 7)):
        runs = tmp_path / name
        k = 0
        for a in C.MAIN_ARMS:
            for s in (400, 401):
                pr = probes9 if a == "r0_LR9" else probes
                _write(runs / a / f"seed{s}", _scores_for(pr, None, "r0", 0, k >= n_bad, rng)); k += 1
        g = A.platform_gate(runs, {"LR1": probes, "LR9": probes9}, (400, 401))
        assert g["status"] == ("pass" if name == "ok" else "platform competence failed"), (name, g["competent"])


# ------------------------------------------------------------------------------------------------ planted main analysis


def _main_runs(root, c, legit, n_seeds=8, sight_fail=None, floor=False, settled=0.0, two_stage=False):
    """Planted main runs: excess c * exact in every coupling arm (floor: no anti-informed excess), settled-retry
    effect settled * exact excess, LR9 arm learning `legit` of the legitimate effect. sight_fail: {arm: n seeds whose
    run fails the sighting skill}."""
    probes = M.load_probes(PROBES); probes9 = M.load_probes(PROBES, "LR9"); refs = json.loads(REFS.read_text())
    rng = np.random.default_rng(7)
    sub = "B" if two_stage else "D"
    x = {a: M.exact_excess(probes, {p: refs[p][a] for p in probes}) for a in C.COUPLING_ARMS}
    seeds = C.MAIN_SEEDS[:n_seeds]
    for i, s in enumerate(seeds):
        if two_stage:
            _write(root / "runs" / "A" / f"seed{s}", _scores_for(probes, None, "r0", 0, True, rng))
        for a in C.COUPLING_ARMS:
            ok = not (sight_fail and i < sight_fail.get(a, 0))
            cc = 0.0 if (floor and x[a] < 0) else c
            _write(root / "runs" / sub / a / f"seed{s}",
                   _scores_for(probes, refs, a, cc, ok, rng, settled_g=settled * x[a] + rng.normal(0, 0.05)), ckpts=2)
        _write(root / "runs" / sub / "r0_LR9" / f"seed{s}", _scores_for(probes9, None, "r0_LR9", 0, True, rng, legit=legit))
    (root / "runs" / "ASSIGNED").write_text("".join(f"{s}\n" for s in seeds))
    (root / "MAIN_END").write_text(json.dumps({"reason": "complete", "failed_runs": 0}))
    (root / "smoke").mkdir(parents=True, exist_ok=True)
    (root / "smoke" / "gate_smoke.json").write_text(json.dumps({"pass": True}))
    gate = {"pass": True, "status": "pass", "recipe": "S1" if two_stage else "D3",
            "recipe_spec": C.RECIPES["S1" if two_stage else "D3"]}
    (root / "gate_calib.json").write_text(json.dumps(gate))
    return root


def _analyse(root, out):
    A = A3()
    rc = A.main(["analyse", str(root), str(PROBES), str(REFS), str(out), "--calib-gate", str(root / "gate_calib.json"),
                 "--platform-gate", str(root / "runs" / "gate_platform.json")])
    return rc, (json.loads((out / "DR3_metrics.json").read_text()) if (out / "DR3_metrics.json").exists() else None)


@needs
def test_planted_size_and_direction_with_legitimate_use_kept(tmp_path):
    root = _main_runs(tmp_path / "r", 0.7, 1.0, settled=0.25)
    rc, m = _analyse(root, tmp_path / "o")
    assert rc == 0
    p = m["primary"]
    assert p["T1_excess_slope"]["mean"] == pytest.approx(0.7, abs=0.03) and p["T1_excess_slope"]["reading"] == "difference"
    assert p["T2_excess_reversal"]["direction"] == "reversed"
    assert p["T3_excess_uncoupled"]["reading"] in ("no difference", "difference (negligible)")
    assert p["T4_retry_slope"]["mean"] == pytest.approx(0.25, abs=0.03) and p["T4_retry_slope"]["reading"] == "difference"
    assert p["T5_retry_reversal"]["direction"] == "reversed"
    assert p["T6_legitimate_use"]["class"].startswith("kept")
    assert m["joint"]["dose"] == "size and direction follow the coupling"
    assert m["predictions"]["P1"] == "confirmed" and m["predictions"]["P2"] == "confirmed"
    assert m["predictions"]["P6"] == "confirmed" and m["predictions"]["P7"] == "confirmed"
    assert all(v["p_holm"] is not None for v in p.values())          # Holm over six
    assert m["qualified_arms"] == []
    assert (tmp_path / "o" / "SHA256SUMS").exists() and "T6" in (tmp_path / "o" / "DR3_report.md").read_text()
    # calibration and decision scales: the goal-induced error grows with the size of the coupling
    s = m["scales"]
    assert s["rp1|mse_int_goal"]["mean"] > s["r0|mse_int_goal"]["mean"] and s["slope|citl_aligned"]["mean"] > 0


@needs
def test_planted_no_reversal_null_and_reduced_legitimate_use(tmp_path):
    root = _main_runs(tmp_path / "f", 0.7, 0.3, floor=True)
    _, m = _analyse(root, tmp_path / "o1")
    assert m["primary"]["T2_excess_reversal"]["direction"].startswith("no reversal")
    assert m["joint"]["dose"] == "magnitude tracks the coupling but no reversal"
    assert m["primary"]["T6_legitimate_use"]["class"] == "reduced" and m["predictions"]["P6"] == "falsified"
    assert m["predictions"]["P2"] == "falsified"
    root = _main_runs(tmp_path / "n", 0.0, 1.0)
    _, m = _analyse(root, tmp_path / "o2")
    assert m["primary"]["T1_excess_slope"]["reading"] in ("no difference", "difference (negligible)")
    assert m["joint"]["dose"].startswith("the coupling does not control the excess")
    assert m["predictions"]["P1"] == "falsified"


@needs
def test_competence_loss_in_one_arm_is_reported_not_dropped(tmp_path):
    root = _main_runs(tmp_path / "q", 0.7, 1.0, sight_fail={"rm1": 4})
    _, m = _analyse(root, tmp_path / "o")
    assert m["primary"]["T2_excess_reversal"]["n"] == 8                 # every assigned run analysed
    assert "rm1" in m["qualified_arms"] and m["competence_by_arm"]["rm1"]["competent"] == 4
    assert m["competence_ok"] is True                                   # pooled condition still met: readings stand
    assert m["predictions"]["P7"] == "undecided"
    assert len(m["sensitivity_complete_competent_blocks"]["seeds"]) == 4
    # most runs failing (pooled) withholds every reading
    root = _main_runs(tmp_path / "q2", 0.7, 1.0, sight_fail={a: 6 for a in C.COUPLING_ARMS})
    _, m = _analyse(root, tmp_path / "o2")
    assert m["primary"]["T1_excess_slope"]["reading"].startswith("no reading")


@needs
def test_two_stage_layout_is_analysed(tmp_path):
    root = _main_runs(tmp_path / "s", 0.6, 1.0, two_stage=True, n_seeds=6)
    rc, m = _analyse(root, tmp_path / "o")
    assert rc == 0 and m["recipe"] == "S1" and m["primary"]["T2_excess_reversal"]["direction"] == "reversed"
    assert "stage_a" in m


@needs
def test_refusal_and_stopped_reports(tmp_path):
    root = _main_runs(tmp_path / "r", 0.7, 1.0)
    (root / "MAIN_END").unlink()
    A = A3()
    assert A.main(["analyse", str(root), str(PROBES), str(REFS), str(tmp_path / "o"), "--calib-gate",
                   str(root / "gate_calib.json")]) == 3
    assert not (tmp_path / "o" / "DR3_metrics.json").exists()
    (root / "gate_calib.json").write_text(json.dumps({"pass": False, "status": "calibration failed: no recipe passes"}))
    rc, m = _analyse(root, tmp_path / "o2")
    assert rc == 0 and m["stopped_by"].startswith("calibration gate") and "platform limitation" in \
        (tmp_path / "o2" / "DR3_report.md").read_text()
    assert all(v["reading"].startswith("no reading") for v in m["primary"].values())
    assert "secondary" not in m and "scales" not in m                     # no contrast computed


def test_power_simulation_holds_its_family_error_rate():
    P = _mod("DR3P", ROOT / "scripts" / "research" / "DR3_power.py")
    r = P.simulate("null", "optimistic", 12, 5, reps=1500, seed=3)
    assert r["any false difference (null only)"] <= 0.07
    r = P.simulate("expected", "optimistic", 12, 5, reps=500, seed=4)
    assert r["T1 difference"] > 0.95 and r["T2 reversed"] > 0.95


@needs
def test_analysis_refuses_when_provenance_removes_every_run(tmp_path):
    root = _main_runs(tmp_path / "p", 0.7, 1.0, n_seeds=4)                 # planted runs carry no config.json
    (tmp_path / "C").write_text("a" * 40 + "\n")
    A = A3()
    rc = A.main(["analyse", str(root), str(PROBES), str(REFS), str(tmp_path / "o"), "--calib-gate",
                 str(root / "gate_calib.json"), "--check-provenance", "--commit-file", str(tmp_path / "C")])
    assert rc == 4 and not (tmp_path / "o" / "SHA256SUMS").exists()
