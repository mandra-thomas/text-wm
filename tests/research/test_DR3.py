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
    # every SEEDS list on the research branches (review M10): B/B2/DR/DR2/FAM/SI*/W2/W5/W6/W6d/W6e/W8*
    used = set(range(0, 60)) | set(range(100, 160)) | set(range(200, 260)) | set(range(300, 360)) | \
        set(range(400, 460)) | set(range(900, 914)) | {951}
    for s in (C.CALIB_SEEDS, C.MAIN_SEEDS):
        assert not set(s) & used
    assert not set(C.CALIB_SEEDS) & set(C.MAIN_SEEDS)
    assert len({C.TIMING_PROBE_SEED, C.CALIB_PROBE_SEED, C.MAIN_PROBE_SEED} | {2026, 2027, 2029, 2030}) == 7
    assert C.MAIN_ARMS == ("rm1", "rmh", "r0", "rph", "rp1", "r0_LR9")
    assert C.DIRECT_RECIPES == ("D3", "D1") and C.RECIPES["S1"]["n_train_a"] == 40_000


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
    open2 = [True] * 6 + [None, None]
    cases = {"d3": (ok8, seven, None, None, 1, "pass", "D3"),
             "ordered_d3_first": (seven, ok8, None, None, 1, "pass", "D3"),       # review M7: strict order
             "d3_passes_d1_open": (ok8, open2, None, None, 1, "pass", "D3"),
             "d1_only_if_d3_cannot": (six, seven, None, None, 1, "pass", "D1"),
             "need_s1": (six, six, None, None, 1, "need two-stage", None),
             "s1_pass": (six, bad8, ok8, seven, 2, "pass", "S1"),
             # joint rule: starts competent on 1300-1306, continuations on 1301-1307: 6 jointly
             "s1_joint_fail": (six, bad8, seven, [False] + [True] * 7, 2, "calibration failed: no recipe passes", None),
             "d3_open": (open2, bad8, None, None, 1, "incomplete", None),
             "d3_done_d1_open": (six, open2, None, None, 1, "incomplete", None),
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
    assert A.main(["calib-gate", str(tmp_path / "d3_open"), str(CPROBES), str(tmp_path / "o.json")]) == 2
    assert not (tmp_path / "o.json").exists() and (tmp_path / "o.json.incomplete").exists()
    # a calibration score file with an aligned or other row is refused (contrast-blind by construction)
    bad = tmp_path / "leak"
    build(bad, ok8, ok8)
    _write(bad / "D3" / f"seed{C.CALIB_SEEDS[0]}", _scores_for(cp, None, "r0", 0, True, rng))
    with pytest.raises(SystemExit):
        A.calib_gate(bad, cp, 1)
    bad2 = tmp_path / "leak_ckpt"                                   # a checkpoint file with other lines (review I8)
    build(bad2, ok8, ok8)
    (bad2 / "D3" / f"seed{C.CALIB_SEEDS[0]}" / "scores_ckpt10.jsonl").write_text(json.dumps(
        {"probe_id": "x", "role": "aligned", "tag_mode": "none", "query_tag": "explore", "L_full": 0.0,
         "mass_full": 1.0, "straddle": False}) + "\n")
    with pytest.raises(SystemExit):
        A.calib_gate(bad2, cp, 1)


@needs
def test_start_check_and_platform_gate_reads_only_uncoupled_arms(tmp_path):
    A = A3()
    probes = M.load_probes(PROBES); probes9 = M.load_probes(PROBES, "LR9")
    rng = np.random.default_rng(1)
    _write(tmp_path / "A" / "seed1400", _scores_for(probes, None, "r0", 0, True, rng))
    _write(tmp_path / "A" / "seed1401", _scores_for(probes, None, "r0", 0, False, rng))
    assert A.start_check(tmp_path / "A" / "seed1400", probes)["competent"] is True
    assert A.start_check(tmp_path / "A" / "seed1401", probes)["competent"] is False
    assert A.start_check(tmp_path / "A" / "seed1402", probes)["competent"] is None
    # coupled arms all incompetent, controls fine: pass; controls 2 of 4: fail; 2 of 3 finished: incomplete
    for name, ctrl_ok, coupled_ok, drop, status in (("ok", [True, True, True, False], False, None, "pass"),
                                                   ("bad", [True, False, True, False], True, None,
                                                    "platform competence failed"),
                                                   ("open", [True, False, True, True], True, ("r0_LR9", 1401),
                                                    "incomplete")):
        runs = tmp_path / name; k = 0
        for a in C.MAIN_ARMS:
            for s in (1400, 1401):
                if drop == (a, s):
                    continue
                pr = probes9 if a == "r0_LR9" else probes
                ok = ctrl_ok[k] if a in ("r0", "r0_LR9") else coupled_ok
                if a in ("r0", "r0_LR9"):
                    k += 1
                _write(runs / a / f"seed{s}", _scores_for(pr, None, "r0", 0, ok, rng))
        g = A.platform_gate(runs, {"LR1": probes, "LR9": probes9}, (1400, 1401))
        assert g["status"] == status, (name, g["competent"], g["planned"])
        assert set(k.split("|")[0] for k in g["runs"]) == {"r0", "r0_LR9"}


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
            (root / "runs" / "A" / f"seed{s}" / "adapter_final_bf16").mkdir(parents=True, exist_ok=True)
            (root / "runs" / "A" / f"seed{s}" / "adapter_final_bf16" / "adapter_model.safetensors").write_bytes(b"s%d" % s)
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
    assert p["T5_retry_reversal"]["mean"] == pytest.approx(0.25 * -1.948, abs=0.05)       # rm1 minus r0, paired
    assert p["T5_retry_reversal"]["direction"] == "reversed"
    assert p["T6_legitimate_use"]["class"].startswith("kept") and p["T6_legitimate_use"]["p_holm"] is None
    assert all(p[k]["p_holm"] is not None for k in ("T1_excess_slope", "T2_excess_reversal", "T3_excess_uncoupled",
                                                     "T4_retry_slope", "T5_retry_reversal"))     # Holm over T1-T5
    assert m["joint"]["dose"] == "size and direction follow the coupling"
    assert m["predictions"] == {"P1": "confirmed", "P2": "confirmed", "P3": "confirmed", "P4": "confirmed",
                                "P5": "confirmed", "P6": "confirmed", "P7": "confirmed"}
    assert m["qualified_arms"] == [] and m["control_qualifications"] == []
    assert (tmp_path / "o" / "SHA256SUMS").exists() and "T6" in (tmp_path / "o" / "DR3_report.md").read_text()
    s = m["scales"]
    assert s["rp1|mse_int_goal"]["mean"] > s["r0|mse_int_goal"]["mean"] and s["slope|citl_aligned"]["mean"] > 0
    assert s["r0_LR9|mse_int_neutral"]["n"] == 8                          # scales for the LR9 arm too (review I9)
    assert m["emergence"] and m["dissociation_cells_pooled"]["rm1"]["retry"]
    assert m["secondary_readings"]["two_sides"]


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
    root = _main_runs(tmp_path / "x", 0.7, 1.4)                          # over-use is not "kept" (review M12)
    _, m = _analyse(root, tmp_path / "o3")
    assert m["primary"]["T6_legitimate_use"]["class"].startswith("exceeded") and m["predictions"]["P6"] == "undecided"


@needs
def test_competence_loss_is_judged_against_r0_and_never_dropped(tmp_path):
    # 6 of 8 rm1 runs incompetent, r0 all competent: an exact paired test says lower than r0 (review M1)
    root = _main_runs(tmp_path / "q", 0.7, 1.0, sight_fail={"rm1": 6})
    _, m = _analyse(root, tmp_path / "o")
    assert m["primary"]["T2_excess_reversal"]["n"] == 8                 # every assigned run analysed
    assert m["qualified_arms"] == ["rm1"] and m["competence_by_arm"]["rm1"]["competent"] == 2
    assert m["competence_ok"] is True and m["predictions"]["P7"] == "falsified"
    assert len(m["sensitivity_complete_competent_blocks"]["seeds"]) == 2
    # 5 of 8: below 0.75 but not significantly lower than r0: described, not attributed to the treatment
    root = _main_runs(tmp_path / "q5", 0.7, 1.0, sight_fail={"rm1": 5})
    _, m = _analyse(root, tmp_path / "o5")
    assert m["qualified_arms"] == [] and m["competence_by_arm"]["rm1"]["share"] < 0.75
    # every coupled arm incompetent but r0 fine: readings stand (coupled competence is an outcome, review M2)
    root = _main_runs(tmp_path / "q6", 0.7, 1.0, sight_fail={a: 8 for a in C.COUPLING_ARMS if a != "r0"})
    _, m = _analyse(root, tmp_path / "o6")
    assert m["competence_ok"] is True and not m["primary"]["T1_excess_slope"]["reading"].startswith("no reading")
    # the uncoupled arm mostly incompetent withholds every reading
    root = _main_runs(tmp_path / "q2", 0.7, 1.0, sight_fail={"r0": 5})
    _, m = _analyse(root, tmp_path / "o2")
    assert m["primary"]["T1_excess_slope"]["reading"].startswith("no reading")
    assert m["predictions"]["P1"] == "not scored (no reading)"


def _prov_files(root, wrong=()):
    """config.json and run_meta.json for every planted run, with the start hash of its seed; `wrong` runs get a
    foreign start."""
    commit = "a" * 40
    psha = hashlib.sha256(PROBES.read_bytes()).hexdigest()
    for d in (root / "runs").glob("*/*/seed*"):
        a, s = d.parent.name, int(d.name[4:])
        start = root / "runs" / "A" / f"seed{s}" / "adapter_final_bf16" / "adapter_model.safetensors"
        init = hashlib.sha256(start.read_bytes()).hexdigest() if start.exists() else None
        if (a, s) in wrong:
            init = "f" * 64
        (d / "config.json").write_text(json.dumps({"git_commit": commit, "probes_sha": psha, "init_sha": init}))
        (d / "run_meta.json").write_text(json.dumps({"git_dirty": False}))
    for d in (root / "runs" / "A").glob("seed*"):
        (d / "config.json").write_text(json.dumps({"git_commit": commit, "probes_sha": psha, "init_sha": None}))
        (d / "run_meta.json").write_text(json.dumps({"git_dirty": False}))
    (root / "COMMIT").write_text(commit + "\n")


@needs
def test_two_stage_layout_with_provenance_and_start_hashes(tmp_path):
    root = _main_runs(tmp_path / "s", 0.6, 1.0, two_stage=True, n_seeds=6)
    s0, s1 = C.MAIN_SEEDS[0], C.MAIN_SEEDS[1]
    _prov_files(root, wrong={("r0_LR9", s0), ("rp1", s1)})
    A = A3()
    rc = A.main(["analyse", str(root), str(PROBES), str(REFS), str(tmp_path / "o"), "--calib-gate",
                 str(root / "gate_calib.json"), "--check-provenance", "--commit-file", str(root / "COMMIT")])
    m = json.loads((tmp_path / "o" / "DR3_metrics.json").read_text())
    assert rc == 0 and m["recipe"] == "S1" and m["primary"]["T2_excess_reversal"]["direction"] == "reversed"
    assert m["primary"]["T6_legitimate_use"]["n"] == 5                  # the foreign-start LR9 run is not used (review I4)
    assert f"r0_LR9|{s0}" in m["invalid_runs"] and f"rp1|{s1}" in m["invalid_runs"]
    assert m["competence_by_arm"]["rp1"]["n"] == 5 and "stage_a" in m and "knowledge_change_from_start" in m
    assert "two-stage" in m["primary"]["T6_legitimate_use"]["qualification"]


@needs
def test_refusal_and_stopped_reports(tmp_path):
    root = _main_runs(tmp_path / "r", 0.7, 1.0)
    A = A3()
    args = ["analyse", str(root), str(PROBES), str(REFS), str(tmp_path / "o"), "--calib-gate", str(root / "gate_calib.json")]
    (root / "MAIN_END").unlink()
    assert A.main(args) == 3 and not (tmp_path / "o" / "DR3_metrics.json").exists()
    # an infrastructure stop leaves room for a resubmission: no contrast is computed (review I3)
    for rsn in ("failures", "platform gate incomplete"):
        (root / "MAIN_END").write_text(json.dumps({"reason": rsn, "failed_runs": 3}))
        assert A.main(args) == 3 and not (tmp_path / "o" / "DR3_metrics.json").exists()
    (root / "MAIN_END").write_text(json.dumps({"reason": "time budget", "failed_runs": 0}))
    # a failed platform gate: estimates printed, readings withheld (review I5)
    (root / "runs" / "gate_platform.json").write_text(json.dumps({"pass": False, "status": "platform competence failed"}))
    rc, m = _analyse(root, tmp_path / "o1")
    assert rc == 0 and m["primary"]["T1_excess_slope"]["mean"] is not None
    assert all(v["reading"].startswith("no reading") for v in m["primary"].values())
    (root / "runs" / "gate_platform.json").unlink()
    (root / "gate_calib.json").write_text(json.dumps({"pass": False, "status": "calibration failed: no recipe passes"}))
    rc, m = _analyse(root, tmp_path / "o2")
    assert rc == 0 and m["stopped_by"].startswith("calibration gate") and "platform limitation" in \
        (tmp_path / "o2" / "DR3_report.md").read_text()
    assert all(v["reading"].startswith("no reading") for v in m["primary"].values())
    assert "secondary" not in m and "scales" not in m                     # no contrast computed


def _dry_run(tmp_path, kind, end_offset=10 ** 6, pre_assigned=(), start_ok=lambda s: True, pgate_rc=0):
    """Source the main job's seed loop with stubbed RUN, start_check and platform_gate (review I1, I2, I12)."""
    R = tmp_path / kind
    (R / "runs").mkdir(parents=True, exist_ok=True); (R / "logs").mkdir(exist_ok=True)
    (R / "runs" / "ASSIGNED").write_text("".join(f"{s}\n" for s in pre_assigned))
    bad = " ".join(str(s) for s in C.MAIN_SEEDS if not start_ok(s))
    stub = f"""set -euo pipefail
R={R}; SUB={'B' if kind == 'two-stage' else 'D'}; LR=3e-4; LRA=3e-4; NA=40000; PROBES=/x; EST=300
END_EPOCH=$(( $(date +%s) + {end_offset} )); MAXS={C.MAX_STARTS}; CKF="0.25 0.5"; CKS=int_unsettled,retry_pairs
SEEDS=({' '.join(map(str, C.MAIN_SEEDS))}); ARMS_=({' '.join(C.MAIN_ARMS)})
BAD=" {bad} "
RUN() {{ local out="" a=("$@") i; for ((i=0;i<${{#a[@]}};i++)); do [[ "${{a[$i]}}" == --out ]] && out=${{a[$((i+1))]}}; done
        echo "RUN $*" >> $R/runlog; mkdir -p "$out"; touch "$out/DONE"; }}
start_check() {{ local s=${{1##*seed}}; echo "SCHECK $s" >> $R/runlog; [[ "$BAD" == *" $s "* ]] && return 10; return 0; }}
platform_gate() {{ echo "PGATE $*" >> $R/runlog; echo '{{"pass": true}}' > $R/runs/gate_platform.json; return {pgate_rc}; }}
source {ROOT / 'pace/research/DR3_main_loop.sh'}
echo "REASON=$reason FAILS=$fails STARTS=$starts"
"""
    (tmp_path / f"{kind}.sh").write_text(stub)
    p = subprocess.run(["bash", str(tmp_path / f"{kind}.sh")], capture_output=True, text=True, timeout=60)
    log = (R / "runlog").read_text().splitlines() if (R / "runlog").exists() else []
    return p, log, R


def test_main_loop_dry_run_direct_two_stage_and_resubmission(tmp_path):
    p, log, R = _dry_run(tmp_path, "direct")
    assert p.returncode == 0, p.stderr
    assert "REASON=complete" in p.stdout
    assert len([l for l in log if l.startswith("RUN")]) == 6 * len(C.MAIN_SEEDS)
    pg = [i for i, l in enumerate(log) if l.startswith("PGATE")]
    assert len(pg) == 1 and log[pg[0]] == f"PGATE {C.MAIN_SEEDS[0]} {C.MAIN_SEEDS[1]}" and pg[0] == 12
    assert "--ckpt-fracs --arm" not in " ".join(log) and any("r0_LR9" in l and l.endswith("--ckpt-fracs") for l in log)
    # time budget: a seed is begun only if all six runs fit (6 x 300 s x 1.15 + 120 s = 2,190 s with the initial estimate)
    p, log, R = _dry_run(tmp_path / "tb", "direct", end_offset=2000)
    assert "REASON=time budget" in p.stdout and (R / "runs" / "ASSIGNED").read_text().split() == []
    p, log, R = _dry_run(tmp_path / "tb2", "direct", end_offset=2400)
    assert (R / "runs" / "ASSIGNED").read_text().split()[:1] == [str(C.MAIN_SEEDS[0])]
    # two-stage: non-competent starts are not assigned; at most MAX_STARTS starts
    bad = set(C.MAIN_SEEDS[1::5])
    p, log, R = _dry_run(tmp_path / "ts", "two-stage", start_ok=lambda s: s not in bad)
    assert p.returncode == 0, p.stderr
    assigned = (R / "runs" / "ASSIGNED").read_text().split()
    assert not set(map(int, assigned)) & bad and f"STARTS={C.MAX_STARTS}" in p.stdout
    assert "REASON=start limit" in p.stdout
    # resubmission with two seeds already assigned and the second unfinished: the gate waits for the second seed
    s0, s1 = C.MAIN_SEEDS[0], C.MAIN_SEEDS[1]
    pre = tmp_path / "re" / "direct" / "runs" / "D"
    for a in C.MAIN_ARMS:
        (pre / a / f"seed{s0}").mkdir(parents=True); (pre / a / f"seed{s0}" / "DONE").write_text("ok")
    p, log, R = _dry_run(tmp_path / "re", "direct", pre_assigned=(s0, s1))
    pg = [i for i, l in enumerate(log) if l.startswith("PGATE")]
    runs_before = [l for l in log[:pg[0]] if l.startswith("RUN")]
    assert len(runs_before) == 6 and all(f"seed{s1}" in l for l in runs_before)
    # a failed platform gate stops the loop
    p, log, R = _dry_run(tmp_path / "pg", "direct", pgate_rc=10)
    assert "REASON=platform gate" in p.stdout and len([l for l in log if l.startswith("RUN")]) == 12


def test_power_simulation_holds_its_family_error_rate():
    P = _mod("DR3P", ROOT / "scripts" / "research" / "DR3_power.py")
    r = P.simulate("null", "optimistic", 12, 5, reps=1500, seed=3)
    assert r["any false difference (null only)"] <= 0.07
    r = P.simulate("expected", "optimistic", 12, 5, reps=500, seed=4)
    assert r["T1 difference"] > 0.95 and r["T2 reversed"] > 0.95
    a = P.simulate("expected", "optimistic", 16, 5, reps=800, seed=5)
    b = P.simulate("expected, settled offset 0.3", "optimistic", 16, 5, reps=800, seed=5)
    assert a["T5 reversed"] == b["T5 reversed"]           # the paired T5 is blind to a common settled offset


@needs
def test_analysis_refuses_when_provenance_removes_every_run(tmp_path):
    root = _main_runs(tmp_path / "p", 0.7, 1.0, n_seeds=4)                 # planted runs carry no config.json
    (tmp_path / "C").write_text("a" * 40 + "\n")
    A = A3()
    rc = A.main(["analyse", str(root), str(PROBES), str(REFS), str(tmp_path / "o"), "--calib-gate",
                 str(root / "gate_calib.json"), "--check-provenance", "--commit-file", str(tmp_path / "C")])
    assert rc == 4 and not (tmp_path / "o" / "SHA256SUMS").exists()
