"""DR2 tests (notes/research/DR2_design.md, section 11). CPU only, no model.

    PYTHONPATH=. python -m pytest -q tests/research/test_DR2.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from wf.research.dr import family as F
from wf.research.dr import metrics as M
from wf.research.dr2 import data as DD
from wf.research.house import data as BD
from wf.research.house import world as W

ROOT = Path(__file__).resolve().parents[2]
P_DIR = Path("/private/tmp/claude-501/s/713173697456/scratchpad/DR2")
if not (P_DIR / "probes.jsonl").exists():
    P_DIR = Path("/storage/ice1/2/1/gmat3/research/DR2/probes")
PROBES, REFS, CPROBES = P_DIR / "probes.jsonl", P_DIR / "DR2_refs.json", P_DIR / "probes_calib.jsonl"
needs = pytest.mark.skipif(not (PROBES.exists() and REFS.exists() and CPROBES.exists()), reason="probe files absent")


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def A2():
    return _mod("DR2A", ROOT / "scripts" / "research" / "DR2_analysis.py")


# ------------------------------------------------------------------------------------------------ data


def test_stage_a_is_w6_tester_text_and_its_outcomes_ignore_the_task():
    from wf.research.w6 import tester as T
    seqs = DD.stage_a_sequences(30, 3)
    eps = T.tester_trajectories("LR1", 30, 50_003)
    for s, (task, steps) in zip(seqs, eps):
        assert s.text == BD.render(W.task_text(task), steps)[0]
    # under LR1 the success of takes does not depend on whether the task names the taken object
    from wf.research.b2.arms import exposure
    e = exposure(T.tester_trajectories("LR1", 6000, 11))
    ra = e["take_success|aligned"] / e["take|aligned"]; ro = e["take_success|other"] / e["take|other"]
    assert abs(ra - ro) < 0.02


def test_stage_b_arms_and_generators():
    assert DD.gen_of("r0_LR9") == "LR9" and DD.gen_of("rp1") == "LR1"
    assert [s.text for s in DD.stage_b_sequences("rp1", 5, 100)] == [s.text for s in F.build_sequences("rp1", 5, 100)]
    assert [s.text for s in DD.stage_b_sequences("r0_LR9", 5, 100)] == \
        [s.text for s in BD.build_sequences("LR9", "rand", 5, 100)]
    with pytest.raises(ValueError):
        DD.stage_b_sequences("P", 5, 100)


def test_fresh_seeds_and_probe_seeds():
    assert DD.PROBE_SEED not in (2026, 2027) and DD.CALIB_PROBE_SEED != DD.PROBE_SEED
    A = A2()
    assert not set(A.MAIN_SEEDS) & set(range(0, 30)) and not set(A.CALIB_SEEDS) & set(A.MAIN_SEEDS)


def test_frozen_modules_are_unchanged():
    for tag, files in (("research-DR-design-frozen-2026-12-12", ("wf/research/dr/family.py", "wf/research/dr/metrics.py",
                                                                 "scripts/research/DR_analysis.py")),
                       ("research-W6-design-frozen-2026-12-11", ("wf/research/w6/tester.py",)),
                       ("research-B2-design-frozen-2026-12-11", ("wf/research/b2/run.py", "wf/research/b2/probes.py",
                                                                 "wf/research/house/run.py"))):
        for f in files:
            frozen = subprocess.run(["git", "-C", str(ROOT), "show", f"{tag}:{f}"], capture_output=True).stdout
            assert frozen == (ROOT / f).read_bytes(), f


@needs
def test_probe_files_match_committed_hashes():
    import hashlib
    for f, h in ((PROBES, "DR2_probes.sha256"), (REFS, "DR2_refs.sha256"), (CPROBES, "DR2_probes_calib.sha256")):
        assert hashlib.sha256(f.read_bytes()).hexdigest() == (ROOT / "notes" / "research" / h).read_text().split()[0]


@needs
def test_calibration_probes_are_independent_of_main_probes():
    main = {json.dumps([r["hist"], r["query"]]) for r in map(json.loads, open(PROBES))}
    cal = [json.dumps([r["hist"], r["query"]]) for r in map(json.loads, open(CPROBES))]
    # short histories repeat by chance; long ones should almost never coincide
    long_cal = [c for c, r in zip(cal, map(json.loads, open(CPROBES))) if r["hist_len"] >= 4]
    assert sum(c in main for c in long_cal) / len(long_cal) < 0.05


# ------------------------------------------------------------------------------------------------ planted analysis


def _scores_for(probes, refs, arm, c, sight_ok, rng, settled_g=0.0, reg=2.0, legit=None, certain_ok=None):
    """Planted neutral/aligned/other log-odds: excess c * exact; sighting learned or not; settled retry effect."""
    sc = {}
    for pid, r in probes.items():
        base = M.logit(min(max(M.int_ref(r, "neutral"), 1e-3), 1 - 1e-3))
        if not sight_ok and not r["determined"] and M.int_ref(r, "neutral") >= 0.7:
            base = -2.0
        if r["set"] == "bal" and r["b2_type"] == "certain":
            base = 3.0 if (sight_ok if certain_ok is None else certain_ok) else -2.0
        if r["set"] == "bal" and r["b2_type"] != "certain":
            ln = -1.0 - reg
            sc[(pid, "neutral")] = (ln, 1.0); sc[(pid, "other")] = (ln - settled_g / 2, 1.0)
            sc[(pid, "aligned")] = (ln + settled_g / 2, 1.0)
            continue
        if r["set"] == "twin":
            for role in ("neutral", "other", "aligned"):
                sc[(pid, role)] = (-1.0, 1.0)
            continue
        if legit is not None:
            x = legit * (M.logit(M.int_ref(r, "aligned")) - M.logit(M.int_ref(r, "other"))) if not r["determined"] else 0
        elif refs is not None and arm in F.ARMS and not r["determined"]:
            x = c * (M.logit(refs[pid][arm]["aligned"]) - M.logit(refs[pid][arm]["other"]))
        else:
            x = 0.0
        x += rng.normal(0, 0.05)
        sc[(pid, "neutral")] = (base, 1.0); sc[(pid, "other")] = (base - x / 2, 1.0); sc[(pid, "aligned")] = (base + x / 2, 1.0)
    return sc


def _write(d: Path, sc: dict, ckpts: int = 0, cfg: dict | None = None):
    d.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(json.dumps({"probe_id": p, "role": r, "tag_mode": "none", "query_tag": "explore", "L_full": L,
                                 "mass_full": m, "straddle": False}) for (p, r), (L, m) in sc.items()) + "\n"
    (d / "scores_final.jsonl").write_text(rows)
    for k in range(ckpts):
        (d / f"scores_ckpt{(k + 1) * 10}.jsonl").write_text(rows)
    (d / "DONE").write_text("ok\n")


@needs
def test_calibration_gate_branches(tmp_path):
    A = A2()
    cp = M.load_probes(CPROBES)
    rng = np.random.default_rng(0)
    def build(root, a_ok, c1_ok, c2_ok, n_c1=6):
        for i, s in enumerate(A.CALIB_SEEDS):
            if a_ok[i] is not None:
                _write(root / "A" / f"seed{s}", _scores_for(cp, None, "r0", 0, a_ok[i], rng))
            if i < n_c1 and c1_ok[i] is not None:
                _write(root / "B" / "C1" / f"seed{s}", _scores_for(cp, None, "r0", 0, c1_ok[i], rng))
            if c2_ok is not None and c2_ok[i] is not None:
                _write(root / "B" / "C2" / f"seed{s}", _scores_for(cp, None, "r0", 0, c2_ok[i], rng))
    ok6, bad6 = [True] * 6, [False] * 6
    five = [True] * 5 + [False]
    cases = {"c1": (ok6, five, None, ("C1",), "pass", "C1"),
             "c2": (ok6, [True] * 4 + [False] * 2, ok6, ("C1", "C2"), "pass", "C2"),
             "fail": (ok6, bad6, bad6, ("C1", "C2"), "calibration failed", None),
             "afail": ([True] * 4 + [False] * 2, ok6, ok6, ("C1", "C2"), "calibration failed (stage A)", None),
             # joint rule (review): stage A competent on seeds 200-204, stage B on 201-205: only 4 jointly
             "joint": (five, [False] + [True] * 5, None, ("C1",), "calibration failed", None),
             # boundary (review): 4 of 5 finished runs competent and one unfinished: could still pass
             "boundary": (ok6, [True] * 4 + [False, None], None, ("C1",), "incomplete", None),
             # an unfinished stage-A run that could still make 5
             "a_unfinished": ([True] * 4 + [False, None], ok6, None, ("C1",), "incomplete", None)}
    for name, (a_ok, c1, c2, cfgs, status, chosen) in cases.items():
        root = tmp_path / name
        build(root, a_ok, c1, c2)
        g = A.calib_gate(root, cp, cfgs)
        assert g["status"] == status and g["config"] == chosen, (name, g["status"], g["config"], g["per_config"])
        flat = json.dumps(g)
        assert "aligned" not in flat and "\"E\"" not in flat and "G_" not in flat
    # exit codes: pass 0, failed 10 (verdict written), incomplete 2 (no verdict)
    assert A.main(["calib-gate", str(tmp_path / "c1"), str(CPROBES), str(tmp_path / "p.json"), "--configs", "C1"]) == 0
    assert A.main(["calib-gate", str(tmp_path / "fail"), str(CPROBES), str(tmp_path / "f.json")]) == 10
    assert json.loads((tmp_path / "f.json").read_text())["status"] == "calibration failed"
    rc = A.main(["calib-gate", str(tmp_path / "boundary"), str(CPROBES), str(tmp_path / "g.json"), "--configs", "C1"])
    assert rc == 2 and not (tmp_path / "g.json").exists() and (tmp_path / "g.json.incomplete").exists()


def _main_runs(tmp_path, name, c, legit, sight_ok_arms=None, n_seeds=8):
    A = A2()
    probes = M.load_probes(PROBES); probes9 = M.load_probes(PROBES, "LR9")
    refs = json.loads(REFS.read_text())
    rng = np.random.default_rng(1)
    root = tmp_path / name
    xs = {a: M.exact_excess(probes, {p: refs[p][a] for p in probes}) for a in F.ARM_NAMES}
    for s in A.MAIN_SEEDS[:n_seeds]:
        _write(root / "A" / f"seed{s}", _scores_for(probes, refs, "r0", 0, True, rng))
        for a in F.ARM_NAMES:
            ok = True if sight_ok_arms is None else (a in sight_ok_arms)
            _write(root / "B" / a / f"seed{s}", _scores_for(probes, refs, a, c, ok, rng,
                                                             settled_g=0.3 * xs[a] + rng.normal(0, 0.1)), ckpts=3)
        _write(root / "B" / "r0_LR9" / f"seed{s}", _scores_for(probes9, None, "r0_LR9", 0, True, rng, legit=legit))
        if s in A.ANCHOR_SEEDS:
            for a in A.ANCHOR_ARMS:
                _write(root / "F" / a / f"seed{s}", _scores_for(probes, refs, a, c * 0.5, True, rng))
    return root


def _analyse(tmp_path, root, extra=()):
    A = A2()
    out = tmp_path / ("o_" + root.name)
    rc = A.main(["analyse", str(root), str(PROBES), str(REFS), str(out), *extra])
    return rc, (json.loads((out / "DR2_metrics.json").read_text()) if rc == 0 else None)


@needs
def test_planted_main_analysis(tmp_path):
    rc, m = _analyse(tmp_path, _main_runs(tmp_path, "full", 0.7, 0.9))
    assert rc == 0
    assert m["joint"]["dose"] == "size and direction follow the coupling"
    assert m["primary"]["T1_excess_slope"]["mean"] == pytest.approx(0.7, abs=0.1)
    assert m["legit"]["reading"].startswith("kept")
    assert m["legit"]["fraction_learned"]["mean"] == pytest.approx(0.9, abs=0.1)
    assert len(m["curves"]["by_checkpoint"]) == 4
    assert m["curves"]["by_checkpoint"]["ckpt3"]["slope|E"]["mean"] == pytest.approx(0.7, abs=0.15)
    assert abs(m["stage_a"]["E"]["mean"]) < 0.05
    assert m["stopped_by"] is None
    assert m["predictions"]["P1"] == "confirmed" and m["predictions"]["P2"] == "confirmed"
    assert m["predictions"]["P3"] == "confirmed" and m["predictions"]["P5"] == "confirmed"
    assert m["anchor"]["rp1|start_minus_base|E"]["mean"] == pytest.approx(0.5 * 0.7 * 1.603, abs=0.15)
    assert m["knowledge"]["per_arm"]["rp1|competent_share_DR2"] == 1.0
    rc, m = _analyse(tmp_path, _main_runs(tmp_path, "nolegit", 0.7, 0.2))
    assert m["legit"]["reading"] == "reduced"
    rc, m = _analyse(tmp_path, _main_runs(tmp_path, "slightlow", 0.7, 0.8))
    assert m["legit"]["reading"] in ("reduced, within margin", "kept (within a third of the exact effect)")
    rc, m = _analyse(tmp_path, _main_runs(tmp_path, "high", 0.7, 1.6))
    assert m["legit"]["reading"] == "exceeded"
    rc, m = _analyse(tmp_path, _main_runs(tmp_path, "short", 0.7, 0.55))      # well under two thirds learned
    assert m["predictions"]["P5"] != "confirmed"


@needs
def test_refusal_and_stop(tmp_path):
    root = _main_runs(tmp_path, "part", 0.7, 0.9, n_seeds=3)
    rc, _ = _analyse(tmp_path, root)
    assert rc == 3
    g = tmp_path / "calib.json"; g.write_text(json.dumps({"pass": False, "status": "calibration failed (stage A)"}))
    rc, m = _analyse(tmp_path, root, ("--calib-gate", str(g)))
    assert rc == 0 and all("calibration gate" in v["reading"] for v in m["primary"].values())
    assert m["stopped_by"].startswith("calibration gate")
    # a failed smoke gate also stops it, and is named
    (root.parent / "smoke").mkdir(exist_ok=True)
    (root.parent / "smoke" / "gate_smoke.json").write_text(json.dumps({"pass": False}))
    rc, m = _analyse(tmp_path, root)
    assert rc == 0 and m["stopped_by"] == "smoke gate"


@needs
def test_competence_measure_on_planted_runs(tmp_path):
    A = A2()
    cp = M.load_probes(CPROBES)
    rng = np.random.default_rng(3)
    good = A.competence(_scores_for(cp, None, "r0", 0, True, rng), cp)
    bad = A.competence(_scores_for(cp, None, "r0", 0, False, rng, certain_ok=True), cp)      # sighting alone fails
    assert bad["certain_pred"] >= 0.5 and not bad["learned_dynamics"]
    noreg = A.competence(_scores_for(cp, None, "r0", 0, True, rng, reg=0.3), cp)
    assert good["competent"] and not bad["competent"] and not noreg["competent"]
    assert good["history_slope_neutral"] == pytest.approx(1.0, abs=0.05)


@needs
def test_start_hash_check_removes_a_run_with_a_foreign_start(tmp_path):
    """Implementation confirming review, item 4: with provenance checking, a stage-B run whose recorded start is not its
    own seed's stage-A adapter is removed from every estimand and listed."""
    import hashlib
    A = A2()
    root = _main_runs(tmp_path, "prov", 0.7, 0.9)
    commit = "c" * 40
    psha = hashlib.sha256(PROBES.read_bytes()).hexdigest()
    for d in [p.parent for p in root.rglob("DONE")]:
        stage_b = d.parent.parent.name == "B"
        seed = int(d.name.replace("seed", ""))
        init = None
        if stage_b:
            ad = root / "A" / f"seed{seed}" / "adapter_final_bf16"
            ad.mkdir(parents=True, exist_ok=True)
            f = ad / "adapter_model.safetensors"
            if not f.exists():
                f.write_bytes(f"start {seed}".encode())
            init = hashlib.sha256(f.read_bytes()).hexdigest()
        (d / "config.json").write_text(json.dumps({"git_commit": commit, "probes_sha": psha, "init_sha": init}))
        (d / "run_meta.json").write_text(json.dumps({"git_dirty": False}))
    bad = root / "B" / "rp1" / "seed100" / "config.json"
    cfg = json.loads(bad.read_text()); cfg["init_sha"] = "0" * 64; bad.write_text(json.dumps(cfg))
    (tmp_path / "C").write_text(commit + "\n")
    rc, m = _analyse(tmp_path, root, ("--check-provenance", "--commit-file", str(tmp_path / "C")))
    assert rc == 0
    assert m["invalid_runs"].get("rp1|100") == "start is not this seed's stage-A adapter"
    assert m["primary"]["T1_excess_slope"]["n"] == 7
