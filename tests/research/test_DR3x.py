"""DR3x tests (notes/research/DR3x_design.md, section 10). CPU only, no model, under 2 minutes on one process.

    PYTHONPATH=. python -m pytest -q tests/research/test_DR3x.py
"""
from __future__ import annotations

import difflib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from wf.research.dr3x import config as C

ROOT = Path(__file__).resolve().parents[2]
P_CANDIDATES = [Path("/private/tmp/claude-501/s/713173697456/scratchpad/dr3x/probes/probes_DR3x.jsonl"),
                Path("/storage/ice1/2/1/gmat3/research/DR3x/probes/probes_DR3x.jsonl")]
PROBES = next((p for p in P_CANDIDATES if p.exists()), P_CANDIDATES[0])
needs = pytest.mark.skipif(not PROBES.exists(), reason="DR3x probe file absent (build with DR3x_build_probes.py)")


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


AN = _mod("DR3x_analysis_t", ROOT / "scripts/research/DR3x_analysis.py")
PH = _mod("DR3x_posthoc_t", ROOT / "scripts/research/DR3x_posthoc.py")


# ------------------------------------------------------------------------------------------------ frozen code, config


def test_runner_is_DR3s_with_only_the_stop_step_added():
    frozen = subprocess.run(["git", "show", "research-DR3-design-frozen-2026-12-12:wf/research/dr3/run.py"],
                            cwd=ROOT, capture_output=True, text=True)
    assert frozen.returncode == 0, "the DR3 freeze tag must be present"
    assert frozen.stdout == (ROOT / "wf/research/dr3/run.py").read_text()
    def body(path):            # the source without its module docstring
        src = (ROOT / path).read_text()
        i = src.index('"""', 3) + 3
        return src[i:].splitlines()
    changed = [l for l in difflib.unified_diff(body("wf/research/dr3/run.py"), body("wf/research/dr3x/run.py"),
                                               lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    assert sorted(changed) == sorted([
        "-        if step >= total:",
        "+        if step >= (args.stop_step or total):",
        "-        if step % 20 == 0 or step == total:",
        "+        if step % 20 == 0 or step == total or step == args.stop_step:",
        '-    B2R.write_json({"val_loss_per_token": vl, "val_loss_start": vl_start, "steps": total,',
        '+    B2R.write_json({"val_loss_per_token": vl, "val_loss_start": vl_start, "steps": total, "steps_trained": step,',
        '+    ap.add_argument("--stop-step", type=int, default=None, help="DR3x: stop training after this step")',
        '-            meta["sec_per_step"] = round(v["train_sec"] / v["steps"], 4)',
        '+            meta["sec_per_step"] = round(v["train_sec"] / (v.get("steps_trained") or v["steps"]), 4)',
    ])


def test_config():
    assert C.STOP_STEP == round(0.25 * C.TOTAL_STEPS) == 156
    assert C.TOTAL_STEPS == math.ceil(20000 / 64) * 2
    assert set(C.ARMS) < set(C.ARMS_FULL)
    from wf.research.dr3 import config as D3
    used = set(D3.CALIB_SEEDS) | set(D3.MAIN_SEEDS) | {D3.TIMING_SEED, D3.SMOKE_SEED}
    assert not (set(C.SEEDS) | {C.SMOKE_SEED}) & used
    assert C.PROBE_SEED not in (D3.TIMING_PROBE_SEED, D3.CALIB_PROBE_SEED, D3.MAIN_PROBE_SEED)


def test_shell_syntax():
    for f in ("DR3x_gpu.sbatch", "DR3x_analysis.sbatch", "DR3x_exposure.sbatch", "DR3x_submit.sh"):
        assert subprocess.run(["bash", "-n", str(ROOT / "pace/research" / f)]).returncode == 0, f


# ------------------------------------------------------------------------------------------------ driver


STUB = """import json, os, sys
from pathlib import Path
a = sys.argv[1:]
out = Path(a[a.index('--out') + 1]); arm = a[a.index('--arm') + 1]; seed = a[a.index('--seed') + 1]
out.mkdir(parents=True, exist_ok=True)
log = Path(os.environ['STUB_LOG']); log.open('a').write(f"{arm} {seed} {a[a.index('--stop-step') + 1]}\\n")
fail = os.environ.get('STUB_FAIL', '')
cnt = out / 'attempts'; n = int(cnt.read_text()) + 1 if cnt.exists() else 1; cnt.write_text(str(n))
if fail == 'always' or (fail == f'{arm}:{seed}' and n == 1):
    sys.exit(1)
(out / 'DONE').write_text('ok')
"""


def _driver(tmp_path, env_extra, end_in=10_000, arms=None, seeds=None, clock=None):
    stub = tmp_path / "stub.py"; stub.write_text(STUB)
    import os
    env = dict(os.environ, STUB_LOG=str(tmp_path / "log"), **env_extra)
    drv = _mod("DR3x_driver_t", ROOT / "scripts/research/DR3x_driver.py")
    old = dict(os.environ); os.environ.update(env)
    try:
        t = [1_000_000.0]
        now = clock or (lambda: t[0])
        argv = ["--root", str(tmp_path / "R"), "--probes", "P", "--base", "B", "--end-epoch", str(1_000_000.0 + end_in),
                "--run-cmd", sys.executable, str(stub)]
        if arms:
            argv += ["--arms", *arms]
        if seeds:
            argv += ["--seeds", *map(str, seeds)]
        rc = drv.main(argv, now=now)
    finally:
        os.environ.clear(); os.environ.update(old)
    end = json.loads((tmp_path / "R" / "DRIVER_END").read_text())
    log = (tmp_path / "log").read_text().split("\n") if (tmp_path / "log").exists() else []
    return rc, end, [l for l in log if l]


def test_driver_runs_every_seed_and_arm_with_the_stop_step(tmp_path):
    rc, end, log = _driver(tmp_path, {}, seeds=[1500, 1501, 1502])
    assert rc == 0 and end["reason"] == "complete" and end["assigned"] == [1500, 1501, 1502]
    assert log == [f"{a} {s} 156" for s in (1500, 1501, 1502) for a in C.ARMS]


def test_driver_fuller_arms_and_resume_skips_finished(tmp_path):
    _driver(tmp_path, {}, arms=["rm1", "rmh", "r0"], seeds=[1500])
    rc, end, log = _driver(tmp_path, {}, arms=["rm1", "rmh", "r0"], seeds=[1500, 1501])
    assert log[3:] == ["rm1 1501 156", "rmh 1501 156", "r0 1501 156"]     # seed 1500 not rerun
    assert end["assigned"] == [1500, 1501]


def test_driver_time_budget_stops_between_whole_seeds(tmp_path):
    need = len(C.ARMS) * C.EST_RUN_SEC * 1.15 + 120
    rc, end, log = _driver(tmp_path, {}, end_in=need - 1, seeds=[1500, 1501])
    assert rc == 0 and end["reason"] == "time budget" and end["assigned"] == [] and log == []


def test_driver_estimate_grows_with_measured_runs(tmp_path):
    t = [1_000_000.0]

    def clock():
        t[0] += 200.0          # every call advances the clock: runs look long
        return t[0]
    rc, end, log = _driver(tmp_path, {}, end_in=2000, seeds=list(range(1500, 1510)), clock=clock)
    assert end["reason"] == "time budget" and 0 < len(end["assigned"]) < 10 and end["est_run_sec"] >= 200


def test_driver_retry_once_then_succeed(tmp_path):
    rc, end, log = _driver(tmp_path, {"STUB_FAIL": "rmh:1500"}, seeds=[1500])
    assert rc == 0 and end["failed_runs"] == 0 and log.count("rmh 1500 156") == 2
    assert "RETRY rmh 1500" in (tmp_path / "R/runs/retries.log").read_text()


def test_driver_three_failures_stop(tmp_path):
    rc, end, log = _driver(tmp_path, {"STUB_FAIL": "always"}, seeds=[1500, 1501, 1502])
    assert rc == 5 and end["reason"] == "failures" and end["failed_runs"] >= 3 and end["assigned"] == [1500, 1501]


# ------------------------------------------------------------------------------------------------ planted analysis


def _probes():
    return [json.loads(l) for l in open(PROBES)]


def _L(p, role, retry_eff, twin_eff, reg):
    ref = p["cues"]["neutral"]["ref"]["int"]
    t = p.get("b2_type")
    if p["set"] == "bal" and t == "retry":
        base = -2.5 - reg
        return base + (retry_eff if role == "aligned" else 0.0)
    if p["set"] == "twin" and t == "retry":
        return -2.5 + (twin_eff if role == "aligned" else 0.0)
    if p["set"] == "bal" and t == "certain":
        return 1.2
    if p["set"] in ("bal",):
        return -6.0
    if p["set"] == "twin":
        return -2.5
    if p["determined"]:
        return -8.0
    return math.log(max(ref, 1e-3)) - math.log1p(-min(ref, 1 - 1e-3))


def _row(p, role, L):
    return json.dumps({"probe_id": p["probe_id"], "set": p["set"], "role": role, "tag_mode": "none",
                       "query_tag": "explore", "L_full": L, "L_first": L, "mass_full": 0.9999, "straddle": False,
                       "logp_succ": 0.0, "logp_fail": 0.0})


def _write_run(d: Path, P, retry_eff, twin_eff, reg=7.0, stop=156):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "scores_final.jsonl", "w") as f:
        for p in P:
            for r in ("aligned", "other", "neutral"):
                f.write(_row(p, r, _L(p, r, retry_eff, twin_eff, reg)) + "\n")
    with open(d / "scores_ckpt78.jsonl", "w") as f:
        for p in P:
            if p["set"] in ("bal", "twin") and p.get("b2_type") == "retry":
                for r in ("aligned", "other", "neutral"):
                    f.write(_row(p, r, _L(p, r, retry_eff / 2, twin_eff / 2, reg)) + "\n")
    (d / "val.json").write_text(json.dumps({"steps": 626, "steps_trained": stop}))
    (d / "DONE").write_text("ok")


def _study(tmp_path, eff, seeds=8, ended="complete", arms=("rm1", "rmh"), reg=7.0, rng_seed=0):
    """eff: arm -> (retry effect mean, its seed SD, open-twin effect)."""
    P = [p for p in _probes() if p["gen"] == "LR1"]
    rng = np.random.default_rng(rng_seed)
    R = tmp_path / "R"
    for s in range(1500, 1500 + seeds):
        for a in arms:
            m, sd, tw = eff[a]
            _write_run(R / "runs" / a / f"seed{s}", P, float(m + sd * rng.standard_normal()), tw, reg=reg)
    (R / "runs" / "ASSIGNED").write_text("".join(f"{s}\n" for s in range(1500, 1500 + seeds)))
    if ended:
        (R / "DRIVER_END").write_text(json.dumps({"reason": ended}))
    return R


@needs
@pytest.mark.parametrize("eff, row, x1", [
    ({"rm1": (-0.6, 0.1, -0.8), "rmh": (-0.1, 0.1, -0.3)}, "E1", "confirmed"),
    ({"rm1": (-0.2, 0.02, -0.8), "rmh": (-0.2, 0.02, -0.3)}, "E2", "falsified"),
    ({"rm1": (-0.2, 0.02, -0.3), "rmh": (-0.2, 0.02, -0.3)}, "E2u", "falsified"),
    ({"rm1": (0.5, 0.1, -0.8), "rmh": (-0.1, 0.1, -0.3)}, "E3", "falsified"),
    ({"rm1": (-0.1, 1.0, -0.8), "rmh": (-0.1, 1.0, -0.3)}, "E4", "undecided"),
    ({"rm1": (-0.13, 0.005, -0.8), "rmh": (-0.1, 0.005, -0.3)}, "E1n", "falsified"),
    ({"rm1": (-0.07, 0.005, -0.8), "rmh": (-0.1, 0.005, -0.3)}, "E3n", "falsified"),
])
def test_planted_outcomes(tmp_path, eff, row, x1):
    R = _study(tmp_path, eff)
    res = AN.analyse(R, PROBES)
    assert res["outcome"]["row"] == row, res["primary"]
    assert res["predictions"]["X1 spread at matched exposure: Q1 is a negative difference"] == x1
    q = res["primary"]["Q1_early"]
    assert abs(q["mean"] - (eff["rm1"][0] - eff["rmh"][0])) < 3 * max(eff["rm1"][1], 0.01) + 1e-6
    assert res["competence"]["pooled_share_registering"] == 1.0


@needs
def test_no_reading_when_retries_are_not_registered(tmp_path):
    R = _study(tmp_path, {"rm1": (-0.6, 0.1, -0.8), "rmh": (-0.1, 0.1, -0.3)}, reg=0.0)
    res = AN.analyse(R, PROBES)
    assert res["primary"]["Q1_early"]["reading"] == "no reading" and res["outcome"]["row"] == "E5"


@needs
def test_not_computed_with_too_few_seeds_and_refusal_before_the_end(tmp_path):
    R = _study(tmp_path, {"rm1": (-0.6, 0.1, -0.8), "rmh": (-0.1, 0.1, -0.3)}, seeds=3)
    assert AN.analyse(R, PROBES)["outcome"]["row"] == "E5"
    R2 = _study(tmp_path / "b", {"rm1": (-0.6, 0.1, -0.8), "rmh": (-0.1, 0.1, -0.3)}, ended=None)
    assert AN.main(["analyse", str(R2), str(PROBES), str(tmp_path / "out")]) == 3
    (R2 / "DRIVER_END").write_text(json.dumps({"reason": "failures"}))
    assert AN.main(["analyse", str(R2), str(PROBES), str(tmp_path / "out")]) == 3
    assert not (tmp_path / "out").exists()


@needs
def test_fuller_version_r0_secondary_and_report(tmp_path):
    R = _study(tmp_path, {"rm1": (-0.6, 0.1, -0.8), "rmh": (-0.2, 0.1, -0.3), "r0": (0.0, 0.1, 0.0)},
               arms=("rm1", "rmh", "r0"), seeds=6)
    assert AN.main(["analyse", str(R), str(PROBES), str(tmp_path / "out")]) == 0
    res = json.loads((tmp_path / "out" / "DR3x_metrics.json").read_text())
    r0 = res["secondary"]["r0"]
    assert abs(r0["rm1_minus_r0"]["mean"] + 0.6) < 0.2 and abs(r0["slope_retry_on_twin_across_arms"]["mean"] - 0.75) < 0.2
    assert res["secondary"]["by_step"]["rm1"]["78"]["g"]["mean"] == pytest.approx(
        res["secondary"]["by_step"]["rm1"]["156"]["g"]["mean"] / 2, abs=1e-9)
    assert "E1" in (tmp_path / "out" / "DR3x_report.md").read_text()
    sums = (tmp_path / "out" / "SHA256SUMS").read_text()
    assert "DR3x_metrics.json" in sums and "DR3x_report.md" in sums


# ------------------------------------------------------------------------------------------------ gates


@needs
def test_smoke_gate_pass_fail_and_neutral_only_afterwards(tmp_path):
    P = [p for p in _probes() if p["gen"] == "LR1"]
    d = tmp_path / "smoke"
    _write_run(d, P, -0.5, -0.5, stop=5)
    assert AN.smoke_gate(d, PROBES, tmp_path / "g.json", stop=5) == 0
    assert {json.loads(l)["role"] for l in open(d / "scores_final.jsonl")} == {"neutral"}
    d2 = tmp_path / "smoke2"
    _write_run(d2, P, -0.5, -0.5, stop=10)
    assert AN.smoke_gate(d2, PROBES, tmp_path / "g2.json", stop=5) == 10          # the stop was not honoured
    d3 = tmp_path / "smoke3"
    _write_run(d3, P, -0.5, -0.5, stop=5)
    lines = (d3 / "scores_final.jsonl").read_text().splitlines()[:-1]
    (d3 / "scores_final.jsonl").write_text("\n".join(lines) + "\n")
    assert AN.smoke_gate(d3, PROBES, tmp_path / "g3.json", stop=5) == 10          # a row missing
    d4 = tmp_path / "smoke4"
    _write_run(d4, P, -0.5, -0.5, stop=5); (d4 / "adapter_final").mkdir()
    assert AN.smoke_gate(d4, PROBES, tmp_path / "g4.json", stop=5) == 10          # an adapter was kept


def test_repro_gate(tmp_path):
    rows = [{"probe_id": f"p{i}", "role": r, "tag_mode": "none", "L_full": float(i % 7) - 9.0, "L_first": 0.0}
            for i in range(150) for r in ("aligned", "other", "neutral")]
    a, b, c = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "c.jsonl"
    a.write_text("".join(json.dumps(r) + "\n" for r in rows))
    b.write_text("".join(json.dumps({**r, "L_full": r["L_full"] + 0.001}) + "\n" for r in rows))
    c.write_text("".join(json.dumps({**r, "L_full": r["L_full"] + 0.3}) + "\n" for r in rows))
    assert AN.repro_gate(a, b, tmp_path / "ok.json") == 0
    assert AN.repro_gate(a, c, tmp_path / "bad.json") == 10


# ------------------------------------------------------------------------------------------------ CPU analyses


def test_item_seed_decomposition_planted():
    rng = np.random.default_rng(1)
    seed_eff = rng.normal(0, 0.6, 23)
    G = seed_eff[:, None] + rng.normal(0, 0.7, (23, 150))
    d = PH.item_seed_decomposition(G)
    assert d["share_of_seed_variance_true"] > 0.9 and abs(d["sd_seed_true"] - seed_eff.std(ddof=1)) < 0.1
    G0 = rng.normal(0, 0.7, (23, 150))
    assert PH.item_seed_decomposition(G0)["share_of_seed_variance_true"] < 0.5


def test_exposure_by_step_sums_to_B2_counts():
    X = _mod("DR3x_exposure_t", ROOT / "scripts/research/DR3x_exposure.py")
    c = X.count("rm1", 1400, 150)
    for side in ("aligned", "other", "neutral"):
        assert sum(v for k, v in c["retry_by_step"].items() if k.startswith(f"retry|{side}|")) == c.get(f"retry|{side}", 0)
