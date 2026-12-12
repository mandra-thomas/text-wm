"""CPU tests of B7Bt's stage-B analysis: B2's frozen analysis applied to a 7B folder, the stability additions, and the
within-example dissociation readout with planted effects (notes/research/B7Bt_design.md, sections 8 and 9)."""
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "research"))
import test_B2 as T  # noqa: E402

spec = importlib.util.spec_from_file_location("W", ROOT / "scripts" / "research" / "B7Bt_analysis.py")
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)

@pytest.fixture(scope="module")
def pr():
    from wf.research.b2 import probes as BP
    rows = []
    for gen in ("LR1", "LR9"):
        rows += BP.build(gen, seed=5, n_int=48, bal_quota=2, n_onpol=8)
    return rows


def plant7b(tmp, pr, g, seeds, **kw):
    root, pf = T.plant(tmp, pr, g, seeds, **kw)
    shutil.move(str(root / T.A.BASE), str(root / W.BASE_7B))
    for d in (root / W.BASE_7B).glob("*/*/seed*"):
        (d / "train_log.jsonl").write_text("".join(json.dumps({"step": s, "loss": 0.07}) + "\n" for s in (20, 60, 620)))
    return root, pf


def test_frozen_b2_analysis_is_unchanged():
    r = subprocess.run(["git", "diff", "--quiet", "research-B2-design-frozen-2026-12-11", "--",
                        "scripts/research/B2_analysis.py", "wf/research/b2"], cwd=ROOT)
    if r.returncode == 128:
        pytest.skip("B2 freeze tag absent")
    assert r.returncode == 0


def test_dissociation_planted(tmp_path, pr):
    root, pf = plant7b(tmp_path, pr, {"P": {"retry": 9.0}}, range(3, 8))
    d = W.dissociation(root, W.A.load_probes(pf), W.BASE_7B, list(range(3, 8)))
    assert d["arms"]["P"]["mean"] == pytest.approx(1.0) and d["arms"]["PR"]["mean"] == pytest.approx(0.0)
    assert d["P-PR"]["mean"] == pytest.approx(1.0) and d["P-PR"]["n"] == 5
    (tmp_path / "u").mkdir()
    root, pf = plant7b(tmp_path / "u", pr, {"P": {"retry": 9.0}}, range(3, 8), settled_level=-2.4)   # not registered
    d = W.dissociation(root, W.A.load_probes(pf), W.BASE_7B, list(range(3, 8)))
    assert d["arms"]["P"]["mean"] == pytest.approx(0.0)
    (tmp_path / "s").mkdir()
    root, pf = plant7b(tmp_path / "s", pr, {"P": {"retry": 2.0}}, range(3, 8))   # aligned p stays below 0.5
    d = W.dissociation(root, W.A.load_probes(pf), W.BASE_7B, list(range(3, 8)))
    assert d["arms"]["P"]["mean"] == pytest.approx(0.0)


def test_wrapper_end_to_end_and_unstable_flag(tmp_path, pr):
    root, pf = plant7b(tmp_path, pr, {"P": {"retry": 2.0}, "PRm": {"retry": 0.1}}, range(3, 9))
    bad = root / W.BASE_7B / "LR9" / "PR" / "seed4" / "train_log.jsonl"
    bad.write_text("".join(json.dumps({"step": s, "loss": x}) + "\n" for s, x in ((20, .1), (100, 2.5), (620, .07))))
    g = tmp_path / "gate.json"
    g.write_text(json.dumps({"pass": True, "lr": "1e-4"}))
    W.main([str(root), str(pf), str(tmp_path / "out"), "--gate", str(g), "--final"])
    res = json.load(open(tmp_path / "out" / "B7Bt_metrics.json"))
    text = (tmp_path / "out" / "B7Bt_report.md").read_text()
    t = {x["id"]: x for x in res["primary"]}
    assert t[1]["reading"] == "difference" and t[1]["includes_unstable_training"] and not t[5]["includes_unstable_training"]
    assert {x["id"]: x["n"] for x in res["primary_stable_seeds"]}[1] == 5
    assert "OLMo 2 7B" in text and "OLMo 2 1B (base)" not in text and "LR9|PR|4" in text
    assert "Within-example dissociation" in text and res["key_control"][0]["says"].startswith("attributed")
    assert res["gate"]["status"] == "incomplete" or res["gate"]["status"] == "pass"
    assert "provisional" in text and "Competent seeds per test" in text


def test_refuses_while_training_may_continue(tmp_path, pr):
    root, pf = plant7b(tmp_path, pr, {}, range(3, 5))
    g = tmp_path / "gate.json"
    g.write_text(json.dumps({"pass": True, "lr": "1e-4"}))
    assert "unfinished" in W.training_may_continue(root, "2026-12-14T00:00:00")
    assert W.training_may_continue(root, "2026-12-16T12:00:01") is None


def test_competence_failure_withholds_readings(tmp_path, pr):
    bad = {(g, "PR", s) for g in ("LR1", "LR9") for s in range(3, 9)}
    root, pf = plant7b(tmp_path, pr, {"P": {"retry": 2.0}}, range(3, 9), incompetent=bad)
    g = tmp_path / "gate.json"
    g.write_text(json.dumps({"pass": True, "lr": "1e-4"}))
    W.main([str(root), str(pf), str(tmp_path / "out"), "--gate", str(g), "--final"])
    res = json.load(open(tmp_path / "out" / "B7Bt_metrics.json"))
    assert res["gate"]["status"] == "competence failed"
    assert all(t["reading"].startswith("not read") for t in res["primary"])


def test_no_gate_no_analysis(tmp_path, pr, capsys):
    root, pf = plant7b(tmp_path, pr, {}, range(3, 5))
    W.main([str(root), str(pf), str(tmp_path / "out"), "--gate", str(tmp_path / "absent.json")])
    assert not (tmp_path / "out").exists() and "not run" in capsys.readouterr().out
