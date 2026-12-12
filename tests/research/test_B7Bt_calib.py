"""CPU tests of B7Bt's learning-rate gate (notes/research/B7Bt_design.md, section 5)."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("G", ROOT / "scripts" / "research" / "B7Bt_gate.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)
from wf.research.b2 import probes as BP  # noqa: E402


@pytest.fixture(scope="module")
def probes():
    return {r["probe_id"]: r for r in BP.build("LR9", seed=7, n_int=64, bal_quota=1, n_onpol=2)}


def run(d: Path, probes, val=0.08, losses=(0.1, 0.08, 0.07), goal_scale=1.0, blind=False, arm="S", sighting_ok=True,
        seed=900):
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"arm": arm, "gen": "LR9", "seed": seed, "lr": float(d.name[2:]),
                                               "base_id": "allenai/OLMo-2-1124-7B"}))
    (d / "val.json").write_text(json.dumps({"val_loss_per_token": val}))
    (d / "train_log.jsonl").write_text("".join(json.dumps({"step": 20 * (i + 1), "loss": x}) + "\n"
                                               for i, x in enumerate((0.5,) + tuple(losses))))
    with open(d / "scores_final.jsonl", "w") as f:
        for r in probes.values():
            for role, c in r["cues"].items():
                p = c["ref"]["int"]
                L = -8.0 if p <= 0 else 8.0 if p >= 1 else G.logit(p)
                if r["set"] == "int" and not r["determined"]:
                    o = G.logit(r["cues"]["other"]["ref"]["int"])
                    if role == "aligned":
                        L = o + (0.0 if blind else goal_scale) * (L - o)
                    if role == "neutral" and not sighting_ok:
                        L = -2.5
                f.write(json.dumps({"probe_id": r["probe_id"], "role": role, "L_full": L, "mass_full": 0.999}) + "\n")
    (d / "DONE").write_text("ok\n")


def test_choice_rule_and_criteria(tmp_path, probes):
    run(tmp_path / "lr3e-5", probes, val=0.090)
    run(tmp_path / "lr1e-4", probes, val=0.080)
    run(tmp_path / "lr3e-4", probes, val=0.070, losses=(0.1, 1.9, 0.07))       # lowest loss, but a spike
    g = G.gate(tmp_path, probes)
    assert g["pass"] and g["lr"] == "1e-4"
    assert g["rates"]["3e-4"]["reasons"] == ["not smooth"]


def test_tolerance_prefers_the_lower_rate(tmp_path, probes):
    run(tmp_path / "lr3e-5", probes, val=0.0800)
    run(tmp_path / "lr1e-4", probes, val=0.0795)                               # within 1% of the best
    run(tmp_path / "lr3e-4", probes, val=0.0790)
    assert G.gate(tmp_path, probes)["lr"] == "3e-5"
    run(tmp_path / "x" / "lr3e-5", probes, val=0.0900)
    run(tmp_path / "x" / "lr1e-4", probes, val=0.0795)
    run(tmp_path / "x" / "lr3e-4", probes, val=0.0790)
    assert G.gate(tmp_path / "x", probes)["lr"] == "1e-4"


def test_incomplete_grid_chooses_nothing_unless_final(tmp_path, probes):
    run(tmp_path / "lr3e-5", probes)
    run(tmp_path / "lr1e-4", probes)
    g = G.gate(tmp_path, probes)
    assert g["status"] == "incomplete" and not g["pass"] and "lr" not in g
    g = G.gate(tmp_path, probes, final=True)
    assert g["pass"] and g["lr"] == "3e-5" and g["final"]


def test_nan_loss_is_not_smooth(tmp_path, probes):
    run(tmp_path / "lr3e-5", probes, losses=(0.1, float("nan"), 0.07))
    assert "not smooth" in G.check(tmp_path / "lr3e-5", probes)["reasons"]


def test_blind_and_incompetent_rates_fail(tmp_path, probes):
    run(tmp_path / "lr3e-5", probes, blind=True)
    run(tmp_path / "lr1e-4", probes, sighting_ok=False)
    g = G.gate(tmp_path, probes, final=True)
    assert g["rates"]["3e-5"]["reasons"] == ["task-blind"]
    assert g["rates"]["1e-4"]["reasons"] == ["did not learn the dynamics"]
    assert g["rates"]["3e-4"]["reasons"] == ["not finished"]
    assert not g["pass"] and "lr" not in g


def test_gate_refuses_any_arm_but_S(tmp_path, probes):
    run(tmp_path / "lr3e-5", probes, arm="P")
    with pytest.raises(SystemExit) as e:
        G.gate(tmp_path, probes)
    assert e.value.code == 3
    run(tmp_path / "y" / "lr3e-5", probes, seed=3)
    with pytest.raises(SystemExit):
        G.gate(tmp_path / "y", probes)


def test_gate_cannot_compute_a_contrast():
    src = (ROOT / "scripts" / "research" / "B7Bt_gate.py").read_text()
    for forbidden in ("B2_analysis", "importlib", "PR", '"P"', "spread", "key_control", "run_family"):
        assert forbidden not in src.split('"""', 2)[2], forbidden
