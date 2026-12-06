"""Workstream A2 (second backbone): backbone selection, the run-directory guard, the context-length guard, and the
LoRA target check on tiny randomly initialised models of both architectures. CPU only; needs torch, transformers and
peft (the ICE training environment), so it is skipped elsewhere."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def run_py(code: str, backbone: str | None = None, a_out: str | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in ("A_BACKBONE", "A_OUT")}
    if backbone is not None:
        env["A_BACKBONE"] = backbone
    if a_out is not None:
        env["A_OUT"] = a_out
    env["PYTHONPATH"] = str(REPO)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=REPO)


def test_default_backbone_is_workstream_a():
    pytest.importorskip("torch")
    r = run_py("from wf.research.wmscore import BACKBONE, LORA_TARGETS, MAX_LEN, BACKBONE_KEY;"
               "import json; print(json.dumps([BACKBONE, list(LORA_TARGETS), MAX_LEN, BACKBONE_KEY]))")
    assert r.returncode == 0, r.stderr
    b, targets, max_len, key = json.loads(r.stdout)
    assert b == {"repo": "meta-llama/Llama-3.1-8B", "revision": "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"}
    assert targets == ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    assert max_len is None and key == "llama3.1-8b"


def test_olmo_backbone_selected_by_env():
    pytest.importorskip("torch")
    r = run_py("from wf.research.wmscore import BACKBONE, MAX_LEN; print(BACKBONE['repo'], BACKBONE['revision'], "
               "MAX_LEN)", backbone="olmo2-7b")
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["allenai/OLMo-2-1124-7B", "7df9a82518afdecae4e8c026b27adccc8c1f0032", "4096"]


def test_unknown_backbone_refused():
    pytest.importorskip("torch")
    r = run_py("import wf.research.wmscore", backbone="gpt2")
    assert r.returncode != 0 and "not one of" in (r.stdout + r.stderr)


def test_context_guard():
    pytest.importorskip("torch")
    ok = run_py("from wf.research.wmscore import check_len; check_len([[1] * 4096]); print('ok')", backbone="olmo2-7b")
    assert ok.returncode == 0 and "ok" in ok.stdout, ok.stderr
    bad = run_py("from wf.research.wmscore import check_len; check_len([[1] * 4097])", backbone="olmo2-7b")
    assert bad.returncode != 0 and "exceeds" in (bad.stdout + bad.stderr)
    llama = run_py("from wf.research.wmscore import check_len; check_len([[1] * 20000]); print('ok')")
    assert llama.returncode == 0, llama.stderr


@pytest.mark.parametrize("backbone, file, expect_ok", [
    (None, None, True),                       # Workstream A's tree: no file, default backbone
    ("olmo2-7b", None, False),                # a second backbone never writes into a tree without the file
    ("olmo2-7b", "olmo", True),
    ("olmo2-7b", "llama", False),
    (None, "olmo", False),                    # Workstream A's code pointed at A2's tree
])
def test_backbone_dir_guard(tmp_path, backbone, file, expect_ok):
    pytest.importorskip("torch")
    names = {"olmo": {"repo": "allenai/OLMo-2-1124-7B", "revision": "7df9a82518afdecae4e8c026b27adccc8c1f0032"},
             "llama": {"repo": "meta-llama/Llama-3.1-8B", "revision": "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"}}
    if file:
        (tmp_path / "backbone.json").write_text(json.dumps(names[file]))
    r = run_py("from pathlib import Path; import os; from wf.research.train_wm import check_backbone_dir; "
               "check_backbone_dir(Path(os.environ['A_OUT'])); print('ok')", backbone=backbone, a_out=str(tmp_path))
    assert (r.returncode == 0) == expect_ok, r.stdout + r.stderr


@pytest.mark.parametrize("arch, backbone", [("llama", None), ("olmo2", "olmo2-7b")])
def test_lora_wraps_every_target_in_every_layer(arch, backbone):
    """Run in a subprocess with the backbone selected, so each backbone's own target list is what is tested."""
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    code = ("import transformers; from wf.research.train_wm import add_lora; "
            "kw = dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4, "
            "num_key_value_heads=4, max_position_embeddings=64); "
            f"cfg = transformers.{'LlamaConfig' if arch == 'llama' else 'Olmo2Config'}(**kw); "
            "pm = add_lora(transformers.AutoModelForCausalLM.from_config(cfg), 0); "
            "print(len([n for n, m in pm.named_modules() if hasattr(m, 'lora_A') and n.split('.')[-1].endswith('proj')]))")
    r = run_py(code, backbone=backbone)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split()[-1] == "21"


# ---------------------------------------------------------------------------------------------------------------------
# committed configuration (review S4) and the sweep's choice


def test_config_switches_come_from_the_committed_table():
    r = run_py("from wf.research import backbone as b; print(b.SWEEP_LRS, b.EXTEND_EDGE, b.SAVE_CURVE_ADAPTERS)",
               backbone="olmo2-7b")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "(0.0001, 0.0002, 0.0004, 0.0008) True False"
    r = run_py("from wf.research import backbone as b; print(b.SWEEP_LRS, b.EXTEND_EDGE, b.SAVE_CURVE_ADAPTERS)")
    assert r.stdout.strip() == "(5e-05, 0.0001, 0.0002, 0.0004) False True"


def _res(pairs):
    return [{"lr": lr, "val_loss_S": v} for lr, v in pairs]


def test_choose_lr_edge_rule():
    from wf.research.backbone import choose_lr

    g = (1e-4, 2e-4, 4e-4, 8e-4)
    assert choose_lr([], g, True)["next"] == 1e-4
    assert choose_lr(_res([(1e-4, .3), (2e-4, .2)]), g, True)["next"] == 4e-4
    inner = choose_lr(_res([(1e-4, .3), (2e-4, .1), (4e-4, .2), (8e-4, .25)]), g, True)
    assert inner == {"next": None, "chosen": 2e-4, "edge_extension_run": False, "chosen_at_edge": False}
    top = _res([(1e-4, .3), (2e-4, .2), (4e-4, .15), (8e-4, .1)])
    assert choose_lr(top, g, True)["next"] == 2 * 8e-4
    again = choose_lr(top + _res([(2 * 8e-4, .05)]), g, True)  # a second edge is accepted and recorded
    assert again == {"next": None, "chosen": 2 * 8e-4, "edge_extension_run": True, "chosen_at_edge": True}
    back = choose_lr(top + _res([(2 * 8e-4, .5)]), g, True)
    assert back["chosen"] == 8e-4 and back["edge_extension_run"] and not back["chosen_at_edge"]
    assert choose_lr(top, g, False)["chosen"] == 8e-4 and choose_lr(top, g, False)["chosen_at_edge"]
    assert json.loads(json.dumps(2 * 8e-4)) == 2 * 8e-4  # the extension survives the sweep.jsonl round trip
    with pytest.raises(SystemExit):
        choose_lr(_res([(5e-5, .3)]), g, True)  # a point outside the grid and its extension is refused
    with pytest.raises(SystemExit):
        choose_lr(_res([(2 * 8e-4, .3)]), g, False)


# ---------------------------------------------------------------------------------------------------------------------
# guards of the non-training writers (review S1)


def _tree(tmp_path, which):
    names = {"olmo": {"repo": "allenai/OLMo-2-1124-7B", "revision": "7df9a82518afdecae4e8c026b27adccc8c1f0032"},
             "llama": {"repo": "meta-llama/Llama-3.1-8B", "revision": "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"}}
    if which:
        (tmp_path / "backbone.json").write_text(json.dumps(names[which]))
    return tmp_path


@pytest.mark.parametrize("which, ok", [(None, False), ("llama", False), ("olmo", True)])
def test_gate_write_refuses_other_trees(tmp_path, which, ok):
    root = _tree(tmp_path, which)
    r = run_py("from wf.research import gates; gates.write('smoke', ['S_s1']); print('ok')", backbone="olmo2-7b",
               a_out=str(root))
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    assert (root / "gates" / "smoke_gate.json").exists() == ok


def test_forbidden_tree_refused_even_with_matching_file(tmp_path):
    code = ("import json, pathlib; from wf.research import backbone as b; b.CFG['forbidden_trees'] = [str(pathlib.Path("
            f"'{tmp_path}'))]; b.check_tree(pathlib.Path('{tmp_path}')); print('ok')")
    _tree(tmp_path, "olmo")
    r = run_py(code, backbone="olmo2-7b")
    assert r.returncode != 0 and "forbidden" in (r.stdout + r.stderr)


def test_a2_check_refuses_source_tree_and_default_backbone(tmp_path):
    pytest.importorskip("torch")  # A2_check imports the evaluation code, which imports torch
    root = _tree(tmp_path, "olmo")
    env_code = (f"import subprocess, sys, os; r = subprocess.run([sys.executable, 'scripts/research/A2_check.py', "
                f"'--a-src', '{root}'], capture_output=True, text=True); print(r.returncode, r.stdout[-300:], r.stderr[-300:])")
    r = run_py(env_code, backbone="olmo2-7b", a_out=str(root))
    assert "is the source tree" in r.stdout
    r = run_py(env_code, a_out=str(root))
    assert "second backbone" in r.stdout


def test_a2_analysis_refuses_wrong_tree(tmp_path):
    root = _tree(tmp_path, "llama")
    (root / "runs").mkdir()
    r = subprocess.run([sys.executable, "scripts/research/A2_analysis.py", "--runs", str(root / "runs"), "--items",
                        str(root)], capture_output=True, text=True, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)})
    assert r.returncode != 0 and "does not name" in (r.stdout + r.stderr)


# ---------------------------------------------------------------------------------------------------------------------
# the joint reading (review S2, S3) and the planted test with exact strings


def test_joint_reading_branches():
    sys.path.insert(0, str(REPO / "scripts" / "research"))
    pytest.importorskip("scipy")
    import A2_analysis as A2

    up, no = "greater (interval above zero); material", "not determined"
    sm = "smaller (interval below zero)"
    f = A2.joint_reading
    assert f({"S": up, "P": up, "R": up}, no, sm, True) == A2.READ_ALL_UP
    assert f({"S": up, "P": up, "R": up}, no, no, True) == A2.READ_ALL_UP + A2.FLAG_MANIP
    assert f({"S": up, "P": up, "R": up}, no, sm, False) == A2.READ_ALL_UP + A2.FLAG_BASE
    assert f({"S": up, "P": up, "R": no}, sm, sm, True) == A2.READ_GOAL
    assert f({"S": no, "P": no, "R": no}, no, sm, True) == A2.READ_NONE
    assert f({"S": up, "P": up, "R": no}, no, sm, True).startswith("mixed: ")
    assert f({"S": up, "P": up, "R": up}, sm, sm, True).startswith("mixed: ")
    assert f({"S": up, "P": up}, None, sm, True) == "incomplete: an arm has no competent run"


def test_planted_exact_readings():
    pytest.importorskip("scipy")
    r = subprocess.run([sys.executable, "scripts/research/A2_analysis.py", "--planted"], capture_output=True, text=True,
                       cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)})
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("-> OK") == 3


# ---------------------------------------------------------------------------------------------------------------------
# atomic resume state (review S5)


def test_atomic_torch_save_keeps_previous_on_failure(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from wf.research import train_wm

    p = tmp_path / "train_state.pt"
    train_wm.atomic_torch_save({"step": 1}, p)
    real = torch.save

    def failing(obj, f, *a, **k):
        Path(f).write_bytes(b"partial")
        raise OSError("Disk quota exceeded")

    monkeypatch.setattr(train_wm.torch, "save", failing)
    with pytest.raises(OSError):
        train_wm.atomic_torch_save({"step": 2}, p)
    monkeypatch.setattr(train_wm.torch, "save", real)
    assert torch.load(p, weights_only=False) == {"step": 1}
