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


@pytest.mark.parametrize("arch", ["llama", "olmo2"])
def test_lora_wraps_every_target_in_every_layer(arch):
    pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    from wf.research.train_wm import add_lora

    kw = dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
              num_key_value_heads=4, max_position_embeddings=64)
    cfg = transformers.LlamaConfig(**kw) if arch == "llama" else transformers.Olmo2Config(**kw)
    model = transformers.AutoModelForCausalLM.from_config(cfg)
    pm = add_lora(model, 0)
    wrapped = [n for n, m in pm.named_modules() if hasattr(m, "lora_A") and n.split(".")[-1].endswith("proj")]
    assert len(wrapped) == 3 * 7


def test_save_curve_adapters_switch(monkeypatch):
    pytest.importorskip("torch")
    from wf.research import train_wm

    monkeypatch.delenv("A_SAVE_CURVE_ADAPTERS", raising=False)
    assert train_wm.save_curve_adapters()
    monkeypatch.setenv("A_SAVE_CURVE_ADAPTERS", "0")
    assert not train_wm.save_curve_adapters()
