"""Provenance and end-to-end CPU checks for the block F adapter rescore."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_rescore_commit_is_disjoint_from_training_commit(tmp_path):
    path = Path(__file__).resolve().parents[2] / "scripts/research/LM_analysis.py"
    spec = importlib.util.spec_from_file_location("LM_analysis_recovery", path)
    analysis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)
    training, repair = "a" * 40, "b" * 40
    rates = {"qwen3-1.7b": 3e-4}

    def check(size, actual, expected_rescore=repair):
        cfg = dict(model="qwen3-1.7b", seed=1401, arm="r0", lr=3e-4, commit=actual,
                   probes_sha=analysis.PROBE_SHA["DR3"], n_train=20000, steps=626)
        (tmp_path / "config.json").write_text(json.dumps(cfg))
        return analysis.check_config(size, "r0", 1401, tmp_path, rates, training, False, expected_rescore)

    assert not check(analysis.RS_SIZE, repair)
    assert not check(analysis.F_SIZE, training)
    assert check(analysis.RS_SIZE, training)
    assert check(analysis.F_SIZE, repair)
    assert check(analysis.RS_SIZE, "c" * 40)
    assert not check(analysis.RS_SIZE, training, None)
    assert check(analysis.RS_SIZE, repair, None)


def test_one_run_rescores_saved_bf16_adapter_without_training_data(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    tr = pytest.importorskip("transformers")
    from wf.research.lm import train as T

    torch.manual_seed(11)
    config = tr.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                            num_attention_heads=2, num_key_value_heads=2, head_dim=16,
                            max_position_embeddings=64, tie_word_embeddings=False)
    base = tr.Qwen3ForCausalLM(config)
    before = T.fingerprint(base)
    adapter = T.attach(base, 1401)
    for name, p in adapter.named_parameters():
        if "lora_B" in name:
            p.data.fill_(0.125)
        if "lora_" in name:
            p.data.copy_(p.data.bfloat16().float())
    probe = [("p1", "int", "neutral", [([2, 5, 8, 11], 2, False), ([2, 5, 9, 12], 2, False)])]
    device = torch.device("cpu")
    T.score(adapter, 0, probe, device, tmp_path / "expected.jsonl")
    adapter.save_pretrained(tmp_path / "adapter_final")
    T.B2R.keep_bf16(tmp_path)
    base = adapter.unload()
    T.score(base, 0, probe, device, tmp_path / "base.jsonl")
    expected = json.loads((tmp_path / "expected.jsonl").read_text())
    assert expected["L_full"] != pytest.approx(json.loads((tmp_path / "base.jsonl").read_text())["L_full"])
    args = SimpleNamespace(root=tmp_path, model="qwen3-1.7b", commit="b" * 40, score_bs=128)
    spec = dict(id="qwen3-1.7b-rescore/r0/seed1401", seed=1401, arm="r0",
                rescore=str(tmp_path / "adapter_final_bf16"), steps=0, n_train=0)
    out = tmp_path / "runs" / spec["id"]
    out.mkdir(parents=True)
    failed = out / "FAILED_previous"
    failed.write_text("earlier failure")
    assert T.claim(out, "recovery")
    result = T.one_run(spec, None, base, SimpleNamespace(pad_token_id=0),
                       {"sha": "fixture", "final": probe}, args, device, {"commit": args.commit})
    assert T.fingerprint(result["model"]) == before
    assert (out / "DONE").read_text() == "ok\n" and not T.claim(out, "again")
    assert failed.read_text() == "earlier failure"
    assert not (out / "train_meta.json").exists()
    assert json.loads((out / "val.json").read_text())["steps"] == 0
    assert json.loads((out / "run_meta.json").read_text())["n_score_rows"] == 1
    assert json.loads((out / "config.json").read_text())["commit"] == args.commit
    actual = json.loads((out / "scores_final.jsonl").read_text())
    for key in ("logp_succ", "logp_fail", "mass_full", "L_full"):
        assert actual[key] == pytest.approx(expected[key], abs=1e-6)
