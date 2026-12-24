"""Ported from EXP2 deviation D1 (commit bd2889b): the shared-prefix routine needs a key-value cache that can be cut back.

On a small random Qwen3.5 text model (hybrid: Gated DeltaNet linear-attention layers plus full attention; float32, CPU)
the shared-prefix routine cannot run: transformers refuses `crop`, and with past recording switched on `crop` shortens
only the convolution states and leaves the recurrent state at the end of the longer sequence, so the scores would be
wrong. `cache_rollback_problem` detects this before any cached unit; dense models (Llama, Qwen3) pass it and still equal
the full forward pass. Skips where the installed transformers has no Qwen3.5 (it needs transformers 5)."""
from __future__ import annotations

import random

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def _qwen35():
    if not hasattr(transformers, "Qwen3_5TextConfig"):
        pytest.skip("this transformers has no Qwen3.5 (pinned stack: transformers 5)")
    torch.manual_seed(0)
    cfg = transformers.Qwen3_5TextConfig(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                                         num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                         linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
                                         linear_value_head_dim=16, linear_conv_kernel_dim=4,
                                         layer_types=["linear_attention", "linear_attention", "linear_attention",
                                                      "full_attention"], max_position_embeddings=256)
    return transformers.Qwen3_5ForCausalLM(cfg).float().eval()


def _dense(kind):
    torch.manual_seed(0)
    common = dict(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=256)
    cfg = transformers.LlamaConfig(**common) if kind == "llama" else transformers.Qwen3Config(head_dim=8, **common)
    return transformers.AutoModelForCausalLM.from_config(cfg).float().eval()


def _seqs(seed=3):
    rng = random.Random(seed)
    stem = [rng.randrange(97) for _ in range(40)]
    out = []
    for _ in range(5):
        p = stem + [rng.randrange(97) for _ in range(rng.randrange(1, 9))]
        out.append((p, [rng.randrange(97) for _ in range(rng.randrange(1, 5))], [rng.randrange(97), rng.randrange(97)]))
    return out


def _flat(s):
    return s.cont_logprobs + s.probe_logprobs


def test_hybrid_cache_is_detected_and_the_cached_routine_is_not_run():
    from wf.scoring.prefix import PrefixScorer, cache_rollback_problem

    model = _qwen35()
    why = cache_rollback_problem(model)
    assert why and "recurrent state" in why
    with pytest.raises(RuntimeError, match="past states"):  # what smoke 7887842 hit
        PrefixScorer(model).score_group(_seqs())


def test_past_recording_would_give_wrong_scores_on_the_hybrid_model(monkeypatch):
    """Why D1 does not switch past recording on: the crop then succeeds but the recurrent state is not rolled back,
    so every sequence after the first is scored from a contaminated state."""
    from wf.scoring import prefix as P

    model = _qwen35()
    real = model.forward

    def recording_forward(*a, **kw):
        out = real(*a, **kw)
        pkv = getattr(out, "past_key_values", None)
        if pkv is not None and hasattr(pkv, "activate_past_recording"):
            pkv.activate_past_recording()
        return out

    monkeypatch.setattr(model, "forward", recording_forward)
    seqs = _seqs()
    got = P.PrefixScorer(model).score_group(seqs)
    diffs = [max(abs(x - y) for x, y in zip(_flat(g), _flat(P.full_pass_score(model, *s)))) for g, s in zip(got, seqs)]
    assert diffs[0] < 1e-4  # the first sequence runs on the fresh stem cache
    assert max(diffs[1:]) > 1e-3  # the later ones do not


@pytest.mark.parametrize("kind", ["llama", "qwen3"])
def test_dense_models_pass_the_check_and_their_cached_routine_is_unchanged(kind):
    from wf.scoring.prefix import PrefixScorer, cache_rollback_problem, full_pass_score

    model = _dense(kind)
    assert cache_rollback_problem(model) is None
    seqs = _seqs()
    for g, s in zip(PrefixScorer(model).score_group(seqs), seqs):
        assert max(abs(x - y) for x, y in zip(_flat(g), _flat(full_pass_score(model, *s)))) < 1e-4


def test_hybrid_plain_routine_runs():
    from wf.scoring.prefix import full_pass_score

    model = _qwen35()
    s = full_pass_score(model, *_seqs()[0])
    assert all(x == x and x <= 0 for x in _flat(s))
