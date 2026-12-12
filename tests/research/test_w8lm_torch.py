"""W8LM scorer: the shared-prefix, batched, right-padded scorer equals one-prompt-at-a-time scoring, on tiny random
models of the four architectures the study loads (Llama, Qwen3, Mistral, OLMo 2). CPU, float32; needs torch and
transformers (run on ICE: MODE=tests with pace/research/W8LM_cpu.sbatch)."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from wf.research.w8lm.scorer import common_prefix, prefix_kv, score_full, score_suffixes  # noqa: E402

ARCH = {
    "llama": ("LlamaConfig", "LlamaForCausalLM", {}),
    "qwen3": ("Qwen3Config", "Qwen3ForCausalLM", {"head_dim": 8}),
    "mistral": ("MistralConfig", "MistralForCausalLM", {"sliding_window": None}),
    "olmo2": ("Olmo2Config", "Olmo2ForCausalLM", {}),
}


def tiny(name):
    cfg_cls, model_cls, extra = ARCH[name]
    cfg = getattr(transformers, cfg_cls)(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                                         **extra)
    torch.manual_seed(0)
    m = getattr(transformers, model_cls)(cfg).float().eval()
    return m


@pytest.mark.parametrize("name", sorted(ARCH))
def test_prefix_cache_equals_full(name):
    m = tiny(name)
    dev = torch.device("cpu")
    rng = np.random.default_rng(1)
    prefix = rng.integers(3, 97, size=23).tolist()
    seqs = [prefix + rng.integers(3, 97, size=int(rng.integers(1, 30))).tolist() for _ in range(13)]
    assert common_prefix(seqs)[:23] == prefix
    kv = prefix_kv(m, prefix, dev)
    fast = score_suffixes(m, kv, len(prefix), [s[len(prefix):] for s in seqs], 5, 7, dev, bs=4, pad_id=0)
    ref = [score_full(m, s, 5, 7, dev) for s in seqs]
    for (a, ma), (b, mb) in zip(fast, ref):
        assert abs(a - b) < 1e-4 and abs(ma - mb) < 1e-5
    # the cache is not changed by use: a second pass gives the same scores
    again = score_suffixes(m, kv, len(prefix), [s[len(prefix):] for s in seqs], 5, 7, dev, bs=5, pad_id=0)
    assert np.allclose([x[0] for x in again], [x[0] for x in fast], atol=1e-5)


# ---------------------------------------------------------------------------------------------- real tokenizers


@pytest.mark.parametrize("tag", ["qwen3-8b", "llama3.1-8b", "olmo2-7b-instruct", "mistral-7b-v0.3"])
def test_real_templates_readout_and_prefix(tag):
    """With each model's own tokenizer and chat template (ICE cache, no weights): "Yes" and "No" are single template
    tokens; every planner prompt of both conditions begins with the shared prefix, so none is scored uncached; the
    prefix ends before the task line."""
    import os

    if not os.environ.get("HF_HOME") or not os.path.isdir(os.environ["HF_HOME"]):
        pytest.skip("no model cache")
    from wf.research.w8 import planner as PL
    from wf.research.w8lm import loop as LP
    from wf.research.w8lm import prompts as PR
    from wf.research.w8lm.run import prefix_samples
    from wf.research.w8lm.scorer import ChatYesNo

    sc = ChatYesNo(tag, device="cpu", load=False)
    recs = []
    rng = np.random.default_rng(2)
    for i in range(40):
        q = ["take", int(rng.integers(0, 2)), int(rng.integers(1, 7))]
        recs.append({"hist": [[["look", 2], [0]], [["take", 0, 3], False]][: i % 3], "query": q, "names": ["key", "coin"],
                     "cues": {"aligned": {"task_line": f"find the {['key', 'coin'][q[1]]}"},
                              "neutral": {"task_line": "explore the house"}}})
    samples = prefix_samples(recs)
    ro = sc.readout_check(samples)
    assert ro["ok"], ro
    info = sc.set_prefix(samples)
    assert info["n_prefix_tokens"] > 150
    pre = sc._prefix
    text = sc._tok.decode(pre)
    assert "Rules of the house" in text and "find the" not in text.split("History:")[-1]
    assert "explore the house" not in text.split("History:")[-1]
    st = PL.EpisodeState.start(LP.main_specs(1)[0], LP.params())
    for cond in PR.CONDITIONS:
        for q in st.queries():
            ids = sc._encode(PR.planner_messages(st.goal, st.hist, q, cond))
            assert ids[:len(pre)] == pre and len(ids) > len(pre)
