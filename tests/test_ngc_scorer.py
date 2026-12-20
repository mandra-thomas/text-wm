"""NGC4666 scorer tests on small random Llama and Qwen3 models in float32 (design EXP2 section 11, Scorer).

Needs torch and transformers (ROOT/.venv-torchcpu) and the locally cached tokenizers of Llama-3.2-3B-Instruct and
Qwen3-1.7B-Base; skips otherwise. The pinned tokenizers of the study models are cluster checks.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from wf.research.ngc import builder as B  # noqa: E402
from wf.research.ngc.params import REQUIRED_FINGERPRINT, RECORDED_FINGERPRINT, ModelSpec  # noqa: E402
from wf.research.ngc.scorer import NGCScorer, date_patch_effective, fixed_date_render, template_input_ids  # noqa: E402

FIXTURE = Path(__file__).parent / "data" / "ngc_fixture_items.jsonl"
TOKENIZERS = {"llama": "meta-llama/Llama-3.2-3B-Instruct", "qwen3": "Qwen/Qwen3-1.7B-Base"}
CONDS = ("real", "swapped", "neutral", "real_both", "no_task")


def _tok(kind):
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    snaps = sorted((hub / ("models--" + TOKENIZERS[kind].replace("/", "--")) / "snapshots").glob("*/tokenizer.json"))
    try:
        return transformers.AutoTokenizer.from_pretrained(str(snaps[0].parent) if snaps else TOKENIZERS[kind],
                                                          local_files_only=True)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"tokenizer {TOKENIZERS[kind]} not cached locally: {e}")


def _tiny(kind, vocab):
    from transformers import AutoModelForCausalLM, LlamaConfig, Qwen3Config

    torch.manual_seed(0)
    common = dict(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=8192)
    cfg = LlamaConfig(**common) if kind == "llama" else Qwen3Config(head_dim=8, **common)
    return AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32).eval()


@pytest.fixture(scope="module", params=["llama", "qwen3"])
def scorer(request):
    tok = _tok(request.param)
    spec = ModelSpec(request.param, TOKENIZERS[request.param], "test-revision",
                     {"date_string": "26 Jul 2024"} if request.param == "llama" else {"enable_thinking": False})
    return NGCScorer(spec, dtype="float32", load=False, model=_tiny(request.param, len(tok)), tokenizer=tok,
                     commit="test")


def _item():
    return json.loads(FIXTURE.read_text().splitlines()[0])


def test_cached_routine_equals_plain_passes(scorer):
    t = _item()
    P = B.item_prompts(t, CONDS, B.control_object(t))
    c = t["candidates"]
    plain = scorer.score_item(P, c["o_plus"], c["o_minus"], "plain")
    cached = scorer.score_item(P, c["o_plus"], c["o_minus"], "cached")
    assert set(plain) == set(cached) == set(P)
    for k in plain:
        for f in ("L", "logp_plus", "logp_minus", "L_first", "logp_yes", "logp_no"):
            if f in plain[k]:
                assert abs(plain[k][f] - cached[k][f]) < 1e-4, (k, f)


def test_plain_equals_the_wave_b_arithmetic(scorer, monkeypatch):
    """Port fidelity: the plain routine gives the shared LogoddsScorer's numbers (its _teacher_force_logprob and
    score_one_token_pair, the arithmetic of wave B's scorer) on the same model and tokenizer."""
    from wf.scoring.logodds import LogoddsScorer

    monkeypatch.setenv("WF_ALLOW_UNPINNED", "1")
    ref = LogoddsScorer("x/y", model_tag="t", load=False, template_kwargs=scorer.template_kwargs)
    ref.mock, ref._model, ref._tok, ref.revision = False, scorer._model, scorer._tok, None
    t = _item()
    c = t["candidates"]
    P = B.item_prompts(t, ("real", "swapped"), None)
    got = scorer.score_item(P, c["o_plus"], c["o_minus"], "plain")
    for cond in ("real", "swapped"):
        a = ref.score_pair(t["id"], cond, P[(cond, "cand")], c["o_plus"], c["o_minus"])
        b = ref.score_one_token_pair(t["id"], cond, P[(cond, "yn")], "Yes", "No")
        assert abs(got[(cond, "cand")]["L"] - a.L) < 1e-5
        assert abs(got[(cond, "cand")]["L_first"] - a.L_first) < 1e-5
        assert abs(got[(cond, "yn")]["L"] - b.L) < 1e-5
        assert scorer.encode(P[(cond, "cand")]) == template_input_ids(ref._encode(P[(cond, "cand")]))[0].tolist()


def test_candidates_first_tokens_differ_and_answers_single(scorer):
    t = _item()
    a, b = scorer.candidate_ids(t["candidates"]["o_plus"], t["candidates"]["o_minus"])
    assert a[0] != b[0]
    y, n = scorer.answer_ids()
    assert y != n
    with pytest.raises(ValueError):
        scorer.candidate_ids("Nothing at all.", "Nothing happens.")


def test_fingerprint_fields(scorer):
    fp = scorer.fingerprint("cached")
    assert all(k in fp for k in REQUIRED_FINGERPRINT + RECORDED_FINGERPRINT)
    assert fp["cached_routine"] is True and scorer.fingerprint("plain")["cached_routine"] is False
    assert len(fp["tokenizer_template_sha256"]) == 64


def test_fixed_date_render_controls_the_template_date():
    """The two-date check's mechanism: Llama 3.2's template reads strftime_now when no date is passed, so two fixed
    dates must give different ids there (the patch works); a template without a date gives identical ids."""
    tok = _tok("llama")
    s = NGCScorer(ModelSpec("l", TOKENIZERS["llama"], "r"), load=False, model=None, tokenizer=tok, commit="t")
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    a, b = fixed_date_render(s, msgs, (2026, 1, 2)), fixed_date_render(s, msgs, (2027, 3, 4))
    assert a != b and "02 Jan 2026" in tok.decode(a)
    q = NGCScorer(ModelSpec("q", TOKENIZERS["qwen3"], "r"), load=False, model=None, tokenizer=_tok("qwen3"),
                  commit="t")
    assert fixed_date_render(q, msgs, (2026, 1, 2)) == fixed_date_render(q, msgs, (2027, 3, 4))
    # positive control used by the cluster check: the probe template must show each fixed date
    assert date_patch_effective(q, ((2026, 1, 2), (2027, 3, 4)))["effective"]


def test_tokenizer_hash_requires_the_snapshot_for_real_jobs():
    """Review m8: a real job (load=True) never falls back to hashing the tokenizer object."""
    from wf.research.ngc.scorer import tokenizer_template_sha256

    with pytest.raises(RuntimeError, match="pinned snapshot"):
        tokenizer_template_sha256(object(), "no-such-org/no-such-model", "0" * 40, require_snapshot=True)
