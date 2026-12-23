"""CSA part 2: the real backend path (`score.TorchBackend`) on CPU.

A tiny randomly initialised Qwen3 causal model (one layer, built from a config; no weights are downloaded) with the
Qwen3 tokenizer and the qwen3-8b roster rendering (thinking off, empty think block). Readouts are checked by value
against log-probabilities computed here independently from the model's full logits; the smoke stage then runs through
`score.run` with this backend. Skipped when torch or transformers is missing or when the Qwen3 tokenizer is not in
the local Hugging Face cache (nothing is downloaded).
"""
from __future__ import annotations

import glob
import json
import math
import os

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from wf.research.csa import gen as G  # noqa: E402
from wf.research.csa import params as PR  # noqa: E402
from wf.research.csa import score as SC  # noqa: E402
from wf.research.ls.models import ROSTER  # noqa: E402

TOKENIZERS = ("Qwen/Qwen3-8B", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B")


def _candidates():
    """Repository names, then snapshot folders of cached Qwen3 repositories (a cache without refs/ cannot resolve a
    name offline); CSA_TOKENIZER_DIR first when set."""
    out = [os.environ["CSA_TOKENIZER_DIR"]] if os.environ.get("CSA_TOKENIZER_DIR") else []
    out += list(TOKENIZERS)
    try:
        from huggingface_hub import constants
        cache = constants.HF_HUB_CACHE
    except Exception:  # noqa: BLE001
        cache = os.path.expanduser("~/.cache/huggingface/hub")
    out += sorted(os.path.dirname(p) for p in glob.glob(os.path.join(cache, "models--Qwen--Qwen3-*", "snapshots", "*",
                                                                        "tokenizer.json")))
    return out


@pytest.fixture(scope="module")
def backend():
    tok = None
    for name in _candidates():
        try:
            tok = transformers.AutoTokenizer.from_pretrained(name, local_files_only=True)
            break
        except Exception:  # noqa: BLE001
            continue
    if tok is None:
        pytest.skip("no Qwen3 tokenizer in the local Hugging Face cache")
    if not hasattr(transformers, "Qwen3Config"):
        pytest.skip("this transformers has no Qwen3")
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=len(tok) + 11, hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                   max_position_embeddings=2048, tie_word_embeddings=True)
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    be = SC.TorchBackend(tok, model, ROSTER["qwen3-8b"])
    gt = be.token_gate(SC.gt_records())
    return be, gt


def _full_lp(model, ids):
    with torch.no_grad():
        lg = model(input_ids=torch.tensor([ids])).logits[0].float()
    return torch.log_softmax(lg, dim=-1)


def test_token_gate_on_the_real_tokenizer(backend):
    be, gt = backend
    assert gt["ok"], gt["problems"]
    assert set(gt["codes"]) == {"X", "Y", "P", "Q"} and len(set(gt["codes"].values())) == 4
    assert gt["code_text"] == {c: c for c in "XYPQ"}
    assert gt["rendered_tail"]["code"].endswith(ROSTER["qwen3-8b"].gen_ending)
    assert gt["nl_eot"] == be.tok.convert_tokens_to_ids("<|im_end|>") == be.eot_code == be.eot_nl
    for c, i in gt["codes"].items():
        assert be.tok.encode(c, add_special_tokens=False) == [i]


def test_code_nl_and_greedy_by_value(backend):
    be, _ = backend
    recs = G.family_records("dev-001")
    code = next(r for r in recs if r["arm"] == "ST" and r["mapping"] == 1)
    msgs = G.messages(code)
    ids = be.tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)  # BatchEncoding (transformers 5) is not a dict
    assert ids == be._prompt(msgs)
    lp = _full_lp(be.model, ids)[-1]
    res = be.code_lp(msgs, code["succ_code"], code["fail_code"])
    s, f = be.code_ids[code["succ_code"]], be.code_ids[code["fail_code"]]
    assert res["lp_succ"] == pytest.approx(float(lp[s]), abs=2e-6)
    assert res["lp_fail"] == pytest.approx(float(lp[f]), abs=2e-6)
    assert res["top"] == int(lp.argmax()) and res["n_tok"] == len(ids)
    # NL continuation: sum of the reply tokens' log-probabilities, end-of-turn token excluded and kept apart
    nl = next(r for r in recs if r["arm"] == "STnl")
    msgs = G.messages(nl)
    ids = be._prompt(msgs)
    out = be.nl_lp(msgs, G.replies(G.family("dev-001")))
    for role, reply in zip(("succ", "fail"), G.replies(G.family("dev-001"))):
        tail = be.tok.encode(reply, add_special_tokens=False)
        seq = ids + tail + [be.eot_nl]
        lp = _full_lp(be.model, seq)
        want = [float(lp[len(ids) - 1 + i, x]) for i, x in enumerate(tail + [be.eot_nl])]
        assert out[f"lp_{role}"] == pytest.approx(sum(want[:-1]), abs=1e-4)
        assert out[f"lp_{role}_eot"] == pytest.approx(want[-1], abs=1e-5)
    # greedy: the first new token is the argmax of the next-token distribution
    g = be.greedy(G.messages(code), code["succ_code"], code["fail_code"])
    lp = _full_lp(be.model, be._prompt(G.messages(code)))[-1]
    assert g["first_id"] == int(lp.argmax()) and 1 <= g["n_new"] <= SC.G3_MAX_NEW
    assert g["first_text"] == be.tok.decode([g["first_id"]])
    # a scored family through the scorer's checks: every value finite, mass below 1
    u = SC.score_family(be, "dev-001", {"model": "qwen3-8b", "run_id": "r", "device": be.device}, True)
    assert len(u["records"]) == len(recs) and len(u["g3"]) == 44
    for r in u["records"]:
        assert math.isfinite(r["l"]) and r["lp_succ"] <= 0 and r["lp_fail"] <= 0
        if r["arm"] in G.CODE_ARMS:
            assert 0 < r["mass"] < 1


def test_smoke_stage_through_run(backend, tmp_path, monkeypatch):
    be, _ = backend
    monkeypatch.setenv(PR.TEST_ENV, "1")
    p = tmp_path / "CSA_parameters.md"
    p.write_text("FIXTURE\n- `CARD_80GB`: `H100`\n- `QUEUE_ORDER`: `gemma4-31b-it, qwen3-8b, qwen3.5-9b`\n")
    params = PR.load(p)
    out = tmp_path / "scores" / "qwen3-8b"
    SC.reset_stop()
    assert SC.run(be, "qwen3-8b", out, params, "smoke", {"revision": "tiny"}) == 0
    sm = json.loads((out / "smoke" / "smoke.json").read_text())
    tk = json.loads((out / "smoke" / "tokenization.json").read_text())
    assert sm["pass"] and sm["device"] == "cpu" and tk["ok"] and sm["projected_scoring_gpu_hours"] > 0
    assert sm["n_timed"]["g3"] == 88 and sm["n_timed"]["nl"] == 16
    meta = json.loads((out / "smoke" / "run_meta.json").read_text())
    assert meta["run_id"].startswith("CSA-smoke-qwen3-8b-") and meta["gpu"] == "cpu"
