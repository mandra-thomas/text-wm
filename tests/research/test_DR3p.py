"""DR3p tests (notes/research/DR3p_design.md, section 13). CPU only. The torch tests (packed scorer) run only where
torch, transformers and a Qwen3 tokenizer are available (the ICE test job); the rest need numpy and scipy.

    PYTHONPATH=. python -m pytest -q tests/research/test_DR3p.py
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from wf.research.dr3p import config as K
from wf.research.dr3p import episodes as E
from wf.research.w8 import planner as PL
from wf.research.w8c import core as C

ROOT = Path(__file__).resolve().parents[2]

# W8c's frozen modules, copied unchanged from research-W8c-design-frozen-2026-12-12-r1 (SHA-256 of the files there)
FROZEN = {
    "wf/research/w8/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "wf/research/w8/analysis.py": "8325b49cc7d8a7d5b18815ee9fa3d4c63784f1696ccfdde8e6fbd131206ff617",
    "wf/research/w8/gate.py": "c9af5faabaa66bc862b6ffff1e41110f38bda47a027d6e8d92cf285f56598bdb",
    "wf/research/w8/lm_loop.py": "a1355c9000fb812f0afdc8785fb3617bc2515b635cf49a5e00b274197564926b",
    "wf/research/w8/offline.py": "200db6fb616d5c17fec5bc110076dd7b4fd789450947690050304a827bc3a2cd",
    "wf/research/w8/planner.py": "dc034729386b5880dd9e0c6a91af0ce51af52ef0865428a0d51b3cf74c27deb4",
    "wf/research/w8/sim.py": "23b91e269a49c249d6cf127595aafbb756078bdf4d72482b3def30ec2921391d",
    "wf/research/w8c/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "wf/research/w8c/analysis.py": "4096cb19b45c8669a40977e85439319df10068e078b40f27de668f4dcbcf0976",
    "wf/research/w8c/core.py": "9f204bb3483abf05feac26981d79ff5a5647e09dc73512dc2732759b4a71a84b",
    "wf/research/w8c/gate.py": "1726f22fef5c28c3ae7b2146d31712a9c61c7a1bfd79162df4892a730b5fb55a",
    "wf/research/w8c/lm.py": "7ba835451c639fb5b1fa9eab839ec6abe05df43c3b59252a7f22f217b6e1db7b",
    "wf/research/w8c/sim.py": "117be6e7e1f166dc06d7b0e7a21db5ed0b4da67026618c9543b2581d611b0979",
    "wf/research/w8c/sym.py": "6748b0eb7b2bc2729227f8e959c0f8fbd1f431a4410e4d70a6af53f70a68c431",
}

QWEN_TOK = Path(os.environ.get("DR3P_TEST_TOKENIZER", "/storage/ice1/2/1/gmat3/hfcache/models--Qwen--Qwen3-8B"))


def test_frozen_modules_unchanged():
    for f, h in FROZEN.items():
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h, f


@pytest.fixture(scope="module")
def small_set():
    return E.build("LR1", 99_123, n_per=6)


def test_strata_follow_the_oracle(small_set):
    rec = small_set
    assert len(rec["eids"]["T"]) == len(rec["eids"]["L"]) == 6
    p = E.params("LR1")
    for st, spec in E.specs_of(rec):
        k = E.oracle_first_kind(spec, p)
        assert (k == "take") == (st == "T")
    # strata keep candidates in eid order, and every T candidate before the stopping point is in T
    assert rec["eids"]["T"] == sorted(rec["eids"]["T"]) and rec["eids"]["L"] == sorted(rec["eids"]["L"])
    assert rec["n_T_scanned"] == len([e for e in rec["eids"]["T"] if e < rec["scanned"]])
    assert 0 < rec["n_T_scanned"] / rec["scanned"] < 0.5


def test_set_reproduces_and_detects_tampering(small_set):
    rec = dict(small_set)
    assert E.build("LR1", 99_123, n_per=6) == rec
    bad = {**rec, "spec_hashes": {**rec["spec_hashes"], str(rec["eids"]["T"][0]): "000000000000"}}
    with pytest.raises(RuntimeError):
        E.specs_of(bad)


def test_tree_keys_cover_expand(small_set):
    from wf.research.dr3p.lm import tree_keys
    p = E.params("LR1")
    specs = [s for _, s in E.specs_of(small_set)]
    keys = tree_keys(specs, p)
    seen = []

    class Rec:
        def __init__(self):
            self.ex = C.Exact("LR1", "neutral")

        def dists(self, ks):
            seen.extend(ks)
            return self.ex.dists(ks)
    pred = C.Cached(Rec())
    states = [PL.EpisodeState.start(s, p) for s in specs]
    C.expand(pred, [(st.goal, C.freeze_hist(st.hist), st.steps_left, st.takes_left) for st in states])
    for planner in ("voi", "thr"):
        C.run(specs, p, pred, planner)
    assert set(seen) <= set(keys)
    assert len(keys) <= len(specs) * 234                                    # 18 + 36 x 6 per episode at most


def test_key_json_roundtrip(small_set):
    from wf.research.dr3p.lm import key_from_json, key_to_json
    p = E.params("LR1")
    from wf.research.dr3p.lm import tree_keys
    for k in tree_keys([s for _, s in E.specs_of(small_set)][:3], p):
        assert key_from_json(key_to_json(k)) == k


# ------------------------------------------------------------------------------------------------ packed scorer

try:
    import torch
except ImportError:          # the laptop: the packed-scorer tests are skipped there and run in the ICE test job
    torch = None


def _tok():
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    snaps = sorted((QWEN_TOK / "snapshots").glob("*")) if QWEN_TOK.exists() else []
    if not snaps:
        pytest.skip("no Qwen3 tokenizer available")
    tok = transformers.AutoTokenizer.from_pretrained(str(snaps[0]))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def _tiny_qwen(tok):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048,
                                   tie_word_embeddings=True)
    m = transformers.AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa").float().eval()
    with torch.no_grad():                    # larger weights so that the test is sensitive to masking errors
        for p in m.parameters():
            p.mul_(8.0)
    return m


def test_tokens_pack_without_fallback(small_set):
    from wf.research.dr3p import pack as PK
    from wf.research.dr3p.lm import tree_keys
    tok = _tok()
    keys = tree_keys([s for _, s in E.specs_of(small_set)][:4], E.params("LR1"))
    for role in K.ROLES:
        rows, fb = PK.build_rows(tok, keys, role)
        assert fb == []
        assert sum(len(t[3]) > 0 for r in rows for t in r["targets"]) == sum(len(C.outcomes(k[2])) for k in keys)


def test_packed_equals_unpacked_on_a_tiny_qwen(small_set):
    from wf.research.dr3p import pack as PK
    from wf.research.dr3p.lm import tree_keys
    tok = _tok()
    m = _tiny_qwen(tok)
    keys = tree_keys([s for _, s in E.specs_of(small_set)][:3], E.params("LR1"))[:120]
    dev = torch.device("cpu")
    for role in K.ROLES:
        x = PK.PackedPredictor(m, tok, dev, "fp32", role, tok_budget=4096).logprobs(keys)
        y = PK.plain_logprobs(m, tok, keys, role, dev, "fp32", bs=64)
        d = np.abs(np.concatenate(x) - np.concatenate(y))
        assert d.max() < 1e-3, d.max()
        assert np.std(np.concatenate(y)) > 0.1                 # the scores are not degenerate
    # a broken mask (no isolation between continuations) must be detected by the same comparison
    rows, _ = PK.build_rows(tok, keys, "neutral")
    orig = PK.mask_for
    try:
        PK.mask_for = lambda segs, L, device=None: torch.ones(len(segs), 1, L, L, dtype=torch.bool).tril()
        z = PK.PackedPredictor(m, tok, dev, "fp32", "neutral", tok_budget=4096).logprobs(keys)
    finally:
        PK.mask_for = orig
    y = PK.plain_logprobs(m, tok, keys, "neutral", dev, "fp32", bs=64)
    assert np.abs(np.concatenate(z) - np.concatenate(y)).max() > 1e-2


def test_gather_scorer_equals_w8c_scorer(small_set):
    from wf.research.dr3p import pack as PK
    from wf.research.dr3p.lm import tree_keys
    from wf.research.w8c.lm import prompt
    tok = _tok()
    m = _tiny_qwen(tok)
    keys = tree_keys([s for _, s in E.specs_of(small_set)][:2], E.params("LR1"))[:80]
    pairs = []
    for g, h, a in keys:
        pre, reps = prompt(g, h, a, "aligned")
        pairs += [(pre, r) for r in reps]
    dev = torch.device("cpu")
    x = PK.score_pairs_gather(m, tok, pairs, dev, bs=32, dtype="fp32")
    y = np.concatenate(PK.plain_logprobs(m, tok, keys, "aligned", dev, "fp32", bs=32))
    assert np.abs(np.array(x) - y).max() < 1e-3


def test_agreement_rule():
    from wf.research.dr3p import pack as PK
    a = [np.array([-1.0, -2.0]), np.array([-0.5, -3.0, -4.0, -1.0])]
    assert PK.agreement(a, a, K.PACK_TOL)["pass"]
    b = [x + 0.3 for x in a]
    assert not PK.agreement(a, b, K.PACK_TOL)["pass"]
