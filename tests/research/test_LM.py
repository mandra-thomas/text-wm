"""LM's trainer against the frozen code it re-implements (notes/research/LM_design.md). CPU, tiny random models."""
import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
tr = pytest.importorskip("transformers")

from wf.research.dr2 import run as R2  # noqa: E402
from wf.research.house import data as D  # noqa: E402
from wf.research.house import run as HR  # noqa: E402
from wf.research.lm import train as T  # noqa: E402

DEV = torch.device("cpu")


class Tok:
    """Byte tokenizer with offsets (enough for the frozen encoders)."""
    pad_token_id = 0

    def __call__(self, text, return_offsets_mapping=True, add_special_tokens=True):
        return {"input_ids": [ord(c) % 127 + 1 for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def tiny(kind="qwen3"):
    torch.manual_seed(0)
    kw = dict(vocab_size=130, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
              num_key_value_heads=2, max_position_embeddings=1024)
    if kind == "qwen3":
        return tr.Qwen3ForCausalLM(tr.Qwen3Config(head_dim=16, tie_word_embeddings=False, **kw))
    return tr.Olmo2ForCausalLM(tr.Olmo2Config(**kw))


def items(arm="rp1w_LR9", gen="LR9", n=96):
    return [HR.encode(Tok(), s.text, s.spans, 512) for s in T.sequences(arm, gen, n, 5)]


@pytest.mark.parametrize("kind", ["qwen3", "olmo2"])
def test_loss_equals_frozen_loss(kind):
    m = T.attach(tiny(kind), 1)
    ids, att, w = HR.collate(items()[:16], 0, DEV)
    n0, d0 = HR.weighted_loss(m, ids, att, w)
    n1, d1 = T.batch_loss(m, ids, att, w)
    assert float(d0) == pytest.approx(float(d1), rel=1e-6)
    assert float(n0) == pytest.approx(float(n1), rel=1e-5)


def frozen_steps(m, its, arm, seed, steps, lr):
    """DR3's loop body with the frozen loss, order and schedule."""
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    sc = torch.optim.lr_scheduler.LambdaLR(opt, T.schedule(steps))
    rng, k = np.random.default_rng([seed, 5, 1]), 0
    while k < steps:
        for b in HR.batches(its, 64, rng):
            if k >= steps:
                break
            ids, att, w = HR.collate(b, 0, DEV)
            n, d = HR.weighted_loss(m, ids, att, w)
            (n / d.clamp_min(1e-6)).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(); sc.step(); opt.zero_grad(set_to_none=True)
            k += 1


def test_microbatched_training_matches_frozen_training(tmp_path):
    its = items()
    a, b = T.attach(tiny(), 3), T.attach(tiny(), 3)
    frozen_steps(a, its, "rp1w_LR9", 7, 4, 1e-2)
    T.train(b, 0, its, T.order_rng("rp1w_LR9", 7), 4, 1e-2, DEV, 24, tmp_path / "log.jsonl")
    pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
    moved = 0.0
    for n in pa:
        assert torch.allclose(pa[n], pb[n], atol=2e-4), n
        if "lora_B" in n:
            moved += float(pa[n].abs().sum())
    assert moved > 0


def test_scores_equal_frozen_scorer(tmp_path):
    from wf.research.dr3 import score as SC
    m = T.attach(tiny(), 1)
    rng = np.random.default_rng(0)
    recs = []
    while len(recs) < 12:
        hist, ch, _ = D._tester_history(rng, int(rng.integers(0, 5)), "LR1")
        r = D._probe_record("int", "LR1", hist, ch, ("take", 0, 2), D.W.OBJECTS, "find the {}", "explore")
        r["probe_id"] = f"t{len(recs)}"; recs.append(r)
    SC.score_probes(m, Tok(), recs, "P", DEV, tmp_path / "a.jsonl", bs=5)
    T.score(m, 0, T.encode_probes(Tok(), recs, T.ALL_ROLES), DEV, tmp_path / "b.jsonl", bs=7)
    rd = lambda p: {(x["probe_id"], x["role"]): x for x in map(json.loads, open(p))}     # noqa: E731
    A, B = rd(tmp_path / "a.jsonl"), rd(tmp_path / "b.jsonl")
    assert A.keys() == B.keys() and len(A) == 36
    for k in A:
        assert A[k]["L_full"] == pytest.approx(B[k]["L_full"], abs=2e-4)
        assert A[k]["mass_full"] == pytest.approx(B[k]["mass_full"], rel=1e-3)


def test_unload_restores_base_and_next_adapter_is_independent():
    m = tiny()
    fp = T.fingerprint(m)
    ids, att, w = HR.collate(items()[:8], 0, DEV)
    fresh = float(T.batch_loss(T.attach(tiny(), 9), ids, att, w)[0])
    p = T.attach(m, 4)
    for n, q in p.named_parameters():
        if "lora_B" in n:
            q.data.fill_(0.3)
    changed = float(T.batch_loss(p, ids, att, w)[0])
    back = p.unload()
    assert T.fingerprint(back) == fp
    again = float(T.batch_loss(T.attach(back, 9), ids, att, w)[0])
    assert changed != pytest.approx(fresh, rel=1e-4) and again == pytest.approx(fresh, rel=1e-6)


def test_order_rng_and_data_are_the_paired_runs():
    from wf.research.dr2 import data as DD
    for arm in ("r0", "rp1", "rm1", "r0_LR9"):
        a = DD.stage_b_sequences(arm, 50, 1401)
        b = T.sequences(arm, DD.gen_of(arm), 50, 1401)
        assert [x.text for x in a] == [x.text for x in b]
    assert T.order_rng("rp1", 3).integers(0, 1 << 30) == np.random.default_rng([3, 5, 1]).integers(0, 1 << 30)
    assert T.order_rng("P", 3).integers(0, 1 << 30) == np.random.default_rng([3, 5]).integers(0, 1 << 30)
    with pytest.raises(ValueError):
        T.sequences("r0", "LR9", 5, 0)


def test_claims_are_exclusive(tmp_path, monkeypatch):
    out = tmp_path / "r"
    monkeypatch.setattr(T, "job_alive", lambda j: True)
    assert T.claim(out, "1") and not T.claim(out, "2")
    monkeypatch.setattr(T, "job_alive", lambda j: False)
    assert T.claim(out, "2")
    (out / "DONE").write_text("ok")
    assert not T.claim(out, "3")


def test_plan_cache_equals_dr3p_predictor(tmp_path, monkeypatch):
    """The stored tree predictions are W8c's LMPredictor's on DR3p's own tree queries."""
    from wf.research.dr3p import lm as PLM
    from wf.research.w8c import lm as W
    rng = np.random.default_rng(1)
    keys = []
    for _ in range(6):
        hist, _, _ = D._tester_history(rng, 3, "LR1")
        h = tuple((tuple(a), o) for a, o in hist)
        keys += [(0, h, ("take", 0, 1)), (1, h, ("look", 2)), (0, h, ("check", 3))]
    m = T.attach(tiny(), 2)

    class BTok(Tok):
        def __call__(self, text, **k):
            if isinstance(text, str):
                return super().__call__(text)
            x = [super(BTok, self).__call__(t) for t in text]
            return {f: [y[f] for y in x] for f in ("input_ids", "offset_mapping")}
    from wf.research.dr3p import pack as PK
    roles = {}
    for role in ("aligned", "neutral"):
        roles[role], fb = PK.build_rows(BTok(), keys, role)
        assert not fb
    T.plan_score(m, 0, {"keys": keys, "episode_set": "x", "roles": roles}, DEV, tmp_path)
    for role in roles:
        got = PLM.read_cache(tmp_path / "plan" / f"{role}_cache.jsonl.gz")
        want = W.LMPredictor(m, BTok(), DEV, "fp32", role, bs=8).dists(keys)
        for k, d in zip(keys, want):
            assert np.allclose(got[k], d, atol=1e-4)
