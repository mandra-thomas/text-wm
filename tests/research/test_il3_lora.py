"""IL3 language-model backend on a tiny random OLMo-2 (CPU). Needs torch, peft and the OLMo-2 tokenizer (IL3_TOKENIZER)."""
from __future__ import annotations

import gzip
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
TOK = os.environ.get("IL3_TOKENIZER", "")
pytestmark = pytest.mark.skipif(not os.path.isdir(TOK), reason="set IL3_TOKENIZER to a local OLMo-2 directory")

from wf.research.il3 import measure as M  # noqa: E402
from wf.research.il3 import world as V  # noqa: E402


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    d = tmp_path_factory.mktemp("base")
    cfg = AutoConfig.from_pretrained(TOK)
    cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers = 32, 64, 2
    cfg.num_attention_heads = cfg.num_key_value_heads = 4
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:2]
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(cfg).save_pretrained(d)
    AutoTokenizer.from_pretrained(TOK).save_pretrained(d)
    return str(d)


def test_scores_match_direct_teacher_forcing(base):
    from wf.research.house import data as HD
    from wf.research.house import world as W
    from wf.research.il3 import lora as R
    lm = R.LM(base, 4, "cpu", score_bs=7)
    sd = {n: v + 0.05 * torch.randn(v.shape, generator=torch.Generator().manual_seed(1)) for n, v in lm.fresh(1).items()}
    ep = V.collect(V.Policy("tester"), 12, [3])
    keys = [(int(ep["task"][i]), tuple(ep["act"][i, :i % 6].tolist()), tuple(ep["obs"][i, :i % 6].tolist()), 6 + i)
            for i in range(12)]
    got = lm.score(sd, keys)
    for k, (t, a, o, q) in enumerate(keys):
        text, _ = HD.render(W.task_text(t), R.steps_of(a, o))
        pre = text + f"> {W.action_text(W.ACTIONS[q])}\n"
        v = []
        for ok in (True, False):
            full = pre + W.obs_text(W.ACTIONS[q], ok) + "\n"
            ids = lm.tok(full)["input_ids"]
            n0 = len(lm.tok(pre)["input_ids"])
            assert lm.tok(pre)["input_ids"] == ids[:n0]                     # the reply starts on a token boundary
            with torch.no_grad():
                lp = torch.log_softmax(lm.model(input_ids=torch.tensor([ids])).logits[0].float(), -1)
            v.append(sum(float(lp[j - 1, ids[j]]) for j in range(n0, len(ids))))
        assert got[k] == pytest.approx(v[0] - v[1], abs=2e-2)


def test_loop_resumes_and_shares_round_0(base, tmp_path):
    from wf.research.il3 import lora as R
    P = M.Probes(20, seed=4)
    kw = dict(N=24, n_pre=40, epochs=1, epochs_pre=1, rounds=3, r=4, bs=16)
    get = lambda root, c, k: {a: b for a, b in json.load(gzip.open(root / "runs" / c.key() / f"round_{k}.json.gz")).items()   # noqa: E731
                              if a not in ("sec", "train_sec")}
    lm = R.LM(base, 4, "cpu")
    fb, fp = R.Cfg(loop="feedback", **kw), R.Cfg(loop="frozen_policy", **kw)
    a = tmp_path / "a"
    assert R.run(fb, lm, a, P, float("inf"), [0.0]) and R.run(fp, lm, a, P, float("inf"), [0.0])
    assert get(a, fb, 0) == get(a, fp, 0) and get(a, fb, 1)["data_sha"] != get(a, fp, 1)["data_sha"]
    # stop after round 0, then resume with a fresh process state: the same numbers
    b = tmp_path / "b"
    calls = {"n": 0}
    orig = R.save_state

    def counting(sd, path, k):
        orig(sd, path, k)
        if k == 0:
            calls["n"] = 1
            raise KeyboardInterrupt
    R.save_state = counting
    with pytest.raises(KeyboardInterrupt):
        R.run(fb, lm, b, P, float("inf"), [0.0])
    R.save_state = orig
    assert calls["n"] == 1
    assert R.run(fb, R.LM(base, 4, "cpu"), b, P, float("inf"), [0.0])
    for k in range(3):
        x, y = get(a, fb, k), get(b, fb, k)
        assert x["data_sha"] == y["data_sha"]
        np.testing.assert_allclose(x["kl_int"], y["kl_int"], rtol=1e-4)
