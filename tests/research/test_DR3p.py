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
    # DR3's house and DR modules, byte-identical to the same files at W8c's freeze tag (checked with git, 2026-12-13)
    "wf/research/dr/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "wf/research/dr/family.py": "13a8c59fc2b49015de1930955e2ace4301aa2eeb84ff9a95e633269354ccd3ab",
    "wf/research/dr/metrics.py": "c1d35176b04e44cbdc6e39800cbae2f325b46db99054447f5e400058eecf4073",
    "wf/research/dr/run.py": "dff3ad35006a762d81b25c7d3a7eb1940ccdc6c1b3eafe343bda706cb658ae5a",
    "wf/research/dr/w6run.py": "03e01f9f469cc527ccf6550d885362b61283ced7215b64f7bdf3fc948b11e93b",
    "wf/research/house/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "wf/research/house/data.py": "2519121ffcd7a2e8234ad12d55d5cbfcb3117e0a2e4216f0070d1df420672a41",
    "wf/research/house/run.py": "dc18cf646ff3ebba1fddb70c5e047004e820151b0c2158f4733e9904c326ee28",
    "wf/research/house/world.py": "2dd05a85631d74fe8f6fee576b95bc0bc0a3e849008636db87833dabef2fedf9",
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


# ------------------------------------------------------------------------------------------------ exact policy values


def test_policy_value_of_the_exact_predictor_is_the_bayes_value(small_set):
    from wf.research.dr3p import policy as PV
    p = E.params("LR1")
    pred = C.Cached(C.Exact("LR1"))
    for _, spec in E.specs_of(small_set):
        st = PL.EpisodeState.start(spec, p)
        v = PV.value(pred, st, "voi")
        bf = C.brute_force_value("LR1", st.goal, C.freeze_hist(st.hist), st.steps_left, st.takes_left)
        assert abs(v - bf) < 1e-9
        assert PV.value(pred, st, "thr") <= bf + 1e-9


def test_path_measure_averages_to_the_policy_value():
    """W8c's path measure (expected success along the episode's own layout and look noise) and the exact policy value
    estimate the same quantity: their means over many episodes agree within sampling error, for both planners, with
    a distorted, noisy predictor."""
    from wf.research.dr3p import policy as PV
    p = E.params("LR1")
    specs = PL.make_specs(p, 77_001, 160)
    pred = C.Cached(C.Planted("LR1", "uniform", 1.5, noise=1.0, seed=3))
    for planner in ("voi", "thr"):
        path = np.array([r["xsuccess"] for r in C.run(specs, p, pred, planner, diagnostics=False)])
        val = np.array([v for v, _ in PV.episode_values(pred, specs, p, planner)])
        d = path - val
        assert abs(d.mean()) < 4 * d.std(ddof=1) / np.sqrt(len(d)) + 1e-9, (planner, d.mean(), d.std())
        assert val.std() < path.std()                 # less variance, same estimand


def test_closed_loop_reads_only_the_prefetched_tree(small_set):
    """The GPU unit scores the whole lookahead tree once; afterwards both planners, the exact policy values and every
    hybrid read the cache only (the coordinator's end-to-end costing question)."""
    from wf.research.dr3p import policy as PV
    from wf.research.dr3p.lm import tree_keys
    p = E.params("LR1")
    specs = [s for _, s in E.specs_of(small_set)]

    class Model:
        locked = False
        role = "aligned"

        def dists(self, ks):
            """Like a language model, it answers at every history, possible in the world or not: exact where the
            history is possible, uniform elsewhere, with a pessimistic shift on goal takes."""
            if Model.locked:
                raise AssertionError(f"the model was called after the prefetch: {ks[:1]}")
            out = []
            for g, h, a in ks:
                d = C.obs_dist_or_none("LR1", g, h, a)
                d = np.full(len(C.outcomes(a)), 1 / len(C.outcomes(a))) if d is None else np.array(d, float)
                if a[0] == "take":
                    q = float(np.clip(d[0], 0.02, 0.98))
                    q = 1 / (1 + np.exp(-(np.log(q / (1 - q)) - 1.0)))
                    d = np.array([q, 1 - q])
                out.append(d)
            return out
    pred = C.Cached(Model())
    pred.prefetch(tree_keys(specs, p))
    n = pred.n_scored
    Model.locked = True
    for planner in ("voi", "thr"):
        C.run(specs, p, pred, planner)
        PV.episode_values(pred, specs, p, planner)
        for mode in C.HYBRID_MODES:
            PV.episode_values(C.Cached(C.Hybrid(pred, "LR1", mode)), specs, p, planner)
        for sel in ("certain", "uncertain"):
            PV.episode_values(C.Cached(PV.Isolated(pred, "LR1", sel)), specs, p, planner)
    assert pred.n_scored == n


def test_isolated_hybrid_with_exact_predictions_is_the_oracle(small_set):
    from wf.research.dr3p import policy as PV
    p = E.params("LR1")
    specs = [s for _, s in E.specs_of(small_set)]
    ex = C.Cached(C.Exact("LR1"))
    o = [v for v, _ in PV.episode_values(ex, specs, p, "voi")]
    for sel in ("certain", "uncertain"):
        h = [v for v, _ in PV.episode_values(C.Cached(PV.Isolated(ex, "LR1", sel)), specs, p, "voi")]
        assert np.allclose(o, h)


# ------------------------------------------------------------------------------------------------ the analysis


def _synthetic(effects: dict, n_seeds=12, noise=0.01, neutral_gap=None, regret_without_gap=0.0, seed=0):
    """A planted M for the analysis: per arm, d_L, d_T*, line cost (natural), with small noise."""
    rng = np.random.default_rng(seed)
    M = {}
    for s in range(n_seeds):
        for a in K.COUPLING_ARMS:
            e = effects.get(a, {})
            dL = e.get("dL", 0.0) + noise * rng.standard_normal()
            dT = e.get("dT", 0.0) + noise * rng.standard_normal()
            c = e.get("c", 0.0) + 10 * noise * rng.standard_normal()
            tfL = 0.05 + (neutral_gap or {}).get(a, 0.0) + noise * rng.standard_normal()
            tfT = 0.90 + noise * rng.standard_normal()
            rN = 3.0 + (regret_without_gap if a in ("rp1", "rm1") else 0.0) + 10 * noise * rng.standard_normal()
            plan = {"d": {"L": dL, "T*": dT, "T": dT}, "S": 0.5 * (dL + dT),
                    "line_cost": {"natural": c, "T": c, "L": c},
                    "neutral": {"take_first": {"L": tfL, "T*": tfT}, "regret": {"natural": rN}},
                    "aligned": {"take_first": {"L": tfL + dL, "T*": tfT + dT}, "regret": {"natural": rN + c}}}
            M[(a, s)] = {"voi": plan, "thr": plan}
    return M


def test_planted_effects_are_recovered_with_every_reading_branch():
    from wf.research.dr3p import analysis as A
    A.sign_flip_p = lambda x: None
    seeds = list(range(12))
    pred = {"rp1": {"dL": 0.37, "c": 1.8}, "rph": {"dL": 0.1, "c": 0.6}, "rm1": {"dT": -0.30, "c": 0.0},
            "rmh": {"dT": -0.1, "c": 0.0}}
    P = A.primary(_synthetic(pred), seeds)
    assert A.core(P["H1"]["reading"]) == "difference (positive)"
    assert A.core(P["H2"]["reading"]) == "difference (negative)"
    assert A.core(P["H3"]["reading"]) == "difference (positive)"
    assert A.core(P["H4"]["reading"]) == "no difference"
    assert all(P[k]["attribution"] == "attributable" for k in A.PRIMARY)
    assert A.score_predictions({"primary": P}) == {"P1": "confirmed", "P2": "confirmed", "P3": "confirmed",
                                                   "P4": "confirmed"}
    # negligible: a real but tiny effect
    P = A.primary(_synthetic({"rp1": {"dL": 0.02}}, noise=0.002), seeds)
    assert "negligible" in P["H1"]["reading"]
    assert A.score_predictions({"primary": P})["P1"] == "falsified"
    # not determined: noise far larger than the margin
    P = A.primary(_synthetic({}, noise=0.2), seeds)
    assert A.core(P["H1"]["reading"]) == "not determined"
    # not computed: too few seeds
    P = A.primary(_synthetic(pred, n_seeds=5), list(range(5)))
    assert all(P[k]["reading"] == "not computed" for k in A.PRIMARY)
    # not attributable: the arms differ without the line too
    P = A.primary(_synthetic(pred, neutral_gap={"rp1": 0.2}), seeds)
    assert P["H1"]["attribution"] == "not attributable" and "not attributable" in P["H1"]["full_reading"]
    assert A.score_predictions({"primary": P})["P1"] == "undecided (qualified)"
    # the regret condition: a line cost that comes from a falling regret without the line
    M = _synthetic(pred, regret_without_gap=-3.0)
    for (a, s), m in M.items():
        if a == "rp1":
            m["voi"]["aligned"]["regret"]["natural"] = m["voi"]["neutral"]["regret"]["natural"] + 1.8 + 0.0
            m["voi"]["aligned"]["regret"]["natural"] = 3.0 + 0.01 * s % 0.03 - 1.2
    P = A.primary(M, seeds)
    assert not P["H3"]["regret_condition"] and "not shown as regret" in P["H3"]["full_reading"]
    assert P["H3"]["attribution"] == "not attributable"
    # the dose family and its shapes
    G = A.dose_family(_synthetic(pred), seeds, K.EXACT_EXCESS)
    assert A.core(G["G1"]["reading"]) == "difference (positive)" and A.core(G["G2"]["reading"]) == "difference (negative)"
    assert G["shape"]["G1 premature, informed side"]["shape"] == "graded"
    G = A.dose_family(_synthetic({"rp1": {"dL": 0.37}}), seeds, K.EXACT_EXCESS)
    assert G["shape"]["G1 premature, informed side"]["shape"] == "step"
    G = A.dose_family(_synthetic({"rp1": {"dL": 0.37}, "rph": {"dL": 0.37}}), seeds, K.EXACT_EXCESS)
    assert G["shape"]["G1 premature, informed side"]["shape"] == "saturating"


def test_zero_spread_and_qualified_predictions_and_dose_conditions():
    from wf.research.dr3p import analysis as A
    A.sign_flip_p = lambda x: None
    seeds = list(range(12))
    # zero spread: every seed exactly 0 -> not determined (never "no difference"); prediction undecided
    P = A.primary(_synthetic({}, noise=0.0), seeds)
    assert P["H1"]["reading"].startswith("not determined") and P["H1"]["attribution"] == "attribution not determined"
    assert A.score_predictions({"primary": P})["P1"] == "undecided"
    # a qualified difference of the wrong sign, and a qualified H4 difference: undecided, never falsified
    pred = {"rp1": {"dL": -0.37, "c": 1.8}, "rm1": {"dT": -0.30, "c": 3.0}}
    P = A.primary(_synthetic(pred, neutral_gap={"rp1": -0.2}), seeds)
    assert A.core(P["H1"]["reading"]) == "difference (negative)" and P["H1"]["qualifiers"]
    assert A.score_predictions({"primary": P})["P1"] == "undecided (qualified)"
    M = _synthetic(pred)
    for (a, s), m in M.items():                 # rm1's cost appears only as a falling regret without the line
        if a == "rm1":
            m["voi"]["neutral"]["regret"]["natural"] = 3.0 - 3.0 + 0.001 * s
            m["voi"]["aligned"]["regret"]["natural"] = 3.0 + 0.001 * s
    P = A.primary(M, seeds)
    assert A.core(P["H4"]["reading"]) == "difference (positive)" and P["H4"]["qualifiers"]
    assert A.score_predictions({"primary": P})["P4"] == "undecided (qualified)"
    # the dose family carries attribution and the regret condition
    M = _synthetic({"rp1": {"c": 1.8}, "rph": {"c": 0.9}})
    for (a, s), m in M.items():
        if a in ("rp1", "rph"):
            m["voi"]["aligned"]["regret"]["natural"] = 3.0 + 0.01 * (s % 3)       # with-line regret flat over dose
            m["voi"]["neutral"]["regret"]["natural"] = 3.0 - m["voi"]["line_cost"]["natural"]
    G = A.dose_family(M, seeds, K.EXACT_EXCESS)
    assert A.core(G["G3"]["reading"]) == "difference (positive)"
    assert not G["G3"]["regret_condition"] and "not shown as regret" in G["G3"]["full_reading"]
    assert G["G3"]["attribution"] == "not attributable"


def test_version_file_must_match_the_frozen_versions(tmp_path):
    import json as _json
    from wf.research.dr3p import analysis as A
    V = K.VERSIONS["minimal"]
    good = {"version": "minimal", "arms": list(V["arms"]), "seeds": list(K.SEED_ORDER[:V["n_seeds"]]),
            "n_per_stratum": K.N_PER_STRATUM}
    (tmp_path / "version.json").write_text(_json.dumps(good))
    assert A.read_version(tmp_path)["version"] == "minimal"
    for bad in ({**good, "seeds": good["seeds"][:-1]}, {**good, "arms": ["rm1", "r0"]},
                {**good, "n_per_stratum": K.N_PER_STRATUM + 1}):
        (tmp_path / "version.json").write_text(_json.dumps(bad))
        with pytest.raises(ValueError):
            A.read_version(tmp_path)


# ------------------------------------------------------------------------------------------------ the GPU job's control


def test_runlist_groups_seeds_and_the_guard_skips_whole_seeds(tmp_path, monkeypatch):
    import time as _time
    from types import SimpleNamespace
    from wf.research.dr3p import gate as G
    from wf.research.dr3p import lm as LM
    rl = tmp_path / "runlist.txt"
    rl.write_text("rm1 1401\nr0 1401\nrp1 1401\nrm1 1402\nr0 1402\nrp1 1402\n")
    assert LM.read_runlist(rl) == [(1401, ["rm1", "r0", "rp1"]), (1402, ["rm1", "r0", "rp1"])]

    clock = {"t": 1_000_000.0}

    class FakeTime:
        @staticmethod
        def time():
            return clock["t"]

        @staticmethod
        def strftime(*x):
            return _time.strftime(*x)
    monkeypatch.setattr(LM, "time", FakeTime)

    class R:
        def __init__(self):
            self.out, self.commit, self.want, self.unit_sec, self.ran = tmp_path / "lm", "c" * 40, {}, [], []

        def run(self, arm, seed, meta):
            self.ran.append((arm, seed))
            self.unit_sec.append(100.0)
            clock["t"] += 100.0                        # each model takes 100 s
    monkeypatch.setattr(G, "gate_a", lambda a, m: {"pass": True})
    monkeypatch.setattr(G, "gate_b", lambda r, arm, seed, a: {"pass": True})
    # time for exactly one seed: 3 x 100 x 1.15 + 30 = 375 s needed per seed
    r = R()
    a = SimpleNamespace(out=str(tmp_path / "lm"), runlist=str(rl), stop_at=clock["t"] + 500, est_unit_sec=100.0)
    LM.run_all(r, a, {})
    assert r.ran == [("rm1", 1401), ("r0", 1401), ("rp1", 1401)]
    assert (tmp_path / "lm" / "r0" / "seed1402" / "NOT_RUN.json").exists()
    # gate B failing after the first model stops everything
    monkeypatch.setattr(G, "gate_b", lambda r, arm, seed, a: {"pass": False})
    r = R()
    a.stop_at = clock["t"] + 10_000
    LM.run_all(r, a, {})
    assert r.ran == [("rm1", 1401)]
    # gate A failing: nothing runs
    monkeypatch.setattr(G, "gate_a", lambda a, m: {"pass": False})
    r = R()
    LM.run_all(r, a, {})
    assert r.ran == []


def test_gate_a_fails_closed(tmp_path):
    import json as _json
    from types import SimpleNamespace
    from wf.research.dr3p import gate as G
    refs = tmp_path / "refs"
    refs.mkdir()
    V = K.VERSIONS["minimal"]
    seeds = list(K.SEED_ORDER[:V["n_seeds"]])
    (refs / "version.json").write_text(_json.dumps({"version": "minimal", "arms": list(V["arms"]), "seeds": seeds,
                                                    "n_per_stratum": K.N_PER_STRATUM}))
    (refs / "runlist.txt").write_text("".join(f"{a} {s}\n" for s in seeds for a in K.run_order(V["arms"])))
    a = SimpleNamespace(episodes=str(refs), commit="c" * 40, runlist=str(refs / "runlist.txt"),
                        dr3_metrics=str(tmp_path / "missing.json"), dr3_runs=str(tmp_path / "none"))
    g = G.gate_a(a, {})
    assert not g["pass"]
    assert not g["criteria"]["prep"]["ok"] and not g["criteria"]["dr3_metrics"]["ok"]
    assert not g["criteria"]["adapters"]["ok"] and not g["criteria"]["episodes"]["ok"]
    assert g["criteria"]["version"]["ok"]
    (refs / "prep_ok.json").write_text(_json.dumps({"commit": "d" * 40, "tests_passed": True}))
    assert not G.gate_a(a, {})["criteria"]["prep"]["ok"]                 # another commit
    (refs / "runlist.txt").write_text("rm1 1401\n")
    assert not G.gate_a(a, {})["criteria"]["version"]["ok"]              # runlist is not the version


def test_min_rate_matches_the_costing():
    from wf.research.dr3p import gate as G
    # minimal version, 2 h 25 min limit: 8 complete seeds of 3 models need far less than the costed 700 seq/s
    r = G.min_rate(3, 2 * 3600 + 25 * 60)
    assert 200 < r < 700
