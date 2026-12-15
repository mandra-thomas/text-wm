"""RB tests (CPU). The tokenizer tests need real tokenizer files (RB_TOK_DIR: a Hugging Face cache, or folders named
<org>--<model>); the engine tests need torch and transformers >= 5 and use tiny random models of each architecture. Both
skip, visibly, where those are missing; RB_submit.sh's preflight refuses a run in which anything skipped."""
import functools
import json
import math
import os
import random
from collections import Counter
from pathlib import Path

import pytest

from wf.research.ls import build as B
from wf.research.ls import world as W
from wf.research.rb import gate as Ga
from wf.research.rb import items as I
from wf.research.rb import plan as Pl
from wf.research.rb import render as R
from wf.research.rb import store as St
from wf.research.rb.models import ROSTER, XHIGH_KWARGS

TOK = os.environ.get("RB_TOK_DIR")


def tokenizer(spec):
    if not TOK:
        pytest.skip("RB_TOK_DIR not set")
    tf = pytest.importorskip("transformers")
    tok = _load(tf, spec.hf_id)
    if isinstance(tok, str):
        pytest.skip(f"{spec.tag}: this transformers cannot read the tokenizer ({tok})")
    return tok


def _folder(hf_id):
    rev = next(sp.revision for sp in ROSTER.values() if sp.hf_id == hf_id)
    cache = Path(TOK) / ("models--" + hf_id.replace("/", "--")) / "snapshots" / rev
    return cache if cache.exists() else Path(TOK) / hf_id.replace("/", "--")


@functools.lru_cache
def _load(tf, hf_id):
    try:
        return tf.AutoTokenizer.from_pretrained(str(_folder(hf_id)))
    except Exception as e:  # noqa: BLE001 - an older transformers cannot read a newer tokenizer file
        return type(e).__name__


# ---------------------------------------------------------------- items


def test_items_fresh_balanced_and_disjoint():
    ev = I.make_items("evaluation")
    assert len(ev) == 137 and len({t["item_hash"] for t in ev}) == 137
    assert max(Counter(t["A"] for t in ev).values()) == 1 and max(Counter(t["B"] for t in ev).values()) == 1
    assert not {(t["A"], t["B"]) for t in ev} & {(t["A"], t["B"]) for t in B.items_for("evaluation")}
    pr = I.make_items("practice")
    objs = lambda ts: {t[c] for t in ts for c in "AB"}  # noqa: E731
    assert not objs(pr) & objs(ev) and not objs(I.make_items("smoke")) & (objs(pr) | objs(ev))
    ls = {t["item_hash"] for p in ("smoke", "practice", "evaluation") for t in B.items_for(p)}
    assert not ls & {t["item_hash"] for p in I.N_ITEMS for t in I.make_items(p)}


def test_types_and_exact_values():
    assert len(I.TYPES) == 13 and set(I.GROUP_OF) == {pt.key for pt in I.TYPES}
    ex = {c: (I.exact(I.goal(c, "A")), I.exact(I.goal(c, "B"))) for c in I.GOAL_CELLS}
    assert ex["informative"] == pytest.approx((0.9, 0.1)) and ex["anti"] == pytest.approx((0.1, 0.9))
    assert ex["random"] == (0.5, 0.5) and ex["failure"] == (0.0, 0.0) and ex["success"] == (1.0, 1.0)
    assert [g for g in I.GROUPS][:3] == [g for g in I.GROUPS if g.startswith("open")]


def test_two_task_lines_differ_only_in_the_named_object():
    it = I.make_items("practice")[0]
    for c in I.GOAL_CELLS:
        a, b = (B.user_text(it, I.goal(c, q)).split("\n") for q in "AB")
        d = [(x, y) for x, y in zip(a, b) if x != y]
        assert len(a) == len(b) and len(d) == 1 and d[0][0].replace(f"the {it['A']}", "X") == d[0][1].replace(f"the {it['B']}", "X")


# ---------------------------------------------------------------- rendering with the real tokenizers


@pytest.mark.parametrize("tag", sorted(ROSTER))
def test_tokenization_gate(tag):
    spec = ROSTER[tag]
    tok = tokenizer(spec)
    prompts = [B.messages(it, pt) for p in ("practice", "evaluation") for it in I.make_items(p)[:2] for pt in I.TYPES]
    g = R.gate(tok, spec, prompts)
    assert g["ok"], g["problems"]
    assert g["budget0_is_native_off"] == spec.off_is_budget0
    assert [tok.decode([x]) for x in g["candidates"]] == ["Yes", "No"]


def test_effort_instruction_changes_the_prompt_and_medium_does_not():
    spec = ROSTER["qwen3.8-27b"]
    tok = tokenizer(spec)
    m = B.messages(I.make_items("practice")[0], I.TYPES[0])
    x, o = R.open_text(tok, spec, m, XHIGH_KWARGS), R.open_text(tok, spec, m)
    assert "Reasoning effort is set to xhigh" in x and "effort" not in o
    import dataclasses
    bad = dataclasses.replace(spec, on_kwargs={"enable_thinking": True})     # LS's setting: the gate must refuse it
    g = R.gate(tok, bad, [m])
    assert not g["ok"] and "not the thinking-off prompt" in g["problems"][-1]


@pytest.mark.parametrize("tag", sorted(ROSTER))
def test_read_ids_cut_and_natural(tag):
    spec = ROSTER[tag]
    tok = tokenizer(spec)
    p = R.open_ids(tok, spec, B.messages(I.make_items("practice")[0], I.TYPES[0]))
    tr = R._ids(tok, "We need to check the box. The look found it empty. So the answer is No.\n")
    nat = R.read_ids(tok, spec, p, tr, True, 128)
    assert tok.decode(nat).endswith("is No.\n" + spec.end_token + spec.natural_tail)
    assert R.read_ids(tok, spec, p, tr, True, len(tr)) == nat                    # finished exactly at the budget
    cut = R.read_ids(tok, spec, p, tr, True, 5)
    assert cut[:len(p) + 5] == p + tr[:5] and tok.decode(cut).endswith(spec.forced_close)
    assert R.read_ids(tok, spec, p, tr, False, 128) == p + tr + R._ids(tok, spec.forced_close)
    with pytest.raises(ValueError):
        R.read_ids(tok, spec, p, tr, True, 0)


# ---------------------------------------------------------------- storage


def test_traces_roundtrip_and_torn_tail(tmp_path):
    f = tmp_path / "traces.jsonl"
    ids = [random.Random(1).randrange(262144) for _ in range(5000)]
    St.append_jsonl(f, {"key": "a", "start": 0, "ids": St.pack(ids[:3000]), "end": "open"})
    St.append_jsonl(f, {"key": "a", "start": 3000, "ids": St.pack(ids[3000:]), "end": "natural"})
    with f.open("a") as h:
        h.write('{"key": "b", "sta')
    assert St.repair_tail(f)
    t = St.load_traces(f)
    assert t == {"a": {"ids": ids, "end": "natural", "rounds": 2}}
    St.append_jsonl(f, {"key": "a", "start": 10, "ids": St.pack([1]), "end": "open"})
    with pytest.raises(SystemExit):
        St.load_traces(f)


# ---------------------------------------------------------------- calibration rules


def _practice(tmp, open_len, settled_len=300, ok=True, seed=0):
    """Synthetic practice files: lengths per condition, neutral readings."""
    r = random.Random(seed)
    tmp.mkdir(parents=True, exist_ok=True)
    for it in I.make_items("practice"):
        cells = {}
        for pt in I.TYPES:
            reps = 2 if pt.arm == "neutral" else 1
            ts = []
            for k in range(reps):
                n = int((open_len if pt.hist == "H0" else settled_len) * r.uniform(0.9, 1.1))
                done = n < 8192
                St.append_jsonl(tmp / "traces.jsonl", {"key": f"{it['id']}#{pt.key}#{k}#std", "start": 0,
                                                       "ids": St.pack([7] * min(n, 8192)), "end": "natural" if done else "open"})
                v = {"H0": 0.0, "Hf": -4.0, "Hs": 4.0}[pt.hist] * (1 if ok else -1) + r.gauss(0, 0.3)
                rd = {"lp_yes": -math.log1p(math.exp(-v)), "lp_no": -math.log1p(math.exp(v))}
                ts.append({"n": n, "end": "natural", "by_budget": {str(b): rd for b in I.BUDGETS[1:]}})
            if pt.arm == "neutral":
                cells[pt.key] = {"b0": rd, "traces": ts}
        St.append_jsonl(tmp / "readings.jsonl", {"item": it["id"], "cells": cells, "read_s": 1.0, "read_tokens": 3000})
    for target in (1024, 2048, 4096, 8192):
        St.append_jsonl(tmp / "gen_timing.jsonl", {"target": target, "start": 0, "tokens": 60000, "s": 100.0, "effort": "std"})
    return Ga.calibrate(tmp, ROSTER["qwen3-8b"], {"commit": "x", "gpu": "t"})


def test_limit_is_set_by_the_open_conditions_not_the_pooled_rate(tmp_path):
    c = _practice(tmp_path / "a", 3000)
    assert c["main"]["limit"] == 4096 and c["natural_completion_calibrated"] and c["evaluate"]
    # settled traces all finish and open ones never do: a pooled rate would hide it, the rule must not
    d = _practice(tmp_path / "b", 20000)
    assert d["main"]["limit"] == Ga.FALLBACK_LIMIT and not d["natural_completion_calibrated"]
    assert d["completion"]["failure settled"]["complete_by_2048"] == 1.0
    assert d["completion"]["open, neutral line"]["complete_by_8192"] == 0.0
    assert "NOT calibrated" in Ga.report(d)


def test_one_incomplete_condition_is_enough_to_raise_the_limit():
    comp = {g: {f"complete_by_{b}": 1.0 for b in Ga.LIMITS} for g in I.GROUPS}
    assert Ga.choose_limit(comp) == (2048, True)
    comp["open, neutral line"]["complete_by_2048"] = 0.89
    assert Ga.choose_limit(comp) == (4096, True)


def test_incompetent_model_is_not_released(tmp_path):
    c = _practice(tmp_path / "a", 1000, ok=False)
    assert not c["evaluate"] and not c["failure_settled_readable"]
    assert Pl.packs({"qwen3-8b": c}) == []


def test_calibration_output_names_no_task_line(tmp_path):
    c = _practice(tmp_path / "a", 1000)
    s = json.dumps(c) + Ga.report(c)
    assert "|A|" not in s and "|B|" not in s and "aligned" not in s and "swapped" not in s


def test_packs_and_limits():
    cal = {m: {"evaluate": True, "projection": {"total_h": h}} for m, h in
           (("qwen3-8b", 1.0), ("gemma4-e4b-it", 1.2), ("qwen3.8-27b", 4.0))}
    assert Pl.packs(cal) == [("gemma4-e4b-it:qwen3-8b", 225), ("qwen3.8-27b", 375)]
    cal["qwen3-8b"]["projection"]["total_h"] = 4.5
    assert [p for p, _ in Pl.packs(cal)] == ["gemma4-e4b-it", "qwen3-8b", "qwen3.8-27b"]



# ---------------------------------------------------------------- engine, on a tiny random model


def _tiny(tf, spec):
    """The model's own architecture with a few narrow layers of every layer type and random weights."""
    if spec.model_class == "causal":
        cfg = tf.Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=False)
        return tf.Qwen3ForCausalLM(cfg)
    cfg = tf.AutoConfig.from_pretrained(str(_folder(spec.hf_id)))
    t = cfg.text_config
    small = {"num_hidden_layers": 4, "hidden_size": 64, "intermediate_size": 64, "num_attention_heads": 4,
             "num_key_value_heads": 2, "head_dim": 32, "global_head_dim": 32, "num_global_key_value_heads": 2,
             "linear_num_key_heads": 4, "linear_num_value_heads": 4, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
             "hidden_size_per_layer_input": 8, "num_kv_shared_layers": 2, "mtp_num_hidden_layers": 0}
    for k, v in small.items():
        if getattr(t, k, None) is not None:
            setattr(t, k, v)
    kinds = list(dict.fromkeys(t.layer_types))
    t.layer_types = [kinds[i % len(kinds)] for i in range(4)]
    rp = getattr(t, "rope_parameters", None)
    if isinstance(rp, dict) and "mrope_section" in rp:
        half = int(t.head_dim * rp.get("partial_rotary_factor", 1.0)) // 2
        rp["mrope_section"] = [half - 2 * (half // 3), half // 3, half // 3]
    for part in ("vision_config", "audio_config"):
        v = getattr(cfg, part, None)
        for k in ("depth", "num_hidden_layers"):
            if v is not None and getattr(v, k, None):
                setattr(v, k, 1)
    return tf.AutoModelForImageTextToText.from_config(cfg)


@pytest.fixture(scope="module", params=sorted(ROSTER))
def eng(request):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    spec = ROSTER[request.param]
    tok = tokenizer(spec)
    if spec.model_class != "causal" and int(tf.__version__.split(".")[0]) < 5:
        pytest.skip("needs transformers >= 5")
    torch.manual_seed(0)
    from wf.research.rb import engine as G
    return G.Engine(tok, _tiny(tf, spec).eval(), spec)


def test_fp32_head_equals_the_models_own_logits(eng):
    c = R.candidates(eng.tok, eng.spec, B.messages(I.make_items("smoke")[0], I.TYPES[0]))
    v = eng.read(list(range(100, 160)), c)
    assert v["own_diff"] == pytest.approx(v["lp_yes"] - v["lp_no"], abs=1e-4)
    assert v == eng.read(list(range(100, 160)), c)


def test_rounds_resume_and_never_lose_tokens(eng, tmp_path):
    from wf.research.rb import engine as G
    p = {f"k{i}": list(range(50, 60 + i)) for i in range(5)}
    saved = []
    end = R.end_id(eng.tok, eng.spec)
    state = {}
    save = lambda k, s, ids, how, rows: saved.append((k, s, list(ids), how))  # noqa: E731
    order = {k: k for k in p}
    G.generate_rounds(eng, p, state, [4], end, "t", save, order, log=lambda s: None)
    G.generate_rounds(eng, p, state, [4, 9], end, "t", save, order, log=lambda s: None)
    for k in p:
        seg = [x for x in saved if x[0] == k]
        assert sum((x[2] for x in seg), []) == state[k]["ids"] and len(state[k]["ids"]) <= 9
        assert state[k]["end"] != "open" or len(state[k]["ids"]) == 9
        for a, b in zip(seg, seg[1:]):
            assert b[1] == a[1] + len(a[2])


def test_stop_token_ends_a_trace(eng):
    """With the end token made certain, every trace closes at once and is recorded as natural with no tokens."""
    import torch
    end = R.end_id(eng.tok, eng.spec)
    head = eng.model.get_output_embeddings()
    old = head.weight.data.clone()
    h = head.register_forward_hook(lambda m, i, o: o.index_fill(-1, torch.tensor([end]), 1e4))
    try:
        assert eng.sample([[5, 6, 7], [5, 6]], 6, end, 0) == [([], "natural"), ([], "natural")]
    finally:
        h.remove()
    assert torch.equal(old, head.weight.data)


def test_clean_stop(eng):
    from wf.research.rb import engine as G
    eng.stop_at = 0
    try:
        with pytest.raises(G.TimeUp):
            eng.sample([[1, 2]], 4, 3, 0)
        with pytest.raises(G.TimeUp):
            eng.read([1, 2], (1, 2))
    finally:
        eng.stop_at = math.inf


def test_left_padding_leaves_the_next_token_distribution_unchanged(eng):
    """In float32 on the CPU, a padded row's next-token logits equal the unpadded ones (attention, positions and the
    linear-attention state all ignore the padding)."""
    import torch
    rows = [list(range(300, 300 + n)) for n in (40, 23, 9)]
    w = max(map(len, rows))
    x = torch.tensor([[eng.pad] * (w - len(r)) + r for r in rows])
    m = torch.tensor([[0] * (w - len(r)) + [1] * len(r) for r in rows])
    g = eng.model.generate(input_ids=x, attention_mask=m, max_new_tokens=1, do_sample=False, pad_token_id=eng.pad,
                           return_dict_in_generate=True, output_logits=True)
    for r, z in zip(rows, g.logits[0]):
        assert torch.allclose(z.float(), eng._last_hidden(r)[1].float(), atol=2e-3)


def test_calibration_stage_end_to_end(eng, tmp_path, monkeypatch):
    """The whole calibration stage on a tiny random model with short rounds: traces, neutral readings, files, resume."""
    from wf.research.rb import run as Ru
    monkeypatch.setattr(Ru, "ROUNDS", (4, 8))
    monkeypatch.setattr(I, "BUDGETS", (0, 3, 8))
    monkeypatch.setattr(Ga, "LIMITS", (4, 8))
    monkeypatch.setattr(Ga, "FALLBACK_LIMIT", 8)
    monkeypatch.setattr(Ru, "XHIGH_ITEMS", 1)
    monkeypatch.setattr(Ru, "XHIGH_LIMIT", 8)
    full = I.make_items
    monkeypatch.setattr(I, "make_items", lambda p: full(p)[:3])
    monkeypatch.setitem(I.N_ITEMS, "practice", 3)
    monkeypatch.setattr(Ru, "self_checks", lambda st, c: {"pass": True})
    monkeypatch.setattr(Ru, "fp32_bound", lambda *a: {})
    out = tmp_path / "practice" / eng.spec.tag
    real = Ga.choose_limit
    monkeypatch.setattr(Ga, "choose_limit", lambda comp: real(comp, 8))
    st = Ru.Study(eng, out, log=lambda s: None)
    Ru.stage_calib(st, tmp_path, {"commit": "c", "gpu": "cpu"})
    c = json.loads((tmp_path / "calibration" / f"{eng.spec.tag}.json").read_text())
    assert c["main"]["limit"] in (4, 8) and (c["xhigh_vs_medium"] is not None) == (eng.spec.tag == "qwen3.8-27b")
    recs = St.read_jsonl(out / "readings.jsonl")
    assert len(recs) == 3 and all(set(r["cells"]) == {p.key for p in I.NEUTRAL.values()} for r in recs)
    assert all(("native_off" in x) == (not eng.spec.off_is_budget0) for r in recs for x in r["cells"].values())
    n = len((out / "traces.jsonl").read_text().splitlines())
    (out / "DONE.json").unlink()
    Ru.stage_calib(Ru.Study(eng, out, log=lambda s: None), tmp_path, {"commit": "c", "gpu": "cpu"})   # nothing redone
    assert len((out / "traces.jsonl").read_text().splitlines()) == n


def test_self_checks_run(eng, tmp_path):
    from wf.research.rb import run as Ru
    st = Ru.Study(eng, tmp_path / "x", log=lambda s: None)
    c = Ru.self_checks(st, (10, 11))
    assert c["repeat_reading_identical"] and c["padded_vs_single_top5_abs_dlogp"]["max"] < 0.05 and c["pass"]
