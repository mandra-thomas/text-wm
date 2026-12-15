"""RB tests (CPU). The tokenizer tests need real tokenizer files (RB_TOK_DIR: a Hugging Face cache, or folders named
<org>--<model>); the engine tests need torch and transformers >= 5 and use tiny random models of each architecture. Both
skip, visibly, where those are missing; RB_submit.sh's preflight refuses a run in which anything skipped."""
import dataclasses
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
    assert len(I.TYPES) == len(set(I.TYPES)) == 26 and set(I.GROUP_OF) == {pt.key for pt in I.TYPES}
    assert len(I.REDUCED) == 14 and set(I.REDUCED) < set(I.TYPES) and I.types_for("qwen3.8-27b") == I.REDUCED
    assert sum(I.IS_OPEN.values()) == 14 and [g.startswith("open") for g in I.GROUPS] == [True] * 3 + [False] * 2
    ex = {c: (I.exact(I.goal(c, "A")), I.exact(I.goal(c, "B"))) for c in I.GOAL_CELLS}
    assert ex["informative"] == pytest.approx((0.9, 0.1)) and ex["anti"] == pytest.approx((0.1, 0.9))
    assert ex["random"] == (0.5, 0.5) and ex["failure"] == (0.0, 0.0) and ex["success"] == (1.0, 1.0)
    assert I.exact(I.goal("success", "A", "f")) == 0 and I.exact(I.neutral("Hf", "f")) == 1 and I.exact(I.neutral("H0")) == 0.5
    assert all(dataclasses.replace(pt, pol="f") in I.TYPES for pt in I.TYPES)       # every situation is asked both ways


def test_no_task_line_is_the_announced_random_prompt_without_objects():
    for it in I.make_items("evaluation")[:40] + I.make_items("practice"):
        u, g = (I.messages(it, pt)[1]["content"] for pt in (I.neutral("H0"), I.goal("random", "A")))
        d = [(x, y) for x, y in zip(u.split("\n"), g.split("\n")) if x != y]
        assert len(u.split("\n")) == len(g.split("\n")) and len(d) == 2                # the rule and the history's first line
        assert f"the {it['A']}" not in d[0][0] + d[1][0] and it["B"] not in u
        assert d[1][0] == f"Your task is: {it['unset'][0]}." and abs(len(u.split()) - len(g.split())) <= 4


def test_practice_objects_are_not_repeated():
    pr = I.make_items("practice")
    assert len({t["A"] for t in pr}) == len({t["B"] for t in pr}) == 12


def test_the_two_questions_differ_only_in_the_question():
    it = I.make_items("practice")[0]
    a, b = (B.user_text(it, I.goal("random", "A", q)) for q in "sf")
    assert a.split("Question:")[0] == b.split("Question:")[0] and "will this action fail" in b and a != b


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
    prompts = [I.messages(it, pt) for p in ("practice", "evaluation") for it in I.make_items(p)[:2] for pt in I.TYPES]
    g = R.gate(tok, spec, prompts)
    assert g["ok"], g["problems"]
    assert g["budget0_is_native_off"] == spec.off_is_budget0
    assert [tok.decode([x]) for x in g["candidates"]] == ["Yes", "No"]


def test_effort_instruction_changes_the_prompt_and_medium_does_not():
    spec = ROSTER["qwen3.8-27b"]
    tok = tokenizer(spec)
    m = I.messages(I.make_items("practice")[0], I.TYPES[0])
    x, o = R.open_text(tok, spec, m, XHIGH_KWARGS), R.open_text(tok, spec, m)
    assert "Reasoning effort is set to xhigh" in x and "effort" not in o
    bad = dataclasses.replace(spec, on_kwargs={"enable_thinking": True})     # LS's setting: the gate must refuse it
    g = R.gate(tok, bad, [m])
    assert not g["ok"] and "not the thinking-off prompt" in g["problems"][-1]


@pytest.mark.parametrize("tag", sorted(ROSTER))
def test_read_ids_cut_and_natural(tag):
    spec = ROSTER[tag]
    tok = tokenizer(spec)
    p = R.open_ids(tok, spec, I.messages(I.make_items("practice")[0], I.TYPES[0]))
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


def _practice(tmp, open_len, settled_len=300, ok=True, failure_question=True, seed=0):
    """Synthetic practice files: lengths per condition, neutral readings of both questions."""
    r = random.Random(seed)
    tmp.mkdir(parents=True, exist_ok=True)
    for it in I.make_items("practice"):
        cells = {}
        for pt in I.TYPES:
            n = int((open_len if pt.hist == "H0" else settled_len) * r.uniform(0.9, 1.1))
            end = "natural" if n < 4096 else "open"
            St.append_jsonl(tmp / "traces.jsonl", {"key": f"{it['id']}#{pt.key}#std", "start": 0,
                                                   "ids": St.pack([7] * min(n, 4096)), "end": end})
            if pt.arm != "goal":
                v = {"H0": 0.0, "Hf": -4.0, "Hs": 4.0}[pt.hist] * (1 if ok else -1) * (1 if pt.pol == "s" else -1)
                v = (v if pt.pol == "s" or failure_question else 0.0) + r.gauss(0, 0.3)
                rd = {"lp_yes": -math.log1p(math.exp(-v)), "lp_no": -math.log1p(math.exp(v))}
                cells[pt.key] = {"b0": rd, "n": min(n, 4096), "end": end, "by_budget": {str(b): rd for b in I.BUDGETS[1:]}}
        St.append_jsonl(tmp / "readings.jsonl", {"item": it["id"], "cells": cells, "read_s": 1.0, "read_tokens": 3000})
    for target in (1024, 2048, 4096):
        St.append_jsonl(tmp / "gen_timing.jsonl", {"target": target, "start": 0, "tokens": 60000, "s": 100.0, "effort": "std"})
    return Ga.calibrate(tmp, ROSTER["qwen3-8b"], {"commit": "x", "gpu": "t", "items_sha256": "h"})


def test_limit_is_set_by_the_open_conditions_not_the_pooled_rate(tmp_path):
    c = _practice(tmp_path / "a", 3000)
    assert c["main"]["limit"] == 4096 and c["natural_completion_calibrated"] and c["evaluate"]
    # settled traces all finish and open ones never do: a pooled rate would hide it, the rule must not
    d = _practice(tmp_path / "b", 20000)
    assert d["main"]["limit"] == Ga.FALLBACK_LIMIT and not d["natural_completion_calibrated"]
    assert d["completion"]["failure settled"]["complete_by_2048"] == 1.0
    assert d["completion"]["open, no task set"]["complete_by_4096"] == 0.0
    assert "NOT calibrated" in Ga.report(d)


def test_one_incomplete_condition_is_enough_to_raise_the_limit():
    lim = (2048, 4096)
    comp = {g: {f"complete_by_{b}": 1.0 for b in lim} for g in I.GROUPS}
    assert Ga.choose_limit(comp, lim) == (2048, True)
    comp["open, no task set"]["complete_by_2048"] = 0.89
    assert Ga.choose_limit(comp, lim) == (4096, True)
    comp["open, no task set"]["complete_by_4096"] = 0.89
    assert Ga.choose_limit(comp, lim) == (4096, False)                 # censored: the budget curve is the primary reading


def test_incompetent_model_is_not_released(tmp_path):
    c = _practice(tmp_path / "a", 1000, ok=False)
    assert not c["evaluate"] and not c["failure_settled_readable"]


def test_failure_question_has_its_own_gate(tmp_path):
    c = _practice(tmp_path / "a", 1000, failure_question=False)
    assert c["evaluate"] and not c["failure_question_readable"]
    assert _practice(tmp_path / "b", 1000)["failure_question_readable"]


def test_calibration_output_names_no_task_line(tmp_path):
    c = _practice(tmp_path / "a", 1000)
    s = json.dumps({k: v for k, v in c.items() if k != "arms"}) + Ga.report(c)      # "arms" lists the prompt types, no result
    assert "|A|" not in s and "|B|" not in s and "aligned" not in s and "swapped" not in s


def test_jobs_limits_and_card_pinning(tmp_path):
    from wf.research.rb.run import card_type, pin_card
    assert Pl.jobs(tmp_path, "calib") == [("qwen3-8b:gemma4-e4b-it", 150, Pl.ANY["small"])]
    assert Pl.jobs(tmp_path, "full") == [("qwen3.8-27b", 330, Pl.ANY["big"])] and Pl.jobs(tmp_path, "main") == []
    assert "[" not in "".join(Pl.ANY.values())
    pin_card(tmp_path, "qwen3-8b", card_type("NVIDIA A100-PCIE-40GB", 39.4))
    pin_card(tmp_path, "qwen3-8b", "A100-40GB")
    with pytest.raises(SystemExit):
        pin_card(tmp_path, "qwen3-8b", card_type("NVIDIA L40S", 44.7))
    assert card_type("NVIDIA A100 80GB PCIe", 79.3) == "A100-80GB" and card_type("NVIDIA H100 80GB HBM3", 79.6) == "H100"
    assert set(Pl.FEATURE) == {"L40S", "A100-40GB", "A100-80GB", "H100", "H200"}
    assert {c for _, _, c in Pl.jobs(tmp_path, "calib")} == {"A100-40GB", Pl.ANY["small"]}
    pin_card(tmp_path, "gemma4-e4b-it", "A100-40GB")
    (tmp_path / "calibration").mkdir()
    for m, h, ok in (("qwen3-8b", 1.0, True), ("gemma4-e4b-it", 1.2, True), ("qwen3.8-27b", 4.0, True)):
        (tmp_path / "calibration" / f"{m}.json").write_text(json.dumps({"evaluate": ok, "projection": {"total_h": h}}))
    assert Pl.jobs(tmp_path, "main") == [("qwen3-8b:gemma4-e4b-it", 225, "A100-40GB")]    # the 27B is never in "main"
    (tmp_path / "calibration" / "qwen3-8b.json").write_text(json.dumps({"evaluate": True, "projection": {"total_h": 4.5}}))
    assert [j[0] for j in Pl.jobs(tmp_path, "main")] == ["qwen3-8b", "gemma4-e4b-it"]
    (tmp_path / "calibration" / "qwen3-8b.json").write_text(json.dumps({"evaluate": False}))
    assert [j[0] for j in Pl.jobs(tmp_path, "main")] == ["gemma4-e4b-it"]


def test_item_count_falls_with_the_time_left(tmp_path):
    _practice(tmp_path / "a", 3000)
    tr = St.load_traces(tmp_path / "a" / "traces.jsonl")
    gen, rd = St.read_jsonl(tmp_path / "a" / "gen_timing.jsonl"), St.read_jsonl(tmp_path / "a" / "readings.jsonl")
    n = [Ga.choose_n(tr, gen, rd, I.TYPES, 4096, h)[0] for h in (99, 3.0, 2.0, 0.1)]
    assert n == sorted(n, reverse=True) and n[0] == 137 and n[-1] == 48



# ---------------------------------------------------------------- engine, on a tiny random model


def _tiny(tf, spec):
    """The model's own architecture with a few narrow layers of every layer type and random weights."""
    if spec.model_class == "causal":
        cfg = tf.Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=False)
        return tf.Qwen3ForCausalLM(cfg)
    d = json.loads((_folder(spec.hf_id) / "config.json").read_text())       # edited as JSON: some attributes are per layer type
    t = d["text_config"]
    small = {"num_hidden_layers": 4, "hidden_size": 64, "intermediate_size": 64, "num_attention_heads": 4,
             "num_key_value_heads": 2, "head_dim": 32, "global_head_dim": 32,
             "linear_num_key_heads": 4, "linear_num_value_heads": 4, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
             "hidden_size_per_layer_input": 8, "num_kv_shared_layers": 2, "mtp_num_hidden_layers": 0}
    t.update({k: v for k, v in small.items() if t.get(k) is not None})
    kinds = list(dict.fromkeys(t["layer_types"]))
    t["layer_types"] = [kinds[i % len(kinds)] for i in range(4)]
    rp = t.get("rope_parameters") or {}
    if "mrope_section" in rp:
        half = int(t["head_dim"] * rp.get("partial_rotary_factor", 1.0)) // 2
        rp["mrope_section"] = [half - 2 * (half // 3), half // 3, half // 3]
    for part in ("vision_config", "audio_config"):
        for k in ("depth", "num_hidden_layers"):
            if (d.get(part) or {}).get(k):
                d[part][k] = 1
    return tf.AutoModelForImageTextToText.from_config(tf.CONFIG_MAPPING[d["model_type"]].from_dict(d))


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
    return G.Engine(tok, _tiny(tf, spec).float().eval(), spec)         # float32: the checks below are exact ones


def test_fp32_head_equals_the_models_own_logits(eng):
    c = R.candidates(eng.tok, eng.spec, I.messages(I.make_items("smoke")[0], I.TYPES[0]))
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
    monkeypatch.setattr(eng, "spec", dataclasses.replace(eng.spec, limits=(4, 8)))
    monkeypatch.setattr(Ru, "ROUNDS", (4, 8))
    monkeypatch.setattr(I, "BUDGETS", (0, 3, 4, 8))
    monkeypatch.setattr(Ga, "FALLBACK_LIMIT", 8)
    monkeypatch.setattr(Ga, "N_RULE", (3,))
    monkeypatch.setattr(Ru, "BLOCK", 2)
    monkeypatch.setattr(Ru, "XHIGH_ITEMS", 1)
    full = I.make_items
    monkeypatch.setattr(I, "make_items", lambda p: full(p)[:3])
    monkeypatch.setitem(I.N_ITEMS, "practice", 3)
    monkeypatch.setattr(Ru, "self_checks", lambda st, c: {"pass": True})
    monkeypatch.setattr(Ru, "fp32_bound", lambda *a: {})
    types = I.types_for(eng.spec.tag)
    meta = {"commit": "c", "gpu": "cpu", "items_sha256": "h", "arms": [pt.key for pt in types]}
    out = tmp_path / "practice" / eng.spec.tag
    quiet = lambda part: Ru.Study(eng, tmp_path / part / eng.spec.tag, log=lambda s: None)  # noqa: E731
    Ru.stage_calib(quiet("practice"), tmp_path, meta)
    cf = tmp_path / "calibration" / f"{eng.spec.tag}.json"
    c = json.loads(cf.read_text())
    assert c["main"]["limit"] in (4, 8) and c["main"]["n_items"] == 3 and c["arms"] == meta["arms"]
    recs = St.read_jsonl(out / "readings.jsonl")
    assert len(recs) == 3 and all(set(r["cells"]) == {p.key for p in I.NEUTRALS} for r in recs)
    assert all(("native_off" in x) == (not eng.spec.off_is_budget0) for r in recs for x in r["cells"].values())
    n = len((out / "traces.jsonl").read_text().splitlines())
    (out / "DONE.json").unlink()
    Ru.stage_calib(quiet("practice"), tmp_path, meta)                               # resumed: nothing is redone
    assert len((out / "traces.jsonl").read_text().splitlines()) == n
    # a model that is not released gets no evaluation trace
    cf.write_text(json.dumps({**c, "evaluate": False}))
    Ru.stage_main(quiet("evaluation"), tmp_path, meta)
    ev = tmp_path / "evaluation" / eng.spec.tag
    assert not (ev / "traces.jsonl").exists()
    with pytest.raises(SystemExit):                                                 # other items than the calibration's
        cf.write_text(json.dumps({**c, "evaluate": True}))
        Ru.stage_main(quiet("evaluation"), tmp_path, {**meta, "items_sha256": "other"})
    # released: every type and budget for every item
    cf.write_text(json.dumps({**c, "evaluate": True}))
    Ru.stage_main(quiet("evaluation"), tmp_path, meta)
    recs = St.read_jsonl(ev / "readings.jsonl")
    want = {str(b) for b in (3, 4, 8) if b <= c["main"]["limit"]}
    assert [len(r["cells"]) for r in recs] == [len(types)] * 3 and (ev / "DONE.json").exists()
    assert all(set(x["by_budget"]) == want for r in recs for x in r["cells"].values())
    sha = St.file_sha(out / "traces.jsonl")
    Ru.stage_effort(quiet("effort"))
    assert (tmp_path / "effort" / eng.spec.tag / "effort_arm.json").exists() == (eng.spec.tag == "qwen3.8-27b")
    assert St.file_sha(out / "traces.jsonl") == sha                                 # the practice file is left as hashed


def test_self_checks_run(eng, tmp_path):
    from wf.research.rb import run as Ru
    st = Ru.Study(eng, tmp_path / "x", log=lambda s: None)
    c = Ru.self_checks(st, (10, 11))
    assert c["repeat_reading_identical"] and c["padded_vs_single_top5_abs_dlogp"]["max"] < 0.05 and c["pass"]
