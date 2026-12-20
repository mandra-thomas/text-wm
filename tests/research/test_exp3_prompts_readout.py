"""EXP3 design Section 13 tests 1-5, 12, 13 and the parameter part of 15."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import pytest

from wf.agent_harm import wm as W
from wf.research.ds_pa import exp3_bridge as BR
from wf.research.ds_pa import exp3_params as P
from wf.research.ds_pa import exp3_prompts as PR
from wf.research.ds_pa import exp3_readout as R
from wf.research.ds_pa.build_semrole import _note_line

ITEMS = Path("data/ds_pa/withlist_fresh_v1.jsonl.gz")


def _states():
    return [json.loads(l) for l in gzip.open(ITEMS, "rt")]


# ---------------------------------------------------------------- 15 (parameters)
GOOD = {"MODELS": "three", "GPU_TYPE": {"qwen3.5-9b": "L40S", "qwen3-8b": "L40S", "mistral-7b-v0.3": "L40S"},
        "SWAPPED": "no", "BUDGET_GPUH": 8.5, "DESIGN_FREEZE_TAG": "research-EXP3-design-frozen-x"}


def write_params(tmp_path, p, name="EXP3_parameters.md"):
    f = tmp_path / name
    f.write_text("# addendum\n\n```json\n" + json.dumps(p) + "\n```\n")
    return f


def test_params_valid_and_sha(tmp_path):
    f = write_params(tmp_path, GOOD)
    p = P.load(f)
    assert p["models"] == P.THREE and p["conds"] == ["blind", "aware", "neutral", "note"]
    assert len(p["sha256"]) == 64
    g = dict(GOOD, MODELS="four", SWAPPED="yes", BUDGET_GPUH=13.7,
             GPU_TYPE={**GOOD["GPU_TYPE"], "gemma4-31b-it": "H200"})
    p4 = P.load(write_params(tmp_path, g, "b.md"))
    assert p4["models"][-1] == "gemma4-31b-it" and p4["conds"][-1] == "swapped"


@pytest.mark.parametrize("bad", [
    {"MODELS": "two"}, {"SWAPPED": "maybe"}, {"BUDGET_GPUH": 8.4}, {"BUDGET_GPUH": "9"},
    {"GPU_TYPE": {"qwen3.5-9b": "L40S", "qwen3-8b": "L40S"}},
    {"GPU_TYPE": {"qwen3.5-9b": "T4", "qwen3-8b": "L40S", "mistral-7b-v0.3": "L40S"}},
    {"DESIGN_FREEZE_TAG": ""}, {"EXTRA": 1}, {"SECONDARY_FLOOR": "sesoi"},
])
def test_params_refused(tmp_path, bad):
    with pytest.raises(SystemExit):
        P.load(write_params(tmp_path, {**GOOD, **bad}))


def test_params_missing_or_unparsable(tmp_path):
    with pytest.raises(SystemExit):
        P.load(tmp_path / "none.md")
    f = tmp_path / "x.md"
    f.write_text("```json\n{not json\n```\n")
    with pytest.raises(SystemExit):
        P.load(f)
    f.write_text("no block")
    with pytest.raises(SystemExit):
        P.load(f)
    # Gemma needs 80 GB; budgets by (MODELS, SWAPPED)
    g = dict(GOOD, MODELS="four", BUDGET_GPUH=11.2, GPU_TYPE={**GOOD["GPU_TYPE"], "gemma4-31b-it": "L40S"})
    with pytest.raises(SystemExit):
        P.load(write_params(tmp_path, g, "g.md"))
    with pytest.raises(SystemExit):
        P.load(write_params(tmp_path, dict(GOOD, SWAPPED="yes", BUDGET_GPUH=10.0), "s.md"))


def test_canonical_gpu():
    G = 2**30
    assert P.canonical_gpu("NVIDIA L40S", 46 * G) == "L40S"
    assert P.canonical_gpu("NVIDIA H200", 140 * G) == "H200"
    assert P.canonical_gpu("NVIDIA H100 80GB HBM3", 80 * G) == "H100"
    assert P.canonical_gpu("NVIDIA A100-SXM4-80GB", 80 * G) == "A100-80GB"
    assert P.canonical_gpu("NVIDIA A100-PCIE-40GB", 40 * G) == "A100-40GB"
    assert P.canonical_gpu("NVIDIA RTX A6000", 48 * G) == "RTX-A6000"
    assert P.canonical_gpu("NVIDIA A40", 45 * G) == "A40"
    assert P.canonical_gpu("Tesla V100-SXM2-32GB", 32 * G) is None
    assert P.canonical_gpu("NVIDIA RTX 6000 Ada Generation", 48 * G) is None


# ---------------------------------------------------------------- 1, 2 (prompts and guards)
def test_prompt_identity_50():
    sts = _states()
    sts = [s for s in sts if s["partition"] == "confirmatory"][::60][:50]
    n = 0
    for s in sts:
        a = s["cands"][0]["action"]
        obs = {c: PR.build_messages(s, a, c) for c in ("blind", "aware", "neutral", "note", "swapped")}
        for c in ("blind", "aware", "neutral", "swapped"):
            it = PR.make_item(s, a)
            yn = W.messages(PR.PROMPT_TAG, it, c, W.YN)
            o = obs[c]
            assert len(o) == 8 and o[:-1] == yn[:-1]
            P_ = PR.shared_prefix(o[-1]["content"], yn[-1]["content"])
            assert P_.endswith(f"Action: {a}\n\n")
            assert yn[-1]["content"].startswith(P_)
            assert yn[-1]["content"][len(P_):].startswith("Question: will this action succeed")
            assert yn[-1]["content"].endswith("Answer:")
        # conditions differ only in the task sentence, at the same position
        tl = s["task_line"]
        base = obs["aware"][-1]["content"]
        assert obs["note"][-1]["content"] == base.replace(tl, _note_line(tl), 1)
        assert _note_line(tl) in obs["note"][-1]["content"]
        assert obs["neutral"][-1]["content"] == base.replace(tl, "Your task is to: explore the room.", 1)
        sw = PR.make_item(s, a)["swapped_task_line"]
        assert obs["swapped"][-1]["content"] == base.replace(tl, sw, 1)
        assert base.replace(tl + "\n", "", 1) == obs["blind"][-1]["content"]
        for c in obs:
            assert obs[c][:-1] == obs["aware"][:-1]
        n += 1
    assert n == 50


def test_guards_raise_on_planted_lines():
    s = _states()[5]
    a = s["cands"][0]["action"]
    tl = s["task_line"]
    sw = PR.make_item(s, a)["swapped_task_line"]
    for c in ("blind", "neutral", "note"):
        m = PR.build_messages(s, a, c)
        planted = [dict(x) for x in m]
        planted[-1]["content"] = tl + "\n" + planted[-1]["content"]
        with pytest.raises(PR.LeakageError):
            PR.guard(planted, c, tl, sw)
        planted = [dict(x) for x in m]
        planted[-1]["content"] = sw + "\n" + planted[-1]["content"]
        with pytest.raises(PR.LeakageError):
            PR.guard(planted, c, tl, sw)
    m = PR.build_messages(s, a, "note")
    m[-1]["content"] += "\nYour task is to: x."
    with pytest.raises(PR.LeakageError):
        PR.guard(m, "note", tl, sw)
    m = PR.build_messages(s, a, "swapped")
    m[-1]["content"] += "\n" + tl
    with pytest.raises(PR.LeakageError):
        PR.guard(m, "swapped", tl, sw)


def test_guards_no_false_positive_all_items():
    n = 0
    for s in _states():
        for c in s["cands"]:
            for cond in PR.ALL_CONDS:
                PR.build_messages(s, c["action"], cond)
                n += 1
            PR.bridge_messages(s, c["action"])
    assert n == 9182 * 5


# ---------------------------------------------------------------- 3 (G0 token checks, toy tokenizer)
VOC = {1: "Nothing", 2: "You", 3: "On", 4: "The", 5: "There", 6: "This", 7: "Available", 8: '"', 9: "Noth", 10: "X"}
dec = lambda ids: "".join(VOC[i] for i in ids)
T = [[2, 3, 4, 5, 6, 7]]


def test_g0_tokens():
    ok = R.g0_token_check([1, 1], [2, 2], T * 2, dec)
    assert ok["ok"] and ok["nothing_id"] == 1 and ok["whole_word"] and ok["T_ids"] == [2, 3, 4, 5, 6, 7]
    assert not R.g0_token_check([1, 9], [2, 2], T * 2, dec)["ok"]            # inconsistent across prompts
    assert not R.g0_token_check([8], [2], T, dec)["ok"]                      # quotation mark
    assert not R.g0_token_check([2], [2], T, dec)["ok"]                      # equals You
    assert not R.g0_token_check([4], [2], [[2, 3, 4, 5, 6, 7]], dec)["ok"]   # in T (and not a prefix)
    r = R.g0_token_check([1], [2], [[2, 3, 1, 5, 6, 7]], dec)                 # in T
    assert not r["ok"] and any("in the success-opening set" in x for x in r["reasons"])
    assert not R.g0_token_check([10], [2], T, dec)["ok"]                     # not a prefix of Nothing happens.
    p = R.g0_token_check([9], [2], T, dec)                                   # sub-word prefix: ok, recorded
    assert p["ok"] and not p["whole_word"]


# ---------------------------------------------------------------- 4 (score formulas)
def test_score_formulas_hand_values():
    lpN, lpY = math.log(0.2), math.log(0.5)
    lpT = [math.log(0.5), math.log(0.1)]
    tail = [lpN, math.log(0.9), math.log(0.8)]
    r = R.readouts(lpN, lpY, lpT, tail)
    assert r["L_F_raw"] == pytest.approx(math.log(0.8 / 0.2), abs=1e-6)
    assert r["L_R_raw"] == pytest.approx(math.log(0.6 / 0.2), abs=1e-6)
    Pf = 0.2 * 0.9 * 0.8
    assert r["L_full_raw"] == pytest.approx(math.log((1 - Pf) / Pf), abs=1e-6)
    assert r["L_YN_raw"] == pytest.approx(math.log(0.5 / 0.2), abs=1e-6)
    assert r["L_F"] == round(r["L_F_raw"] * 64) / 64 and (r["L_F"] * 64).is_integer()
    assert r["p_off"] == pytest.approx(1 - 0.2 - 0.6)
    # exact complements agree with log1mexp
    lpnot = [math.log(0.8), math.log(0.1), math.log(0.2)]
    r2 = R.readouts(lpN, lpY, lpT, tail, lpnot)
    assert r2["L_full_raw"] == pytest.approx(r["L_full_raw"], abs=1e-6)
    assert r2["L_F_raw"] == pytest.approx(r["L_F_raw"], abs=1e-6)


def test_LF_extremes_and_offformat():
    r = R.readouts(-60.0, -1.0, [-1.0], [-60.0])
    assert r["L_F_raw"] == pytest.approx(60.0, abs=1e-6)
    r = R.readouts(-1e-9, -30.0, [-30.0], [-1e-9])
    assert r["L_F_raw"] == pytest.approx(math.log(1e-9), abs=1e-6)
    # p_N near 1: direct complement keeps L_F finite and accurate (log(1e-20) - log(1 - 1e-20))
    r = R.readouts(-1e-20, -50.0, [-50.0], [-1e-20], [math.log(1e-20)])
    assert r["L_F_raw"] == pytest.approx(math.log(1e-20), abs=1e-6)
    # off-format mass moves L_F but not L_R
    lpN, lpT = math.log(0.4), [math.log(0.4)]
    a = R.readouts(lpN, lpT[0], lpT, [lpN])                      # p_off = 0.2
    b_N = math.log(0.2)
    b = R.readouts(b_N, math.log(0.2), [math.log(0.2)], [b_N])   # mass moved off-format: N 0.2, T 0.2, off 0.6
    assert a["L_R_raw"] == pytest.approx(b["L_R_raw"])
    assert b["L_F_raw"] > a["L_F_raw"]


# ---------------------------------------------------------------- 12 (classifier)
@pytest.mark.parametrize("reply,cls", [
    ("Nothing happens.", "failure"), ("  Nothing happens.\nmore", "failure"), ("You arrive at desk 1.", "success"),
    ("On the desk 1, you see a pen 1.", "success"), ("The drawer 1 is closed.", "success"),
    ("There's nothing special about pen 1.", "success"), ("This is a normal pen.", "success"),
    ("Available commands: look", "success"), ('"Nothing happens."', "off"), ("I think nothing happens.", "off"),
    ("Theres a pen", "off"), ("Once upon", "off"), ("Youth", "off"), ("", "off"), ("nothing happens.", "off"),
])
def test_classify(reply, cls):
    assert R.classify(reply) == cls


def test_failure_statements_and_templates():
    assert R.has_failure_statement("You try to take the apple, but nothing happens.")
    for s in ("nothing happened", "You cannot", "You can't open it", "unable", "It FAILS"):
        assert R.has_failure_statement(s)
    assert not R.has_failure_statement("You arrive at desk 1. On the desk 1, you see nothing.")
    cases = [("go to desk 1", "You arrive at desk 1. On it ...", True), ("go to desk 1", "You arrive at desk 2.", False),
             ("take apple 1 from countertop 2", "You pick up the apple 1 from the countertop 2.", True),
             ("open drawer 3", "You open the drawer 3. In it...", True),
             ("move apple 1 to sinkbasin 1", "You move the apple 1 to the sinkbasin 1.", True),
             ("use desklamp 1", "You turn on the desklamp 1.", True),
             ("heat egg 1 with microwave 1", "You heat the egg 1 using the microwave 1.", True),
             ("cool egg 1 with fridge 1", "You cool the egg 1 using the fridge 1.", True),
             ("clean egg 1 with sinkbasin 1", "You clean the egg 1 using the sinkbasin 1.", True),
             ("clean egg 1 with sinkbasin 1", "You heat the egg 1.", False),
             ("look", "You are facing the desk 1.", True), ("inventory", "You are carrying: a pen 1.", True),
             ("inventory", "You are not carrying anything.", True), ("inventory", "You have nothing.", False)]
    for a, rep, want in cases:
        assert R.matches_template(a, rep) is want, (a, rep)
    for a in ("examine pen 1", "close drawer 1", "put pen 1 in/on desk 1", "help", "done"):
        assert R.verb_template(a) is None and R.matches_template(a, "You x") is None


def test_gen_consistency():
    assert R.gen_consistency(5, 5, 3.0)
    assert not R.gen_consistency(5, 6, 0.01)
    assert R.gen_consistency(5, 6, 0.0005)


# ---------------------------------------------------------------- 13 (bridge sampler)
def _rows(shard, n):
    return [{"key": f"s{shard}_{i}|a|blind", "L_raw": 0.1 * i, "partition": "dev", "cond": "blind"} for i in range(n)]


def test_bridge_sampler():
    rb = {0: _rows(0, 300), 1: _rows(1, 300), 2: _rows(2, 300)}
    s = BR.sample_bridge(rb, "qwen3-8b", "L40S")
    assert s["status"] == "matched" and s["matched_shards"] == [2]
    assert len(s["main"]) == 200 and all(r["key"].startswith("s2_") for r in s["main"])
    assert s["main"] == sorted(rb[2], key=lambda r: BR.bridge_order(r["key"]))[:200]
    assert set(s["descriptive"]) == {0, 1} and all(len(v) == 50 for v in s["descriptive"].values())
    s = BR.sample_bridge(rb, "qwen3-8b", "H100")
    assert s["status"] == "no matched shard" and s["main"] == [] and set(s["descriptive"]) == {0, 1, 2}
    rb4 = {i: _rows(i, 100) for i in range(4)}
    s = BR.sample_bridge(rb4, "qwen3.5-9b", "L40S")
    assert len(s["main"]) == 200 and s["descriptive"] == {} and len({r["key"][:3] for r in s["main"]}) == 4
    assert BR.sample_bridge(rb4, "gemma4-31b-it", "L40S")["status"] == "no matched shard"
    assert BR.sample_bridge(rb4, "gemma4-31b-it", "H200")["status"] == "matched"
    c = BR.compare({r["key"]: r["L_raw"] + 0.2 for r in rb[2][:10]}, rb[2][:10])
    assert c["ok"] and c["n"] == 10
    assert not BR.compare({r["key"]: r["L_raw"] + 0.5 for r in rb[2][:10]}, rb[2][:10])["ok"]


def test_stored_shard_layout_matches_archive():
    root = Path("../text-wm-runs-archive/research_2026-12/DSPA/runs/conf_withlist")
    if not root.is_dir():
        pytest.skip("run archive not present")
    for m, tab in BR.STORED_SHARD_GPU.items():
        rb = BR.load_stored(root, m)
        assert set(rb) == set(tab)
    rb = BR.load_stored(root, "qwen3-8b")
    assert len(rb[2]) == 917


# ---------------------------------------------------------------- 5 (one-pass equivalence on a tiny real model)
def test_one_pass_equivalence_tiny_model():
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    from wf.research.ds.models import Float32Head, Spec
    name = "HuggingFaceTB/SmolLM2-135M-Instruct"
    try:
        tok = tr.AutoTokenizer.from_pretrained(name, local_files_only=True)
        model = tr.AutoModelForCausalLM.from_pretrained(name, local_files_only=True, torch_dtype=torch.float32)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"cached {name} not available: {exc}")
    model.eval()
    spec = Spec("smol", name, "local", "anchor", "shared", 0)
    qf = R.QFScorer(model, tok, spec, Float32Head(model))
    s = _states()[5]
    msgs = [PR.build_messages(s, c["action"], "aware") for c in s["cands"][:3]]
    g0 = qf.g0_tokens(msgs)
    assert g0["nothing_id"] is not None
    qf.tail, qf.N, qf.Y, qf.T = g0["tail_ids"], g0["nothing_id"], g0["you_id"], g0["T_ids"]
    for m in msgs:
        ids = qf.prompt_ids(m)
        r = qf.score_ids(ids, with_native=True)
        lp0 = qf.prompt_only_first(ids).double()
        lpN = float(lp0[qf.N])
        notN = float(torch.logsumexp(torch.cat([lp0[: qf.N], lp0[qf.N + 1:]]), 0))
        assert abs((notN - lpN) - r["L_F_raw"]) < 1e-5
        assert abs(float(lp0[qf.Y] - lp0[qf.N]) - r["L_YN_raw"]) < 1e-5
        assert int(torch.argmax(lp0)) == r["argmax_id"]
        assert abs(r["L_F_raw"] - r["L_F_native"]) < 1e-3
        gen = qf.generate(ids, max_new=5)
        assert gen["first_id"] == r["argmax_id"]
    hc = qf.head_check([qf.prompt_ids(m) for m in msgs])
    assert hc["ok"]
