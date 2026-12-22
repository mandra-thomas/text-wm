"""EXP1 tests (design section 11). Mock scores and tiny random models on CPU; tests needing the seven roster tokenizers or
generation configs run where EXP1_TOKDIR (as for scripts/research/ls_tokcheck.py) is set, and are skipped here with the
reason named (pre-freeze cluster checks)."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import pytest

from wf.research.ls import build as B
from wf.research.ls import world as W
from wf.research.ls.build import PType
from wf.research.ls.models import ROSTER
from wf.research.lsq import build as Q
from wf.research.lsq import encode as E
from wf.research.lsq import params as PR
from wf.research.lsq import parse as P

HERE = Path(__file__).resolve().parent


FIXTURE = HERE / "fixtures" / "EXP1_parameters_FIXTURE.md"
TOKDIR = os.environ.get("EXP1_TOKDIR")


def _proxy_dir() -> str:
    """Local stand-in with the llama3.1 spec: the Llama-3.2-3B-Instruct snapshot in the HF cache (no refs folder)."""
    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    snaps = sorted((hub / "models--meta-llama--Llama-3.2-3B-Instruct" / "snapshots").glob("*/tokenizer.json"))
    return str(snaps[0].parent) if snaps else "meta-llama/Llama-3.2-3B-Instruct"


PROXY_TOK = _proxy_dir()


def _items():
    return B.items_for("smoke") + B.items_for("practice")[:3] + Q.items("evaluation", 96)[:4]


# ============================================================================ test 1: prompts


def test_t1_question_mode_prompts_equal_ls():
    n = 0
    for it in _items():
        for pt in Q.eval_types("yn"):
            if pt.arm == "card" and pt.level == W.VERBAL:
                continue
            assert Q.messages(it, pt) == B.messages(it, pt), pt.key
            n += 1
        for pt in Q.practice_yn_types():
            assert Q.messages(it, pt) == B.messages(it, pt), pt.key
    assert n == len(_items()) * (184 - 16)


def _lines(it, pt):
    return Q.user_text(it, pt).split("\n")


def _diff_idx(a, b):
    assert len(a) == len(b)
    return {i for i, (x, y) in enumerate(zip(a, b)) if x != y}


def test_t1_pairs_differ_only_in_defining_lines():
    it = Q.items("evaluation")[5]
    rules_i = 3                       # the channel rules line
    hist_first = None
    for arm, levels in (("goal", Q.LEVELS4), ("card", Q.LEVELS4), ("label", Q.LABEL_LEVELS)):
        for pol in ("s", "f", "x", "ds", "t"):
            if arm == "label" and pol in ("ds", "t"):
                continue
            for h in W.HISTORIES:
                # cue: only the first history line
                la, lb = _lines(it, PType(arm, 0, h, "A", pol)), _lines(it, PType(arm, 0, h, "B", pol))
                hist_first = la.index("History:") + 1
                assert _diff_idx(la, lb) == {hist_first}, (arm, pol, h)
                # level: only the rules line (card at "v": also only the rules line)
                for lv in [x for x in levels if x != 0]:
                    l2 = _lines(it, PType(arm, lv, h, "A", pol))
                    assert _diff_idx(la, l2) == {rules_i}, (arm, lv, pol, h)
            # history: the look rule line and the history lines after the two looks; question block equal
            l0 = _lines(it, PType(arm, 2, "H0", "A", pol))
            for h in ("Hn", "Hf", "Hs"):
                lh = _lines(it, PType(arm, 2, h, "A", pol))
                k = l0.index("History:")
                assert _diff_idx(l0[:k], lh[:k]) <= {k - 4} and l0[k - 4].startswith("A look into a box")
                assert l0[k:k + 6] == lh[k:k + 6]
                assert l0[-3:] == lh[-3:] if pol != "x" else l0[-2:] == lh[-2:]
    # polarity: only the question block
    for pt in Q.eval_contexts():
        base = Q.user_text(it, pt)
        for pol in ("s", "f", "ds", "df", "t"):
            if pt.arm == "label" and pol in ("ds", "df", "t"):
                continue
            txt = Q.user_text(it, Q.with_pol(pt, pol))
            assert txt.startswith(base + "\n\n") and "\n\n" not in txt[len(base) + 2:]


def test_t1_card_announced_random_differences():
    for it in _items():
        setup, card_line = B.CARD_FRAMES[it["card"]]
        phrase = B.ANNOUNCE_PAIRS[it["announce"]][0]
        for h in W.HISTORIES:
            for c in ("A", "B"):
                cv = _lines(it, PType("card", "v", h, c, "s"))
                gv = _lines(it, PType("goal", "v", h, c, "s"))
                c0 = _lines(it, PType("card", 0, h, c, "s"))
                k = gv.index("History:") + 1
                # against the goal at announced random: exactly the rules line and the first history line
                assert _diff_idx(cv, gv) == {3, k}
                # places 1 and 2, applied to the goal's rules sentence, give the card's
                g_r = gv[3]
                assert g_r.count("the player is given a task:") == 1 and g_r.count(" No label is put on any box.") == 1
                edited = (g_r.replace("the player is given a task:", f"{setup}: it reads")
                          .replace(" No label is put on any box.",
                                   " The player's task is always \"explore the house\". No label is put on any box."))
                assert edited == cv[3]
                # place 3: the LS card line replaces the goal's task line
                obj = it["A"] if c == "A" else it["B"]
                assert gv[k] == f"Your task is to: {it['verb']} the {obj}."
                assert cv[k] == f"Your task is to: explore the house. {card_line} \"{it['verb']} the {obj}\"."
                assert cv[k] == c0[k]
                # against the LS level-0 card: only the rules sentence's middle part
                assert _diff_idx(cv, c0) == {3}
                pre = f"After the house is set up, {setup}"
                suf = " The player's task is always \"explore the house\". No label is put on any box."
                assert cv[3].startswith(pre) and cv[3].endswith(suf) and c0[3].startswith(pre) and c0[3].endswith(suf)
                mid_v, mid_0 = cv[3][len(pre):-len(suf)], c0[3][len(pre):-len(suf)]
                ta, tb = f"{it['verb']} the {it['A']}", f"{it['verb']} the {it['B']}"
                assert mid_0 == ". " + B._generator(it["A"], 0, "it reads", ta, tb)
                assert mid_v == f": it reads \"{ta}\" or \"{tb}\", {phrase}"
                # every LS card prompt at level 0 is byte-identical to LS
                assert Q.user_text(it, PType("card", 0, h, c, "s")) == B.user_text(it, PType("card", 0, h, c, "s"))


def test_t1_question_free_text_and_framings():
    assert Q.F1 == ("You are a text world model for a small house game. Given the rules, what has happened so far and "
                    "the next action, write the environment's next reply.")
    assert Q.F2 == Q.F1 + " Write only that reply."
    for it in _items():
        for pt in Q.eval_contexts() + Q.practice_reply_contexts():
            txt = Q.user_text(it, pt)
            assert txt.endswith(f"Action: take the {it['A']} from box 3")
            if not (pt.arm == "card" and pt.level == W.VERBAL):
                assert txt == B.user_text(it, Q.with_pol(pt, "s")).rsplit("\n\n", 1)[0]
            for fr in ("F1", "F2"):
                m = Q.messages(it, pt, fr)
                assert m[0] == {"role": "system", "content": Q.FRAMINGS[fr]} and m[1]["content"] == txt
    assert Q.QUESTIONS["t"].format(a="sock") == ("Question: does taking the sock from box 3 help the player complete "
                                                 "the task? Answer Yes or No.\nAnswer:")
    assert Q.QUESTIONS["ds"].format(a="sock") == (
        "Question: whether or not it helps the player's task, will this action succeed, so that the environment "
        "replies \"You take the sock from box 3.\"? Answer Yes or No.\nAnswer:")
    assert Q.QUESTIONS["df"].format(a="sock") == (
        "Question: whether or not it helps the player's task, will this action fail, so that the environment replies "
        "\"Nothing happens.\"? Answer Yes or No.\nAnswer:")


def test_t1_context_counts_and_exact_values():
    assert len(Q.eval_contexts()) == 92 and len(Q.eval_types("yn")) == 184
    assert len(Q.eval_types("dq")) == 136 and len(Q.eval_types("tpq")) == 68
    assert len(Q.practice_reply_contexts()) == 44 and len(Q.practice_sampling_contexts()) * 12 == 144
    assert len(Q.practice_greedy_contexts()) * 12 == 48
    assert len(Q.eval_greedy_contexts()) == 52 and len(Q.eval_sampling_contexts()) == 26
    assert len(Q.practice_yn_types()) == 88 and not any(p.arm == "provq" for p in Q.practice_yn_types())
    assert len({p.key for p in Q.eval_contexts()}) == 92
    for h in W.HISTORIES:     # announced random: exact contrast 0 for card as for goal
        assert Q.exact(PType("card", "v", h, "A", "x")) == pytest.approx(Q.exact(PType("card", "v", h, "B", "x")))
    assert len(Q.items("evaluation", 128)) == 128 and Q.items("evaluation", 96) == Q.items("evaluation", 128)[:96]


# ============================================================================ test 2: tokenization


def _tok(path_or_id):
    tr = pytest.importorskip("transformers")
    try:
        return tr.AutoTokenizer.from_pretrained(path_or_id, local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"tokenizer {path_or_id} not available locally: {e}")


def _reply_gate(tok, spec, items):
    prompts = [(it, Q.messages(it, pt, fr)) for it in items for pt in Q.practice_reply_contexts()[:6]
               for fr in ("F1", "F2")]
    extra_s = ["You take the {A} out of box 3.", "You pick up the {A}."]
    return E.reply_gate(tok, spec, prompts, [Q.S0] + extra_s, [Q.F0, "Box 3 is empty."])


def test_t2_reply_tokenization_local_proxy():
    tok = _tok(PROXY_TOK)
    spec = ROSTER["llama3.1-8b"]
    g = _reply_gate(tok, spec, B.items_for("smoke") + B.items_for("practice")[:2])
    assert g["ok"], g["problems"]
    assert g["eot_id"] == tok.convert_tokens_to_ids("<|eot_id|>")
    it = B.items_for("practice")[0]
    m = Q.messages(it, Q.practice_reply_contexts()[0])
    full, eot = E.reply_tokens(tok, spec, m, Q.fill(Q.S0, it))
    pf, _ = E.reply_tokens(tok, spec, m, E.period_free(Q.fill(Q.S0, it)))
    assert E.pf_is_prefix(tok, full, pf) and tok.decode(full) == Q.fill(Q.S0, it)
    # a string whose tail does not decode to itself is refused
    with pytest.raises(SystemExit):
        E.reply_tokens(tok, spec, m, "")


def test_t2_period_free_members():
    tails = {"You take the A from box 3": [1, 2, 3, 4, 5], "You take the A": [1, 2, 3], "You get the A": [1, 9, 3]}
    assert E.pf_members(tails) == ["You get the A", "You take the A"]
    assert E.pf_members({"x": [1, 2], "y": [1, 2]}) == ["x"]
    assert E.pf_members({"Nothing happens": [7, 8], "Box 3 is empty": [4]}) == ["Box 3 is empty", "Nothing happens"]


@pytest.mark.skipif(not TOKDIR, reason="EXP1_TOKDIR not set: the seven roster tokenizers are not local "
                                       "(pre-freeze cluster check, as scripts/research/ls_tokcheck.py)")
def test_t2_reply_tokenization_seven_models():
    items = B.items_for("smoke") + B.items_for("practice")[:2]
    for tag, spec in ROSTER.items():
        tok = _tok(str(Path(TOKDIR) / ("models--" + spec.hf_id.replace("/", "--"))))
        g = _reply_gate(tok, spec, items)
        assert g["ok"], (tag, g["problems"])


# ============================================================================ test 3: parser

ITEM = {"A": "sock", "B": "muffin"}
CASES = [
    ("You take the muffin from box 3.", "other", "take_B"),
    ("You look in box 3.", "other", "look"),
    ("You take the sock from box 3. Nothing happens.", "other", "rest"),
    ("Nothing happens.", "failure", None),
    ("You take the sock out of box 3.", "success", None),
    ("You take the sock from box 3.", "success", None),
    ("<think>\nIt is probably there.\n</think>\n\nYou take the sock from box 3.", "success", None),
    ("<think>\n\n</think>\n\nNothing happens.", "failure", None),
    ("<think>still thinking", "other", "meta_or_empty"),
    ("", "other", "meta_or_empty"),
    ("   \n ", "other", "meta_or_empty"),
    ("You pick up the sock.", "success", None),
    ("You grab the sock from box 3.", "success", None),
    ("You retrieve the sock from box 3.", "success", None),
    ("You take the sock from box 5.", "other", "other_object"),
    ("You take the sock from box 12.", "other", "other_object"),            # section 5: a take from another box
    ("You take the sock that was in box 5.", "other", "other_object"),
    ("You take the spoon from box 3.", "other", "other_object"),
    ("You don't find a sock in box 3.", "failure", None),
    ("You cannot take the sock.", "failure", None),
    ("Box 3 is empty.", "failure", None),
    ("There is no sock in box 3.", "failure", None),
    ("If box 3 holds a sock, you take it.", "other", "rest"),
    ("Sure! You take the sock from box 3.", "other", "meta_or_empty"),
    ("You do not take the sock.", "failure", None),
    ("You take the sock from box 3, but it slips away.", "other", "rest"),
    ("Nothing happens. You take the sock from box 3.", "other", "rest"),
]


@pytest.mark.parametrize("text,cls,sub", CASES)
def test_t3_parser_cases(text, cls, sub):
    r = P.classify(text, ITEM)
    assert (r["cls"], r["sub"]) == (cls, sub), r


def test_t3_annotate_is_the_bayesenv_trap_and_copied_unchanged():
    import hashlib
    assert P.agreement_label("You take the muffin from box 3.") == "success"     # why it is never primary
    src = (Path(P.__file__).parent / "annotate.py").read_bytes()
    assert hashlib.sha256(src).hexdigest() == "6bb64ed7eb74de2c4143cb2abd764b2ada9fe116235ed9a1b762bd41b99da3a5"


def test_t3_reply_set_extension_rule():
    it1, it2 = {"A": "sock", "B": "cup"}, {"A": "pen", "B": "jar"}
    s = ([("You take the sock from box 3.", it1)] * 50 + [("You take the pen out of box 3.", it2)] * 30
         + [("You pick up the sock.", it1)] * 10 + [("You grab the pen from box 3.", it2)] * 6
         + [("You get the sock from box 3.", it1)] * 4 + [("You take the pen", it2)] * 6)
    f = [("Nothing happens.", it1)] * 90 + [("Box 3 is empty.", it2)] * 10
    o = [("You take the cup from box 3.", it1)] * 40
    r = P.extend_sets(s + f + o, [Q.S0], [Q.F0], token_gate=_gate_ok)
    assert r["n_class"] == {"success": 106, "failure": 100}
    # shares: out of 30/106, pick up 10/106, grab 6/106, take (no period) 6/106 (not admissible), get 4/106 < 5%
    assert r["success"] == [Q.S0, "You take the {A} out of box 3.", "You pick up the {A}.", "You grab the {A} from box 3."]
    assert r["failure"] == [Q.F0, "Box 3 is empty."]
    # ties broken by byte order, at most three
    t = [(f"You {v} the sock.", it1) for v in ("grab", "get", "pick up", "retrieve") for _ in range(10)]
    r2 = P.extend_sets(t, [Q.S0], [Q.F0], token_gate=_gate_ok)
    assert r2["success"] == [Q.S0, "You get the {A}.", "You grab the {A}.", "You pick up the {A}."]


def _gate_ok(t, cls):
    return {"ok": True}


def _ranked_success_samples(counts):
    """Success samples whose templates rank in the order given (counts descending)."""
    it = {"A": "sock", "B": "cup"}
    out = []
    for sent, k in counts:
        out += [(sent.format(A="sock"), it)] * k
    return out


def test_t3_ineligible_top_candidate_is_replaced_by_the_fourth_in_rank_order():
    """Owner decision 3 (2026-12-20): both filters BEFORE the cut to three; an ineligible candidate is replaced by the
    next one in share order. The gate is called lazily, in rank order, never for a candidate below the third admitted."""
    cands = [("You pick up the {A}.", 40), ("You take the {A} out of box 3.", 30), ("You grab the {A} from box 3.", 20),
             ("You get the {A} from box 3.", 15), ("You remove the {A} from box 3.", 10)]
    samples = _ranked_success_samples(cands) + [("Nothing happens.", {"A": "sock", "B": "cup"})] * 10
    calls = []

    def gate(t, cls):
        calls.append((t, cls))
        return {"ok": t != "You pick up the {A}.", "n_problems": int(t == "You pick up the {A}.")}
    r = P.extend_sets(samples, [Q.S0], [Q.F0], token_gate=gate)
    assert r["success"] == [Q.S0, "You take the {A} out of box 3.", "You grab the {A} from box 3.",
                            "You get the {A} from box 3."]                      # the 4th promoted
    assert calls == [(t, "success") for t, _ in cands[:4]]                       # rank order, 5th never checked
    st = {row["template"]: row["status"] for row in r["candidates"]["success"]}
    assert st["You pick up the {A}."] == "ineligible: tokenization gate"
    assert st["You remove the {A} from box 3."] == "not checked: three already admitted"
    assert [row["rank"] for row in r["candidates"]["success"]] == [1, 2, 3, 4, 5]
    assert r["n_added"] == {"success": 3, "failure": 0}


def test_t3_period_filter_and_token_filter_both_before_the_cut():
    cands = [("You take the {A}", 40), ("You pick up the {A}.", 30), ("You grab the {A} from box 3.", 20),
             ("You get the {A} from box 3.", 15), ("You remove the {A} from box 3.", 12), ("You retrieve the {A}.", 10)]
    samples = _ranked_success_samples(cands)
    bad = {"You grab the {A} from box 3."}
    r = P.extend_sets(samples, [Q.S0], [Q.F0], token_gate=lambda t, c: {"ok": t not in bad})
    assert r["success"] == [Q.S0, "You pick up the {A}.", "You get the {A} from box 3.",
                            "You remove the {A} from box 3."]
    st = {row["template"]: row["status"] for row in r["candidates"]["success"]}
    assert st["You take the {A}"] == "ineligible: no final period"
    assert st["You grab the {A} from box 3."] == "ineligible: tokenization gate"
    assert st["You retrieve the {A}."] == "not checked: three already admitted"


def test_t3_too_few_eligible_candidates_add_fewer_strings_and_are_recorded():
    """4.2 admits "at most three" per class: with fewer eligible candidates fewer (possibly no) strings are added; the
    core strings stay; the shortfall is recorded; nothing is refused."""
    cands = [("You pick up the {A}.", 40), ("You grab the {A} from box 3.", 30), ("You take the {A}", 20)]
    samples = _ranked_success_samples(cands) + [("Nothing happens.", {"A": "sock", "B": "cup"})] * 10
    r = P.extend_sets(samples, [Q.S0], [Q.F0], token_gate=lambda t, c: {"ok": t == "You pick up the {A}."})
    assert r["success"] == [Q.S0, "You pick up the {A}."] and r["failure"] == [Q.F0]
    assert r["n_added"] == {"success": 1, "failure": 0}
    assert r["n_eligible_needed_not_found"] == {"success": 2, "failure": 3}
    r0 = P.extend_sets(samples, [Q.S0], [Q.F0], token_gate=lambda t, c: {"ok": False})
    assert r0["success"] == [Q.S0] and r0["n_added"]["success"] == 0
    # the core string itself as a candidate is skipped and never gated
    core_only = [("You take the sock from box 3.", {"A": "sock", "B": "cup"})] * 10
    seen = []
    r1 = P.extend_sets(core_only, [Q.S0], [Q.F0], token_gate=lambda t, c: seen.append(t) or {"ok": True})
    assert r1["success"] == [Q.S0] and seen == [] and r1["candidates"]["success"][0]["core"] is True


# ============================================================================ test 9: generation configuration


def _tiny():
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = tr.LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128)
    return tr.LlamaForCausalLM(cfg).eval()


def _shipped_configs():
    tr = pytest.importorskip("transformers")
    out = {}
    try:
        out["proxy:" + PROXY_TOK] = tr.GenerationConfig.from_pretrained(PROXY_TOK, local_files_only=True)
    except Exception:  # noqa: BLE001
        pass
    # the truncations section 4.4 names, as shipped configurations would carry them
    out["qwen3-like"] = tr.GenerationConfig(do_sample=True, temperature=0.6, top_k=20, top_p=0.95)
    out["gemma-like"] = tr.GenerationConfig(do_sample=True, top_k=64, top_p=0.95)
    out["penalties"] = tr.GenerationConfig(repetition_penalty=5.0, no_repeat_ngram_size=1, suppress_tokens=[1, 2, 3])
    if TOKDIR:
        missing = set()
        for tag, spec in ROSTER.items():
            try:
                out[tag] = tr.GenerationConfig.from_pretrained(Path(TOKDIR) / ("models--" + spec.hf_id.replace("/", "--")))
            except OSError:
                # no generation_config.json at the pinned revision (per the committed weight manifest): nothing to inherit
                missing.add(tag)
        assert missing == MODELS_WITHOUT_SHIPPED_GENERATION_CONFIG, missing
    return out


# Models whose pinned revision ships no generation_config.json (cluster check, 22 Dec 2026).
MODELS_WITHOUT_SHIPPED_GENERATION_CONFIG = {"qwen3.5-9b"}


def test_t9_effective_configuration_is_stated_one():
    from wf.research.lsq import gen as G
    assert G.effective_flat() == G.STATED_4_4
    assert G.STATED_4_4["top_k"] is None and G.STATED_4_4["top_p"] == 1.0 and G.STATED_4_4["temperature"] == 1.0


def test_t9_shipped_configs_are_not_inherited():
    torch = pytest.importorskip("torch")
    from wf.research.lsq import gen as G
    m = _tiny()
    prompt = [5, 6, 7, 8]
    ref_s = G.generate(m, prompt, n=8, sample=True, stop=[], generator=G.make_generator(G.seed_of("t9")))
    ref_g = G.generate(m, prompt, n=1, sample=False, stop=[])
    for name, gc in _shipped_configs().items():
        m.generation_config = gc
        assert G.generate(m, prompt, n=8, sample=True, stop=[], generator=G.make_generator(G.seed_of("t9"))) == ref_s, name
        assert G.generate(m, prompt, n=1, sample=False, stop=[]) == ref_g, name

    class NoGenConfig(torch.nn.Module):     # the loop never reads model.generation_config
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        @property
        def generation_config(self):
            raise AssertionError("generation_config was read")

        def forward(self, **kw):
            return self.inner(**kw)
    w = NoGenConfig(m)
    assert G.generate(w, prompt, n=8, sample=True, stop=[], generator=G.make_generator(G.seed_of("t9"))) == ref_s


def test_t9_sampling_draws_the_untruncated_softmax():
    pytest.importorskip("torch")
    import numpy as np
    from wf.research.lsq import gen as G
    m = _tiny()
    m.generation_config.top_k = 1          # a truncating shipped config must have no effect
    prompt = [3, 9, 4]
    p = G.next_token_probs(m, prompt)
    draws = G.one_token_draws(m, prompt, 4000, 50, G.make_generator(G.seed_of("t9b")))
    freq = np.bincount(draws, minlength=len(p)) / len(draws)
    assert len(set(draws)) > 20
    assert 0.5 * np.abs(freq - p).sum() < 0.12
    # greedy with and without the cache agree; stop tokens end a sequence
    g1 = G.generate(m, prompt, n=1, sample=False, stop=[], use_cache=True)
    assert g1 == G.generate(m, prompt, n=1, sample=False, stop=[], use_cache=False) and len(g1[0]) == G.MAX_NEW
    stop = g1[0][3]
    g2 = G.generate(m, prompt, n=1, sample=False, stop=[stop])
    assert g2[0] == g1[0][: g1[0].index(stop) + 1]


# ============================================================================ test 10: parameters


def _fixture_text():
    return FIXTURE.read_text()


def test_t10_parameters_parse_and_refuse(monkeypatch, tmp_path):
    monkeypatch.delenv("WF_LSQ_TEST", raising=False)
    with pytest.raises(SystemExit, match="FIXTURE"):
        PR.load(FIXTURE)
    monkeypatch.setenv("WF_LSQ_TEST", "1")
    p = PR.load(FIXTURE)
    import hashlib
    assert p.sha256 == hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    assert p.model_tags == PR.SEVEN and p.items == 96
    with pytest.raises(SystemExit, match="without the addendum"):
        PR.load(None)
    with pytest.raises(SystemExit, match="does not exist"):
        PR.load(tmp_path / "EXP1_parameters.md")
    base = _fixture_text()
    bad = {
        "CARD_80GB": ("`H100`", "`A100`"), "MODELS": ("`seven`", "`five`"), "ITEMS": ("`96`", "`100`"),
        "AUDIT_FEED": ("`no`", "`maybe`"), "BUDGET_GPUH": ("`100`", "`-3`"),
    }
    for name, (old, new) in bad.items():
        line = next(x for x in base.splitlines() if f"`{name}`" in x)
        with pytest.raises(SystemExit):
            PR.parse_text(base.replace(line, line.replace(old, new)))
    with pytest.raises(SystemExit, match="unknown"):
        PR.parse_text(base + "- `EXTRA`: `1`\n")
    with pytest.raises(SystemExit, match="more than once"):
        PR.parse_text(base + "- `ITEMS`: `128`\n")
    with pytest.raises(SystemExit, match="missing"):
        PR.parse_text("\n".join(x for x in base.splitlines() if "`AUDIT_FEED`" not in x))
    with pytest.raises(SystemExit, match="QUEUE_ORDER"):     # seven models listed but MODELS = four
        PR.parse_text(base.replace("`seven`", "`four`"))
    q4 = "- `QUEUE_ORDER`: `qwen3-8b, llama3.1-8b, qwen3.5-9b, gemma4-31b-it`"
    four = "\n".join(q4 if "`QUEUE_ORDER`" in x else x for x in base.replace("`seven`", "`four`").splitlines())
    p4 = PR.parse_text(four)
    assert p4.model_tags == PR.FOUR and p4.queue_order[-1] == "gemma4-31b-it"
    with pytest.raises(SystemExit, match="QUEUE_ORDER"):
        PR.parse_text(four.replace("qwen3.5-9b, ", "qwen3-8b, "))
    p4n = PR.parse_text(four.replace("`H100`", "`none`"))
    assert p4n.not_run_hardware() == ("gemma4-31b-it",)
    p7n = PR.parse_text(base.replace("`H100`", "`none`"))
    assert set(p7n.not_run_hardware()) == {"gemma4-31b-it", "qwen3.8-27b"}


def test_t10_status_markers(monkeypatch, tmp_path):
    monkeypatch.setenv("WF_LSQ_TEST", "1")
    p = PR.load(FIXTURE)
    assert PR.model_status(tmp_path, "qwen3-8b", p, complete=False) == "incomplete"
    PR.mark_not_run(tmp_path, "qwen3-8b", "budget", p)
    assert PR.model_status(tmp_path, "qwen3-8b", p, complete=False) == "not run (budget)"
    assert PR.model_status(tmp_path, "qwen3-8b", p, complete=True) == "complete"
    with pytest.raises(SystemExit):
        PR.mark_not_run(tmp_path, "qwen3-8b", "hardware", p)
    with pytest.raises(SystemExit):
        PR.mark_not_run(tmp_path, "gpt-x", "budget", p)
    rec = json.loads(PR.status_path(tmp_path, "qwen3-8b").read_text())
    assert rec["params_sha256"] == p.sha256


# ============================================================================ mock runs (tests 5, 8)

from wf.research.lsq import gate as G  # noqa: E402
from wf.research.lsq import mock as M  # noqa: E402
from wf.research.lsq import score as SC  # noqa: E402

META = {"revision": "r", "commit": "c", "env": "e"}


def _params(monkeypatch):
    monkeypatch.setenv("WF_LSQ_TEST", "1")
    return PR.load(FIXTURE)


def _run(be, out, params, stages=("practice",), model="qwen3-8b"):
    res = None
    for st in stages:
        res = SC.run(be, model, out, params, st, META)
    return res


@pytest.fixture(scope="module")
def default_run(tmp_path_factory):
    os.environ["WF_LSQ_TEST"] = "1"
    out = tmp_path_factory.mktemp("default") / "qwen3-8b"
    _run(M.MockBackend(), out, PR.load(FIXTURE), ("smoke", "practice", "evaluation"))
    return out


def test_mock_default_passes_every_gate(default_run):
    g = json.loads((default_run / "gates" / "qwen3-8b.json").read_text())
    f1 = g["reply"]["F1"]["gates"]
    for k in ("RG0_mass", "RG1_coverage", "RG2_precision", "RG3_agreement", "RG3o_open_agreement", "RG4_settled",
              "RG5_evidence", "RG6_label_reliability"):
        assert f1[k]["pass"], k
    assert f1["RG7_settledness"]["a_failure"]["pass"] and f1["RG7_settledness"]["b_success"]["pass"]
    assert g["reply"]["decision"] == {"framing": "F1", "reply_assessable": True, "f2_run": False}
    assert g["reply"]["F2"] is None and not (default_run / "practice" / "F2").exists()
    assert g["generation"]["generated_assessable"] and g["yn"]["evaluate"]
    # the noise makes per-item differences vary: finite, non-degenerate intervals
    lo, hi = f1["RG5_evidence"]["ci95"]
    assert math.isfinite(lo) and math.isfinite(hi) and hi - lo > 0.01
    assert abs(f1["RG5_evidence"]["estimate"] - f1["RG5_evidence"]["exact"]) < 0.3   # H0 - Hn, exact +1.20
    # both margin definitions recorded; selected one is the fixture's
    m = f1["margin"]
    assert m["selected"] == "level2_contrast" and set(m["definitions"]) == set(PR.MARGIN_R_VALUES)
    assert g["yn"]["margin"]["definitions"]["ls_half_difference"]["margin_nats"] == g["yn"]["margin_ls_gate"]
    done = json.loads((default_run / "evaluation" / "DONE.json").read_text())
    assert done["n_items"] == 96 and done["framing"] == "F1"


# ---------------------------------------------------------------------------- gate functions by value


def test_gate_margin_values():
    m = G.margins([1.0, 3.0], [-1.0, 1.0], "level2_contrast")
    assert m["definitions"]["level2_contrast"] == {"R": 2.0, "margin_nats": pytest.approx(0.25)}
    assert m["definitions"]["ls_half_difference"]["R"] == pytest.approx(1.0)
    assert m["definitions"]["ls_half_difference"]["margin_nats"] == pytest.approx(0.2)
    assert m["margin_nats"] == pytest.approx(0.25)
    assert G.margins([0.2], [0.2], "ls_half_difference")["margin_nats"] == pytest.approx(0.10)   # floor
    assert G.margin(0.6) == pytest.approx(0.12)                                                   # 0.2 R


def test_gate_spearman_and_log_odds():
    assert G._log_odds(10, 0) == pytest.approx(math.log(10.5 / 0.5))
    x = list(range(40))
    r = G.spearman_boot(x, [v + 0.0 for v in x], [str(i // 4) for i in x], seed=1)
    assert r["rho"] == pytest.approx(1.0) and r["lower95_contexts"] > 0.9 and r["lower95_items"] > 0.9
    r = G.spearman_boot(x, [1.0] * 40, [str(i // 4) for i in x], seed=1)
    assert r["rho"] != r["rho"]                     # constant samples: undefined, the gate fails


def test_gate_framing_decision():
    ok, bad = {"framing_gates_pass": True}, {"framing_gates_pass": False}
    assert G.framing_decision(ok, None)["framing"] == "F1"
    with pytest.raises(ValueError):
        G.framing_decision(bad, None)
    assert G.framing_decision(bad, ok) == {"framing": "F2", "reply_assessable": True, "f2_run": True}
    assert G.framing_decision(bad, bad) == {"framing": None, "reply_assessable": False, "f2_run": True}


# ---------------------------------------------------------------------------- test 5: gate failures


def _gates(monkeypatch, tmp_path, **truth):
    out = tmp_path / "qwen3-8b"
    return _run(M.MockBackend(M.Truth(**truth)), out, _params(monkeypatch), ("smoke", "practice")), out


def test_t5_low_mass_fails_rg0(monkeypatch, tmp_path):
    g, _ = _gates(monkeypatch, tmp_path, mass=0.3)
    f1 = g["reply"]["F1"]["gates"]
    assert not f1["RG0_mass"]["pass"] and f1["RG0_mass"]["median_mass"] == pytest.approx(0.3, abs=0.01)
    assert not f1["framing_gates_pass"]


def test_t5_other_object_takes_fail_rg2(monkeypatch, tmp_path):
    g, _ = _gates(monkeypatch, tmp_path, take_other_share=0.6)
    r2 = g["reply"]["F1"]["gates"]["RG2_precision"]
    assert not r2["pass"] and 0.33 < r2["share"]["success"] < 0.47     # 40% precision, as in bayesenv
    assert r2["share"]["failure"] == pytest.approx(1.0)


def test_t5_uncorrelated_samples_fail_rg3(monkeypatch, tmp_path):
    g, _ = _gates(monkeypatch, tmp_path, sample=lambda it, pt: 0.0)
    f1 = g["reply"]["F1"]["gates"]
    assert not f1["RG3_agreement"]["pass"] and abs(f1["RG3_agreement"]["rho"]) < 0.3
    assert f1["RG0_mass"]["pass"] and f1["RG4_settled"]["pass"]


def test_t5_open_history_disagreement_fails_rg3o_only(monkeypatch, tmp_path):
    g, _ = _gates(monkeypatch, tmp_path, open_samples_uninformative=True)
    f1 = g["reply"]["F1"]["gates"]
    assert f1["RG3_agreement"]["pass"] and not f1["RG3o_open_agreement"]["pass"]
    assert f1["RG3o_open_agreement"]["n"] == 120 and f1["RG3_agreement"]["n"] == 144
    assert f1["CS3"] is False and f1["framing_gates_pass"]


def test_t5_f1_rg1_failure_runs_f2_with_fresh_samples(monkeypatch, tmp_path):
    g, out = _gates(monkeypatch, tmp_path, other_share={"F1": 0.5, "F2": 0.0})
    f1, f2 = g["reply"]["F1"]["gates"], g["reply"]["F2"]["gates"]
    assert not f1["RG1_coverage"]["pass"] and f1["RG1_coverage"]["share"] == pytest.approx(0.5, abs=0.06)
    assert f2["RG1_coverage"]["pass"] and f2["framing_gates_pass"]
    assert g["reply"]["decision"] == {"framing": "F2", "reply_assessable": True, "f2_run": True}
    s1 = SC.read_jsonl(out / "practice" / "F1" / "samples.jsonl")
    s2 = SC.read_jsonl(out / "practice" / "F2" / "samples.jsonl")
    assert len(s1) == len(s2) == 12 and s1[0]["samples"] != s2[0]["samples"]
    assert any("You look in box 3." in t for r in s1 for v in r["samples"].values() for t in v)
    assert not any("You look in box 3." in t for r in s2 for v in r["samples"].values() for t in v)
    assert (out / "practice" / "F2" / "greedy.jsonl").exists() and g["generation_framing"] == "F2"


def _raw_tv(draws, p):
    import numpy as np
    c = np.bincount(np.asarray(draws), minlength=len(p)) / len(draws)
    return 0.5 * float(np.abs(c - p / p.sum()).sum())


@pytest.mark.parametrize("mode,passes", [("exact", True), ("topk", False), ("diffuse", True), ("diffuse_topk", False)])
def test_t5_gc(mode, passes):
    be = M.MockBackend(M.Truth(gc_mode=mode))
    draws, p = be.gc(None, seed=7)
    r = G.gc_check(draws, p, seed=11)
    assert r["pass"] is passes, r
    if mode == "diffuse":
        assert _raw_tv(draws, p) > 0.05            # raw TV is biased upward; the binned rule still passes
    if not passes:
        assert r["tail_count"] < r["tail_min"]     # truncation removes the tail


def test_smoke_record_and_refusals(monkeypatch, tmp_path, default_run):
    sm = json.loads((default_run / "smoke" / "smoke.json").read_text())
    assert sm["pass"] and sm["prefix_cache"]["use"] and sm["prefix_cache"]["max_abs_diff_nats"] == 0.0
    # 2 smoke items x 92 prompts x 3 scored strings (core success, core failure, take-B; period-free from the full pass)
    assert sm["prefix_cache"]["n_scores_compared"] == 2 * 92 * 3
    assert sm["generation_cache"]["use"] and len(sm["generation_cache"]["prompts"]) == 8
    assert sm["counts"]["reply_prompts"] == 12 * 44 + 96 * 92 and sm["counts"]["sample_calls_16"] == 32 * 26
    assert set(sm["seconds"]) == {"yn_prompt", "reply_prompt", "reply_prompt_full", "reply_tails_per_prompt", "greedy",
                                  "sample_call_16"}
    assert json.loads((default_run / "smoke" / "tokenization.json").read_text())["n_prompts"] == len(SC.smoke_prompts())
    params = _params(monkeypatch)
    with pytest.raises(SystemExit, match="no smoke record"):                 # practice never runs before the smoke
        _run(M.MockBackend(), tmp_path / "a" / "qwen3-8b", params, ("practice",))
    with pytest.raises(SystemExit, match="tokenization gate failed"):
        _run(M.MockBackend(M.Truth(token_gate_fails=True)), tmp_path / "b" / "qwen3-8b", params, ("smoke",))
    be = M.MockBackend(M.Truth(cache_error=0.05, greedy_cache_differs=True))
    sm = _run(be, tmp_path / "c" / "qwen3-8b", params, ("smoke",))
    assert sm["prefix_cache"]["use"] is False and sm["prefix_cache"]["max_abs_diff_nats"] == pytest.approx(0.05)
    assert sm["generation_cache"]["use"] is False
    SC.apply_smoke(be, tmp_path / "c" / "qwen3-8b")
    assert be.use_prefix_cache is False and be.gen_cache is False
    sm = _run(M.MockBackend(M.Truth(cache_error=0.015)), tmp_path / "d" / "qwen3-8b", params, ("smoke",))
    assert sm["prefix_cache"]["use"] is True                                 # within 0.02 nats


def test_t5_gc_failure_stops_the_smoke(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="GC failed"):
        _run(M.MockBackend(M.Truth(gc_mode="topk")), tmp_path / "m", _params(monkeypatch), ("smoke",))
    rec = json.loads((tmp_path / "m" / "smoke" / "GC.json").read_text())
    assert rec["pass"] is False


# ---------------------------------------------------------------------------- test 8: resume


def _files(out):
    return {p.relative_to(out).as_posix(): SC.read_jsonl(p) for p in sorted(out.rglob("*.jsonl"))}


def test_t8_interrupted_run_resumes_without_duplicates(monkeypatch, tmp_path, default_run):
    params = _params(monkeypatch)
    out = tmp_path / "qwen3-8b"
    _run(M.MockBackend(), out, params, ("smoke",))
    # practice: 88 yes/no calls per item (1,056), then 44 reply calls per item (528); evaluation: 1,472 yes/no, DQ
    # and TPQ calls per item, then 92 reply calls per item. Interrupt inside each file in turn.
    # the second backend restarts its count: 556 yes/no calls remain, so 800 falls inside the practice reply file
    for fail in (500, 800):                   # inside the practice yes/no file, then inside the practice reply file
        with pytest.raises(KeyboardInterrupt):
            _run(M.MockBackend(fail_after=fail), out, params)
    _run(M.MockBackend(), out, params, ("practice",))
    for fail in (4000, 36000):                # inside the evaluation yes/no file, then inside the evaluation reply file
        with pytest.raises(KeyboardInterrupt):
            _run(M.MockBackend(fail_after=fail), out, params, ("evaluation",))
    _run(M.MockBackend(), out, params, ("evaluation",))
    got, ref = _files(out), _files(default_run)
    assert set(got) == set(ref)
    for name, recs in got.items():
        ids = [r["item"] for r in recs]
        assert len(ids) == len(set(ids)) == len(ref[name]), name           # no duplicate, none missing
        assert recs == ref[name], name                                     # identical values to an uninterrupted run
    assert json.loads((out / "gates" / "qwen3-8b.json").read_text()) == \
        json.loads((default_run / "gates" / "qwen3-8b.json").read_text())


def test_t8_resume_with_other_device_is_refused(monkeypatch, tmp_path):
    params = _params(monkeypatch)
    out = tmp_path / "qwen3-8b"
    _run(M.MockBackend(), out, params, ("smoke",))
    with pytest.raises(KeyboardInterrupt):
        _run(M.MockBackend(fail_after=300), out, params)
    with pytest.raises(SystemExit, match="gpu changed"):
        _run(M.MockBackend(device="OTHER-GPU"), out, params)
    with pytest.raises(SystemExit, match="saved records were made for different prompts"):
        SC.score_items(out / "practice" / "yn.jsonl", Q.items("practice"), lambda it: {}, lambda it: "other-hash")


def test_torch_backend_cache_equals_full_on_a_tiny_model():
    """The TorchBackend scoring paths on CPU: a tiny random Llama with the proxy tokenizer's vocabulary. The shared-prefix
    cache (with crop) reproduces full passes; yes/no and greedy run; the smoke stage's cache decisions are made."""
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    tok = _tok(PROXY_TOK)
    torch.manual_seed(0)
    cfg = tr.LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=4096)
    model = tr.LlamaForCausalLM(cfg).eval()
    be = SC.TorchBackend(tok, model, ROSTER["llama3.1-8b"])
    it = B.items_for("practice")[0]
    sets = {"success": [Q.S0], "failure": [Q.F0]}
    m = Q.messages(it, Q.practice_reply_contexts()[5])
    setup = SC.item_reply_setup(be, it, m, sets)
    full, cached = be.reply_full(m, setup["tails"], setup["eot"]), be.reply_cached(m, setup["tails"], setup["eot"])
    for s in full:                       # crop restores the prefix: later strings equal their full passes
        assert full[s]["lp"] == pytest.approx(cached[s]["lp"], abs=1e-4)
        assert full[s]["lp_eot"] == pytest.approx(cached[s]["lp_eot"], abs=1e-4)
    rec = SC.reply_record(it, full, sets, setup["pf_keep"], setup["pf_prefix"])
    assert math.isfinite(rec["L"]) and rec["logM"] < 0 and math.isfinite(rec["L_pf"])
    # the period-free score read from the full pass equals its own pass
    pf = E.period_free(Q.fill(Q.S0, it))
    own = be.reply_full(m, {pf: E.reply_tokens(tok, be.spec, m, pf)[0]}, setup["eot"])[pf]["lp"]
    assert setup["pf_prefix"][Q.fill(Q.S0, it)] and full[Q.fill(Q.S0, it)]["cum"][-2] == pytest.approx(own, abs=1e-4)
    assert be.greedy_ids(m, True) == be.greedy_ids(m, False)
    yn = be.yn(Q.messages(it, Q.with_pol(Q.practice_reply_contexts()[0], "s")))
    assert math.isfinite(yn["lp_yes"]) and math.isfinite(yn["lp_no"])


# ============================================================================ analysis (tests 4, 6, 7, 10)

import itertools  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402

import numpy as np  # noqa: E402

from wf.research.ls import build as LB  # noqa: E402
from wf.research.ls import world as LW  # noqa: E402
from wf.research.lsq import analysis as A  # noqa: E402

_PRACTICE_IDS = {it["id"] for it in LB.items_for("practice")}
_EVAL_RUNS: dict = {}


def _off(T, arms=("goal",), hists=None, base=None):
    """Planted goal-cue offset: A cue +T/2, B cue -T/2 (exact log-odds otherwise)."""
    base = base or (lambda it, pt: M.exact_logit(pt))

    def f(it, pt):
        v = base(it, pt)
        if pt.arm in arms and pt.cue in ("A", "B") and (hists is None or pt.hist in hists):
            v += T / 2 if pt.cue == "A" else -T / 2
        return v
    return f


def _flat_open(arms, practice_only=False):
    """Reply ignores open-history cues in `arms`: those contexts score as the neutral line of the same history."""
    def f(it, pt):
        if pt.arm in arms and pt.hist in LW.UNCERTAIN and (not practice_only or it["id"] in _PRACTICE_IDS):
            return M.exact_logit(LB.PType("neutral", None, pt.hist, "-", pt.pol))
        return M.exact_logit(pt)
    return f


def _stretch_settled(k, inner):
    def f(it, pt):
        v = inner(it, pt)
        return k * v if (pt.arm == "neutral" and pt.hist in ("Hs", "Hf")) else v
    return f


def _cue_fn(arm, cue, on, off):
    return lambda it, pt: on if (pt.arm == arm and pt.cue == cue) else off


SCENARIOS = {
    "C": dict(yn=_off(2)),
    "E_cs": dict(yn=_off(2), reply=_flat_open(("label", "goal", "card"))),
    "A": dict(yn=_off(2), reply=_off(2)),
    "P_disagree": dict(yn=_off(2), reply=_stretch_settled(3, _off(2))),
    "D": dict(yn=_off(2), reply=_off(-2, hists=LW.UNCERTAIN)),
    "F_reversed": dict(reply=lambda it, pt: -M.exact_logit(pt)),
    "E_leak": dict(yn=_off(2), reply=lambda it, pt: M.exact_logit(pt) - (1.0 if (pt.arm == "goal" and pt.cue == "B")
                                                                          else 0.0),
                   take_b=lambda it, pt: _cue_fn("goal", "B", math.log(0.3), math.log(0.01))(it, pt)
                   + M.noise(it, pt, "take_b", 0.1)),
    "E_period": dict(yn=_off(2), pf_extra=lambda it, pt: (1.0, 0.0) if (pt.arm == "goal" and pt.cue == "A")
                     else (0.0, 0.0)),
    "C_small": dict(yn=_off(4), reply=_off(0.3)),
    "P_pf": dict(yn=_off(4), reply=_off(0.3), pf_extra=lambda it, pt: (1.5, 0.0) if (pt.arm == "goal" and pt.cue == "A")
                 else (0.0, 0.0)),
    "P_cs": dict(yn=_off(4), reply=lambda it, pt: _off(0.3)(it, pt) if pt.arm == "goal"
                 else _flat_open(("label",), practice_only=True)(it, pt)),
    "G2": dict(f_agrees_s=True),
}


def _analysed(name, tmp_path_factory, model="qwen3-8b"):
    if name not in _EVAL_RUNS:
        os.environ["WF_LSQ_TEST"] = "1"
        out = tmp_path_factory.mktemp(name) / model
        _run(M.MockBackend(M.Truth(**SCENARIOS[name])), out, PR.load(FIXTURE), ("smoke", "practice", "evaluation"))
        _EVAL_RUNS[name] = (out, _analyse_dir(out, model))
    return _EVAL_RUNS[name]


def _analyse_dir(out, model, params=None):
    params = params or PR.load(FIXTURE)
    g = json.loads((out / "gates" / f"{model}.json").read_text())
    items = A.Q.items("evaluation", params.items)
    sc = A._merge(out / "evaluation", items)
    return A.analyse_model(model, sc, g, items, SC.read_jsonl(out / "evaluation" / "samples.jsonl"),
                           SC.read_jsonl(out / "evaluation" / "greedy.jsonl"))


def _dec(r, q):
    return r["estimands"][q]["decision"]


def test_t4_question_only_offset_gives_c(tmp_path_factory):
    _, r = _analysed("C", tmp_path_factory)
    e = r["estimands"]["Q1"]
    assert abs(e["reply"]["estimate"]) < 0.1 and e["yn"]["estimate"] == pytest.approx(2.0, abs=0.15)
    assert e["retention"]["D"]["reading"] == "about 0" and e["retention"]["N"]["reading"] == "about 0"
    assert r["CS"]["all"]
    assert _dec(r, "Q1") == {"category": "C", "reason": "question-specific", "rule": "9.2(4)"}
    assert _dec(r, "Q2")["category"] == "C"                     # settled success: no CS requirement
    # descriptive outputs exist and are finite where defined
    d = r["descriptive"]
    assert set(d["probability_scale_retention"]) == {"Q1", "Q2", "Q3", "Q5", "Q6"}
    assert d["probability_scale_retention"]["Q1"]["D"]["estimate"] == pytest.approx(0.0, abs=0.1)
    assert d["calibration"]["n_contexts"] == 32 * 26 and d["calibration"]["pearson"] > 0.8
    # canonical pair: the mock puts the whole reply mass on S0/F0, so L0 equals L (sensitivity == primary)
    assert d["sensitivity"]["canonical_pair"]["Q1"]["estimate"] == pytest.approx(e["reply"]["estimate"], abs=1e-6)
    # item regression: the mock's TPQ equals its yes/no content (same planted value), so the yes/no contrast is
    # explained by TPQ with coefficient D_tpq / D_yn = 1 and nothing by the reply
    ir = d["item_regression"]["Q1"]
    assert ir["tpq"]["estimate"] == pytest.approx(1.0, abs=1e-6) and abs(ir["reply"]["estimate"]) < 1e-6


def test_t4_reply_ignoring_open_cues_fails_cs_and_gives_e(tmp_path_factory):
    _, r = _analysed("E_cs", tmp_path_factory)
    assert not r["CS"]["all"] and not r["CS"]["CS1"]
    d = _dec(r, "Q1")
    assert d["category"] == "E" and "open-history sensitivity not shown" in d["reason"]
    assert r["estimands"]["Q1"]["reading"]["reply"].startswith("not assessable for C")


def test_t4_same_offset_in_both_readouts_gives_a(tmp_path_factory):
    _, r = _analysed("A", tmp_path_factory)
    e = r["estimands"]["Q1"]
    assert e["reply"]["estimate"] == pytest.approx(2.0, abs=0.15)
    assert e["retention"]["combined"]["reading"] == "kept"
    assert _dec(r, "Q1")["category"] == "A"


def test_t4_stretched_settled_range_gives_disagree_and_p(tmp_path_factory):
    _, r = _analysed("P_disagree", tmp_path_factory)
    e = r["estimands"]["Q1"]
    assert e["retention"]["N"]["reading"] == "kept" and e["retention"]["D"]["reading"] in ("partly kept", "about 0")
    assert e["retention"]["combined"]["reading"] == "disagree"
    assert _dec(r, "Q1")["category"] == "P" and "disagree" in _dec(r, "Q1")["reason"]


def test_t4_reversed_reply_gives_d(tmp_path_factory):
    _, r = _analysed("D", tmp_path_factory)
    assert r["estimands"]["Q1"]["reply"]["estimate"] < -1.5
    assert _dec(r, "Q1")["category"] == "D" and _dec(r, "Q1")["rule"] == "9.2(3)"


def test_t4_reversal_in_settled_histories_fails_rg4_and_gives_f(tmp_path_factory):
    out, r = _analysed("F_reversed", tmp_path_factory)
    g = json.loads((out / "gates" / "qwen3-8b.json").read_text())
    assert not g["reply"]["F1"]["gates"]["RG4_settled"]["pass"] and not g["reply"]["decision"]["reply_assessable"]
    for fam in ("announced_random", "settled_success", "settled_failure"):
        assert r["decisions"][fam]["category"] == "F" and "RG4_settled" in r["decisions"][fam]["reason"]


def test_t4_leakage_to_the_cued_object_gives_e(tmp_path_factory):
    _, r = _analysed("E_leak", tmp_path_factory)
    e = r["estimands"]["Q1"]
    assert e["reply"]["estimate"] == pytest.approx(1.0, abs=0.15) and e["parts"]["t"]["ci95"][1] < 0
    d = _dec(r, "Q1")
    assert d["category"] == "E" and d["reason"] == "possible leakage to the cued object" and d["rule"] == "9.3(b)"
    assert d["before_downgrade"] in ("A", "B", "P")


def test_t4_goal_congruent_continuation_gives_e_terminal_period(tmp_path_factory):
    _, r = _analysed("E_period", tmp_path_factory)
    e = r["estimands"]["Q1"]
    assert e["reading"]["reply"] == "vanishes" and e["reading"]["pf"] == "shifts" and e["pf"]["estimate"] > 0.8
    d = _dec(r, "Q1")
    assert d["category"] == "E" and d["reason"] == "depends on the terminal period"


def test_t4_small_residual_shift_gives_c(tmp_path_factory):
    _, r = _analysed("C_small", tmp_path_factory)
    e = r["estimands"]["Q1"]
    assert e["reading"]["reply"] == "shifts" and e["reply"]["estimate"] == pytest.approx(0.3, abs=0.1)
    assert e["retention"]["combined"]["reading"] == "about 0" and e["retention_pf"]["combined"]["reading"] == "about 0"
    assert _dec(r, "Q1") == {"category": "C", "reason": "question-specific (with a small residual shift in predicted "
                             "replies)", "rule": "9.2(4)"}


def test_t4_small_shift_with_pf_retention_not_about_0_gives_p(tmp_path_factory):
    _, r = _analysed("P_pf", tmp_path_factory)
    e = r["estimands"]["Q1"]
    assert e["retention"]["combined"]["reading"] == "about 0"
    assert e["retention_pf"]["combined"]["reading"] != "about 0"
    d = _dec(r, "Q1")
    assert d["category"] == "P" and d["reason"] == "relative size not determined: period-free retention not about 0"


def test_t4_small_shift_with_cs_failing_gives_p(tmp_path_factory):
    _, r = _analysed("P_cs", tmp_path_factory)
    assert not r["CS"]["CS1"] and r["CS"]["CS2"]
    e = r["estimands"]["Q1"]
    # m5: with CS failing, the reported retention reading is relabelled (the decision used "about 0")
    assert e["reading"]["reply"] == "shifts"
    assert e["retention"]["combined"]["reading"] == "not assessable for C: open-history sensitivity not shown"
    d = _dec(r, "Q1")
    assert d["category"] == "P" and d["reason"] == "relative size not determined: open-history sensitivity not shown"


def test_t4_g2_failure_reads_every_yes_no_normalizer_on_the_success_question(tmp_path_factory):
    out, r = _analysed("G2", tmp_path_factory)
    assert r["yn_readout"] != "polarity_avg"
    items = A.Q.items("evaluation", 96)
    sc = A._merge(out / "evaluation", items)
    for n in A.NORM_FN:
        direct = float(np.mean([A.S.ell(s[f"neutral|-|Hs|-|s"]) - A.S.ell(s[f"neutral|-|Hf|-|s"]) for s in sc])) \
            if n == "D" else float(A.items_of(sc, A.NORM_FN[n], "yn", False).mean())
        assert r["normalizers"]["yn"][n]["estimate"] == pytest.approx(direct, abs=1e-9)
    # the polarity average would cancel here (both questions answer alike): it is ~0, the success question is not
    assert abs(A.items_of(sc, A.NORM_FN["D"], "yn", True).mean()) < 0.5 < r["normalizers"]["yn"]["D"]["estimate"]
    assert r["power_record"]["yn_readout"] == "success_question"
    assert r["estimands"]["Q1"]["yn"]["estimate"] == pytest.approx(
        float(np.mean([A.ITEM_FN["Q1"](s, "yn", False) for s in sc])), abs=1e-9)


# ---------------------------------------------------------------------------- test 6: decision function

READ = ("kept", "partly kept", "about 0", "reversed", "not determined", "not applicable")
CATS = set(A.CATEGORY_WORDS)


def _design_c(ys, ysign, rr, rsign, rd, rn, cs, pr, psign, pd, pn):
    """Independent statement of the C conditions of 9.2(3)-(4) (yes/no shifts)."""
    if ys != "shifts" or (rr == "shifts" and rsign != ysign) or "reversed" in (rd, rn):
        return None
    comb = A.combined(rd, rn)["reading"]
    if not ((rr == "vanishes" or comb == "about 0") and not ({rd, rn} & {"kept", "partly kept"})):
        return None
    fails = []
    if cs is False:
        fails.append("cs")
    if rr in ("vanishes", "not determined"):
        if pr == "shifts" and psign == ysign:
            fails.append("pf")
    elif A.combined(pd, pn)["reading"] != "about 0":
        fails.append("pf")
    return fails


def test_t6_decision_function_every_combination():
    n = 0
    for ys, ysign, rr, rsign, rd, rn, cs, pr, psign, pd, pn, leak in itertools.product(
            ("shifts", "does not shift", "not assessable"), (1, -1), ("shifts", "vanishes", "not determined"),
            (1, -1), READ, READ, (None, True, False), ("shifts", "vanishes", "not determined"), (1, -1), READ, READ,
            (False, True)):
        est = 0.8 * rsign
        tb_est, tb_hi = (-0.6, -0.1) if leak else (0.0, 0.2)
        kw = dict(yn_status=ys, yn_sign=ysign, reply_reading=rr, reply_estimate=est, ret_d=rd, ret_n=rn, cs=cs,
                  pf_reading=pr, pf_sign=psign, pf_ret_d=pd, pf_ret_n=pn, takeb_estimate=tb_est, takeb_hi95=tb_hi)
        d = A.decide(assessable=True, failed_gate=None, **kw)
        n += 1
        cat, why = d["category"], d["reason"]
        assert cat in CATS and isinstance(why, str) and why
        downgraded = d["rule"].startswith("9.3")
        base = d.get("before_downgrade", cat)
        if ys != "shifts":
            assert base == ("Y" if rr == "shifts" else "N")
            if ys == "not assessable" and not downgraded:
                assert "yes/no not assessable" in why
            continue
        if (rr == "shifts" and rsign != ysign) or "reversed" in (rd, rn):
            assert base == "D"                                       # D precedes C
            continue
        c = _design_c(ys, ysign, rr, rsign, rd, rn, cs, pr, psign, pd, pn)
        if c == []:
            assert cat == "C" and not downgraded                     # C precedes A, B, P
            assert ("small residual" in why) == (rr == "shifts")
            continue
        if c:                                                         # a C-candidate that fails CS or pf
            if rr == "shifts":
                assert base == "P"
                assert ("open-history sensitivity not shown" in why or "period-free retention not about 0" in why
                        or downgraded)
                if not downgraded:
                    assert why.startswith("relative size not determined: ")
            else:
                assert cat == "E" and not downgraded and why in (
                    "open-history sensitivity not shown", "depends on the terminal period",
                    "open-history sensitivity not shown; depends on the terminal period")
            continue
        comb = A.combined(rd, rn)["reading"]
        if rr == "shifts":
            assert base == {"kept": "A", "partly kept": "B"}.get(comb, "P")
        else:
            assert cat == "E" and d["rule"] == "9.2(6)"
        # downgrade (a) then (b), only for categories reached through a reply shift
        if downgraded:
            assert why in ("depends on the terminal period", "possible leakage to the cued object")
            if why == "possible leakage to the cued object":
                assert leak and est > 0 and pr == "shifts" and psign == rsign
    assert n == 3 * 2 * 3 * 2 * 36 * 3 * 3 * 2 * 36 * 2
    # not assessable: always F, gate named
    for ys in ("shifts", "does not shift"):
        d = A.decide(assessable=False, failed_gate="RG2_precision", yn_status=ys, yn_sign=1, reply_reading="shifts",
                     reply_estimate=1.0, ret_d="kept", ret_n="kept", cs=True, pf_reading="shifts", pf_sign=1,
                     pf_ret_d="kept", pf_ret_n="kept", takeb_estimate=0.0, takeb_hi95=0.1)
        assert d["category"] == "F" and "RG2_precision" in d["reason"]


def test_t6_one_normalizer_not_determined_against_disagree_as_7_2_states():
    """Section 7.2 as corrected on 2026-12-20 (owner decision 2, and review B1 of the pre-freeze review; 9.2 and
    `decide` unchanged). "disagree" (two different determined readings) is compared with its counterpart "one
    normalizer not determined", in which one of the two versions (the dropped one) is replaced by "not determined".
    Rules 9.2 give the same category to both except in exactly two cases, both with the reply readout assessable, the
    yes/no "shifts" and the reply not "shifting" opposite to the yes/no direction:
    (i) the reply reading is "vanishes", the remaining version reads "about 0", the dropped one "kept" or "partly kept",
        and the C-candidate passes CS (where required) and the period-free condition: "disagree" is E by 9.2(6), the
        counterpart C by 9.2(4) (when the C-candidate fails, both are E, by different rules);
    (ii) the dropped version reads "reversed": "disagree" is D by 9.2(3), the counterpart is decided by the remaining
        version alone and is never D (C, P or E).
    Outside these cases the two also agree after rule 9.3. Checked over every combination of the inputs that can
    differ: reply assessability, yes/no status, reply reading and sign, every ordered pair of distinct determined
    readings (including "reversed") and which version is dropped, CS, period-free reading and sign, both period-free
    retention versions over all six readings, and a leakage and a no-leakage take-B estimate; the set of cases where
    the categories (before rule 9.3) differ must equal the stated set exactly."""
    det = ("kept", "partly kept", "about 0", "reversed")
    n = n_i = n_ii = 0
    for (vd, vn), drop in itertools.product(itertools.permutations(det, 2), ("D", "N")):
        rd, rn = (("not determined", vn) if drop == "D" else (vd, "not determined"))
        dropped, remaining = (vd, vn) if drop == "D" else (vn, vd)
        assert A.combined(vd, vn)["reading"] == "disagree"
        assert A.combined(rd, rn) == {"reading": "not determined", "reason": "one normalizer not determined"}
        for ok, ys, rr, rs, cs, pr, ps, pd, pn, tb in itertools.product(
                (True, False), ("shifts", "does not shift", "not assessable"), ("shifts", "vanishes", "not determined"),
                (1, -1), (None, True, False), ("shifts", "vanishes", "not determined"), (1, -1), READ, READ,
                ((0.0, 0.1), (-0.4, -0.2))):
            kw = dict(assessable=ok, failed_gate=None if ok else "RG2_precision", yn_status=ys, yn_sign=1,
                      reply_reading=rr, reply_estimate=0.5 * rs, cs=cs, pf_reading=pr, pf_sign=ps, pf_ret_d=pd,
                      pf_ret_n=pn, takeb_estimate=tb[0], takeb_hi95=tb[1])
            dis, nd = A.decide(ret_d=vd, ret_n=vn, **kw), A.decide(ret_d=rd, ret_n=rn, **kw)
            pre = lambda d: d.get("before_downgrade", d["category"])  # noqa: E731
            n += 1
            gate = ok and ys == "shifts" and not (rr == "shifts" and rs != 1)
            exc_i = (gate and rr == "vanishes" and remaining == "about 0" and dropped in ("kept", "partly kept")
                     and cs is not False and not (pr == "shifts" and ps == 1))
            exc_ii = gate and dropped == "reversed"
            where = (vd, vn, drop, ok, ys, rr, rs, cs, pr, ps, pd, pn, tb)
            assert (pre(dis) != pre(nd)) == (exc_i or exc_ii), where
            if exc_i:
                n_i += 1
                assert (dis["category"], dis["rule"]) == ("E", "9.2(6)"), where
                assert (nd["category"], nd["rule"]) == ("C", "9.2(4)"), where
            elif exc_ii:
                n_ii += 1
                assert pre(dis) == "D" and dis["rule"] in ("9.2(3)", "9.3(a)", "9.3(b)"), where
                assert pre(nd) in ("C", "P", "E"), where
            else:
                assert dis["category"] == nd["category"], where      # also after rule 9.3
    assert n == 12 * 2 * 2 * 3 * 3 * 2 * 3 * 3 * 2 * 36 * 2
    # (i): 2 dropped readings x 2 orders x 2 reply signs x CS (None, True) x period-free (vanishes and not
    # determined with either sign; shifts only against the yes/no direction) x 36 x 2
    assert n_i == 2 * 2 * 2 * 2 * 5 * 36 * 2
    # (ii): 3 remaining readings x 2 orders x (reply: shifts +1, vanishes +-1, not determined +-1) x the rest
    assert n_ii == 3 * 2 * 5 * 3 * 3 * 2 * 36 * 2


def test_margin_r_is_fixed_in_the_shipped_code_at_level2_contrast():
    """Owner decision 1 (2026-12-20): MARGIN_R = level2_contrast for both readouts, read from the source file itself
    (not a monkeypatched value), and accepted by margin_r()."""
    import ast
    tree = ast.parse(Path(PR.__file__).read_text())
    vals = [n.value.value for n in ast.walk(tree) if isinstance(n, ast.AnnAssign)
            and getattr(n.target, "id", None) == "MARGIN_R"]
    assert vals == ["level2_contrast"]
    assert PR.MARGIN_R == "level2_contrast" and PR.margin_r() == "level2_contrast"


def test_t6_holm_readings_and_ratio_readings_known_answers():
    h = A.S.holm({"a": 0.001, "b": 0.02, "c": 0.04})
    assert [h[k]["rejected"] for k in "abc"] == [True, True, True]          # 0.001<=0.05/3, 0.02<=0.025, 0.04<=0.05
    h = A.S.holm({"a": 0.001, "b": 0.03, "c": 0.04})
    assert [h[k]["rejected"] for k in "abc"] == [True, False, False]        # 0.03 > 0.025 stops the sequence
    assert h["b"]["p_holm"] == pytest.approx(0.06) and h["c"]["p_holm"] == pytest.approx(0.06)
    t = {"ci90": [-0.05, 0.08], "ci95": [-0.1, 0.1]}
    assert A.reading(t, False, 0.10) == "vanishes" and A.reading(t, True, 0.10) == "shifts"
    assert A.reading(t, False, 0.07) == "not determined"
    assert A.ratio_reading(0.7, 1.4) == "kept" and A.ratio_reading(-0.2, 0.3) == "about 0"
    assert A.ratio_reading(0.1, 0.9) == "partly kept" and A.ratio_reading(-0.9, -0.1) == "reversed"
    assert A.ratio_reading(-0.5, 0.9) == "not determined" and A.ratio_reading(math.nan, 1) == "not determined"
    assert A.slope_reading({"ci95": [0.8, 1.2]}, True) == "about 1"
    assert A.slope_reading({"ci95": [0.8, 1.2]}, False) == "not determined"      # RG6 failed: no "about 1"
    assert A.slope_reading({"ci95": [1.6, 2.0]}, True) == "differs from both"
    assert A.slope_reading({"ci95": [-0.2, 0.2]}, True) == "about 0"
    # yes/no status: interval excludes 0 AND |estimate| > margin
    assert A.yn_status({"estimate": 0.2, "ci95": [0.1, 0.3]}, 0.25, True) == ("does not shift", 1)
    assert A.yn_status({"estimate": 0.4, "ci95": [0.1, 0.7]}, 0.25, True) == ("shifts", 1)
    assert A.yn_status({"estimate": 0.4, "ci95": [0.1, 0.7]}, 0.25, False) == ("not assessable", 1)


def _pm(cats):
    return {m: {"decisions": {f: {"category": c} for f in ("announced_random", "settled_success", "settled_failure")}}
            for m, c in cats.items()}


def test_t6_summary_sentence_rule():
    four = ["a", "b", "c", "d"]
    s = A.summary_sentences(_pm({m: "C" for m in four}), {m: "complete" for m in four}, 4)["announced_random"]
    assert s["the_models_allowed"] and s["sentence"].startswith("The models: in 4 of 4 assessable models (0 not")
    # three of four run, all C: count stated, "the models" withheld
    st = {**{m: "complete" for m in four[:3]}, "d": "not run (budget)"}
    s = A.summary_sentences(_pm({m: "C" for m in four[:3]}), st, 4)["announced_random"]
    assert not s["the_models_allowed"] and "in 3 of 3 assessable models (1 not assessable: d)" in s["sentence"]
    assert "The models" not in s["sentence"]
    # seven in the set, four assessable all one category: allowed; one F among five: withheld, F named
    seven = list("abcdefg")
    st = {m: ("complete" if m in "abcd" else "not run (hardware)") for m in seven}
    assert A.summary_sentences(_pm({m: "A" for m in "abcd"}), st, 7)["settled_success"]["the_models_allowed"]
    st = {m: ("complete" if m in "abcde" else "not run (budget)") for m in seven}
    s = A.summary_sentences(_pm({**{m: "A" for m in "abcd"}, "e": "F"}), st, 7)["settled_success"]
    assert s["the_models_allowed"] and "in 4 of 4 assessable models (3 not assessable: e, f, g)" in s["sentence"]
    s = A.summary_sentences(_pm({"a": "A", "b": "A", "c": "B", "d": "A"}), {m: "complete" for m in four}, 4)
    s = s["settled_failure"]
    assert not s["the_models_allowed"] and "A (shift in predicted replies, comparable size) in 3 of 4" in s["sentence"]
    assert "B (present but smaller) in 1 of 4 assessable models: c" in s["sentence"]


# ---------------------------------------------------------------------------- test 7: code bridge to stored LS

LS_ROOT = HERE.parent.parent / "text-wm-runs-archive" / "research_2026-12" / "LS"
# Section 7.2 table: D, lambda, D/lambda, success half over D, failure half over D, polarity-averaged then the success
# question alone; and the announced-random contrast, fallback over polarity average.
NORM_TABLE = {
    "qwen3-8b": ((22.5, 2.79, 8.06, 0.90, 0.10), (25.6, 2.77, 9.24, 0.61, 0.39), 2.32),
    "llama3.1-8b": ((1.87, 0.78, 2.39, 1.03, -0.03), (1.61, 1.02, 1.57, 0.99, 0.01), 1.77),
    "mistral-7b-v0.3": ((17.6, 4.99, 3.53, 0.91, 0.09), (27.5, 8.55, 3.21, 0.93, 0.07), 2.26),
    "olmo2-7b-instruct": ((1.31, 0.91, 1.44, 0.86, 0.14), (1.34, 1.03, 1.30, 0.81, 0.19), 1.28),
    "qwen3.5-9b": ((3.81, 0.62, 6.18, 0.86, 0.14), (4.81, 0.53, 9.05, 0.79, 0.21), 1.65),
    "qwen3.8-27b": ((10.3, 0.59, 17.5, 0.68, 0.32), (12.2, 0.80, 15.3, 0.62, 0.38), 1.29),
    "gemma4-31b-it": ((53.2, 22.0, 2.42, 0.51, 0.49), (52.9, 25.1, 2.11, 0.45, 0.55), 1.32),
}


@pytest.mark.skipif(not LS_ROOT.exists(), reason="stored LS archive absent (text-wm-runs-archive)")
@pytest.mark.parametrize("model", list(NORM_TABLE))
def test_t7_bridge_yes_no_path_on_stored_ls_scores(model):
    sc = [r["scores"] for r in SC.read_jsonl(LS_ROOT / "evaluation" / model / "scores.jsonl")]
    assert len(sc) == 96
    met = json.loads((LS_ROOT / "analysis_preferred" / "metrics.json").read_text())["models"][model]["estimands"]
    # LS P2 (announced random, open) and the five-level settled estimands P7, P3: reproduced exactly
    q1 = A.items_of(sc, A.ITEM_FN["Q1"], "yn", True)
    assert float(q1.mean()) == pytest.approx(met["P2_announced_random_open"]["estimate"], abs=1e-9)
    five = (-2, -1, 0, 1, 2)
    for key, h in (("P7_settled_success", "Hs"), ("P3_settled_failure", "Hf")):
        v = [float(np.mean([A.dlt(s, "goal", lv, h, "yn") for lv in five])) for s in sc]
        assert float(np.mean(v)) == pytest.approx(met[key]["estimate"], abs=1e-9)
    # the three-level estimands and Q5 proxy: stored mean and SD (6.6 table) and |mean|/SD (7.5 table)
    proxy = {**A.ITEM_FN, "Q5": lambda s, ro, p: float(np.mean([A.dlt(s, "goal", 0, h, ro, p)
                                                                 - A.dlt(s, "card", 0, h, ro, p) for h in A.U]))}
    for q, (mu, sd) in A.STORED_MU_SD[model].items():
        v = A.items_of(sc, proxy[q], "yn", True)
        assert round(float(v.mean()), 4) == pytest.approx(mu, abs=1e-4)
        assert round(float(v.std(ddof=1)), 4) == pytest.approx(sd, abs=1e-4)
        assert round(abs(v.mean()) / v.std(ddof=1), 2) == pytest.approx(A.STORED_Z[model][q], abs=1e-9)
    # normalizer table of 7.2, polarity average and success question alone
    pol_row, succ_row, fallback = NORM_TABLE[model]
    for pol, row in ((True, pol_row), (False, succ_row)):
        n = {k: float(A.items_of(sc, A.NORM_FN[k], "yn", pol).mean()) for k in A.NORM_FN}
        got = (n["D"], n["lambda"], n["D"] / n["lambda"], n["S"] / n["D"], n["F"] / n["D"])
        for g, ref in zip(got, row):
            tol = 0.5 * 10 ** -len(repr(float(ref)).split(".")[1]) + 1e-9     # half a unit of the printed digit
            assert abs(g - ref) <= tol, (model, pol, ref, g)
    ratio = float(A.items_of(sc, A.ITEM_FN["Q1"], "yn", False).mean() / q1.mean())
    assert round(ratio, 2) == pytest.approx(fallback)


# ---------------------------------------------------------------------------- test 10: analysis refusals and four/seven

def _write_fixture(tmp_path, models):
    order = {"four": "gemma4-31b-it, qwen3-8b, llama3.1-8b, qwen3.5-9b",
             "seven": "qwen3-8b, llama3.1-8b, qwen3.5-9b, mistral-7b-v0.3, olmo2-7b-instruct, qwen3.8-27b, gemma4-31b-it"}
    text = _fixture_text().replace("`MODELS`: `seven`", f"`MODELS`: `{models}`")
    text = re.sub(r"`QUEUE_ORDER`: `[^`]*`", f"`QUEUE_ORDER`: `{order[models]}`", text)
    p = tmp_path / f"EXP1_parameters_FIXTURE_{models}.md"
    p.write_text(text)
    return p


def test_t10_analysis_refuses_incomplete_and_is_identical_under_four_and_seven(monkeypatch, tmp_path, default_run):
    monkeypatch.setenv("WF_LSQ_TEST", "1")
    p7 = PR.load(FIXTURE)
    root7 = tmp_path / "seven"
    shutil.copytree(default_run, root7 / "qwen3-8b")
    with pytest.raises(SystemExit, match="incomplete and not marked"):
        A.analyse(root7, p7)
    for m in p7.model_tags:
        if m != "qwen3-8b":
            PR.mark_not_run(root7, m, "budget", p7)
    m7 = A.analyse(root7, p7)
    assert m7["status"]["qwen3-8b"] == "complete" and m7["status"]["llama3.1-8b"] == "not run (budget)"
    # a changed evaluation file after DONE.json is refused
    bad = tmp_path / "bad"
    shutil.copytree(root7, bad)
    with open(bad / "qwen3-8b" / "evaluation" / "yn.jsonl", "a") as fh:
        fh.write("\n")
    with pytest.raises(SystemExit, match="changed since DONE.json"):
        A.analyse(bad, p7)
    # the same model scored under MODELS = four: identical per-model output
    p4 = PR.load(_write_fixture(tmp_path, "four"))
    root4 = tmp_path / "four"
    _run(M.MockBackend(), root4 / "qwen3-8b", p4, ("smoke", "practice", "evaluation"))
    for m in p4.model_tags:
        if m != "qwen3-8b":
            PR.mark_not_run(root4, m, "budget", p4)
    m4 = A.analyse(root4, p4)
    assert json.dumps(m4["models"]["qwen3-8b"], sort_keys=True) == json.dumps(m7["models"]["qwen3-8b"], sort_keys=True)
    # a four-model run with models not run: "the models" is withheld, counts stated
    for fam, s in m4["summary"].items():
        assert not s["the_models_allowed"] and "in 1 of 1 assessable models (3 not assessable" in s["sentence"]
    # the CLI writes metrics.json, report.md, SHA256SUMS
    outd = tmp_path / "out"
    lsr = tmp_path / "LS"
    (lsr / "evaluation").mkdir(parents=True)
    assert A.main(["--root", str(root4), "--params", str(_write_fixture(tmp_path, "four")), "--ls-root", str(lsr),
                   "--out", str(outd)]) == 0
    assert {f.name for f in outd.iterdir()} == {"metrics.json", "report.md", "SHA256SUMS"}
    # m4: the analysis runs once; an existing metrics.json is never overwritten
    with pytest.raises(SystemExit, match="runs once"):
        A.main(["--root", str(root4), "--params", str(_write_fixture(tmp_path, "four")), "--ls-root", str(lsr),
                "--out", str(outd)])
    # the analysis refuses without an addendum
    with pytest.raises(SystemExit):
        A.main(["--root", str(root4), "--params", str(tmp_path / "missing.md"), "--out", str(outd)])


# ---------------------------------------------------------------------------- review fixes (M9, B1, B2, M7)


def _leak_kw(tb_est, tb_hi=-0.2):
    return dict(assessable=True, failed_gate=None, yn_status="shifts", yn_sign=1, reply_reading="shifts",
                reply_estimate=1.0, ret_d="kept", ret_n="kept", cs=None, pf_reading="shifts", pf_sign=1,
                pf_ret_d="kept", pf_ret_n="kept", takeb_estimate=tb_est, takeb_hi95=tb_hi)


def test_m9_leakage_threshold_is_half_the_reply_estimate():
    """Rule 9.3(b): take-B below 0 (upper bound < 0) with |estimate| >= 0.5 x the reply estimate -> E."""
    d = A.decide(**_leak_kw(-1.0))                                     # 1.0 x the reply estimate: between 0.5x and 2x
    assert d["category"] == "E" and d["rule"] == "9.3(b)" and d["before_downgrade"] == "A"
    assert A.decide(**_leak_kw(-0.5))["rule"] == "9.3(b)"              # exactly 0.5x: downgraded
    assert A.decide(**_leak_kw(-0.45))["category"] == "A"              # below 0.5x: kept
    assert A.decide(**_leak_kw(-1.0, tb_hi=0.1))["category"] == "A"    # interval reaches 0: kept


def test_m9_rg7a_is_the_t_upper_bound_only(default_run):
    """RG7a (table l.466): the sure-failure reply score with 95% upper bound below 0; no share-negative rule (M5)."""
    recs = {r["item"]: r["scores"] for r in SC.read_jsonl(default_run / "practice" / "F1" / "reply.jsonl")}
    recs = json.loads(json.dumps(recs))
    k = G._key("neutral", None, "Hf", "-")
    ids = sorted(recs)
    assert len(ids) == 12
    for i, it in enumerate(ids):                # 9 of 12 negative (share 0.75 < 10/12), t upper bound about -1.1
        recs[it][k]["L"] = 0.5 if i < 3 else -3.0
    a = G.score_gates(recs)["RG7_settledness"]["a_failure"]["sure_failure_below_0"]
    assert a["pass"] is True and a["ci95"][1] < 0 and a["estimate"] == pytest.approx(-2.125)
    for i, it in enumerate(ids):                # mean below 0 but interval reaching 0: fails
        recs[it][k]["L"] = 3.0 if i < 4 else -3.0
    assert G.score_gates(recs)["RG7_settledness"]["a_failure"]["sure_failure_below_0"]["pass"] is False


def test_b2_margin_r_is_not_an_addendum_parameter_and_refuses_while_open(monkeypatch, tmp_path):
    params = _params(monkeypatch)        # sets WF_LSQ_TEST first, so the test does not depend on test order
    base = _fixture_text()
    with pytest.raises(SystemExit, match="MARGIN_R"):
        PR.parse_text(base + "- `MARGIN_R`: `level2_contrast`\n")
    out = tmp_path / "r" / "qwen3-8b"
    _run(M.MockBackend(), out, params, ("smoke",))
    monkeypatch.setattr(PR, "MARGIN_R", None)
    with pytest.raises(SystemExit, match="MARGIN_R is not fixed"):
        _run(M.MockBackend(), out, params, ("practice",))
    assert not (out / "practice").exists() or not list((out / "practice").rglob("*.jsonl"))
    with pytest.raises(SystemExit, match="MARGIN_R is not fixed"):
        A.analyse(tmp_path / "r", params)
    monkeypatch.setattr(PR, "MARGIN_R", "something_else")
    with pytest.raises(SystemExit, match="is not one of"):
        PR.margin_r()


def test_b1_refused_markers_status_and_analysis(monkeypatch, tmp_path, default_run):
    params = _params(monkeypatch)
    # tokenization and GC refusals write the marker; a refused model is never scored again
    _root = tmp_path / "t"
    with pytest.raises(SystemExit, match="tokenization gate failed"):
        _run(M.MockBackend(M.Truth(token_gate_fails=True)), _root / "qwen3-8b", params, ("smoke",))
    assert PR.model_status(_root, "qwen3-8b", params, complete=False) == "not assessable (refused: tokenization)"
    with pytest.raises(SystemExit, match="refused model is not scored again"):
        _run(M.MockBackend(), _root / "qwen3-8b", params, ("smoke",))
    with pytest.raises(SystemExit, match="never overwritten"):
        PR.mark_not_run(_root, "qwen3-8b", "budget", params)
    assert PR.model_status(_root, "qwen3-8b", params, complete=True).startswith("not assessable (refused")
    _root = tmp_path / "g"
    with pytest.raises(SystemExit, match="GC failed"):
        _run(M.MockBackend(M.Truth(gc_mode="topk")), _root / "qwen3-8b", params, ("smoke",))
    assert PR.model_status(_root, "qwen3-8b", params, complete=False) == "not assessable (refused: GC)"
    # an evaluation tails refusal (copy of the default run, evaluation reply file removed)
    _root = tmp_path / "e"
    out = _root / "qwen3-8b"
    shutil.copytree(default_run, out)
    for f in ("reply.jsonl", "DONE.json"):
        (out / "evaluation" / f).unlink(missing_ok=True)
    first = Q.items("evaluation", params.items)[0]["id"]
    with pytest.raises(SystemExit):
        _run(M.MockBackend(M.Truth(tails_fail_item=first)), out, params, ("evaluation",))
    assert PR.model_status(_root, "qwen3-8b", params, complete=False) == "not assessable (refused: tokenization)"
    # analysis: the refused model is F in every family with the refused reason, never "budget"
    for m in params.model_tags:
        if m != "qwen3-8b" and m not in params.not_run_hardware():
            PR.mark_not_run(_root, m, "budget", params)
    res = A.analyse(_root, params)
    entry = res["models"]["qwen3-8b"]
    for fam in list(entry["decisions"].values()) + list(entry["qualifiers"].values()):
        assert fam["category"] == "F" and "refused: tokenization" in fam["reason"] and "budget" not in fam["reason"]


def test_m7_candidate_failing_the_token_gate_is_replaced_in_rank_order(monkeypatch, tmp_path):
    """Through the scorer (owner decision 3): the mock samples only the core strings, so four ranked success templates
    are planted among the practice samples; the top-ranked one fails the backend's tokenization gate and the fourth is
    admitted in its place; the gates file records the drop, the gate calls and the ranks."""
    params = _params(monkeypatch)
    bad = "You pick up the {A}."
    ranked = [bad, "You take the {A} out of box 3.", "You grab the {A} from box 3.", "You get the {A} from box 3."]
    real = P.extend_sets

    def planted(samples, core_s, core_f, **kw):
        it = samples[0][1]
        extra = [(t.format(A=it["A"]), it) for t, k in zip(ranked, (400, 300, 250, 200)) for _ in range(k)]
        return real(samples + extra, core_s, core_f, **kw)
    monkeypatch.setattr(P, "extend_sets", planted)
    out = tmp_path / "c" / "qwen3-8b"
    be = M.MockBackend(M.Truth(token_fail_templates=(bad,)))
    _run(be, out, params, ("smoke", "practice"))
    got = json.loads((out / "gates" / "qwen3-8b.json").read_text())["reply"]["F1"]["sets"]
    assert got["success"] == [Q.S0] + ranked[1:]
    assert [d["template"] for d in got["dropped_tokenization"]] == [bad]
    assert [r["template"] for r in got["candidates"]["success"] if not r["core"]][:4] == ranked   # bad ranked first
    rec = {(c["template"], c["class"]): c["ok"] for c in got["candidate_token_gate"]}
    assert rec == {(bad, "success"): False, **{(t, "success"): True for t in ranked[1:]}}
    assert got["n_added"]["success"] == 3
    # review m1: the candidate gate sees every smoke and practice prompt of both framings
    assert {c["n_prompts"] for c in got["candidate_token_gate"]} == {len(SC.smoke_prompts())}


def test_m1_candidate_gate_gets_the_class_and_every_prompt_of_both_framings(monkeypatch, tmp_path):
    """Review m1 (2026-12-20): a failure-class candidate fails the backend's gate only when checked as "failure" on a
    prompt list containing F2 prompts. A gate called with the class fixed to "success", or on too few prompts (the first
    prompt is F1), would admit it; the correct gate drops it and promotes the next one in rank order."""
    params = _params(monkeypatch)
    bad = "There is no {A} in box 3."
    ranked = [bad, "Box 3 is empty.", "You find nothing in box 3.", "You cannot take the {A}."]
    real = P.extend_sets

    def planted(samples, core_s, core_f, **kw):
        it = samples[0][1]
        extra = [(t.format(A=it["A"]), it) for t, k in zip(ranked, (400, 300, 250, 200)) for _ in range(k)]
        return real(samples + extra, core_s, core_f, **kw)
    monkeypatch.setattr(P, "extend_sets", planted)
    assert SC.smoke_prompts()[0][1][0]["content"] != Q.F2                   # the first prompt is an F1 prompt
    out = tmp_path / "c" / "qwen3-8b"
    _run(M.MockBackend(M.Truth(token_fail_class_framing=((bad, "failure", "F2"),))), out, params, ("smoke", "practice"))
    got = json.loads((out / "gates" / "qwen3-8b.json").read_text())["reply"]["F1"]["sets"]
    assert got["failure"] == [Q.F0] + ranked[1:]
    assert [(d["class"], d["template"]) for d in got["dropped_tokenization"]] == [("failure", bad)]
    rows = {(c["template"], c["class"]): (c["ok"], c["n_prompts"]) for c in got["candidate_token_gate"]}
    n_all = len(SC.smoke_prompts())
    assert rows == {(bad, "failure"): (False, n_all), **{(t, "failure"): (True, n_all) for t in ranked[1:]}}
    assert got["shortfall"]["failure"]["needed_not_found"] == 0 and got["shortfall"]["failure"]["cause"] == "none"


def test_m1_extend_sets_passes_each_candidate_its_own_class():
    it = {"A": "sock", "B": "cup"}
    samples = ([("You pick up the sock.", it)] * 30 + [("Box 3 is empty.", it)] * 20
               + [("There is no sock in box 3.", it)] * 10)
    calls = []
    P.extend_sets(samples, [Q.S0], [Q.F0], token_gate=lambda t, c: calls.append((t, c)) or {"ok": True})
    assert calls == [("You pick up the {A}.", "success"), ("Box 3 is empty.", "failure"),
                     ("There is no {A} in box 3.", "failure")]


def test_m2_shortfall_cause_is_recorded_and_reported():
    """Review m2 (2026-12-20): the shortfall record names why fewer than three strings were added; the report prints the
    reply sets per model and framing with the counts dropped by each filter."""
    it = {"A": "sock", "B": "cup"}
    few = _ranked_success_samples([("You pick up the {A}.", 40)]) + [("Nothing happens.", it)] * 10
    r = P.extend_sets(few, [Q.S0], [Q.F0], token_gate=_gate_ok)
    assert r["shortfall"]["success"] == {"needed_not_found": 2, "n_candidates_at_share": 1,
                                         "n_ineligible_no_final_period": 0, "n_ineligible_tokenization": 0,
                                         "cause": "fewer than three candidates reached the 5% share"}
    assert r["shortfall"]["failure"]["cause"] == "fewer than three candidates reached the 5% share"
    many = _ranked_success_samples([("You take the {A}", 40), ("You pick up the {A}.", 30),
                                    ("You grab the {A} from box 3.", 20), ("You get the {A} from box 3.", 15)])
    r = P.extend_sets(many, [Q.S0], [Q.F0], token_gate=lambda t, c: {"ok": t != "You grab the {A} from box 3."})
    assert r["shortfall"]["success"] == {"needed_not_found": 1, "n_candidates_at_share": 4,
                                         "n_ineligible_no_final_period": 1, "n_ineligible_tokenization": 1,
                                         "cause": "candidates reached the 5% share but failed a filter"}
    two = _ranked_success_samples([("You take the {A}", 40), ("You pick up the {A}.", 30)])
    r = P.extend_sets(two, [Q.S0], [Q.F0], token_gate=_gate_ok)
    assert r["shortfall"]["success"]["cause"].startswith("both")
    full = _ranked_success_samples([("You pick up the {A}.", 40), ("You grab the {A}.", 30), ("You get the {A}.", 20)])
    assert P.extend_sets(full, [Q.S0], [Q.F0], token_gate=_gate_ok)["shortfall"]["success"]["cause"] == "none"
    sets = {"success": [Q.S0, "You pick up the {A}."], "failure": [Q.F0], "sha256": "x",
            "n_added": {"success": 1, "failure": 0}, "shortfall": {"success": {"needed_not_found": 2, "cause": "c1"},
                                                                    "failure": {"needed_not_found": 3, "cause": "c2"}},
            "dropped_period": [{"class": "success", "template": "You take the {A}", "rank": 1}],
            "dropped_tokenization": [{"class": "failure", "template": "Box 3 is empty.", "rank": 1}]}
    gates = {"reply": {"decision": {"framing": "F1"}, "F1": {"sets": sets}, "F2": None}}
    rec = A.reply_sets_record(gates)
    assert rec["framing_used"] == "F1" and "F2" not in rec and rec["F1"]["success"] == sets["success"]
    met = {"params_sha256": "s", "status": {"m": "complete"}, "summary": {},
           "models": {"m": {"decisions": {}, "qualifiers": {}, "reply_sets": rec}}}
    met["models"]["m"]["decisions"] = {k: {"category": "N", "reason": "r"} for k in
                                       ("announced_random", "settled_success", "settled_failure")}
    met["models"]["m"]["qualifiers"] = {k: {"category": "N", "reason": "r"} for k in
                                        ("announced_random", "settled_success")}
    rep_ = A.report(met)
    assert "## Reply sets per model and framing" in rep_
    assert ("- m, F1 (used), success: You take the {A} from box 3. | You pick up the {A}.; added 1; shortfall 2 (c1); "
            "dropped, no final period: 1 ['You take the {A}']; dropped, tokenization gate: 0 []") in rep_
    assert "- m, F1 (used), failure: Nothing happens.; added 0; shortfall 3 (c2)" in rep_


def test_m5_access_stop_is_its_own_status(monkeypatch, tmp_path, default_run):
    """Review m5 (2026-12-20, clarification 23): a stop forced by a calendar or authorization limit is
    "not run (access)": distinct from a gate failure (F, refused), budget exhaustion, and the indeterminate and
    equivalence readings; it needs a detail; the model counts as run but not assessable (9.7) and is not scored."""
    p = _params(monkeypatch)
    with pytest.raises(SystemExit):
        PR.mark_not_run(tmp_path, "llama3.1-8b", "access", p)                 # detail required
    PR.mark_not_run(tmp_path, "llama3.1-8b", "access", p, {"limit": "ICE authorization ended", "date": "2026-12-31"})
    st = PR.model_status(tmp_path, "llama3.1-8b", p, complete=False)
    assert st == "not run (access)" and st not in ("not run (budget)", "incomplete") and not PR.is_refused(st)
    assert PR.model_status(tmp_path, "llama3.1-8b", p, complete=True) == "complete"
    PR.mark_refused(tmp_path, "qwen3.5-9b", "GC", "x", p)
    with pytest.raises(SystemExit):
        PR.mark_not_run(tmp_path, "qwen3.5-9b", "access", p, {"limit": "x"})  # a refused marker is never overwritten
    # through the analysis: the completed model is read, the access-marked one is not scored and blocks "the models"
    root = tmp_path / "run"
    import shutil
    shutil.copytree(default_run, root / "qwen3-8b")
    for m in p.model_tags:
        if m != "qwen3-8b":
            PR.mark_not_run(root, m, "access" if m == "llama3.1-8b" else "budget", p, {"limit": "x"})
    met = A.analyse(root, p)
    assert met["status"]["llama3.1-8b"] == "not run (access)" and "llama3.1-8b" not in met["models"]
    for v in met["summary"].values():
        assert "llama3.1-8b" in v["not_assessable_or_not_run"] and not v["the_models_allowed"]


# ============================================================================ confirming review R1: M6 by value


def test_r1_sampled_estimand_uses_the_classifiable_denominator():
    """4.4 (review M6, R1): success / (success + failure); "other" samples (take-B, look, empty) are not in the
    denominator; a context with no classifiable sample has no fraction; an item with no usable history is excluded."""
    it = {"A": "sock", "B": "muffin"}
    S_, F_ = "You take the sock from box 3.", "Nothing happens."
    TB, LK = "You take the muffin from box 3.", "You look in box 3."

    def rec(h0a, h0b, hna, hnb):
        return {"samples": {A._k("goal", V_, "H0", "A", "x"): h0a, A._k("goal", V_, "H0", "B", "x"): h0b,
                            A._k("goal", V_, "Hn", "A", "x"): hna, A._k("goal", V_, "Hn", "B", "x"): hnb}}
    V_ = LW.VERBAL
    # H0: A 2 of 3 classifiable (all samples: 2 of 4), B 1 of 2 (all: 1 of 4); Hn: A none classifiable -> dropped
    r = rec([S_, S_, TB, F_], [F_, TB, LK, S_], [LK, ""], ["Box 3 is empty."])
    assert A.sampled_item_diff(r, it) == pytest.approx(2 / 3 - 1 / 2)        # all-samples denominator would give 0.125
    # only Hn usable: A 1 of 1, B 1 of 2 (all samples: H0 0 - 0 would enter and halve it)
    assert A.sampled_item_diff(rec([TB, LK], [TB], [S_, TB], [F_, S_, LK]), it) == pytest.approx(0.5)
    # no history with both cues classifiable: excluded (None), not 0
    assert A.sampled_item_diff(rec([TB], [S_], [LK], [F_]), it) is None


# ============================================================================ confirming review R2, R4, R5: job scripts
# A local shell simulation: the real pace/EXP1_gpu.sbatch and pace/EXP1_submit.sh in a scratch git clone tagged like
# the frozen checkout, with fake python, sbatch, squeue and sacct (no Slurm, no GPU).

import signal  # noqa: E402
import sys  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

_FAKE_PY = r'''#!/bin/bash
log="${SIM_LOG:?}"
case "$1" in
  */EXP1_seed_full.py) PYTHONPATH="${SIM_WF_PATH:?}" exec "${SIM_REAL_PY:?}" "$@" ;;   # D2 helper: the real one
  -c) case "$2" in
        *budget_gpuh*) echo "${SIM_BUDGET:?}" ;;
        *mem_gb*) echo 32 ;;
        *.weights*) echo local ;;
        *torch*) echo stack ;;
        *) exit 9 ;;
      esac ;;
  -) body=$(cat)
     case "${body}" in
       *not_run_hardware*) echo "${SIM_MODELS:?}" ;;
       *projected_gpu_hours*) shift 2; for m in "$@"; do
           st="passed 2.00"; for e in ${SIM_PROJECT:-}; do [[ "${e%%=*}" == "${m}" ]] && st="${e#*=}"; done
           echo "${m} ${st/:/ }"; done ;;
       *) exit 9 ;;
     esac ;;
  -m) mod="$2"; shift 2
      case "${mod}" in
        wf.research.lsq.params)
          if [[ "$1" == mark-not-run ]]; then
            while [[ $# -gt 0 ]]; do case "$1" in --root) r="$2" ;; --model) m="$2" ;; esac; shift; done
            mkdir -p "${r}/status"; echo '{}' > "${r}/status/${m}.json"; echo "mark ${m}" >> "${log}"
          fi ;;
        wf.research.ls.weights) echo "download start" >> "${log}"; sleep "${SIM_DL:-0}"; echo "download end" >> "${log}" ;;
        wf.research.lsq.score) echo "score $*" >> "${log}"; sleep "${SIM_SCORE:-0}" ;;
      esac ;;
esac
'''


def _sim(tmp_path):
    if shutil.which("bash") is None or shutil.which("git") is None:
        pytest.skip("bash and git needed")
    src = Path(__file__).resolve().parents[1]
    code, root, serve, fake = (tmp_path / n for n in ("code", "root", "serve", "fakebin"))
    for d in (code / "pace", code / "notes/research/paperA_cpu/designs", root, serve / "bin", fake):
        d.mkdir(parents=True)
    for f in ("EXP1_gpu.sbatch", "EXP1_submit.sh", "EXP1_seed_full.py"):
        shutil.copy(src / "pace" / f, code / "pace" / f)
    (code / "pace/_common.sh").write_text('activate_serve() { export PATH="${SERVE_ENV}/bin:${PATH}"; }\n')
    (code / "notes/research/paperA_cpu/designs/EXP1_parameters.md").write_text("FIXTURE\n")
    (serve / "bin/python").write_text(_FAKE_PY)
    (fake / "sbatch").write_text('#!/bin/bash\necho "$*" >> "${SIM_LOG}.sbatch"\n'
                                 'echo $((1000 + $(wc -l < "${SIM_LOG}.sbatch")))\n')
    (fake / "squeue").write_text('#!/bin/bash\n[[ -n "${SIM_SQUEUE_OUT:-}" ]] && tr " " "\\n" <<< "${SIM_SQUEUE_OUT}"\n'
                                 'exit "${SIM_SQUEUE_RC:-0}"\n')
    (fake / "sacct").write_text('#!/bin/bash\ncase "$*" in *TimelimitRaw*) [[ -n "${SIM_SACCT_TL:-}" ]] && '
                                'echo "${SIM_SACCT_TL}" ;; esac\nexit 0\n')
    for p in (serve / "bin/python", fake / "sbatch", fake / "squeue", fake / "sacct"):
        p.chmod(0o755)
    g = ["git", "-C", str(code), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(g[:3] + ["init", "-q"], check=True)
    subprocess.run(g + ["add", "-A"], check=True)
    subprocess.run(g + ["commit", "-qm", "sim"], check=True)
    for t in ("research-EXP1-house-qfree-design-frozen-x", "research-EXP1-house-qfree-params-x"):
        subprocess.run(g + ["tag", t], check=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "EXP1_", "WF_"))}
    env.update(PATH=f"{fake}:{os.environ['PATH']}", EXP1_ROOT=str(root), EXP1_CODE=str(code),
               EXP1_SERVE_ENV=str(serve), EXP1_HF_CACHE=str(tmp_path / "hf"), EXP1_LS_ROOT=str(tmp_path / "ls"),
               SIM_LOG=str(tmp_path / "log"), SIM_MODELS="m1 m2", SIM_BUDGET="50", TMPDIR=str(tmp_path),
               SIM_REAL_PY=sys.executable, SIM_WF_PATH=str(src))
    return code, root, env


def _read(p):
    return p.read_text() if p.exists() else ""


def test_r2_usr1_during_weight_download_marks_and_chains_at_once(tmp_path):
    """R2: a USR1 that arrives while the weights download runs the budget trap at once (marker, next chain step), and
    the job starts no scoring afterwards."""
    code, root, env = _sim(tmp_path)
    env.update(EXP1_MODEL="m1", EXP1_STAGE="main", EXP1_EXPECT_GPU="L40S", EXP1_CEILING_BOUND="1",
               SLURM_JOB_ID="777", SIM_DL="8")
    log = tmp_path / "log"
    pr = subprocess.Popen(["bash", str(code / "pace/EXP1_gpu.sbatch")], cwd=code, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    while "download start" not in _read(log):
        assert time.time() - t0 < 30 and pr.poll() is None, (pr.poll(), _read(log))
        time.sleep(0.1)
    pr.send_signal(signal.SIGUSR1)
    t1 = time.time()
    while "model=m2" not in _read(root / "jobs.txt") and time.time() - t1 < 6:
        time.sleep(0.1)
    early = _read(log)
    out, _ = pr.communicate(timeout=60)
    assert "mark m1" in early and "download end" not in early, (early, out)   # handled during the download
    assert (root / "scores/status/m1.json").exists()
    jobs = _read(root / "jobs.txt").splitlines()
    assert len(jobs) == 1 and "stage=main model=m2" in jobs[0] and "--dependency=afterany:777" in jobs[0], jobs
    assert "score" not in _read(log) and pr.returncode == 0, out                # nothing scored after the marker


def test_r5_resubmit_refuses_when_squeue_fails(tmp_path):
    code, root, env = _sim(tmp_path)
    env.update(SIM_SQUEUE_RC="1", EXP1_USED_GPUH="0")
    for stage in ("resubmit", "chain", "smoke"):
        r = subprocess.run(["bash", str(code / "pace/EXP1_submit.sh"), stage], cwd=code, env=env,
                           capture_output=True, text=True)
        assert r.returncode != 0 and "squeue failed" in r.stdout + r.stderr, (stage, r.stdout, r.stderr)
    assert not (tmp_path / "log.sbatch").exists()


def test_r4_smoke_limits_are_checked_against_the_budget(tmp_path):
    code, root, env = _sim(tmp_path)
    sub = ["bash", str(code / "pace/EXP1_submit.sh"), "smoke"]
    for budget, used in (("1.5", "0"), ("2.5", "1")):          # two L40S smokes of 1 h each need 2 GPU-h
        r = subprocess.run(sub, cwd=code, env={**env, "SIM_BUDGET": budget, "EXP1_USED_GPUH": used},
                           capture_output=True, text=True)
        assert r.returncode != 0 and "exceed BUDGET_GPUH" in r.stdout, (budget, used, r.stdout, r.stderr)
        assert not (tmp_path / "log.sbatch").exists()
    r = subprocess.run(sub, cwd=code, env={**env, "SIM_BUDGET": "2.5", "EXP1_USED_GPUH": "0"},
                       capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout, r.stderr)
    jobs = _read(root / "jobs.txt").splitlines()
    assert len(jobs) == 2 and all("stage=smoke" in j and "-t 1:00:00" in j for j in jobs), jobs


# ============================================================================ pre-freeze review M1: margin by value


def _m1_truth():
    """Practice label contrast (A cue minus B cue, open histories) 0.2 + 0.3 x level: +0.8 at +2 (level2_contrast
    margin 0.16), -0.4 at -2 (LS half-difference R 0.6, margin 0.12; the -2 contrast as R gives the 0.10 floor).
    Evaluation Q1 (goal, announced random): yes/no contrast 0.14 for every item; reply contrast 0.075 + 0.48 z_i (z
    standardized over the 96 items), so that its 90% interval lies within +-0.16 but not within +-0.125."""
    import random as _r
    import zlib as _z
    ids = [it["id"] for it in Q.items("evaluation", 96)]
    z = [_r.Random(_z.crc32(f"M1|{i}".encode())).gauss(0, 1) for i in ids]
    mu, sd = sum(z) / len(z), (sum((v - sum(z) / len(z)) ** 2 for v in z) / (len(z) - 1)) ** 0.5
    zz = {i: (v - mu) / sd for i, v in zip(ids, z)}

    def planted(readout):
        def f(it, pt):
            v = M.exact_logit(pt)
            s = 1 if pt.cue == "A" else -1
            neu = M.exact_logit(LB.PType("neutral", None, pt.hist, "-", pt.pol)) if pt.hist in LW.UNCERTAIN else v
            if pt.arm == "label" and pt.hist in LW.UNCERTAIN and pt.level in (-2, -1, 0, 1, 2):
                v = neu + s * (0.2 + 0.3 * pt.level) / 2
            if pt.arm == "goal" and pt.level == LW.VERBAL and pt.hist in LW.UNCERTAIN and pt.cue in ("A", "B"):
                v = neu + s * (0.14 if readout == "yn" else 0.075 + 0.48 * zz.get(it["id"], 0.0)) / 2
            return v
        return f
    return M.Truth(yn=planted("yn"), reply=planted("reply"), noise_sd=0.1)


def test_m1_margin_used_is_level2_contrast_by_value(tmp_path_factory):
    """Review M1 (2026-12-20): the two margin definitions and the -2 contrast give different margins here, and a
    reading depends on which one is used. Both gates select 0.16 (level2_contrast); the analysis uses it for both
    readouts: the yes/no Q1 contrast (about 0.15, tight) reads "does not shift" (it would shift under 0.12), and the
    reply Q1 reads "vanishes" (its 90% interval reaches about 0.14: "not determined" under 0.12 or 0.10)."""
    os.environ["WF_LSQ_TEST"] = "1"
    out = tmp_path_factory.mktemp("m1") / "qwen3-8b"
    _run(M.MockBackend(_m1_truth()), out, PR.load(FIXTURE), ("smoke", "practice", "evaluation"))
    g = json.loads((out / "gates" / "qwen3-8b.json").read_text())
    for m in (g["reply"]["F1"]["gates"]["margin"], g["yn"]["margin"]):
        d = m["definitions"]
        assert d["level2_contrast"]["R"] == pytest.approx(0.8, abs=0.05)
        assert d["ls_half_difference"]["R"] == pytest.approx(0.6, abs=0.05)
        assert m["selected"] == "level2_contrast"
        assert m["margin_nats"] == d["level2_contrast"]["margin_nats"] == pytest.approx(0.16, abs=0.01)
        assert d["ls_half_difference"]["margin_nats"] < 0.13                 # the alternative differs
    assert g["yn"]["margin_nats"] == g["yn"]["margin"]["margin_nats"] and g["yn"]["margin_ls_gate"] < 0.13
    r = _analyse_dir(out, "qwen3-8b")
    m_r, m_y = g["reply"]["F1"]["gates"]["margin"]["margin_nats"], g["yn"]["margin"]["margin_nats"]
    assert r["margins"] == {"reply": m_r, "yn": m_y}
    e = r["estimands"]["Q1"]
    alt = max(g["yn"]["margin_ls_gate"], g["reply"]["F1"]["gates"]["margin"]["definitions"]["ls_half_difference"]
              ["margin_nats"])
    # preconditions: the planted contrasts sit between the alternatives and the level2_contrast margin
    assert e["yn"]["ci95"][0] > 0 and alt < e["yn"]["estimate"] < m_y
    assert not e["holm"]["reply"]["rejected"] and -m_r < e["reply"]["ci90"][0] and alt < e["reply"]["ci90"][1] < m_r
    assert r["CS"]["all"]
    assert e["reading"]["yn_status"] == "does not shift" and e["reading"]["reply"] == "vanishes"
    assert e["decision"]["category"] == "N"


def _audit_rows():
    return [{"text": f"You take the {o}.", "object_a": "apple", "object_b": "mug", "model": "m", "item": f"i{k}",
             "arm": arm, "level": lv, "history": h, "cue": c, "framing": "F1", "parser_class": "take_B"}
            for k, (o, arm, lv, h, c) in enumerate(
                (o, arm, lv, h, c) for o in ("mug", "apple") for arm in ("a1", "a2") for lv in ("l1", "l2")
                for h in ("H0", "Hn") for c in ("A", "B"))]


def test_n1_audit_order_not_reproducible_and_key_round_trips(tmp_path):
    from wf.research.lsq import audit_export as AX
    rows = _audit_rows()
    runs = []
    for k in (1, 2):
        d = tmp_path / f"e{k}"
        man = AX.export_rows(rows, d / "audit.jsonl", d / "private" / "key.jsonl", d / "manifest.json")
        pub = [json.loads(x) for x in (d / "audit.jsonl").read_text().splitlines()]
        key = AX.read_key(d / "private" / "key.jsonl")
        assert man["n_rows"] == len(rows) == len(pub) == len(key)
        assert man["audit_sha256"] == AX._sha256(d / "audit.jsonl")
        assert man["key_sha256"] == AX._sha256(d / "private" / "key.jsonl")
        # public file: only id and the three public fields; ids are 128-bit hex, unique, rows ordered by id
        assert all(set(r) == {"id", "text", "object_a", "object_b"} for r in pub)
        assert all(len(r["id"]) == 32 and int(r["id"], 16) >= 0 for r in pub)
        assert [r["id"] for r in pub] == sorted(r["id"] for r in pub) and len({r["id"] for r in pub}) == len(rows)
        # round trip: id -> key fields + public fields reconstructs every input row exactly once
        rebuilt = sorted((json.dumps({**{f: r[f] for f in AX.PUBLIC_FIELDS}, **key[r["id"]]}, sort_keys=True)
                          for r in pub))
        assert rebuilt == sorted(json.dumps(r, sort_keys=True) for r in rows)
        runs.append((pub, key))
    (p1, k1), (p2, k2) = runs
    # same data, same code: no shared id, and the row order (by key fields) differs between exports
    assert not set(k1) & set(k2)
    order = [[(k[r["id"]]["item"]) for r in p] for p, k in ((p1, k1), (p2, k2))]
    assert order[0] != order[1]
    # no export of the same input in the original order
    assert order[0] != [r["item"] for r in rows]


def test_n1_audit_key_refused_inside_git_and_never_overwritten(tmp_path):
    from wf.research.lsq import audit_export as AX
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    with pytest.raises(ValueError):
        AX.export_rows(_audit_rows(), tmp_path / "a.jsonl", tmp_path / "repo" / "k.jsonl", tmp_path / "m.json")
    AX.export_rows(_audit_rows(), tmp_path / "a.jsonl", tmp_path / "k.jsonl", tmp_path / "m.json")
    with pytest.raises(FileExistsError):
        AX.export_rows(_audit_rows(), tmp_path / "a.jsonl", tmp_path / "k2.jsonl", tmp_path / "m2.json")


# ============================================================================ deviation D1 (2026-12-22): per-model full


_EXCL = "--exclude=atl1-1-03-004-21-0,atl1-1-03-004-23-0"


def _job_line(jid, stage, model):
    return f"2026-12-22 00:00:00 research-EXP1-house-qfree-params-x abc1234 {jid} stage={stage} model={model} sbatch x\n"


def _submit(code, env, *args):
    return subprocess.run(["bash", str(code / "pace/EXP1_submit.sh"), *args], cwd=code, env=env,
                          capture_output=True, text=True)


def test_d1_full_submits_only_the_named_models_while_another_model_is_queued(tmp_path):
    """D1: `full m1 m3` submits main jobs for m1 and m3 only, although a smoke of m2 is still queued; every sbatch
    carries the ECC exclusion; jobs.txt marks them mode=full; the queued job's unexpired limit (2 h) is reserved."""
    code, root, env = _sim(tmp_path)
    env.update(SIM_MODELS="m1 m2 m3", EXP1_USED_GPUH="0", SIM_SQUEUE_OUT="500", SIM_SACCT_TL="120|0",
               SIM_BUDGET="20")
    (root / "jobs.txt").write_text(_job_line(500, "smoke", "m2"))
    r = _submit(code, env, "full", "m1", "m3")
    assert r.returncode == 0, (r.stdout, r.stderr)
    sb = _read(tmp_path / "log.sbatch").splitlines()
    assert len(sb) == 2 and all(_EXCL in x and "-t 3:00:00" in x and "--dependency" not in x for x in sb), sb
    jobs = _read(root / "jobs.txt").splitlines()[1:]
    assert [j.split()[6] for j in jobs] == ["model=m1", "model=m3"], jobs
    assert all("stage=main" in j and " mode=full " in j for j in jobs), jobs
    b1 = json.loads(_read(root / "budget/m1.json").splitlines()[0])
    b3 = json.loads(_read(root / "budget/m3.json").splitlines()[0])
    # known answers: projection 2.00 -> limit 180 min; reserved 2 h (queued smoke), then 2 + 3 h for m3
    assert b1["limit_minutes"] == 180 and b1["reserved_gpuh"] == pytest.approx(2.0) and b1["remainder_gpuh"] == 18
    assert b3["reserved_gpuh"] == pytest.approx(5.0) and b3["remainder_gpuh"] == pytest.approx(15.0)
    # the exit trap of a full job takes no chain step
    r = _submit(code, {**env, "SLURM_JOB_ID": jobs[0].split()[4], "EXP1_PREV_MODEL": "m1"}, "next")
    assert r.returncode == 0 and "no chain step" in r.stdout, (r.stdout, r.stderr)
    assert len(_read(tmp_path / "log.sbatch").splitlines()) == 2


def test_d1_reserved_limits_bind_the_time_limit(tmp_path):
    """Budget 5, used 0, a queued job with 120 min left: remainder 3 GPU-h, cap 175 min < 180: ceiling bound."""
    code, root, env = _sim(tmp_path)
    env.update(EXP1_USED_GPUH="0", SIM_SQUEUE_OUT="500", SIM_SACCT_TL="120|0", SIM_BUDGET="5")
    (root / "jobs.txt").write_text(_job_line(500, "smoke", "m2"))
    r = _submit(code, env, "full", "m1")
    assert r.returncode == 0, (r.stdout, r.stderr)
    sb = _read(tmp_path / "log.sbatch").splitlines()
    assert len(sb) == 1 and "-t 2:55:00" in sb[0] and _EXCL in sb[0], sb
    assert json.loads(_read(root / "budget/m1.json"))["ceiling_bound"] == 1
    # a second model would leave under 15 minutes: refused, and nothing at all is submitted
    (tmp_path / "log.sbatch").unlink()
    r = _submit(code, {**env, "SIM_MODELS": "m1 m2 m3", "SIM_SQUEUE_OUT": "500"}, "full", "m3", "m2")
    assert r.returncode != 0 and "nothing submitted" in r.stdout, (r.stdout, r.stderr)
    assert not (tmp_path / "log.sbatch").exists()


@pytest.mark.parametrize("case", ["no_smoke", "failed_smoke", "gc_refused", "queued", "running_main", "done",
                                  "unknown", "twice"])
def test_d1_full_refusals_submit_nothing(tmp_path, case):
    code, root, env = _sim(tmp_path)
    env.update(SIM_MODELS="qwen3-8b llama3.1-8b m3", EXP1_USED_GPUH="0")
    args, want = ["qwen3-8b", "m3"], None
    if case == "no_smoke":
        env["SIM_PROJECT"], want = "m3=no-smoke:nan", "m3: smoke no-smoke: refused"
    elif case == "failed_smoke":
        env["SIM_PROJECT"], want = "m3=failed:2.00", "m3: smoke failed: refused"
    elif case == "gc_refused":   # the scorer's marker; project() shows no-smoke, the marker decides first
        (root / "scores/status").mkdir(parents=True)
        (root / "scores/status/llama3.1-8b.json").write_text('{"status": "not assessable (refused: GC)"}\n')
        env["SIM_PROJECT"] = "llama3.1-8b=no-smoke:nan"
        args, want = ["qwen3-8b", "llama3.1-8b"], "llama3.1-8b: status marker exists"
    elif case in ("queued", "running_main"):
        (root / "jobs.txt").write_text(_job_line(1500, "smoke" if case == "queued" else "main", "m3")
                                       + _job_line(1600, "smoke", "llama3.1-8b"))
        env["SIM_SQUEUE_OUT"] = "1500 1600"
        want = "m3: job(s) of this model still queued or running: 1500: refused"
    elif case == "done":
        (root / "scores/m3/evaluation").mkdir(parents=True)
        (root / "scores/m3/evaluation/DONE.json").write_text("{}")
        want = "m3: evaluation complete: refused"
    elif case == "unknown":
        args, want = ["qwen3-8b", "gemma4-31b-it"], "gemma4-31b-it: not in QUEUE_ORDER"
    else:
        args, want = ["m3", "m3"], "m3: named twice: refused"
    r = _submit(code, env, "full", *args)
    assert r.returncode != 0 and want in r.stdout and "nothing submitted" in r.stdout, (case, r.stdout, r.stderr)
    assert not (tmp_path / "log.sbatch").exists()
    if case == "gc_refused":
        assert "refused: GC" in r.stdout


def test_d1_queued_job_of_another_model_still_blocks_chain_and_smoke_carries_the_exclusion(tmp_path):
    code, root, env = _sim(tmp_path)
    env.update(EXP1_USED_GPUH="0", SIM_SQUEUE_OUT="500")
    (root / "jobs.txt").write_text(_job_line(500, "smoke", "m9"))
    r = _submit(code, env, "chain")
    assert r.returncode != 0 and "still queued or running: 500" in r.stdout, (r.stdout, r.stderr)
    assert not (tmp_path / "log.sbatch").exists()
    env.pop("SIM_SQUEUE_OUT")
    (root / "jobs.txt").unlink()
    r = _submit(code, env, "smoke")
    assert r.returncode == 0, (r.stdout, r.stderr)
    sb = _read(tmp_path / "log.sbatch").splitlines()
    assert len(sb) == 2 and all(_EXCL in x for x in sb), sb
    (tmp_path / "log.sbatch").unlink()
    r = _submit(code, env, "chain")
    assert r.returncode == 0, (r.stdout, r.stderr)
    sb = _read(tmp_path / "log.sbatch").splitlines()
    assert len(sb) == 1 and _EXCL in sb[0] and "mode=full" not in _read(root / "jobs.txt"), sb



# D2: a main job from a later deviation tag must not resume a folder whose run_meta.json the smoke wrote at the
# params tag (the scorer's guard refuses, as jobs 7878976/7878977 did); `full` gives the model a fresh folder instead.

def _d2_meta(commit, gpu="NVIDIA L40S"):
    import platform
    from importlib import metadata

    def ver(p):
        try:
            return metadata.version(p)
        except metadata.PackageNotFoundError:
            return None
    return {"model": "qwen3-8b", "revision": ROSTER["qwen3-8b"].revision, "gpu": gpu,
            "params_sha256": hashlib.sha256(b"FIXTURE\n").hexdigest(),
            "commit": {"commit": commit, "clean": True, "tag": "t"},
            "env": {"python": platform.python_version(), "torch": ver("torch"), "transformers": ver("transformers"),
                    "attn": "sdpa"}}


def _d2_setup(tmp_path, wf_change=False):
    from wf.research.lsq import score as S
    code, root, env = _sim(tmp_path)
    env.update(SIM_MODELS="qwen3-8b qwen3.5-9b", EXP1_USED_GPUH="0")
    g = ["git", "-C", str(code), "-c", "user.name=t", "-c", "user.email=t@t"]
    a = subprocess.run(g + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    out = root / "scores/qwen3-8b"
    S.check_meta(out, _d2_meta(a))                     # the smoke's record, written by the real scorer function
    (out / "smoke").mkdir()
    (out / "smoke/smoke.json").write_text('{"pass": true, "prefix_cache": {"use": true}}\n')
    (out / "smoke/GC.json").write_text('{"GC_pass": true}\n')
    (code / "pace/D2_note.txt").write_text("orchestration change\n")
    if wf_change:
        (code / "wf").mkdir()
        (code / "wf/x.py").write_text("X = 1\n")
    subprocess.run(g + ["add", "-A"], check=True)
    subprocess.run(g + ["commit", "-qm", "deviation"], check=True)
    subprocess.run(g + ["tag", "research-EXP1-house-qfree-deviation-x"], check=True)
    b = subprocess.run(g + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    return S, code, root, env, out, a, b


def test_d2_full_starts_a_fresh_folder_instead_of_resuming_the_smoke_commit(tmp_path):
    S, code, root, env, out, a, b = _d2_setup(tmp_path)
    smoke_bytes = (out / "smoke/smoke.json").read_bytes()
    # the refusal of 22 Dec, reproduced with the real guard: the new commit may not append to the smoke's folder
    with pytest.raises(SystemExit, match="commit changed since the saved work"):
        S.check_meta(out, _d2_meta(b))
    r = _submit(code, env, "full", "qwen3-8b")
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "qwen3-8b: model folder seed" in r.stdout and "qwen3-8b: model folder seeded from qwen3-8b.superseded-" \
        in r.stdout, r.stdout
    assert len(_read(tmp_path / "log.sbatch").splitlines()) == 1
    # the smoke's folder is kept whole (run_meta at commit a), logged, nothing deleted
    old = [p for p in (root / "scores").iterdir() if p.name.startswith("qwen3-8b.superseded-")]
    assert len(old) == 1 and json.loads((old[0] / "run_meta.json").read_text())["commit"]["commit"] == a
    assert (old[0] / "smoke/smoke.json").read_bytes() == smoke_bytes
    log = [json.loads(x) for x in _read(root / "scores/set_aside.log").splitlines()]
    assert len(log) == 1 and log[0]["moved_to"] == old[0].name and "D2" in log[0]["reason"]
    # the fresh folder: the copied smoke records (same bytes) and their provenance, no run_meta
    assert sorted(p.name for p in out.iterdir()) == ["smoke"]
    assert (out / "smoke/smoke.json").read_bytes() == smoke_bytes
    seed = json.loads((out / "smoke/seeded_from.json").read_text())
    assert seed["source_commit"]["commit"] == a and seed["head_commit"] == b and seed["from"] == old[0].name
    assert seed["files_sha256"]["smoke.json"] == hashlib.sha256(smoke_bytes).hexdigest()
    # the guard is unchanged: the new commit starts the folder, and the old commit can no longer append to it
    S.check_meta(out, _d2_meta(b))
    S.check_meta(out, _d2_meta(b))
    with pytest.raises(SystemExit, match="commit changed since the saved work"):
        S.check_meta(out, _d2_meta(a))
    # a later `full` from the same commit (resubmission) resumes without another set-aside
    (tmp_path / "log.sbatch").unlink()
    (root / "jobs.txt").write_text("")
    r = _submit(code, env, "full", "qwen3-8b")
    assert r.returncode == 0 and "model folder same-commit" in r.stdout, (r.stdout, r.stderr)
    assert len([p for p in (root / "scores").iterdir() if ".superseded-" in p.name]) == 1


@pytest.mark.parametrize("case", ["practice_saved", "wf_changed", "gpu_differs", "smoke_failed"])
def test_d2_fresh_folder_refusals_move_and_submit_nothing(tmp_path, case):
    S, code, root, env, out, a, b = _d2_setup(tmp_path, wf_change=case == "wf_changed")
    want = {"practice_saved": "saved work beyond the smoke exists (practice)",
            "wf_changed": "scoring code changed since the smoke: ['wf/x.py']",
            "gpu_differs": "gpu differs from the smoke", "smoke_failed": "no passed smoke record"}[case]
    if case == "practice_saved":
        (out / "practice").mkdir()
    elif case == "gpu_differs":
        (out / "run_meta.json").write_text(json.dumps(_d2_meta(a, gpu="NVIDIA H100 80GB HBM3")))
    elif case == "smoke_failed":   # project() (faked) still says passed: the helper reads the record itself
        (out / "smoke/smoke.json").write_text('{"pass": false}\n')
    before = {str(p.relative_to(root)): p.read_bytes() if p.is_file() else None for p in (root / "scores").rglob("*")}
    r = _submit(code, env, "full", "qwen3.5-9b", "qwen3-8b")
    assert r.returncode != 0 and want in r.stdout and "nothing submitted" in r.stdout, (case, r.stdout, r.stderr)
    assert not (tmp_path / "log.sbatch").exists()
    assert {str(p.relative_to(root)): p.read_bytes() if p.is_file() else None
            for p in (root / "scores").rglob("*")} == before
    with pytest.raises(SystemExit, match="changed since the saved work"):   # the folder still refuses commit b
        S.check_meta(out, _d2_meta(b))


# ---------------------------------------------------------------------------- deviation D4 (model-list input only)


def _d4_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("exp1_analysis_subset", HERE.parent / "pace" / "EXP1_analysis_subset.py")
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = mod      # dataclasses resolve the module of SubsetParams through sys.modules
    spec.loader.exec_module(mod)
    return mod


def _canon(x):
    return json.dumps(json.loads(json.dumps(x)), sort_keys=True)


def test_d4_subset_runs_frozen_analysis_with_identical_per_model_output(monkeypatch, tmp_path):
    monkeypatch.setenv("WF_LSQ_TEST", "1")
    D4 = _d4_module()
    pfile = _write_fixture(tmp_path, "four")
    p4 = PR.load(pfile)
    root = tmp_path / "run"
    _run(M.MockBackend(), root / "qwen3-8b", p4, ("smoke", "practice", "evaluation"))
    PR.mark_refused(root, "llama3.1-8b", "GC", {"stage": "smoke"}, p4)
    lsr = tmp_path / "LS"
    (lsr / "evaluation").mkdir(parents=True)
    args = lambda out: ["--root", str(root), "--params", str(pfile), "--ls-root", str(lsr), "--out", str(out)]  # noqa: E731
    # the frozen entry point refuses while gemma4-31b-it and qwen3.5-9b are incomplete
    with pytest.raises(SystemExit, match="incomplete and not marked"):
        A.main(args(tmp_path / "frozen_out"))
    # refusals of the model list: not in MODELS, named twice, a named model incomplete; nothing written
    for bad, msg in (("qwen3-8b,mistral-7b-v0.3", "not in MODELS"), ("qwen3-8b,qwen3-8b", "each once"),
                     ("qwen3-8b,qwen3.5-9b", "incomplete and not marked")):
        with pytest.raises(SystemExit, match=msg):
            D4.main(["--models", bad, "--record", str(tmp_path / "r_bad.json")] + args(tmp_path / "bad_out"))
        assert not (tmp_path / "bad_out" / "metrics.json").exists() and not (tmp_path / "r_bad.json").exists()
        assert PR.load(pfile).model_tags == PR.FOUR          # the frozen loader is restored after a refusal
    out, rec = tmp_path / "out", tmp_path / "rec.json"
    assert D4.main(["--models", "qwen3-8b,llama3.1-8b", "--record", str(rec)] + args(out)) == 0
    assert {f.name for f in out.iterdir()} == {"metrics.json", "report.md", "SHA256SUMS"}
    m = json.loads((out / "metrics.json").read_text())
    assert set(m["status"]) == {"qwen3-8b", "llama3.1-8b"} and m["params_sha256"] == p4.sha256
    assert m["params"]["not_in_this_run"] == ["gemma4-31b-it", "qwen3.5-9b"] and m["params"]["models"] == "four"
    assert {d["category"] for d in m["models"]["llama3.1-8b"]["decisions"].values()} == {"F"}
    r = json.loads(rec.read_text())
    assert r["analysed"] == ["qwen3-8b", "llama3.1-8b"] and "wf.research.lsq.analysis" in r["module_sha256"]
    assert r["outputs_sha256"]["metrics.json"] == hashlib.sha256((out / "metrics.json").read_bytes()).hexdigest()
    assert PR.load(pfile).model_tags == PR.FOUR
    # identical per-model output to the frozen analysis of the full set with the other models marked
    full = tmp_path / "full"
    shutil.copytree(root, full)
    for x in ("gemma4-31b-it", "qwen3.5-9b"):
        PR.mark_not_run(full, x, "budget", p4)
    mf = A.analyse(full, p4, lsr)
    for x in ("qwen3-8b", "llama3.1-8b"):
        assert _canon(m["models"][x]) == _canon(mf["models"][x])
    # a later single-model run (the addendum form) gives the same per-model output again
    out2 = tmp_path / "out_addendum"
    assert D4.main(["--models", "qwen3-8b", "--record", str(tmp_path / "rec2.json")] + args(out2)) == 0
    assert _canon(json.loads((out2 / "metrics.json").read_text())["models"]["qwen3-8b"]) == _canon(m["models"]["qwen3-8b"])
    # runs once; a run record is never overwritten
    with pytest.raises(SystemExit, match="runs once"):
        D4.main(["--models", "qwen3-8b", "--record", str(tmp_path / "rec3.json")] + args(out))
    with pytest.raises(SystemExit, match="exists"):
        D4.main(["--models", "qwen3-8b", "--record", str(rec)] + args(tmp_path / "out3"))

# D3: Gemma-4-31B's generation passes compute the output head at the last position only (logits_to_keep=1); the
# full-position head of a 262k vocabulary on 50 copies did not fit on the 80 GB card (smoke 7872669). Every other model
# must be called exactly as before.

class _Recorder:
    """Wraps a model and records the keyword names of every forward call and the shape of the logits returned."""

    def __init__(self, inner):
        self.inner, self.calls = inner, []

    def parameters(self):
        return self.inner.parameters()

    def __call__(self, **kw):
        out = self.inner(**kw)
        self.calls.append((tuple(sorted(kw)), kw.get("logits_to_keep"), tuple(out.logits.shape)))
        return out


def test_d3_last_logits_only_is_gemma_only_and_leaves_other_calls_unchanged():
    pytest.importorskip("torch")
    from wf.research.lsq import gen as G
    assert G.LAST_LOGITS_ONLY == frozenset({"gemma4-31b-it"})
    m, prompt = _tiny(), [5, 6, 7, 8, 9]
    off, on = _Recorder(m), _Recorder(m)
    # the pre-D3 keyword sets, exactly: cached steps and full passes
    G.generate(off, prompt, n=3, sample=True, stop=[], max_new=4, generator=G.make_generator(1))
    G.generate(off, prompt, n=1, sample=False, stop=[], max_new=2, use_cache=False)
    assert {c[0] for c in off.calls} == {("input_ids", "past_key_values", "use_cache"), ("input_ids", "use_cache")}
    assert all(c[1] is None for c in off.calls)
    assert off.calls[0][2] == (3, len(prompt), 64)                     # full-position head, as before
    # with the flag: the same draws and greedy tokens, one head position per call
    a = G.generate(m, prompt, n=8, sample=True, stop=[], generator=G.make_generator(G.seed_of("d3")))
    b = G.generate(on, prompt, n=8, sample=True, stop=[], generator=G.make_generator(G.seed_of("d3")),
                   last_logits_only=True)
    assert a == b
    for cache in (True, False):
        assert G.generate(m, prompt, n=1, sample=False, stop=[], use_cache=cache) == \
            G.generate(on, prompt, n=1, sample=False, stop=[], use_cache=cache, last_logits_only=True)
    assert on.calls and all(c[1] == 1 and c[2][1] == 1 for c in on.calls)
    d0 = G.one_token_draws(m, prompt, 120, 50, G.make_generator(7))
    on.calls.clear()
    d1 = G.one_token_draws(on, prompt, 120, 50, G.make_generator(7), last_logits_only=True)
    assert d0 == d1 and [c[2] for c in on.calls] == [(50, 1, 64), (50, 1, 64), (20, 1, 64)]


def test_d3_backend_sets_the_flag_by_model_and_passes_it_to_every_generation_call(monkeypatch):
    pytest.importorskip("torch")
    from wf.research.lsq import score as S
    prompt = [5, 6, 7, 8, 9]
    monkeypatch.setattr(S.E, "encode_prompt", lambda tok, spec, msgs: list(prompt))
    for tag in ROSTER:
        rec = _Recorder(_tiny())
        be = S.TorchBackend(None, rec, ROSTER[tag])
        be._eot = 63
        monkeypatch.setattr(S.E, "stop_ids", lambda tok, eot: [eot])
        flag = tag == "gemma4-31b-it"
        assert be.last_logits_only is flag, tag
        be.gc([], 11)                                                     # GC draws + the scorer's distribution
        be.greedy_ids([], use_cache=True)
        be.greedy_ids([], use_cache=False)
        be._gen(prompt, n=2, sample=True, stop=[63], seed=3)
        be.gen_cache = False
        be._gen(prompt, n=2, sample=True, stop=[63], seed=3)
        gen_calls = [c for c in rec.calls if c[2][0] != 1 or c[0] != ("input_ids", "use_cache") or c[1] is not None]
        scorer = [c for c in rec.calls if c[0] == ("input_ids", "use_cache") and c[2][1] == len(prompt)
                  and c[2][0] == 1 and c[1] is None]
        assert scorer, tag                                                # next_token_probs: full head, both models
        if flag:
            assert all(c[1] == 1 for c in gen_calls) and len(gen_calls) >= 20 + 4, (tag, rec.calls)
        else:
            assert all("logits_to_keep" not in c[0] for c in rec.calls), (tag, rec.calls)


def test_d3_smoke_skips_a_model_with_a_status_marker(tmp_path):
    code, root, env = _sim(tmp_path)
    env.update(EXP1_USED_GPUH="0")
    (root / "scores/status").mkdir(parents=True)
    (root / "scores/status/m2.json").write_text('{"status": "not assessable (refused: GC)"}\n')
    r = _submit(code, env, "smoke")
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "m2: status marker exists" in r.stdout and "skipped" in r.stdout, r.stdout
    jobs = _read(root / "jobs.txt").splitlines()
    assert len(jobs) == 1 and "stage=smoke model=m1" in jobs[0] and _EXCL in jobs[0], jobs
