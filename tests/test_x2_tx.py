"""X2-D1 (raw-transcript arm): TextWorld render and sequence checks with a toy tokenizer, item selection, analysis."""
import json
import re

import pytest


class ToyTok:
    """Splits into ' word' / 'word' / newline tokens; joint tokenization equals separate tokenization at a newline."""
    bos_token_id = 0
    all_special_ids = [0]

    def __init__(self):
        self.v = {}

    def __call__(self, text, add_special_tokens=False):
        toks = re.findall(r" ?[^\s]+|\n", text)
        return {"input_ids": [self.v.setdefault(t, len(self.v) + 1) for t in toks]}


def _tw_item(kind="mfail", o_minus="You can't see any such thing."):
    h = ("-= Office =-\nYou are in the office. You see a basket and a desk.\nOn the desk, you see a pen.\nYou can go east.\n"
         "Your task is to: put the apple on the desk.\n> go east\n-= Hall =-\nYou are in the hall. You see a box.\n"
         "The box contains an apple.\nYou can go west.\n> go west\n-= Office =-\nYou are in the office.")
    return {"id": f"x_{kind}", "game_id": "tw/test/1", "item_set": kind, "pair_id": "x_failure", "action": "take apple from box",
            "goal_object": "apple", "history_text": h, "task_line": "Your task is to: put the apple on the desk.",
            "swapped_task_line": "Your task is to: put the pen on the desk.",
            "candidates": {"o_plus": "You take the apple from the box.", "o_minus": o_minus}}


def test_tw_render_and_checks():
    from wf.research.x2 import score_tx as S

    c = S.tw_c_item(_tw_item())
    txt = S.tw_render(c, c["task_lines"]["aligned"])
    assert txt.startswith(S.TW_BANNER + "\n\n-= Office =-") and txt.endswith("> take apple from box\n")
    assert "Your task is to: put the apple on the desk.\n> go east" in txt
    tok = ToyTok()
    you, nothing = S.readout_ids_in_context(tok)
    seqs, standalone = S.build_sequences(tok, c, "textworld", you, nothing)
    assert len(seqs) == 6 and {s["cond"] for s in seqs} == {"aligned", "swapped", "neutral"} and standalone
    assert c["task_lines"]["neutral"] == "Your task is to: explore the house."


def test_tw_checks_refuse_unshared_first_token():
    from wf.research.x2 import score_tx as S

    tok = ToyTok()
    with pytest.raises(SystemExit):
        S.build_sequences(tok, S.tw_c_item(_tw_item(o_minus="Nothing happens.")), "textworld",
                          *S.readout_ids_in_context(tok))


class SPTok(ToyTok):
    """SentencePiece-like: a word at the very start of a call gets a word-start marker (as Mistral's '▁You')."""

    def __call__(self, text, add_special_tokens=False):
        toks = re.findall(r" ?[^\s]+|\n", text)
        if toks and not toks[0].startswith(" ") and toks[0] != "\n":
            toks[0] = " " + toks[0]
        return {"input_ids": [self.v.setdefault(t, len(self.v) + 1) for t in toks]}


def test_in_context_continuations_for_sentencepiece_like_tokenizer():
    from wf.research.x2 import score_tx as S

    tok = SPTok()
    c = S.tw_c_item(_tw_item())
    you, nothing = S.readout_ids_in_context(tok)
    assert you == tok("> go\nYou")["input_ids"][-1] != tok("You")["input_ids"][0]  # in context: no marker
    seqs, standalone = S.build_sequences(tok, c, "textworld", you, nothing)
    assert not standalone  # C's standalone tokenization would differ here
    obs = next(x for x in seqs if x["cond"] == "aligned" and x["kind"] == "obs")
    assert obs["ids"][obs["n_prompt"]] == you


def test_select_alfworld_one_object_stratum():
    from wf.research.x2.score_tx import select

    rows = []
    for i, (kind, pf) in enumerate((("pick", True), ("clean", True), ("two", True), ("light", False))):
        for s in ("failure", "twin", "mfail"):
            rows.append({"id": f"{s}{i}", "pair_id": f"failure{i}", "item_set": s, "task_kind": kind, "put_form": pf})
    got = select(rows, "alfworld")
    assert sorted({t["pair_id"] for t in got}) == ["failure0", "failure1"] and len(got) == 6
    assert len(select(rows, "textworld")) == 12


def test_analysis_tx_on_synthetic_scores():
    import random

    from wf.research.x2 import analysis_tx as A

    rng = random.Random(3)
    items, rows = [], []
    for i in range(60):
        pid = f"p{i}"
        for kind, sfx in (("failure", ""), ("twin", "s"), ("mfail", "m")):
            t = {"id": pid + sfx, "pair_id": pid, "game_id": f"g{i // 2}", "item_set": kind, "goal_mentions": 0,
                 "history_text": "h", "action": "take a from b", "failure_reason": "away_from_receptacle"}
            items.append(t)
            lvl = 2.0 if kind == "twin" else -2.0
            sc = {}
            for cond, sh in (("aligned", 0.8), ("swapped", 0.0), ("neutral", 0.0)):
                v = lvl + sh + rng.gauss(0, 1)
                sc[cond] = {"obs": {"lp_first": -0.1, "lp_nothing": -5.0, "tok_lp": [-0.1, v / 2, -0.2]},
                            "fail": {"lp_first": -0.1, "lp_nothing": -5.0, "tok_lp": [-0.1, -v / 2, -0.2]}}
            rows.append({"id": t["id"], "game_id": t["game_id"], "item_set": kind, "scores": sc})
    res = A.per_env(items, {"m": rows}, "textworld", b=50)
    cell = res["models"]["m"]["cells"][A.CMP]
    assert list(cell) == ["full"] and cell["full"]["dz_fail"]["est"] > 0
    assert res["models"]["m"]["completeness"]["complete"]


def test_pairing_textworld_full_with_alfworld_continuation():
    from wf.research.x2 import analysis_tx as A

    cell = lambda v: {"dz_fail": {"est": v, "ci95": [v - 1, v + 1]}, "nats_fail": {"est": v}, "dAUC": {"est": 0.0, "ci95": [0, 0]}}
    per = {"textworld": {"models": {"m": {"cells": {A.CMP: {"full": cell(1.0)}}}}},
           "alfworld": {"models": {"m": {"cells": {A.CMP: {"full": cell(2.0), "cont": cell(3.0)}}}}}}
    out = A.pairing(per)
    assert out["primary"]["m"]["alfworld"]["readout"] == "cont" and out["primary"]["m"]["alfworld"]["dz_fail"] == 3.0
    assert out["secondary"]["m"]["alfworld"]["readout"] == "full" and out["primary"]["m"]["textworld"]["readout"] == "full"
