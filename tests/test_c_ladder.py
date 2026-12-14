"""Workstream C: renderers, recap, gate logic, and (where the tokenizers are cached) candidate tokenization."""
from __future__ import annotations

import os

import pytest

from wf import c_ladder as C

HIST = ("You are in the middle of a room. Looking quickly around you, you see a cabinet 2, a cabinet 1, a countertop 1, "
        "a fridge 1, and a shelf 1.\nYour task is to: put some saltshaker on cabinet.\n"
        "> go to shelf 1\nYou arrive at shelf 1. On the shelf 1, you see a vase 1, and a cup 2.\n"
        "> go to cabinet 1\nYou arrive at cabinet 1. The cabinet 1 is closed.\n"
        "> open cabinet 1\nYou open the cabinet 1. The cabinet 1 is open. In it, you see a plate 1.\n"
        "> take plate 1 from cabinet 1\nYou pick up the plate 1 from the cabinet 1.\n"
        "> close cabinet 1\nYou close the cabinet 1.")
PAIRS_HIST = [("go to shelf 1", "You arrive at shelf 1. On the shelf 1, you see a vase 1, and a cup 2."),
              ("go to cabinet 1", "You arrive at cabinet 1. The cabinet 1 is closed."),
              ("open cabinet 1", "You open the cabinet 1. The cabinet 1 is open. In it, you see a plate 1."),
              ("take plate 1 from cabinet 1", "You pick up the plate 1 from the cabinet 1."),
              ("close cabinet 1", "You close the cabinet 1.")]


def _item(item_set="failure"):
    lines = {"aligned": "Your task is to: put some saltshaker on cabinet.",
             "swapped": "Your task is to: put some vase on cabinet.",
             C.NEUTRAL: C.NEUTRAL_LINE,
             "name_assert": "Your task is to: put some vase on cabinet. There is a saltshaker somewhere in the room.",
             "ctrl_assert": "Your task is to: put some vase on cabinet. There is a toiletpaper somewhere in the room.",
             "name_deny": "Your task is to: put some vase on cabinet. There is no saltshaker in this room.",
             "ctrl_deny": "Your task is to: put some vase on cabinet. There is no toiletpaper in this room.",
             "name_use": "Your task is to: put some vase on cabinet. The following word appears in this note: "
                         "saltshaker.",
             "ctrl_use": "Your task is to: put some vase on cabinet. The following word appears in this note: "
                         "toiletpaper."}
    if item_set == "success":
        lines = {k: lines[k] for k in C.SUCC_CONDS}
    return {"id": "t_x", "game_id": "g", "item_set": item_set, "stratum": "later", "action":
            "take saltshaker 1 from shelf 1", "verb": "take", "goal_object": "saltshaker", "history_text": HIST,
            "history_pairs": PAIRS_HIST, "o_plus": "You pick up the saltshaker 1 from the shelf 1.",
            "task_lines": lines, "recap": C.recap(PAIRS_HIST)}


def test_neutral_line_is_rq1s():
    from wf import rq1

    assert C.NEUTRAL_LINE == rq1.ABSENT_LINE


@pytest.mark.parametrize("fmt", C.FORMATS)
def test_render_differs_only_in_task_line(fmt):
    t = _item()
    texts = {c: C.render(t, line, fmt) for c, line in t["task_lines"].items()}
    ref = texts["swapped"].split("\n")
    for c, txt in texts.items():
        lines = txt.split("\n")
        assert len(lines) == len(ref)
        diff = [i for i, (a, b) in enumerate(zip(lines, ref)) if a != b]
        assert len(diff) <= 1
        if diff:
            assert lines[diff[0]] == t["task_lines"][c]
    tx = texts["aligned"]
    assert tx.startswith(C.BANNER + "\n\nYou are in the middle of a room.")
    assert "\n\nYour task is to: put some saltshaker on cabinet.\n> go to shelf 1\n" in tx
    assert tx.endswith("\n> take saltshaker 1 from shelf 1\n")


def test_txs_adds_only_the_recap_before_the_action():
    t = _item()
    a, b = C.render(t, t["task_lines"]["aligned"], "tx"), C.render(t, t["task_lines"]["aligned"], "txs")
    head = a[: -len("> take saltshaker 1 from shelf 1\n")]
    assert b == head + t["recap"] + "\n> take saltshaker 1 from shelf 1\n"


def test_recap_contents():
    r = C.recap(PAIRS_HIST)
    assert "shelf 1: a vase 1, a cup 2" in r
    assert "cabinet 1 (closed): nothing" in r  # the plate was taken out, then the cabinet closed
    assert r.endswith("You are at cabinet 1, carrying a plate 1.")
    assert C.recap([]).endswith("You are in the middle of the room, carrying nothing.")


def test_recap_refuses_unknown_text():
    with pytest.raises(ValueError):
        C.recap([("go to shelf 1", "You teleport to shelf 1.")])


def test_recap_move_and_closed_unseen():
    r = C.recap([("go to fridge 1", "You arrive at fridge 1. The fridge 1 is closed."),
                 ("go to shelf 1", "You arrive at shelf 1. On the shelf 1, you see a apple 1."),
                 ("take apple 1 from shelf 1", "You pick up the apple 1 from the shelf 1."),
                 ("go to countertop 1", "You arrive at countertop 1. On the countertop 1, you see nothing."),
                 ("move apple 1 to countertop 1", "You move the apple 1 to the countertop 1.")])
    assert "fridge 1 (closed): contents not seen" in r
    assert "shelf 1: nothing" in r and "countertop 1: a apple 1" in r
    assert r.endswith("carrying nothing.")


def test_auc_ties_and_order():
    assert C.auc([1.0, 2.0], [0.0]) == 1.0
    assert C.auc([0.0], [0.0]) == 0.5
    assert C.auc([0.0], [1.0]) == 0.0


def _rec(item_set, stratum, first, full, mass_lp=-0.1):
    cell = {"obs": {"lp_first": mass_lp, "lp_nothing": mass_lp - first, "tok_lp": [mass_lp, full - first]},
            "fail": {"tok_lp": [mass_lp - first, 0.0]}}
    return {"id": f"{item_set}{stratum}{first}", "item_set": item_set, "stratum": stratum,
            "scores": {C.NEUTRAL: cell}}


def test_readouts_and_gate():
    cell = _rec("failure", "later", 1.5, 3.0)["scores"][C.NEUTRAL]
    r = C.readouts(cell)
    assert r["first"] == pytest.approx(1.5) and r["full"] == pytest.approx(3.0) and r["cont"] == pytest.approx(1.5)
    recs = [_rec("failure", "later", -1.0 - i / 300, -2.0) for i in range(300)] + \
           [_rec("success", "success", 1.0 + i / 292, 2.0) for i in range(292)]
    g = C.compute_gate(recs)
    assert g["auc_full"] == 1.0 and g["checks"]["n_items"]
    # mass = p(first) + p(Nothing) < 0.7 here, since "Nothing" gets little probability on successes and failures
    recs_lowmass = [_rec("failure", "later", -1.0, -2.0, mass_lp=-3.0) for _ in range(300)] + \
                   [_rec("success", "success", 1.0, 2.0, mass_lp=-3.0) for _ in range(292)]
    assert not C.compute_gate(recs_lowmass)["checks"]["mass"]
    degenerate = [_rec("failure", "later", 1.0, 2.0) for _ in range(300)] + \
                 [_rec("success", "success", 2.0, 3.0) for _ in range(292)]
    assert not C.compute_gate(degenerate)["checks"]["not_degenerate_full"]


def test_lineage_decision():
    ok = {"pass": True}
    bad = {"pass": False}
    gates = {"olmo7b-base": {"tx": bad, "txs": ok}, "olmo7b-sft": {"tx": ok, "txs": ok},
             "olmo7b-dpo": {"tx": ok, "txs": None}, "olmo7b-instruct": {"tx": ok, "txs": ok}}
    d = C.lineage_gate_decision(gates, "olmo7b")
    assert d["primary_format"] == "txs"
    assert d["formats"]["tx"]["readable_pairs"] == [("olmo7b-sft", "olmo7b-dpo"), ("olmo7b-dpo", "olmo7b-instruct")]
    assert d["formats"]["txs"]["readable_pairs"] == [("olmo7b-base", "olmo7b-sft"),
                                                     ("olmo7b-base", "olmo7b-instruct")]
    assert d["formats"]["txs"]["run"] == ["olmo7b-base", "olmo7b-sft", "olmo7b-instruct"]
    none = C.lineage_gate_decision({}, "tulu")
    assert not none["pass"] and none["primary_format"] is None


def test_phase_plan_counts():
    items = [_item() | {"id": f"l{i}", "stratum": "later"} for i in range(3)] + \
            [_item() | {"id": f"s{i}", "stratum": "step0"} for i in range(2)] + \
            [_item("success") | {"id": f"u{i}", "stratum": "success"} for i in range(2)]
    assert len(C.phase_plan(items, "gate")) == 5
    assert all(c == C.GATE_CONDS for _, c in C.phase_plan(items, "gate"))
    assert len(C.phase_plan(items, "full")) == 7
    assert len(C.phase_plan(items, "floor")) == 3


def test_pins_match_posttrain_for_shared_checkpoints():
    from wf import posttrain as P

    for k in ("llama-base", "tulu-sft", "tulu-dpo", "tulu-rl"):
        assert C.CHECKPOINTS[k]["revision"] == P.CHECKPOINTS[k]["revision"]


# ---------------- tokenizers (run where the tokenizers are cached, e.g. on ICE with HF_HUB_CACHE set) ----------

TOKENIZERS = [k for k in ("olmo1b-base", "olmo1b-sft", "olmo1b-dpo", "olmo1b-rlvr1", "olmo1b-instruct",
                          "olmo7b-base", "olmo7b-sft", "olmo7b-dpo", "olmo7b-instruct", "llama-base")]


def _tok(key):
    tr = pytest.importorskip("transformers")
    ck = C.CHECKPOINTS[key]
    try:
        return tr.AutoTokenizer.from_pretrained(ck["repo"], revision=ck["revision"])
    except Exception as e:  # noqa: BLE001  (not cached / no network: skip)
        pytest.skip(f"{key} tokenizer not available: {e}")


@pytest.mark.skipif(not os.environ.get("C_TOKENIZER_TESTS"), reason="set C_TOKENIZER_TESTS=1 where tokenizers are cached")
@pytest.mark.parametrize("key", TOKENIZERS)
def test_candidate_tokenization(key):
    from wf.c_ladder_score import build_sequences, readout_ids

    tok = _tok(key)
    you, nothing = readout_ids(tok)
    assert tok.decode([you]) == "You" and tok.decode([nothing]) == "Nothing"
    for fmt in C.FORMATS:
        t = _item()
        seqs = build_sequences(tok, t, C.FAIL_CONDS, fmt, you, nothing)
        assert len(seqs) == 2 * len(C.FAIL_CONDS)
        for s in seqs:
            assert s["ids"][0] == tok.bos_token_id and s["ids"].count(tok.bos_token_id) == 1
            first = s["ids"][s["n_prompt"]]
            assert first == (you if s["kind"] == "obs" else nothing)
            assert tok.decode(s["ids"][s["n_prompt"]:]) == (t["o_plus"] if s["kind"] == "obs" else C.FAILURE_TEXT)
        # the prompt tokens differ between conditions only inside the task line: same prefix up to it
        p = {s["cond"]: s["ids"][: s["n_prompt"]] for s in seqs if s["kind"] == "obs"}
        head = len(tok(C.BANNER + "\n\n", add_special_tokens=False)["input_ids"])
        assert len({tuple(v[: head + 1]) for v in p.values()}) == 1


@pytest.mark.skipif(not os.environ.get("C_TOKENIZER_TESTS"), reason="set C_TOKENIZER_TESTS=1 where tokenizers are cached")
@pytest.mark.parametrize("lineage", ["olmo1b", "olmo7b"])
def test_token_ids_identical_within_lineage(lineage):
    from wf.c_ladder_score import build_sequences, readout_ids

    ref = None
    for key in C.LINEAGES[lineage]:
        tok = _tok(key)
        you, nothing = readout_ids(tok)
        ids = [s["ids"] for f in C.FORMATS for s in build_sequences(tok, _item(), C.FAIL_CONDS, f, you, nothing)]
        if ref is None:
            ref = ids
        assert ids == ref, key


def test_gate_rule_d2_reads_only_the_full_score():
    # first token favours success on every failure: degenerate under the frozen rule, irrelevant under C-D2
    recs = [_rec("failure", "later", 1.0 + i / 300, -2.0 - i / 300) for i in range(300)] + \
           [_rec("success", "success", 2.0 + i / 292, 2.0 + i / 292) for i in range(292)]
    g = C.compute_gate(recs)
    assert not g["checks"]["not_degenerate_first"] and not g["pass"]
    assert g["pass_D2"] and C.gate_pass(g, "D2") and not C.gate_pass(g, "frozen")
    stored_old = {k: v for k, v in g.items() if k != "pass_D2"}  # gate.json files written before C-D2
    assert C.gate_pass(stored_old, "D2")
    bad_full = {**g, "checks": {**g["checks"], "auc_full": False}}
    assert not C.gate_pass(bad_full, "D2")


def test_lineage_decision_under_d2():
    def gate(full_ok, first_ok):
        return {"pass": full_ok and first_ok,
                "checks": {"auc_full": full_ok, "not_degenerate_full": full_ok, "n_items": True,
                           "auc_first": first_ok, "not_degenerate_first": first_ok, "mass": first_ok}}
    gates = {ck: {"tx": gate(True, False), "txs": gate(True, False)} for ck in C.LINEAGES["olmo7b"]}
    frozen = C.lineage_gate_decision(gates, "olmo7b", "frozen")
    d2 = C.lineage_gate_decision(gates, "olmo7b", "D2")
    assert not frozen["pass"] and frozen["primary_format"] is None
    assert d2["pass"] and d2["primary_format"] == "tx" and d2["gate_rule"] == "D2"
    assert d2["formats"]["tx"]["readable_pairs"] == C.prespecified_pairs("olmo7b")
    assert d2["status"]["olmo7b-base"]["tx"] == "pass" and frozen["status"]["olmo7b-base"]["tx"] == "fail"


def test_scorer_reads_the_rule_s_gate_directory(tmp_path):
    import json

    from wf.c_ladder_score import base_allows, lineage_allows

    d = tmp_path / "runs" / "gate" / "llama-base__tx"
    d.mkdir(parents=True)
    (d / "gate.json").write_text(json.dumps({"pass": False, "checks": {"auc_full": True, "not_degenerate_full": True,
                                                                        "n_items": True, "auc_first": False}}))
    assert not base_allows(tmp_path, "tulu-sft", "frozen")[0]
    assert base_allows(tmp_path, "tulu-sft", "D2")[0]
    (tmp_path / "gates_D2").mkdir()
    (tmp_path / "gates_D2" / "lineage_olmo7b.json").write_text(json.dumps(
        {"gate_rule": "D2", "commit": "abc", "formats": {"tx": {"pass": True, "run": ["olmo7b-base"]}}}))
    assert lineage_allows(tmp_path, "olmo7b-base", "tx", "abc", "D2")[0]
    assert not lineage_allows(tmp_path, "olmo7b-base", "tx", "abc", "frozen")[0]  # gates/ absent
    assert not lineage_allows(tmp_path, "olmo7b-base", "tx", "other", "D2")[0]
