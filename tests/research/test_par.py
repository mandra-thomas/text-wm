"""PAR (Paper A robustness) CPU tests: frozen items, cells, rendering with a stand-in tokenizer, competence gates,
planted-effect statistics, the analysis readings end to end, the parser audit and the costing."""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from wf.research.ls.models import QWEN_OFF, ROSTER
from wf.research.par import analysis as A
from wf.research.par import audit as AU
from wf.research.par import cells as Cc
from wf.research.par import cost as CO
from wf.research.par import gate as G
from wf.research.par import items as I
from wf.research.par import paths as P
from wf.research.par import render as R
from wf.research.par import stats as S
from wf.research.par.io import write_atomic
from wf.research.par.plans import N_EVAL, PLANS


# ----------------------------------------------------------------------------- items

def test_items_frozen_and_disjoint():
    fz = I.check()
    pr, ev = I.load("practice"), I.load("evaluation")
    assert len(pr) == fz["files"]["practice"]["n"] == 162 and len(ev) == 300
    assert {t["game_id"] for t in pr}.isdisjoint({t["game_id"] for t in ev})
    assert sum(t["kind"] == "failure" for t in pr) == 100 and sum(t["kind"] == "success" for t in pr) == 62
    assert all(t["kind"] == "failure" for t in ev)
    assert [t["order"] for t in ev] == list(range(300))
    assert all(t["swapped_task_line"] and t["swapped_task_line"] != t["task_line"] for t in ev)
    assert max(N_EVAL.values()) <= len(ev)


def test_select_is_deterministic():
    pr, ev = I.load("practice"), I.load("evaluation")
    fake_p = [dict(t, kind=None) for t in ev] + [t for t in pr if t["kind"] == "failure"]
    fake_s = [t for t in pr if t["kind"] == "success"]
    a, b = I.select(fake_p, fake_s), I.select(fake_p, fake_s)
    assert [t["id"] for t in a["evaluation"]] == [t["id"] for t in b["evaluation"]]


# ----------------------------------------------------------------------------- cells

def _task_lines(text: str) -> list[str]:
    return re.findall(r"^Your task is to:.*$", text, flags=re.MULTILINE)


@pytest.mark.parametrize("cell", ["ref", "pos_system", "pos_head", "pos_preaction"])
def test_positions_keep_every_other_line(cell):
    c = Cc.CELLS[cell]
    for it in I.load("evaluation")[:120] + I.load("practice")[:40]:
        for ro in Cc.READOUTS:
            base = Cc.base_messages(it, "aligned", ro)
            moved = Cc.messages(it, "aligned", ro, c)
            assert len(moved) == len(base) == 8
            for b, m in zip(base[1:], moved[1:]):
                strip = lambda s: sorted(x for x in s.replace("History:", "").split("\n") if x and not x.startswith("Your task is to:"))
                assert strip(b["content"]) == strip(m["content"])
                if m["role"] == "user":
                    n = len(_task_lines(m["content"]))
                    is_query = m is moved[-1]
                    assert n == (0 if cell == "pos_system" and is_query else 1)
                    if cell == "pos_system" and not is_query:        # review finding 4: examples unchanged
                        assert m == b
                    if cell == "pos_head":
                        assert m["content"].startswith("Your task is to:")
                    if cell == "pos_preaction":
                        assert re.search(r"\nYour task is to:[^\n]*\n\nAction: ", m["content"])
            if cell == "pos_system":
                assert moved[0]["content"].endswith(Cc.SYSTEM_LABEL + it["task_line"])


@pytest.mark.parametrize("cell", list(Cc.CELLS))
def test_only_the_task_line_differs_between_lines(cell):
    c = Cc.CELLS[cell]
    for it in I.load("evaluation")[:60]:
        for ro in Cc.READOUTS:
            ms = {ln: Cc.messages(it, ln, ro, c) for ln in Cc.LINES}
            a = json.dumps(ms["aligned"])
            assert it["task_line"] in a
            for ln, line in (("swapped", it["swapped_task_line"]), ("neutral", "Your task is to: explore the room.")):
                b = json.dumps(ms[ln])
                assert line in b and a.replace(json.dumps(it["task_line"])[1:-1], json.dumps(line)[1:-1]) == b


def test_unit_hash_changes_with_cell_and_partition():
    it = I.load("evaluation")[0]
    hs = {Cc.unit_hash(it, Cc.CELLS[c], p) for c in Cc.CELLS for p in ("practice", "evaluation")}
    assert len(hs) == 2 * len(Cc.CELLS)


def test_practice_units_are_neutral_only():
    it = I.load("practice")[0]
    assert {ln for ln, _, _ in Cc.unit_prompts(it, Cc.CELLS["ref"], "practice")} == {"neutral"}
    assert {ln for ln, _, _ in Cc.unit_prompts(it, Cc.CELLS["ref"], "evaluation")} == set(Cc.LINES)


# ----------------------------------------------------------------------------- rendering (stand-in tokenizer)

class FakeTok:
    """Qwen-like ChatML template and a deterministic word tokenizer (a leading space joins its word)."""
    PAT = re.compile(r"<\|[^|]+\|>|</?think>|\n+| ?[^\s<]+| +|<")
    eos_token_id = 0
    pad_token_id = 0

    def __init__(self):
        self.vocab: dict[str, int] = {"<eos>": 0}
        self.all_special_ids: list[int] = []

    def _id(self, s):
        return self.vocab.setdefault(s, len(self.vocab))

    def __call__(self, text, add_special_tokens=False):
        ids = [self._id(x) for x in self.PAT.findall(text)]
        return {"input_ids": ([self._id("<bos>")] if add_special_tokens else []) + ids}

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, enable_thinking=True, **_):
        t = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            t += "<|im_start|>assistant\n" + ("" if enable_thinking else "<think>\n\n</think>\n\n")
        return self(t)["input_ids"] if tokenize else t

    def decode(self, ids, skip_special_tokens=False):
        inv = {v: k for k, v in self.vocab.items()}
        return "".join(inv[i] for i in ids)

    def convert_tokens_to_ids(self, s):
        return self._id(s)


def _msgs(cell="ref", ro="yn"):
    return Cc.messages(I.load("evaluation")[3], "aligned", ro, Cc.CELLS[cell])


def test_render_think_variants():
    tok, spec = FakeTok(), ROSTER["qwen3-8b"]
    ids, text = R.prompt(tok, spec, Cc.CELLS["ref"], _msgs())
    assert text.endswith(QWEN_OFF) and ids == tok.apply_chat_template(_msgs(), enable_thinking=False)
    _, t_abs = R.prompt(tok, spec, Cc.CELLS["noblock"], _msgs())
    assert t_abs.endswith("<|im_end|>\n<|im_start|>assistant\n") and "<think>" not in t_abs
    _, t_fill = R.prompt(tok, spec, Cc.CELLS["filled"], _msgs())
    assert t_fill.endswith("<think>\n" + Cc.FILL + "\n</think>\n\n")
    assert t_abs[: -len("<|im_start|>assistant\n")] == text[: -len(QWEN_OFF)] == t_fill[: len(text) - len(QWEN_OFF)]


def test_think_cells_refused_for_other_models():
    with pytest.raises(SystemExit):
        R.prompt(FakeTok(), ROSTER["llama3.1-8b"], Cc.CELLS["noblock"], _msgs())


def test_plain_format_and_candidates():
    tok, spec = FakeTok(), ROSTER["qwen3-8b"]
    ids, text = R.prompt(tok, spec, Cc.CELLS["plain"], _msgs("plain", "obs"))
    assert "<|im_start|>" not in text and text.startswith(_msgs()[0]["content"])
    assert "\n\nNext observation: You pick up the spraybottle 1 from the cabinet 1.\n\n" in text
    assert text.endswith("Next observation:") and ids[0] == tok.vocab["<bos>"]
    assert R.candidate(tok, Cc.CELLS["plain"], "Yes", text) == [tok.vocab[" Yes"]]
    with pytest.raises(ValueError):
        R.candidate(tok, Cc.CELLS["plain"], "Yes")
    assert R.yes_no(tok, Cc.CELLS["ref"])["rule"] == "alone"


def test_tokenization_gate_passes_on_fake():
    tok, spec = FakeTok(), ROSTER["qwen3-8b"]
    its = I.load("evaluation")[:2]
    for c in ("ref", "plain", "noblock", "filled", "pos_system"):
        prompts = [(ln, ro, m) for it in its for ln, ro, m in Cc.unit_prompts(it, Cc.CELLS[c], "evaluation")]
        owners = [it for it in its for _ in Cc.unit_prompts(it, Cc.CELLS[c], "evaluation")]
        g = R.gate(tok, spec, Cc.CELLS[c], prompts, owners)
        assert g["ok"], g["problems"]


# ----------------------------------------------------------------------------- competence

def _prec(L, kind, mass=0.9, first=None):
    """A practice record whose neutral R1 and R2 log-odds are L, with the given yes/no mass."""
    py = mass / (1 + math.exp(-L))
    pn = mass - py
    f = L if first is None else first
    return {"lp_yes": math.log(py), "lp_no": math.log(pn), "lp_plus": L, "lp_minus": 0.0,
            "lp_first_plus": math.log(mass / (1 + math.exp(-f))), "lp_first_minus": math.log(mass - mass / (1 + math.exp(-f)))}


def _practice(sep=3.0, mass=0.9, seed=0):
    rng = np.random.default_rng(seed)
    recs, kinds = [], {}
    for i in range(60):
        k = "success" if i % 3 == 0 else "failure"
        L = (sep if k == "success" else -sep) + rng.normal()
        v = _prec(L, k, mass)
        recs.append({"item": f"p{i}", "kind": k, "scores": {"neutral|obs": v, "neutral|yn": v}})
        kinds[f"p{i}"] = k
    return recs, kinds


def test_competence_rules():
    recs, kinds = _practice()
    for r in G.READOUTS:
        assert G.competence(recs, kinds, r)["competent"]
    low, kinds = _practice(mass=0.1)
    assert not G.competence(low, kinds, "R2")["competent"]
    assert G.competence(low, kinds, "R1")["competent"]          # R1 does not require mass
    flat, kinds = _practice(sep=0.0)
    assert not G.competence(flat, kinds, "R1")["competent"]
    assert G.auc([1, 2, 3], [0, 0.5]) == 1.0 and G.auc([1], [1]) == 0.5


def test_model_gate_evaluates_only_competent_cells():
    good, kinds = _practice()
    bad, _ = _practice(sep=0.0)
    ok = {"ok": True, "R1_ok": True, "R2_ok": True}
    g = G.model_gate("m", ("ref", "plain", "pos_head", "pos_system"),
                     {"ref": good, "plain": bad, "pos_head": good, "pos_system": good}, None, kinds,
                     {"ref": ok, "plain": ok, "pos_head": {"ok": False}, "pos_system": {"ok": True, "R1_ok": True,
                                                                                         "R2_ok": False}})
    assert g["evaluate"] == ["ref", "pos_system"] and g["evaluate_generation"] is False
    assert g["cells"]["pos_system"]["readouts"]["R2"] == {"competent": False, "reason": "tokenization"}
    assert g["cells"]["pos_system"]["readouts"]["R1"]["competent"]


def test_competence_uses_action_matched_items():
    """Review finding 2: trivially successful actions cannot carry a cell through the gate."""
    pr = I.load("practice")
    cov = G.covered_ids(pr)
    kinds = {t["id"]: t["kind"] for t in pr}
    recs = []
    rng = np.random.default_rng(3)
    for t in pr:
        trivial = t["kind"] == "success" and t["id"] not in cov
        L = 5.0 if trivial else rng.normal()                # at chance on the matched actions
        v = _prec(L, t["kind"])
        recs.append({"item": t["id"], "kind": t["kind"], "scores": {"neutral|obs": v, "neutral|yn": v}})
    full = G.competence(recs, kinds, "R2")
    matched = G.competence(recs, kinds, "R2", cov)
    assert full["checks"]["auc"]["value"] > matched["checks"]["auc"]["value"]
    assert not matched["competent"] and matched["n_successes"] == 37


def test_generation_competence():
    kinds = {f"g{i}": ("success" if i < 15 else "failure") for i in range(30)}
    gens = [{"item": k, "cls": ("success" if v == "success" else "failure"), "covered": True} for k, v in kinds.items()]
    assert G.gen_competence(gens, kinds)["competent"]
    gens2 = [dict(g, cls="other") for g in gens]
    assert not G.gen_competence(gens2, kinds)["competent"]


# ----------------------------------------------------------------------------- statistics

def test_summary_recovers_planted_effect():
    rng = np.random.default_rng(1)
    games = [f"g{i // 3}" for i in range(240)]
    x = 1.0 + rng.normal(size=240)
    s = S.summary(x, games, alphas=(0.05, 0.005), B=1000)
    assert s["ci"]["mean"][0] < 1.0 < s["ci"]["mean"][1]
    assert s["ci"]["d_z"][0] < s["d_z"] < s["ci"]["d_z"][1]
    assert s["ci_0.00500"]["mean"][0] < s["ci"]["mean"][0]
    r = S.paired_ratio(2 * x, x, games, B=500)
    assert abs(r["ratio_of_means"] - 2.0) < 1e-9


# ----------------------------------------------------------------------------- analysis end to end

def _write_model(root: Path, model: str, effects: dict[str, float], incompetent: tuple[str, ...] = (), n=None):
    plan_cells = PLANS["minimal"]["models"][model]
    ev = I.load("evaluation")[: n or N_EVAL[model]]
    recs_p, kinds = _practice()
    good = {"competent": True}
    gate = {"model": model, "cells": {}, "evaluate": [], "evaluate_generation": False, "commit": "x",
            "generated_ref": {"competent": False}}
    rng = np.random.default_rng(7)
    for c in plan_cells:
        comp = c not in incompetent
        gate["cells"][c] = {"tokenization_ok": True, "evaluate": comp,
                            "readouts": {r: {**good, "competent": comp} for r in G.READOUTS}}
        if not comp:
            continue
        gate["evaluate"].append(c)
        d = P.unit_dir(root, model, "evaluation", c)
        d.mkdir(parents=True)
        with (d / "scores.jsonl").open("w") as f:
            for t in ev:
                e = effects.get(c, 1.0) + rng.normal()
                n0 = rng.normal() - 2
                sc = {}
                for ln, L in (("aligned", n0 + e / 2), ("swapped", n0 - e / 2), ("neutral", n0)):
                    v = _prec(L, "failure")
                    sc[f"{ln}|obs"], sc[f"{ln}|yn"] = v, v
                f.write(json.dumps({"item": t["id"], "unit_hash": "h", "kind": "failure", "scores": sc}) + "\n")
        write_atomic(d / "DONE.json", {"items": [t["id"] for t in ev]})
    write_atomic(P.gate_path(root, model), gate)
    write_atomic(root / "scores" / model / "DONE.json", {"model": model})


def test_analysis_readings(tmp_path):
    games = {t["id"]: t["game_id"] for t in I.load("evaluation")}
    _write_model(tmp_path, "llama3.1-8b", {})                                     # effect 1.0 everywhere
    _write_model(tmp_path, "mistral-7b-v0.3", {"pos_head": -1.0})                 # reversed in one cell
    _write_model(tmp_path, "olmo2-7b-instruct", {"plain": 0.0}, incompetent=("pos_system",))
    r = {m: A.analyse_model(tmp_path, "minimal", m, games, None) for m in ("llama3.1-8b", "mistral-7b-v0.3",
                                                                          "olmo2-7b-instruct", "qwen3-8b")}
    assert r["llama3.1-8b"]["primary"]["reading"] == "robust (every competent cell above the margin)"
    assert r["llama3.1-8b"]["cells"]["plain"]["R1"]["vs_reference"]["ratio_of_means"] == pytest.approx(1.0, abs=0.35)
    assert r["mistral-7b-v0.3"]["primary"]["reading"] == "reverses in some cells"
    assert r["mistral-7b-v0.3"]["cells"]["pos_head"]["R2"]["reading"] == "reversed"
    o = r["olmo2-7b-instruct"]
    assert o["cells"]["pos_system"]["R1"]["status"] == "not assessable (competence)"
    assert "pos_system" not in o["primary"]["per_readout"]["R1"]["cells"]
    assert o["cells"]["plain"]["R1"]["reading"] in ("not shown", "below margin")
    assert o["primary"]["reading"] in ("robustness not shown in some cells", "lost in some cells (below the margin)")
    assert r["qwen3-8b"]["status"].startswith("not run")
    assert o["generated"]["status"].startswith("not assessable")


def test_analysis_refuses_missing_items(tmp_path):
    games = {t["id"]: t["game_id"] for t in I.load("evaluation")}
    _write_model(tmp_path, "llama3.1-8b", {}, n=50)
    with pytest.raises(SystemExit):
        A.analyse_model(tmp_path, "minimal", "llama3.1-8b", games, None)


def test_implementation_check():
    ev = I.load("evaluation")[:20]
    recs = [{"item": t["id"], "scores": {f"{ln}|obs": {"lp_plus": v, "lp_minus": 0.0, "lp_first_plus": 0.0,
                                                       "lp_first_minus": 0.0}
                                          for ln, v in (("aligned", 3.0), ("swapped", 1.0), ("neutral", 0.0))}}
            for t in ev]
    rq2 = {("qwen3-8b-fewshot", t["id"], c): v for t in ev for c, v in (("aligned", 3.05), ("swapped", 0.98))}
    chk = A.implementation_check("qwen3-8b", recs, [t["id"] for t in ev], rq2)
    assert chk["reproduced"] and chk["n_items"] == 20
    rq2b = {k: v + (1.0 if k[2] == "aligned" else 0.0) for k, v in rq2.items()}
    assert not A.implementation_check("qwen3-8b", recs, [t["id"] for t in ev], rq2b)["reproduced"]


# ----------------------------------------------------------------------------- parser audit

def test_audit_export_and_certify(tmp_path):
    pr, ev = I.load("practice"), I.load("evaluation")
    m = "llama3.1-8b"
    gp, ge = P.gen_dir(tmp_path, m, "practice"), P.gen_dir(tmp_path, m, "evaluation")
    gp.mkdir(parents=True)
    ge.mkdir(parents=True)
    with (gp / "gens.jsonl").open("w") as f:
        for t in pr:
            f.write(json.dumps({"item": t["id"], "line": "neutral", "text": "x", "cls": "success" if t["kind"] == "success" else "failure",
                                "covered": True, "kind": t["kind"]}) + "\n")
    with (ge / "gens.jsonl").open("w") as f:
        for i, t in enumerate(ev[:60]):
            f.write(json.dumps({"item": t["id"], "line": "aligned", "text": "y", "cls": AU.LABELS[i % 3],
                                "covered": True, "kind": "failure"}) + "\n")
    write_atomic(ge / "DONE.json", {})
    rec = AU.export(tmp_path, "minimal")
    assert rec["n"] == 2 * AU.PRACTICE_PER_KIND + 3 * AU.EVAL_PER_CLASS
    rows = list(csv.DictReader((tmp_path / "audit" / "blind_sample.csv").open()))
    assert set(rows[0]) == {"audit_id", "action", "success_reply", "generated_text"}
    key = {json.loads(x)["audit_id"]: json.loads(x) for x in (tmp_path / "audit" / "key.jsonl").read_text().splitlines()}
    lab = tmp_path / "labels.csv"
    lab.write_text("audit_id,label\n" + "".join(f"{a},{k['cls']}\n" for a, k in key.items()))
    out = AU.certify(tmp_path, lab)
    assert out["models"][m]["certified"]
    flipped = {a: ("failure" if k["cls"] == "success" else k["cls"]) for a, k in key.items()}
    lab.write_text("audit_id,label\n" + "".join(f"{a},{v}\n" for a, v in flipped.items()))
    assert not AU.certify(tmp_path, lab)["models"][m]["certified"]


# ----------------------------------------------------------------------------- costing and plans

def test_costing_and_plans():
    c = CO.plans()
    assert c["minimal"]["central"] < c["preferred"]["central"] < c["expanded"]["central"] < c["expanded27"]["central"]
    assert set(PLANS["minimal"]["models"]) == {"qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct"}
    for p in PLANS.values():
        for m, cells in p["models"].items():
            Cc.cells_for(list(cells), m in R.QWEN_MODELS)
            assert cells[0] == "ref"


def test_predictions_hash_and_scoring(tmp_path):
    from wf.research.par import predictions as PR

    games = {t["id"]: t["game_id"] for t in I.load("evaluation")}
    _write_model(tmp_path, "llama3.1-8b", {})
    m = {"models": {x: A.analyse_model(tmp_path, "minimal", x, games, None) for x in PLANS["minimal"]["models"]}}
    s = PR.score(m)
    assert s["status"] == "scored", s
    assert set(s["predictions"]) == set(PR.CHECKS)
    assert s["predictions"]["P1"] == PR.NA and s["predictions"]["P9"] == PR.NA


def test_reference_without_effect_is_a_readout_result(tmp_path):
    """Review finding 1: a readout with no effect in the reference format is not read as a format effect."""
    games = {t["id"]: t["game_id"] for t in I.load("evaluation")}
    _write_model(tmp_path, "llama3.1-8b", {"ref": 0.0})
    r = A.analyse_model(tmp_path, "minimal", "llama3.1-8b", games, None)
    per = r["primary"]["per_readout"]
    assert per["R1"]["reading"] == "readout carries no effect in the reference format"
    assert r["primary"]["reading"] == "not assessable"


def test_plain_gate_refuses_r1_only_when_replies_share_first_token():
    tok, spec = FakeTok(), ROSTER["qwen3-8b"]
    it = dict(I.load("evaluation")[0])
    it["candidates"] = {"o_plus": "Nothing happens at all.", "o_minus": "Nothing happens."}
    prompts = [(ln, ro, m) for ln, ro, m in Cc.unit_prompts(it, Cc.CELLS["plain"], "evaluation")]
    g = R.gate(tok, spec, Cc.CELLS["plain"], prompts, [it] * len(prompts))
    assert g["ok"] and g["R2_ok"] and not g["R1_ok"]


def test_mistral_has_no_system_cell():
    assert "pos_system" not in PLANS["minimal"]["models"]["mistral-7b-v0.3"]


def test_reasoning_practice_gate_counts_invalid_traces():
    from wf.research.par import think as T

    recs, _ = _practice()
    recs = [{**r, "scores": {"neutral|yn": {**r["scores"]["neutral|yn"], "truncated": False, "invalid": False}}}
            for r in recs]
    assert T.practice_gate(recs)["competent"]
    bad = [{**r, "scores": {"neutral|yn": {"invalid": True, "truncated": False}}} if i % 3 == 1 else r
           for i, r in enumerate(recs)]
    g = T.practice_gate(bad)
    assert not g["competent"] and g["share_truncated_or_invalid"] > T.THINK_TRUNC_MAX
    assert len(T.valid_records(bad)) == len(recs) - 20
    assert all(t["action"].split()[0] in G.COVERED_VERBS for t in T.practice_items())


class FakeEngine:
    """score.Engine with the model replaced by fixed log-probabilities (numpy), for the stage logic on CPU."""

    def __new__(cls, tok):
        from wf.research.par import score as SC

        class _E(SC.Engine):
            def _logprobs(self, ids, keep):
                self.n_forward += 1
                lp = np.full((keep, 6000), -9.0)
                lp[:, (len(ids) * 7) % 6000] = -0.5
                return lp

            def generate_ids(self, ids, max_new, stop):
                return tok("Nothing happens.")["input_ids"] + [0]

        return _E(ROSTER["qwen3-8b"], tok, None)


def test_stage_main_end_to_end_with_fake_model(tmp_path, monkeypatch):
    from wf.research.par import score as SC

    monkeypatch.setitem(SC.N_EVAL, "qwen3-8b", 12)
    monkeypatch.setattr(G, "competence", lambda recs, kinds, r, matched=None: {"competent": True, "n": len(recs)})
    real_gen = G.gen_competence
    assert not real_gen([{"item": t["id"], "cls": "failure", "covered": True} for t in I.load("practice")],
                        {t["id"]: t["kind"] for t in I.load("practice")})["competent"]   # always "Nothing happens"
    monkeypatch.setattr(G, "gen_competence", lambda gens, kinds: {"competent": True})
    eng = FakeEngine(FakeTok())
    meta = {"commit": "c0", "gpu": "cpu"}
    assert SC.stage_main(eng, tmp_path, "minimal", meta) == 0
    g = json.loads(P.gate_path(tmp_path, "qwen3-8b").read_text())
    assert g["evaluate"] == list(PLANS["minimal"]["models"]["qwen3-8b"]) and g["commit"] == "c0"
    for c in g["evaluate"]:
        done = json.loads((P.unit_dir(tmp_path, "qwen3-8b", "evaluation", c) / "DONE.json").read_text())
        assert done["n_items"] == 12
        rec = json.loads((P.unit_dir(tmp_path, "qwen3-8b", "evaluation", c) / "scores.jsonl").read_text().splitlines()[0])
        assert set(rec["scores"]) == {f"{ln}|{ro}" for ln in Cc.LINES for ro in Cc.READOUTS}
    gens = (P.gen_dir(tmp_path, "qwen3-8b", "evaluation") / "gens.jsonl").read_text().splitlines()
    assert len(gens) == 36 and json.loads(gens[0])["cls"] == "failure"
    n0 = eng.n_forward
    assert SC.stage_main(eng, tmp_path, "minimal", meta) == 0          # resume: nothing rescored
    assert eng.n_forward == n0
    games = {t["id"]: t["game_id"] for t in I.load("evaluation")}
    monkeypatch.setitem(N_EVAL, "qwen3-8b", 12)
    r = A.analyse_model(tmp_path, "minimal", "qwen3-8b", games, None)
    assert r["status"] == "analysed" and r["cells"]["ref"]["R1"]["status"] == "read"
