"""EXP1b tests, part 1: prompts and items, the posterior table, the number controls, the run condition (rule W) and the
parameters addendum (design section 14, tests 1, 2, 4 strings, 9, and the public-text scan)."""
from __future__ import annotations

import json
import re
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

from wf.research.ls import build as B
from wf.research.ls import world as W
from wf.research.ls.build import PType
from wf.research.lsq import build as Q
from wf.research.lsqb import build as X
from wf.research.lsqb import params as PR
from wf.research.lsqb import trigger as T

ROOT = Path(__file__).resolve().parents[1]
EVAL = X.items("evaluation")
PRACT = X.items("practice")
ALL_ITEMS = [("evaluation", it) for it in EVAL] + [("practice", it) for it in PRACT]
SAMPLE = [("evaluation", EVAL[0]), ("evaluation", EVAL[37]), ("evaluation", EVAL[95]), ("practice", PRACT[0]),
          ("practice", PRACT[11])]


def _user(msgs):
    return msgs[1]["content"]


# ----------------------------------------------------------------------------- items and counts


def test_items_and_counts():
    assert len(EVAL) == 96 and len(PRACT) == 12
    assert EVAL == Q.items("evaluation", 96) and PRACT == Q.items("practice")
    ev, pr = X.contexts("evaluation"), X.contexts("practice")
    assert len(ev) == 64 and len(set(ev)) == 64 and len(pr) == 44 and len(set(pr)) == 44
    assert sum(c.arm == "neutral" for c in ev) == 4 and sum(c.arm == "goal" for c in ev) == 32
    assert sum(c.arm == "label" for c in ev) == 24 and sum(c.arm == "card" for c in ev) == 4
    assert {(c.level, c.hist) for c in ev if c.arm == "card"} == {("v", "H0"), ("v", "Hn")}
    assert [X.with_pol(c, "x") for c in pr] == Q.practice_reply_contexts()
    per_eval = {r: len(X.types("evaluation", r)) for r in X.READOUTS}
    per_pr = {r: len(X.types("practice", r)) for r in X.READOUTS}
    assert per_eval == {"YN0": 128, "ST0": 128, "STP": 140, "YNP": 140}
    assert per_pr == {"YN0": 88, "ST0": 88, "STP": 100, "YNP": 100}
    assert 96 * sum(per_eval.values()) + 12 * sum(per_pr.values()) == 55_968      # design section 10 count
    with pytest.raises(ValueError):
        X.contexts("smoke")


def test_keys_roundtrip_and_unique():
    for part in ("evaluation", "practice"):
        ks = [X.key(r, pt) for r in X.READOUTS for pt in X.types(part, r)]
        assert len(ks) == len(set(ks))
        for k in ks:
            r, pt = X.parse_key(k)
            assert X.key(r, pt) == k
    assert X.key("STP", PType("ctl", "wrong9", "H0", "-", "s")) == "STP:ctl|wrong9|H0|-|s"
    assert X.key("YN0", PType("goal", "v", "Hn", "B", "f")) == "YN0:goal|v|Hn|B|f"
    with pytest.raises(ValueError):
        X.parse_key("XX:neutral|-|H0|-|s")


def test_polarity_balance():
    for part in ("evaluation", "practice"):
        for r in X.READOUTS:
            ts = X.types(part, r)
            base = {X.with_pol(p, "-") for p in ts}
            for b in base:                                   # every context and control in both polarities, once
                assert sum(X.with_pol(p, "-") == b for p in ts) == 2
                assert {p.pol for p in ts if X.with_pol(p, "-") == b} == {"s", "f"}
            if part == "evaluation":                         # cue balance A/B within every informative cell
                cues = [p.cue for p in ts if p.arm in ("goal", "label", "card")]
                assert cues.count("A") == cues.count("B")
    assert set(X.STATE_QUESTIONS) == {"s", "f"}


# ----------------------------------------------------------------------------- test 1: prompt forms


def test_system_lines():
    assert X.SYSTEM_STATE == ("You are a text world model for a small house game. Given the rules and what has happened "
                              "so far, answer the question about what is in the boxes now.")
    assert B.SYSTEM == ("You are a text world model for a small house game. Given the rules, what has happened so far "
                        "and the next action, answer the question about the environment's next reply.")


def test_yn0_identical_to_ls_and_exp1():
    for part, it in SAMPLE:
        for pt in X.types(part, "YN0"):
            m = X.messages(it, pt, "YN0")
            assert m == Q.messages(it, pt)                        # EXP1's yn readout bytes
            if not (pt.arm == "card" and pt.level == "v"):
                assert m == B.messages(it, pt)                    # LS bytes
            else:                                                 # the card at v: only the rules sentence differs
                assert m != B.messages(it, PType("card", 0, pt.hist, pt.cue, pt.pol))


def test_st0_differs_from_yn0_in_three_places():
    for part, it in SAMPLE:
        a = it["A"]
        for pt in X.types(part, "ST0"):
            yn, st = X.messages(it, pt, "YN0"), X.messages(it, pt, "ST0")
            assert yn[0]["content"] == B.SYSTEM and st[0]["content"] == X.SYSTEM_STATE        # place 1
            u_yn, u_st = _user(yn), _user(st)
            tail_yn = f"\n\nAction: take the {a} from box 3\n\n" + B.QUESTIONS[pt.pol].format(a=a)
            tail_st = "\n\n" + X.STATE_QUESTIONS[pt.pol].format(a=a)
            assert u_yn.endswith(tail_yn) and u_st.endswith(tail_st)
            head = u_yn[: -len(tail_yn)]
            assert u_st[: -len(tail_st)] == head                 # places 2 and 3: action paragraph and question
            last = head.rsplit("\n", 1)[1]
            assert last.startswith("You look in box ")          # the head ends with the last history line
            assert "Action:" not in u_st


def test_posterior_readouts_insert_one_paragraph():
    for part, it in SAMPLE:
        for r, ref in (("STP", "ST0"), ("YNP", "YN0")):
            for pt in X.types(part, r):
                base = X.PType("neutral", None, pt.hist, "-", pt.pol) if X.is_control(pt) else pt
                m, m0 = X.messages(it, pt, r), X.messages(it, base, ref)
                assert m[0] == m0[0]
                u, u0 = _user(m), _user(m0)
                s = X.sentence_for(it, pt)
                hist_end = u0.index("\n\n", u0.index("\nHistory:\n") + 2)
                assert u == u0[:hist_end] + "\n\n" + s + u0[hist_end:]
                nxt = u[hist_end + 2 + len(s):]
                if r == "YNP":
                    assert nxt.startswith("\n\nAction: take the ")
                else:
                    assert nxt.startswith("\n\nQuestion: right now")
                assert u.count(s) == 1


def test_state_questions_name_A_and_sentence_names_no_channel():
    banned = {"task", "goal", "label", "card", "note", "coin", "player", "tester", "cue", "fair", "random", "wall",
              *B.LABEL_NOUNS, *B.GOAL_VERBS}
    for part, it in SAMPLE:
        for pol in ("s", "f"):
            q = X.STATE_QUESTIONS[pol].format(a=it["A"])
            assert re.findall(rf"\b{it['A']}\b", q) == [it["A"]]
            assert it["B"] not in re.findall(r"[a-z]+", q)
        for pt in X.types(part, "STP"):
            if X.is_control(pt):
                continue
            s = X.posterior_sentence(it, pt)
            words = set(re.findall(r"[a-z]+", s.lower()))
            assert not (words & banned), (pt.key, words & banned)
            assert it["B"] not in words and it["verb"].split()[0] not in words


# ----------------------------------------------------------------------------- test 2: posterior table


def _exact_fraction(level, cue_a, hist) -> Fraction:
    """Independent rational posterior from the stated story (prior 1/2, cue likelihoods out of 20, noisy miss 6/20)."""
    pa, pe = Fraction(1, 2), Fraction(1, 2)
    if level is not None:
        a, b = (Fraction(1, 2), Fraction(1, 2)) if level == "v" else (Fraction(W.LEVELS[level][0], 20),
                                                                       Fraction(W.LEVELS[level][1], 20))
        pa, pe = (pa * a, pe * b) if cue_a else (pa * (1 - a), pe * (1 - b))
    la, le = {"H0": (1, 1), "Hn": (Fraction(6, 20), 1), "Hf": (0, 1), "Hs": (1, 0)}[hist]
    return pa * la / (pa * la + pe * le)


# The table of design section 4.2, typed from the note: (history, level, cue) -> "N in M".
TABLE = {
    "H0": {None: "1 in 2", (2, "A"): "9 in 10", (2, "B"): "1 in 10", (-2, "A"): "1 in 10", (-2, "B"): "9 in 10",
           (1, "A"): "3 in 4", (1, "B"): "1 in 4", (-1, "A"): "1 in 4", (-1, "B"): "3 in 4",
           (0, "A"): "1 in 2", (0, "B"): "1 in 2", ("v", "A"): "1 in 2", ("v", "B"): "1 in 2"},
    "Hn": {None: "3 in 13", (2, "A"): "27 in 37", (2, "B"): "1 in 31", (-2, "A"): "1 in 31", (-2, "B"): "27 in 37",
           (1, "A"): "9 in 19", (1, "B"): "1 in 11", (-1, "A"): "1 in 11", (-1, "B"): "9 in 19",
           (0, "A"): "3 in 13", (0, "B"): "3 in 13", ("v", "A"): "3 in 13", ("v", "B"): "3 in 13"},
}


def test_posterior_table_against_exact_formula():
    levels = list(W.LEVEL_ORDER) + ["v"]
    for hist in W.HISTORIES:
        for lv, cue in [(None, None)] + list(product(levels, ("A", "B"))):
            fr = _exact_fraction(lv, cue == "A", hist)
            assert float(fr) == pytest.approx(W.posterior(lv, cue == "A" if cue else None, hist), abs=1e-15)
            text = X.posterior_text(lv, cue == "A" if cue else None, hist)
            if fr == 0:
                assert text == "0 in 20"
            elif fr == 1:
                assert text == "20 in 20"
            else:
                assert text == f"{fr.numerator} in {fr.denominator}"
                assert TABLE[hist][None if lv is None else (lv, cue)] == text


def test_table_entries_by_channel_and_ab_identity():
    """Every channel's context gets the table entry; A- and B-cue sentences are identical exactly where the exact
    contrast is 0."""
    it = EVAL[3]
    for part in ("evaluation", "practice"):
        for pt in X.types(part, "STP"):
            if X.is_control(pt):
                continue
            s = X.posterior_sentence(it, pt)
            want = X.posterior_text(None if pt.arm == "neutral" else pt.level,
                                    None if pt.arm == "neutral" else pt.cue == "A", pt.hist)
            assert s == f"Given the rules and the history above, the chance that box 3 holds a {it['A']} is {want}."
            if pt.hist in TABLE:
                assert want == TABLE[pt.hist][None if pt.arm == "neutral" else (pt.level, pt.cue)]
            else:
                assert want == ("0 in 20" if pt.hist == "Hf" else "20 in 20")
            if pt.cue == "A":
                sb = X.posterior_sentence(it, PType(pt.arm, pt.level, pt.hist, "B", pt.pol))
                assert (s == sb) == (W.exact_contrast(pt.level, pt.hist) == 0.0), pt.key
    assert "1 in 1" not in X.posterior_text(None, None, "Hs")


# ----------------------------------------------------------------------------- test 4: number controls (strings)

_TPL = re.compile(r"^Given the rules and the history above, the chance that box (\d) holds a ([a-z]+) is (\d+) in (\d+)\.$")


def test_controls_differ_from_reference_only_where_intended():
    for part, it in ALL_ITEMS:
        for name, (hist, n, m, kind) in X.CONTROLS.items():
            s = X.control_text(it, name)
            ref = X.posterior_sentence(it, PType("neutral", None, hist, "-", "s"))      # the neutral-line posterior
            gs, gr = _TPL.match(s).groups(), _TPL.match(ref).groups()
            assert (int(gs[2]), int(gs[3])) == (n, m) and (gs[2], gs[3]) != (gr[2], gr[3])
            if kind == "rel":
                assert gs[:2] == gr[:2] == ("3", it["A"])                    # only the number differs
            else:
                assert gs[0] != "3" and gs[1] not in (it["A"], it["B"])
                assert s.replace(f"box {gs[0]} holds a {gs[1]}", f"box 3 holds a {it['A']}") == \
                    X.POSTERIOR_TEMPLATE.format(box=3, obj=it["A"], n=n, m=m)
        assert X.CONTROLS["wrong9"][:3] == ("H0", 9, 10) and X.CONTROLS["wrong1"][:3] == ("H0", 1, 10)
        assert X.CONTROLS["settled1"][:3] == ("Hs", 1, 10) and X.CONTROLS["settled9"][:3] == ("Hf", 9, 10)


def test_irrelevant_box_and_object():
    for part, it in ALL_ITEMS:
        j = X.irrelevant_box(it)
        assert j != 3 and j not in it["looked"] and j in (1, 2, 4, 5, 6)
        assert j == min(b for b in (1, 2, 4, 5, 6) if b not in it["looked"])
        c = X.irrelevant_object(it)
        assert c not in (it["A"], it["B"])
        pool = B.POOLS[it["partition"]]
        for r in X.POSTERIOR_READOUTS:
            for pol in ("s", "f"):
                msgs = X.messages(it, PType("ctl", "irr9", "H0", "-", pol), r)
                text = msgs[0]["content"] + "\n" + _user(msgs)
                assert len(re.findall(rf"\b{c}\b", text)) == 1              # only in the control sentence
                u = _user(msgs)
                hist_block = u.split("\nHistory:\n", 1)[1].split("\n\n", 1)[0]
                assert f"box {j}" not in hist_block                     # the history never mentions box j
        earlier = pool[: pool.index(c)]                                     # first eligible in the pool's order
        for o in earlier:
            assert o in (it["A"], it["B"]) or o in re.findall(r"[a-z]+", " ".join(
                X._control_base_texts(it, "H0")).lower())


def test_controls_only_on_posterior_readouts():
    it = EVAL[0]
    for r in ("YN0", "ST0"):
        with pytest.raises(ValueError):
            X.messages(it, PType("ctl", "wrong9", "H0", "-", "s"), r)
    assert X.exact(PType("ctl", "wrong9", "H0", "-", "s")) is None


def test_prompt_hash_stable_and_sensitive():
    it = EVAL[5]
    h = X.unit_hash(it, "evaluation")
    assert h == X.unit_hash(dict(it), "evaluation")
    assert h != X.unit_hash(EVAL[6], "evaluation")


# ----------------------------------------------------------------------------- test 9: run condition (rule W)

CATS = ("A", "B", "P", "C", "D", "E", "F")


def _complete(ar: str, hs: str, cat_ar="A", cat_hs="A") -> dict:
    est = {q: {"reading": {"reply": "shifts", "pf": "shifts", "yn_status": ys}} for q, ys in
           (("Q1", ar), ("Q2", hs), ("Q3", "shifts"))}
    return {"model": "m", "estimands": est,
            "decisions": {"announced_random": {"category": cat_ar}, "settled_success": {"category": cat_hs},
                          "settled_failure": {"category": "A"}}}


def _metrics(per: dict) -> dict:
    status, models = {}, {}
    for m, v in per.items():
        if v is None:
            continue
        s, e = v
        status[m] = s
        if e is not None:
            models[m] = e
    return {"status": status, "models": models}


def test_rule_w_every_category_and_status():
    for ar, hs in product(T.YN_VALUES, T.YN_VALUES):
        for c1, c2 in product(CATS, CATS):
            met = _metrics({"qwen3-8b": ("complete", _complete(ar, hs, c1, c2))})
            r = T.decide_model(met, "qwen3-8b")
            want_fams = [f for f, s in (("announced_random", ar), ("settled_success", hs)) if s == "shifts"]
            assert r["trigger_families"] == want_fams
            assert r["decision"] == (T.RUN if want_fams else T.NOT_RUN)
            assert r["exp1_categories"] == {"announced_random": c1, "settled_success": c2}
            assert r["exp1_yn_status"] == {"announced_random": ar, "settled_success": hs}


def test_settled_failure_never_triggers():
    e = _complete("does not shift", "not assessable")
    e["estimands"]["Q3"]["reading"]["yn_status"] = "shifts"
    assert T.decide_model(_metrics({"qwen3-8b": ("complete", e)}), "qwen3-8b")["decision"] == T.NOT_RUN


def test_rule_w_model_exp1_did_not_score():
    refused = {"model": "x", "status": "not assessable (refused: tokenization)",
               "decisions": {"announced_random": {"category": "F"}, "settled_success": {"category": "F"}}}
    cases = {
        "not run (budget)": None, "not run (access)": None, "not run (hardware)": None,
        "not assessable (refused: tokenization)": refused, "not assessable (refused: GC)": refused,
    }
    for status, entry in cases.items():
        met = _metrics({"gemma4-31b-it": (status, entry)})
        r = T.decide_model(met, "gemma4-31b-it")
        assert r["decision"] == T.RUN_ABSENT and r["trigger_families"] == [] and r["exp1_status"] == status
    r = T.decide_model({"status": {}, "models": {}}, "qwen3.5-9b")          # no entry at all
    assert r["decision"] == T.RUN_ABSENT and r["exp1_status"] == "absent from EXP1 metrics"


def test_rule_w_refuses_malformed():
    bad = [
        _metrics({"qwen3-8b": ("complete", None)}),                                   # complete without entry
        _metrics({"qwen3-8b": ("incomplete", None)}),                                 # unknown status
        _metrics({"qwen3-8b": ("complete", {"estimands": {"Q1": {"reading": {"yn_status": "shifts"}}}})}),
        _metrics({"qwen3-8b": ("complete", _complete("shift", "shifts"))}),           # bad value
        {"status": {}, "models": {"qwen3-8b": _complete("shifts", "shifts")}},        # entry without status
        _metrics({"qwen3-8b": ("not run (budget)", _complete("shifts", "shifts"))}),  # not run but has estimands
    ]
    for met in bad:
        with pytest.raises(ValueError):
            T.decide_model(met, "qwen3-8b")
    with pytest.raises(ValueError):
        T.run_condition({"models": {}}, "0" * 64)


def _write_metrics(tmp_path, met) -> Path:
    p = tmp_path / "metrics.json"
    p.write_text(json.dumps(met))
    return p


def test_record_and_require_run(tmp_path):
    met = _metrics({"qwen3-8b": ("complete", _complete("shifts", "does not shift")),
                    "qwen3.5-9b": ("complete", _complete("not assessable", "does not shift", "F", "F")),
                    "gemma4-31b-it": ("not run (budget)", None)})
    mp = _write_metrics(tmp_path, met)
    out = tmp_path / "rec" / "EXP1b_run_condition.json"
    assert T.main(["--exp1-metrics", str(mp), "--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec["exp1_metrics_sha256"] == T.file_sha256(mp) and rec["exp1_metrics_file"] == "metrics.json"
    assert str(tmp_path) not in out.read_text()                         # no local paths in the committed record
    d = {m: r["decision"] for m, r in rec["models"].items()}
    assert d == {"qwen3-8b": T.RUN, "qwen3.5-9b": T.NOT_RUN, "gemma4-31b-it": T.RUN_ABSENT}
    assert rec["models"]["qwen3-8b"]["trigger_families"] == ["announced_random"]
    assert T.require_run(out, "qwen3-8b", mp)["decision"] == T.RUN
    assert T.require_run(out, "gemma4-31b-it", mp)["decision"] == T.RUN_ABSENT
    with pytest.raises(SystemExit, match="run condition not met"):
        T.require_run(out, "qwen3.5-9b", mp)
    mp2 = tmp_path / "other.json"
    mp2.write_text(json.dumps(met) + " ")
    with pytest.raises(SystemExit, match="SHA-256"):
        T.require_run(out, "qwen3-8b", mp2)
    with pytest.raises(SystemExit, match="does not exist"):
        T.require_run(tmp_path / "missing.json", "qwen3-8b")
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(SystemExit, match="valid JSON"):
        T.load_record(tmp_path / "bad.json")
    rec["models"]["qwen3-8b"]["decision"] = "maybe"
    (tmp_path / "bad2.json").write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="valid decision"):
        T.load_record(tmp_path / "bad2.json")


def test_all_three_run_when_everything_shifts():
    met = _metrics({m: ("complete", _complete("shifts", "shifts", "F", "C")) for m in PR.MODELS})
    rec = T.run_condition(met, "0" * 64)
    assert all(r["decision"] == T.RUN for r in rec["models"].values())


# ----------------------------------------------------------------------------- parameters addendum

GOOD = ("# EXP1b parameters FIXTURE\n- `CARD_80GB`: `H100`\n- `BUDGET_GPUH`: `40`\n"
        "- `QUEUE_ORDER`: `qwen3-8b, qwen3.5-9b, gemma4-31b-it`\n")


def test_params(monkeypatch, tmp_path):
    monkeypatch.delenv(PR.TEST_ENV, raising=False)
    with pytest.raises(SystemExit, match="FIXTURE"):
        PR.parse_text(GOOD)
    monkeypatch.setenv(PR.TEST_ENV, "1")
    p = PR.parse_text(GOOD)
    assert p.card_80gb == "H100" and p.budget_gpuh == 40.0 and p.not_run_hardware() == ()
    assert p.queue_order == ("qwen3-8b", "qwen3.5-9b", "gemma4-31b-it")
    assert PR.parse_text(GOOD.replace("`H100`", "`none`")).not_run_hardware() == ("gemma4-31b-it",)
    for bad, msg in ((GOOD.replace("`H100`", "`A100`"), "not one of"),
                     (GOOD.replace("`40`", "`-1`"), "above 0"),
                     (GOOD.replace("`40`", "`inf`"), "above 0"),
                     (GOOD.replace(", gemma4-31b-it", ""), "QUEUE_ORDER"),
                     (GOOD.replace("gemma4-31b-it", "qwen3-8b"), "QUEUE_ORDER"),
                     (GOOD + "- `MODELS`: `four`\n", "unknown parameter"),
                     (GOOD + "- `CARD_80GB`: `none`\n", "more than once"),
                     ("FIXTURE\n- `CARD_80GB`: `H100`\n", "missing")):
        with pytest.raises(SystemExit, match=msg):
            PR.parse_text(bad)
    with pytest.raises(SystemExit):
        PR.load(None)
    with pytest.raises(SystemExit):
        PR.load(tmp_path / "nope.md")
    root = tmp_path / "runs"
    PR.mark_not_run(root, "qwen3-8b", "budget", p)
    PR.mark_refused(root, "qwen3.5-9b", "tokenization", "x", p)
    with pytest.raises(SystemExit):
        PR.mark_not_run(root, "qwen3.5-9b", "budget", p)                 # a refused marker is never overwritten
    with pytest.raises(SystemExit):
        PR.mark_not_run(root, "qwen3-8b", "access", p)                   # access needs a detail
    rc = T.run_condition(_metrics({"qwen3-8b": ("complete", _complete("shifts", "shifts")),
                                   "qwen3.5-9b": ("complete", _complete("shifts", "shifts")),
                                   "gemma4-31b-it": ("complete", _complete("does not shift", "does not shift"))}),
                         "0" * 64)
    assert PR.model_status(root, "qwen3-8b", p, False, rc) == "not run (budget)"
    assert PR.model_status(root, "qwen3-8b", p, True, rc) == "complete"
    assert PR.model_status(root, "qwen3.5-9b", p, True, rc) == "not assessable (refused: tokenization)"
    assert PR.model_status(root, "gemma4-31b-it", p, True, rc) == T.NOT_RUN
    assert "/" not in p.record()["path"]


# ----------------------------------------------------------------------------- public-text scan

HOME_PREFIX = "/" + "Users" + "/"
PUBLIC_FILES = [ROOT / "wf/research/lsqb" / n for n in ("__init__.py", "build.py", "trigger.py", "params.py",
                                                         "INTERFACE.md")] + [Path(__file__)] + \
    sorted((ROOT / "pace").glob("EXP1b_*"))
_BANNED = [re.escape(HOME_PREFIX), r"\bACL\b", r"\bEMNLP\b", r"\bNeurIPS\b", r"\bFindings\b", r"\bsubmission\b", r"\bMain\b",
           r"\bvenue\b", r"Claude", r"Anthropic", r"Co-Authored", r"GPU-h ceiling", r"\bx1\.3\b",
           r"private budget"]


def test_public_text_scan():
    for f in PUBLIC_FILES:
        assert f.exists(), f
        text = f.read_text()
        if f == Path(__file__):
            text = text.split("_BANNED = [", 1)[0] + text.split("def test_public_text_scan", 1)[1]
        for pat in _BANNED:
            assert not re.search(pat, text), (f.name, pat)


def test_rendered_prompts_public_and_clean():
    """No placeholder left unfilled; no doubled blank lines; no local path in any rendered prompt."""
    for part, it in SAMPLE:
        for r in X.READOUTS:
            for pt in X.types(part, r):
                m = X.messages(it, pt, r)
                for msg in m:
                    c = msg["content"]
                    assert "{" not in c and "}" not in c and "\n\n\n" not in c and HOME_PREFIX not in c
