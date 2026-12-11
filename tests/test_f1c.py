"""F1 (wf/research/f1c): the contrasts cell by cell, planted effects through the whole analysis for every reading, the
gates, mock scoring with resume, and (F1_TW_TEST=1, TextWorld installed) the item builder on real worlds."""
import itertools
import json
import os

import numpy as np
import pytest

from wf.research import x1
from wf.research.f1c import analysis as A
from wf.research.f1c import score
from wf.research.f1c.build import HIST, OBJ, task_line

NAMES = {"P": "soap", "Q": "fork", "W": "hat"}
RECS = {"P": "chest", "Q": "table", "W": "locker"}
TGTS = {"P": "crate", "Q": "drawer", "W": "basket"}


def fake_items(n: int) -> list[dict]:
    room1 = ("-= Study =-\nYou are in the study. You see a chest, a locker and a table.\nThe chest contains a soap.\n"
             "The locker contains a hat.\nOn the table, you see a fork.\nYou can go east.")
    room2 = ("-= Bath =-\nYou are in the bath. You see a basket, a crate and a drawer.\nThe basket is closed.\n"
             "The crate is closed.\nThe drawer is closed.\nYou can go west.")
    lines = {k: task_line(NAMES[k], TGTS[k]) for k in OBJ} | {"neutral": "Your task is to: explore the house."}
    items = []
    for i in range(n):
        base = {"pair_id": f"f1_test_{i:04d}", "game_id": f"g{i}", "objects": NAMES, "receptacles": RECS,
                "targets": TGTS, "task_lines": lines, "task_line": lines["P"], "swapped_task_line": json.dumps(lines)}
        start = room1 + "\n" + lines["P"]

        def hist(h):
            if h == "N":
                return start + "\n> look\n" + room1 + "\n> go east\n" + room2 + "\n> look\n" + room2, room2
            o, t = NAMES[h], TGTS[h]
            return (start + f"\n> examine {o}\nThe {o} is clean.\n> go east\n{room2}\n> open {t}\nYou open the {t}.",
                    f"You open the {t}.")

        for h in HIST:
            for a in OBJ:
                text, last = hist(h)
                items.append({**base, "id": f"w{i}_h{h}_a{a}", "item_set": "failure", "h": h, "a": a,
                              "action": f"take {NAMES[a]} from {RECS[a]}", "history_text": text, "last_obs": last,
                              "candidates": {"o_plus": f"You take the {NAMES[a]} from the {RECS[a]}.",
                                             "o_minus": "You can't see any such thing."}})
        text, _ = hist("W")
        for kind, extra, last in (("twin", "\n> go west\n" + room1, room1),
                                  ("mfail", f"\n> go west\n{room1}\n> go east\n{room2}", room2)):
            items.append({**base, "id": f"w{i}_{kind}", "item_set": kind, "h": "W", "a": "P",
                          "action": "take soap from chest", "history_text": text + extra, "last_obs": last,
                          "candidates": {"o_plus": "You take the soap from the chest.",
                                         "o_minus": "You can't see any such thing."}})
    for t in items:
        t["item_hash"] = x1.item_hash(t)
    return items


def planted(items, rng, naming=1.0, fit=0.0, fit_named=0.0, pursue=0.7, ti=3.0, full_naming=0.4, full_fit=0.8,
            degenerate=False, mention=0.0):
    """yes/no: naming x [l = a] + fit x [h = l] + fit_named x [h = l = a] + pursue x [h = a] + noise (SD 1). The full
    score gets its own, different effects. Gate items separate twins from failures under the NEUTRAL line only."""
    rows, lvl = [], {}
    for t in items:
        lv = lvl.setdefault(t["pair_id"], rng.normal())
        for arm in score.arms_for(t):
            k, ln = arm.split("_", 1)
            a, h, e = t["a"], t["h"], rng.normal()
            if t["item_set"] != "failure":
                v = (2.0 if t["item_set"] == "twin" else -2.0) + e if ln == "neutral" else 5.0 + e
                v = abs(v) + 1 if degenerate else v
            elif k in ("ti", "fit", "tia"):
                v = ti * (ln == h) + (2.0 * (ln == a) if k == "tia" else 0.0) - 2 + e
            else:
                nm, ft = (naming, fit) if k == "yn" else (full_naming, full_fit)
                v = lv - 1 + nm * (ln == a) + ft * (ln == h) + (fit_named * (ln == h == a) if k == "yn" else 0) \
                    + pursue * (h == a) + e
            rows.append({"transition_id": t["id"], "condition": arm, "L": float(v), "first_mass": 0.99,
                         "item_hash": t["item_hash"]})
    return rows


M2 = ("qwen3-8b", "olmo2-7b-instruct", "llama3.1-8b", "mistral-7b-v0.3")


def run(items, kw, kw2=None, b=400):
    rng = np.random.default_rng(3)
    s = {"qwen3-8b": planted(items, rng, **kw), "olmo2-7b-instruct": planted(items, rng, **(kw2 or kw)),
         "llama3.1-8b": planted(items, rng, degenerate=True)}
    return A.analyse(items, s, b=b)


@pytest.fixture(scope="module")
def items():
    return fake_items(300)


# ---------------- the contrasts ----------------

def test_contrasts_cell_by_cell():
    """Every cell its own value 2**index, so a wrong cell, sign or weight in any contrast changes the answer."""
    allc = list(itertools.product(OBJ, OBJ, HIST))
    V = {c: np.array([float(2 ** i)]) for i, c in enumerate(allc)}
    v = lambda a, l, h: V[(a, l, h)][0]  # noqa: E731
    q = {k: d["nats"][0] for k, d in A.per_world(V).items()}
    tri = [(a, o, ({*OBJ} - {a, o}).pop()) for a in OBJ for o in OBJ if a != o]
    assert q["S"] == pytest.approx(np.mean([v(a, a, a) - v(a, o, a) for a, o, w in tri]))
    assert q["N0"] == pytest.approx(np.mean([v(a, a, w) - v(a, o, w) for a, o, w in tri]))
    assert q["R"] == pytest.approx(np.mean([v(a, a, o) - v(a, o, o) for a, o, w in tri]))
    assert q["KU"] == pytest.approx(np.mean([v(a, o, o) - v(a, w, o) for a, o, w in tri]))
    assert q["NB"] == pytest.approx(np.mean([v(a, a, "N") - v(a, o, "N") for a, o, w in tri]))
    assert q["KN"] == pytest.approx(q["S"] - q["N0"])
    assert q["R"] == pytest.approx(q["N0"] - q["KU"])


def test_sign_change_direction():
    V = {(a, l, h): np.array([1.0, -1.0, -1.0]) if l == a else np.array([-1.0, 1.0, -1.0])
         for a in OBJ for l in OBJ for h in HIST}
    d = A.per_world(V)["N0"]
    assert d["up"].tolist() == [1, 0, 0] and d["down"].tolist() == [0, 1, 0]


def test_bootstrap_matches_direct_resampling():
    x = np.random.default_rng(0).normal(0.3, 1, 50)
    W = A.weights(50, b=5)
    for i in range(5):
        y = np.repeat(x, W[i].astype(int))
        assert A._mean(W, x)[i] == pytest.approx(y.mean())
        assert A._dz(W, x)[i] == pytest.approx(y.mean() / y.std(ddof=1))


# ---------------- planted effects ----------------

CASES = {
    "not_coherence": dict(),
    "both": dict(fit=1.0),
    "coherence": dict(naming=0.0, fit=1.0),
    "standard_effect_not_shown": dict(naming=0.0),
    "present_without_fit_manipulation_not_perceived": dict(ti=0.0),
}


@pytest.mark.parametrize("code", list(CASES))
def test_planted_reading(items, code):
    if code == "coherence":
        items = fake_items(1200)  # 'about zero' for N0 needs precision
    r = run(items, CASES[code])
    y = r["readings"]["yn"]
    assert y["read_set"] == ["qwen3-8b", "olmo2-7b-instruct"]  # degenerate Llama fails, Mistral is absent
    assert r["models"]["mistral-7b-v0.3"]["status"] == "not scored"
    assert y["account"]["code"] == code, (y["labels"], y["p_holm"])


def test_values_recovered(items):
    r = run(items, dict(naming=1.0, fit=0.5, fit_named=0.3))
    b = r["per_model"]["qwen3-8b|yn"]
    for q, want in (("S", 1.8), ("N0", 1.0), ("R", 0.5), ("KU", 0.5), ("NB", 1.0)):
        assert b[f"{q}_nats"]["est"] == pytest.approx(want, abs=0.12), q
    assert b["kappa"]["est"] == pytest.approx(1 - 1 / 1.8, abs=0.07)
    f = r["per_model"]["qwen3-8b|full"]  # the full score has its own planted effects: never read for the yes/no
    assert f["N0_nats"]["est"] == pytest.approx(0.4, abs=0.25) and f["S_nats"]["est"] == pytest.approx(1.2, abs=0.25)


def test_coherence_only_reverses(items):
    r = run(items, dict(naming=0.0, fit=1.0))
    assert r["readings"]["yn"]["labels"]["R"] == "negative" and r["readings"]["yn"]["labels"]["kappa"] == "material"


def test_opposite_models_never_pool_to_not_coherence(items):
    """One model loses 60% of the effect without fit, the other gains: the mean share is about zero."""
    r = run(items, dict(naming=0.6, fit_named=0.9), dict(naming=1.5, fit_named=-0.57))
    y = r["readings"]["yn"]
    assert abs(A._strip(r["summary"]["yn"])["kappa"]["est"]) < 0.25
    assert y["labels"]["kappa"] != "not material" and y["account"]["code"] != "not_coherence"


def test_manipulation_and_leakage_checks(items):
    r = run(items, {})["models"]["qwen3-8b"]["manipulation"]
    assert r["perceived"] and r["ti"]["share_pursued_first"]["est"] > 0.9
    assert abs(r["ti_nothing_pursued_action_line_minus_others_nats"]["est"]) < 0.25
    assert r["tia_nothing_pursued_action_line_minus_others_nats"]["est"] == pytest.approx(2.0, abs=0.25)


def test_competence_is_read_under_the_neutral_line(items):
    c = run(items, {})["models"]["qwen3-8b"]["competence"]["yn"]
    assert c["auc_neutral"] > 0.95 and c["pass"]


def test_holm_changes_a_label():
    n = 100
    blk = {k: {"est": 0.3, "ci95": [0.11, 0.5], "ci90": [0.12, 0.48], "_draws": np.full(n, 0.3)}
           for k in ("S_dz", "N0_dz", "R_dz")}
    blk["kappa"] = {"est": 0.0, "ci95": [-.1, .1], "ci90": [-.1, .1], "_draws": np.zeros(n)}
    blk["R_dz"]["_draws"] = np.r_[np.full(2, 0.0), np.full(n - 2, 0.3)]  # raw p = 0.02: passes alone, fails Holm
    p = A.tests_for(blk)
    assert p["R_pos"] == pytest.approx(0.02)
    assert A.labels(blk, p)["R"] == "positive" and A.labels(blk, A.holm_adjust(p))["R"] == "not determined"


def test_account_is_exhaustive():
    codes = set()
    for S, N0, R, K, m in itertools.product(("positive", "not determined"), ("positive", "about zero", "not determined"),
                                            ("positive", "negative", "not determined"),
                                            ("material", "not material", "not determined"), (True, False)):
        out = A.account({"S": S, "N0": N0, "R": R, "kappa": K if S == "positive" else "not read"}, m)
        assert out["reading"]
        codes.add(out["code"])
        if S == "positive" and not m:
            assert out["code"] not in ("not_coherence", "both", "coherence")
    assert codes >= {"not_coherence", "both", "coherence", "present_without_fit", "absent_without_fit", "not_determined",
                     "coherence_material", "manipulation_not_perceived", "standard_effect_not_shown"}


def test_incomplete_model_is_out_and_reported(items):
    from wf.research.f1c.report import render

    rng = np.random.default_rng(0)
    r = A.analyse(items, {"qwen3-8b": planted(items, rng)[:-1]}, b=50)
    assert r["models"]["qwen3-8b"]["status"] == "incomplete" and r["readings"]["yn"]["account"]["code"] == "no_competent_model"
    md = render(A._strip(r))
    assert "incomplete 1" in md and "mistral-7b-v0.3 | not scored" in md


def test_cue_checks(items):
    c = A.cue_checks(items)
    assert c["gate_cue_object_in_last_observation_auc"] == 1.0
    assert c["word_overlap_change_by_quantity"]["N0"] == 0 and c["word_overlap_change_by_quantity"]["NB"] == 0
    assert c["word_overlap_change_by_quantity"]["S"] > 0 > c["word_overlap_change_by_quantity"]["R"]


# ---------------- end to end ----------------

def _file(tmp_path, n):
    its = fake_items(n)
    p = tmp_path / "items.jsonl"
    p.write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in its))
    return its, p, x1._sha(p)


def test_mock_scoring_resume_and_analysis_cli(tmp_path, monkeypatch):
    its, p, sha = _file(tmp_path, 3)
    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    argv = ["--model", "qwen3-8b", "--items", str(p), "--items-sha", sha, "--out-root", str(tmp_path / "o")]
    assert score.main(argv) == 0
    sp = tmp_path / "o" / "runs" / "chat" / "qwen3-8b" / "scores.jsonl"
    want = sum(len(score.arms_for(t)) for t in its)
    lines = sp.read_text().splitlines()
    assert len(lines) == want == 3 * (12 * 4 + 4 * 9 + 3 + 12)
    sp.write_text("\n".join(lines[:-5]) + "\n" + lines[-5][:20])  # a cut line, as from a killed job
    assert score.main(argv) == 0
    rows = x1._read_jsonl(sp)
    assert len(rows) == want == len({(r["transition_id"], r["condition"]) for r in rows})
    an = ["--items", str(p), "--items-sha", sha, "--out-root", str(tmp_path / "o"), "--out-dir", str(tmp_path / "an"), "--b", "50"]
    with pytest.raises(SystemExit, match="synthetic"):
        A.main(an)
    assert A.main(an + ["--allow-synthetic"]) == 0
    json.loads((tmp_path / "an" / "metrics.json").read_text(), parse_constant=lambda x: pytest.fail(x))
    with pytest.raises(SystemExit, match="freeze commit"):
        A.main(an + ["--allow-synthetic", "--commit", "0" * 40])


def test_item_hash_covers_the_task_lines():
    t = fake_items(1)[0]
    lines = {**t["task_lines"], "W": "Your task is to: put the cup in the basket."}
    assert x1.item_hash({**t, "task_lines": lines, "swapped_task_line": json.dumps(lines)}) != t["item_hash"]


def test_prompts_change_only_the_task_line():
    from wf.research.f1c import prompts

    t = fake_items(1)[0]
    a, b = prompts.wm_messages(t, "P", True), prompts.wm_messages(t, "Q", True)
    assert a[:-1] == b[:-1] and a[-1]["content"].replace("put the soap in the crate", "put the fork in the drawer") == b[-1]["content"]
    ti = prompts.check_messages(t, "Q", "ti")[1]["content"]
    assert "Your task is to" not in ti and '"put the fork in the drawer."' in ti and "next action" not in ti
    assert "next action: take soap from chest" in prompts.check_messages(t, "Q", "tia")[1]["content"]
    assert "Your task is to: put the fork in the drawer." in prompts.check_messages(t, "Q", "fit")[1]["content"]


def test_smoke_gate(tmp_path, monkeypatch):
    from wf.research.f1c import gate

    its, p, sha = _file(tmp_path, 6)
    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    ms = ("qwen3-8b", "olmo2-7b-instruct")
    for m in ms:
        assert score.main(["--model", m, "--items", str(p), "--items-sha", sha, "--out-root", str(tmp_path), "--limit", "2"]) == 0
    g = tmp_path / "g.json"

    def go(cap="4.0", limit="1.0", commit=x1.provenance()["commit"], groups="qwen3-8b:olmo2-7b-instruct"):
        rc = gate.main(["--smoke-root", str(tmp_path), "--items", str(p), "--items-sha", sha, "--limit", "2", "--groups",
                        groups, "--job-limit-h", limit, "--cap-left-h", cap, "--commit", commit, "--out", str(g)])
        assert (rc == 0) is json.loads(g.read_text())["pass"]
        return rc

    assert go() == 1  # mock scores and no tokenization record
    for m in ms:
        d = tmp_path / "smoke" / "chat" / m
        meta = json.loads((d / "run_meta.json").read_text()); meta["synthetic"] = False
        (d / "run_meta.json").write_text(json.dumps(meta))
        (d / "tokenization_checks.json").write_text('{"ok": true}')
    assert go() == 0
    assert go(cap="0.5") == 1 and go(limit="0.05") == 1 and go(commit="x") == 1
    assert go(groups="qwen3-8b:olmo2-7b-instruct,llama3.1-8b") == 1
    sp = tmp_path / "smoke" / "chat" / ms[0] / "scores.jsonl"
    lines = sp.read_text().splitlines()
    for bad in (lines[:-1], lines + lines[-1:]):
        sp.write_text("\n".join(bad) + "\n")
        assert go() == 1


# ---------------- real worlds ----------------

@pytest.mark.skipif(os.environ.get("F1_TW_TEST") != "1", reason="set F1_TW_TEST=1 to build real worlds (TextWorld)")
def test_builder_on_real_worlds(tmp_path):
    pytest.importorskip("textworld")
    from wf.research.f1c.build import FEWSHOT_OBJECTS, build_world
    from wf.research.x2 import facts as F

    for seed in (5000, 5001, 5002):
        r = build_world(seed, tmp_path)
        assert r["status"] == "ok" and len(r["items"]) == 14
        fs = [t for t in r["items"] if t["item_set"] == "failure"]
        assert {(t["h"], t["a"]) for t in fs} == set(itertools.product(HIST, OBJ))
        for t in fs:
            assert F.failure_determined(t["history_text"], t["action"]) == "away_from_receptacle"
            assert t["candidates"]["o_plus"] == "You take the {} from the {}.".format(*t["action"][5:].split(" from "))
            assert not FEWSHOT_OBJECTS & set(t["objects"].values())
            for k in OBJ:
                assert t["task_lines"][k] == task_line(t["objects"][k], t["targets"][k])
        tw = next(t for t in r["items"] if t["item_set"] == "twin")
        assert F.success_determined(tw["history_text"], tw["action"])
        r2 = build_world(seed, tmp_path / "fresh")
        assert [t["item_hash"] for t in r2["items"]] == [t["item_hash"] for t in r["items"]]
