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


def planted(items, rng, naming=1.0, fit=0.0, fit_named=0.0, pursue=0.7, ti=3.0, fitq=3.0, full_naming=0.4, full_fit=0.8,
            degenerate=False):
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
                v = (fitq if k == "fit" else ti) * (ln == h) + (2.0 * (ln == a) if k == "tia" else 0.0) - 2 + e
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
# yes/no effects as (naming, fit, fit_named, naming_own): naming x [l = a], fit x [l = h], fit_named x [l = h = a],
# naming_own x [l = a] when h = a (the same cell as fit_named: kept apart only for reading the cases)

CASES = {
    "not_coherence": dict(),
    "both": dict(fit=1.0),
    "coherence": dict(naming=0.0, fit=1.0),                         # coherence only
    "own_object_adds": dict(fit_named=0.8),                         # salience of the action's object; no line fit
    "own_object_most": dict(naming=0.0, fit_named=1.2),             # plan fit
    "fit_matters_elsewhere": dict(fit=1.2, fit_named=-1.2),         # line fit that does not reach the action's object
    "own_object_lowers": dict(fit_named=-0.5),
    "fit_lowers": dict(fit=-0.5),
    "own_effect_not_shown": dict(naming=0.0),
    "present_manipulation_failed": dict(ti=0.0, fitq=3.0),
    "present_fit_not_judged": dict(fitq=0.0),
}


@pytest.mark.parametrize("code", list(CASES))
def test_planted_reading(items, code):
    r = run(items, CASES[code])
    y = r["readings"]["yn"]
    assert y["read_set"] == ["qwen3-8b", "olmo2-7b-instruct"]  # degenerate Llama fails, Mistral is absent
    assert r["models"]["mistral-7b-v0.3"]["status"] == "not scored"
    assert y["account"]["code"] == code, (y.get("labels"), y.get("p_holm"))


def test_values_recovered(items):
    r = run(items, dict(naming=1.0, fit=0.5, fit_named=0.3))
    b = r["per_model"]["qwen3-8b|yn"]
    for q, want in (("S", 1.8), ("N0", 1.0), ("R", 0.5), ("KU", 0.5), ("NB", 1.0)):
        assert b[f"{q}_nats"]["est"] == pytest.approx(want, abs=0.12), q
    assert b["kappa"]["est"] == pytest.approx(0.8 / 1.8, abs=0.07) and b["phi"]["est"] == pytest.approx(0.5 / 1.8, abs=0.07)
    f = r["per_model"]["qwen3-8b|full"]  # the full score has its own planted effects: never read for the yes/no
    assert f["N0_nats"]["est"] == pytest.approx(0.4, abs=0.25) and f["S_nats"]["est"] == pytest.approx(1.2, abs=0.25)


def test_coherence_only_labels(items):
    l = run(items, dict(naming=0.0, fit=1.0))["readings"]["yn"]["labels"]
    assert l["R"] == "negative" and l["kappa"] == "most" and l["phi"] == "material"


def test_opposite_models_are_flagged(items):
    """One model loses 60% of the effect without fit, the other gains 60%: the mean share is about zero."""
    y = run(items, dict(naming=0.6, fit_named=0.9), dict(naming=1.5, fit_named=-0.57))["readings"]["yn"]
    assert y["labels"]["kappa"] != "not material" and y["account"]["code"] == "models_disagree"


def test_a_model_without_the_effect_is_not_averaged_in(items):
    y = run(items, dict(naming=1.0), dict(naming=0.0))["readings"]["yn"]
    assert y["used"] == ["qwen3-8b"] and y["read_set"] == ["qwen3-8b", "olmo2-7b-instruct"]
    assert y["account"]["code"] == "not_coherence"
    r = run(items, dict(naming=1.0), dict(naming=0.0))  # S still averages both
    both = [r["per_model"][f"{m}|yn"]["S_dz"]["est"] for m in y["read_set"]]
    assert A._strip(r["summary"]["yn"])["S_dz"]["est"] == pytest.approx(np.mean(both))


def test_perception_thresholds(items):
    worlds, W = A.worlds_of(items), A.weights(300, b=100)
    man = lambda **k: A.manipulation(A.values(planted(items, np.random.default_rng(5), **k)), items, worlds, W)  # noqa: E731
    half = man(ti=0.8, fitq=0.8)
    assert 0.4 < half["ti"]["share_pursued_first"]["est"] < 0.7 and not half["perceived"] and not half["fit_judged"]
    rows = [{**r, "first_mass": 0.3} for r in planted(items, np.random.default_rng(5))]
    low = A.manipulation(A.values(rows), items, worlds, W)
    assert low["ti"]["share_pursued_first"]["est"] > 0.9 and not low["perceived"] and not low["fit_judged"]


def test_every_used_model_must_perceive(items):
    assert run(items, {}, dict(ti=0.0))["readings"]["yn"]["account"]["code"] == "present_manipulation_failed"


def test_full_score_uses_its_own_gate(items):
    rng = np.random.default_rng(8)
    rows = [{**r, "L": abs(r["L"]) + 1} if r["transition_id"].endswith(("twin", "mfail")) and r["condition"].startswith("full")
            else r for r in planted(items, rng)]
    y = A.analyse(items, {"qwen3-8b": rows}, b=50)["readings"]
    assert y["yn"]["read_set"] == ["qwen3-8b"] and y["full"]["read_set"] == []


def test_probability_shift_sign():
    V = {(a, l, h): np.array([1.0]) if l == a else np.array([-1.0]) for a in OBJ for l in OBJ for h in HIST}
    assert A.per_world(V)["S"]["prob"][0] == pytest.approx(0.4621, abs=1e-3)


def test_per_model_holm_is_used(monkeypatch, items):
    seen = []
    real = A.holm_adjust
    monkeypatch.setattr(A, "holm_adjust", lambda p: seen.append(len(p)) or real(p))
    run(items, {}, b=50)
    assert 2 * (len(A.SUP_TESTS) + len(A.EQ_TESTS)) in seen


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
    for k in ("kappa", "phi"):
        blk[k] = {"est": 0.0, "ci95": [-.1, .1], "ci90": [-.1, .1], "_draws": np.zeros(n)}
    blk["R_dz"]["_draws"] = np.r_[np.full(2, 0.0), np.full(n - 2, 0.3)]  # raw p = 0.02: passes alone, fails Holm
    p = A.tests_for(blk)
    assert p["R_pos"] == pytest.approx(0.02)
    assert A.labels(blk, p)["R"] == "positive" and A.labels(blk, A.holm_adjust(p))["R"] == "not determined"
    adj = A.holm_adjust(p)
    assert adj["R_pos"] == pytest.approx(0.02 * 6)  # eight superiority tests; S and N0 (p = 0) come first
    assert A.holm_adjust({"a|R_pos": .02, "b|R_pos": .02, "a|kappa_most": .03})["a|kappa_most"] == pytest.approx(.03)


def test_every_member_must_be_inside_for_not_material():
    def blk(k):
        return {**{q: {"est": 1, "ci95": [.9, 1.1], "ci90": [.9, 1.1], "_draws": np.ones(50)} for q in ("S_dz", "N0_dz", "R_dz")},
                **{q: {"est": k, "ci95": [k - .1, k + .1], "ci90": [k - .1, k + .1], "_draws": np.full(50, k)} for q in ("kappa", "phi")}}

    adj = A.holm_adjust(A.tests_for(blk(0.0)))
    assert A.labels(blk(0.0), adj, [blk(0.0), blk(0.1)])["kappa"] == "not material"
    assert A.labels(blk(0.0), adj, [blk(-0.3), blk(0.3)])["kappa"] == "not determined"
    adj = A.holm_adjust(A.tests_for(blk(0.9)))
    assert A.labels(blk(0.9), adj, [blk(0.9), blk(0.9)])["kappa"] == "most"
    assert A.labels(blk(0.9), adj, [blk(0.5), blk(1.3)])["kappa"] == "material"


def test_account_is_exhaustive_and_consistent():
    shares = ("material", "most", "not material", "negative", "not determined")
    codes = set()
    for S, N0, R, K, F, m, j in itertools.product(("positive", "not determined"), ("positive", "not determined"),
                                                  ("positive", "negative", "not determined"), shares, shares, (True, False), (True, False)):
        if F == "most":
            continue
        out = A.account({"S": S, "N0": N0, "R": R, "kappa": K, "phi": F}, m, j)
        codes.add(out["code"])
        if out["code"] == "not_coherence":  # never over evidence of fit, a reversal, or an unperceived manipulation
            assert (S, N0, R, K, F, m, j) == ("positive", "positive", "positive", "not material", "not material", True, True)
        if out["code"] in ("both", "coherence", "fit_contributes", "fit_matters_elsewhere",
                           "fit_shown_share_undetermined"):
            assert F == "material" and m
        if out["code"] == "fit_matters_elsewhere":
            assert K in ("not material", "negative")
    assert codes == set(A.READING)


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
    status = lambda: json.loads((tmp_path / "an" / "metrics.json").read_text())["models"]["qwen3-8b"]["status"]  # noqa: E731
    assert A.main(an) == 0 and "synthetic" in status()
    assert A.main(an + ["--allow-synthetic"]) == 0
    json.loads((tmp_path / "an" / "metrics.json").read_text(), parse_constant=lambda x: pytest.fail(x))
    assert A.main(an + ["--allow-synthetic", "--commit", "0" * 40]) == 0 and "freeze commit" in status()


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
