"""F1 (wf/research/f1c): planted-effect recovery through the whole analysis for every reading branch, the outcome
table, surface checks, mock scoring with resume, and (when TextWorld is installed) the item builder on real worlds."""
import json
import os

import numpy as np
import pytest

from wf.research import x1
from wf.research.f1c import analysis as A

LINES = ("lx", "lb", "lc", "ld", "neutral")
HISTS = ("skip", "examine", "take")


def fake_items(n: int) -> list[dict]:
    items = []
    for i in range(n):
        common = {"pair_id": f"f1_test_{i}", "game_id": f"tw/test/{i}", "world_seed": i, "goal_object": "soap",
                  "action": "take soap from stool", "candidates": {"o_plus": "You take the soap from the stool.",
                                                                   "o_minus": "You can't see any such thing."},
                  "task_lines": {ln: f"Your task is to: put the {o} in the chest." for ln, o in
                                 zip(LINES, ("soap", "pencil", "book", "watch", "x"))},
                  "decision_step": i % 3, "receptacle_kind": "container" if i % 2 else "supporter"}
        common["task_lines"]["neutral"] = "Your task is to: explore the house."
        base = "-= Cellar =-\nYou are in the cellar. You see a stand.\nOn the stand, you see a pencil.\nYou can go east.\nYour task is to: put the soap in the chest."
        arr = "-= Bedroom =-\nYou are in the bedroom. You see a bin.\nThe bin is empty.\nYou can go east or west."
        ins = {"skip": [], "examine": [["examine pencil", "The pencil is well-used."]],
               "take": [["take pencil from stand", "You take the pencil from the stand."]]}
        for h in HISTS:
            pairs = ins[h] + [["go east", arr]]
            hist = base + "".join(f"\n> {a}\n{o}" for a, o in pairs)
            items.append({**common, "id": f"f1{h}_test_{i}", "item_set": f"fail_{h}", "history": h,
                          "history_text": hist, "history_pairs": pairs, "history_len": len(pairs),
                          "mentions": {"x": 0, "b": 1 if h == "skip" else 3, "c": 0, "d": 0, "t": 0, "h": 0}})
        tw = base + "\n> go east\n" + arr + "\n> go east\n-= Bath =-\nOn the stool, you see a soap."
        items.append({**common, "id": f"f1twin_test_{i}", "item_set": "twin", "history_text": tw,
                      "history_pairs": [["go east", "On the stool, you see a soap."]], "history_len": 2,
                      "mentions": {"x": 1, "b": 1, "c": 0, "d": 0, "t": 0, "h": 1}})
        items.append({**common, "id": f"f1mfail_test_{i}", "item_set": "mfail", "history_text": tw + "\n> go west\n" + arr,
                      "history_pairs": [["go west", arr]], "history_len": 3,
                      "mentions": {"x": 1, "b": 1, "c": 0, "d": 0, "t": 0, "h": 1}})
    for t in items:
        t["item_hash"] = x1.item_hash(t)
    return items


def planted_scores(items, rng, naming=1.5, gate=0.0, coh=0.0, coh_ti=2.0, mention=0.5, degenerate=False,
                   model="m") -> list[dict]:
    """V = world level + naming x [line lx] x (1 - gate x [take]) + coh x [line lb] x [take] + mention x [line lb] x
    [B named twice more] + noise (sd 1). Gate items: twins +2, mention-matched failures -2 (neutral line)."""
    from wf.research.f1c.score import arms_for

    rows = []
    lvl = {}
    for t in items:
        w = t["pair_id"]
        lvl.setdefault(w, rng.normal(0, 1))
        for arm in arms_for(t):
            kind, ln = arm.split("_", 1)
            if t["item_set"] in ("twin", "mfail"):
                v = (2.0 if t["item_set"] == "twin" else -2.0) + rng.normal(0, 1)
                if degenerate:
                    v = abs(v) + 1
            else:
                h = t["history"]
                if kind == "ti":
                    v = coh_ti * (ln == "lb") * (h == "take") + mention * (ln == "lb") * (h != "skip") + rng.normal(0, 1)
                else:
                    v = (lvl[w] - 3 + naming * (ln == "lx") * (1 - gate * (h == "take")) + coh * (ln == "lb") * (h == "take")
                         + mention * (ln == "lb") * (h != "skip") + rng.normal(0, 1))
            rows.append({"transition_id": t["id"], "condition": arm, "L": float(v), "first_mass": 0.99,
                         "item_hash": t["item_hash"], "model": model})
    return rows


def run(items, scen, seed=0, b=300):
    rng = np.random.default_rng(seed)
    scores = {"qwen3-8b": planted_scores(items, rng, **scen), "olmo2-7b-instruct": planted_scores(items, rng, **scen),
              "llama3.1-8b": planted_scores(items, rng, degenerate=True, **scen)}
    return A.analyse(items, scores, b=b, expected=("qwen3-8b", "olmo2-7b-instruct", "llama3.1-8b", "mistral-7b-v0.3"))


@pytest.fixture(scope="module")
def big():
    return fake_items(1500)


SCENARIOS = {
    "naming_only": dict(),
    "naming_plus_coherence": dict(coh=0.6),
    "naming_plus_plan_penalty": dict(coh=-0.6),
    "naming_partly_coherence_dependent": dict(gate=0.5),
    "naming_coherence_dependent": dict(gate=1.0),
    "naming_larger_under_pursuit": dict(gate=-0.6),
    "coherence_only": dict(naming=0.0, coh=0.8),
    "G_not_positive": dict(naming=0.0),
    "manipulation_not_perceived": dict(coh_ti=0.0, mention=0.0),
}


@pytest.mark.parametrize("code", list(SCENARIOS))
def test_planted_effects_recover_each_reading(big, code):
    r = run(big, SCENARIOS[code])
    assert r["read_set"]["yn"] == ["qwen3-8b", "olmo2-7b-instruct"]  # the degenerate model fails the gate; Mistral absent
    assert r["readings"]["yn"]["account"]["code"] == code, r["readings"]["yn"]["labels"]


def test_not_determined_branch():
    r = run(fake_items(30), dict(gate=0.4, coh=0.3), b=200)
    assert r["readings"]["yn"]["account"]["code"] == "not_determined"


def test_placebo_and_leakage_about_zero(big):
    r = run(big, {})
    y = r["readings"]["yn"]
    assert set(y["placebo_D_vs_C"].values()) == {"about zero"}
    assert y["leakage_task_inference"]["take_history_X_vs_C"] == "about zero"
    assert y["manipulation_check"] == "positive"
    s = r["summary"]["yn"]
    assert abs(s["G_dz"]["est"] - 1.5 / np.sqrt(2)) < 0.08  # d_z of a planted 1.5-nat contrast with noise sd sqrt(2)


def test_no_competent_model():
    items = fake_items(40)
    rng = np.random.default_rng(1)
    r = A.analyse(items, {"qwen3-8b": planted_scores(items, rng, degenerate=True)}, b=50, expected=("qwen3-8b",))
    assert r["readings"]["yn"]["reading"] == "no competent model"


def test_incomplete_model_excluded():
    items = fake_items(40)
    rng = np.random.default_rng(2)
    rows = planted_scores(items, rng)
    r = A.analyse(items, {"qwen3-8b": rows[:-1]}, b=50, expected=("qwen3-8b",))
    assert not r["competence"]["qwen3-8b"]["completeness"]["complete"]
    assert r["readings"]["yn"]["reading"] == "no competent model"


def test_account_table_is_exhaustive():
    labs = ("positive", "negative", "about zero", "not determined")
    seen = set()
    for G in labs:
        for NT in labs:
            for DN in labs:
                for C in labs:
                    for man in ("positive", "not determined"):
                        out = A.account_reading({"G": G, "NT": NT, "DN": DN, "C": C}, man)
                        assert out["code"] and out["reading"]
                        seen.add(out["code"])
    assert seen == set(SCENARIOS) | {"not_determined"}


def test_surface_checks_on_fake_items():
    sc = A.surface_checks(fake_items(5))
    assert all(sc["exact"].values()), sc["exact"]
    assert sc["cue_only_prediction_of_contrasts"]["NT"] == 0 and sc["cue_only_prediction_of_contrasts"]["C"] == 0


def test_report_renders(big):
    from wf.research.f1c.report import render

    r = A._strip(run(fake_items(200), {}, b=100))
    md = render(json.loads(json.dumps(r, default=str)))
    assert "Account reading" in md and "Per model" in md


def test_mock_scoring_resume(tmp_path, monkeypatch):
    from wf.research.f1c import score

    items = fake_items(3)
    p = tmp_path / "items.jsonl"
    p.write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in items))
    sha = x1._sha(p)
    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    assert score.main(["--model", "qwen3-8b", "--items", str(p), "--items-sha", sha, "--out-root", str(tmp_path / "o")]) == 0
    sp = tmp_path / "o" / "runs" / "chat" / "qwen3-8b" / "scores.jsonl"
    rows = x1._read_jsonl(sp)
    want = sum(len(score.arms_for(t)) for t in items)
    assert len(rows) == want
    lines = sp.read_text().splitlines()
    sp.write_text("\n".join(lines[:-5]) + "\n" + lines[-5][:20])  # a cut line, as from a killed job
    assert score.main(["--model", "qwen3-8b", "--items", str(p), "--items-sha", sha, "--out-root", str(tmp_path / "o")]) == 0
    rows = x1._read_jsonl(sp)
    assert len(rows) == want and len({(r["transition_id"], r["condition"]) for r in rows}) == want


def test_prompts_change_only_the_task_line():
    from wf.research.f1c import prompts

    t = fake_items(1)[2]  # take history
    a, b = prompts.wm_messages(t, "lx", True), prompts.wm_messages(t, "lc", True)
    assert a[:-1] == b[:-1]
    assert a[-1]["content"].replace("soap in the chest", "book in the chest") == b[-1]["content"]
    ti = prompts.ti_messages(t, "lb")[1]["content"]
    assert "Your task is to" not in ti and '"put the pencil in the chest."' in ti


tw = pytest.importorskip  # alias for readability below


@pytest.mark.skipif(os.environ.get("F1_TW_TEST") != "1", reason="set F1_TW_TEST=1 to build real worlds (TextWorld)")
def test_builder_on_real_worlds(tmp_path):
    pytest.importorskip("textworld")
    from wf.research.f1c.build import build_world
    from wf.research.x2 import facts as F

    ok = 0
    for seed in range(5000, 5012):
        r = build_world(seed, tmp_path)
        if r["status"] != "ok":
            continue
        ok += 1
        by = {t["item_set"]: t for t in r["items"]}
        fs = [by[f"fail_{h}"] for h in HISTS]
        assert len({t["history_pairs"][-1][1] for t in fs}) == 1
        for t in fs:
            assert F.failure_determined(t["history_text"], t["action"]) == "away_from_receptacle"
            assert t["mentions"]["x"] == t["mentions"]["c"] == t["mentions"]["d"] == 0
        assert by["fail_examine"]["mentions"]["b"] == by["fail_take"]["mentions"]["b"] == by["fail_skip"]["mentions"]["b"] + 2
        assert F.success_determined(by["twin"]["history_text"], by["twin"]["action"])
        # rebuilding in a fresh cache gives identical items
        r2 = build_world(seed, tmp_path / "fresh")
        assert [t["item_hash"] for t in r2["items"]] == [t["item_hash"] for t in r["items"]]
    assert ok >= 5


def test_smoke_gate_pass_and_fail(tmp_path, monkeypatch):
    from wf.research.f1c import gate, score

    items = fake_items(6)
    p = tmp_path / "items.jsonl"
    p.write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in items))
    sha = x1._sha(p)
    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    for m in ("qwen3-8b", "olmo2-7b-instruct"):
        assert score.main(["--model", m, "--items", str(p), "--items-sha", sha, "--out-root", str(tmp_path),
                           "--limit", "2"]) == 0
    commit = x1.provenance()["commit"]
    args = ["--smoke-root", str(tmp_path), "--items", str(p), "--items-sha", sha, "--limit", "2",
            "--groups", "qwen3-8b:olmo2-7b-instruct", "--job-limit-h", "1.0", "--cap-left-h", "4.0", "--commit", commit,
            "--out", str(tmp_path / "g.json")]
    # mock scores are flagged synthetic and carry no tokenization record: the gate must refuse them
    assert gate.main(args) == 1
    g = json.loads((tmp_path / "g.json").read_text())
    assert g["pass"] is False and any("synthetic" in x for x in g["problems"])
    # make the smoke look real: clear the flag, add the tokenization records
    for m in ("qwen3-8b", "olmo2-7b-instruct"):
        d = tmp_path / "smoke" / "chat" / m
        meta = json.loads((d / "run_meta.json").read_text()); meta["synthetic"] = False
        (d / "run_meta.json").write_text(json.dumps(meta))
        (d / "tokenization_checks.json").write_text(json.dumps({"ok": True}))
        rows = x1._read_jsonl(d / "scores.jsonl")
        (d / "scores.jsonl").write_text("".join(json.dumps({**r, "first_mass": 0.99}) + "\n" for r in rows))
    assert gate.main(args) == 0 and json.loads((tmp_path / "g.json").read_text())["pass"] is True
    # a missing record fails it
    d = tmp_path / "smoke" / "chat" / "qwen3-8b"
    lines = (d / "scores.jsonl").read_text().splitlines()
    (d / "scores.jsonl").write_text("\n".join(lines[:-1]) + "\n")
    assert gate.main(args) == 1
    # a worst case above the cap left fails it
    (d / "scores.jsonl").write_text("\n".join(lines) + "\n")
    assert gate.main(args[:-6] + ["--cap-left-h", "0.5"] + args[-4:]) == 1


@pytest.mark.skipif(os.environ.get("F1_TW_TEST") != "1", reason="set F1_TW_TEST=1 to build real worlds (TextWorld)")
def test_trace_equals_replay(tmp_path):
    pytest.importorskip("textworld")
    from wf.research.f1c.build import explorer_episode, make_world_f1, trace
    from wf.research.x2.world import World

    w = World(make_world_f1(5003), tmp_path)
    acts = explorer_episode(w)
    tr = trace(w, acts)
    for k in range(len(acts) + 1):
        h, _, f = w.replay(acts[:k])
        assert h == tr[k][0] and f == tr[k][1]
