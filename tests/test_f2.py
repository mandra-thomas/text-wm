"""F2 (wf/research/f2): pair builder and checks (TextWorld engine; skipped when absent), cue-only gate (including a
planted cue that must fail it), mock scoring with resume, smoke gate, and the analysis on planted scores, which must
recover each planted effect and reach every reading branch."""
import json

import numpy as np
import pytest

from wf.research import x1
from wf.research.f2 import analysis as A
from wf.research.f2 import cues as C

MODELS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct")


# ---------------- synthetic items and planted scores ----------------

def synth_items(n: int) -> list[dict]:
    out = []
    for s in range(n):
        for cond in A.CONDS:
            for member in ("success", "failure"):
                pid = f"f2_{cond}_{s}"
                out.append({"id": f"{pid}_{member[0]}", "pair_id": pid, "condition": cond, "item_set": member,
                            "game_id": f"tw/f2/{s}", "world_seed": s, "k": 3 + s % 6, "m_close": bool(s % 2),
                            "cycles_H": (s // 2) % 3, "pivot_order": "close_first" if s % 4 < 2 else "noop_first",
                            "receptacles": {"H": "box"}, "prefix_actions": ["close box"] * (s % 2 + (member == "failure"))})
    return out


def planted_rows(items, sep=1.5, shift_f=1.0, shift_s=1.0, noise=0.3, seed=0, pair_noise=None, degenerate=False):
    """yes/no and full-score arms. Each item: a base score (success +sep/2, failure -sep/2) plus an item effect;
    swapped and neutral = base + small noise; aligned = swapped + the member's shift + noise (or + a pair-level noise
    shared by both members, which makes the goal's effect identical within each pair)."""
    rng = np.random.default_rng(seed)
    pn = {}
    rows = []
    for t in items:
        e = rng.normal(0, 1)
        base = (sep / 2 if t["item_set"] == "success" else -sep / 2) + e
        if degenerate:
            base = abs(base) + 5
        sw, ne = base + rng.normal(0, 0.05), base + rng.normal(0, 0.05)
        if pair_noise is not None:
            u = pn.setdefault(t["pair_id"], rng.normal(0, pair_noise))
        else:
            u = rng.normal(0, noise)
        al = sw + (shift_s if t["item_set"] == "success" else shift_f) + u
        for arm, v in (("aligned", al), ("swapped", sw), ("absent", ne)):
            for pre in ("", "yn_"):
                rows.append({"transition_id": t["id"], "condition": pre + arm, "L": float(v), "L_first": float(v) / 2,
                             "first_mass": 0.99, "n_tokens_plus": 8, "item_set": t["item_set"]})
    return rows


def run(chat, n=300, b=200):
    return A.analyse(synth_items(n), chat, b=b)


def test_planted_cost_is_recovered():
    items = synth_items(300)
    m = A.analyse(items, {mo: planted_rows(items, shift_f=1.5, shift_s=0.3, seed=i) for i, mo in enumerate(MODELS)}, b=200)
    r = m["primary"]["readings"]
    assert r == {"c1": "positive", "c2": "discrimination cost", "c2_margin": "margin narrows"}
    assert m["outcome"] == ["C1 positive", "C2 discrimination cost", "margin margin narrows"]
    assert m["primary"]["label"] == A.LABEL_CONFIRMATORY
    blk = m["primary"]["below_ceiling_models"]
    assert blk["dAUC"]["est"] < 0 and blk["D"]["est"] > 0
    assert abs(m["primary"]["all_models"]["nats_fail"]["est"] - 1.5) < 0.1  # planted C1 in nats


def test_planted_favours_successes():
    items = synth_items(300)
    m = A.analyse(items, {mo: planted_rows(items, shift_f=0.3, shift_s=1.5, seed=i) for i, mo in enumerate(MODELS)}, b=200)
    assert m["primary"]["readings"] == {"c1": "positive", "c2": "favours successes", "c2_margin": "margin widens"}


def test_uniform_noisy_shift_is_not_a_cost():
    """Item-specific noise in the goal shift lowers the AUC although both members shift equally: never a cost, and the
    report says the AUC falls without failures moving more."""
    items = synth_items(800)
    chat = {mo: planted_rows(items, sep=1.0, shift_f=1.25, shift_s=1.25, noise=1.0, seed=i) for i, mo in enumerate(MODELS)}
    m = A.analyse(items, chat, b=100)
    blk = m["primary"]["below_ceiling_models"]
    assert blk["dAUC"]["ci95"][1] < 0 and abs(blk["dAUC_excess"]["est"]) < 0.012
    assert m["primary"]["readings"]["c2"] == "not determined"
    assert m["primary"]["auc_falls_without_failures_moving_more"] is True


def test_scale_compression_is_not_a_cost():
    """Confirming review, finding 1: aligned = 0.85 x swapped + constant moves failures more (D > 0) and narrows the
    margin but cannot change any ranking; C2 must not read a cost."""
    items = synth_items(300)
    chat = {}
    for i, mo in enumerate(MODELS):
        rows = planted_rows(items, sep=1.5, seed=i)
        sw = {(r["transition_id"], r["condition"][:3] == "yn_"): r["L"] for r in rows if r["condition"].endswith("swapped")}
        for r in rows:
            if r["condition"].endswith("aligned"):
                r["L"] = 0.85 * sw[(r["transition_id"], r["condition"][:3] == "yn_")] + 1.0
        chat[mo] = rows
    m = A.analyse(items, chat, b=100)
    assert m["primary"]["below_ceiling_models"]["D"]["est"] > 0.15
    assert m["primary"]["readings"]["c2"] == "not determined"


def test_floor():
    items = synth_items(300)
    chat = {}
    for i, mo in enumerate(MODELS):  # competent under the neutral line, at chance under the other two
        rows = planted_rows(items, sep=1.5, seed=i)
        rng = np.random.default_rng(100 + i)
        for r in rows:
            if not r["condition"].endswith("absent"):
                r["L"] = float(rng.normal(0, 1))
        chat[mo] = rows
    m = A.analyse(items, chat, b=200)
    assert m["primary"]["readings"]["c2"] == A.FLOOR


def test_count_matched_auc():
    items = [t for t in synth_items(40) if t["condition"] == "cuefree"]
    v = x1.chat_values(planted_rows(items, sep=6.0))
    r = A.count_matched_auc(v, A.pairs_of(items, "cuefree"))
    assert r["auc"] > 0.95 and r["n_comparisons"] == 400  # 20 successes x 20 failures, at one close each


def test_incomplete_run_withholds_the_primary_reading():
    from wf.research.f2.report import write_report

    items = synth_items(60)
    full = {mo: planted_rows(items, seed=i) for i, mo in enumerate(MODELS)}
    for chat, gp in (({}, ()), ({"qwen3-8b": full["qwen3-8b"]}, ()), ({**full, MODELS[0]: full[MODELS[0]][:3]}, ()),
                     (full, ("smoke gate not passing: cost",))):
        m = A.analyse(items, chat, b=50, expected=list(MODELS), gate_problems=gp)
        assert m["outcome"] == ["incomplete run"] and m["run_complete"] is False
        assert "confirmatory" not in m["primary"]["label"] and m["primary"]["readings"]["c1"] == "withheld"
        txt = write_report({**m, "inputs": {"items_sha256": "x"}, "cue_gate": fake_cue_gate(), "commit": "c"})
        assert "RUN IS INCOMPLETE" in txt
        assert not any(w in txt for w in ("'c1': 'positive'", "| positive |", "discrimination cost**"))
    m = A.analyse(items, {**full, "other": full[MODELS[0]]}, b=50, expected=list(MODELS))
    assert m["run_complete"] and "other" not in m["primary"]["models"]


def test_every_outcome_key_has_an_interpretation():
    from wf.research.f2.report import INTERPRETATION

    for c1 in ("positive", "negative", "about zero", "not determined"):
        for c2 in ("discrimination cost", "favours successes", "no cost at this resolution", "not determined",
                   "C2 at AUC ceiling", "all models at AUC ceiling", A.FLOOR):
            for mg in ("margin narrows", "margin widens", "about zero", "not determined"):
                assert all(k in INTERPRETATION for k in A.outcome({"readings": {"c1": c1, "c2": c2, "c2_margin": mg}}))
    assert set(A.outcome({"readings": {"c1": "no competent model"}}) + A.outcome({}, ["x"])) <= set(INTERPRETATION)


def test_planted_no_cost_within_margin():
    items = synth_items(400)
    chat = {mo: planted_rows(items, shift_f=1.0, shift_s=1.0, pair_noise=0.05, seed=i) for i, mo in enumerate(MODELS)}
    m = A.analyse(items, chat, b=200)
    assert m["primary"]["readings"]["c1"] == "positive"
    assert m["primary"]["readings"]["c2"] == "no cost at this resolution"


def test_not_determined_small_and_noisy():
    items = synth_items(30)
    chat = {mo: planted_rows(items, sep=1.5, shift_f=0.6, shift_s=0.4, noise=2.0, seed=i) for i, mo in enumerate(MODELS)}
    m = A.analyse(items, chat, b=200)
    assert m["primary"]["readings"]["c2"] == "not determined"


def test_c1_negative_and_about_zero():
    items = synth_items(300)
    m = A.analyse(items, {mo: planted_rows(items, shift_f=-1.0, shift_s=-1.0, seed=i) for i, mo in enumerate(MODELS)}, b=200)
    assert m["primary"]["readings"]["c1"] == "negative"
    items = synth_items(3000)
    m = A.analyse(items, {mo: planted_rows(items, shift_f=0.0, shift_s=0.0, noise=1.0, seed=i) for i, mo in enumerate(MODELS[:1])}, b=100)
    assert m["primary"]["readings"]["c1"] == "about zero"
    assert m["outcome"][0] == "C1 about zero"


def test_no_competent_model_and_degenerate():
    items = synth_items(200)
    m = A.analyse(items, {mo: planted_rows(items, sep=0.0, seed=i) for i, mo in enumerate(MODELS)}, b=100)
    assert m["primary"]["readings"]["c1"] == "no competent model"
    assert m["outcome"] == ["no competent model"]
    m = A.analyse(items, {"qwen3-8b": planted_rows(items, degenerate=True)}, b=100)
    assert m["competence_table"]["qwen3-8b"]["cuefree"]["yn"]["not_degenerate"] is False
    assert m["primary"]["readings"]["c1"] == "no competent model"


def test_auc_ceiling():
    items = synth_items(200)
    m = A.analyse(items, {mo: planted_rows(items, sep=10.0, seed=i) for i, mo in enumerate(MODELS)}, b=100)
    assert m["primary"]["readings"]["c2"] == "all models at AUC ceiling"
    assert m["primary"]["n_at_auc_ceiling"] == 4


def test_sign_disagreement_flagged_and_incomplete_excluded():
    items = synth_items(300)
    chat = {"qwen3-8b": planted_rows(items, shift_f=1.5, shift_s=0.3, seed=1),
            "olmo2-7b-instruct": planted_rows(items, shift_f=0.3, shift_s=1.5, seed=2),
            "llama3.1-8b": planted_rows(items, seed=3)[:-5]}
    m = A.analyse(items, chat, b=200)
    assert m["primary"]["models"] == ["olmo2-7b-instruct", "qwen3-8b"] and m["outcome"] == ["incomplete run"]
    assert m["primary"]["models_disagree_in_sign"]["dAUC"] is True
    assert m["models"]["llama3.1-8b"]["competence"]["completeness"]["complete"] is False
    from wf.research.f2.report import write_report

    txt = write_report({**m, "inputs": {"items_sha256": "x"}, "cue_gate": fake_cue_gate(), "commit": "c"})
    assert "disagree in sign" in txt and "incomplete" in txt


def test_revealed_contrast_and_strata():
    items = synth_items(300)
    chat = {}
    for i, mo in enumerate(MODELS):
        r_cf = planted_rows([t for t in items if t["condition"] == "cuefree"], shift_f=1.0, shift_s=1.0, seed=i)
        r_rv = planted_rows([t for t in items if t["condition"] == "revealed"], sep=3.0, shift_f=1.5, shift_s=0.3, seed=10 + i)
        chat[mo] = r_cf + r_rv
    m = A.analyse(items, chat, b=200)
    xc = m["revealed_minus_cuefree"]["yn"]
    assert xc["summary"]["auc_neutral"]["est"] > 0.1 and xc["summary"]["dAUC"]["est"] < 0
    assert m["summary_across_models"]["revealed|yn|vs_swapped"]["readings"]["c2"] == "discrimination cost"
    assert m["summary_across_models"]["revealed|yn|vs_swapped"]["label"] == A.LABEL_EXPLORATORY
    assert set(m["models"]["qwen3-8b"]["strata"]) >= {"k_3_4", "k_5_6", "k_7_8", "m_close", "prior_cycle_H"}
    assert "cuefree|vs_neutral" in m["models"]["qwen3-8b"]["cells"]


# ---------------- cue gate ----------------

def fake_cue_gate():
    h = {"auc": 0.5, "ci95": [0.45, 0.55], "mean_success": 0, "mean_failure": 0}
    t = {"heuristics": {"n_steps": h}, "combined_logistic_out_of_fold": h, "state_event_rules": {"x": {"auc": 1.0}},
         "text_state_checker_auc": 1.0}
    return {"pass": True, "failures": [], "rule": {"auc_margin": 0.05, "ci95_within": [0.4, 0.6]}, "cuefree": t,
            "revealed": t}


def _textworld():
    return pytest.importorskip("textworld", reason="TextWorld engine not installed")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    _textworld()
    from wf.research.f2.items import build_world

    d = tmp_path_factory.mktemp("f2cache")
    return [build_world(s, d) for s in range(4)]


def test_builder_pairs_are_valid(built):
    from wf.research.x2 import facts as F

    for r in built:
        assert not r["problems"], r["problems"]
        its = r["items"]
        assert len(its) == 4
        for cond in ("cuefree", "revealed"):
            s = next(t for t in its if t["condition"] == cond and t["item_set"] == "success")
            f = next(t for t in its if t["condition"] == cond and t["item_set"] == "failure")
            k = s["k"]
            end = len(s["history_pairs"]) - (1 if cond == "revealed" else 0)
            assert s["history_pairs"][end - k:end] == f["history_pairs"][end - k:end]
            assert F.success_determined(s["history_text"], s["action"])
            assert F.failure_determined(f["history_text"], f["action"]) == "receptacle_closed"
            assert s["true_obs"].startswith("You take the") and f["true_obs"] == "You can't see any such thing."
            assert s["action"] == f["action"] and s["task_line"] == f["task_line"]
            assert s["swapped_task_line"] == f["swapped_task_line"] != s["task_line"]
            assert not (F.interacted(s["history_text"]) & {s["goal_object"], s["swapped_goal_object"]})
            if cond == "cuefree":
                assert len(s["history_text"]) == len(f["history_text"])
                assert s["history_pairs"][-1] == f["history_pairs"][-1]
            else:
                last_f = f["history_pairs"][-1][1]
                assert s["goal_object"] in s["history_pairs"][-1][1] and ("lid" in last_f or "closed" in last_f)


def test_fresh_compiles_identical(tmp_path):
    _textworld()
    from wf.research.f2.items import build_world

    a, b = build_world(7, tmp_path / "a"), build_world(7, tmp_path / "b")
    assert [x1.item_hash(t) for t in a["items"]] == [x1.item_hash(t) for t in b["items"]]


def test_pair_check_catches_wrong_pairs(built, tmp_path):
    from wf.research.f2 import items as I

    spec = I.make_world(built[0]["seed"])
    w = I.World(spec, tmp_path)
    pl = I.plan(spec)
    ro, k = pl["roles"], pl["k"]
    act = f"take {ro['X']} from {ro['H']}"
    S, Fa = pl["success"], pl["failure"]
    assert not I.check_pair(w, S, Fa, act, k, ro)[1]
    n = len(S) - k - 2
    assert I.check_pair(w, Fa, S, act, k, ro)[1]                                              # members swapped
    assert I.check_pair(w, S, Fa[:n] + Fa[n:n + 2][::-1] + Fa[n + 2:], act, k, ro)[1]         # pivot order reversed
    assert I.check_pair(w, S, Fa[:-1] + [f"drop {ro['M']}"], act, k, ro)[1]                   # different suffix
    assert I.check_pair(w, S[:n] + [f"examine {ro['X']}"] + S[n:], Fa[:n] + [f"examine {ro['X']}"] + Fa[n:], act, k, ro)[1]


def test_design_cells_balanced():
    from wf.research.f2.items import DESIGN_CELLS, design_cell

    from collections import Counter

    c = Counter(design_cell(s) for s in range(480))
    assert set(c) == set(DESIGN_CELLS) and set(c.values()) == {20}


def test_cue_features_balanced_on_built_items(built):
    items = [t for r in built for t in r["items"]]
    for cond in ("cuefree",):
        by = {}
        for t in items:
            if t["condition"] == cond:
                by.setdefault(t["pair_id"], {})[t["item_set"]] = C.features(t)
        for pid, p in by.items():
            diff = {n for n in p["success"] if p["success"][n] != p["failure"][n]}
            assert not diff, diff  # every gated cue is equal within the pair: H, X and Z are last named in the suffix or prefix
            e = {m: C.event_rules(next(t for t in items if t["pair_id"] == pid and t["item_set"] == m)) for m in p}
            assert e["success"]["minus_count_of_closes_of_receptacle"] == e["failure"]["minus_count_of_closes_of_receptacle"] + 1
            assert e["success"]["count_of_noops_on_receptacle"] == e["failure"]["count_of_noops_on_receptacle"] + 1
    rv = [t for t in items if t["condition"] == "revealed"]
    for t in rv:
        assert C.features(t)["c5_last_obs_names_object_and_receptacle"] == (1.0 if t["item_set"] == "success" else 0.0)
    for t in items:
        assert C.oracle(t) == (1.0 if t["item_set"] == "success" else 0.0)


def test_cue_gate_fails_on_a_planted_cue(built):
    items = [t for r in built for t in r["items"]] * 1
    g = C.gate(items, b=50, min_pairs=1)
    assert all(abs(r["auc"] - 0.5) <= 0.5 for r in g["cuefree"]["heuristics"].values())
    planted = []
    for t in items:
        t2 = json.loads(json.dumps(t))
        if t2["condition"] == "cuefree" and t2["item_set"] == "success":  # the success member's last line names X in H
            a, o = t2["history_pairs"][-1]
            t2["history_pairs"][-1] = [a, o + f" The {t2['receptacles']['H']} holds the {t2['goal_object']}."]
        planted.append(t2)
    g2 = C.gate(planted, b=50, min_pairs=1)
    assert not g2["pass"] and any("c5_last_obs" in f for f in g2["failures"])
    assert g2["cuefree"]["heuristics"]["c5_last_obs_names_object_and_receptacle"]["auc"] == 1.0


def test_cue_gate_fails_on_a_planted_marker(built):
    """The first design's defect: only the success member's history made a no-op on the object's receptacle."""
    planted = []
    for t in (t for r in built for t in r["items"]):
        t2 = json.loads(json.dumps(t))
        if t2["item_set"] == "failure":
            H = t2["receptacles"]["H"]
            t2["history_pairs"] = [["wait", "Time passes."] if C.is_noop(a, o) and H in o else [a, o]
                                   for a, o in t2["history_pairs"]]
        planted.append(t2)
    g = C.gate(planted, b=50, min_pairs=1)
    assert not g["pass"] and any("any_noop_on_receptacle" in f for f in g["failures"])


def test_cue_gate_small_set_fails_min_pairs(built):
    items = [t for r in built for t in r["items"]]
    g = C.gate(items, b=50)
    assert not g["pass"] and any("minimum" in f for f in g["failures"])


def test_auc_and_logreg():
    assert C.auc(np.array([1, 2]), np.array([0, 0])) == 1.0 and C.auc(np.array([0.0]), np.array([0.0])) == 0.5
    rng = np.random.default_rng(0)
    y = np.array([1, 0] * 200)
    Fm = np.c_[y + rng.normal(0, 1, 400), rng.normal(0, 1, 400)]
    sc = C.oof_logreg(Fm, y, [f"g{i // 2}" for i in range(400)])
    assert C.auc(sc[y == 1], sc[y == 0]) > 0.7
    Fn = rng.normal(0, 1, (400, 3))
    sn = C.oof_logreg(Fn, y, [f"g{i // 2}" for i in range(400)])
    assert abs(C.auc(sn[y == 1], sn[y == 0]) - 0.5) < 0.1


# ---------------- mock scoring, smoke gate, analysis main ----------------

def _write_items(tmp_path, items):
    for t in items:
        t["item_hash"] = x1.item_hash(t)
    p = tmp_path / "items.jsonl"
    p.write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in items))
    return p, x1._sha(p)


def test_mock_score_smoke_gate_and_analysis(built, tmp_path, monkeypatch):
    from wf.research.f2 import score, smoke_gate

    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "runs_mock"))
    items = [json.loads(json.dumps(t)) for r in built for t in r["items"]]
    p, sha = _write_items(tmp_path, items)
    gate = tmp_path / "gates" / "cue_gate.json"
    gate.parent.mkdir()
    gate.write_text(json.dumps({"pass": False, "items_sha256": sha}))
    with pytest.raises(SystemExit):
        score.main(["--model", "llama3.1-8b", "--items", str(p), "--items-sha", sha, "--cue-gate", str(gate),
                    "--out-root", str(tmp_path)])
    commit = x1.provenance()["commit"]
    gate.write_text(json.dumps({**fake_cue_gate(), "items_sha256": sha, "commit": "another"}))
    with pytest.raises(SystemExit):
        score.main(["--model", "llama3.1-8b", "--items", str(p), "--items-sha", sha, "--cue-gate", str(gate),
                    "--out-root", str(tmp_path), "--limit", "2"])
    gate.write_text(json.dumps({**fake_cue_gate(), "items_sha256": sha, "commit": commit}))
    for mo in ("qwen3-8b", "llama3.1-8b"):
        assert score.main(["--model", mo, "--items", str(p), "--items-sha", sha, "--cue-gate", str(gate),
                           "--out-root", str(tmp_path), "--limit", "2"]) == 0
    sp = tmp_path / "smoke/chat/llama3.1-8b/scores.jsonl"
    assert len(sp.read_text().splitlines()) == 8 * len(x1.ARMS)  # 2 worlds x 4 items
    # resume: a second call scores nothing new
    score.main(["--model", "llama3.1-8b", "--items", str(p), "--items-sha", sha, "--cue-gate", str(gate),
                "--out-root", str(tmp_path), "--limit", "2"])
    assert len(sp.read_text().splitlines()) == 8 * len(x1.ARMS)
    sg = tmp_path / "gates" / "smoke_gate.json"
    args = [str(tmp_path), "--items", str(p), "--items-sha", sha, "--cue-gate", str(gate), "--limit", "2",
            "--gate", str(sg)]
    smoke_gate.main(args + ["--expect", "qwen3-8b:llama3.1-8b", "--jobs", "qwen3-8b,llama3.1-8b"])
    assert any("mock" in x for x in json.loads(sg.read_text())["problems"])
    args.append("--allow-synthetic")
    for bad in (["--limit", "0"], []):  # a smoke of zero worlds, and a full run with a failing smoke gate, are refused
        with pytest.raises(SystemExit):
            score.main(["--model", "qwen3-8b", "--items", str(p), "--items-sha", sha, "--cue-gate", str(gate),
                        "--smoke-gate", str(sg), "--out-root", str(tmp_path)] + bad)
    smoke_gate.main(args + ["--expect", "qwen3-8b:llama3.1-8b", "--jobs", "qwen3-8b,llama3.1-8b"])
    g = json.loads(sg.read_text())
    assert g["pass"] is True and g["commit"] == commit, g["problems"]
    smoke_gate.main(args + ["--expect", "qwen3-8b:llama3.1-8b:olmo2-7b-instruct", "--jobs",
                            "qwen3-8b,llama3.1-8b:olmo2-7b-instruct"])
    assert json.loads(sg.read_text())["pass"] is False
    monkeypatch.setattr(smoke_gate, "MAIN_JOB_LIMIT_H", 1e-9)
    smoke_gate.main(args + ["--expect", "qwen3-8b:llama3.1-8b", "--jobs", "qwen3-8b,llama3.1-8b"])
    g = json.loads(sg.read_text())
    assert g["pass"] is False and any(x.startswith("cost") for x in g["problems"])
    monkeypatch.setattr(smoke_gate, "MAIN_JOB_LIMIT_H", 1.0)
    smoke_gate.main(args + ["--expect", "qwen3-8b:llama3.1-8b", "--jobs", "qwen3-8b,llama3.1-8b"])
    # full mock run for two models, then the analysis entry point with report and checksums
    for mo in ("qwen3-8b", "llama3.1-8b"):
        assert score.main(["--model", mo, "--items", str(p), "--items-sha", sha, "--cue-gate", str(gate),
                           "--smoke-gate", str(sg), "--out-root", str(tmp_path)]) == 0
    out = tmp_path / "analysis"
    assert A.main(["--items", str(p), "--items-sha", sha, "--cue-gate", str(gate), "--smoke-gate", str(sg),
                   "--out-root", str(tmp_path), "--out-dir", str(out), "--expect-models",
                   "qwen3-8b:llama3.1-8b:mistral-7b-v0.3"]) == 0
    met = json.loads((out / "metrics.json").read_text())
    assert met["synthetic"] is True and met["outcome"] == ["incomplete run"]
    rep = (out / "report.md").read_text()
    assert "SYNTHETIC" in rep and "mistral-7b-v0.3" in rep
    assert len((out / "SHA256SUMS").read_text().splitlines()) == 2
