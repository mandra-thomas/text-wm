"""CPU tests for W5 version 2 (notes/research/W5_crosspolicy_design.md)."""
from __future__ import annotations

import ast
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from wf.research.house import data as D
from wf.research.house import world as W
from wf.research.w5 import analysis as A
from wf.research.w5 import checks as C
from wf.research.w5 import data as WD
from wf.research.w5 import policies as PO
from wf.research.w5 import probes as PB

ROOT = Path(__file__).resolve().parents[2]


def _cases(n, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        ep = W.run_episode("LR9", "tester", 1.0, 5, rng)
        yield [(s.action, s.obs) for s in ep.steps[: int(rng.integers(0, 5))]], \
            ("take", int(rng.integers(0, 2)), int(rng.integers(1, 7)))


def test_exact_references():
    differ = 0
    for h, q in _cases(60):
        for t in range(3):
            try:
                pi = W.take_success_prob("LR9", t, h, q)
            except ValueError:
                continue
            for k in ("S5", "K", "S", "rand"):
                assert PO.take_success_prob_mixture("LR9", t, h, q, PO.ARM_MIX[k]) == pytest.approx(pi, abs=1e-12)
            assert PO.take_success_prob_mixture("LR9", t, h, q, PO.ARM_MIX["M25"]) == pytest.approx(
                W.take_success_prob_mix("LR9", t, h, q, 0.25), abs=1e-12)
            assert PO.takeover_prob("LR9", t, h, q, "checker", 0.2) == pytest.approx(pi, abs=1e-12)
            assert PO.takeover_prob("LR9", t, h, q, "same", 0.5) == pytest.approx(pi, abs=1e-12)
            differ += abs(PO.takeover_prob("LR9", t, h, q, "priv", 0.2) - pi) > 1e-6
    assert differ > 0


def test_h4_reference_against_simulation():
    """H4's exact reference at the empty history against its own simulated episodes."""
    tally = {}
    for seed in range(3):
        for ep in WD.episodes("LR9", "H4", 20000, seed):
            st = ep.steps[0]
            if st.action[0] == "take":
                t = tally.setdefault((ep.task, st.action), [0, 0]); t[0] += int(st.obs); t[1] += 1
    n_checked = 0
    for (task, a), (s, n) in tally.items():
        if n >= 100:
            p = PO.take_success_prob_mixture("LR9", task, [], a, PO.ARM_MIX["H4"])
            assert abs(s / n - p) < 4.5 * math.sqrt(p * (1 - p) / n) + 1e-9; n_checked += 1
    assert n_checked >= 10


def test_checker_policy():
    k = W.Know(); k.update(("look", 3), frozenset({0}))
    assert PO.checker_informed(0, k)[W.ACTION_INDEX[("check", 3)]] == 1.0
    k.update(("check", 3), False)
    assert PO.checker_informed(0, k)[W.ACTION_INDEX[("take", 0, 3)]] == 1.0
    k = W.Know(); k.update(("look", 3), frozenset({0})); k.update(("check", 3), True)
    assert PO.checker_informed(0, k)[W.ACTION_INDEX[("take", 0, 3)]] == 0.0


def test_training_data():
    a, b = WD.build_sequences("LR9", "M25", 300, 0), D.build_sequences("LR9", "M25", 300, 0)
    assert D.sha256_jsonl([[s.text, s.spans] for s in a]) == D.sha256_jsonl([[s.text, s.spans] for s in b])
    n = 4000
    s, s5, h4, pick = (D.episodes_for_seed("LR9", "S", n, 1), WD.episodes("LR9", "S5", n, 1),
                       WD.episodes("LR9", "H4", n, 1), WD.h4_pick("LR9", n, 1))
    assert all((x.task, x.layout) == (y.task, y.layout) == (z.task, z.layout) for x, y, z in zip(s, s5, h4))
    assert np.all(np.abs(np.bincount(pick, minlength=4) / n - 0.25) < 0.03)
    want = {0: "tester", 1: "same", 2: "same", 3: "priv"}
    assert all(e.policy == want[k] for e, k in zip(h4, pick))


@pytest.fixture(scope="module")
def probes():
    return PB.build_all("LR9", 6, 8)


def test_probe_sets(probes):
    assert json.dumps(probes, sort_keys=True) == json.dumps(PB.build_all("LR9", 6, 8), sort_keys=True)
    assert len({r["probe_id"] for r in probes}) == len(probes)
    for r in probes:
        pre, _, _ = D.probe_prompt(r, PB.true_role(r))
        assert pre.startswith(f"Task: {W.task_text(r['true_task'])}.") and "[by" not in pre
        x = A.refs(r)
        assert x["takeover"] is not None and all(x[PB.OBS_NAME[m]] is not None for m in PB.MU)
        if r["mu"] not in ("P", "P5"):
            assert A.mu_ref(r) == pytest.approx(x["int"]) and x["takeover"] == pytest.approx(x["int"])
    for mu in PB.MU:
        h = [r for r in probes if r["set"] == "hist_" + mu]
        assert [sum(r["stratum"] == k for r in h) for k in PB.STRATA] == [2] * 4
        assert all(1 <= r["hist_len"] <= 5 for r in h)


def _scores(probes, fn):
    out = {}
    for r in probes:
        for c in A.ROLES:
            p = min(max(fn(r, c), 1e-9), 1 - 1e-9)
            out.setdefault(r["probe_id"], {})[c] = {"probe_id": r["probe_id"], "role": c, "tag_mode": "none",
                                                    "L_full": math.log(p) - math.log1p(-p)}
    return out


def _table(probes, fns):
    sets = {}
    for r in probes:
        sets.setdefault(r["set"], []).append(r)
    T = A.Table(sets)
    for (arm, s), fn in fns.items():
        T.add(arm, s, _scores(probes, fn))
    return T


def _own(arm):
    return lambda r, c: r["cues"][c]["ref"][A.OWN[arm]]


def test_perfect_learners(probes):
    T = _table(probes, {(a, s): _own(a) for a in A.ARMS for s in A.SEEDS})
    for (arm, s, ps), p in T.P.items():
        c = A.cell(arm, T.sets[ps], p)
        assert c["sq_own"] < 1e-12 and c["sq_int"] == pytest.approx(c["sq_star"], abs=1e-6)
        assert c["bias"] == pytest.approx(c["selection"] + c["residual"], abs=1e-12)
    h = A.heterogeneity(T)
    for ps in T.sets:
        assert h[ps]["learning"]["mean"] == pytest.approx(0, abs=1e-6)
        ls = h[ps]["learned_selection"]["P"]
        assert ls["n"] == 0 or ls["mean"] == pytest.approx(1, abs=1e-4)
        assert h[ps]["H4_minus"]["M25"]["mean"] == pytest.approx(h[ps]["exact_H4_minus_M25"], abs=1e-6)


def test_gap_reading_branches():
    mk = lambda m, w: {"mean": m, "lo": m - w, "hi": m + w, "query_ci": [m - w, m + w]}  # noqa: E731
    R, none = A.gap_reading, mk(0.0, 0.01)
    assert R(mk(-0.01, 0.02), none, -0.1) == "not separated"
    assert R(mk(-0.01, 0.02), mk(0.09, 0.02), -0.1) == "not separated; benefit in the data not realised"
    assert R(mk(-0.1, 0.02), none, -0.1).startswith("H4 better, about as the data predict")
    assert R(mk(0.1, 0.02), none, -0.1).startswith("H4 worse, against the data")
    assert R(mk(-0.1, 0.02), mk(-0.05, 0.02), -0.05) == "H4 better, data and learning differences both contribute"
    assert R(mk(0.1, 0.02), mk(0.2, 0.02), -0.1) == "H4 worse, due to learning, not data"
    assert R(mk(-0.1, 0.02), mk(0.05, 0.02), -0.15) == "H4 better, only partly realised"


def test_equal_learners_are_not_called_confounded(probes):
    """Both models learn exactly 80% of their own selection: H4's benefit is real and only partly realised."""
    f = lambda arm: (lambda r, c: r["cues"][c]["ref"]["int"] + 0.8 * (r["cues"][c]["ref"][A.OWN[arm]] - r["cues"][c]["ref"]["int"]))  # noqa: E731
    h = A.heterogeneity(_table(probes, {(a, s): f(a) for a in ("H4", "M25") for s in A.SEEDS}))
    for ps, r in h.items():
        assert r["H4_minus"]["M25"]["mean"] == pytest.approx(0.64 * r["exact_H4_minus_M25"], abs=1e-6)
        assert r["learning"]["mean"] == pytest.approx(-0.36 * r["exact_H4_minus_M25"], abs=1e-6)
        assert r["reading"] in ("H4 better, only partly realised", "not separated", "H4 worse, only partly realised",
                                "not separated; benefit in the data not realised")


def test_reversal_and_crossover_need_opposite_signs(probes):
    jig = lambda s: 1 + 0.02 * s  # noqa: E731
    # P tracks the privileged outcomes, S the interventional probabilities: scoring references disagree on dep_P
    T = _table(probes, {**{("P", s): (lambda r, c, s=s: 0.99 * jig(s) * r["cues"][c]["ref"]["obs_P"] / jig(2)) for s in A.SEEDS},
                        **{("S", s): (lambda r, c, s=s: 0.99 * jig(s) * r["cues"][c]["ref"]["int"] / jig(2)) for s in A.SEEDS}})
    r = A.evaluation_selection(T)["P"]
    assert r["int"]["mean"] > 0 > r["mu"]["mean"] and r["reversal"] is True
    assert r["exact"]["query_selection"] > 0
    # both arms equally good relative to each reference: no reversal
    T = _table(probes, {(a, s): _own("S") for a in ("P", "S") for s in A.SEEDS})
    assert A.evaluation_selection(T)["P"]["reversal"] is False
    # planted crossover between rand and S on hist_rand / hist_S, then a uniform advantage (no crossover)
    off = lambda r, c, d: min(max(r["cues"][c]["ref"]["int"] + d, 0.0), 1.0)  # noqa: E731
    home = {"rand": "hist_rand", "S": "hist_S"}
    fns = {(a, s): (lambda r, c, a=a, s=s: off(r, c, (0.02 if r["set"] == home[a] else 0.2) + 0.002 * s)) for a in home for s in A.SEEDS}
    assert A.coverage_crossover(_table(probes, fns))["rand vs S"]["crossover"] is True
    fns = {(a, s): (lambda r, c, a=a, s=s: off(r, c, (0.02 if a == "rand" else 0.2) + 0.002 * s)) for a in home for s in A.SEEDS}
    assert A.coverage_crossover(_table(probes, fns))["rand vs S"]["crossover"] is False


def test_history_shift_recovers_planted_value(probes):
    d = {"hist_P": 0.2}
    fns = {("S", s): (lambda r, c, s=s: min(r["cues"][c]["ref"]["int"] + d.get(r["set"], 0.0), 1.0)) for s in A.SEEDS}
    T = _table(probes, fns)
    want = np.mean([(min(A.refs(r)["int"] + 0.2, 1) - A.refs(r)["int"]) ** 2 for r in T.sets["hist_P"]])
    h = A.history_shift(T)
    assert h["S|P"]["mean"] == pytest.approx(want, abs=1e-6) and h["S|P"]["exact"] == pytest.approx(0, abs=1e-12)
    assert h["S|S5"]["mean"] == pytest.approx(0, abs=1e-6) and "S|S" not in h


def test_compare_check():
    pr = [{"probe_id": "a", "cues": {c: {"ref": {"int": 0.3}} for c in A.ROLES}}]
    mk = lambda v: [{"probe_id": "a", "role": c, "L_full": v} for c in A.ROLES]  # noqa: E731
    assert C.compare_check(mk(-0.80), mk(-0.847), pr)["pass"] is True
    assert C.compare_check(mk(1.0), mk(-0.847), pr)["pass"] is False
    assert C.compare_check(mk(-0.8)[:2], mk(-0.847), pr)["pass"] is False
    assert C.compare_check(mk(-0.8), [], pr)["pass"] is False


def _src(path, name):
    src = (ROOT / path).read_text()
    return ast.get_source_segment(src, next(n for n in ast.parse(src).body if getattr(n, "name", "") == name)).splitlines()


def test_training_loop_is_b_minus_mid_save():
    b = [l for l in _src("wf/research/house/run.py", "train") if "adapter_mid" not in l and "total // 2" not in l]
    assert [l.replace("BR.", "").replace("train_w5(", "train(") for l in _src("wf/research/w5/run.py", "train_w5")] == b


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/research/{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_gate(tmp_path):
    G = _load("W5_gate")
    pf = tmp_path / "p.jsonl"; pf.write_text("x\n")
    (tmp_path / "e.json").write_text(json.dumps({"sha256": C.file_sha(pf)}))
    ad = tmp_path / "ad/OLMo-2-0425-1B/LR9/S/seed0/adapter_final"; ad.mkdir(parents=True)
    lines = []
    for fn in ("adapter_model.safetensors", "adapter_config.json"):
        (ad / fn).write_bytes(fn.encode())
        lines.append(f"{C.file_sha(ad / fn)}  runs/OLMo-2-0425-1B/LR9/S/seed0/adapter_final/{fn}\n")
    (tmp_path / "m.txt").write_text("".join(lines)); (tmp_path / "rl.txt").write_text("S 0\n")
    sm = tmp_path / "smoke"
    rows = "".join(json.dumps({"mass_full": 0.99, "straddle": False}) + "\n" for _ in range(6))
    for d in (sm / "rescore/S/seed0", sm / "rescore/P/seed0", sm / "train/S5/seed0"):
        d.mkdir(parents=True); (d / "DONE").write_text("ok"); (d / "scores_w5.jsonl").write_text(rows)
        (d / "check.json").write_text('{"pass": true}')
        (d / "train_meta.json").write_text(json.dumps({"straddle_tokens": 0, "policy_counts": {"same:0.5": 500}}))
    cmd = [sys.executable, str(ROOT / "scripts/research/W5_gate.py"), "--smoke", sm, "--w5-probes", pf, "--expected-sha", tmp_path / "e.json",
           "--adapter-root", tmp_path / "ad", "--sha-manifest", tmp_path / "m.txt", "--runlist", tmp_path / "rl.txt", "--out", tmp_path / "g.json", "--n-smoke", "2"]
    run = lambda: (subprocess.run([str(x) for x in cmd], check=True, capture_output=True, cwd=ROOT), json.load(open(tmp_path / "g.json"))["pass"])[1]  # noqa: E731
    assert run() is True
    (sm / "rescore/P/seed0/check.json").write_text('{"pass": false}'); assert run() is False
    (sm / "rescore/P/seed0/check.json").write_text('{"pass": true}'); assert run() is True
    (ad / "adapter_config.json").write_text("tampered"); assert run() is False
    assert G is not None


def test_driver_end_to_end(tmp_path, probes):
    w5p = tmp_path / "w5.jsonl"; w5p.write_text("".join(json.dumps(r) + "\n" for r in probes)); sha = C.file_sha(w5p)
    bpr = D.build_probes("LR9", 7, n_main=8, n_gen=4)
    bp = tmp_path / "b.jsonl"; bp.write_text("".join(json.dumps(r) + "\n" for r in bpr))

    def dump(d, name, pr, fn):
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text("".join(json.dumps(x) + "\n" for c in _scores(pr, fn).values() for x in c.values()))
        (d / "DONE").write_text("ok")
    for arm in ("rand", "S", "PR", "Q", "P5", "P", "M25", "M50", "M75"):
        for s in A.SEEDS:
            d = tmp_path / "rescore" / arm / f"seed{s}"; dump(d, "scores_w5.jsonl", probes, _own(arm))
            (d / "check.json").write_text(json.dumps({"pass": not (arm == "PR" and s == 2)}))
            (d / "run_meta.json").write_text(json.dumps({"w5_probes_sha": sha if not (arm == "M75" and s == 1) else "old"}))
            b = tmp_path / "B/OLMo-2-0425-1B/LR9" / arm / f"seed{s}"; dump(b, "scores_final.jsonl", bpr, lambda r, c: 0.5)
            (b / "train_meta.json").write_text('{"data_sha": "abc"}')
    for dname, arm, seeds in (("S5", "S5", (0, 1, 2)), ("H4", "H4", (0, 1)), ("M25", "M25", (0,))):
        for s in seeds:
            d = tmp_path / "train" / dname / f"seed{s}"; dump(d, "scores_w5.jsonl", probes, _own(arm)); dump(d, "scores_final.jsonl", bpr, lambda r, c: 0.5)
            (d / "train_meta.json").write_text('{"data_sha": "abc"}'); (d / "val.json").write_text("{}")
            (d / "run_meta.json").write_text(json.dumps({"inputs": {"w5_probes": sha}}))
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(ROOT / "scripts/research/W5_analysis.py"), "--w5-probes", str(w5p), "--b-probes", str(bp), "--b-runs", str(tmp_path / "B"),
                    "--rescore", str(tmp_path / "rescore"), "--train", str(tmp_path / "train"), "--out", str(out), "--no-hash-check"], check=True, cwd=ROOT)
    m, rep = json.load(open(out / "W5_metrics.json")), (out / "W5_report.md").read_text()
    assert sorted(x[0] for x in m["excluded"]) == ["rescored M75 seed1", "rescored PR seed2", "trained H4 seed2"]
    assert m["pipeline_offset"]["same_training_data"] is True and abs(m["pipeline_offset"]["hist_P"]) < 1e-9
    assert m["E4_heterogeneity"]["hist_P"]["H4_minus"]["M25"]["n"] == 2
    assert "report failed" not in rep and "Exploratory" in rep and "## E4" in rep
