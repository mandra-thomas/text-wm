"""CSA part 2: scorer, gates and mock (CPU only)."""
from __future__ import annotations

import json
import math

import pytest

from wf.research.csa import gate as GT
from wf.research.csa import gen as G
from wf.research.csa import mock as M
from wf.research.csa import params as PR
from wf.research.csa import score as SC


@pytest.fixture()
def params(tmp_path, monkeypatch):
    monkeypatch.setenv(PR.TEST_ENV, "1")
    p = tmp_path / "CSA_parameters.md"
    p.write_text("FIXTURE\n- `CARD_80GB`: `H100`\n- `QUEUE_ORDER`: `gemma4-31b-it, qwen3-8b, qwen3.5-9b`\n")
    return PR.load(p)


def _dev_scores(truth=None):
    be = M.MockBackend(truth)
    be.token_gate([])
    stamp = {"model": "qwen3-8b", "run_id": "r", "device": be.device}
    recs, g3 = [], []
    for f in G.families("dev"):
        u = SC.score_family(be, f.fid, stamp, True)
        recs += u["records"]
        g3 += u["g3"]
    return recs, g3


def test_g3_selection_count_and_gt_records():
    assert sum(len(SC.g3_selection(G.family_records(f.fid))) for f in G.families("dev")) == 2816
    assert all(len(SC.g3_selection(G.family_records(f.fid))) == 44 for f in G.families("dev")[:3])


def test_gates_by_value_and_blind_to_goal_keys():
    recs, g3 = _dev_scores()
    gt = {"ok": True}
    g = GT.compute(recs, g3, gt)
    assert g["G0"] and g["G1"] and g["G2"] and g["G3"] and g["GC"] and g["readout_ok"]
    # noiseless planted slope 0.5 on exact log-odds: R+_dev = 0.5 * 2 ln 9 exactly
    r0, g30 = _dev_scores(M.Truth(noise_sd=0.0))
    g0 = GT.compute(r0, g30, gt)
    assert g0["GC_detail"]["est"] == pytest.approx(0.5 * 2 * math.log(9), abs=1e-9)
    assert g0["margin_nats"] == pytest.approx(0.2 * math.log(9), abs=1e-9)
    # the gates read only READ_FIELDS: removing every other field changes nothing
    slim = [{k: r[k] for k in GT.READ_FIELDS if k in r} for r in recs]
    assert GT.compute(slim, g3, gt)["GC_detail"] == g["GC_detail"]
    # a goal-bearing record stops the computation
    conf = SC.score_family(M.MockBackend(), "conf-000", {"model": "m", "run_id": "r", "device": "d"}, False)
    gn = [r for r in conf["records"] if r["arm"] == "GN"][:1]
    with pytest.raises(SystemExit):
        GT.compute(recs + gn, g3, gt)
    # planted failures
    bad = GT.compute(recs, [dict(x, valid=False) for x in g3], gt)
    assert not bad["G3"] and not bad["readout_ok"]
    assert not GT.compute([dict(r, mass=0.3) for r in recs], g3, gt)["G0"]
    flat, _ = _dev_scores(M.Truth(slope=0.0))
    assert not GT.compute(flat, g3, gt)["GC"]


def test_check_pair_rejects_bad_values():
    with pytest.raises(SystemExit):
        SC.check_pair("x", math.nan, -1.0)
    with pytest.raises(SystemExit):
        SC.check_pair("x", 0.01, -1.0)
    with pytest.raises(SystemExit):
        SC.check_pair("x", math.log(0.7), math.log(0.6))
    assert SC.check_pair("x", -0.1, -3.0) == (-0.1, -3.0)


def test_exit_code_pinned():
    assert SC.EXIT_STOPPED == 3


def test_mock_end_to_end_with_stop_kill_and_resume(tmp_path, params):
    out = tmp_path / "scores" / "qwen3-8b"
    SC.reset_stop()
    assert SC.run(M.MockBackend(), "qwen3-8b", out, params, "smoke", {"revision": "x"}) == 0
    sm = json.loads((out / "smoke" / "smoke.json").read_text())
    assert sm["counts"] == {"code": 100864, "nl": 2816, "g3": 2816}
    # main: a clean stop -> exit 3, files consistent
    be = M.MockBackend(stop_after=400)
    assert SC.run(be, "qwen3-8b", out, params, "main", {"revision": "x"}) == SC.EXIT_STOPPED
    SC.reset_stop()
    n1 = len(list((out / "dev" / "fam").glob("*.json")))
    assert 1 <= n1 < 64 and not (out / "gates.json").exists()
    # a kill mid-family leaves no partial family file
    with pytest.raises(KeyboardInterrupt):
        SC.run(M.MockBackend(fail_after=500), "qwen3-8b", out, params, "main", {"revision": "x"})
    assert not list((out / "dev" / "fam").glob("*.tmp"))
    # another device is refused on resume
    with pytest.raises(SystemExit):
        SC.run(M.MockBackend(device="OTHER"), "qwen3-8b", out, params, "main", {"revision": "x"})
    be = M.MockBackend()
    assert SC.run(be, "qwen3-8b", out, params, "main", {"revision": "x"}) == 0
    # gates before any goal-bearing prompt: the first GN call comes after every dev arm
    first_gn = be.seen_arms.index("GN")
    assert set(be.seen_arms[:first_gn]) <= set(G.DEV_ARMS) and set(be.seen_arms[:first_gn]) & set(G.DEV_ARMS)
    gates = json.loads((out / "gates.json").read_text())
    assert gates["readout_ok"] and gates["GC"]
    conf = SC.read_jsonl(out / "conf" / "scores.jsonl")
    assert len(conf) == 88064 + 2304
    r = conf[0]
    assert "system" not in r and r["l"] == pytest.approx(r["lp_succ"] - r["lp_fail"])
    assert r["mass"] == pytest.approx(math.exp(r["lp_succ"]) + math.exp(r["lp_fail"]))
    assert len({x["run_id"] for x in conf}) == 1
    # a changed prompt is refused on resume
    p = out / "conf" / "fam" / "conf-005.json"
    u = json.loads(p.read_text())
    u["unit_hash"] = "0" * 64
    p.write_text(json.dumps(u))
    (out / "conf" / "DONE.json").unlink()
    with pytest.raises(SystemExit, match="different prompts"):
        SC.run(M.MockBackend(), "qwen3-8b", out, params, "main", {"revision": "x"})


def test_tokenization_failure_refuses_and_marks(tmp_path, params):
    out = tmp_path / "scores" / "qwen3-8b"
    with pytest.raises(SC.Refused):
        SC.run(M.MockBackend(token_gate_ok=False), "qwen3-8b", out, params, "smoke", {"revision": "x"})
    assert PR.is_refused(PR.status_record(tmp_path / "scores", "qwen3-8b")["status"])
    with pytest.raises(SystemExit, match="refused"):
        SC.run(M.MockBackend(), "qwen3-8b", out, params, "smoke", {"revision": "x"})


# ---------------------------------------------------------------- gate.py equals the reference gates()
GATE_KEYS_EQ = ("G0", "G0_mass_median", "G1", "G1_detail", "G2", "G2_detail", "GC", "GC_detail", "margin_nats",
                "margin_weight", "readout_ok")


def _gate_fixtures():
    """(name, dev rows, G3 rows, GT record) over planted mock truths, passing and failing each gate."""
    base, g3 = _dev_scores()
    nf, g3nf = _dev_scores(M.Truth(slope=0.05, extra=lambda r: 1.5 * (r["m1"] - 0.5) + 0.7 * (r["m2"] - 0.5)))
    flat, g3f = _dev_scores(M.Truth(slope=0.0))
    ok = {"ok": True}
    return [("noisy", base, g3, ok), ("name_follower", nf, g3nf, ok), ("flat", flat, g3f, ok),
            ("low_mass", [dict(r, mass=0.3) for r in base], g3, ok),
            ("g3_fail", base, [dict(x, valid=i % 5 != 0) for i, x in enumerate(g3)], ok),
            ("gt_fail", base, g3, {"ok": False})]


def _ref_gates_module():
    import importlib.util
    import os
    import sys
    from pathlib import Path
    d = os.environ.get("CSA_REFERENCE_DIR")
    if not d:
        return None
    sys.path.insert(0, d)
    try:
        mods = {}
        for name in ("csa_gen", "csa_analysis"):
            spec = importlib.util.spec_from_file_location(name, Path(d) / f"{name}.py")
            m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
            mods[name] = m
        return mods["csa_analysis"]
    finally:
        sys.path.remove(d)


def test_gate_equals_reference_gates_on_fixtures():
    """gate.compute gives exactly the design-time gates() values on the same rows, with GT and G3 passed explicitly:
    against the analysis port (always; itself tested equal to the reference), and against the reference code when
    CSA_REFERENCE_DIR is set. The one intended difference: a missing GT or G3 verdict fails readout_ok here (the
    reference passed None)."""
    from wf.research.csa import analysis as A
    refs = [("port", A.gates)]
    R = _ref_gates_module()
    if R is not None:
        refs.append(("reference", R.gates))
    seen = set()
    for name, rows, g3, gt in _gate_fixtures():
        g = GT.compute(rows, g3, gt)
        seen.add((g["G0"], g["G1"], g["G2"], g["G3"], g["GC"], g["readout_ok"]))
        for rname, fn in refs:
            r = fn(rows, pair_of=G.pair_of(), gt_ok=g["GT"], g3_ok=g["G3"])
            for k in GATE_KEYS_EQ:
                a, b = g[k], r[k]
                if k == "G1_detail":
                    b = {str(x): v for x, v in b.items()}
                assert a == b, (name, rname, k, a, b)
    # the fixtures exercise passing and failing gates
    assert (True, True, True, True, True, True) in seen
    for i in range(6):
        assert any(not s[i] for s in seen), i
    # missing verdicts fail here; the reference would have passed them
    rows, g3, _ = _gate_fixtures()[0][1:4]
    assert not GT.compute(rows, g3, {})["readout_ok"]
    assert A.gates(rows, pair_of=G.pair_of(), gt_ok=None, g3_ok=None)["readout_ok"]


def test_resume_across_deviation_tag_only_when_scoring_code_unchanged(tmp_path, monkeypatch):
    """Review round 1, finding 6: a deviation tag does not block a resume; a change to scoring code does."""
    import shutil
    import subprocess
    if shutil.which("git") is None:
        pytest.skip("git needed")
    repo = tmp_path / "repo"
    (repo / "wf/research/csa").mkdir(parents=True)
    (repo / "pace").mkdir()

    def git(*a):
        return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True,
                              capture_output=True, text=True).stdout.strip()

    def commit(msg, files, tag=None):
        for n, t in files.items():
            (repo / n).write_text(t)
        git("add", "-A"); git("commit", "-qm", msg)
        if tag:
            git("tag", f"research-CSA-competing-sources-{tag}")
        return {"commit": git("rev-parse", "HEAD"), "clean": True, "tag": tag or ""}

    git("init", "-q")
    c0 = commit("base", {"wf/research/csa/score.py": "a\n", "wf/research/csa/analysis.py": "a\n",
                         "pace/CSA_gpu.sbatch": "a\n"}, "params-x")
    monkeypatch.chdir(repo)
    d = tmp_path / "run"
    meta = {"study": "CSA", "model": "qwen3-8b", "run_id": "r1", "commit": c0}
    SC.check_meta(d, meta)
    # a job-script and analysis fix at a deviation tag: the resume is accepted and the history kept
    c1 = commit("fix job", {"pace/CSA_gpu.sbatch": "b\n", "wf/research/csa/analysis.py": "b\n",
                            "wf/research/csa/INTERFACE.md": "doc\n"}, "deviation-1")
    assert SC.commit_change_ok(c0, c1) == (True, "deviation tag, scoring code unchanged")
    assert SC.commit_change_ok(c0, {**c1, "clean": False}) == (False, "dirty checkout")
    SC.check_meta(d, {**meta, "commit": c1})
    rm = json.loads((d / "run_meta.json").read_text())
    assert rm["commit"] == c1 and rm["commit_history"] == [c0, c1]
    # the same change without a deviation tag: refused
    c2 = commit("untagged", {"pace/CSA_gpu.sbatch": "c\n"})
    ok, why = SC.commit_change_ok(c1, c2)
    assert not ok and "deviation tag" in why
    with pytest.raises(SystemExit, match="resume is refused"):
        SC.check_meta(d, {**meta, "commit": c2})
    # a scoring-code change at a deviation tag: refused (a new run folder is needed)
    c3 = commit("fix scorer", {"wf/research/csa/score.py": "b\n"}, "deviation-2")
    ok, why = SC.commit_change_ok(c1, c3)
    assert not ok and "scoring code differs" in why and "wf/research/csa/score.py" in why
    # a commit that does not descend from the saved one: refused
    git("checkout", "-q", c0["commit"]); git("checkout", "-q", "-b", "side")
    c4 = commit("side", {"pace/x": "y\n"}, "deviation-3")
    ok, why = SC.commit_change_ok(c1, c4)
    assert not ok and "ancestor" in why
    # other meta keys still refuse
    with pytest.raises(SystemExit, match="run_id changed"):
        SC.check_meta(d, {**meta, "commit": c1, "run_id": "r2"})
