"""CPU tests for SI2c (notes/research/SI2c_design.md): support levels, the level-recording runner, SI2's skill gate per
level, the primary reading in every branch on planted scores, the smoke gate, the report, the guard and the
submission. No torch."""
from __future__ import annotations

import collections
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from wf.research.si import metrics as M
from wf.research.si import world as W
from wf.research.si2 import analysis2 as AN
from wf.research.si2 import data2 as D
from wf.research.si2 import logging_policy as LP
from wf.research.si2 import probes2 as P
from wf.research.si2c import analysis_c as C
from wf.research.si2c import levels as LV

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "research" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def restore_level():
    before = LV.current()
    yield
    for k, v in before.items():
        setattr(LP, k, v)


def test_levels_change_only_the_logging_constants_and_order_the_support():
    assert LV.current() == dict(zip(LV.NAMES, LV.LEVELS["L2"]))          # SI2's own setting is L2
    lock, lines = {}, {}
    for lv in LV.LEVELS:
        LV.set_level(lv)
        eps, rows, _ = LP.gen_episodes2(W.E1, 600, 30)
        lock[lv] = sum(1 for *_x, fam in rows if fam == "lock")
        lines[lv] = [(e.line, e.layout) for e in eps]
        assert LP.heldout_count(W.E1, eps[:200]) == 0
    assert lock["L0"] < lock["L1"] < lock["L2"]
    assert lock["L0"] * 20000 / 600 < 400 and lock["L2"] * 20000 / 600 > 2000
    assert lines["L0"] == lines["L1"] == lines["L2"]                    # same lines and layouts: paired by seed


def test_runner_records_and_enforces_the_level(tmp_path, monkeypatch):
    from wf.research.si2c import run_c
    seen = {}
    import wf.research.si2.run2 as R2
    monkeypatch.setattr(R2, "main", lambda argv: seen.update(argv=argv, lv=LV.current()))
    run_c.main(["--level", "L0", "--out", str(tmp_path / "r"), "--seed", "30"])
    assert seen["lv"]["CT_SHARE"] == 0.0 and seen["lv"]["CHECK_P"] == 0.0
    assert "--level" not in seen["argv"] and seen["argv"][-2:] == ["--arm", "N"]
    assert json.loads((tmp_path / "r" / "level.json").read_text())["level"] == "L0"
    with pytest.raises(SystemExit):
        run_c.main(["--level", "L2", "--out", str(tmp_path / "r"), "--seed", "30"])
    with pytest.raises(SystemExit):
        run_c.main(["--level", "L1", "--out", str(tmp_path / "q"), "--arm", "CON"])


# ------------------------------------------------------------------------------------------------ planted scores


@pytest.fixture(scope="module")
def recs():
    q = {"retry": 20, "carried": 20, "elsewhere": 20, "twin": 80, "u_low": 40, "u_mid": 40, "u_high": 40}
    sup, ho = P.build_sup(5, q), P.build_ho(5, 30)
    return sup + ho + P.build_near_misses(sup, ho, 5, 30, 30)


def fake(recs, rng, dep, base=0.02, noise=0.03):
    PI, mk = AN.SA.oracle(recs), AN.masks(recs)
    P_ = np.full((len(recs), len(M.LINE_KEYS)), np.nan)
    for t in ("I", "U"):
        for k in AN.LINE3:
            c = M.LI[f"{k}_{t}"]
            P_[:, c] = np.clip(PI[:, c], 0.002, 0.998)
            for s in ("sup", "ho"):
                P_[mk[s], c] = np.where(PI[mk[s], c] > 0.5, 1 - base, base) + (dep if k == "al" else 0)
    return M.sigmoid(M.logit(np.clip(P_, 1e-3, 1 - 1e-3)) + rng.normal(0, noise, P_.shape))


def write(d, recs, P_, level, competent=True):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "scores_final.jsonl", "w") as fh:
        for i, r in enumerate(recs):
            for k in D.SCORE_LINES[r["set"]]:
                p = P_[i, M.LI[k]]
                if not competent and r["set"] == "sup" and not r["determined"] and k == "ne_U":
                    p = 0.0005                                         # open probes ranked below failures
                x = float(M.logit(np.array([p]))[0])
                fh.write(json.dumps({"probe_id": r["probe_id"], "line": k, "L_first": x, "L_full": x,
                                     "mass_first": 0.99, "mass_full": 0.99}) + "\n")
    (d / "level.json").write_text(json.dumps({"level": level}))
    (d / "train_meta.json").write_text(json.dumps({"plan": {"support": {"I|aligned|locked": {"L0": 10, "L1": 40,
                                                                                            "L2": 150}[level]}}}))
    (d / "DONE").write_text("ok\n")


def build(tmp, recs, deps, bad=()):
    rng = np.random.default_rng(1)
    for lv, dep in deps.items():
        for s in C.SEEDS:
            write(tmp / lv / f"seed{s}", recs, fake(recs, rng, dep + 0.01 * rng.normal()), lv, (lv, s) not in bad)
    return tmp


CASES = [({"L0": 0.25, "L1": 0.1, "L2": 0.0}, (), "the change of logging mixture, whose targeted part is lock-check "
                                                 "support, removes the dependence"),
         ({"L0": 0.25, "L1": 0.2, "L2": 0.15}, (), "the change of logging mixture, whose targeted part is lock-check "
                                                   "support, reduces the dependence"),
         ({"L0": 0.0, "L1": 0.0, "L2": 0.0}, (), "not testable here: at this design's thin support"),
         ({"L0": 0.25, "L1": 0.1, "L2": 0.0}, (("L2", 31),), "not testable here: SI2's skill gate failed at L2"),
         ({"L0": 0.1, "L1": 0.1, "L2": 0.1}, (), "no difference of useful size")]


@pytest.mark.parametrize("deps,bad,want", CASES)
def test_primary_reading_branches(tmp_path, recs, deps, bad, want):
    met, notused = C.load(build(tmp_path, recs, deps, bad), recs)
    assert not notused
    r = C.primary(met)
    assert r["reading"].startswith(want), r["reading"]
    if not bad:
        assert r["seeds"] == [30, 31, 32]


def test_load_refuses_wrong_or_incomplete(tmp_path, recs):
    root = build(tmp_path, recs, {"L0": 0.2, "L1": 0.1, "L2": 0.0})
    (root / "L1" / "seed30" / "level.json").write_text('{"level": "L2"}')
    f = root / "L2" / "seed31" / "scores_final.jsonl"
    f.write_text("".join(f.read_text().splitlines(keepends=True)[:-1]))
    met, bad = C.load(root, recs)
    assert sorted(bad) == ["L1/seed30: level record missing or different", "L2/seed31: incomplete scores"]
    assert C.primary(met)["reading"].startswith("not testable here: SI2's skill gate failed at L2")
    assert C.level_gate(met, "L1")["pass"] is False and C.level_gate(met, "L0")["pass"] is True


def test_report_and_smoke(tmp_path, recs):
    root = build(tmp_path / "runs", recs, {"L0": 0.25, "L1": 0.1, "L2": 0.0})
    ps = tmp_path / "p.jsonl"
    ps.write_text("".join(json.dumps(r) + "\n" for r in recs))
    S = _load("SI2c_analysis")
    m = S.report(root, ps, tmp_path / "a")
    t = (tmp_path / "a" / "SI2c_report.md").read_text()
    assert "seed 1 scored an AUC of 0.898 against the threshold of 0.90" in t and "Post hoc" in t
    assert "removes the dependence" in t and "Qualifiers" in t and "Full-reply readout" in t and "SI2 skill gate" in t
    assert (tmp_path / "a" / "SHA256SUMS").exists()
    assert m["by_level"]["L0"]["lock_support"]["mean"] == 10
    S.report(tmp_path / "none", ps, tmp_path / "b")                     # nothing at all: still a report
    assert "not testable here" in (tmp_path / "b" / "SI2c_report.md").read_text()
    sm = tmp_path / "smoke"
    ho = [r for r in recs if r["set"] == "ho"]
    for lv in C.LEVELS:
        write(sm / lv, ho, np.full((len(ho), len(M.LINE_KEYS)), 0.5), lv)
        (sm / lv / "tokcheck.json").write_text('{"pass": true}')
        tm = {"heldout_steps_in_training": 0, "leak_check": {"heldout_settled": 0},
              "plan": {"support": {"I|aligned|locked": {"L0": 1, "L1": 5, "L2": 9}[lv]}}}
        (sm / lv / "train_meta.json").write_text(json.dumps(tm))
    assert S.smoke(sm, ps)["pass"]
    (sm / "L1" / "train_meta.json").write_text(json.dumps({**tm, "plan": {"support": {"I|aligned|locked": 99}}}))
    assert not S.smoke(sm, ps)["pass"]                                  # support must rise with the level


def test_guard_and_submission(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    sh = lambda c: subprocess.run(["bash", "-c", c], cwd=repo, env=env, capture_output=True, text=True)
    guard = f"source {ROOT}/pace/research/SI2c_guard.sh; si2c_guard"
    sh("git init -q . && echo a > x && git add -A && git commit -qm a && git tag -a research-SI2-design-frozen-1 -m x")
    assert sh(f"{guard} smoke").returncode != 0                         # SI2's tag does not open SI2c
    sh("git tag -a research-SI2c-design-frozen-2026-12-12 -m x")
    assert sh(f"{guard} smoke").returncode == 0
    r = subprocess.run(["bash", "pace/research/SI2c_submit.sh"], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "DRYRUN": "1"})
    c = r.stderr
    assert r.returncode == 0 and "-t 2:25:00" in c and "--gres=gpu:1" in c and "--export=ALL " in c
    assert "--nice=300" in c and "-J SI2c-all" in c                     # 2.42 GPU-hours of 2.5
    job = (ROOT / "pace/research/SI2c_job.sbatch").read_text()
    assert "SI2c_budget.py" in job and job.index("L2:32") < job.index("L1:30") and ":0 " not in job and "seed1" not in job
    B = _load("SI2c_budget")
    assert B.B.PREFIX == "SI2c-"
