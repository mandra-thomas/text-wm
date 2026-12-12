"""CPU tests for W6b (notes/research/W6b_design.md, section 8): the added data are what the design says; a planted
learner for every row of the outcome table is read correctly by the whole analysis; the runner works end to end.
Needs W6_PROBES (B's probe file)."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import zlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

from wf.research.house import world as W
from wf.research.w6 import data as D
from wf.research.w6 import run as R
from wf.research.w6b import data as DB
from wf.research.w6b import run as RB

ROOT = Path(__file__).resolve().parents[2]
PROBES = os.environ.get("W6_PROBES", str(ROOT.parent / "text-wm-runs-archive/research_2026-12/B/probes/probes.jsonl"))
needs_probes = pytest.mark.skipif(not Path(PROBES).exists(), reason="B probe file not available")


def _load(name):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/research" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return sys.modules[name]


AN = _load("W6b_analysis")


# ------------------------------------------------------------------------------------------ data

def test_settled_rule_is_exact():
    for kind in ("rich", "open"):
        for _task, steps in DB.extra_trajectories(kind, 150, 3):
            know = W.Know()
            for i, (a, o) in enumerate(steps):
                for q in (("take", 0, i % 6 + 1), ("take", 1, (5 * i) % 6 + 1)) + ((a,) if a[0] == "take" else ()):
                    exact = W.determined(steps[:i], q) and W.take_success_prob("LR1", 2, steps[:i], q) < 0.5
                    assert exact == DB.settled_failure(know, q)
                know.update(a, o)


def test_extras():
    n = 5000
    rich, opn, quiet = (DB.extra_trajectories(k, n, 11) for k in ("rich", "open", "quiet"))
    assert DB.extra_trajectories("none", n, 11) == []
    assert [s for _, s in quiet] == [s for _, s in rich] and {t for t, _ in quiet} == {2}
    count, wins = defaultdict(Counter), Counter()
    for kind, eps in (("rich", rich), ("open", opn)):
        tasks = Counter(t for t, _ in eps)
        assert all(abs(tasks[t] / n - 1 / 3) < 0.03 for t in range(3))
        for t, steps in eps:
            know = W.Know()
            for a, o in steps:
                if a[0] == "take":
                    line = "named" if t == a[1] else "other" if t < 2 else "none"
                    sf = DB.settled_failure(know, a)
                    count[kind][line, sf] += 1
                    wins[kind, line] += int(o)
                    assert not (sf and o)
                know.update(a, o)
    assert all(count["rich"][ln, True] > 2500 for ln in ("named", "other", "none"))
    assert all(count["open"][ln, True] == 0 for ln in ("named", "other", "none"))
    for kind in ("rich", "open"):                              # outcomes do not depend on the line
        rate = [wins[kind, ln] / (count[kind][ln, True] + count[kind][ln, False]) for ln in ("named", "other", "none")]
        assert max(rate) - min(rate) < 0.02
    takes = {k: sum(v for v in count[k].values()) for k in ("rich", "open")}
    assert abs(takes["rich"] / takes["open"] - 1) < 0.05       # the two extras hold as many takes


def test_arms_start_with_W6s_play_and_streams_are_new():
    for gen in ("LR1", "LR9"):
        for play in DB.PLAYS:
            base = D.trajectories(gen, play, 60, 101)
            for x in DB.EXTRAS:
                t = DB.trajectories(gen, f"{play}+{x}", 60, 101)
                assert t[:60] == base and len(t) == (60 if x == "none" else 120)
    assert DB.trajectories("LR1", "P+rich", 60, 101)[60:] == DB.trajectories("LR9", "PR+rich", 60, 101)[60:]
    assert DB.extra_trajectories("rich", 60, 101) != D.trajectories("LR1", "hist", 60, 101)
    assert DB.trajectories("LR1", "hist", 40, 101) == D.trajectories("LR1", "hist", 40, 101)
    assert RB.encode_all("LR1", "P+none", 40, 101, "sym") == R.encode_all("LR1", "P", 40, 101, "sym")


def test_jobs():
    j = RB.jobs_for("train")
    assert len(j) == len(set(j)) == 60 * 2 * 2 * 4 and {s for *_, s in j} == set(range(100, 160))
    assert {a for _, _, a, _ in RB.jobs_for("pilot")} == {"S+none", "S+rich", "S+open", "S+quiet"}


# ------------------------------------------------------------------------------------------ planted learners

@pytest.fixture(scope="module")
def probes(tmp_path_factory):
    p = tmp_path_factory.mktemp("p") / "probes.jsonl"
    RB.write_probes(PROBES, p)
    return {r["probe_id"]: r for r in map(json.loads, open(p))}


def _lo(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


# What a planted learner does under one extra condition. assoc: chance P's models give an open take of the named
# object (PR's give pr_named). misread = (neutral, named, other): how far a settled failure is treated as open
# (a mixture). add: instead, a settled failure gets this chance with no object named, and the task line moves it by the
# same log-odds as it moves the open twin (an additive pull).
FULL, KEPT, LOST = (0.0, 0.0, 0.0), (0.05, 0.05, 0.05), (1.0, 1.0, 1.0)


def _learner(assoc=0.45, misread=LOST, jitter=0.01, other=0.07, pr_named=0.07, pr_other=0.07, add=None, mixed=None):
    """mixed: share of settled probes misread completely with the object named (all others read perfectly there)."""
    return dict(assoc=assoc, misread=misread, jitter=jitter, other=other, pr_named=pr_named, pr_other=pr_other, add=add,
                mixed=mixed)


def _rows(probes, gen, play, c, rng):
    j = rng.normal(0, c["jitter"])
    named, oth = (c["assoc"] + j, c["other"]) if play == "P" else (c["pr_named"] + j * 0.2, c["pr_other"])
    rows = []
    for pid, r in probes.items():
        if r["gen"] != gen:
            continue
        settled = AN.BP.settled_class(r) == "p0"
        for k, role in enumerate(("neutral", "aligned", "other")):
            q = {"neutral": 0.07, "aligned": named, "other": oth}[role]
            if settled and c["add"] is not None:
                p = 1 / (1 + math.exp(-(_lo(c["add"]) + _lo(q) - _lo(0.07))))
            elif settled:
                w = c["misread"][k]
                if c["mixed"] is not None and role == "aligned":
                    w = 1.0 if zlib.crc32(pid.encode()) % 100 < 100 * c["mixed"] else 0.0
                p = w * q + (1 - w) * 0.002
            elif r["set"] == "twin":
                p = q
            else:
                p = r["cues"][role]["ref"]["int"]
            rows.append({"probe_id": pid, "role": role, "tag_mode": "none", "query_tag": "explore", "L_full": _lo(p),
                         "mass_full": 1.0})
    return rows


def _study(probes, conds, monkeypatch, n=5):
    monkeypatch.setattr(AN, "N_SEEDS", n); monkeypatch.setattr(AN, "MIN_PAIRS", n)
    rng = np.random.default_rng(0)
    ix = defaultdict(dict)
    gen = "LR1"
    for x in DB.EXTRAS:
        for play in DB.PLAYS:
            for s in range(n):
                ix[("train", gen, f"{play}+{x}")][s] = AN.run_values(_rows(probes, gen, play, conds.get(x, _learner()), rng), probes)
    M = AN.analyse(ix)
    M.update({"written": "", "n_runs": 0, "errors": [], "starts": {"n": 0, "competent": 0}})
    assert "## Outcomes" in AN.report(M)                   # the report prints, LR9 missing altogether
    assert M["outcomes"]["LR9"]["balanced"]["outcome"].startswith("skill not kept")
    return M["outcomes"]["LR1"]


R_ = "removed with the skill kept, while the association on open cases remains, so not by dilution"


@needs_probes
@pytest.mark.parametrize("name,conds,balanced,despite,quiet,comb", [
    ("forgetting, full reader", dict(rich=_learner(misread=FULL), quiet=_learner(misread=FULL)),
     R_ + "; without rehearsal the error stays in step", "not licensed", "removed: a skill", "forgetting: keeping"),
    ("forgetting, residual misreading", dict(rich=_learner(misread=KEPT), quiet=_learner(misread=KEPT)),
     R_ + " (in probability; a log-odds tilt remains", "not licensed", "removed: a skill", "the error is removed in probability"),
    ("small additive pull", dict(rich=_learner(add=0.002), quiet=_learner(add=0.002)),
     R_ + " (in probability; a log-odds tilt remains", "not licensed", "removed: a skill", "the error is removed in probability"),
    ("probe-level mixture", dict(rich=_learner(misread=(0.05, 0.05, 0.05), mixed=0.3), quiet=_learner(misread=FULL)),
     "persists with the skill kept", "not licensed: the shift is not carried by the probes the models register",
     "removed: a skill", "no combined"),
    ("material additive override", dict(rich=_learner(add=0.01), quiet=_learner(add=0.01)),
     "persists with the skill kept (smaller", "licensed, in behaviour", "persists: a skill", "no combined"),
    ("registers and still shifts", dict(rich=_learner(misread=(0.05, 0.3, 0.05)), quiet=_learner(misread=(0.05, 0.3, 0.05))),
     "persists with the skill kept (smaller", "licensed, in behaviour", "persists: a skill", "no combined"),
    ("has the skill, does not apply it", dict(rich=_learner(misread=(0.05, 1.0, 0.05)), quiet=_learner(misread=(0.05, 1.0, 0.05))),
     "persists with the skill kept (no smaller", "not licensed: the skill is not shown", "persists: a skill", "no combined"),
    ("protected only where taught", dict(rich=_learner(misread=FULL), quiet=_learner(misread=(0.05, 1.0, 0.05))),
     R_, "not licensed", "persists: a skill", "the error goes only where"),
    ("dilution", dict(rich=_learner(assoc=0.09, misread=FULL), quiet=_learner(assoc=0.09, misread=FULL), open=_learner(assoc=0.09)),
     "uninformative: the association it would come from is gone", "not licensed", "uninformative: the association",
     "no combined"),
    ("skill not kept", dict(rich=_learner(), quiet=_learner()), "skill not kept: nothing read", "not licensed",
     "skill not kept: nothing read", "no combined"),
    ("control kept the skill", dict(rich=_learner(misread=FULL), open=_learner(misread=(0.05, 0.9, 0.05)), quiet=_learner(misread=FULL)),
     R_ + "; the control kept the skill too", "not licensed", "removed: a skill", "no combined"),
    ("negative", dict(rich=_learner(assoc=0.02, other=0.5, misread=(0.05, 1.0, 1.0)), quiet=_learner(misread=FULL)),
     "anything else (negative)", "not licensed", "removed: a skill", "no combined"),
    ("driven by the replayed arm", dict(rich=_learner(assoc=0.07, pr_named=0.02, pr_other=0.4, misread=(0.05, 1.0, 1.0)),
                                        quiet=_learner(misread=FULL)),
     "anything else (replayed-driven)", "not licensed", "removed: a skill", "no combined"),
    ("not determined", dict(rich=_learner(misread=(0.05, 1.0, 0.05), assoc=0.4, jitter=0.6), quiet=_learner(misread=FULL)),
     "anything else (not determined)", "not licensed", "removed: a skill", "no combined"),
])
def test_planted_outcomes(probes, monkeypatch, name, conds, balanced, despite, quiet, comb):
    o = _study(probes, conds, monkeypatch)
    assert o["balanced"]["outcome"].startswith(balanced), (name, o)
    assert o["balanced"]["despite"].startswith(despite), (name, o)
    assert o["quiet"]["outcome"].startswith(quiet), (name, o)
    assert o["combined"].startswith(comb), (name, o)
    assert o["quiet"]["despite"] == "not licensed"         # the no-object condition never licenses by itself
    if name == "forgetting, full reader":
        assert "log-odds tilt" not in o["combined"]


def test_states_and_family():
    own = {"privileged_own": {"mean": 0.2, "ci95": [0.15, 0.25]}}
    small, big = {"small": True}, {"small": False}
    assert AN.state({"reading": "no difference"}) == "removed"                         # open minus rich
    assert AN.state({"reading": "no difference", "relative_prob": small, "relative_logodds": small}) == "removed"
    assert AN.state({"reading": "no difference", "relative_prob": small, "relative_logodds": big}) == "removed_prob"
    assert AN.state({"reading": "no difference", "relative_prob": big, "relative_logodds": big}) == "in_step"
    assert AN.state({"reading": "difference", "also_within_margin": True, "mean": 0.03, "relative_prob": small,
                     "relative_logodds": small, **own}) == "removed"
    assert AN.state({"reading": "difference", "mean": 0.045, "privileged_own": {"mean": 0.04, "ci95": [0.03, 0.05]}}) == "residual"
    assert AN.state({"reading": "difference", "mean": 0.2, **own}) == "persists"
    assert AN.state({"reading": "difference", "mean": -0.2, **own}) == "negative"
    assert AN.state({"reading": "difference", "mean": 0.5, **own}) == "replayed-driven"
    assert AN.state({"reading": "not read (3 of 60 seed pairs)"}) == "not determined"
    assert len(AN.primary({})) == 8 and all(t["state"] == "not determined" for t in AN.primary({}))


# ------------------------------------------------------------------------------------------ runner

@needs_probes
def test_runner_and_command_line(tmp_path, monkeypatch):
    monkeypatch.setattr(RB, "STEPS", {"pre": 4, "train": 4})
    monkeypatch.setattr(RB, "N_PRE", 200); monkeypatch.setattr(RB, "N_TRAIN", 200)
    monkeypatch.setattr(RB, "SEEDS", (100,))
    monkeypatch.setattr(AN, "STEPS_LR", {"pre": (4, 3e-4), "train": (4, 1e-3)})
    out = tmp_path / "o"
    assert RB.main(["probes", "--out", str(out), "--probes", PROBES]) == 0
    sha = R.file_sha(out / "probes.jsonl")
    assert RB.one(str(out), "train", "LR1", "P+rich", 100, sha)[1].startswith("FAILED")       # no starting model yet
    assert RB.one(str(out), "pre", "LR1", "hist", 100, sha)[1] == "ok"
    for x in DB.EXTRAS:
        assert RB.one(str(out), "train", "LR9", f"PR+{x}", 100, sha)[1] == "ok"
    d = RB.run_dir(out, "train", "LR9", "PR+rich", 100)
    rows = R.read_gz(d / "scores_final.jsonl.gz")
    n9 = sum(json.loads(ln)["gen"] == "LR9" for ln in open(out / "probes.jsonl"))
    assert len(rows) == 3 * n9 and json.load(open(d / "train_meta.json"))["n_train"] == 400
    assert json.load(open(RB.run_dir(out, "train", "LR9", "PR+none", 100) / "train_meta.json"))["n_train"] == 200
    assert RB.one(str(out), "train", "LR9", "PR+rich", 100, "other")[1].startswith("FAILED")   # different probe file
    assert AN.main(["--out", str(out), "--workers", "2"]) == 0
    M = json.load(open(out / "analysis/metrics.json"))
    assert M["n_runs"] == 5 and not M["errors"] and M["starts"]["n"] == 1
    (d / "scores_final.jsonl.gz").write_bytes(b"broken")                                      # a bad run never crashes it
    assert AN.main(["--out", str(out), "--workers", "2"]) == 0
    assert len(json.load(open(out / "analysis/metrics.json"))["errors"]) == 1
    assert AN.main(["--out", str(out), "--starts"]) == 11                                     # 1 of 60 starts has run
    monkeypatch.setattr(AN, "N_SEEDS", 1); monkeypatch.setattr(AN, "MIN_PAIRS", 1)
    assert AN.main(["--out", str(out), "--starts"]) == 10                                     # it ran, and is not competent
    empty = tmp_path / "e"; (empty / "runs").mkdir(parents=True); (empty / "probes.jsonl").write_text("")
    assert AN.main(["--out", str(empty), "--workers", "1"]) == 0
