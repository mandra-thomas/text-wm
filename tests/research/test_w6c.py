"""CPU tests for W6c (notes/research/W6c_design.md, section 8): the copies are what the design says; a planted learner
for every row of the outcome table is classified correctly by the whole analysis; the runner works end to end.
Needs W6_PROBES (B's probe file)."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_w6b as TB  # noqa: E402  (planted-learner helpers and the probe fixture)
from wf.research.house import world as W  # noqa: E402
from wf.research.w6 import data as D  # noqa: E402
from wf.research.w6 import run as R  # noqa: E402
from wf.research.w6c import data as DC  # noqa: E402
from wf.research.w6c import run as RC  # noqa: E402

AN = TB._load("W6c_analysis")
probes = TB.probes
needs_probes = TB.needs_probes


# ------------------------------------------------------------------------------------------ data

def test_play_matches_W6_and_copies():
    for gen in ("LR1", "LR9"):
        for p in DC.PLAYS:
            assert [(t, s) for t, s, _ in DC.play_with_layouts(gen, p, 200, 7)] == D.trajectories(gen, p, 200, 7)
        m = DC.matched_sites(gen, 3000, 7)
        lines = {p: [DC.line_of(m["eps"][p][k][0], m["eps"][p][k][1][i][0]) for k, i, _ in m["chosen"][p]] for p in DC.PLAYS}
        for ln in DC.LINES:                                                      # matched per line
            assert lines["P"].count(ln) == lines["PR"].count(ln) == m["counts"][ln]
        for p in DC.PLAYS:
            r = DC.copies("retry", m["eps"][p], m["chosen"][p], 7, gen)
            lk = DC.copies("look", m["eps"][p], m["chosen"][p], 7, gen)
            assert [s[:-1] for _, s in r] == [s[:-1] for _, s in lk]              # same prefixes
            gaps = []
            for (task, s), (k, i, j) in zip(r, m["chosen"][p]):
                assert task == m["eps"][p][k][0] and s[:-1] == m["eps"][p][k][1][: j + 1] and j >= i
                assert s[-1][0] == m["eps"][p][k][1][i][0]
                assert W.settle_type(s[:-1], s[-1][0]) == "retry" and s[-1][1] is False
                gaps.append(j - i)
            assert 0.4 < np.mean([g > 0 for g in gaps]) < 0.9                     # immediate and later retries
            for task, s in lk:
                a, o = s[-1]
                assert a[0] == "look" and W.posterior_weights(gen, task, s[:-1] + [(a, o)]).sum() > 0
        enc = DC.encode(gen, "PR+retry", 3000, 7)
        assert enc[:3000] == [D.sym_encode(t, s) for t, s in D.trajectories(gen, "PR", 3000, 7)]
        assert all(sum(mk) == 1.0 and mk[-1] == 1.0 for _, mk in enc[3000:])
        assert len(enc) == 3000 + sum(m["counts"].values()) == len(DC.encode(gen, "P+look", 3000, 7))
    assert RC.encode_all("LR1", "P+none", 100, 7, "sym") == R.encode_all("LR1", "P", 100, 7, "sym")


@needs_probes
def test_no_copy_equals_a_probe(probes):
    n = DC.set_forbidden(TB.PROBES)
    assert n > 1000
    try:
        hit = 0
        for gen in ("LR1", "LR9"):
            m = DC.matched_sites(gen, 4000, 11)
            for p in DC.PLAYS:
                for add in ("retry", "look"):
                    for _t, s in DC.copies(add, m["eps"][p], m["chosen"][p], 11, gen):
                        assert DC.key(s[:-1], s[-1][0]) not in DC.FORBIDDEN
            DC.FORBIDDEN.clear()
            m0 = DC.matched_sites(gen, 4000, 11)                                  # without the rule, some copies hit
            DC.set_forbidden(TB.PROBES)
            hit += sum(DC.key(m0["eps"]["PR"][k][1][: j + 1], m0["eps"]["PR"][k][1][i][0]) in DC.FORBIDDEN
                       for k, i, j in m0["chosen"]["PR"])
        assert hit > 0
    finally:
        DC.FORBIDDEN.clear()


def test_jobs():
    j = RC.jobs_for("train")
    assert len(j) == len(set(j)) == 60 * 2 * 3 * 2 and {s for *_, s in j} == set(range(200, 260))


# ------------------------------------------------------------------------------------------ planted learners

def _study(probes, conds, monkeypatch, n=5):
    for mod in (AN, AN.WB):
        monkeypatch.setattr(mod, "N_SEEDS", n); monkeypatch.setattr(mod, "MIN_PAIRS", n)
    rng = np.random.default_rng(0)
    ix = defaultdict(dict)
    for x in DC.ADDS:
        for play in DC.PLAYS:
            for s in range(n):
                ix[("train", "LR1", f"{play}+{x}")][s] = AN.run_values(TB._rows(probes, "LR1", play, conds.get(x, TB._learner()), rng), probes)
    M = AN.analyse(ix)
    M.update({"written": "", "n_runs": 0, "errors": [], "starts": {"n": 0, "competent": 0}})
    assert "## Outcomes" in AN.report(M)
    assert M["outcomes"]["LR9"]["outcome"].startswith("the skill is not kept")
    return M["outcomes"]["LR1"]


L_ = TB._learner


@needs_probes
@pytest.mark.parametrize("name,conds,want,despite", [
    ("partly applied on the named line", dict(retry=L_(misread=(0.05, 0.3, 0.05))), "recognition is not maintained",
     "not licensed"),
    ("override, material additive", dict(retry=L_(add=0.01)), "override:", "licensed, in behaviour"),
    ("incomplete transfer", dict(retry=L_(misread=(0.05, 0.05, 0.05), mixed=0.2)), "persists, but not on the items", "not licensed"),
    ("removed by the retries", dict(retry=L_(misread=TB.FULL)), "removed when the retry answer is taught", "not licensed"),
    ("removed, small additive pull", dict(retry=L_(add=0.002)), "removed when the retry answer is taught", "not licensed"),
    ("exposure", dict(retry=L_(misread=TB.FULL), look=L_(misread=TB.FULL)), "removed, but not attributed", "not licensed"),
    ("named line not maintained", dict(retry=L_(misread=(0.05, 1.0, 0.05))), "recognition is not maintained", "not licensed"),
    ("neutral skill lost", dict(retry=L_()), "the skill is not kept", "not licensed"),
    ("association gone", dict(retry=L_(assoc=0.09, misread=TB.FULL)), "uninformative", "not licensed"),
    ("replayed-driven", dict(retry=L_(assoc=0.07, pr_named=0.02, pr_other=0.4, misread=(0.05, 0.05, 1.0))),
     "anything else (replayed-driven)", "not licensed"),
])
def test_planted_outcomes(probes, monkeypatch, name, conds, want, despite):
    o = _study(probes, conds, monkeypatch)
    assert o["outcome"].startswith(want), (name, o)
    assert o["despite"].startswith(despite), (name, o)
    if name == "removed, small additive pull":
        assert "log-odds tilt" in o["outcome"]


@needs_probes
def test_dk_classes_and_subsets(probes):
    rng = np.random.default_rng(1)
    v = AN.run_values(TB._rows(probes, "LR1", "P", L_(assoc=0.7, misread=(0.05, 0.05, 0.05), mixed=0.3), rng), probes)
    for sub in AN.SUBSETS:
        assert abs(v[f"{sub}|dk|dissociated"] - 0.3) < 0.12 and abs(v[f"{sub}|registered_share"] - 0.7) < 0.12
        assert abs(sum(v[k] for k in v if k.startswith(f"{sub}|dk|")) - 1) < 1e-9
        reg = [x[0] for x in v[f"{sub}|items"].values() if x[1]]
        assert reg and abs(np.mean(reg)) < 0.01                                  # registered items carry no shift
    n = {sub: len(v[f"{sub}|items"]) for sub in AN.SUBSETS}
    assert n["na"] > 100 and n["adj"] > 50                                       # about 132 and 102 at LR1
    for pid in v["adj|items"]:                                                   # adjacent: the failed take is the last step
        assert list(probes[pid]["hist"][-1][0]) == list(probes[pid]["query"])
    for pid in v["na|items"]:
        assert list(probes[pid]["hist"][-1][0]) != list(probes[pid]["query"])


# ------------------------------------------------------------------------------------------ runner

@needs_probes
def test_runner_and_command_line(tmp_path, monkeypatch):
    monkeypatch.setattr(RC, "STEPS", {"pre": 4, "train": 4}); monkeypatch.setattr(RC, "SEEDS", (200,))
    monkeypatch.setattr(RC, "N_PRE", 200); monkeypatch.setattr(RC, "N_TRAIN", 300)
    monkeypatch.setattr(AN, "STEPS_LR", {"pre": (4, 3e-4), "train": (4, 1e-3)})
    out = tmp_path / "o"
    assert RC.main(["probes", "--out", str(out), "--probes", TB.PROBES]) == 0
    sha = R.file_sha(out / "probes.jsonl")
    assert RC.one(str(out), "pre", "LR1", "hist", 200, sha)[1] == "ok"
    for x in DC.ADDS:
        assert RC.one(str(out), "train", "LR9", f"P+{x}", 200, sha)[1] == "ok"
    n = {x: json.load(open(RC.run_dir(out, "train", "LR9", f"P+{x}", 200) / "train_meta.json"))["n_train"] for x in DC.ADDS}
    assert n["none"] == 300 and n["retry"] == n["look"] > 300
    assert AN.main(["--out", str(out), "--workers", "2"]) == 0
    M = json.load(open(out / "analysis/metrics.json"))
    assert M["n_runs"] == 4 and not M["errors"]
    assert AN.main(["--out", str(out), "--starts"]) == 11
