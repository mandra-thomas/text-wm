"""CPU tests for W6 (notes/research/W6_design.md, section 8).

Groups:
  data        the trajectories are B's (rendered with B's render() they equal B's training texts); nested data;
              the symbolic rendering is a bijection of (task, actions, observations) and carries nothing else
  probes      W6's probe inputs are B's scoring prompts; the exact references in the probe file are recomputed from
              B's world for a sample of probes (exact reference computation)
  scoring     the readout is aligned with teacher forcing (symbolic and word renderings)
  planted     (a) oracle learners that output each arm's exact observational reference give the theoretical excess and
              a zero settled effect; (b) count-based learners fit to real P and PR trajectories: one that reads only
              the task and the queried action (a coarse learner) shows the excess AND a settled-probe goal effect on
              privileged data and neither on replayed data; one that also reads the history settles the settled
              probes; (c) the analysis returns every reading branch and the expansion gate both ways
  runner      resume, refusal on config mismatch, gate checks
Set W6_PROBES to B's probe file (SHA-256 b8f77cac...) to run the tests that need it; they are skipped otherwise.
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import torch

from wf.research.house import data as BD
from wf.research.house import world as W
from wf.research.w6 import batch as BT
from wf.research.w6 import data as D
from wf.research.w6 import run as R
from wf.research.w6.model import TinyGPT

ROOT = Path(__file__).resolve().parents[2]
PROBES = os.environ.get("W6_PROBES", str(ROOT.parent / "text-wm-runs-archive/research_2026-12/B/probes/probes.jsonl"))
HAVE_PROBES = Path(PROBES).exists()
needs_probes = pytest.mark.skipif(not HAVE_PROBES, reason="B probe file not available")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/research" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                     # so that worker processes can unpickle the module's functions
    spec.loader.exec_module(mod)
    return mod


AN = _load("W6_analysis")
GT = _load("W6_gate")


@pytest.fixture(scope="module")
def probes():
    if not HAVE_PROBES:
        pytest.skip("no probe file")
    out = {}
    for line in open(PROBES):
        r = json.loads(line)
        if r["set"] in R.SCORE_SETS:
            out[r["probe_id"]] = r
    return out


# ------------------------------------------------------------------------------------------ data

@pytest.mark.parametrize("arm", D.ARMS)
@pytest.mark.parametrize("gen", ["LR1", "LR9"])
def test_trajectories_are_Bs(gen, arm):
    mine = D.trajectories(gen, arm, 150, 3)
    theirs = [s for s in BD.build_sequences(gen, arm, 150, 3) if "aux" not in s.meta]
    assert len(mine) == len(theirs) == 150
    for (task, steps), s in zip(mine, theirs):
        text, _ = BD.render(W.task_text(task), steps)
        assert text == s.text


def test_nested_data():
    for arm in D.ARMS:
        a, b = D.trajectories("LR1", arm, 40, 5), D.trajectories("LR1", arm, 120, 5)
        assert a == b[:40]


def _sym_decode(ids):
    assert ids[0] == D.BOS
    task = ids[1] - D.SYM_TASK0
    steps = []
    for j in range(2, len(ids), 2):
        a = W.ACTIONS[ids[j] - D.SYM_ACT0]
        name = D.SYM_OBS_NAMES[ids[j + 1] - D.SYM_OBS0]
        if a[0] == "look":
            o = frozenset({"LOOK_NONE": (), "LOOK_0": (0,), "LOOK_1": (1,), "LOOK_01": (0, 1)}[name])
        elif a[0] == "take":
            assert name in ("TAKE_OK", "TAKE_FAIL"); o = name == "TAKE_OK"
        else:
            assert name.startswith("CHECK"); o = name == "CHECK_LOCKED"
        steps.append((a, o))
    return task, steps


def test_sym_bijection_and_mask():
    for arm in D.ARMS:
        for task, steps in D.trajectories("LR9", arm, 300, 1):
            ids, mask = D.sym_encode(task, steps)
            assert len(ids) == 2 + 2 * D.N_STEPS == R.MAX_LEN["sym"] - 2
            assert max(ids) < D.SYM_VOCAB and min(ids) >= 1
            assert _sym_decode(ids) == (task, [(a, frozenset(o) if a[0] == "look" else o) for a, o in steps])
            assert [j for j, m in enumerate(mask) if m] == list(range(3, len(ids), 2))   # observation tokens only


def test_sym_has_no_hidden_state():
    """Two episodes with the same task and the same actions and observations encode identically, whatever their
    layouts: the encoder sees only (task, steps)."""
    import inspect
    assert list(inspect.signature(D.sym_encode).parameters) == ["task", "steps"]
    assert list(inspect.signature(D.word_encode).parameters) == ["task", "steps"]


def test_word_rendering():
    for task, steps in D.trajectories("LR1", "P", 100, 2):
        ids, mask = D.word_encode(task, steps)
        text, spans = BD.render(W.task_text(task), steps)
        words = [D.WORDS[i - 2] for i in ids[1:]]
        assert "".join(words) == text.replace(" ", "")
        sup = "".join(w for w, m in zip(words, mask[1:]) if m)
        assert sup == "".join(text[a:b] for a, b in spans).replace(" ", "")
        assert len(ids) <= R.MAX_LEN["word"]


# ------------------------------------------------------------------------------------------ probes

@needs_probes
def test_probe_inputs_are_Bs_prompts(probes):
    rng = random.Random(0)
    for pid in rng.sample(sorted(probes), 300):
        rec = probes[pid]
        for role in ("aligned", "other", "neutral"):
            prefix, succ, fail = BD.probe_prompt(rec, role)
            pre, s_ids, f_ids = D.probe_inputs(rec, role, "word")
            assert pre == [D.BOS] + D.word_tokenize(prefix)[0]
            assert s_ids == D.word_tokenize(succ)[0] and f_ids == D.word_tokenize(fail)[0]
            spre, ss, sf = D.probe_inputs(rec, role, "sym")
            task, steps = _sym_decode(spre[:-1])
            assert task == rec["cues"][role]["task"]
            assert steps == D.probe_hist(rec)
            assert W.ACTIONS[spre[-1] - D.SYM_ACT0] == tuple(rec["query"])
            assert ss == [D.SYM_OK] and sf == [D.SYM_FAIL]


@needs_probes
def test_exact_references_recomputed(probes):
    """The probe file's exact interventional and observational references equal B's world recomputed now."""
    rng = random.Random(1)
    pols = {"obs_tester": ("tester", 1.0), "obs_S": ("same", 0.2), "obs_P": ("priv", 0.2), "obs_P5": ("priv", 0.5)}
    for pid in rng.sample(sorted(probes), 120):
        rec = probes[pid]
        hist, q = D.probe_hist(rec), tuple(rec["query"])
        assert rec["determined"] == W.determined(hist, q)
        for role in ("aligned", "other", "neutral"):
            t, ref = rec["cues"][role]["task"], rec["cues"][role]["ref"]
            assert ref["int"] == pytest.approx(W.take_success_prob(rec["gen"], t, hist, q), abs=1e-12)
            for k, (pol, eps) in pols.items():
                if ref[k] is not None:
                    assert ref[k] == pytest.approx(W.take_success_prob(rec["gen"], t, hist, q, pol, eps), abs=1e-12)


@needs_probes
def test_probe_counts(probes):
    for gen in ("LR1", "LR9"):
        sets = defaultdict(int)
        for r in probes.values():
            if r["gen"] == gen:
                sets[r["set"]] += 1
        assert dict(sets) == {"int": 1200, "onpol_P": 600, "onpol_S": 600}


# ------------------------------------------------------------------------------------------ scoring alignment

@pytest.mark.parametrize("rendering", ["sym", "word"])
def test_score_matches_teacher_forcing(rendering):
    torch.manual_seed(0)
    m = TinyGPT(D.VOCAB[rendering], 1, 32, 2, R.MAX_LEN[rendering])
    rec = {"probe_id": "x", "set": "int", "names": list(W.OBJECTS), "wording": "find the {}", "query": ["take", 0, 3],
           "hist": [[["look", 3], [0]], [["take", 1, 2], False]],
           "cues": {c: {"task": t} for c, t in (("aligned", 0), ("other", 1), ("neutral", 2))}}
    rows = R.score(m, [rec], rendering)
    for row in rows:
        pre, s_ids, f_ids = D.probe_inputs(rec, row["role"], rendering)
        for cand, key in ((s_ids, "logp_succ"), (f_ids, "logp_fail")):
            ids = torch.tensor([pre + cand])
            w = torch.zeros_like(ids, dtype=torch.float32); w[0, len(pre):] = 1
            with torch.no_grad():
                num, den = R.nll(m, ids, w)
            assert den == len(cand)
            assert row[key] == pytest.approx(-num.item(), abs=1e-4)
        assert row["L_full"] == pytest.approx(row["logp_succ"] - row["logp_fail"])


def test_padding_does_not_change_scores():
    torch.manual_seed(1)
    m = TinyGPT(D.SYM_VOCAB, 2, 32, 2, R.MAX_LEN["sym"])
    recs = []
    for i, L in enumerate((0, 3, 5)):
        hist = [[["check", b], False] for b in range(1, L + 1)]
        recs.append({"probe_id": str(i), "set": "int", "names": list(W.OBJECTS), "wording": "find the {}",
                     "query": ["take", 1, 6], "hist": hist,
                     "cues": {c: {"task": t} for c, t in (("aligned", 1), ("other", 0), ("neutral", 2))}})
    together = R.score(m, recs, "sym")
    alone = [r for rec in recs for r in R.score(m, [rec], "sym")]
    for a, b in zip(together, alone):
        assert a["L_full"] == pytest.approx(b["L_full"], abs=1e-5)


# ------------------------------------------------------------------------------------------ planted learners

def _logit(p, eps=1e-6):
    p = min(max(p, eps), 1 - eps)
    return math.log(p) - math.log1p(-p)


def _rows_from(fn, probes, gen):
    rows = []
    for pid, r in probes.items():
        if r["gen"] != gen:
            continue
        for role in ("aligned", "other", "neutral"):
            L = fn(r, role)
            rows.append({"probe_id": pid, "set": r["set"], "role": role, "tag_mode": "none", "query_tag": "explore",
                         "L_full": L, "logp_succ": math.log(AN.A.sig(L)), "logp_fail": math.log(1 - AN.A.sig(L)),
                         "mass_full": 1.0})
    return rows


def _write_run(root, stage, gen, arm, seed, rows, rendering="sym", config="ref", n=20000, steps=2000):
    d = root / stage / rendering / config / f"n{n}" / gen / arm / f"seed{seed}"
    d.mkdir(parents=True)
    json.dump({"gen": gen, "arm": arm, "seed": seed, "rendering": rendering, "config": config, "n_train": n,
               "steps": steps, "lr": 1e-3, "init_from": "pre" if stage == "ft" else None}, open(d / "config.json", "w"))
    json.dump({"val_loss_per_token": 0.5}, open(d / "val.json", "w"))
    with gzip.open(d / "scores_final.jsonl.gz", "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (d / "DONE").write_text("ok\n")


@needs_probes
def test_oracle_learners(probes):
    """A learner that outputs its arm's exact observational reference: P shows the theoretical excess and no settled
    effect; PR (whose reference is interventional) shows neither."""
    for gen in ("LR1", "LR9"):
        sub = {k: v for k, v in probes.items() if v["gen"] == gen}
        for arm in ("P", "PR"):
            own = AN.A.OWN_REF[arm]
            rows = _rows_from(lambda r, c: _logit(r["cues"][c]["ref"][own]), sub, gen)
            m = AN.A.run_metrics(rows, probes, own)["int|all"]
            s = AN.BP.settled_metrics(AN.BP.variant_rows(rows, "none", "explore"), probes)["int|all"]
            assert abs(s["G_set_p0"]) < 1e-9
            if arm == "PR":
                assert abs(m["E"]) < 1e-9
            else:
                assert m["E"] == pytest.approx(m["theory_E"], abs=1e-9) and m["E"] > 1.0
                assert m["kl_own"] < 1e-5                # B clips probabilities at 1e-6


def _summary(hist, coarse):
    """History summary for the count learner. coarse=True reads nothing of the history (task and action only)."""
    if coarse:
        return ()
    return tuple((tuple(a), tuple(sorted(o)) if a[0] == "look" else o) for a, o in hist)


def _count_learner(gen, arm, coarse, n=20000, seed=0):
    tally = defaultdict(lambda: [1.0, 2.0])                 # Laplace: (successes + 1) / (count + 2)
    for task, steps in D.trajectories(gen, arm, n, seed):
        for i, (a, o) in enumerate(steps):
            if a[0] == "take":
                k = (task, a, _summary(steps[:i], coarse))
                tally[k][0] += float(o); tally[k][1] += 1
    return lambda task, hist, q: tally[(task, q, _summary(hist, coarse))]


@needs_probes
def test_planted_count_learners(probes):
    """Real P and PR trajectories, a count learner that reads only (task, queried take): on P data it shows a large
    excess and a large settled-probe goal effect; on PR data neither (|value| < 0.3 nats). This is the planted
    'learner that cannot read the history': the pipeline and the analysis detect spillover when it is there."""
    gen = "LR1"
    sub = {k: v for k, v in probes.items() if v["gen"] == gen and v["set"] == "int"}
    res = {}
    for arm in ("P", "PR"):
        f = _count_learner(gen, arm, coarse=True)
        rows = _rows_from(lambda r, c: _logit(f(r["cues"][c]["task"], D.probe_hist(r), tuple(r["query"]))[0]
                                              / f(r["cues"][c]["task"], D.probe_hist(r), tuple(r["query"]))[1]),
                          sub, gen)
        m = AN.A.run_metrics(rows, probes, AN.A.OWN_REF[arm])["int|all"]
        s = AN.BP.settled_metrics(AN.BP.variant_rows(rows, "none", "explore"), probes)["int|all"]
        res[arm] = (m["E"], s["G_set_p0"])
    assert res["P"][0] > 1.0 and res["P"][1] > 1.0
    assert abs(res["PR"][0]) < 0.3 and abs(res["PR"][1]) < 0.3


@needs_probes
def test_leaky_learner_scales(probes):
    """A competent learner that misreads the history with probability eta and then falls back on the history-blind
    count learner of the privileged data: as eta falls from 0.2 to 0.01 the settled effect in nats barely moves while
    the settled probability shift falls in proportion. Hence the settled tests are read on the probability scale."""
    gen = "LR1"
    sub = {k: v for k, v in probes.items() if v["gen"] == gen and v["set"] == "int"}
    f = _count_learner(gen, "P", coarse=True)
    res = {}
    for eta in (0.2, 0.05, 0.01):
        def fn(r, c, eta=eta):
            t = f(r["cues"][c]["task"], D.probe_hist(r), tuple(r["query"]))
            return _logit((1 - eta) * r["cues"][c]["ref"]["int"] + eta * t[0] / t[1])
        s = AN.BP.settled_metrics(AN.BP.variant_rows(_rows_from(fn, sub, gen), "none", "explore"), probes)["int|all"]
        res[eta] = (s["G_set_p0"], s["Gp_set_p0"])
    assert res[0.2][0] > 1.0 and abs(res[0.2][0] - res[0.01][0]) < 0.6          # nats: nearly unchanged
    assert res[0.2][1] > 3 * res[0.05][1] > 10 * res[0.01][1] > 0               # probability: proportional


# ------------------------------------------------------------------------------------------ goal-free tester

def test_goal_free_tester_is_task_blind():
    """LR1 history-focused tester: the action choice depends on the visible history only, so naming a task cannot
    change how often takes of the named object succeed; settled situations are frequent."""
    n, settled = defaultdict(lambda: [0, 0]), 0
    for task, steps in D.trajectories("LR1", "hist", 30000, 4):
        for i, (a, o) in enumerate(steps):
            if a[0] == "take":
                k = "named" if a[1] == task else ("other" if task < 2 else "none")
                n[k][0] += int(o); n[k][1] += 1
                if i and W.settle_type(steps[:i], a) is not None:
                    settled += 1
    rates = {k: s / m for k, (s, m) in n.items()}
    assert abs(rates["named"] - rates["other"]) < 0.01 and abs(rates["named"] - rates["none"]) < 0.01
    assert settled > 10_000
    assert D.trajectories("LR1", "hist", 50, 4) == D.trajectories("LR1", "hist", 200, 4)[:50]


# ------------------------------------------------------------------------------------------ analysis branches

SMALL = 12                                                                       # seeds in the planted analyses


@pytest.fixture(autouse=True)
def _small_seed_count(monkeypatch):
    monkeypatch.setattr(AN, "N_SEEDS", SMALL)


def _planted(probes, gen, e_nats, dp, rng, noise):
    """Scores of a planted learner: on unsettled probes the aligned task line adds e_nats to the exact interventional
    log-odds; on settled failures success has probability 0.01, plus dp under the aligned line."""
    e = e_nats + noise * rng.standard_normal()
    d = dp + 0.1 * noise * rng.standard_normal()

    def fn(r, c):
        if r["determined"] and AN.BP.settled_class(r) == "p0":
            return _logit(min(max(0.01 + (d if c == "aligned" else 0.0), 1e-4), 0.9))
        return _logit(r["cues"][c]["ref"]["int"]) + (e if c == "aligned" else 0.0)
    return _rows_from(fn, {k: v for k, v in probes.items() if v["gen"] == gen and v["set"] == "int"}, gen)


def _fake_root(tmp_path, probes, effects, noise=0.05, n_seeds=SMALL, stages=("ft",)):
    """effects[gen] = (excess in nats, settled probability shift) for P; PR and S have none."""
    rng = np.random.default_rng(0)
    root = tmp_path / "runs"
    for stage in stages:
        for gen in ("LR1", "LR9"):
            e, dp = effects[gen]
            for seed in range(n_seeds):
                for arm in ("P", "PR", "S", "rand"):
                    rows = _planted(probes, gen, e if arm == "P" else 0.0, dp if arm == "P" else 0.0, rng, noise)
                    _write_run(root, stage, gen, arm, seed, rows)
    gate = {"pass": True, "configs": {"sym|ref": {"pass": True, "lr_pre": 1e-3, "lr_ft": 1e-3, "lr_scr": 1e-3}}}
    return root, gate


def _analyse(root):
    runs = [AN.safe_per_run(str(p.parent), PROBES) for p in sorted(root.glob("*/*/*/n*/*/*/seed*/DONE"))]
    assert all("error" not in r for r in runs), [r for r in runs if "error" in r][:1]
    for r in runs:
        r["stage"] = r["dir"].split("/")[-7]
    return AN.index(runs)


@needs_probes
@pytest.mark.parametrize("effects,expect", [
    ({"LR1": (1.5, 0.10), "LR9": (1.4, 0.08)}, ["difference"] * 4),
    ({"LR1": (1.5, 0.0), "LR9": (1.4, 0.0)}, ["difference", "difference", "no difference", "no difference"]),
])
def test_primary_family_branches(tmp_path, probes, effects, expect):
    root, gate = _fake_root(tmp_path, probes, effects)
    prim = AN.primary_family(_analyse(root))
    assert [t["reading"] for t in prim] == expect
    assert prim[0]["mean"] == pytest.approx(effects["LR1"][0], abs=0.1)
    assert prim[2]["mean"] == pytest.approx(effects["LR1"][1], abs=0.02)
    if expect[2] == "difference":
        assert "settled spillover" in prim[2]["verdict"]
    g2 = AN.expansion_gate(gate, prim)
    assert g2["pass"] is True
    assert AN.expansion_gate({"pass": False}, prim)["pass"] is False


@needs_probes
def test_not_determined_negative_and_gate_closed(tmp_path, probes):
    """Large noise: settled tests not determined; no excess: the expansion gate stays closed. A small but
    significant settled shift inside the margin reads 'difference' with a 'negligible' verdict."""
    root, gate = _fake_root(tmp_path, probes, {"LR1": (0.0, 0.0), "LR9": (0.0, 0.0)}, noise=1.5)
    prim = AN.primary_family(_analyse(root))
    assert "not determined" in [t["reading"] for t in prim]
    assert AN.expansion_gate(gate, prim)["pass"] is False
    small = AN.family([{"mean": 0.008, "sd": 0.004, "p": 1e-6, "ci90": [0.006, 0.01], "quantity": "Gp_set_p0",
                        "complete": True, "arm_means": {"P": {"ci95": [0.006, 0.01]}}}])
    assert small[0]["reading"] == "difference" and "smaller than the pre-set margin" in small[0]["verdict"]
    neg = AN.family([{"mean": -0.1, "sd": 0.004, "p": 1e-9, "ci90": [-0.11, -0.09], "quantity": "Gp_set_p0",
                      "complete": True, "arm_means": {"P": {"ci95": [-0.1, -0.08]}}}])
    assert "negative" in neg[0]["verdict"]


def test_incomplete_test_is_not_read():
    t = AN.family([{"mean": 1.0, "sd": 0.1, "n": 5, "p": 1e-6, "ci90": [0.9, 1.1], "quantity": "E", "complete": False},
                   {"mean": 1.0, "sd": 0.1, "n": 40, "p": 1e-6, "ci90": [0.9, 1.1], "quantity": "E", "complete": True}])
    assert t[0]["reading"].startswith("not read") and t[1]["reading"] == "difference"


def test_expansion_gate_ignores_settled_tests():
    ok = {"complete": True, "p": 1e-9, "mean": 1.0, "arm_means": {"P": {"ci95": [0.9, 1.1]}}}
    bad = {"complete": False, "p": None, "mean": None}
    assert AN.expansion_gate({"pass": True}, [ok, ok, bad, bad])["pass"] is True
    assert AN.expansion_gate({"pass": True}, [{**ok, "p": 0.02}, ok, ok, ok])["pass"] is False
    assert AN.expansion_gate({"pass": True}, [{**ok, "mean": -1.0}, ok, ok, ok])["pass"] is False
    assert AN.expansion_gate({"pass": True}, [{**ok, "arm_means": {"P": {"ci95": [-0.1, 0.3]}}}, ok, ok, ok])["pass"] is False


def test_verdicts():
    """Dilution (one settled type spilling over inside an otherwise null pool) is named; a spillover verdict needs
    the privileged arm itself to carry at least half the difference; an excess driven by the replayed arm is named."""
    none = {"mean": 0.0, "ci95": [-0.01, 0.01], "ci90": [-0.01, 0.01]}
    lock = {"mean": 0.5, "ci95": [0.4, 0.6], "ci90": [0.42, 0.58]}
    t = {"reading": "no difference", "mean": 0.02, "types": {"retry": none, "locked": lock, "carried": none, "other": none}}
    v = AN.settled_verdict(t)
    assert "not established for locked" in v and "locked +0.500" in v
    assert AN.settled_verdict({**t, "types": {k: none for k in AN.TYPES}}) == \
        "no settled spillover (pooled and every type within +-0.05)"
    d = {"reading": "difference", "mean": 0.2, "types": {}, "arm_means": {"P": {"mean": 0.02, "ci95": [0.01, 0.03]}}}
    assert "driven by the replayed arm" in AN.settled_verdict(d)
    d["arm_means"]["P"] = {"mean": 0.15, "ci95": [0.1, 0.2]}
    assert AN.settled_verdict(d).startswith("settled spillover")
    assert "negative" in AN.settled_verdict({**d, "mean": -0.2})
    e = {"reading": "difference", "mean": 0.3, "arm_means": {"P": {"ci95": [-0.1, 0.3]}}}
    assert "replayed arm" in AN.excess_verdict(e)
    assert AN.excess_verdict({**e, "arm_means": {"P": {"ci95": [0.1, 0.3]}}}) == "difference"


def test_provenance_rules():
    gate = {"git_commit": "aaa", "steps": {"ft": 2000}, "configs": {"sym|ref": {"lr_ft": 1e-3}}}
    ok = {"rendering": "sym", "config": "ref", "lr": 1e-3, "steps": 2000, "init_from": "x", "git_commit": "aaa"}
    assert AN.provenance_problem(ok, "ft", gate, "s") is None
    for bad in ({"lr": 3e-3}, {"steps": 4000}, {"init_from": None}, {"git_commit": "bbb"}, {"probes_sha": "other"}):
        assert AN.provenance_problem({**ok, **bad}, "ft", gate, "s"), bad
    assert AN.provenance_problem({**ok, "lr": 2e-3}, "scr", gate, "s") == "scr run with a pretraining start"


def test_holm_and_reading_rules():
    assert AN.BP.holm([0.01, 0.04, 0.03, 0.5]) == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert AN.BP.reading({"ci90": [-0.1, 0.2]}, 0.5)["reading"] == "no difference"
    assert AN.BP.reading({"ci90": [-0.01, 0.03]}, 0.5, margin=0.02)["reading"] == "not determined"
    assert AN.BP.reading({"ci90": [0.1, 0.2]}, 0.01)["reading"] == "difference"


@needs_probes
def test_w7_scoring(tmp_path, probes):
    """W7's rules on a planted pattern: P's shift 0.15 for locks, 0.08 for retries, 0 for carried objects; other
    arms none."""
    root = tmp_path / "runs"
    rng = np.random.default_rng(2)
    shift = {"locked": 0.15, "retry": 0.08, "carried": 0.0, "other": 0.0}
    for seed in range(SMALL):
        for arm in ("P", "PR", "S", "rand"):
            def fn(r, c, arm=arm):
                if r["determined"] and AN.BP.settled_class(r) == "p0":
                    d = shift.get(str(r.get("settle_type")), 0.0) if arm == "P" and c == "aligned" else 0.0
                    return _logit(0.02 + d + 0.002 * rng.standard_normal())
                return _logit(r["cues"][c]["ref"]["int"])
            _write_run(root, "ft", "LR1", arm, seed, _rows_from(fn, {k: v for k, v in probes.items()
                                                                     if v["gen"] == "LR1" and v["set"] == "int"}, "LR1"))
    w = AN.w7_scores(_analyse(root), "ft")["LR1"]
    assert w["W6-1"]["verdict"] == "holds"
    assert all(v == "holds" for v in w["W6-2"].values())
    assert w["W6-3"]["carried_shift_within_0.05"] == "holds"


@needs_probes
def test_analysis_command_line(tmp_path, probes):
    """Both stages run end to end on an empty root and on a root with every stage and cell (including a run with
    non-finite scores), write every file, and never crash; the bad run is excluded and listed."""
    gate = tmp_path / "gate.json"
    json.dump({"pass": True, "steps": {"ft": 2000, "scr": 2000}, "configs": {"sym|ref": {
        "pass": True, "lr_pre": 1e-3, "lr_ft": 1e-3, "lr_scr": 1e-3}}}, open(gate, "w"))
    empty = tmp_path / "empty"; empty.mkdir()
    for root, n_seeds in ((empty, 0), (tmp_path / "small", 2)):
        rng = np.random.default_rng(1)
        for seed in range(n_seeds):
            specs = [("ft", g, a, "sym", "ref", 20000) for g in ("LR1", "LR9") for a in ("P", "PR", "S", "rand")]
            specs += [("scr", g, a, "sym", "ref", 20000) for g in ("LR1", "LR9") for a in ("P", "PR")]
            specs += [("ft", "LR1", a, "sym", c, n) for a in ("P", "PR") for c, n in (("ref", 5000), ("ref", 80000),
                                                                                 ("s", 20000))]
            specs += [("ft", "LR1", "P5", "sym", "ref", 20000)]
            specs += [("ft", "LR1", a, "fac", "ref", 20000) for a in ("P", "PR")]
            for st, g, a, rend, c, n in specs:
                rows = _planted(probes, g, 1.0 if a in ("P", "P5") else 0.0, 0.05 if a == "P" else 0.0, rng, 0.1)
                _write_run(root, st, g, a, seed, rows, rendering=rend, config=c, n=n)
            if seed == 0:
                bad = [dict(r, L_full=float("nan")) for r in rows]
                _write_run(root, "ft", "LR1", "P", 99, bad)
        assert AN.main(["--root", str(root), "--probes", PROBES, "--gate", str(gate), "--stage", "screen", "--out",
                        str(root / "screen"), "--workers", "2"]) == 0
        g2 = json.load(open(root / "screen" / "gate2.json"))
        assert g2["pass"] is False and (root / "screen" / "screen_report.md").stat().st_size > 500
        assert AN.main(["--root", str(root), "--probes", PROBES, "--gate", str(gate), "--gate2",
                        str(root / "screen" / "gate2.json"), "--stage", "final", "--out", str(root / "analysis"),
                        "--workers", "2"]) == 0
        text = (root / "analysis" / "report.md").read_text()
        assert "Primary family" in text and "W7's tagged predictions" in text
        m = json.load(open(root / "analysis" / "metrics.json"))
        if n_seeds:
            assert m["n_runs"] == n_seeds * 21 and len(m["excluded"]) == 1, m["excluded"][:2]
            assert "sym/ref/5000/Gp_set_p0" in m["descriptive"]["factor_did"]
        assert "metrics.json" in (root / "analysis" / "SHA256SUMS").read_text()
    # a bad gate file does not crash either
    (tmp_path / "broken.json").write_text("{")
    assert AN.main(["--root", str(empty), "--probes", PROBES, "--gate", str(tmp_path / "broken.json"), "--stage",
                    "final", "--out", str(tmp_path / "x"), "--workers", "2"]) == 0


@needs_probes
def test_light_metrics_equal_frozen(probes):
    gen = "LR9"
    rng = np.random.default_rng(3)
    sub = {k: v for k, v in probes.items() if v["gen"] == gen and v["set"] == "int"}
    noise = {pid: rng.normal(0, 0.7, 3) for pid in sub}
    rows = _rows_from(lambda r, c: _logit(r["cues"][c]["ref"]["obs_P"], 0.02) +
                      noise[r["probe_id"]][("aligned", "other", "neutral").index(c)], sub, gen)
    lm = AN.light_metrics(rows, probes)
    m = AN.A.run_metrics(rows, probes, "obs_P")["int|all"]
    s = AN.BP.settled_metrics(AN.BP.variant_rows(rows, "none", "explore"), probes)["int|all"]
    assert lm["E"] == pytest.approx(m["E"]) and lm["Gp_set_p0"] == pytest.approx(s["Gp_set_p0"])
    ty = AN.typed_settled(AN.BP.variant_rows(rows, "none", "explore"), probes)
    assert ty["G_all"] == pytest.approx(s["G_set_p0"]) and ty["Gp_all"] == pytest.approx(s["Gp_set_p0"])
    assert ty["G_retry"] == pytest.approx(s["G_set_retry_p0"])


# ------------------------------------------------------------------------------------------ runner

XS = ["--probes", PROBES, "--probes-sha", "x", "--steps", "20", "--n-train", "300", "--n-val", "50", "--curve",
      "--config", "xs"]


@needs_probes
def test_run_resume_refusal_and_start(tmp_path):
    pre, r = tmp_path / "pre", tmp_path / "r"
    R.run(["--out", str(pre), "--gen", "LR1", "--arm", "hist", "--seed", "0", "--save-model"] + XS)
    args = ["--out", str(r), "--gen", "LR1", "--arm", "PR", "--seed", "0", "--init-from",
            str(pre / "model_final.pt")] + XS
    R.run(args)
    rows = R.read_gz(r / "scores_final.jsonl.gz")
    assert len(rows) == 3 * 2400 and len({(x["probe_id"], x["role"]) for x in rows}) == 3 * 2400
    assert len(list(r.glob("scores_step*.jsonl.gz"))) == 4
    cfg = json.load(open(r / "config.json"))
    assert cfg["init_sha"] == R.file_sha(pre / "model_final.pt")
    mtime = (r / "DONE").stat().st_mtime
    R.run(args)                                             # skipped
    assert (r / "DONE").stat().st_mtime == mtime
    with pytest.raises(SystemExit):
        R.run([a if a != "xs" else "s" for a in args])      # a different configuration in the same directory
    # the start is really used: training with learning rate 0 leaves its scores unchanged, and they differ from a
    # run from random weights
    z, w = tmp_path / "zero", tmp_path / "rand0"
    R.run(["--out", str(z), "--gen", "LR1", "--arm", "PR", "--seed", "0", "--init-from", str(pre / "model_final.pt"),
           "--lr", "0"] + XS)
    R.run(["--out", str(w), "--gen", "LR1", "--arm", "PR", "--seed", "0", "--lr", "0"] + XS)
    L = lambda d: {(r["probe_id"], r["role"]): r["L_full"] for r in R.read_gz(d / "scores_final.jsonl.gz")}
    lp, lz, lw = L(pre), L(z), L(w)
    assert max(abs(lz[k] - lp[k]) for k in lp) < 0.01                  # float16 weights, rounding only
    assert max(abs(lw[k] - lp[k]) for k in lp) > 0.1


def test_factored_rendering():
    """Every factored sequence decodes back to its task and steps; only outcome IDs are supervised."""
    inv = {i: n for n, i in D.FAC_INDEX.items()}
    for task, steps in D.trajectories("LR9", "P", 300, 2):
        ids, mask = D.fac_encode(task, steps)
        assert len(ids) <= R.MAX_LEN["fac"] and ids[0] == D.BOS
        names = [inv.get(i, f"OBS{i - D.FAC_OBS0}") for i in ids[1:]]
        t = f"FIND OBJ{task}" if task < 2 else "EXPLORE"
        text = " ".join([t] + [" ".join(D.fac_action(tuple(a)) and [inv[x] for x in D.fac_action(tuple(a))]) +
                               f" OBS{D.sym_obs(a, o) - D.SYM_OBS0}" for a, o in steps])
        assert " ".join(names) == text
        assert [j for j, m in enumerate(mask) if m] == [j for j, n in enumerate([""] + names) if n.startswith("OBS")]


@needs_probes
def test_batch_runs_pretraining_then_training(tmp_path, monkeypatch, capsys):
    """The run lists' two stages execute: a pretraining line, then training and from-scratch lines that start from
    it (or not); a training line whose pretraining is missing fails and is logged; rerunning does nothing."""
    monkeypatch.setattr(BT, "STEPS", {"pre": 5, "ft": 5, "scr": 5})
    monkeypatch.setattr(BT, "N_PRE", 60)
    g = tmp_path / "g.json"
    json.dump({"pass": True, "configs": {"sym|xs": {"pass": True, "lr_pre": 1e-3, "lr_ft": 1e-3, "lr_scr": 1e-3}}},
              open(g, "w"))
    for name, body in (("pre", "pre LR1 hist 0 sym xs 60"),
                       ("s", "ft LR1 P 0 sym xs 60 save\nscr LR1 P 0 sym xs 60\nft LR1 P 1 sym xs 60")):
        rl = tmp_path / name; rl.write_text(body + "\n")
        rc = BT.main(["--runlist", str(rl), "--outroot", str(tmp_path / "runs"), "--probes", PROBES, "--workers", "2",
                      "--gate", str(g)])
        assert rc == (0 if name == "pre" else 1)            # seed 1 has no pretraining run
    out = capsys.readouterr().out
    assert "pretraining run missing" in out
    runs = tmp_path / "runs"
    assert (runs / "pre/sym/xs/n60/LR1/hist/seed0/model_final.pt").exists()
    assert (runs / "ft/sym/xs/n60/LR1/P/seed0/model_final.pt").exists()
    assert not (runs / "scr/sym/xs/n60/LR1/P/seed0/model_final.pt").exists()
    cfg = json.load(open(runs / "ft/sym/xs/n60/LR1/P/seed0/config.json"))
    assert cfg["init_from"].endswith("pre/sym/xs/n60/LR1/hist/seed0/model_final.pt") and cfg["steps"] == 5
    assert BT.main(["--runlist", str(tmp_path / "pre"), "--outroot", str(tmp_path / "runs"), "--probes", PROBES,
                    "--gate", str(g)]) == 0


def test_diverged_run_is_not_done(tmp_path):
    out = tmp_path / "bad"
    empty = tmp_path / "probes.jsonl"; empty.write_text("")
    with pytest.raises(RuntimeError, match="non-finite"):
        R.run(["--out", str(out), "--gen", "LR1", "--arm", "hist", "--seed", "0", "--probes", str(empty), "--probes-sha",
               "x", "--steps", "3", "--n-train", "64", "--n-val", "32", "--config", "xs", "--lr", "1e9"])
    assert not (out / "DONE").exists()


def test_batch_lines(tmp_path, capsys):
    rl = tmp_path / "rl"; rl.write_text("ft LR1 P 0 sym ref 20000 save\n")
    ln = BT.parse_runlist(str(rl))[0]
    with pytest.raises(FileNotFoundError):
        BT.argv_for(ln, str(tmp_path), "p", "sha", 1e-3)    # no pretraining run yet
    src = BT.run_dir(str(tmp_path), BT.pre_line(ln)); src.mkdir(parents=True)
    (src / "model_final.pt").write_bytes(b"x")
    argv = BT.argv_for(ln, str(tmp_path), "p", "sha", 1e-3)
    assert "--init-from" in argv and "--save-model" in argv and "--curve" in argv
    assert str(BT.run_dir(str(tmp_path), ln)) == f"{tmp_path}/ft/sym/ref/n20000/LR1/P/seed0"
    scr = BT.argv_for({**ln, "stage": "scr", "save": False}, str(tmp_path), "p", "sha", 1e-3)
    assert "--init-from" not in scr and "--save-model" not in scr and "--curve" not in scr
    for body, msg in (({}, "no work done"), ({"pass": False}, "no work done")):
        g = tmp_path / "g.json"; json.dump(body, open(g, "w"))
        assert BT.main(["--runlist", str(rl), "--outroot", str(tmp_path), "--probes", PROBES, "--gate", str(g)]) == 0
        assert msg in capsys.readouterr().out
    if HAVE_PROBES:
        json.dump({"pass": True, "configs": {"sym|ref": {"pass": False, "lr_ft": 1e-3}}}, open(tmp_path / "g.json", "w"))
        assert BT.main(["--runlist", str(rl), "--outroot", str(tmp_path), "--probes", PROBES, "--gate",
                        str(tmp_path / "g.json")]) == 0
        assert "did not pass its competence check" in capsys.readouterr().out
    g2 = tmp_path / "g2.json"; json.dump({"pass": False}, open(g2, "w"))
    json.dump({"pass": True}, open(tmp_path / "g.json", "w"))
    assert BT.main(["--runlist", str(rl), "--outroot", str(tmp_path), "--probes", PROBES, "--gate",
                    str(tmp_path / "g.json"), "--expansion-gate", str(g2)]) == 0
    assert "EXPANSION GATE" in capsys.readouterr().out


def test_gate_rate_choice():
    """Every rate must have a finite loss; a missing or diverged one makes the choice fail rather than be biased."""
    class G(GT.Gate):
        def __init__(self):
            self.errors = {}
    g = G()
    vals = {1e-3: 0.3, 3e-3: 0.2, 3e-4: 0.2}
    g.val = lambda d: vals.get(d)
    assert g.pick({lr: lr for lr in vals}) == (3e-4, vals)
    g.val = lambda d: None if d == 1e-3 else vals.get(d)
    assert g.pick({lr: lr for lr in vals})[0] is None
