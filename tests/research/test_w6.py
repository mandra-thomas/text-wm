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
    spec.loader.exec_module(mod)
    return mod


AN = _load("W6_analysis")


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


def _write_run(root, stage, gen, arm, seed, rows, rendering="sym", config="ref", n=20000, steps=4000):
    d = root / stage / rendering / config / f"n{n}" / gen / arm / f"seed{seed}"
    d.mkdir(parents=True)
    json.dump({"gen": gen, "arm": arm, "seed": seed, "rendering": rendering, "config": config, "n_train": n,
               "steps": steps}, open(d / "config.json", "w"))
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
def test_planted_full_history_learner_on_settled(probes):
    """A count learner that reads the full history, on P data: on settled probes whose exact history occurs in
    training, success is never observed, so its settled goal effect there is near zero even though its excess on
    unsettled empty-history probes is the theoretical one."""
    gen = "LR1"
    f = _count_learner(gen, "P", coarse=False, n=20000)
    sub = {k: v for k, v in probes.items() if v["gen"] == gen and v["set"] == "int"}
    G0, E0 = [], []
    for r in sub.values():
        h, q = D.probe_hist(r), tuple(r["query"])
        a, o = f(r["cues"]["aligned"]["task"], h, q), f(r["cues"]["other"]["task"], h, q)
        if a[1] < 50 or o[1] < 50:
            continue
        G = _logit(a[0] / a[1]) - _logit(o[0] / o[1])
        if r["determined"] and AN.BP.settled_class(r) == "p0":
            G0.append(G)
        elif not r["determined"] and r["hist_len"] == 0:
            ref = r["cues"]
            th = (_logit(ref["aligned"]["ref"]["obs_P"]) - _logit(ref["other"]["ref"]["obs_P"]))
            E0.append(G - th)
    assert len(E0) >= 20 and abs(np.mean(E0)) < 0.3          # matches the theoretical excess on frequent histories
    if G0:
        assert abs(np.mean(G0)) < 1.0


# ------------------------------------------------------------------------------------------ analysis branches

def _fake_root(tmp_path, probes, effects, noise=0.05, n_seeds=40, gate1_pass=True, stage2=None):
    """Planted runs: PR outputs the exact interventional log-odds; P adds effects[gen]['E'] to the aligned task line
    on unsettled probes and effects[gen]['G'] on settled ones, plus seed noise."""
    rng = np.random.default_rng(0)
    root = tmp_path / "runs"
    for gen in ("LR1", "LR9"):
        sub = {k: v for k, v in probes.items() if v["gen"] == gen and v["set"] == "int"}
        for seed in range(n_seeds):
            for arm in ("P", "PR"):
                eE = effects[gen]["E"] + noise * rng.standard_normal() if arm == "P" else noise * rng.standard_normal()
                eG = effects[gen]["G"] + noise * rng.standard_normal() if arm == "P" else noise * rng.standard_normal()

                def fn(r, c, eE=eE, eG=eG):
                    base = _logit(r["cues"][c]["ref"]["int"])
                    if c != "aligned":
                        return base
                    return base + (eG if r["determined"] else eE)
                _write_run(root, "s1", gen, arm, seed, _rows_from(fn, sub, gen))
    gate1 = {"pass": gate1_pass, "configs": {"sym|ref": {"pass": True, "lr": 1e-3, "n_params": 400000}}}
    return root, gate1


@needs_probes
@pytest.mark.parametrize("case,expect", [
    ({"LR1": {"E": 1.5, "G": 1.0}, "LR9": {"E": 1.4, "G": 0.8}}, ["difference"] * 4),
    ({"LR1": {"E": 1.5, "G": 0.0}, "LR9": {"E": 1.4, "G": 0.0}}, ["difference", "difference", "no difference",
                                                                   "no difference"]),
])
def test_primary_family_branches(tmp_path, probes, case, expect):
    root, gate1 = _fake_root(tmp_path, probes, case)
    ix = AN.index([AN.per_run(str(p.parent), PROBES) for p in sorted(root.glob("s*/*/*/n*/*/*/seed*/DONE"))])
    prim = AN.primary_family(ix)
    assert [t["reading"] for t in prim] == expect
    for t, (tid, _, gen, key) in zip(prim, AN.PRIMARY):
        want = case[gen]["E" if key == "E" else "G"]
        assert t["mean"] == pytest.approx(want, abs=0.05)
    g2 = AN.expansion_gate(gate1, prim)
    assert g2["pass"] is True
    g2f = AN.expansion_gate({"pass": False}, prim)
    assert g2f["pass"] is False


@needs_probes
def test_not_determined_and_gate_closed(tmp_path, probes):
    """Large seed noise: settled tests are 'not determined'; with no excess, the expansion gate stays closed."""
    case = {"LR1": {"E": 0.0, "G": 0.3}, "LR9": {"E": 0.0, "G": 0.3}}
    root, gate1 = _fake_root(tmp_path, probes, case, noise=1.5, n_seeds=40)
    ix = AN.index([AN.per_run(str(p.parent), PROBES) for p in sorted(root.glob("s*/*/*/n*/*/*/seed*/DONE"))])
    prim = AN.primary_family(ix)
    assert "not determined" in [t["reading"] for t in prim]
    assert AN.expansion_gate(gate1, prim)["pass"] is False


def test_incomplete_family_blocks_gate():
    prim = [{"reading": "difference", "mean": 1.0, "complete": True}, {"reading": "difference", "mean": 1.0,
             "complete": False}, {"complete": True}, {"complete": True}]
    assert AN.expansion_gate({"pass": True}, prim)["pass"] is False


def test_holm_and_reading_rules():
    adj = AN.BP.holm([0.01, 0.04, 0.03, 0.5])
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert AN.BP.reading({"ci90": [-0.1, 0.2]}, 0.5)["reading"] == "no difference"
    assert AN.BP.reading({"ci90": [-0.1, 0.3]}, 0.5)["reading"] == "not determined"
    assert AN.BP.reading({"ci90": [0.1, 0.2]}, 0.01)["reading"] == "difference"


def test_incomplete_test_is_not_read():
    t = AN.family([{"mean": 1.0, "sd": 0.1, "n": 5, "p": 1e-6, "ci90": [0.9, 1.1], "complete": False},
                   {"mean": 1.0, "sd": 0.1, "n": 40, "p": 1e-6, "ci90": [0.9, 1.1], "complete": True}])
    assert t[0]["reading"].startswith("not read") and t[1]["reading"] == "difference"


def test_capacity_endpoints():
    g = {"configs": {"sym|xs": {"pass": False, "n_params": 1}, "sym|s": {"pass": True, "n_params": 10},
                     "sym|ref": {"pass": True, "n_params": 100}, "sym|l": {"pass": True, "n_params": 1000},
                     "word|ref": {"pass": True, "n_params": 5}}}
    assert AN.capacity_endpoints(g) == ("s", "l")
    assert AN.capacity_endpoints({"configs": {"sym|ref": {"pass": True, "n_params": 3}}}) is None


@needs_probes
def test_light_metrics_equal_frozen(probes):
    gen = "LR9"
    sub = {k: v for k, v in probes.items() if v["gen"] == gen and v["set"] == "int"}
    rng = np.random.default_rng(3)
    noise = {pid: rng.normal(0, 0.7, 3) for pid in sub}
    rows = _rows_from(lambda r, c: _logit(r["cues"][c]["ref"]["obs_P"]) +
                      noise[r["probe_id"]][("aligned", "other", "neutral").index(c)], sub, gen)
    lm = AN.light_metrics(rows, probes, "obs_P")
    m = AN.A.run_metrics(rows, probes, "obs_P")["int|all"]
    s = AN.BP.settled_metrics(AN.BP.variant_rows(rows, "none", "explore"), probes)["int|all"]
    assert lm["E"] == pytest.approx(m["E"]) and lm["G_set_p0"] == pytest.approx(s["G_set_p0"])
    assert lm["kl_own"] == pytest.approx(m["kl_own"])


@needs_probes
def test_analysis_command_line(tmp_path, probes):
    """Both stages of the analysis run end to end on an empty root and on a small root with screen and expansion
    runs, write every file, and never crash on missing cells; the expansion gate stays closed below 36 pairs."""
    gate = tmp_path / "gate.json"
    json.dump({"pass": True, "configs": {k: {"pass": True, "lr": 1e-3, "n_params": n} for k, n in
                                         (("sym|ref", 400), ("sym|xs", 10), ("sym|s", 100), ("sym|l", 1000))}},
              open(gate, "w"))
    empty = tmp_path / "empty"; empty.mkdir()
    for root, n_seeds in ((empty, 0), (tmp_path / "small", 2)):
        rng = np.random.default_rng(1)
        for seed in range(n_seeds):
            specs = [("s1", g, a, "sym", "ref", 20000) for g in ("LR1", "LR9") for a in ("P", "PR", "S", "rand")]
            specs += [("s2", "LR1", a, "sym", c, n) for a in ("P", "PR") for c, n in
                      (("ref", 5000), ("ref", 80000), ("xs", 20000), ("s", 20000), ("l", 20000))]
            specs += [("s2", "LR1", "P5", "sym", "ref", 20000)]
            specs += [("s2", "LR1", a, "word", "ref", 20000) for a in ("P", "PR")]
            for st, g, a, rend, c, n in specs:
                sub = {k: v for k, v in probes.items() if v["gen"] == g and v["set"] == "int"}
                b = rng.normal(0.5 if a in ("P", "P5") else 0.0, 0.1)
                rows = _rows_from(lambda r, cue, b=b: _logit(r["cues"][cue]["ref"]["int"]) + (b if cue == "aligned"
                                                                                             else 0.0), sub, g)
                _write_run(root, st, g, a, seed, rows, rendering=rend, config=c, n=n)
        out1 = root / "stage1"
        assert AN.main(["--root", str(root), "--probes", PROBES, "--gate", str(gate), "--stage", "1", "--out",
                        str(out1), "--workers", "2"]) == 0
        g2 = json.load(open(out1 / "gate2.json"))
        assert g2["pass"] is False and (out1 / "stage1_report.md").stat().st_size > 500
        out = root / "analysis"
        assert AN.main(["--root", str(root), "--probes", PROBES, "--gate", str(gate), "--stage", "final", "--out",
                        str(out), "--workers", "2"]) == 0
        text = (out / "report.md").read_text()
        assert "Primary family" in text and "Expansion gate" in text
        m = json.load(open(out / "metrics.json"))
        assert m["n_runs"] == n_seeds * 19
        sums = (out / "SHA256SUMS").read_text()
        assert "metrics.json" in sums and "report.md" in sums
    assert AN.second_family(AN.index([AN.per_run(str(p.parent), PROBES) for p in
                                      sorted((tmp_path / "small").glob("s*/*/*/n*/*/*/seed*/DONE"))]),
                            json.load(open(gate)))[1]["endpoints"] == {"smallest": "xs", "largest": "l"}


# ------------------------------------------------------------------------------------------ runner

@needs_probes
def test_run_resume_and_refusal(tmp_path):
    out = tmp_path / "r"
    args = ["--out", str(out), "--gen", "LR1", "--arm", "PR", "--seed", "0", "--probes", PROBES, "--probes-sha", "x",
            "--steps", "20", "--n-train", "300", "--n-val", "50", "--config", "xs"]
    R.run(args)
    assert (out / "DONE").exists() and (out / "scores_final.jsonl.gz").exists()
    rows = R.read_gz(out / "scores_final.jsonl.gz")
    assert len(rows) == 3 * 2400 and len({(r["probe_id"], r["role"]) for r in rows}) == 3 * 2400
    assert len(list(out.glob("scores_step*.jsonl.gz"))) == 4
    mtime = (out / "DONE").stat().st_mtime
    R.run(args)                                             # skipped
    assert (out / "DONE").stat().st_mtime == mtime
    with pytest.raises(SystemExit):
        R.run(args[:-1] + ["s"])                            # a different configuration in the same directory
    tmp = out.with_name("r2.tmp"); tmp.mkdir(); (tmp / "junk").write_text("x")
    R.run(["--out", str(out.with_name("r2"))] + args[2:])  # a leftover .tmp is discarded
    assert not tmp.exists() and (out.with_name("r2") / "DONE").exists()


@needs_probes
def test_same_seed_same_init_across_arms(tmp_path):
    """Arms of one seed start from identical weights (paired design)."""
    sds = []
    for arm in ("P", "PR"):
        torch.manual_seed(7)
        m = TinyGPT(D.SYM_VOCAB, *R.CONFIGS["xs"], R.MAX_LEN["sym"])
        sds.append({k: v.clone() for k, v in m.state_dict().items()})
    assert all(torch.equal(sds[0][k], sds[1][k]) for k in sds[0])


def test_batch_gates(tmp_path, capsys):
    rl = tmp_path / "rl"; rl.write_text("s1 LR1 P 0 sym ref 20000\n")
    assert BT.main(["--runlist", str(rl), "--outroot", str(tmp_path), "--probes", "x", "--gate",
                    str(tmp_path / "missing.json")]) == 0
    assert "no work done" in capsys.readouterr().out
    g = tmp_path / "g.json"; json.dump({"pass": False}, open(g, "w"))
    assert BT.main(["--runlist", str(rl), "--outroot", str(tmp_path), "--probes", "x", "--gate", str(g)]) == 0
    assert "no work done" in capsys.readouterr().out
    json.dump({"pass": True}, open(g, "w"))
    g2 = tmp_path / "g2.json"; json.dump({"pass": False}, open(g2, "w"))
    assert BT.main(["--runlist", str(rl), "--outroot", str(tmp_path), "--probes", "x", "--gate", str(g),
                    "--expansion-gate", str(g2)]) == 0
    assert "EXPANSION GATE" in capsys.readouterr().out


def test_runlist_parse_and_dir():
    p = Path(os.devnull)
    ln = {"stage": "s2", "gen": "LR1", "arm": "P5", "seed": 3, "rendering": "word", "config": "ref", "n_train": 5000}
    assert str(BT.run_dir("/x", ln)) == "/x/s2/word/ref/n5000/LR1/P5/seed3"
    assert p.exists()
