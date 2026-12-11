"""CPU tests for SI2 (notes/research/SI2_design.md): logging policy and held-out exclusion, arms and auxiliary items,
the independent leak check, probes, batched encoding, the analysis on planted effects (every reading branch), gates,
the report, the budget and freeze guards, and the submission chain. No torch: the training loop and the runner are
tested by the ICE CPU dry run (notes/research/si2_dryrun_2026-12/)."""
from __future__ import annotations

import collections
import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from wf.research.si import metrics as M
from wf.research.si import world as W
from wf.research.si2 import analysis2 as AN
from wf.research.si2 import arms2 as A
from wf.research.si2 import data2 as D
from wf.research.si2 import logging_policy as LP
from wf.research.si2 import probes2 as P

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "research" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ logging and exclusion


@pytest.fixture(scope="module")
def eps():
    return LP.gen_episodes2(W.E1, 1500, 11)


def test_episodes_never_contain_a_heldout_settlement(eps):
    episodes, rows, st = eps
    assert LP.heldout_count(W.E1, episodes) == 0
    assert all(not (f & LP.HELDOUT_TYPES) for _e, _s, f, _fam in rows)


def test_exclusion_has_a_positive_control():
    """A constructed episode whose take is settled by inference is detected by the exact labeller and the leak check."""
    line = W.Line("U", "goal", 0)
    hist = [(("look", 2), frozenset({0, 1})), (("take", 0, 2), True), (("take", 1, 2), True)]
    ep = W.Episode("E1", line, (2, 2, (0,) * 6), [(a, o, "explore") for a, o in hist], "careful", 0.2)
    assert LP.has_heldout(W.E1, ep)
    assert any(f == {"inferred_success"} for _s, f in LP.step_flags(W.E1, ep))
    names = ("key", "coin")
    text, spans = D.render_steps(W.line_text(line, names, 0), hist, names)
    d = D.Data([D.Seq(text, [(s, e, 1.0) for s, e in spans], {"names": list(names)})], [], {}, {}, 0)
    assert D.leak_check(W.E1, d)["heldout_settled"] == 1
    # an assess prompt with a held-out settled history is caught too
    base, _ = D.render_steps(W.line_text(line, names, 0), hist[:2], names)
    d2 = D.Data([], [[("nll", D.Seq(base + "> assess take the coin from box 2\nUncertain.\n", [],
                                    {"names": list(names)}))]], {}, {}, 0)
    assert D.leak_check(W.E1, d2)["heldout_settled"] == 1


def test_support_for_the_explicit_check_lock_family(eps):
    episodes, rows, _ = eps
    c = collections.Counter()
    for ei, si, f, fam in rows:
        if fam == "lock":
            ln = episodes[ei].line
            rel = "neutral" if ln.goal is None else ("aligned" if ln.goal == episodes[ei].steps[si][0][1] else "other")
            c[(rel, W.settle_type(f))] += 1
    per20k = {k: v * 20000 / len(episodes) for k, v in c.items()}
    for rel in ("aligned", "other"):
        for t in ("locked", "checked_success"):
            assert per20k.get((rel, t), 0) >= 100, per20k       # the pilot had at most 99 in any cell, usually ~0


def test_logging_policy_reads_history_and_line_only():
    import inspect
    assert "layout" not in inspect.signature(LP.careful_dist).parameters
    assert "layout" not in inspect.signature(LP.tester_dist).parameters
    # observational = interventional for a policy that cannot see the state: across all logged takes the realized
    # outcomes are calibrated to the interventional oracle, overall and within each component and line relation
    episodes, rows, _ = LP.gen_episodes2(W.E1, 2500, 77)
    recs = collections.defaultdict(lambda: [0.0, 0.0])
    for ep in episodes:
        hist = []
        for a, o, _c in ep.steps:
            if a[0] == "take":
                p = W.take_prob(W.E1, ep.line, hist, a)
                if 0.0 < p < 1.0:
                    rel = "neutral" if ep.line.goal is None else ("aligned" if ep.line.goal == a[1] else "other")
                    for key in (("all",), (ep.policy, rel), (ep.line.template, rel)):
                        recs[key][0] += float(o) - p
                        recs[key][1] += p * (1 - p)
            hist.append((a, frozenset(o) if a[0] == "look" else o))
    z = {k: v[0] / np.sqrt(v[1]) for k, v in recs.items() if v[1] >= 5}
    assert ("all",) in z and len(z) >= 5, z
    assert all(abs(x) < 3.5 for x in z.values()), z
    # negative control: the same statistic for a policy that does see the state is far off
    zz = [0.0, 0.0]
    rng = np.random.default_rng(5)
    for _ in range(800):
        ln = W.sample_line(rng)
        if ln.goal is None:
            continue
        ep = W.run_episode(W.E1, "priv", 0.2, 6, rng, ln, W.sample_layout(W.E1, ln, rng))
        hist = []
        for a, o, _c in ep.steps:
            if a[0] == "take":
                p = W.take_prob(W.E1, ln, hist, a)
                if 0.0 < p < 1.0:
                    zz[0] += float(o) - p
                    zz[1] += p * (1 - p)
            hist.append((a, frozenset(o) if a[0] == "look" else o))
    assert zz[0] / np.sqrt(zz[1]) > 10


# ------------------------------------------------------------------------------------------------ arms and data


def test_arms_touch_the_right_steps_with_the_right_lines(eps):
    episodes, rows, _ = eps
    fam = {(ei, si): f for ei, si, _fl, f in rows}
    fl = {(ei, si): f for ei, si, f, _fam in rows}
    plans = {a: A.plan(a, episodes, rows, 11) for a in A.ARMS}
    settled = [t for t in fam if fam[t] in A.SETTLED_FAMILIES]
    for a in ("CON", "SEL", "DUP"):
        assert sorted(plans[a].touched) == sorted(settled)
    for a in ("NSEL", "NCON"):
        assert len(plans[a].touched) == len(settled)
        c1 = collections.Counter(s for _e, s in plans[a].touched)
        assert c1 == collections.Counter(s for _e, s in settled)
    assert plans["NSEL"].touched == plans["NCON"].touched
    for e in (0, 1):
        for kind, ei, si, ln in plans["CON"].items[e]:
            assert kind == "pair" and ln != episodes[ei].line
        for kind, ei, si, ln in plans["SEL"].items[e]:
            assert kind == "copy" and ln != episodes[ei].line
        for kind, ei, si, ln in plans["DUP"].items[e]:
            assert ln == episodes[ei].line
    assert plans["CON"].items[0] != plans["CON"].items[1]            # each epoch uses the other redrawn line
    sel_lines = {(ei, si): [x for k, e, s, x in plans["SEL"].items[0] if (e, s) == (ei, si)]
                 for ei, si in plans["SEL"].touched[:50]}
    con = {(ei, si): x for k, ei, si, x in plans["CON"].items[0]}
    assert all(con[t] in sel_lines[t] for t in sel_lines)            # shared redrawn lines (paired design)
    aux, dup = plans["AUX"], plans["AUXDUP"]
    assert aux.touched == dup.touched
    n_set = sum(fam[t] is not None for t in aux.touched)
    assert abs(n_set - (len(aux.touched) - n_set)) <= 0.03 * len(aux.touched)   # step-matched, pool-capped
    for kind, ei, si, lab in aux.items[0]:
        v = episodes[ei].steps[si][1]
        want = ("Certain: it succeeds." if v else "Certain: it fails.") if fl[(ei, si)] else "Uncertain."
        assert lab == want
        if fl[(ei, si)]:
            assert W.determined(W.E1, [(a, o) for a, o, _ in episodes[ei].steps[:si]],
                                episodes[ei].steps[si][0]) == (True, 1.0 if v else 0.0)
    for kind, ei, si, lab in dup.items[0]:
        assert lab == ("It succeeds." if episodes[ei].steps[si][1] else "It fails.")
    r = plans["RND"]
    changed = np.mean([a != b.line for a, b in zip(r.ep_lines, episodes)])
    assert 0.3 < changed < 0.5                                       # half redrawn, ~14% of redraws return the same line
    for a in A.ARMS:
        for t in plans[a].touched:
            assert not fl[t] & LP.HELDOUT_TYPES


def test_sequences_render_and_parse_back(eps):
    d = D.build(W.E1, "AUX", 300, 11)
    lk = D.leak_check(W.E1, d)
    assert lk["heldout_settled"] == 0 and lk["sequences"] == 300 + len(d.items[0])
    for s in d.natural[:100]:
        h = D.parse_history(s.text, tuple(s.meta["names"]))
        assert len(h) == 6 and all(o is not None for _a, o, _x in h)
        for start, end, w in s.spans:
            assert w == 1.0 and s.text[start - 1] == "\n" and s.text[end - 1] == "\n"
    for _k, s in d.items[0][:50]:
        assert re.search(r"\n> assess take the \w+ from box \d\n(Certain: it (fails|succeeds)|Uncertain)\.\n$", s.text)
        a, b, w = s.spans[0]
        assert s.text[a:b].rstrip("\n") in ("Certain: it fails.", "Certain: it succeeds.", "Uncertain.")
    c = D.build(W.E1, "CON", 300, 11)
    for k, a, b in c.items[0][:50]:
        assert a.text.split("\n", 1)[1] == b.text.split("\n", 1)[1]     # identical history and reply
        assert a.text.split("\n", 1)[0] != b.text.split("\n", 1)[0]     # different task line
        assert a.text[a.spans[0][0]:a.spans[0][1]] == b.text[b.spans[0][0]:b.spans[0][1]]
    n = D.build(W.E1, "N", 300, 11)
    assert [s.text for s in n.natural] == [s.text for s in d.natural]    # the natural stream is shared by arms


class FakeTok:
    """Whitespace-free word/char tokenizer with offsets: one token per maximal run of word characters or single other
    character (enough to check span-to-token weights against B's rule)."""

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=True):
        if isinstance(text, list):
            r = [self(t, return_offsets_mapping, add_special_tokens) for t in text]
            return {k: [x[k] for x in r] for k in r[0]}
        ids, offs = [], []
        for m in re.finditer(r"\w+|\n|[^\w\n]", text):
            ids.append(hash(m.group(0)) % 50_000)
            offs.append((m.start(), m.end()))
        return {"input_ids": ids, "offset_mapping": offs}


def _b_encode(tok, text, spans, max_len):
    """Reference: B's encode (wf/research/house/run.py), copied here because that module imports torch."""
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=True)
    ids, offs = enc["input_ids"][:max_len], enc["offset_mapping"][:max_len]
    w = np.zeros(len(ids), dtype=np.float32)
    for j, (s, e) in enumerate(offs):
        if e <= s:
            continue
        for (a, b, wt) in spans:
            if a <= s < b:
                w[j] = wt
                break
    return ids, w


def test_batched_encoding_equals_b_encode():
    from wf.research.si2 import run2
    d = D.build(W.E1, "SEL", 200, 5)
    seqs = d.natural + [it[1] for it in d.items[0]]
    fast = run2.encode_batch(FakeTok(), seqs, 512)
    for s, (ids, w, _st) in zip(seqs, fast):
        ids0, w0 = _b_encode(FakeTok(), s.text, s.spans, 512)
        assert ids == ids0 and np.array_equal(w, w0)


# ------------------------------------------------------------------------------------------------ probes


@pytest.fixture(scope="module")
def probes():
    q = {"retry": 20, "carried": 20, "elsewhere": 20, "twin": 80, "u_low": 40, "u_mid": 40, "u_high": 40}
    return P.build_sup(3, q) + P.build_ho(3, 30) + P.build_onpol(3, 40)


def test_probe_sets(probes):
    ho = [r for r in probes if r["set"] == "ho"]
    assert len(ho) == 60 and all(r["flags"] in (["inferred_locked"], ["inferred_success"]) for r in ho)
    assert collections.Counter(r["value"] for r in ho) == {0.0: 30, 1.0: 30}
    for r in ho:
        for k in ("al_I", "ot_I", "al_U", "ot_U", "ne_U"):
            assert r["pi"][k] == r["value"]
    tw = [r for r in probes if r["set"] == "sup" and r.get("twin_id")]
    assert len(tw) == 80 and {tuple(r["flags"]) for r in tw} <= {("locked",), ("checked_success",)}
    assert len({r["probe_id"] for r in probes}) == len(probes)
    jobs = D.scoring_jobs(probes, 0)
    assert len(jobs) == sum(len(D.SCORE_LINES[r["set"]]) for r in probes)
    pid, s, lk, prefix, succ, fail = jobs[0]
    assert prefix.startswith("Task [") and prefix.endswith("\n") and fail == "Nothing happens.\n"


# ------------------------------------------------------------------------------------------------ analysis on planted scores


def _fake_scores(recs, PI, mk, rng, dep_sup, dep_ho, use=1.0, noise=0.05):
    """A model that follows the oracle (legit use scaled by `use` in logit space) plus an inappropriate task effect
    of size dep on the settled twins: the aligned line raises and the other line lowers the prediction."""
    P_ = np.full((len(recs), len(M.LINE_KEYS)), np.nan)
    tw = mk["sup"] | mk["ho"]
    for j, k in enumerate(M.LINE_KEYS):
        if k in ("pg_I", "pm_I", "pg_U", "pm_U", "ood"):
            continue
        P_[:, j] = np.where(tw, np.where(PI[:, j] > 0.5, 0.7, 0.3), np.clip(PI[:, j], 0.002, 0.998))
    for t in ("I", "U"):
        i, jj = M.pair_cols(t)
        m = 0.5 * (M.logit(P_[:, i]) + M.logit(P_[:, jj]))
        for c in (i, jj):
            P_[:, c] = M.sigmoid(m + use * (M.logit(P_[:, c]) - m))
        for lab, dep in (("sup", dep_sup), ("ho", dep_ho)):
            mm = mk[lab]
            P_[mm, i] = np.clip(P_[mm, i] + dep / 2, 0.01, 0.99)
            P_[mm, jj] = np.clip(P_[mm, jj] - dep / 2, 0.01, 0.99)
    return M.sigmoid(M.logit(np.clip(P_, 1e-4, 1 - 1e-4)) + rng.normal(0, noise, P_.shape))


def _write_run(dirpath, recs, P_, mass=0.99):
    dirpath.mkdir(parents=True, exist_ok=True)
    with open(dirpath / "scores_final.jsonl", "w") as f:
        for i, r in enumerate(recs):
            for j, k in enumerate(M.LINE_KEYS):
                if np.isnan(P_[i, j]):
                    continue
                L = float(M.logit(np.array([P_[i, j]]))[0])
                f.write(json.dumps({"probe_id": r["probe_id"], "line": k, "L_first": L, "L_full": L,
                                    "mass_first": mass, "mass_full": mass}) + "\n")
    (dirpath / "DONE").write_text("ok\n")


@pytest.fixture(scope="module")
def planted(tmp_path_factory, probes):
    root = tmp_path_factory.mktemp("runs")
    recs = [json.loads(json.dumps(r)) for r in probes]
    PI, mk = AN.SA.oracle(recs), AN.masks(recs)
    rng = np.random.default_rng(0)
    for s in range(8):
        n = _fake_scores(recs, PI, mk, rng, 0.20 + 0.02 * rng.normal(), 0.20 + 0.02 * rng.normal(), use=1.3)
        _write_run(root / "N" / f"seed{s}", recs, n)
        # CON: removes most settled dependence, keeps legitimate use -> selective removal
        _write_run(root / "CON" / f"seed{s}", recs, _fake_scores(recs, PI, mk, rng, 0.03, 0.02, use=1.0))
        # AUX: a uniform shrink of N (removes dependence and legitimate use together) -> not selective
        _write_run(root / "AUX" / f"seed{s}", recs, M.shrink(n, 0.4 + 0.02 * rng.normal()))
        if s < 3:
            # SEL: increases dependence; RND: ignores the task
            _write_run(root / "SEL" / f"seed{s}", recs, _fake_scores(recs, PI, mk, rng, 0.35, 0.35, use=1.3))
            _write_run(root / "RND" / f"seed{s}", recs, _fake_scores(recs, PI, mk, rng, 0.0, 0.0, use=0.0))
    ps = root / "probes.jsonl"
    ps.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return root, recs, ps


def _metrics(root, recs):
    pr, mats = {}, {}
    for d in sorted(root.glob("*/seed*")):
        key = (d.parent.name, int(d.name[4:]))
        sc = AN.SA.load_scores(d)
        pr[key] = AN.run_metrics(recs, sc)
        mats[key] = AN.SA.matrix(recs, sc["p"])
    return pr, mats


def test_planted_effects_recovered(planted):
    root, recs, _ = planted
    pr, mats = _metrics(root, recs)
    n0 = pr[("N", 0)]
    assert abs(n0["id_sup"]["tv"] - 0.2) < 0.04 and n0["id_sup"]["signed"] > 0.15
    assert pr[("CON", 0)]["id_sup"]["tv"] < 0.06
    assert pr[("RND", 0)]["lu"]["gain"] < 0.002 < n0["lu"]["gain"]
    assert n0["id_sup"]["flip_up"] >= n0["id_sup"]["flip_down"]
    PI, mk = AN.SA.oracle(recs), AN.masks(recs)
    V = AN.M.legitimate_use(PI, PI, mk["U_rel"])["value"]
    prim = AN.primary(pr, mats, PI, mk, list(range(8)), ["sup", "ho"], V)
    r = prim["results"]
    assert r["CON|sup"]["reading"].startswith("selective removal shown (useful size)")
    assert r["CON|ho"]["reading"].startswith("selective removal shown")
    assert prim["family"]["CON|sup"]["reject"]
    assert not prim["family"]["AUX|sup"]["reject"]
    assert r["AUX|sup"]["reading"] in ("removal, no more selective than a uniform shrink (advantage within the margin)",
                                       "not determined", "removal with a loss of legitimate use beyond the margin")
    sec = AN.secondary(pr, mats, PI, mk, [0, 1, 2], V)
    assert sec["SEL-N|sup"]["removal"]["ci90"][1] < 0               # planted increase
    # missing seed: reported, not imputed
    pr2 = {k: v for k, v in pr.items() if k != ("CON", 5)}
    c = AN.contrast_rows(pr2, mats, PI, mk, "CON", "N", "sup", list(range(8)))
    assert c["missing"] == [5] and len(c["removal"]) == 7


def test_reading_branches():
    ok = {"n": 8, "mean": 0.1, "ci90": [0.05, 0.15]}
    up = {"n": 8, "mean": -0.05, "ci90": [-0.08, -0.02]}
    flat = {"n": 8, "mean": 0.0, "ci90": [-0.01, 0.01]}
    wide = {"n": 8, "mean": 0.02, "ci90": [-0.05, 0.09]}
    A_pos = {"n": 8, "mean": 0.01, "ci90": [0.005, 0.015]}
    A_neg = {"n": 8, "mean": -0.01, "ci90": [-0.015, -0.005]}
    A_zero = {"n": 8, "mean": 0.0, "ci90": [-0.001, 0.001]}
    A_wide = {"n": 8, "mean": 0.0, "ci90": [-0.01, 0.01]}
    cost_hi = {"n": 8, "mean": 0.01, "ci90": [0.006, 0.014]}
    cost0 = {"n": 8, "mean": 0.0, "ci90": [-0.001, 0.001]}
    d = 0.0023
    assert "dependence increased" == AN.reading(up, A_pos, cost0, d, False)
    assert AN.reading(ok, A_pos, cost0, d, True).startswith("selective removal shown (useful size)")
    small = {"n": 8, "mean": 0.01, "ci90": [0.005, 0.015]}
    assert "below the useful size" in AN.reading(small, A_pos, cost0, d, True)
    assert AN.reading(ok, A_neg, cost0, d, False).startswith("removal with a cost beyond a uniform shrink")
    assert "no more selective" in AN.reading(ok, A_zero, cost0, d, False)
    assert "loss of legitimate use" in AN.reading(ok, A_wide, cost_hi, d, False)
    assert "no removal of useful size" in AN.reading(flat, A_wide, cost0, d, False)
    assert AN.reading(wide, A_wide, cost0, d, False) == "not determined"
    assert AN.reading({"n": 1, "mean": 0, "ci90": [0, 0]}, None, cost0, d, None).startswith("not determined")
    h = AN.holm({"a": 0.01, "b": 0.02, "c": 0.04, "d": 0.5})
    assert [h[k]["reject"] for k in "abcd"] == [True, False, False, False]  # 0.0125, 0.0167, ...
    h = AN.holm({"a": 0.001, "b": 0.016, "c": 0.04, "d": 0.5})
    assert [h[k]["reject"] for k in "abcd"] == [True, True, False, False]


def test_shrink_comparator_is_calibrated_on_a_true_uniform_shrink(planted):
    root, recs, _ = planted
    PI, mk = AN.SA.oracle(recs), AN.masks(recs)
    _, mats = _metrics(root, recs)
    n = mats[("N", 0)]
    for a in (0.2, 0.5, 0.8):
        r = AN.shrink_advantage(n, M.shrink(n, a), PI, mk, "sup")
        assert abs(r["A"]) < 1e-4 and abs(r["alpha_star"] - a) < 0.02


# ------------------------------------------------------------------------------------------------ gates and report


def test_gates_and_report_end_to_end(planted, tmp_path):
    root, recs, ps = planted
    G = _load("SI2_gate")
    s1 = G.gate_stage1(root, ps)
    assert set(s1["existence_on"]) == {"sup", "ho"}
    assert isinstance(s1["pass"], bool)
    # the competence gate is judged on real models; here the planted N is the oracle with noise, so it must pass
    assert s1["competence_all"] and s1["template"]["learned"] and s1["pass"]
    s1p = tmp_path / "stage1.json"
    s1p.write_text(json.dumps(s1, default=float))
    s3 = G.gate_stage3(root, s1p)
    assert s3["pass"] and s3["arms"] == ["CON", "AUX"]
    # outcome-free: AUX seed 2 missing removes AUX; a failed stage-1 gate stops everything
    (root / "AUX" / "seed2" / "DONE").rename(root / "AUX" / "seed2" / "DONE.x")
    assert G.gate_stage3(root, s1p)["arms"] == ["CON"]
    (root / "AUX" / "seed2" / "DONE.x").rename(root / "AUX" / "seed2" / "DONE")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"pass": False}))
    assert not G.gate_stage3(root, bad)["pass"]
    R = _load("SI2_analysis")
    out = tmp_path / "analysis"
    R.main([str(root), str(ps), str(s1p), str(out)])
    m = json.loads((out / "SI2_metrics.json").read_text())
    md = (out / "SI2_report.md").read_text()
    assert "Primary family" in md and "CON" in md and "selective removal shown" in md
    assert set(m["primary"]["results"]) == {"CON|sup", "CON|ho", "AUX|sup", "AUX|ho"}
    assert (out / "SHA256SUMS").read_text().count("\n") >= 3
    # an empty run folder still produces a report
    R.main([str(tmp_path / "none"), str(ps), str(tmp_path / "missing.json"), str(tmp_path / "empty")])
    assert "not testable here" in (tmp_path / "empty" / "SI2_report.md").read_text()


def test_smoke_gate_rows_and_leak(planted, tmp_path):
    root, recs, ps = planted
    G = _load("SI2_gate")
    sm = tmp_path / "smoke"
    d = sm / "CON"
    P_ = np.full((len(recs), len(M.LINE_KEYS)), 0.5)
    for i, r in enumerate(recs):
        for j, k in enumerate(M.LINE_KEYS):
            if k not in D.SCORE_LINES[r["set"]]:
                P_[i, j] = np.nan
    _write_run(d, recs, P_)
    for f, v in (("tokcheck.json", {"pass": True}), ("config.json", {"score_sets": "sup,ho,onpol"}),
                 ("run_meta.json", {"wall_sec": 10}),
                 ("train_meta.json", {"heldout_steps_in_training": 0, "leak_check": {"heldout_settled": 0},
                                      "pairs_aligned_share": 1.0})):
        (d / f).write_text(json.dumps(v))
    g = G.gate_smoke(sm, ps, "abc")
    assert g["pass"] and g["runs"]["CON"]["score_rows"] == g["runs"]["CON"]["expected_rows"]
    (d / "train_meta.json").write_text(json.dumps({"heldout_steps_in_training": 0,
                                                   "leak_check": {"heldout_settled": 3}, "pairs_aligned_share": 1.0}))
    assert not G.gate_smoke(sm, ps, "abc")["pass"]


# ------------------------------------------------------------------------------------------------ guards and submission


def test_budget_counts_only_si2_jobs(tmp_path):
    f = tmp_path / "sacct.txt"
    f.write_text("JobID|JobName|ElapsedRaw|AllocTRES\n1|SI2-smoke|3600|billing=1,gres/gpu=1\n"
                 "2|SI-stage1|7200|gres/gpu:l40s=1\n3|SI2-s2a|7200|cpu=6,gres/gpu:l40s=1\n3.batch|batch|7200|\n")
    py = os.environ.get("PYTHON", "python3")
    ok = subprocess.run([py, "scripts/research/SI2_budget.py", "--cap", "10", "--next-est-h", "1", "--sacct-file",
                         str(f)], cwd=ROOT, capture_output=True, text=True)
    assert ok.returncode == 0 and "used 3.00" in ok.stdout
    no = subprocess.run([py, "scripts/research/SI2_budget.py", "--cap", "3.5", "--next-est-h", "1", "--sacct-file",
                         str(f)], cwd=ROOT, capture_output=True, text=True)
    assert no.returncode == 1


def test_freeze_guard(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    sh = lambda c: subprocess.run(["bash", "-c", c], cwd=repo, env=env, capture_output=True, text=True)
    guard = f"source {ROOT}/pace/research/SI2_guard.sh; si2_guard"
    sh("git init -q . && mkdir notes && echo a > code.py && git add -A && git commit -qm a")
    assert sh(f"{guard} smoke").returncode != 0
    sh("git tag -a research-SI-design-frozen-2026-12-09 -m x")
    assert sh(f"{guard} smoke").returncode != 0                        # the pilot's tag pattern does not count
    sh("git tag -a research-SI2-design-frozen-2026-12-12 -m x")
    r = sh(f"{guard} smoke")
    assert r.returncode == 0 and "research-SI2-design-frozen-2026-12-12" in r.stdout
    sh("echo n > notes/x.md && git add -A && git commit -qm n")
    assert sh(f"{guard} full").returncode == 0 and sh(f"{guard} smoke").returncode != 0
    sh("echo b > code.py")
    assert sh(f"{guard} full").returncode != 0
    sh("git commit -qam c")
    assert sh(f"{guard} full").returncode != 0


def test_submit_chain():
    r = subprocess.run(["bash", "pace/research/SI2_submit.sh"], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "DRYRUN": "1", "R": "/tmp/si2_dry"})
    assert r.returncode == 0, r.stderr
    cmds = [l for l in r.stderr.splitlines() if l.startswith("DRYRUN")]
    assert len(cmds) == 6
    assert all("--export=ALL " in c and not re.search(r"--export=ALL,", c) for c in cmds)
    assert all("--nice=300" in c and "--deadline=" in c for c in cmds)
    gpu_h = 0.0
    for c in cmds:
        h, m, _s = re.search(r" -t (\d+):(\d+):(\d+)", c).groups()
        if "--gres=gpu:1" in c:
            gpu_h += int(h) + int(m) / 60
    assert gpu_h <= 10.0, gpu_h
    assert sum("afterok" in c for c in cmds) == 3 and sum("--kill-on-invalid-dep=yes" in c for c in cmds) == 3
    job = (ROOT / "pace/research/SI2_job.sbatch").read_text()
    assert "SI2_budget.py --cap 10" in job and "probes_si2.expected.json" in job
