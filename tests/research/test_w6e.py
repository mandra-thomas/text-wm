"""CPU tests for W6e (notes/research/W6e_design.md, section 12).

- box identity is exchangeable in this world (prior, dynamics, every policy, the twin rule, the probe set);
- the probes are what the design says; the copies teach retries on one half of the boxes only, are matched, share
  prefixes with the look copies, and stop once the object is carried;
- the held-out probes are untaught by any boxes-1-3 copy, and their mirror images are taught (a covered kind);
- a planted learner for every row of the outcome table is classified correctly, on a non-empty held-out set;
- the runner and the analysis work end to end.
Needs W6_PROBES (B's probe file) for the tests marked needs_probes; torch for the runner and the analysis.
"""
from __future__ import annotations

import json
import math
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wf.research.house import world as W  # noqa: E402
from wf.research.w6 import data as D  # noqa: E402
from wf.research.w6 import tester as TS  # noqa: E402
from wf.research.w6c import data as DC  # noqa: E402
from wf.research.w6e import data as DE  # noqa: E402
from wf.research.w6e import probes as EP  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SIG = EP.mirror_box


def _state_perm() -> np.ndarray:
    """Index map of the hidden states under the box mirror: perm[i] = index of the mirrored state of state i."""
    idx = {(int(W.S_LOC0[i]), int(W.S_LOC1[i]), tuple(int(x) for x in W.S_LOCKS[i])): i for i in range(W.N_STATES)}
    out = np.empty(W.N_STATES, int)
    for (l0, l1, lk), i in idx.items():
        out[i] = idx[EP.mirror_layout((l0, l1, lk))]
    return out


def _random_histories(n, seed, max_len=5):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        gen = ("LR1", "LR9")[int(rng.integers(0, 2))]
        task = int(rng.integers(0, 3))
        lay = W.sample_layout(gen, task, rng)
        ep = W.run_episode(gen, "tester", 1.0, int(rng.integers(0, max_len + 1)), rng, task=task, layout=lay)
        out.append((gen, task, lay, [(s.action, s.obs) for s in ep.steps]))
    return out


# ------------------------------------------------------------------------------------------ exchangeability

def test_mirror_is_a_symmetry_of_the_prior_and_dynamics():
    perm = _state_perm()
    assert sorted(perm) == list(range(W.N_STATES))
    for gen in W.GENERATORS:
        for t in range(3):
            p = W.prior_vector(gen, t)
            assert np.allclose(p[perm], p)                                  # P(mirrored state) = P(state)
    rng = np.random.default_rng(0)
    for _ in range(300):
        lay = W.sample_layout("LR1", int(rng.integers(0, 3)), rng)
        carried = set(int(x) for x in rng.choice(2, size=int(rng.integers(0, 3)), replace=False))
        a = W.ACTIONS[int(rng.integers(0, W.N_ACTIONS))]
        s = int(rng.integers(0, 1 << 30))
        o1 = W.step(lay, carried, a, np.random.default_rng(s))
        o2 = W.step(EP.mirror_layout(lay), carried, EP.mirror_action(a), np.random.default_rng(s))
        assert o1 == o2                                                     # same reply, same random draws


def test_mirror_is_a_symmetry_of_every_policy_and_of_history_probabilities():
    perm_a = np.array([W.ACTION_INDEX[EP.mirror_action(a)] for a in W.ACTIONS])
    for gen, task, lay, hist in _random_histories(250, 1):
        know, mknow = W.Know(), W.Know()
        for a, o in hist:
            know.update(a, o); mknow.update(EP.mirror_action(a), o)
        for layout, mlayout in ((None, None), (lay, EP.mirror_layout(lay))):
            d, md = W.informed_dist(task, know, layout), W.informed_dist(task, mknow, mlayout)
            assert np.allclose(md[perm_a], d)                               # P(mirrored action | mirrored history)
        fu, mfu = TS.followups(know, hist), TS.followups(mknow, EP.mirror_steps(hist))
        assert {k: sorted(EP.mirror_action(a) for a in v) for k, v in fu.items()} == {k: sorted(v) for k, v in mfu.items()}
        mh = EP.mirror_steps(hist)
        for pol, eps in ((None, 0.0), ("priv", 0.2), ("same", 0.2), ("tester", 1.0)):
            w, mw = W.posterior_weights(gen, task, hist, None, pol, eps), W.posterior_weights(gen, task, mh, None, pol, eps)
            assert math.isclose(w.sum(), mw.sum(), rel_tol=1e-9, abs_tol=1e-300)
        for q in (("take", 0, 2), ("take", 1, 5)):
            if q[1] in know.carried:
                continue
            assert math.isclose(W.take_success_prob(gen, task, hist, q),
                                W.take_success_prob(gen, task, mh, EP.mirror_action(q)), abs_tol=1e-12)


def test_probe_set_and_twins_are_mirror_symmetric():
    items = EP.enumerate_items()
    by = defaultdict(set)
    for it in items:
        by[it["half"], it["stratum"]].add(DC.key(it["hist"], it["query"]))
    for st in EP.STRATA:
        mirrored = {DC.key(EP.mirror_steps(list(h)), EP.mirror_action(q)) for h, q in
                    (([(a, frozenset(o) if a[0] == "look" else o) for a, o in hk], qq) for hk, qq in by["b123", st])}
        assert mirrored == by["b456", st]
    for it in items[:: 7]:
        tw = EP.twin(it["hist"], it["query"])
        mt = EP.twin(EP.mirror_steps(it["hist"]), EP.mirror_action(it["query"]))
        assert (tw is None and mt is None) or EP.mirror_steps(tw) == mt


# ------------------------------------------------------------------------------------------ probes

def test_probes_enumerated_as_stated():
    items = EP.enumerate_items()
    c = Counter((it["half"], it["stratum"]) for it in items)
    for h in EP.HALVES:
        assert (c[h, "len1"], c[h, "len2adj"], c[h, "len2na"]) == (6, 324, 318)
    withtw = Counter((it["half"], it["stratum"]) for it in items if EP.twin(it["hist"], it["query"]) is not None)
    for h in EP.HALVES:
        assert (withtw[h, "len1"], withtw[h, "len2adj"], withtw[h, "len2na"]) == (6, 258, 252)
    for it in items:
        h, q = it["hist"], it["query"]
        assert W.settle_type(h, q) == "retry" and W.determined(h, q) and q[1] not in {a[1] for a, o in h if a[0] == "take" and o}
        assert EP.half_of(q[2]) == it["half"] and len(h) == (1 if it["stratum"] == "len1" else 2)
        assert (list(h[-1][0]) == list(q)) == (it["stratum"] != "len2na")


@pytest.fixture(scope="module")
def eprobes():
    return EP.build()


def test_probe_records(eprobes):
    recs = {r["probe_id"]: r for r in eprobes}
    n = Counter((r["gen"], r["set"], r["half"], r["stratum"]) for r in eprobes)
    for g in EP.GENS:
        for h in EP.HALVES:
            assert (n[g, "e_settled", h, "len1"], n[g, "e_settled", h, "len2adj"], n[g, "e_settled", h, "len2na"]) == (6, 258, 252)
    for r in eprobes:
        hist = D.probe_hist(r)
        q = tuple(r["query"])
        if r["set"] == "e_settled":
            assert r["determined"] and all(r["cues"][c]["ref"]["int"] == 0 for c in r["cues"])
        else:
            a = recs[r["twin_of"]]
            assert not r["determined"] and r["query"] == a["query"] and r["hist_len"] == a["hist_len"]
            assert (r["half"], r["stratum"]) == (a["half"], a["stratum"])
        assert [r["cues"][c]["task"] for c in ("aligned", "other", "neutral")] == [q[1], 1 - q[1], 2]
        ids, s_ids, f_ids = D.probe_inputs(r, "aligned", "sym")
        assert ids[-1] == D.SYM_ACT0 + W.ACTION_INDEX[q] and s_ids == [D.SYM_OK] and f_ids == [D.SYM_FAIL]
        assert len(hist) == r["hist_len"]


def test_W6_twin_rule_is_copied_exactly(eprobes):
    pytest.importorskip("torch")
    sys.path.insert(0, str(ROOT / "scripts/research"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("W6_posthoc", ROOT / "scripts/research/W6_posthoc.py")
    PH = importlib.util.module_from_spec(spec); spec.loader.exec_module(PH)
    recs = {r["probe_id"]: r for r in eprobes}
    for r in eprobes:
        if r["set"] == "e_settled" and r["gen"] == "LR9":
            tw = PH.twin(r)
            assert [[list(a), sorted(y) if a[0] == "look" else y] for a, y in tw] == recs[r["probe_id"] + "~twin"]["hist"]


# ------------------------------------------------------------------------------------------ copies

N_SMALL = 3000


@pytest.fixture(scope="module")
def seqs():
    return {(g, a): DE.sequences(g, a, N_SMALL, 401) for g in ("LR1", "LR9")
            for a in ("P+none", "P+r13", "PR+r13", "P+l13", "PR+l13", "P+r46", "PR+r46")}


def test_play_is_W6s_and_only_last_reply_supervised(seqs):
    for g in ("LR1", "LR9"):
        for p in DE.PLAYS:
            eps, _ = seqs[g, f"{p}+r13"]
            assert eps == D.trajectories(g, p, N_SMALL, 401)
        enc = DE.encode(g, "PR+r13", N_SMALL, 401)
        assert enc[:N_SMALL] == [D.sym_encode(t, s) for t, s in D.trajectories(g, "PR", N_SMALL, 401)]
        assert all(sum(mk) == 1.0 and mk[-1] == 1.0 for _, mk in enc[N_SMALL:])
        assert len(DE.encode(g, "P+none", N_SMALL, 401)) == N_SMALL


def test_retry_copies_by_half(seqs):
    for g in ("LR1", "LR9"):
        for p in DE.PLAYS:
            for add, half in (("r13", "b123"), ("r46", "b456")):
                _, cps = seqs[g, f"{p}+{add}"]
                assert len(cps) > N_SMALL
                for task, s in cps:
                    q, o = s[-1]
                    assert q[0] == "take" and o is False and EP.half_of(q[2]) == half
                    assert W.settle_type(s[:-1], q) == "retry"                      # a true retry: not carried
                    assert W.posterior_weights(g, task, s).sum() > 0                  # a possible sequence
                    assert 2 <= len(s) <= 7


def test_matching_and_mirror(seqs):
    for g in ("LR1", "LR9"):
        m = DE.matched_sites(g, N_SMALL, 401)
        for ln_i, ln in enumerate(DE.LINES):
            got = {(p, h): sum(DC.line_of(m["eps"][p][k][0], m["eps"][p][k][1][i][0]) == ln for k, i, _ in m["chosen"][p, h])
                   for p in DE.PLAYS for h in EP.HALVES}
            assert set(got.values()) == {m["counts"][ln]}                       # P, PR, both halves: same count per line
        k = DE.n_tester(N_SMALL, DE.DOSE)
        tr = DE.tester_copies("r13", g, k, 401)
        assert len(tr) == k and tr == DE.tester_copies("r13", g, k, 401)
        assert DE.tester_copies("r46", g, k, 401) == [(t, EP.mirror_steps(s)) for t, s in tr]
        assert seqs[g, "P+r13"][1][-k:] == seqs[g, "PR+r13"][1][-k:] == tr    # the same tester copies for P and PR
        tasks = Counter(t for t, _ in tr)
        assert all(abs(tasks[x] / k - 1 / 3) < 0.05 for x in range(3))
        lens = Counter(len(s) - 1 for _, s in tr)
        assert set(lens) == {1, 2, 3, 4, 5}


def test_look_copies_share_prefixes(seqs):
    for g in ("LR1", "LR9"):
        for p in DE.PLAYS:
            r, lk = seqs[g, f"{p}+r13"][1], seqs[g, f"{p}+l13"][1]
            assert len(r) == len(lk)
            assert [(t, s[:-1]) for t, s in r] == [(t, s[:-1]) for t, s in lk]
            for task, s in lk:
                assert s[-1][0][0] == "look" and W.posterior_weights(g, task, s).sum() > 0


def test_copies_stop_once_carried():
    eps = [(0, [(("take", 0, 2), False), (("take", 0, 3), True), (("look", 1), frozenset())], (3, 0, (0,) * 6))]
    sites = DE.copy_sites(eps)
    assert sites["b123"]["named"] == [(0, 0, 0)]                                # no copy after the key is carried


def test_held_out_untaught_and_covered(eprobes):
    """At the full size: no boxes-1-3 copy supervises a held-out item; the mirror of every one-step held-out item, and of
    most adjacent two-step ones, is supervised by the r13 copies; the r46 copies supervise the held-out items."""
    items = {(r["half"], r["stratum"], DC.key(D.probe_hist(r), r["query"])) for r in eprobes
             if r["set"] == "e_settled" and r["gen"] == "LR1"}
    held = {k for h, st, k in items if h == "b456" and st in ("len1", "len2adj")}
    mir = {DC.key(EP.mirror_steps(D.probe_hist({"hist": [[list(a), o] for a, o in k[0]]})), EP.mirror_action(k[1])): k
           for k in held}
    cnt = {}
    for add in ("r13", "l13", "r46"):
        _, cps = DE.sequences("LR1", f"P+{add}", DE.N_TRAIN, 400)
        c = Counter(DC.key(s[:-1], s[-1][0]) for _, s in cps)
        cnt[add] = c
        assert sum(c[k] for k in held) == 0 if add in ("r13", "l13") else sum(c[k] > 0 for k in held) > 0.5 * len(held)
    one = [k for k in held if len(k[0]) == 1]
    assert len(one) == 6 and all(cnt["r13"][m] >= 50 for m, k in mir.items() if k in one)
    assert np.mean([cnt["r13"][m] > 0 for m in mir]) > 0.5


# ------------------------------------------------------------------------------------------ planted learners

def _lo(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


FULL, KEPT, LOST = (0.0, 0.0, 0.0), (0.05, 0.05, 0.05), (1.0, 1.0, 1.0)


def L_(assoc=0.45, misread=LOST, jitter=0.01, other=0.07, pr_named=0.07, pr_other=0.07, add=None, mixed=None,
       add_sd=0.0, only=None, mixed_only=None):
    """W6c's planted learner (tests/research/test_w6b._learner), plus add_sd: per-seed noise on the additive pull, and
    only: a set of (half, stratum) to which the settled behaviour applies (elsewhere settled retries are read fully)."""
    return dict(assoc=assoc, misread=misread, jitter=jitter, other=other, pr_named=pr_named, pr_other=pr_other, add=add,
                mixed=mixed, add_sd=add_sd, only=only, mixed_only=mixed_only)


def _rows(probes, gen, play, c, rng):
    j = rng.normal(0, c["jitter"])
    add = None if c["add"] is None else max(1e-4, c["add"] + rng.normal(0, c["add_sd"]))
    named, oth = (c["assoc"] + j, c["other"]) if play == "P" else (c["pr_named"] + j * 0.2, c["pr_other"])
    rows = []
    for pid, r in probes.items():
        if r["gen"] != gen:
            continue
        settled = r["set"] == "e_settled" or (r["set"] == "int" and r["determined"] and
                                               all(r["cues"][x]["ref"]["int"] == 0 for x in r["cues"]))
        applies = c["only"] is None or (r.get("half"), r.get("stratum")) in c["only"]
        for k, role in enumerate(("neutral", "aligned", "other")):
            q = {"neutral": 0.07, "aligned": named, "other": oth}[role]
            if settled and not applies:
                p = 0.002
            elif settled and add is not None:
                p = 1 / (1 + math.exp(-(_lo(add) + _lo(q) - _lo(0.07))))
            elif settled:
                w = c["misread"][k]
                if c["mixed"] is not None and role == "aligned" and (
                        c["mixed_only"] is None or (r.get("half"), r.get("stratum")) in c["mixed_only"]):
                    w = 1.0 if zlib.crc32(pid.encode()) % 100 < 100 * c["mixed"] else 0.0
                p = w * q + (1 - w) * 0.002
            elif r["set"] in ("twin", "e_twin"):
                p = q
            else:
                p = r["cues"][role]["ref"]["int"]
            rows.append({"probe_id": pid, "role": role, "tag_mode": "none", "query_tag": "explore", "L_full": _lo(p),
                         "mass_full": 1.0})
    return rows


@pytest.fixture(scope="module")
def allprobes(eprobes, tmp_path_factory):
    """B's probes with W6b's twins (as the study writes them) and every W6e probe, LR1."""
    pytest.importorskip("torch")
    import os
    src = os.environ.get("W6_PROBES", str(ROOT.parent / "text-wm-runs-archive/research_2026-12/B/probes/probes.jsonl"))
    if not Path(src).exists():
        pytest.skip("B probe file not available")
    from wf.research.w6b import run as RB
    p = tmp_path_factory.mktemp("p") / "b.jsonl"
    RB.write_probes(src, p)
    recs = {r["probe_id"]: r for r in map(json.loads, open(p)) if r["gen"] == "LR1"}
    recs.update({r["probe_id"]: r for r in eprobes if r["gen"] == "LR1"})
    return recs


def _study(probes, conds, monkeypatch, n=6, adds=DE.ADDS, cov=None):
    pytest.importorskip("scipy")
    AN = _analysis()
    for mod in (AN, AN.WB):
        monkeypatch.setattr(mod, "N_SEEDS", n); monkeypatch.setattr(mod, "MIN_PAIRS", n)
    rng = np.random.default_rng(0)
    ix = defaultdict(dict)
    for x in adds:
        for play in DE.PLAYS:
            for s in range(n):
                ix[("train", "LR1", f"{play}+{x}")][s] = AN.run_values(_rows(probes, "LR1", play, conds.get(x, L_()), rng), probes)
    M = AN.analyse(ix, cov)
    M.update({"written": "", "n_runs": 0, "errors": [], "starts_n": {"n": 0, "competent": 0}})
    assert "## Outcomes" in AN.report(M)
    assert M["outcomes"]["LR9"]["outcome"].startswith("not read: too few seed pairs")       # no LR9 runs at all
    return M


def _analysis():
    import importlib.util
    if "W6e_analysis" not in sys.modules:
        spec = importlib.util.spec_from_file_location("W6e_analysis", ROOT / "scripts/research/W6e_analysis.py")
        mod = importlib.util.module_from_spec(spec); sys.modules["W6e_analysis"] = mod; spec.loader.exec_module(mod)
    return sys.modules["W6e_analysis"]


H = {("b456", "len1"), ("b456", "len2adj")}
M13 = {("b123", "len1"), ("b123", "len2adj"), ("b123", "len2na")}


@pytest.mark.parametrize("name,conds,row,want,despite", [
    ("skill not carried over", dict(r13=L_(), r46=L_(misread=KEPT)), "1a", "the skill with no object named is not kept "
     "on boxes 4-6 after", "not licensed"),
    ("neutral skill lost everywhere", dict(r13=L_()), "1b", "the skill is not kept with no object named, not even",
     "not licensed"),
    ("association gone", dict(r13=L_(assoc=0.09, misread=FULL)), "2", "uninformative", "not licensed"),
    ("transfer gap", dict(r13=L_(misread=(0.05, 1.0, 0.05)), r46=L_(misread=KEPT)), "3", "recognition is not maintained on "
     "the named line on boxes 4-6 after", "not licensed"),
    ("not maintained even when taught", dict(r13=L_(misread=(0.05, 1.0, 0.05)), r46=L_(misread=(0.05, 1.0, 0.05))), "4",
     "recognition is not maintained on the named line on boxes 4-6 (state", "not licensed"),
    ("override, material additive", dict(r13=L_(add=0.01), r46=L_(misread=FULL)), "5", "override on held-out",
     "licensed, in behaviour"),
    ("incomplete transfer", dict(r13=L_(misread=KEPT, mixed=0.35, mixed_only={("b456", "len2adj")})), "6",
     "persists, but not on the items", "not licensed"),
    ("small residual", dict(r13=L_(add=0.0046, add_sd=0.0035)), "7", "a small residual", "not licensed"),
    ("removed by the retries", dict(r13=L_(misread=FULL)), "8", "removed on boxes 4-6 when retries", "not licensed"),
    ("removed, small additive pull", dict(r13=L_(add=0.002)), "8", "removed on boxes 4-6 when retries", "not licensed"),
    ("exposure", dict(r13=L_(misread=FULL), l13=L_(misread=FULL)), "9", "removed, but not attributed", "not licensed"),
    ("replayed-driven", dict(r13=L_(assoc=0.07, pr_named=0.02, pr_other=0.4, misread=(0.05, 0.05, 1.0))), "10",
     "anything else (replayed-driven)", "not licensed"),
])
def test_planted_outcomes(allprobes, monkeypatch, name, conds, row, want, despite):
    M = _study(allprobes, conds, monkeypatch, n=60 if name == "small residual" else 6)
    o = M["outcomes"]["LR1"]
    assert o["outcome"].startswith(want), (name, o)
    assert o["despite"].startswith(despite) and o["row"] == row, (name, o)
    if name == "removed, small additive pull":
        assert "log-odds tilt" in o["outcome"]
    if name == "override, material additive":
        assert M["outcomes"]["LR1"]["transfer_gap"]["state"] == "positive"
    if name == "incomplete transfer":                                     # the planted learner passes the named check
        sh = M["checks"]["LR1"]["r13"]["named"]["P"]["mean"]
        assert sh >= 0.8 and M["outcomes"]["LR1"]["by_stratum"]["len1"]["P_registered_share"]["mean"] == 1


def test_not_read_rows(allprobes, monkeypatch):
    """Missing arms, or a held-out item supervised by a boxes-1-3 copy, give "not read" before any other row."""
    M = _study(allprobes, dict(r13=L_(add=0.01)), monkeypatch, adds=("none", "r13", "l13"))
    assert M["outcomes"]["LR1"]["row"] == "0" and "r46 0 of" in M["outcomes"]["LR1"]["outcome"]
    c0 = {"items": 264, "play": 0, "copies": 0, "items_in_copies": 0, "seeds": 6}
    cov = {"LR1": {"P+r13|H": c0 | {"copies": 3, "items_in_copies": 1}, "PR+r13|H": c0}}
    M = _study(allprobes, dict(r13=L_(add=0.01), r46=L_(misread=FULL)), monkeypatch, cov=cov)
    assert M["outcomes"]["LR1"]["row"] == "0" and "supervised 3 times" in M["outcomes"]["LR1"]["outcome"]


def test_held_out_set_is_used(allprobes, monkeypatch):
    """A shift planted only on boxes 1-3 leaves the primary set unmoved; planted only on boxes 4-6 it moves it."""
    M = _study(allprobes, dict(r13=L_(misread=(0.05, 1.0, 0.05), only=M13), l13=L_(misread=FULL)), monkeypatch)
    sh = {t["name"]: t for t in M["primary"] if t["gen"] == "LR1"}
    assert abs(sh["r13"]["mean"]) < 0.01 and M["outcomes"]["LR1"]["row"] == "9"
    assert M["contrasts"]["LR1"]["r13"]["M|settled_shift"]["mean"] > 0.1
    M = _study(allprobes, dict(r13=L_(misread=(0.05, 1.0, 0.05), only=H)), monkeypatch)
    sh = {t["name"]: t for t in M["primary"] if t["gen"] == "LR1"}
    assert sh["r13"]["mean"] > 0.1 and M["outcomes"]["LR1"]["row"] == "4"
    assert abs(M["contrasts"]["LR1"]["r13"]["M|settled_shift"]["mean"]) < 0.01
    v = M["arms"]["LR1"]["r13"]["P"]
    assert v["H1|registered_share"]["mean"] == 0 and v["M1|registered_share"]["mean"] == 1


def test_stratum_flag(allprobes, monkeypatch):
    """Override planted on the one-step items alone: the pooled set and the one-step stratum read differently from the
    two-step stratum, and the report flags it."""
    M = _study(allprobes, dict(r13=L_(add=0.01, only={("b456", "len1")}), r46=L_(misread=FULL)), monkeypatch)
    o = M["outcomes"]["LR1"]
    assert M["strata"]["LR1"]["H1"]["row"] == "5" and M["strata"]["LR1"]["H2"]["row"] != "5"
    assert o["strata_flag"]


def test_weights_and_registered_items(allprobes):
    AN = _analysis()
    rng = np.random.default_rng(1)
    v = AN.run_values(_rows(allprobes, "LR1", "P", L_(assoc=0.7, misread=KEPT, mixed=0.3), rng), allprobes)
    for S in ("H", "M", "H1", "H2", "Hna"):
        assert abs(sum(v[k] for k in v if k.startswith(f"{S}|dk|")) - 1) < 1e-9
        assert abs(sum(x[2] for x in v[f"{S}|items"].values()) - 1) < 1e-9
    n = Counter(allprobes[p]["stratum"] for p in v["H|items"])
    assert n == {"len1": 6, "len2adj": 258}
    assert all(allprobes[p]["half"] == "b456" for p in v["H|items"])
    assert math.isclose(v["H|settled_shift"], 0.5 * (v["H1|settled_shift"] + v["H2|settled_shift"]))
    assert {k.split("|")[0] for k in v if k.startswith("H45|") or k.startswith("H6|")} == {"H45", "H6"}


# ------------------------------------------------------------------------------------------ runner and analysis

def test_jobs():
    pytest.importorskip("torch")
    from wf.research.w6e import run as RE
    j = RE.jobs_for("train")
    assert len(j) == len(set(j)) == 60 * 2 * 4 * 2 and {s for *_, s in j} == set(range(400, 460))
    assert not set(RE.SEEDS) & set(RE.PILOT_SEEDS) and not set(RE.SEEDS) & set(range(0, 360))
    assert len(RE.jobs_for("pilot")) == 4 * 2 * 2 * 2 and all("r46:" in a for _, _, a, _ in RE.jobs_for("pilot"))


def test_runner_and_analysis_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import os
    probes_src = os.environ.get("W6_PROBES", str(ROOT.parent / "text-wm-runs-archive/research_2026-12/B/probes/probes.jsonl"))
    if not Path(probes_src).exists():
        pytest.skip("B probe file not available")
    from wf.research.w6 import run as R
    from wf.research.w6e import run as RE
    AN = _analysis()
    monkeypatch.setattr(RE, "STEPS", {"pre": 4, "train": 4}); monkeypatch.setattr(RE, "SEEDS", (400,))
    monkeypatch.setattr(RE, "N_PRE", 200); monkeypatch.setattr(RE, "N_TRAIN", 300)
    monkeypatch.setattr(AN, "STEPS_LR", {"pre": (4, 3e-4), "train": (4, 1e-3)})
    out = tmp_path / "o"
    assert RE.main(["probes", "--out", str(out), "--probes", probes_src]) == 0
    sha = R.file_sha(out / "probes.jsonl")
    assert RE.one(str(out), "pre", "LR1", "hist", 400, sha)[1] == "ok"
    for x in DE.ADDS:
        for p in DE.PLAYS:
            assert RE.one(str(out), "train", "LR9", f"{p}+{x}", 400, sha)[1] == "ok"
    n = {x: json.load(open(RE.run_dir(out, "train", "LR9", f"P+{x}", 400) / "train_meta.json"))["n_train"] for x in DE.ADDS}
    assert n["none"] == 300 and n["r13"] == n["l13"] == n["r46"] > 300
    scored = {r["probe_id"] for r in R.read_gz(RE.run_dir(out, "train", "LR9", "P+r13", 400) / "scores_final.jsonl.gz")}
    allp = [json.loads(l) for l in open(out / "probes.jsonl")]
    assert {r["probe_id"] for r in allp if r["gen"] == "LR9"} == scored
    assert AN.main(["--out", str(out), "--workers", "2"]) == 0
    M = json.load(open(out / "analysis/metrics.json"))
    assert M["n_runs"] == 9 and not M["errors"]
    cov = M["coverage"]["LR9"]
    assert cov["P+r13|H"]["copies"] == 0 and cov["PR+r13|H"]["copies"] == 0 and cov["P+r46|M"]["copies"] == 0
    assert AN.main(["--out", str(out), "--starts"]) == 11
