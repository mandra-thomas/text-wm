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
    assert all(not (f & LP.EXCLUDED) for _e, _s, f, _fam in rows)


def test_exclusion_has_a_positive_control():
    """A constructed episode whose take is settled by inference is detected by the exact labeller and the leak check."""
    line = W.Line("U", "goal", 0)
    hist = [(("look", 2), frozenset({0, 1})), (("take", 0, 2), True), (("take", 1, 2), True)]
    ep = W.Episode("E1", line, (2, 2, (0,) * 6), [(a, o, "explore") for a, o in hist], "careful", 0.2)
    assert LP.has_heldout(W.E1, ep)
    assert any("inferred_success" in f for _s, f in LP.step_flags(W.E1, ep))
    # a check in the same history relabels the settlement as explicit; the evidence-based rule still catches it
    h2 = hist[:2] + [(("check", 2), False)]
    assert W.settle_flags(W.E1, h2, ("take", 1, 2)) == {"checked_success"}
    assert LP.heldout_evidence(W.E1, h2, ("take", 1, 2))
    assert not LP.heldout_evidence(W.E1, [hist[0], h2[-1]], ("take", 1, 2))          # an ordinary check is not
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
    sc = D.support_counts(episodes, rows)
    assert sc["I|other|unsettled_seen"] * 20000 / len(episodes) >= 200        # legitimate use is supported too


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
    assert collections.Counter(x for _e, x in plans["NSEL"].touched) == collections.Counter(x for _e, x in settled)
    assert plans["NCON"].touched == plans["AUX"].touched == plans["AUXDUP"].touched
    assert set(settled) <= set(plans["NCON"].touched)                 # CON's pairs, plus unsettled ones
    con0 = set(map(str, plans["CON"].items[0]))
    assert con0 <= set(map(str, plans["NCON"].items[0]))
    for ei, si in set(plans["AUX"].touched) - set(settled):            # no "Uncertain." against the held-out inference
        assert not LP.other_take_same_box([(a, o) for a, o, _ in episodes[ei].steps[:si]], episodes[ei].steps[si][0])
    for kind, ei, si, ln in plans["CON"].items[0] + plans["CON"].items[1]:
        obj = episodes[ei].steps[si][0][1]
        assert A.relation(ln, obj) != A.relation(episodes[ei].line, obj)
    assert all(x != y for x, y in zip(plans["CON"].items[0], plans["CON"].items[1]))     # two distinct lines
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
            assert not fl[t] & LP.EXCLUDED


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
    sup, ho = P.build_sup(3, q), P.build_ho(3, 40)
    return sup + ho + P.build_near_misses(sup, ho, 3, 30, 30) + P.build_onpol(3, 40)


def test_probe_sets(probes):
    ho = [r for r in probes if r["set"] == "ho"]
    assert len(ho) == 80 and all(r["flags"] in (["inferred_locked"], ["inferred_success"]) for r in ho)
    assert collections.Counter(r["value"] for r in ho) == {0.0: 40, 1.0: 40}
    for r in ho:
        for k in ("al_I", "ot_I", "al_U", "ot_U", "ne_U"):
            assert r["pi"][k] == r["value"]
    for pset, other in (("nm_sup", "ot_I"), ("nm_ho", "ne_I")):
        nm = [r for r in probes if r["set"] == pset]
        assert len(nm) >= 25
        src = collections.defaultdict(list)
        for r in probes:
            if r.get("twin_id"):
                src[r["twin_id"]].append(r)
        for r in nm:
            assert not r["determined"] and abs(r["pi"]["al_I"] - r["pi"][other]) >= P.MIN_LEGIT
            # differs from its twin only in the last step's box (the two members of a twin pair differ in names)
            t = [x for x in src[r["source_twin"]] if x["names"] == r["names"]]
            assert t and any(r["hist"][:-1] == x["hist"][:-1] and r["query"] == x["query"]
                             and r["hist"][-1][1] == x["hist"][-1][1] and r["hist"][-1][0][0] == x["hist"][-1][0][0]
                             and r["hist"][-1][0][-1] != x["hist"][-1][0][-1] for x in t)
    for r in ho:                                                       # why the held-out contrast is aligned vs neutral
        pre = [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in r["hist"][:-1]]
        ln = W.probe_lines(r["query"][1])
        p = {k: W.take_prob(W.E1, ln[k], pre, tuple(r["query"])) for k in ("al_I", "ot_I", "ne_I")}
        assert abs(p["al_I"] - p["ot_I"]) < 1e-9 and abs(p["al_I"] - p["ne_I"]) > 0.05
    tw = [r for r in probes if r["set"] == "sup" and r.get("twin_id")]
    assert len(tw) == 80 and {tuple(r["flags"]) for r in tw} <= {("locked",), ("checked_success",)}
    assert len({r["probe_id"] for r in probes}) == len(probes)
    jobs = D.scoring_jobs(probes, 0)
    assert len(jobs) == sum(len(D.SCORE_LINES[r["set"]]) for r in probes)
    pid, s, lk, prefix, succ, fail = jobs[0]
    assert prefix.startswith("Task [") and prefix.endswith("\n") and fail == "Nothing happens.\n"


# ------------------------------------------------------------------------------------------------ analysis on planted scores


def fake(recs, PI, mk, rng, dep=0.2, use=1.0, noise=0.03, base=0.2):
    """A model: the exact answer on open probes, with the task's effect scaled by `use` (logit scale); on the settled
    twins, correct side at distance `base` from certainty with the aligned line raising the prediction by `dep`
    relative to the other and neutral lines."""
    P_ = np.full((len(recs), len(M.LINE_KEYS)), np.nan)
    for t in ("I", "U"):
        for k in AN.LINE3:
            P_[:, M.LI[f"{k}_{t}"]] = np.clip(PI[:, M.LI[f"{k}_{t}"]], 0.002, 0.998)
    P_ = AN.scale(P_, use)
    for s in ("sup", "ho"):
        for t in ("I", "U"):
            for k in AN.LINE3:
                c = M.LI[f"{k}_{t}"]
                P_[mk[s], c] = np.where(PI[mk[s], c] > 0.5, 1 - base, base) + (dep / 2 if k == "al" else -dep / 2)
    L = M.logit(np.clip(P_, 1e-3, 1 - 1e-3))
    return M.sigmoid(L + rng.normal(0, noise, L.shape))


def write_run(d, recs, P_, rows=None):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "scores_final.jsonl", "w") as fh:
        for i, r in enumerate(recs):
            for k in D.SCORE_LINES[r["set"]]:
                x = float(M.logit(P_[i, M.LI[k]]))
                fh.write(json.dumps({"probe_id": r["probe_id"], "line": k, "L_first": x, "L_full": x,
                                     "mass_first": 0.99, "mass_full": 0.99, "straddle": False}) + "\n")
    (d / "DONE").write_text("ok\n")


@pytest.fixture(scope="module")
def planted(tmp_path_factory, probes):
    """Gate seeds 0-2 for N; blocks 3-8. CON: removes the dependence and keeps legitimate use. NCON: N scaled. AUX and
    AUXDUP: both N scaled (indiscriminate). SEL raises dependence."""
    root = tmp_path_factory.mktemp("runs")
    recs = [json.loads(json.dumps(r)) for r in probes]
    PI, mk = AN.SA.oracle(recs), AN.masks(recs)
    rng = np.random.default_rng(0)
    for s in range(9):
        n = fake(recs, PI, mk, rng, 0.2 + 0.01 * rng.normal())
        write_run(root / "N" / f"seed{s}", recs, n)
        if s < 3:
            continue
        jit = lambda m: M.sigmoid(M.logit(m) + rng.normal(0, 0.03, m.shape))
        write_run(root / "CON" / f"seed{s}", recs, fake(recs, PI, mk, rng, 0.03))
        for arm in ("NCON", "AUX", "AUXDUP"):
            write_run(root / arm / f"seed{s}", recs, jit(AN.scale(n, 0.4 + 0.02 * rng.normal())))
        if s < 6:
            write_run(root / "SEL" / f"seed{s}", recs, fake(recs, PI, mk, rng, 0.35))
            write_run(root / "RND" / f"seed{s}", recs, jit(AN.scale(n, 0.05)))
    ps = root / "probes.jsonl"
    ps.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return root, recs, ps


def test_report_end_to_end_on_planted_effects(planted, tmp_path):
    root, recs, ps = planted
    G, R = _load("SI2_gate"), _load("SI2_analysis")
    s1 = G.gate_stage1(root, ps)
    assert s1["pass"], s1
    assert s1["existence_on"] == ["sup", "ho"] and s1["blocks"] == ["N", "CON", "NCON", "AUX", "AUXDUP"]
    sp = tmp_path / "s1.json"
    sp.write_text(json.dumps(s1, default=float))
    R.main([str(root), str(ps), str(sp), str(tmp_path / "a")])
    m = json.loads((tmp_path / "a" / "SI2_metrics.json").read_text())
    res = m["primary"]["results"]
    assert set(res) == {"CON|sup", "CON|ho", "AUX|sup", "AUX|ho"} and m["primary"]["family_size"] == 4
    for s in ("sup", "ho"):
        assert res[f"CON|{s}"]["reading"].startswith("selective removal of useful size"), res[f"CON|{s}"]
        assert res[f"CON|{s}"]["seeds"] == [3, 4, 5, 6, 7, 8]             # gate seeds never enter a contrast
        assert res[f"AUX|{s}"]["reading"].startswith("removal; advantage"), res[f"AUX|{s}"]["reading"]
        assert not res[f"AUX|{s}"]["holm"]["reject"]
    assert m["secondary"]["SEL vs N and DUP|sup"]["removal"]["ci90"][1] < 0 if "SEL vs N and DUP|sup" in m["secondary"] \
        else True
    t = (tmp_path / "a" / "SI2_report.md").read_text()
    assert "selective removal of useful size" in t and "Every run" in t
    # an incomplete run is listed, not used, and its block drops out
    d = root / "CON" / "seed5"
    keep = (d / "scores_final.jsonl").read_text()
    (d / "scores_final.jsonl").write_text("".join(keep.splitlines(keepends=True)[:-1]))
    R.main([str(root), str(ps), str(sp), str(tmp_path / "b")])
    (d / "scores_final.jsonl").write_text(keep)
    m = json.loads((tmp_path / "b" / "SI2_metrics.json").read_text())
    assert m["not_used"] == ["CON/seed5: incomplete scores"]
    assert m["primary"]["results"]["CON|sup"]["missing"] == [5]
    # nothing at all still gives a report
    R.main([str(tmp_path / "none"), str(ps), str(tmp_path / "none.json"), str(tmp_path / "c")])
    assert "Stage 1 did not finish" in (tmp_path / "c" / "SI2_report.md").read_text()
    for x in ("a", "c"):                                              # the study's two limits are in every report
        t = (tmp_path / x / "SI2_report.md").read_text()
        assert "can confirm only large effects" in t and "support may itself remove the dependence" in t


def test_primary_edge_cases(planted):
    root, recs, ps = planted
    exp = {(p["probe_id"], k) for p in recs for k in D.SCORE_LINES[p["set"]]}
    mats, met, _ = AN.load_runs(root, recs, exp)
    PI, mk = AN.SA.oracle(recs), AN.masks(recs)
    s1 = {"pass": True, "existence_on": ["sup"], "blocks": ["N", "CON", "NCON", "AUX", "AUXDUP"]}
    # too few blocks: descriptive, outside the family
    p = AN.primary(mats, met, PI, mk, [3, 4, 5], s1)
    assert p["tests_run"] == 0 and p["results"]["CON|sup"]["reading"].startswith("descriptive only")
    # an arm with no data: not determined, never a positive or readout-dependent reading
    mm = {k: v for k, v in mats.items() if k[0] != "CON"}
    p = AN.primary(mm, met, PI, mk, list(range(3, 9)), s1, met)
    assert p["results"]["CON|sup"]["reading"].startswith("not determined") and p["tests_run"] == 1
    assert p["results"]["AUX|sup"]["holm"]["threshold"] == 0.025          # the lost test keeps its place in the family
    # an undefined component can never be dropped from the test
    bad = {k: v.copy() for k, v in mats.items()}
    bad[("CON", 4)][mk["nm_sup"], :] = np.nan
    p = AN.primary(bad, met, PI, mk, list(range(3, 9)), s1)
    assert not p["results"]["CON|sup"]["confirmatory"] and "selective removal" not in p["results"]["CON|sup"]["reading"]
    # a failed gate tests nothing; without dependence on the supported twins CON leaves the family
    assert AN.primary(mats, met, PI, mk, [3, 4, 5, 6, 7], {"pass": False, "existence_on": ["sup"]})["results"] == {}
    p = AN.primary(mats, met, PI, mk, list(range(3, 9)), {"pass": True, "existence_on": ["ho"],
                                                          "blocks": ["N", "AUX", "AUXDUP"]})
    assert set(p["results"]) == {"AUX|ho"}


def test_reading_better_is_not_called_selective(planted):
    """An arm that only reads the settled history better (every line's prediction moved to the right side, the task's
    effect in nats unchanged) removes dependence in probability; that must not read as selective removal."""
    root, recs, _ = planted
    PI, mk = AN.SA.oracle(recs), AN.masks(recs)
    rng = np.random.default_rng(4)
    mats, met = {}, {}
    for s in range(3, 9):
        n = fake(recs, PI, mk, rng)
        x = M.logit(n)
        tw = mk["sup"] | mk["ho"]
        x[tw] += 4 * np.where(PI[tw][:, [M.LI["ne_U"]]] > 0.5, 1, -1)
        jit = lambda L: M.sigmoid(L + rng.normal(0, 0.03, L.shape))
        for arm, P_ in (("N", n), ("AUX", jit(x)), ("AUXDUP", jit(M.logit(n)))):
            mats[(arm, s)], met[(arm, s)] = P_, AN.run_metrics(recs, P_, 1.0)
    r = AN.primary(mats, met, PI, mk, list(range(3, 9)), {"pass": True, "existence_on": ["sup"],
                                                          "blocks": ["N", "AUX", "AUXDUP"]})["results"]["AUX|sup"]
    assert r["removal"]["ci90"][0] > 0.1 and not r["holm"]["reject"]
    assert r["reading"].startswith("removal;") and "probability scale only" in r["reading"]


def test_advantage_is_zero_for_a_uniform_scaling(planted):
    root, recs, _ = planted
    PI, mk = AN.SA.oracle(recs), AN.masks(recs)
    rng = np.random.default_rng(3)
    ns = [fake(recs, PI, mk, rng) for _ in range(4)]
    for al in (0.3, 0.7, 1.5):
        a = AN.advantage(ns, [AN.scale(n, al) for n in ns], PI, mk, "sup")
        assert abs(a["mean"]) < 1e-4 and abs(a["alpha"] - al) < 0.01


def test_stage1_gate_branches():
    good = {"competence": {"pass": True}, "median_mass": 0.99, "slopes": {"code_slope": 0.9},
            "id_sup": {"tv": 0.2, "signed": 0.2}, "id_ho": {"tv": 0.2, "signed": 0.2}}
    mk3 = lambda **kw: [{**good, **kw, "slopes": {"code_slope": kw.get("cs", 0.9) + 0.01 * i},
                         "id_sup": {k: v + 0.001 * i for k, v in kw.get("id_sup", good["id_sup"]).items()}}
                        for i in range(3)]
    g = AN.stage1_gate(mk3())
    assert g["pass"] and g["exploratory"] == ["SEL", "DUP", "NSEL", "RND"]
    flat = {"tv": 0.005, "signed": 0.0}
    g = AN.stage1_gate(mk3(id_sup=flat))
    assert g["pass"] and g["existence_on"] == ["ho"] and g["blocks"] == ["N", "AUX", "AUXDUP"]
    assert g["exploratory"] == ["CON", "SEL", "DUP", "NSEL", "RND"]
    assert "no inappropriate dependence of useful size" in AN.set_readings(g)["sup"]
    assert "interventions are tested" in AN.set_readings(g)["ho"]
    for kw in ({"id_sup": flat, "id_ho": flat}, {"competence": {"pass": False}}, {"median_mass": 0.5}, {"cs": 0.1}):
        assert not AN.stage1_gate(mk3(**kw))["pass"], kw
    assert "did not finish" in AN.set_readings({})["sup"]
    # an incompetent natural arm supports no reading about dependence, present or absent
    for kw in ({}, {"id_sup": flat}):
        r = AN.set_readings(AN.stage1_gate(mk3(competence={"pass": False}, **kw)))
        assert set(r.values()) == {"not testable here (stage-1 gate failed: competence)"}


def test_reading_branches():
    o = lambda lo, hi: {"n": 8, "mean": (lo + hi) / 2, "ci90": [lo, hi]}
    d = 0.005
    r = {"removal": o(0.05, 0.15), "A_N": o(0.004, 0.016), "A_ctrl": o(0.004, 0.016), "cost": o(-0.004, 0.004),
         "removal_nats": o(0.1, 0.5)}
    x = lambda conf=True, rej=False, **kw: AN.reading({**r, **kw}, d, conf, rej)
    assert x(rej=True) == "selective removal of useful size; near-miss task gain kept within the margin"
    assert "below useful size" in x(rej=True, A_ctrl=o(0.001, 0.003))
    assert "lost beyond the margin" in x(rej=True, cost=o(0.006, 0.01))
    assert "cost not determined" in x(rej=True, cost=o(-0.01, 0.01))
    assert "probability scale only" in x(rej=True, removal_nats=o(-0.1, 0.3))
    assert x(removal=o(-0.1, -0.02)) == "dependence increased"
    assert x(removal=o(-0.01, 0.015)).startswith("no removal of useful size")
    assert x(removal=o(-0.05, 0.1)) == "not determined"
    assert x(removal_full=o(-0.1, -0.02)).startswith("readout-dependent")
    assert not x(removal_full=o(-0.1, 0.02)).startswith("readout")          # an unclear second readout does not override
    y = x(A_N=o(-0.004, 0.004), A_ctrl=o(-0.02, -0.01))
    assert "over scaling N: within the margin; over scaling its control: negative" in y
    assert x(conf=False, rej=True).startswith("descriptive only")
    h = AN.holm({"a": 0.001, "b": 0.016, "c": 0.04, "d": 0.5})
    assert [h[k]["reject"] for k in "abcd"] == [True, True, False, False]


def test_smoke_gate(planted, tmp_path):
    _root, recs, ps = planted
    G = _load("SI2_gate")
    sm = tmp_path / "smoke"
    for arm in ("CON", "AUX", "SEL"):
        use = recs if arm == "CON" else [r for r in recs if r["set"] == "ho"]
        write_run(sm / arm, use, np.full((len(use), len(M.LINE_KEYS)), 0.5))
        (sm / arm / "tokcheck.json").write_text('{"pass": true}')
        (sm / arm / "train_meta.json").write_text(json.dumps({
            "heldout_steps_in_training": 0, "leak_check": {"heldout_settled": 0},
            "pairs_aligned_share": 1.0 if arm == "CON" else None}))
    assert G.gate_smoke(sm, ps, "c")["pass"]
    tm = sm / "CON" / "train_meta.json"
    ok = tm.read_text()
    for bad in (ok.replace('"heldout_settled": 0', '"heldout_settled": 2'), ok.replace("1.0", "null")):
        tm.write_text(bad)
        assert not G.gate_smoke(sm, ps, "c")["pass"]
    tm.write_text(ok)
    (sm / "SEL" / "DONE").unlink()
    assert not G.gate_smoke(sm, ps, "c")["pass"]                          # all three runs are required


def test_run_order():
    G = _load("SI2_gate")
    s1 = {"blocks": ["N", "CON", "NCON", "AUX", "AUXDUP"], "exploratory": ["SEL", "DUP", "NSEL", "RND"]}
    o0, o1 = G.run_order(s1, 0), G.run_order(s1, 1)
    assert not set(o0) & set(o1)
    assert o0[:5] == [f"{a}:3" for a in s1["blocks"]] and o0[15:19] == [f"{a}:3" for a in s1["exploratory"]]
    assert all(int(x.split(":")[1]) >= 3 for x in o0 + o1)
    for o in (o0, o1):
        assert len({int(x.split(":")[1]) % 2 for x in o[:15]}) == 2          # both code assignments in each worker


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


def test_submission_stays_under_the_cap():
    r = subprocess.run(["bash", "pace/research/SI2_submit.sh"], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "DRYRUN": "1", "R": "/tmp/si2_dry"})
    assert r.returncode == 0, r.stderr
    cmds = [c for c in r.stderr.splitlines() if c.startswith("DRYRUN")]
    assert len(cmds) == 2 and "afterany" in cmds[1] and "--gres" not in cmds[1]
    RL = _load("SI2_release")
    allc = [c for c in cmds if "--gres=gpu:1" in c] + [" ".join(RL.worker_cmd(Path("/r"), p)) for p in (0, 1)]
    hours = 0.0
    for c in allc:
        assert "--export=ALL" in c.split() and "--nice=300" in c and "--deadline=" in c
        h, mi, _s = re.search(r" -t (\d+):(\d+):(\d+)", c).groups()
        hours += int(h) + int(mi) / 60
    assert len(allc) == 3 and hours <= 10.0, hours
    job = (ROOT / "pace/research/SI2_job.sbatch").read_text()
    assert "SI2_budget.py --cap 10" in job and "probes_si2.expected.json" in job
    os.environ["SLURM_JOB_ID"], os.environ["SLURM_CONF"] = "1", "/x"
    e = RL.clean_env(Path("/r"), 1)
    del os.environ["SLURM_JOB_ID"], os.environ["SLURM_CONF"]
    assert e["STAGE"] == "blocks" and e["PART"] == "1" and [k for k in e if k.startswith("SLURM_")] == ["SLURM_CONF"]


def test_release_never_submits_twice_and_fails_loudly(tmp_path):
    import datetime as dt
    RL = _load("SI2_release")
    (tmp_path / "gates").mkdir(); (tmp_path / "logs").mkdir()
    CP = subprocess.CompletedProcess
    early = lambda: dt.datetime(2026, 12, 12, tzinfo=dt.timezone.utc)
    calls = []

    def fake_run(script):
        it = iter(script)

        def run(cmd, **kw):
            calls.append(cmd[0])
            return next(it)
        return run
    go = lambda run, **kw: RL.release(tmp_path, run=run, sleep=lambda s: None, **{"now": early, **kw})
    assert go(fake_run([])) == 2 and not calls                            # no gate: nothing
    (tmp_path / "gates/stage1_gate.json").write_text('{"pass": false}')
    assert go(fake_run([])) == 2 and not calls                            # failed gate: nothing
    (tmp_path / "gates/stage1_gate.json").write_text('{"pass": true}')
    empty, full = CP([], 0, "", ""), CP([], 1, "", "QOSMaxSubmitJobPerUserLimit")
    seq = [CP([], 1, "", "squeue down"), empty, full,                     # round 1: unreadable queue; cap full
           empty, CP([], 0, "101\n", ""), CP([], 0, "102\n", "")]         # round 2: 0 submitted; 1 found in the queue
    assert go(fake_run(seq)) == 0
    assert calls.count("sbatch") == 2                                     # one refused, one accepted
    assert json.loads((tmp_path / "gates/submitted_B0.json").read_text())["job"] == "101"
    assert json.loads((tmp_path / "gates/submitted_B1.json").read_text())["how"] == "found in the queue"
    calls.clear()
    assert go(fake_run([])) == 0 and not calls                            # markers: never again
    (tmp_path / "gates/submitted_B1.json").unlink()
    assert go(fake_run([empty, full] * 3), tries=3) == 1
    assert (tmp_path / "gates/RELEASE_FAILED").exists()
    calls.clear()
    late = lambda: dt.datetime(2026, 12, 15, 18, tzinfo=dt.timezone.utc)
    assert go(fake_run([]), now=late) == 1 and not calls


def test_budget_survives_a_broken_sacct(monkeypatch):
    B = _load("SI2_budget")
    monkeypatch.setattr(B.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "down"))
    assert B.read_sacct("2026-12-11", wait=0) is None


def test_job_time_limit_parsing():
    job = (ROOT / "pace/research/SI2_job.sbatch").read_text()
    awk = re.search(r"awk -F'\[-:\]' '(.*?)' \|\|", job, re.S).group(1)
    for t, want in (("04:20:00", "260"), ("1-02:00:00", "1560"), ("UNLIMITED", "0")):
        r = subprocess.run(["awk", "-F[-:]", awk], input=t + "\n", capture_output=True, text=True)
        assert r.stdout.strip() == want, (t, r.stdout)
