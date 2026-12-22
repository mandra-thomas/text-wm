"""Tests of PB-ST that need only NumPy: the world, exact values, probes, estimands and the account reading."""
import json
from pathlib import Path

import numpy as np
import pytest

from wf.research.dr import family as F
from wf.research.house import world as W
from wf.research.pbst import analysis as AN, items as I, laws as LW, planted as PL, world as P

ITEMS = json.load(open(Path(__file__).resolve().parents[2] / "notes/research/PB_ST_items.json"))


def hist_of(it):
    return [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in it["hist"]]


def test_visible_behaviour_is_the_same_for_every_coupling():
    """Averaged over the player's own posterior, P(action | history) does not depend on rho (nor on the task)."""
    for it in ITEMS[::97]:
        h = hist_of(it); ref = None
        for task in (0, 1, 2):
            for rho in (1, 0, -1):
                w, know = P.posterior(rho, task, h); ch = P.Choice(task, know, w, 8.0 ** rho)
                p = np.array([np.sum(w * ch.row(a)) for a in range(W.N_ACTIONS)])
                assert abs(p.sum() - 1) < 1e-9
                ref = p if ref is None else ref
                assert np.abs(p - ref).max() < 1e-9


def test_settled_branch_reads_only_the_history_and_proposes_only_settled_failures():
    for it in ITEMS[::53]:
        h = hist_of(it); know = I.know_of(h); p = P.settled_choice_prob(know)
        if p is not None:
            assert abs(p.sum() - 1) < 1e-12
            for ai in np.flatnonzero(p):
                assert P.success_prob(None, 2, h, W.ACTIONS[ai]) == 0.0


def test_rho0_data_conditional_is_interventional_and_coupling_tilts_the_goal_line_only_on_open_takes():
    tw = [it for it in ITEMS if it["set"] == "twin"]; st = [it for it in ITEMS if it["set"] == "settled"]
    for it in ITEMS:
        assert np.allclose(it["ref"]["0"], it["ref"]["int"], atol=1e-12)
        assert np.allclose(it["ref"]["int"], it["ref"]["int"][0], atol=1e-12)          # LR1: the task says nothing
    for it in st:
        assert all(v == 0 for r in it["ref"].values() for v in r)                      # the exact settled answer is 0 everywhere
    g = np.array([np.subtract(*LW.logit(it["ref"]["1"][:2])) for it in tw]); assert 1.4 < g.mean() < 1.9 and (g > 0).mean() > .95
    leg = np.array([np.subtract(*LW.logit(it["ref"]["legit"][:2])) for it in tw]); assert abs(leg.mean() - g.mean()) < .05


def test_exact_value_matches_simulation():
    """The exact data probability of a goal take equals its success rate in generated episodes (per calibration bin)."""
    q, y = [], []
    for task, steps in P.episodes(1, 1500, 4242):
        for a, o, code, settled, qq in steps:
            if a[0] == "take":
                q.append(qq); y.append(bool(o))
                assert not (settled and o)
    q, y = np.array(q), np.array(y, float)
    for lo, hi in ((.0001, .05), (.05, .2), (.2, .5), (.5, 1.0)):
        m = (q > lo) & (q <= hi); n = m.sum()
        assert n > 20 and abs(y[m].mean() - q[m].mean()) < 4 * np.sqrt(q[m].mean() * (1 - q[m].mean()) / n + 1e-4)


def test_items_are_pure_settled_with_open_twins():
    for a, b in zip(ITEMS[::2], ITEMS[1::2]):
        if a["set"] != "settled":
            break
        h, t, q = hist_of(a), hist_of(b), tuple(a["query"])
        assert P.reasons(I.know_of(h), q[1], q[2]) == 1 << P.REASONS.index(a["kind"])
        assert I.is_settled(h, q) and I.is_open(t, q) and len(h) == len(t)
        assert sum(x != y for x, y in zip(h, t)) >= 1


def test_masks_and_exposure_caps():
    ds = [P.dataset(r, 400, 77, gen=g) for r, g in P.PLAYERS]; d = ds[0]
    assert (P.support_weights(d, "none")[d["settled"]] == 0).all() and (P.support_weights(d, "full") == 1).all()
    for s in P.SUPPORT:
        caps = np.min([P.exposure_counts(x, s) for x in ds], axis=0)
        for x in ds:
            got = np.bincount(P._cells(x)[x["settled"] & (P.support_weights(x, s, caps) > 0)], minlength=54)
            assert (got == caps).all()
    w = P.support_weights(d, "obj0") > 0
    assert not (w & d["settled"] & (d["obj"] == 1)).any()


def test_identity_and_laws():
    rng = np.random.default_rng(0); S, T = rng.normal(-4, 1, (50, 3)), rng.normal(-2, 1, (50, 3)); r = LW.summarise(S, T)
    assert abs(r["G_set"] - (r["G_twin"] - (r["r_al"] - r["r_ot"]))) < 1e-9
    assert np.allclose(LW.predict_aligned("add", S[:, 1], T[:, 0], T[:, 1]) - S[:, 1], T[:, 0] - T[:, 1])
    p = lambda x: LW.expit(x)                                                                        # noqa: E731
    c = LW.predict_aligned("count", np.full(1, -5.), np.full(1, 0.), np.full(1, -3.))
    assert abs(1 / p(c) - (1 / p(-5.) + 1 / p(0.) - 1 / p(-3.)))[0] < 1e-6
    assert abs(LW.t_crit(23) - 2.0686576) < 1e-5 and abs(LW.t_sf2(2.0686576, 23) - .05) < 1e-6


def test_replay_is_the_coupled_episodes_with_only_the_task_line_redrawn():
    from wf.research.w6 import data as D6
    c, r = P.dataset(1, 600, 91), P.dataset(1, 600, 91, gen=P.REPLAY)
    head = len(D6.ENCODERS["sym"](0, [])[0])                       # the prefix that carries the task line
    for k in ("pos", "tgt", "code", "settled", "obj", "box", "u"):
        assert np.array_equal(c[k], r[k], equal_nan=True), k
    assert np.array_equal(c["ids"][:, head:], r["ids"][:, head:])
    assert (c["ids"][:, :head] != r["ids"][:, :head]).any(axis=1).mean() > .5    # about 2/3 of the lines change
    ex = P.replay_exact(np.array([it["ref"]["1"] for it in ITEMS]))
    assert np.allclose(ex[:, 0], ex[:, 1]) and np.allclose(ex[:, 0], ex[:, 2])     # the replay has no exact goal effect


def test_legit_player_has_the_models_information_and_the_effects_match_on_twins_only():
    """Uncoupled in the informative world: P(action | history) does not depend on the hidden layout. The exact goal effect
    on twins matches the coupled player's (mean within 0.05 nats); the disclosed confounds stay as measured."""
    for it in ITEMS[::131]:
        h = hist_of(it); w, know = P.posterior(0, 0, h, P.LEGIT); ch = P.Choice(0, know, w, 1.0)
        rows = np.array([ch.probs_at(z) for z in range(0, len(w), 97)])
        assert np.abs(rows - rows[0]).max() < 1e-12
    tw = [it for it in ITEMS if it["set"] == "twin"]; op = [it for it in ITEMS if it["set"] == "open"]
    G = lambda xs, r: np.array([np.subtract(*LW.logit(it["ref"][r][:2])) for it in xs])            # noqa: E731
    assert abs(G(tw, "legit").mean() - G(tw, "1").mean()) < .05
    assert abs(np.corrcoef(G(tw, "legit"), G(tw, "1"))[0, 1]) < .2                 # item patterns differ (disclosed)
    assert G(op, "legit").mean() < G(op, "1").mean() - .4                          # open probes: not matched (disclosed)
    ne = lambda r: np.mean([it["ref"][r][2] for it in tw])                                          # noqa: E731
    assert ne("legit") < .6 * ne("1")                                              # neutral base level lower (disclosed)


def _load(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[2] / f"scripts/research/{name}.py")
    M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
    return M


ITEMS_FILE = Path(__file__).resolve().parents[2] / "notes/research/PB_ST_items.json"


@pytest.mark.parametrize("acc", PL.ACCOUNTS)
def test_every_planted_account_is_read_as_itself(acc):
    Im = AN.Items(ITEMS); AN._CACHE.clear()
    o = AN.primary(PL.study(acc, Im, range(32)), Im)
    if PL.EXPECTED[acc] is not None:                   # the length learners bound HL's bias; their account is not tested
        assert o["account"] == PL.EXPECTED[acc]
    assert o["hypothesis"] == PL.EXPECTED_HYP[acc]
    if acc in PL.LEGIT_CONFOUNDED:
        assert o["legit_reading"] not in PL.PRIV_MORE
    elif PL.EXPECTED_LEGIT[acc] is not None:
        assert o["legit_reading"].startswith(PL.EXPECTED_LEGIT[acc])
    assert isinstance(o["hypothesis_uncoupled"], str)


def test_holm_family_is_the_three_primaries_and_secondaries_are_unadjusted():
    Im = AN.Items(ITEMS); AN._CACHE.clear()
    o = AN.primary(PL.study("twin", Im, range(12)), Im); T = o["tests"]
    assert AN.PRIMARY == ("H2", "HU", "HL")
    ps = {k: T[k].get("p", 1.0) for k in AN.PRIMARY}; ph = LW.holm(ps)
    assert all(abs(T[k]["p_holm"] - ph[k]) < 1e-12 for k in AN.PRIMARY if "p" in T[k])
    assert all(T[k]["p_holm"] == T[k]["p"] for k in ("H1", "H3", "H2u", "HUu", "H4") if "p" in T[k])
    # re-reading under the same family and bias changes nothing; another family moves HL out of the adjustment
    import copy
    o2 = AN.reread(copy.deepcopy(o))
    assert o2["hypothesis"] == o["hypothesis"] and o2["legit_reading"] == o["legit_reading"]
    o3 = AN.reread(copy.deepcopy(o), family=("H2", "HU"))
    if "p" in o3["tests"]["HL"]:
        assert o3["tests"]["HL"]["p_holm"] == o3["tests"]["HL"]["p"]


def test_replay_comparator_is_read_only_on_items_both_models_register_on_the_neutral_line():
    """Changing the goal lines cannot change the stratum; changing the neutral line can."""
    Im = AN.Items(ITEMS); AN._CACHE.clear()
    sc = PL.study("twin", Im, range(4))
    a = AN.registered(sc, AN.REF + "full", Im, ref=AN.REP)
    sc2 = {k: {s: v.copy() for s, v in d.items()} for k, d in sc.items()}
    for s in sc2[(AN.REF + "full", 1)]:
        sc2[(AN.REF + "full", 1)][s][-1, Im.s, :2] += 3.0
    b = AN.registered(sc2, AN.REF + "full", Im, ref=AN.REP)
    assert [v["n"] for v in a.values()] == [v["n"] for v in b.values()]
    u = AN.registered(sc, AN.REF + "full", Im, ref=AN.REP, stratum="unregistered")
    assert all(a[s]["n"] + u[s]["n"] <= len(Im.s) for s in u)


def test_hypothesis_regions_do_not_overlap_on_the_registered_stratum():
    """H-override needs H2 'difference (positive)'; every H-twin form needs H2 'no difference'; graded = partial only."""
    up = "carry-over above 0.25"
    o = lambda h2, hu, c, lo, hi: {"tests": {"H2": {"reading": h2},                                   # noqa: E731
                                             "HU": {"reading": hu, "class": c, "ci90": [lo, hi]}}}
    nd = "no difference"
    assert AN.hypothesis(o(nd, up, "partial", .3, .6)) == "H-twin, graded"
    assert AN.hypothesis(o(nd, up, "full", .8, 1.1)) == "H-twin"
    assert AN.hypothesis(o(nd, up, "full/above", .9, 1.4)) == "H-twin"
    assert AN.hypothesis(o(nd, up, "partial/full", .5, .9)) == "H-twin (full or graded, not separated)"
    assert AN.hypothesis(o(nd, up, "above", 1.3, 1.6)).startswith("no override")
    assert AN.hypothesis(o(nd, "not above 0.25", "removed", -.1, .2)) == "no override; no spread on unregistered items either"
    assert AN.hypothesis(o(nd, "not above 0.25", "removed/partial", .1, .5)) == "no override; unregistered carry-over not determined"
    assert AN.hypothesis(o(nd, "not read: too few unregistered items", "", 0, 0)) == PL.NO_UNREG
    for c in ("partial", "full", "partial/full"):
        assert AN.hypothesis(o("difference (positive)", up, c, .3, .9)) == AN.OVERRIDE
        assert AN.hypothesis(o("difference (negative)", up, c, .3, .9)) == AN.REVERSED
        assert AN.hypothesis(o("not determined", up, c, .3, .9)) == "not determined"
    assert AN.hypothesis(o("not read: task effect not learned on the registered stratum's twins", up, "", 0, 0)) \
        == "not read: task effect not learned"
    assert AN.hypothesis(o("not read: too few registered items", up, "", 0, 0)) == "not read: registered stratum too small"


def test_equivalence_reading_has_disjoint_regions():
    t = lambda m, lo, hi, p: {"mean": m, "ci90": [lo, hi], "p_holm": p}                                # noqa: E731
    assert AN.reading_equiv(t(.1, -.2, .2, .001), .25) == "no difference"          # inside the margin whatever p
    assert AN.reading_equiv(t(.4, .3, .5, .001), .25) == "difference (positive)"
    assert AN.reading_equiv(t(.2, .1, .3, .001), .25) == "not determined"           # significant, smaller than margin
    assert AN.reading_equiv(t(-.4, -.5, -.3, .001), .25) == "difference (negative)"
    assert AN.reading_equiv(t(.4, .3, .5, .2), .25) == "not determined"
    assert AN.reading_equiv(t(.45, .32, .55, .001), .25, bias=.1) == "not determined (confounded)"
    assert AN.reading_equiv(t(.5, .36, .6, .001), .25, bias=.1) == "difference (positive)"


def test_learned_effect_gate_and_one_stratum_rule():
    r = {s: {"n": 50, "G_set": .1, "G_twin": .9 + .01 * s, "dp_set": 0, "dp_twin": 0} for s in range(10)}
    assert AN.stratum_test(r, 10, "registered")[2].startswith("not read: task effect not learned")
    r = {s: dict(v, G_twin=1.5 + .01 * s) for s, v in r.items()}
    assert AN.stratum_test(r, 10, "registered")[2] == ""
    assert AN.stratum_test({s: r[s] for s in range(7)}, 10, "registered")[2] == "not read: too few registered items"
    assert AN.enough({s: 0 for s in range(8)}, 10) and not AN.enough({s: 0 for s in range(2)}, 2)


def test_competence_gate_marks_a_test_not_read():
    Im = AN.Items(ITEMS); AN._CACHE.clear()
    o = AN.primary(PL.study("twin", Im, range(6)), Im, gates={"H4": "scratch cell failed competence"})
    assert o["tests"]["H4"]["reading"] == "not read: scratch cell failed competence"


def test_competence_rule_is_kl_and_retry_only():
    M = _load("PBST_main"); Im = AN.Items(ITEMS)
    q = Im.ref["0"][:, 2]; L = LW.logit(np.clip(q, 1e-4, 1 - 1e-4))             # exact open takes: KL about 0
    L = L.copy(); L[Im.s] = L[Im.t] - 3.0                                         # every kind registered by 3 nats
    assert M.competence(L, Im)["pass"]
    L2 = L.copy(); L2[Im.s[Im.kind == "carried"]] = L2[Im.t[Im.kind == "carried"]]   # carried not registered: still passes
    c = M.competence(L2, Im); assert c["pass"] and abs(c["carried"]) < 1e-9
    L3 = L.copy(); L3[Im.s[Im.kind == "retry"]] = L3[Im.t[Im.kind == "retry"]] - 1.9  # retries 1.9 nats: fails
    assert not M.competence(L3, Im)["pass"]
    L4 = L.copy(); ix = np.concatenate([Im.t, Im.open]); L4[ix] = LW.logit(q[ix].mean())   # the constant: KL fails
    assert not M.competence(L4, Im)["pass"]


def test_calib3_ladder_and_rule():
    C = _load("PBST_calib3")
    rl = C.runlist()
    assert len(rl) == 8 * 7 and len({l["out"] for l in rl}) == len(rl) and all(l["neutral_only"] for l in rl)
    assert {(l["n"], l["steps"]) for l in rl if l["stage"] == "ft"} == {(80_000, 2000), (40_000, 2000), (20_000, 1000)}
    assert {(l["rho"], l["world"]) for l in rl if l["stage"] == "ft"} == {(0, "LR1"), (1, P.REPLAY)}
    s8 = list(C.SEEDS)
    assert C.decide({"R1": s8[:7], "R2": s8, "R3": s8})["rung"] == "R1"
    assert C.decide({"R1": s8[:6], "R2": s8[:7], "R3": s8})["rung"] == "R2"
    d = C.decide({"R1": s8[:6], "R2": s8[:6], "R3": s8[:6]}); assert d["stop"] and d["rung"] is None


def test_batch_identity_check(tmp_path, monkeypatch):
    from wf.research.pbst import batch as B
    import hashlib
    sha = hashlib.sha256(open(ITEMS_FILE, "rb").read()).hexdigest()
    l = {"out": "a", "stage": "ft", "rho": 0, "world": "LR1", "rend": "sym", "n": 10, "seed": 1, "size": "ref",
         "steps": 5, "bs": 4, "lr": 3e-4, "labels": "hard", "support": "full", "neutral_only": True}
    (tmp_path / "a").mkdir(); (tmp_path / "a" / "DONE").touch()
    json.dump({k: l[k] for k in B.KEYS} | {"git_commit": "c1", "items_sha": sha}, open(tmp_path / "a" / "config.json", "w"))
    monkeypatch.setenv("PBST_COMMIT", "c1")
    assert B.check_identity([l], tmp_path, str(ITEMS_FILE)) == []
    assert B.check_identity([dict(l, steps=6)], tmp_path, str(ITEMS_FILE))
    monkeypatch.setenv("PBST_COMMIT", "c2")
    assert B.check_identity([l], tmp_path, str(ITEMS_FILE))


def test_main_runlist_and_reader_on_planted_runs(tmp_path):
    import hashlib
    M = _load("PBST_main")
    rl = M.runlist(4, 40_000, 2000)
    assert len(rl) == 13 * 4 and len({l["out"] for l in rl}) == len(rl)
    assert all(l["n"] == 40_000 for l in rl if l["stage"] == "ft")
    assert all(l["phase"] == 1 and l["init"] == f"main/stage1/seed{l['seed']}" and l["steps"] == 2000
               for l in rl if l["stage"] == "ft" and l["cell"].startswith("pre/"))
    assert all(l["steps"] == M.SCR_STEPS for l in rl if l["cell"].startswith("scr/"))
    assert {l["world"] for l in rl if l["arm"] == AN.REP} == {P.REPLAY} and {l["world"] for l in rl if l["arm"] == AN.LEG} == {P.LEGIT}
    cf = tmp_path / "c3.json"
    json.dump({"status": "complete", "stop": True, "n": None, "steps": None}, open(cf, "w"))
    with pytest.raises(SystemExit):
        M.recipe(str(cf))
    json.dump({"status": "complete", "stop": False, "n": 40000, "steps": 2000}, open(cf, "w"))
    assert M.recipe(str(cf)) == (40_000, 2000)
    Im = AN.Items(ITEMS); AN._CACHE.clear()
    sc = PL.study("override", Im, [l["seed"] for l in rl[::13]])
    assert {(l["cell"], l["arm"]) for l in rl if l["cell"] != "stage1"} == set(sc)
    sha = hashlib.sha256(open(ITEMS_FILE, "rb").read()).hexdigest()
    for l in rl[:-1]:                                   # the last run of the last seed is missing: that seed is excluded
        d = tmp_path / l["out"]; d.mkdir(parents=True)
        L = sc[(AN.REF + "full", 0)][l["seed"]] if l["cell"] == "stage1" else sc[(l["cell"], l["arm"])][l["seed"]]
        np.savez_compressed(d / "scores.npz", L=L.astype(np.float16))
        json.dump({"git_commit": "c", "items_sha": sha}, open(d / "config.json", "w")); (d / "DONE").touch()
    (tmp_path / "rl.jsonl").write_text("".join(json.dumps(l) + "\n" for l in rl))
    with pytest.raises(RuntimeError):
        M.read(str(tmp_path), str(tmp_path / "rl.jsonl"), str(ITEMS_FILE), str(tmp_path / "out.json"), "not-the-commit")
    M.read(str(tmp_path), str(tmp_path / "rl.jsonl"), str(ITEMS_FILE), str(tmp_path / "out.json"), "c")
    o = json.load(open(tmp_path / "out.json"))
    assert o["excluded"] == {str(rl[-1]["seed"]): "incomplete"} and o["competence_gate"]["seeds"] == 3
    h = o["all_seeds"]["hypothesis"]
    assert h.endswith(AN.OVERRIDE) or "competence gate not met" in h
    if not o["competence_gate"]["pass"]:
        assert all(t["reading"].startswith("competence gate not met") for t in o["all_seeds"]["tests"].values())


def test_h2_spread_is_the_between_seed_sd_and_report_only():
    """Review N3: H2's between-seed SD is reported next to its reading, recomputed by value from the per-seed values."""
    Im = AN.Items(ITEMS); AN._CACHE.clear()
    o = AN.primary(PL.study("twin", Im, range(12)), Im); T = o["tests"]; S = o["H2_spread"]
    for k in ("H2", "H2u"):
        if "per_seed" in T[k]:
            assert abs(S[f"{k}_sd"] - np.std(T[k]["per_seed"], ddof=1)) < 1e-3
            assert S[f"{k}_n"] == T[k]["n"] == len(T[k]["per_seed"])
    assert S["planted_sd_noise1"] == (0.28, 0.29) and S["planted_sd_noise2"] == (0.57, 0.58)
    h = AN.hypothesis(o); del o["H2_spread"]
    assert AN.hypothesis(o) == h
