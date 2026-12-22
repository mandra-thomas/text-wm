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


@pytest.mark.parametrize("acc", PL.ACCOUNTS)
def test_every_planted_account_is_read_as_itself(acc):
    Im = AN.Items(ITEMS); AN._CACHE.clear()
    o = AN.primary(PL.study(acc, Im, range(16)), Im)
    assert o["account"] == PL.EXPECTED[acc]
    assert o["hypothesis"] == PL.EXPECTED_HYP[acc]
    if acc in PL.LEGIT_CONFOUNDED:
        assert o["legit_reading"] not in PL.PRIV_MORE
    elif PL.EXPECTED_LEGIT[acc] is not None:
        assert o["legit_reading"].startswith(PL.EXPECTED_LEGIT[acc])
    # the uncoupled comparator, Holm-matched, is computed and is a valid reading
    assert isinstance(o["hypothesis_uncoupled"], str)


def test_holm_family_is_the_four_primaries_and_secondaries_are_unadjusted():
    Im = AN.Items(ITEMS); AN._CACHE.clear()
    T = AN.primary(PL.study("twin", Im, range(12)), Im)["tests"]
    ps = {k: T[k]["p"] for k in AN.PRIMARY}; ph = LW.holm(ps)
    assert len(AN.PRIMARY) == 4 and all(abs(T[k]["p_holm"] - ph[k]) < 1e-12 for k in AN.PRIMARY)
    assert all(T[k]["p_holm"] == T[k]["p"] for k in ("H2u", "H4"))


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
    """H-override needs H2 positive (Holm); every H-twin form needs H2 'no difference'; graded = partial class only."""
    base = {"tests": {"H2": {"reading": "no difference"}}}
    k = lambda c, lo, hi: {"unregistered_replay": {"kappa": {"class": c, "ci90": [lo, hi]}}}           # noqa: E731
    assert AN.hypothesis(base | k("partial", .3, .6)) == "H-twin, graded"
    assert AN.hypothesis(base | k("partial/full", .5, .9)) == "H-twin"
    assert AN.hypothesis(base | k("above", 1.3, 1.6)).startswith("no override")
    assert AN.hypothesis(base | k("removed/partial", .1, .5)) == "no override; unregistered carry-over not determined"
    for c in ("partial", "full", "partial/full"):
        o = {"tests": {"H2": {"reading": "difference (positive)"}}} | k(c, .3, .9)
        assert AN.hypothesis(o) == "H-override"
        o = {"tests": {"H2": {"reading": "not determined"}}} | k(c, .3, .9)
        assert AN.hypothesis(o) == "not determined"


def test_competence_gate_marks_a_test_not_read():
    Im = AN.Items(ITEMS); AN._CACHE.clear()
    o = AN.primary(PL.study("twin", Im, range(6)), Im, gates={"H4": "scratch cell failed competence"})
    assert o["tests"]["H4"]["reading"] == "not read: scratch cell failed competence"


def test_main_runlist_and_reader_on_planted_runs(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("pbst_main", Path(__file__).resolve().parents[2] / "scripts/research/PBST_main.py")
    M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
    rl = M.runlist(4)
    assert len(rl) == 13 * 4 and len({l["out"] for l in rl}) == len(rl)
    assert all(l["phase"] == 1 and l["init"] == f"main/stage1/seed{l['seed']}" for l in rl if l["stage"] == "ft" and l["steps"] == 2000)
    assert {l["world"] for l in rl if l["arm"] == AN.REP} == {P.REPLAY} and {l["world"] for l in rl if l["arm"] == AN.LEG} == {P.LEGIT}
    Im = AN.Items(ITEMS); AN._CACHE.clear()
    sc = PL.study("override", Im, [l["seed"] for l in rl[::13]])
    assert {(l["cell"], l["arm"]) for l in rl if l["cell"] != "stage1"} == set(sc)
    for l in rl[:-1]:                                   # the last run of the last seed is missing: that seed is excluded
        d = tmp_path / l["out"]; d.mkdir(parents=True)
        L = sc[(AN.REF + "full", 0)][l["seed"]] if l["cell"] == "stage1" else sc[(l["cell"], l["arm"])][l["seed"]]
        np.savez_compressed(d / "scores.npz", L=L.astype(np.float16))
        json.dump({"git_commit": "c", "items_sha": "s"}, open(d / "config.json", "w")); (d / "DONE").touch()
    (tmp_path / "rl.jsonl").write_text("".join(json.dumps(l) + "\n" for l in rl))
    items = Path(__file__).resolve().parents[2] / "notes/research/PB_ST_items.json"
    M.read(str(tmp_path), str(tmp_path / "rl.jsonl"), str(items), str(tmp_path / "out.json"))
    o = json.load(open(tmp_path / "out.json"))
    assert o["excluded"] == {str(rl[-1]["seed"]): "incomplete"} and o["competence_gate"]["seeds"] == 3
    assert o["all_seeds"]["hypothesis"].endswith("H-override") or "competence gate not met" in o["all_seeds"]["hypothesis"]
