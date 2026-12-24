"""Uses synthetic data only. Never opens a retained or excluded archive record."""
import copy
import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest

from wf.conditional_forecast import encode, publish, read
from wf.research.ced_craft import common as c, correction as mix, forecast as f, project, planted
from wf.research.ced_craft.evaluate import Summary, analyze, interval
from wf.research.ced_craft.predict import commit

MODEL = next(iter(c.MODELS))


@pytest.fixture(scope="module")
def generated():
    return planted.fixture()


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    root = tmp_path_factory.mktemp("ced")/"planted"
    m = planted.run(root)
    pins = read(root/"validation.json")[0]["projections"]
    return (m, {k: (root/"panels"/k/"panel.json", v) for k, v in pins.items()},
            [(root/(k+".json"), m["pins"][k]) for k in c.PHASES])


def test_synthetic_end_to_end(full):
    m, panels, prior = full
    assert m["synthetic"] and m["draws"] == 4000 and m["seed"] == 2026122404
    assert m["pins"] == dict(zip(c.PHASES, [h for _, h in prior]))
    current = c.read_pin(*prior[-1])
    assert len(current["split"]["learner"]) == 42 and len(current["split"]["calibration"]) == 18
    for model, r in m["models"].items():
        assert r["games"] == 16 and r["menus"] == 32
        assert set(r["prediction"]) == {a+"-"+b for a,b in c.PAIRS}
        for prediction in r["prediction"].values():
            assert set(prediction) == set(c.TARGETS)
            assert len(prediction["cost"]["methods"]) == 9
            assert prediction["switch"]["methods"]["reconstruction"]["brier"]["estimate"] == 0
        for line, methods in r["correction"].items():
            assert {"learned", "ablation", "fixed", "gate", "context", "omitted", "neutral",
                    "platt_context", "platt_omitted", "union"} <= methods.keys()
            assert ("native_swapped" in methods) == (line == "swapped")
            for rec in current["models"][model]["correction"]["methods"][line].values():
                assert rec["picks"] == [next((j for j, ok in enumerate(row) if ok), 0)
                                        for row in rec["accepted"]]
        assert len(r["mixture"]["learned"]["starts"]) == 3
        assert r["detector"]["auc_increment"]["estimate"] is not None
    for role in ("blind", "neutral", "current"):
        raw = panels[role][0].read_bytes()
        for forbidden in (b"p_ref", b"1234567", b"ctg", b"goal_chain", b"outcome", b"works", b"regret",
                          b"is_goal_obj", b"useful", b"tier", b"phase", b"meta", b"inv"):
            # "workshop" is visible text. Check exact forbidden JSON field names.
            assert b'"'+forbidden+b'":' not in raw
        assert b"1234567" not in raw
        rows = c.read_pin(*panels[role])["rows"]
        assert all(set(r["scores"][MODEL]) == set(c.VIEWS[role]) for r in rows)


def test_malformed_state_and_visible_features(generated):
    st = next(planted.states())
    bad = copy.deepcopy(st)
    bad["cands"][0], bad["cands"][1] = bad["cands"][1], bad["cands"][0]
    with pytest.raises(ValueError):
        project.item(bad)
    for key in ("cond", "cand_id", "key"):
        bad = copy.deepcopy(st)
        bad["queries"][0][key] = "wrong"
        with pytest.raises(ValueError):
            project.item(bad)
    bad = copy.deepcopy(st)
    bad["queries"][0]["messages"][-1]["content"] += "!"
    with pytest.raises(ValueError):
        project.item(bad)
    row = copy.deepcopy(generated[0][0])
    row["actions"] = ["craft red gear", "craft blue cap", "gather tin", "gather iron", "gather wax"]
    row["tasks"].update(aware=c.TASK+"red gear.", swapped=c.TASK+"blue cap.")
    row["history"] = ("Recipes with red gear, blue cap, tin, iron and wax.\nStarting inventory: tinny, WAX."
                      "\nHistory:\n> gather iron\nYou have iron.\nCurrent inventory: blue cap.")
    d = c.Data([row], MODEL)
    assert d.mention["aware"].tolist() == [[1, 0, 0, 0, 0]]
    assert d.mention["swapped"].tolist() == [[0, 1, 0, 0, 0]]
    assert d.mention["neutral"].sum() == d.mention["blind"].sum() == 0
    assert d.seen.tolist() == [[0, 1, 0, 1, 1]] and d.step[0] == d.inventory[0] == 1
    np.testing.assert_array_equal(mix.evidence(d, "swapped")[:,0], d.mention["swapped"].ravel())


def test_byte_filtering_and_scoring_provenance(monkeypatch):
    excluded = next(g for g in [f"depdag_hist_d3_conf_{n:03d}" for n in range(701, 790)] if c.reserved(g))
    old = project.decode

    def guard(raw):
        assert b"forbidden" not in raw
        return old(raw)

    monkeypatch.setattr(project, "decode", guard)
    sentinel = json.dumps(dict(state_id=excluded+"#01", game_id=excluded,
                               partition="confirmatory", forbidden=42)).encode()+b"\n"
    parts = {excluded:"confirmatory"}
    assert list(project.filter_items(gzip.compress(sentinel), parts, {excluded})) == []
    assert list(project.filter_scores([sentinel], parts, {excluded}, MODEL, {})) == []
    with pytest.raises(ValueError):
        list(project.filter_items(gzip.compress(sentinel), parts, set()))
    with pytest.raises(ValueError):
        project.authorized(excluded, "qual", {excluded:"qual"}, {excluded})
    with pytest.raises(ValueError):
        c.roster([excluded]*8, False, True)
    st = next(planted.states())
    mixed = json.dumps(dict(state_id=excluded+"#01", game_id=st["game_id"],
                            partition="qual", forbidden=42)).encode()+b"\n"
    with pytest.raises(ValueError, match="invalid menu header"):
        list(project.filter_items(gzip.compress(mixed), {st["game_id"]:"qual"}, set()))
    r, y, prompts = project.item(st)
    key = next(iter(prompts))
    sid, cid, arm = key.split("|")
    game = r["game"]
    exp = {key:(game, sid, cid, arm, prompts[key], r["actions"][int(cid)])}
    rec = dict(game_id=game, partition="qual", state_id=sid, cand_id=cid, cond=arm, key=key, model=MODEL,
               prompt_sha=prompts[key], L=-2.5, L_raw=42)
    def parse(x, shard=0):
        return list(project.filter_scores([b""]*shard+[json.dumps(x).encode()],
                                          {game:"qual"}, set(), MODEL, exp))
    assert parse(rec) == [(sid, int(cid), arm, -2.5)]
    for k in ("model", "key", "state_id", "partition", "cond", "prompt_sha", "cand_id"):
        with pytest.raises(ValueError):
            parse({**rec, k:"wrong", "forbidden":True})
    with pytest.raises(ValueError):
        parse({**rec, "forbidden":True}, shard=1)
    for v in (float("nan"), False, 5.14, "5"):
        with pytest.raises(ValueError):
            parse({**rec, "L":v})
    with pytest.raises(ValueError):
        project.decode(b'{"x": 1, "x": 2}')
    with pytest.raises(ValueError):
        project.manifest_sums(b"abcd path\nffff path\n")
    with pytest.raises(ValueError):
        project.loader.verified(b"wrong", "0"*64)


def test_policy_and_cost_invariants(generated):
    assert c.threshold(np.arange(10.), [False]*10) == 8
    assert c.threshold([2.]*10, [False]*10) == 2
    assert c.threshold([2.], [False]) == 2.000001
    with pytest.raises(ValueError):
        c.threshold([2.], [True])
    assert c.select(np.array([[0,0,0,0,0],[0,1,1,0,0]]) > 0).tolist() == [0, 1]
    y = dict(works=[True, True, True, False, True], before=2, after=[1,1,2,2,3], regret=[0,0,1,1,2])
    c.outcome(y)
    for change in (dict(regret=[1]*5, after=[2]*5), dict(works=[False]*5),
                   dict(after=[1,1,2,2,2]), dict(before=True)):
        with pytest.raises(ValueError):
            c.outcome({**y, **change})
    d = c.Data(generated[0][:5], MODEL)
    d.y, d.cost = [np.tile(y[k], (5,1)) for k in ("works", "regret")]
    d.s["blind"] = np.zeros((5, 5))
    d.s["aware"] = np.eye(5)
    z = c.local_targets(d, "aware", "blind", {"aware":0, "blind":0})
    assert z["switch"].tolist() == [0,1,1,1,1]
    assert z["corruption"].tolist() == [0,0,0,1,0]
    assert z["cost"].tolist() == [0,0,1,1,2]
    assert z["worse"].tolist() == [0,0,1,1,1]


def test_donor_weighting_and_scalar_geometry(generated):
    a, b = "aware", "blind"
    def menu(games):
        n = len(games)
        x = np.zeros((n,5))
        return SimpleNamespace(games=np.array(games), n=n, weights=c.weights(games),
                               verb=x.astype(int), mention={a:x.astype(int)}, s={a:x.copy(), b:x.copy()})
    p, t = menu(["one","one","two","two"]), menu(["future"])
    p.verb[-1,0] = 1
    p.s[a][:,0] = [2,4,-9,80]
    shifts, _, counts = f.donors(p, t, a, b, {a:0,b:0})
    assert shifts[0,0] == -3 and shifts[0,5] == 6
    assert counts["exact"] == {"n":5, "supporting_games":{"2":5}}
    p.verb[:] = 0
    t.verb[0,0] = 1
    t.mention[a][0,1] = 1
    _, _, counts = f.donors(p, t, a, b, {a:0,b:0})
    assert counts["verb"]["n"] == counts["overall"]["n"] == 1
    rows = generated[0]
    d = c.Data(rows[:23], MODEL)
    tau = {a:.25,b:-.25}
    original = f.donors(d, d, a, b, tau)
    mask = d.games == d.games[2]
    assert mask.sum() > 1
    d.s[a][mask] += 100
    changed = f.donors(d, d, a, b, tau)
    for i in (0,1):
        np.testing.assert_array_equal(original[i][mask], changed[i][mask])
    s = np.array([0, 1, 1, -1, -2.])
    shifts = np.array([[0,0,0,0,0], [-1,-1,-1,3,4], [0,-2,-1,-2,0.]])
    w = np.array([.15,.55,.3])
    actual = f.geometry(s, 0., 1., shifts, w)
    expected = np.zeros(9)
    for shift, prob in zip(shifts, w):
        new = s+shift
        k = next((i for i,v in enumerate(new) if v>1), 0)
        expected[k] += prob
        expected[5] += prob*(k != 1)
        expected[6] += prob*sum((x>0) != (y>1) for x,y in zip(s,new))/5
        for i in range(5):
            for j in range(i):
                v = (s[i]-s[j])*(new[i]-new[j])
                expected[7] += prob*(v<0)/10
                expected[8] += prob*(v==0)/10
    np.testing.assert_allclose(actual, expected)
