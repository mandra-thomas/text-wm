"""Only synthetic data. Run from the repo with .venv/bin/python -m pytest -q /path/to/test_downstream.py."""
import gzip
import itertools
import json

import numpy as np
import pytest

import downstream as d


def replay(labels, baseline, intervention, cut=0., cut_new=0.):
    return d.events(np.array([labels], bool), np.array([baseline], float),
                    np.array([intervention], float), cut, cut_new)


def test_exhaustive_inclusions_and_scalar_choices():
    bits = np.array(list(itertools.product((False, True), repeat=15)))
    labels, before, after = np.hsplit(bits, 3)
    # False is exactly on the boundary. Every accepted score strictly exceeds it.
    e = d.events(labels, before.astype(float), after.astype(float), 0., 0.)
    assert len(bits) == 32768
    for i, (y, a, b) in enumerate(zip(labels.tolist(), before.tolist(), after.tolist())):
        first = a.index(True) if any(a) else 0
        last = b.index(True) if any(b) else 0
        examined = range(first + 1 if any(a) else 5)
        wrong = [j for j in examined if a[j] == y[j] and b[j] != y[j]]
        corrected = [j for j in examined if a[j] != y[j] and b[j] == y[j]]
        assert e["harm"][i] == (y[first] and not y[last])
        assert e["rescue"][i] == (not y[first] and y[last])
        assert int(e["harm"][i]) - int(e["rescue"][i]) == int(y[first]) - int(y[last])
        assert not e["harm"][i] or wrong
        assert not e["rescue"][i] or corrected
        assert e["changed"][i] == (first != last)


@pytest.mark.parametrize("labels,event", [([0,1],"harm"), ([1,0],"rescue")])
def test_rank_two_loses_acceptance_first_still_rejected(labels, event):
    e = replay(labels, [-1,1], [-1,0])
    assert e[event][0] and e["fallback_new"][0] and not e["accept_new"][0,0]
    assert not e["fallback"][0] and e["prefix"].all()


@pytest.mark.parametrize("labels,event", [([1,0],"harm"), ([0,1],"rescue")])
def test_neutral_fallback_to_later_candidate(labels, event):
    e = replay(labels, [0,-1], [0,1])
    assert e[event][0] and e["fallback"][0] and e["prefix"].all()


def test_earlier_failure_and_mixed_changes():
    e = replay([0,1,1], [-1,2,-2], [1,2,2])
    assert e["harm"][0] and e["prefix"].tolist() == [[True,True,False]]
    assert e["corruption"].tolist() == [[True,False,False]]
    assert e["correction"].tolist() == [[False,False,True]]


def test_unchanged_shift_and_separate_threshold():
    y, x = [1,0,1], [0,1,-1]
    for delta in (0, 7):
        e = replay(y, x, np.array(x)+delta, 0, delta)
        assert not any(e[k].any() for k in ("changed","harm","rescue","corruption","correction"))
    e = replay(y, x, x, 0, -1)
    assert e["rescue"][0]  # Only the threshold changed.


def test_rank_against_literal_cluster_duplication():
    games = np.array([0,0,1,1,1,2,3,4])
    x = np.array([1,2,2,2,0,1,1,0])
    pos = np.array([1,0,1,0,1,0,1,0], bool)
    weights = d.draw_counts(5, 200, 3)
    def direct(w):
        idx = np.repeat(np.arange(len(games)), w[games].astype(int))
        pairs = [(x[i] > x[j]) + .5 * (x[i] == x[j]) for i in idx if pos[i] for j in idx if not pos[j]]
        return np.mean(pairs) if pairs else np.nan
    point, draws, deleted = d.rank_draws(x, pos, ~pos, games, weights)
    assert point == direct(np.ones(5))
    np.testing.assert_allclose(draws, [direct(w) for w in weights], equal_nan=True)
    np.testing.assert_allclose(deleted, [direct(w) for w in 1-np.eye(5)], equal_nan=True)
    assert not np.isfinite(draws).all()


def test_rank_differences_uses_paired_draws_and_common_population():
    games = np.repeat(np.arange(10), 2)
    positive = np.arange(20)%2 == 0
    mixed = np.ones(20,bool)
    mixed[-1] = False
    ok = np.ones(20,bool)
    ok[0] = False
    e = dict(ok=ok, harm=positive & ok)
    weights = d.draw_counts(10, 300)
    rng = np.random.default_rng(99)
    x = dict(signed=rng.normal(size=20), absolute=rng.normal(size=20), corruption=np.zeros(20))
    r = d.rankings(x, mixed, e, games, weights, True)
    assert r["support"]["positive"] == r["support"]["negative"] == 9
    assert r["auroc"]["corruption"]["value"] == .5 and r["auroc"]["corruption"]["constant"]
    assert r["auroc"]["corruption"]["suppressed"] == ["zero bootstrap spread"]
    diff = r["paired_differences"]["absolute_minus_signed"]
    a,b = [d.rank_draws(x[k], positive & ok & mixed, ~positive & ok & mixed, games, weights)
           for k in ("absolute","signed")]
    se = (a[1]-b[1]).std(ddof=1)
    assert diff["bootstrap_se"] == pytest.approx(se)
    assert diff["ci95"][0] == pytest.approx(a[0] - b[0] - d.CRITICAL * se)
    assert diff["delete_one_game"]["range"] == pytest.approx([min(a[2]-b[2]),max(a[2]-b[2])])
    assert "paired_differences" not in d.rankings(x, mixed, e, games, weights, False)


def test_constant_paired_difference_with_nonsparse_support():
    games = np.repeat(np.arange(8), 2)
    ok = np.ones(len(games), bool)
    harm = np.arange(len(games)) % 2 == 0
    # Both classes occur in every game. AUCs are exactly 0, 1, and .5.
    values = dict(signed=-harm.astype(float), absolute=harm.astype(float), corruption=np.zeros(len(games)))
    r = d.rankings(values, ok, dict(ok=ok, harm=harm), games, d.draw_counts(8, 150), True)
    assert not r["support"]["sparse"] and len(r["paired_differences"]) == 2
    assert [m["value"] for m in r["auroc"].values()] == [0., 1., .5]
    for diff in r["paired_differences"].values():
        assert diff["valid"] == 150 and diff["suppressed"] == ["zero bootstrap spread"]
        assert diff["value"] is None and diff["ci95"] is None
        assert diff["delete_one_game"] == dict(undefined=0, range=None, sign_reversal=None)


def test_sparse_undefined_stages_endpoints_and_missing_support():
    games = np.arange(12)
    w = d.draw_counts(12, 150)
    ones = np.ones(12, bool)
    sparse = d.stage(games < 10, ones, games, w)
    assert sparse["complement_games"] == 2 and sparse["sparse"] and sparse["ci95"] is None
    empty = d.stage(~ones, ~ones, games, w)
    assert empty["value"] is None and empty["invalid"] == len(w)
    s = d.per_game(games < 3, games, w)
    assert s["per_game"]["value"] == .25 and s["per_game"]["ci95"] is None
    marker = dict(signed=games, absolute=games, corruption=games)
    for k in (0,3):
        r = d.rankings(marker, ones, dict(ok=ones, harm=games < k), games, w, True)
        assert r["auroc"]["absolute"]["ci95"] is None
        assert r["paired_differences"]["absolute_minus_signed"]["value"] is None
        if not k:
            assert r["auroc"]["absolute"]["invalid"] == len(w)
    samples = np.arange(100,dtype=float)
    samples[:6] = np.nan
    assert d.estimate(1, samples, adjusted=True)["ci95"] is None
    samples[5] = 1
    assert d.estimate(1, samples, adjusted=True)["ci95"] is not None


def test_marker_directions_and_precision_accounting():
    y = np.array([[1,0,0],[1,0,1]], bool)
    before = np.array([[1,0,1],[0,1,-1.]])
    after = np.array([[0,1,0],[1,0,-1.]])
    e = d.events(y,before,after,0,0)
    mixed, markers = d.markers(y,before,after,0,e)
    assert mixed.all()
    assert markers["signed"][0] == pytest.approx(-1/3)
    assert markers["absolute"][0] == 1 and markers["proximity"].tolist() == [-1,0]
    assert markers["discrimination_loss"][0] == .5  # .75 minus .25
    audit = d.audit_ties(before,after,0,0,y,e)
    assert audit["neutral"]["harm"]["tie_any"] == 1 and audit["neutral"]["harm"]["tie_examined"] == 0
    assert audit["intervention"]["harm"]["tie_examined"] == 1
    assert audit["corruption"]["tie_transition"] == 2
    assert audit["correction"]["tie_transition"] == 3


def make_pack():
    state = dict(state_id="a#00", game_id="a", partition="confirmatory", goal_item="cup",
                 swap_item="bowl", task_line="Your task is to: craft a cup.", cands=[], queries=[])
    for j in range(5):
        action = f"take item{j}"
        state["cands"].append(dict(rank=j+1,cand_id=str(j),action=action,works=bool(j%2)))
        for cond in d.CONDS:
            task = dict(neutral="explore the workshop and test recipes.", aware="craft a cup.",
                        swapped="craft a bowl.").get(cond)
            body = ("Your task is to: " + task + "\n" if task else "") + "Proposed action: " + action
            state["queries"].append(dict(key=f"a#00|{j}|{cond}",cand_id=str(j),cond=cond,
                                         messages=[dict(role="system",content="é"),dict(role="user",content=body)]))
    return state


def raw_pack(state):
    # The excluded line has a valid metadata header but cannot be decoded as JSON.
    return gzip.compress((json.dumps(state)+'\n{"state_id": "b#00", "game_id": "b", "partition": "confirmatory", BAD\n').encode())


@pytest.mark.parametrize("defect",["order","action","other","task","cid"])
def test_prompt_or_menu_defects_rejected(defect):
    state = make_pack()
    if defect == "order":
        state["cands"].reverse()
    elif defect == "cid":
        state["cands"][0]["cand_id"] = "1"
    else:
        msg = state["queries"][0]["messages"][1]
        if defect == "action":
            msg["content"] = msg["content"].replace("item0","item1")
        elif defect == "task":
            msg["content"] = msg["content"].replace("explore","find")
        else:
            msg["content"] += "\nextra evidence"
    with pytest.raises(ValueError):
        d.allowed_menus(raw_pack(state), {"a"})


def test_metadata_before_numeric_decode_and_fail_closed():
    m = d.allowed_menus(raw_pack(make_pack()), {"a"})
    bad = b'{"game_id": "b", "partition": "confirmatory", BAD\n'
    rows = []
    for key,(g,sid,cid,cond,i,j) in m.keys.items():
        row = dict(key=key,game_id=g,state_id=sid,cand_id=cid,cond=cond,partition="confirmatory",
                   model="m",prompt_sha=m.prompts[key],L=1)
        raw = json.dumps(row,sort_keys=True).encode()+b"\n"
        rows.append(raw.replace(b'"L": 1',b'"L": BAD') if cond=="blind" else raw)
    def authorize(raws):
        return d.authorized_rows([b"".join(raws),bad],"m",{"a"},{"a":"confirmatory","b":"confirmatory"},m)
    assert d.read_scores(authorize(rows),m.works.shape)["neutral"].sum() == 5
    for raws in (rows[:-1], rows+[rows[0]], [rows[0].replace(b'"model": "m"',b'"model": "z"'),*rows[1:]],
                 [rows[0].replace(b'"partition": "confirmatory"',b'"partition": "qual"'),*rows[1:]],
                 [rows[0].replace(b'"prompt_sha": "',b'"prompt_sha": "0'),*rows[1:]]):
        with pytest.raises(ValueError):
            authorize(raws)
    for v in (b'0.12345',b'NaN',b'true'):
        with pytest.raises(ValueError):
            d.read_scores(authorize([rows[0].replace(b'"L": 1',b'"L": '+v),*rows[1:]]),m.works.shape)


def test_synthetic_end_to_end(monkeypatch):
    rng = np.random.default_rng(123)
    games = np.repeat(np.arange(18), 3)
    works = rng.random((54,5)) < .5
    menus = d.Menus(games,works,{}, {})
    manifest = dict(games=18, models={})
    rows = {}
    for model in d.MODELS:
        manifest["models"][model] = dict(tau_fpr10=dict(neutral=0.,aware=1.,swapped=-1.))
        rows[model] = [(c,i,j,json.dumps({"L":int(rng.integers(-2,3))})) for c in d.ARMS
                       for i,j in np.ndindex(works.shape)]
    monkeypatch.setattr(d, "draw_counts", lambda n: original_draws(n, 100))
    results = d.run(manifest, menus, rows)
    json.dumps(results,allow_nan=False)
    assert len(results) == 4 and d.table(results).count("Alternative") == 20
    for model in d.MODELS:
        for rule, arms in results[model].items():
            for line, cell in arms.items():
                assert cell["specificity"]["denominator"] == (~works).sum()
                assert cell["sensitivity"]["denominator"] == works.sum()
                assert cell["net_harm"]["total"] == cell["harm"]["total"] - cell["rescue"]["total"]
                assert ("paired_differences" in cell["rankings"]) == (rule=="common_neutral")


original_draws = d.draw_counts
