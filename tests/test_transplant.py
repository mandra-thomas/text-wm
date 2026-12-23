"""Planted values only. Do not open any archived score or outcome here."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from wf.research.ds_pa import transplant as t
from wf.research.ds_pa.analyze_hx import pick_argmax, pick_pv


def menus(sizes, games=None):
    return t.Menus([f"s{i:04d}" for i in range(len(sizes))],
                   games if games is not None else list(range(len(sizes))), sizes)


def unit():
    return {model: dict(standardized=1., raw=1., logistic=1.,
                        **{arm: dict(tau_fpr10=0., tau_fpr20=0.) for arm in t.ARMS})
            for model in t.MODELS}


def fake(m, seed=1):
    rng = np.random.default_rng(seed)
    m.y = m.c % 2 == 0
    m.regret = (~m.y).astype(int)
    m.x = {a: rng.normal(size=(2, len(m.c))) + m.y for a in t.ARMS}
    return m


def view(m, arm):
    o = t.Menus(m.ids, m.games[m.g], m.n)
    o.x = {arm: m.x[arm]}
    return o


@pytest.mark.parametrize("scores", [[0., 1., 1.], [-2., -1., -1.], [0., 0., 0.],
                                     [-1., 5e-13, 2.], [2., 2.+5e-13, 0.]])
def test_diagonal_and_only_unmodified_full_uses_raw_ties(scores):
    m = menus([3])
    m.x = dict(blind=np.tile([-1., -2., -3.], (2, 1)), aware=np.tile(scores, (2, 1)))
    ranks = np.arange(1, 4)
    for policy, expected in (("pv10", pick_pv(np.array(scores), 0, ranks)),
                             ("argmax", pick_argmax(np.array(scores), ranks))):
        op = t.Transfer(m, unit(), "aware", "blind", policy=policy)
        for r in [0, 1]:
            assert op.decide(r, r)[0].item() == expected
            assert op.decide(r, r, shifts=np.zeros_like(op.M))[0].item() == 0
            assert op.decide(r, r, margins=op.M)[0] == op.decide(r, 1-r)[0]
        if scores[1] == 5e-13 and policy == "pv10":
            assert op.decide(0, 1)[0].item() == 2
        if scores[0] == 2 and policy == "argmax":
            assert op.decide(0, 1)[0].item() == 0


def test_calibration_affine_threshold_and_constant_cancellation():
    dev = fake(menus([2]*20))
    dev.x["blind"] = np.stack([dev.c*1., dev.c*-2.])
    dev.x["aware"] = dev.x["blind"]+8
    fit = t.fit(dev)
    assert fit[t.MODELS[0]]["blind"]["tau_fpr10"] == 35
    assert fit[t.MODELS[0]]["blind"]["tau_fpr20"] == 31
    a = t.Transfer(dev, fit, "aware", "blind")
    np.testing.assert_array_equal(a.U, 0)
    for r, d in np.ndindex(2, 2):
        np.testing.assert_array_equal(a.decide(r, d)[0], a.p[r])
        np.testing.assert_array_equal(a.decide(r, d, shifts=np.zeros_like(a.M))[0], a.p[r])
    for x in dev.x.values():
        x *= np.array([[3.], [2.]])
        x += np.array([[-5.], [11.]])
    b = t.Transfer(dev, t.fit(dev), "aware", "blind")
    for attr in ("M", "S", "T", "U"):
        np.testing.assert_allclose(getattr(a, attr), getattr(b, attr), atol=1e-12)
    small = fake(menus([2, 2]))
    f = t.fit(small)
    assert f[t.MODELS[0]]["blind"]["tau_fpr10"] == small.x["blind"][0, ~small.y].max()+1e-6
    small.y[:] = True
    with pytest.raises(ValueError, match="failures"):
        t.fit(small)


def test_imported_platt_mapping_and_published_cutoffs(monkeypatch):
    dev = fake(menus([2]*24))
    f = t.fit(dev)
    for i, k in enumerate(t.MODELS):
        a, b, mu, sd = t.fit_platt_centered(dev.x["blind"][i], dev.y)
        np.testing.assert_allclose(f[k]["platt"], [a, b, mu, sd], atol=1e-12, rtol=1e-12)
        assert f[k]["logistic"] == pytest.approx(a/sd, abs=1e-12)
    archive = {k: {"calibration": deepcopy(v)} for k, v in f.items()}
    assert t.fit(dev, archive, f) == f
    archive[t.MODELS[0]]["calibration"]["blind"]["tau_fpr10"] += .1
    with pytest.raises(ValueError, match="published"):
        t.fit(dev, archive)
    monkeypatch.setattr(t, "fit_platt_centered", lambda x, y: (20., -20., 0., 2.))
    capped = t.fit(dev)[t.MODELS[0]]
    assert capped["intercept_bound"] and capped["slope_high"] and capped["logistic"] is None


def test_effects_with_identical_donors_or_recipients():
    for h, zero in (([2, 2, -1, -1], "D"), ([2, -1, 2, -1], "R")):
        effects = t.effects(dict(zip(t.CELLS, h)))
        assert effects[zero] == effects["I"] == 0
        assert effects["gap"] == effects["R"]+effects["D"] == 3
    check = t.effects(dict(zip(t.CELLS, [7, 4, 1, 2])))
    assert (check["R"], check["D"], check["I"], check["R_minus_D"]) == (4, 1, 4, 3)


def test_harms_rescues_fallback_and_unequal_length_games():
    m = menus([2, 2, 2, 2, 1], [0, 0, 0, 1, 1])
    m.y = np.array([1, 0, 1, 0, 0, 0, 1, 0, 0], bool)
    m.regret = (~m.y).astype(float)
    m.x = dict(blind=np.tile([1, -1, 1, -1, 1, -1, -1, 1, 1], (2, 1)),
               aware=np.tile([-1, 1, -1, 1, -1, 1, -1, -1, -1], (2, 1)))
    t.pairs(m)
    op = t.Transfer(m, unit(), "aware", "blind")
    pick = op.decide(0, 0)
    assert pick[0].tolist() == [1, 3, 5, 6, 8]
    row = t.outcomes(op, 0, pick)
    for key, expected in dict(harm=[2, 0], rescue=[0, 1], switched=[3, 1], equal_outcome=[1, 0],
                              new_fallback=[0, 2], failures=[2, -1], regret=[2, -1],
                              reversed_good_to_bad=[2, 0], tied_after=[0, 1]).items():
        np.testing.assert_array_equal(row[key], expected)
    stats = t.Paired(m.games)
    rec, values = t.matrix(op, stats, "known", primary=True)
    assert rec["effects"]["QQ"]["mean"] == .5
    assert rec["effects"]["QQ"]["ci95"] == [-1., 2.]
    for k in ("R", "D", "I", "R_minus_D"):
        assert rec["effects"][k]["simultaneous95"] == [0, 0]
        np.testing.assert_array_equal(values[k], 0)


def test_permutations_preserve_vectors_and_singletons():
    m = menus([3, 3, 2, 1, 3], [0, 0, 0, 0, 1])
    for whole, count in ((False, 4), (True, 2)):
        plan, info = t.permutations(m, whole, 50)
        assert info["eligible_states"] == count
        np.testing.assert_array_equal(plan, t.permutations(m, whole, 50)[0])
        assert np.any(plan != m.c)
        for row in plan:
            if whole:
                np.testing.assert_array_equal(row[6:], m.c[6:])
                assert set(map(tuple, row[:6].reshape(2, 3))) == {(0, 1, 2), (3, 4, 5)}
            else:
                for n, _, idx in m.groups():
                    np.testing.assert_array_equal(np.sort(row[idx], axis=1), idx)


def test_forecast_bruteforce_size_fallback_and_signed_error():
    d = menus([3, 3, 3])
    d.x = {"blind": np.tile([-1., 2., -1.]*3, (2, 1))}
    shifts = np.array([[2., 0., 0.], [0., -3., 2.], [0., 0., 2.]])
    d.x["aware"] = d.x["blind"]+np.stack([shifts.ravel(), np.zeros(9)])
    m = menus([3, 2, 1], [0, 1, 1])
    m.x = {"blind": np.tile([-1., 1., -2., 1., 0., -2.], (2, 1))}
    p = t.forecast(d, m, unit(), "aware", "blind")
    qq = p["cells"]["QQ"]
    picks = [pick_pv(m.x["blind"][0, :3]+v, 0., np.arange(3)) for v in shifts]
    assert picks == [0, 0, 1]
    np.testing.assert_allclose(qq["rank_probabilities"][0], np.bincount(picks, minlength=3)/3)
    np.testing.assert_allclose(qq["rank_probabilities"][1], [1/3, 2/3])
    np.testing.assert_allclose(qq["switch"], [2/3, 2/3, 0])
    np.testing.assert_allclose(qq["size_only"], [2/3, 2/3, 0])
    assert p["supported"].tolist() == [True, False, False]
    assert not np.any(p["cells"]["QG"]["switch"])
    m.x["aware"] = np.tile([1., -1., -1., 1., 1., 1.], (2, 1))
    m.y = np.array([0, 1, 1, 1, 1, 1], bool)
    op = t.Transfer(m, unit(), "aware", "blind")
    result = t.score_forecast(m, op, p, t.Paired(m.games), "known")
    a = result["cells"]["QQ"]["all"]["estimates"]
    assert a["predicted_harm"]["mean"] == pytest.approx(1/3)
    assert a["observed_harm"]["mean"] == .5
    assert a["absolute_error_minus_zero"]["mean"] == pytest.approx(-1/3)
    assert a["brier"]["mean"] == pytest.approx((1/9+4/9/2)/2)
    m.y[0] = True
    b = t.score_forecast(m, op, p, t.Paired(m.games), "changed")["cells"]["QQ"]["all"]["estimates"]
    assert b["brier"] == a["brier"] and b["observed_harm"]["mean"] == 0


def records():
    rows, streams = [], {model: [] for model in t.MODELS}
    for i, part in enumerate(("dev", "confirmatory")):
        state, game = f"id|{i}", f"game{i}"
        candidates = [dict(cand_id=str(k), action=str(k), rank=k+1, works=k == 1)
                      for k in range(2)]
        rows.append(dict(game_id=game, state_id=state, partition=part, cands=candidates))
        for model in t.MODELS:
            for arm in t.ARMS:
                for k in range(2):
                    streams[model].append(dict(game_id=game, state_id=state, partition=part,
                                               model=model, cond=arm, cand_id=str(k), action=str(k),
                                               key=f"{state}|{k}|{arm}", L=2*k-1+2*(arm=="aware"),
                                               L_raw=None, prompt_sha="hash"))
    return rows, streams


def test_projection_leakage_metadata_and_sealed_sentinel():
    rows, streams = records()
    def predict():
        d, m = t.project_items(rows, "dev", False)
        t.project_scores((d, m), "alfworld", streams, "blind")
        return json.dumps(t.forecast(d, m, unit(), "aware", "blind"), default=lambda v: v.tolist())
    initial = predict()
    secret = next(str(i) for i in range(100) if t.reserved(str(i)))
    # No candidate field on the reserved record, no score field for a forbidden key.
    assert list(t.retained([dict(game_id=secret, partition="confirmatory")], "dev", {secret})) == []
    for model, lines in streams.items():
        for row in lines:
            if row["partition"] == "confirmatory" and row["cond"] != "blind":
                row["L"] = object()
        lines.append({"key": "reserved"})
    for c in rows[1]["cands"]:
        c["works"] = c["regret"] = object()
    assert predict() == initial
    streams[t.MODELS[1]][0]["prompt_sha"] = "other"
    with pytest.raises(ValueError, match="prompt"):
        predict()
    streams[t.MODELS[1]][0]["prompt_sha"] = "hash"
    streams[t.MODELS[0]][0]["action"] = "other"
    with pytest.raises(ValueError, match="metadata"):
        predict()


def test_synthetic_cli_order_seals_and_overwrite(monkeypatch, tmp_path):
    dev = fake(menus([2]*24))
    test = fake(menus([2]*4+[3, 1], [0, 0, 1, 1, 2, 2]), seed=2)
    args = SimpleNamespace(out=tmp_path/"out", stage="forecast")
    f = t.fit(dev)
    archive = {k: {"calibration": v} for k, v in f.items()}
    monkeypatch.setattr(t, "published", lambda env: tmp_path/"archive.json")
    t.dump(tmp_path/"archive.json", archive)
    monkeypatch.setattr(t, "provenance", lambda args: {"sha256": {"synthetic": "test"}})
    calls = []
    def load(args, env, ref):
        calls.append((env, ref))
        if ref != "blind":
            assert (args.out/"forecast"/"blind.seal").is_file()
        if ref is None:
            assert (args.out/"forecast"/"neutral.seal").is_file()
            return dev, test
        return dev, view(test, ref)
    monkeypatch.setattr(t, "load", load)
    t.run(args)
    assert calls == [(env, ref) for ref in t.TARGETS for env in t.SPECS]
    with pytest.raises(FileExistsError):
        t.run(args)
    args.stage = "evaluate"
    t.run(args)
    root = args.out/"evaluate"
    assert (root/"COMPLETE").is_file()
    data = t.read(root/"metrics.json")
    assert len(data["alfworld"]["contrasts"]) == 5
    for env in t.SPECS:
        native = data[env]["native"][t.MODELS[0]]["neutral"]["losses"]
        a, b, mu, sd = data[env]["fits"][t.MODELS[0]]["platt"]
        x = test.x["neutral"][0]
        p = 1/(1+np.exp(-((x-mu)*a/sd+b)))
        for k, errors in dict(brier=(p-test.y)**2, mae=abs(p-test.y),
                              log_loss=-np.log(np.where(test.y, p, 1-p))).items():
            truth = np.mean([errors[test.cg == i].mean() for i in range(3)])
            assert native[k]["mean"] == pytest.approx(truth)
    with pytest.raises(FileExistsError):
        t.run(args)
    (args.out/"forecast"/"fits.json").write_text("{}")
    with pytest.raises(ValueError, match="checksums"):
        t.verify_checksums(args.out/"forecast", t.forecast_inventory())


def test_no_first_yield_before_exclusion_agreement():
    game = next(str(i) for i in range(100) if not t.reserved(str(i)))
    eligible = dict(game_id=game, partition="confirmatory")
    for part in ("dev", "confirmatory"):
        with pytest.raises(ValueError, match="CED"):
            next(t.retained([eligible, dict(game_id="bad", partition=part)], "dev", {"bad", "absent"}))
    with pytest.raises(ValueError, match="CED"):
        next(t.retained([eligible], "dev", {game}))


def test_neutral_reference_isolation():
    rows, streams = records()
    def pred(ref):
        d, m = t.project_items(rows, "dev", False)
        t.project_scores((d, m), "alfworld", streams, ref)
        return json.dumps(t.forecast(d, m, unit(), "aware", ref), default=lambda v: v.tolist())
    blind, neutral = pred("blind"), pred("neutral")
    for lines in streams.values():
        for row in lines:
            if row["partition"] == "confirmatory":
                if row["cond"] in ("aware", "swapped"):
                    row["L"] = object()
                elif row["cond"] == "blind":
                    row["L"] += 4.
    rows[1]["cands"][0]["works"] = object()
    assert pred("neutral") == neutral and pred("blind") != blind
    changed = pred("blind")
    for lines in streams.values():
        for row in lines:
            if row["partition"] == "confirmatory" and row["cond"] == "neutral":
                row["L"] += 5.
    assert pred("blind") == changed and pred("neutral") != neutral


def test_equal_switch_probability_different_conditional_costs():
    d, m = menus([3, 3]), menus([3])
    d.x = {"blind": np.tile([1., -1., -1.]*2, (2, 1)),
           "aware": np.array([[-1., 1., -1., 1., -1., -1.],
                               [-1., -1., 1., 1., -1., -1.]])}
    m.x = {"blind": d.x["blind"][:, :3]}
    forecasts = t.forecast(d, m, unit(), "aware", "blind")
    m.x["aware"] = d.x["aware"][:, :3]
    m.y = np.array([True, False, True])
    result = t.score_forecast(m, t.Transfer(m, unit(), "aware", "blind"), forecasts,
                              t.Paired(m.games), "known")
    cells = result["cells"]
    a, b = [cells[k]["all"]["estimates"] for k in ("QQ", "QG")]
    assert a["predicted_switch"]["mean"] == b["predicted_switch"]["mean"] == .5
    assert a["predicted_harm"]["mean"] == .5 and b["predicted_harm"]["mean"] == 0.
