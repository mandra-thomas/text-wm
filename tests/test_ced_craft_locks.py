"""Adversarial lock, optimization and clustered-estimation checks on planted fixtures."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from wf.conditional_forecast import publish, read
from wf.research.ced_craft import common as c, correction as mix, forecast as f, planted, project
from wf.research.ced_craft.evaluate import Summary, analyze, interval
from wf.research.ced_craft.predict import commit

MODEL = next(iter(c.MODELS))


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp("ced-lock")/"replay"
    m = planted.run(root)
    pins = read(root/"validation.json")[0]["projections"]
    return ({k: (root/"panels"/k/"panel.json", v) for k, v in pins.items()},
            [(root/(k+".json"), m["pins"][k]) for k in c.PHASES])


def test_withheld_values_and_role_seals(pipeline, tmp_path):
    panels, prior = pipeline
    rows, y, fit, provenance = planted.fixture()
    for r in rows:
        if r["game"] not in fit:
            for m in c.MODELS:
                for line in ("aware", "swapped"):
                    r["scores"][m][line] = [7.]*5
            y[r["id"]] = dict(works=[True]*5, before=1, after=[0]*5, regret=[0]*5)
    alt = tmp_path/"projected"
    pins = project.write_panels(alt, rows, y, fit, provenance, synthetic=True)
    for k in pins:
        assert (pins[k] == panels[k][1]) == (k in ("fit","blind","neutral"))
    def release(k):
        return alt/k/"panel.json", pins[k]
    previous = []
    for phase in ("blind", "neutral"):
        path = tmp_path/(phase+".json")
        seal = commit(phase, release("fit"), release(phase), previous, path)
        assert seal == prior[len(previous)][1] and path.read_bytes() == prior[len(previous)][0].read_bytes()
        previous.append((path, seal))
    with pytest.raises(FileExistsError):
        publish(previous[0][0], {"overwritten":True})
    with pytest.raises(ValueError, match="projection drift"):
        analyze(release("current"), panels["outcomes"], pins["fit"], prior, tmp_path/"never")
    wrong = tmp_path/"tamper.json"
    wrong.write_bytes(prior[0][0].read_bytes()+b" ")
    with pytest.raises(ValueError, match="digest"):
        commit("neutral", panels["fit"], panels["neutral"], [(wrong, prior[0][1])], tmp_path/"never")
    with pytest.raises(ValueError):
        commit("current", panels["fit"], panels["current"], prior[:1], tmp_path/"never")
    with pytest.raises(ValueError):
        commit("current", panels["fit"], panels["current"], prior[1::-1], tmp_path/"never")
    with pytest.raises(ValueError):
        commit("blind", panels["fit"], panels["current"], [], tmp_path/"never")
    with pytest.raises(ValueError):
        analyze(panels["current"], ("inaccessible", "0"*64), pins["fit"], prior[:2], tmp_path/"never")
    for k, update in (("extra", {"label":False}), ("bad_action", {"actions":["craft red"]*5})):
        obj = c.read_pin(*panels["blind"])
        obj["rows"][0].update(update)
        path = tmp_path/k
        seal = publish(path, obj)
        with pytest.raises(ValueError):
            commit("blind", panels["fit"], (path, seal), [], tmp_path/"never")
    assert not (tmp_path/"never").exists()


def test_join_rejects_changed_keys_and_costs(pipeline, tmp_path):
    panels, prior = pipeline
    for i in range(6):
        outcome = c.read_pin(*panels["outcomes"])
        rows = outcome["rows"]
        if i == 0:
            rows.reverse()
        elif i == 1:
            rows.pop()
        elif i == 2:
            rows[1] = rows[0]
        elif i == 3:
            rows[0]["outcome"]["after"][0] += 1
        elif i == 4:
            rows[0]["unexpected"] = 0
        else:
            rows[0]["outcome"]["works"][0] = 1
        path = tmp_path/f"bad{i}"
        seal = publish(path, outcome)
        with pytest.raises(ValueError):
            analyze(panels["current"], (path, seal), panels["fit"][1], prior, tmp_path/"never")
    for key in ("fit", "blind", "neutral", "current"):
        panel = c.read_pin(*panels[key])
        panel["rows"][0]["scores"][MODEL][next(iter(c.VIEWS[key]))][0] = float("inf")
        with pytest.raises(ValueError):
            c.validate(panel, key)
    rows, y, fit, _ = planted.fixture()
    old = next(r for r in rows if r["game"] in fit)
    new = next(r for r in rows if r["game"] not in fit)
    new["history_sha"] = old["history_sha"]
    with pytest.raises(ValueError, match="split leakage"):
        project.panels(rows, y, fit, True)


def test_one_class_and_optimizer_convergence(monkeypatch, pipeline):
    panels, _ = pipeline
    rows = c.read_pin(*panels["fit"])["rows"]
    d = c.Data(rows, MODEL, True)
    maps, blocked = mix.cal_maps(d)
    assert not blocked
    tau = {k:c.threshold(s, d.y) for k,s in d.s.items()}
    bad = copy.deepcopy(d)
    bad.s["blind"][:] = 1
    bad.s["aware"] = -bad.y.astype(float)
    reduced, unavailable = mix.cal_maps(bad)
    assert set(unavailable) == {"blind","aware"}
    assert mix.detector(d, d, tau, reduced)["unavailable"]
    bad.y[:] = True
    assert not mix.cal_maps(bad)[0]
    assert mix.detector(bad, d, {**tau,"aware":-100.}, maps)["positive"] == 0
    same = copy.deepcopy(d)
    same.s["aware"] = same.s["blind"].copy()
    pred = f.predict(same, d, "aware", "blind", {**tau,"aware":tau["blind"]}, True)
    assert pred["targets"]["switch"]["unavailable"] and pred["targets"]["switch"]["count"] == 0
    assert "observed_geometry" in pred["targets"]["cost"]["estimates"]
    x = mix.evidence(d, "aware")
    logits = (d.y.astype(float)*2-1)*1e5
    extreme = mix.fit_weight(x, d, logits, -logits)
    assert len(extreme["starts"]) == 3 and all(np.isfinite(s["objective"]) for s in extreme["starts"])
    def fail(fun, init, **kwargs):
        return SimpleNamespace(fun=1., success=init[0] != 0, jac=np.zeros_like(init), x=init)
    monkeypatch.setattr(mix, "minimize", fail)
    result = mix.correction(d, d, d, tau)
    for method in ("learned","ablation"):
        assert result["mixture"][method]["unavailable"] and method not in result["methods"]["aware"]
    assert {"union", "omitted", "context", "fixed", "gate"} <= result["methods"]["aware"].keys()


def test_pooled_auroc_and_game_bootstrap():
    g = np.array(["A","A","B","C","D","E","F"])
    s = Summary(g)
    x = np.arange(len(g)*5).reshape(-1, 5)
    y = x%3 == 1
    score = x%7
    report, draws = s.pooled_auc("a", score, y)
    def brute(counts):
        copy_idx = np.repeat(np.arange(len(g)), counts[s.group].astype(int))
        val, label = score[copy_idx], y[copy_idx]
        a, b = val[label], val[~label]
        return np.mean([1 if i>j else .5 if i==j else 0 for i in a for j in b])
    assert report["estimate"] == brute(np.ones(6))
    for i in (0, 1, 7, 11, 103):
        assert draws[i] == brute(s.draws[i])
    one, bad = s.pooled_auc("b", score, np.ones_like(y))
    assert one["estimate"] is None and not np.isfinite(bad).any()
    assert s.measure("balanced", np.arange(7))["estimate"] == (.5+2+3+4+5+6)/6
    assert s.measure("summed", np.arange(7), total=True)["estimate"] == 21/6
    assert interval(0., np.ones(4000), 6)["interval"] is None
    assert interval(0., np.arange(4000.), 4)["interval"] is None
    assert interval(0., np.r_[np.arange(3799.), np.full(201, np.nan)], 10)["interval"] is None


def test_rehashed_payload_rejected_before_outcome(pipeline, tmp_path, monkeypatch):
    from wf.research.ced_craft import evaluate
    panels, prior = pipeline
    old = evaluate.read_pin
    def guarded(path, pin):
        assert path != panels["outcomes"][0], "outcome read before prior validation"
        return old(path, pin)
    monkeypatch.setattr(evaluate, "read_pin", guarded)
    for i in range(6):
        rec = c.read_pin(*prior[-1])
        model = rec["models"][MODEL]
        cost = model["forecasts"]["aware-blind"]["targets"]["cost"]
        if i == 0:
            model["forecasts"].pop("swapped-neutral")
        elif i == 1:
            cost["fits"]["observed_geometry"].pop("center")
        elif i == 2:
            cost["estimates"]["observed_shifts"].pop()
        elif i == 3:
            model["correction"].pop("detector")
        elif i == 4:
            model["correction"]["methods"]["aware"]["learned"]["picks"][0] = -1
        else:
            rec["models"][MODEL] = {}
        rec["models_sha256"] = c.sha(rec["models"])
        path = tmp_path/f"changed{i}.json"
        changed = [*prior[:2], (path, publish(path, rec))]
        with pytest.raises(ValueError):
            analyze(panels["current"], panels["outcomes"], panels["fit"][1], changed, tmp_path/"never")
