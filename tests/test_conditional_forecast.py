from types import SimpleNamespace

import numpy as np
import pytest

from wf import conditional_forecast as f


def case(root, mode="prospective", target="corruption"):
    spec, inputs = f.example(mode, target, mode == "contemporaneous")
    files = [root/name for name in ("spec", "dev", "y", "eval", "pred")]
    for path, data in zip(files, (spec, inputs["development"], inputs["development_outcomes"],
                                  inputs["evaluation"])):
        f.publish(path, data)
    return files, inputs["evaluation_outcomes"]


@pytest.mark.parametrize("field", ["oracle_cost", "context", "variant", "feasible", "future", "picked"])
def test_forbidden_fields(tmp_path, field):
    files, _ = case(tmp_path)
    payload = f.read(files[3])[0]
    payload["rows"][0][field] = [1., 2., 3.]
    files[3].write_bytes(f.encode(payload))
    with pytest.raises(ValueError, match="forbidden"):
        f.freeze(*files)
    assert not files[-1].exists()


@pytest.mark.parametrize("kind", ["duplicate", "missing", "nonfinite", "swap", "wrong_panel", "partial"])
def test_strict_projection(tmp_path, kind):
    files, _ = case(tmp_path)
    payload = f.read(files[3])[0]
    row = payload["rows"][0]
    if kind == "duplicate":
        payload["rows"].append(row)
    elif kind == "missing":
        payload["rows"].pop()
    elif kind == "nonfinite":
        files[3].write_bytes(f.encode(payload).replace(b"0.25", b"1e800", 1))
    elif kind == "swap":
        row["actions"].reverse()
    elif kind == "wrong_panel":
        payload["panel_sha256"] = "0"*64
    else:
        row["reference"].pop()
    if kind != "nonfinite":
        files[3].write_bytes(f.encode(payload))
    with pytest.raises(ValueError):
        f.freeze(*files)


@pytest.mark.parametrize("column", ["family", "history_sha256"])
def test_disjoint(column):
    spec, _ = f.example()
    spec["roster"][-1][column] = spec["roster"][0][column]
    with pytest.raises(ValueError, match="overlap"):
        f.manifest(spec)


def test_fit_failure_and_single_class(tmp_path, monkeypatch):
    files, _ = case(tmp_path)
    monkeypatch.setattr(f, "minimize", lambda *_,**kw: SimpleNamespace(success=False))
    with pytest.raises(ValueError, match="converge"):
        f.freeze(*files)
    payload = f.read(files[2])[0]
    for r in payload["rows"]:
        r["value"] = 0.
    files[2].write_bytes(f.encode(payload))
    with pytest.raises(ValueError, match="single development"):
        f.freeze(*files)


def test_external_pin_precedes_outcomes_and_no_overwrite(tmp_path):
    files, _ = case(tmp_path)
    pin = f.freeze(*files)
    with pytest.raises(FileExistsError):
        f.freeze(*files)
    files[-1].write_bytes(files[-1].read_bytes()+b" ")
    with pytest.raises(ValueError, match="commitment"):
        f.evaluate(files[-1], pin, tmp_path/"does-not-exist", tmp_path/"out")


def test_mutating_unseen_outcomes_does_not_change_prospective_predictions(tmp_path):
    files, labels = case(tmp_path)
    pin = f.freeze(*files)
    first = f.read(files[-1])[0]
    assert set(first["predictions"]) == {"constant", "size", "margin"}
    f.publish(tmp_path/"eval-outcome", labels)
    f.evaluate(files[-1], pin, tmp_path/"eval-outcome", tmp_path/"before")
    for r in labels["rows"]:
        r["value"] = 1-r["value"]
    f.publish(tmp_path/"changed", labels)
    assert f.freeze(*files[:-1], tmp_path/"copy") == pin
    f.evaluate(files[-1], pin, tmp_path/"changed", tmp_path/"after")
    assert f.read(tmp_path/"before")[0]["observed_mean"] != f.read(tmp_path/"after")[0]["observed_mean"]
    labels["rows"].pop()
    f.publish(tmp_path/"partial", labels)
    with pytest.raises(ValueError, match="missing"):
        f.evaluate(files[-1], pin, tmp_path/"partial", tmp_path/"refused")


@pytest.mark.parametrize("target", ["candidate_flip", "selection_switch"])
def test_current_scores_reconstruct_ties_and_fallback(tmp_path, target):
    files, labels = case(tmp_path, "contemporaneous", target)
    pin = f.freeze(*files)
    f.publish(tmp_path/"labels", labels)
    f.evaluate(files[-1], pin, tmp_path/"labels", tmp_path/"out")
    data = f.read(tmp_path/"out")[0]
    assert data["summary"]["reconstruction"]["losses"]["brier"] == {"mean":0., "ci95":None}
    assert {"geometry","signed","absolute","raw_variant","nuisance"} <= data["summary"].keys()
    assert f.pick([0., 0., -.01]) == 0
    assert f.pick([0., .01, .02]) == 1
    labels["rows"][0]["value"] = 1-labels["rows"][0]["value"]
    f.publish(tmp_path/"wrong", labels)
    with pytest.raises(ValueError, match="replay mismatch"):
        f.evaluate(files[-1], pin, tmp_path/"wrong", tmp_path/"bad")


def test_cost_is_signed_family_weighted_and_paired(tmp_path):
    files, labels = case(tmp_path, target="episode_cost_change")
    pin = f.freeze(*files)
    f.publish(tmp_path/"labels", labels)
    f.evaluate(files[-1], pin, tmp_path/"labels", tmp_path/"out")
    result = f.read(tmp_path/"out")[0]
    forecast = f.read(files[-1])[0]
    roster = f.manifest(forecast["spec"])
    families = {}
    for r in labels["rows"]:
        families.setdefault(roster[r["id"]]["family"], []).append(r["value"])
    mean = np.mean([np.mean(g) for g in families.values()])
    assert result["observed_mean"] == pytest.approx(mean)
    assert result["summary"]["zero"]["losses"]["bias"]["mean"] == pytest.approx(-mean)
    comparison = result["summary"]["margin"]["minus"]["zero"]["mae"]
    assert comparison["mean"] == pytest.approx(
        result["summary"]["margin"]["losses"]["mae"]["mean"] -
        result["summary"]["zero"]["losses"]["mae"]["mean"])
    assert "margin" not in result["summary"]["margin"]["minus"]


def test_seal_rejects_duplicate_json_keys(tmp_path):
    (tmp_path/"input").write_text('{"item":0,"item":1}')
    with pytest.raises(ValueError, match="duplicate JSON"):
        f.read(tmp_path/"input")


@pytest.mark.parametrize("target", [*f.LOCAL_EVENTS, "local_cost_change"])
def test_same_action_local_zero_enforced_before_fit_and_evaluation(tmp_path, target):
    files, labels = case(tmp_path, "contemporaneous", target)
    def invalid(visible, payload):
        same = next(row["id"] for row in f.read(visible)[0]["rows"] if not f.switched(row, 0.))
        r = next(r for r in payload["rows"] if r["id"] == same)
        assert r["value"] == 0
        r["value"] = 1
    dev = f.read(files[2])[0]
    original = files[2].read_bytes()
    invalid(files[1], dev)
    files[2].write_bytes(f.encode(dev))
    with pytest.raises(ValueError, match="zero local"):
        f.freeze(*files)
    files[2].write_bytes(original)
    pin = f.freeze(*files)
    invalid(files[3], labels)
    f.publish(tmp_path/"bad", labels)
    with pytest.raises(ValueError, match="zero local"):
        f.evaluate(files[-1], pin, tmp_path/"bad", tmp_path/"result")


def test_same_action_does_not_constrain_episode_cost(tmp_path):
    files, labels = case(tmp_path, "contemporaneous", "episode_cost_change")
    pin = f.freeze(*files)
    flag = f.read(files[-1])[0]
    key = flag["ids"][flag["selected_action_changed"].index(False)]
    next(r for r in labels["rows"] if r["id"] == key)["value"] = -3.
    f.publish(tmp_path/"labels", labels)
    f.evaluate(files[-1], pin, tmp_path/"labels", tmp_path/"result")


def test_signed_cost_events_are_disjoint_and_zero_is_neither():
    def labels(target):
        return [r["value"] for r in f.example(target=target)[1]["evaluation_outcomes"]["rows"]]
    delta = np.array(labels("local_cost_change"))
    assert np.array_equal(labels("cost_worsened"), delta > 0)
    assert np.array_equal(labels("cost_improved"), delta < 0)
    assert np.array_equal(labels("cost_changed"), delta != 0)


def test_size_rates_condition_the_evaluation_design_weights():
    # One family contributes one menu of size 2, another contributes one of
    # size 2 and two of size 3. Thus the first family has 3/4 of size-2 mass.
    w = np.array([.5, 1/6, 1/6, 1/6])
    sizes = np.array([2, 2, 3, 3])
    assert f.size_rates(np.array([1., 0., 0., 1.]), sizes, w) == pytest.approx({2:.75, 3:.5})
    assert f.size_rates(np.array([-1., 1., 0., 1.]), sizes, w) == pytest.approx({2:-.5, 3:.5})
