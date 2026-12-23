"""Planted tests only. No archive access and no numerical examples from the studies."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.stats import ttest_1samp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import pb_inputs as src
import pb_analysis as a
import pb_audit as cli
import pb_display as display


def example():
    return dict(query=["take", 1, 4], query_chooser="explore", names=["key", "coin"], probe_id="p",
                hist=[["look"]], hist_len=1, cues={
                    "aligned": dict(task=1, task_line="find the coin", ref={"int": .3}),
                    "other": dict(task=0, task_line="find the key", ref={"int": .08}),
                    "neutral": dict(task=2, task_line="explore the house", ref={"int": .12})})


def score_rows():
    base = dict(probe_id="p", set="int", tag_mode="none", query_tag="explore", straddle=False, mass_full=.8)
    records = [dict(base, role=role, L_full=v, logp_succ=v-10, logp_fail=-10)
               for role, v in zip(src.ROLES, (4, -3, 1))]
    return records+[dict(base, role=r, probe_id="excluded", set="anchor", L_full="DO NOT DECODE")
                    for r in src.ROLES]


def rows(data):
    return b"".join(cli.encode(d) for d in data)


def read(data):
    return src.scores(rows(data), {"p": {}}, {"p": "int", "excluded": "anchor"}, nrows=6)


def test_selected_asymmetric_roles_and_excluded_sentinel():
    x, m, st = read(score_rows()[::-1])
    assert_allclose(x, [[4, -3, 1]])
    assert_allclose(m, [[.8, .8, .8]])
    assert not st.any()
    assert_allclose(read(score_rows())[0], x)
    assert_allclose(a.role_shifts(x), [[3, -4, 7]])
    assert src.metadata(example())["band"] == 2
    assert [src.band(p) for p in [.07999, .08, .2999, .30]] == [0, 1, 1, 2]


@pytest.mark.parametrize("key,value", [
    ("set", "anchor"), ("probe_id", "wrong"), ("role", "neutral"), ("tag_mode", "tag"),
    ("query_tag", "informed"), ("L_full", 5), ("logp_succ", "nan"), ("mass_full", None),
    ("role", "bad"), ("L_full", True), ("straddle", 1)])
def test_invalid_score(key, value):
    d = score_rows()
    d[0][key] = value
    with pytest.raises(ValueError):
        read(d)


def test_bad_rows():
    with pytest.raises(ValueError):
        read(score_rows()[1:])
    raw = rows(score_rows()).replace(b'"L_full":4', b'"L_full":Infinity')
    with pytest.raises(ValueError):
        src.scores(raw, {"p": {}}, {"p": "int", "excluded": "anchor"}, 6)
    with pytest.raises(ValueError):
        src.decode('{"k":1,"k":2}')


@pytest.mark.parametrize("prob", [0, 1, -1, np.nan, np.inf])
def test_bad_probes(prob):
    p = example()
    p["cues"]["other"]["ref"]["int"] = prob
    with pytest.raises(ValueError):
        src.metadata(p)
    p = example()
    p["cues"]["aligned"], p["cues"]["other"] = p["cues"]["other"], p["cues"]["aligned"]
    with pytest.raises(ValueError):
        src.metadata(p)
    p = example()
    p["hist_len"] = 1.0
    with pytest.raises(ValueError):
        src.metadata(p)


def test_manifest_provenance(tmp_path, monkeypatch):
    digest = "a"*64
    for path in ("/x", "a/../b", "././a", "a//b", "x/.", "../b", "a\\b"):
        with pytest.raises(ValueError):
            src.manifest(f"{digest}  {path}\n".encode())
    with pytest.raises(ValueError):
        src.manifest(f"{digest}  ./a\n{digest}  a\n".encode())
    specs = {}
    for study in src.MANIFESTS:
        lines = []
        for arm, origin in src.STUDY.items():
            if origin != study:
                continue
            for world in src.WORLDS:
                for seed in src.SEEDS:
                    key = src.relative(world, arm, seed)
                    p = tmp_path/study/key
                    p.parent.mkdir(parents=True)
                    body = f"{world}/{arm}/{seed}".encode()
                    p.write_bytes(body)
                    lines.append(f"{sha256(body).hexdigest()}  ./{key}\n")
        data = "".join(lines).encode()
        (tmp_path/study.lower()).with_suffix(".sha256").write_bytes(data)
        specs[study] = (study.lower()+".sha256", sha256(data).hexdigest())
    monkeypatch.setattr(src, "MANIFESTS", specs)
    assert len(src.admit(tmp_path)) == 96
    p = tmp_path/"PB_E3A"/src.relative("LR1", "S5", 3)
    for w, arm, s in (("LR1", "S5", 4), ("LR9", "S5", 3), ("LR1", "M10m", 3)):
        other = tmp_path/"PB_E3A"/src.relative(w, arm, s)
        original, swap = p.read_bytes(), other.read_bytes()
        p.write_bytes(swap)
        other.write_bytes(original)
        with pytest.raises(ValueError, match="SHA-256"):
            src.admit(tmp_path)
        p.write_bytes(original)
        other.write_bytes(swap)
    p.unlink()
    with pytest.raises(FileNotFoundError):
        src.admit(tmp_path)
    (tmp_path/"b2.sha256").write_bytes(b"")
    with pytest.raises(ValueError, match="SHA-256"):
        src.admit(tmp_path)


def test_gate():
    e = {"main_runs_done": 72, "competence_gate": dict(
        status="pass", invalid_runs={}, not_competent_runs=[],
        runs_per_arm={k: dict(runs=24, valid=24, competent=24) for k in ("P5", "S5", "M10m")})}
    src.attest(e)
    for field, value in (("status", "fail"), ("invalid_runs", {"x": 1}), ("not_competent_runs", ["x"])):
        bad = deepcopy(e)
        bad["competence_gate"][field] = value
        with pytest.raises(ValueError):
            src.attest(bad)
    e["competence_gate"]["runs_per_arm"]["S5"]["competent"] -= 1
    with pytest.raises(ValueError):
        src.attest(e)


def test_forecast_mapping_and_stops():
    worlds = {"LR1": {"p": {"length": 0}}}
    p = dict(set="RAND", probe_id="p", gen="LR1", hist_len=0,
             S=0, S5=0, ep10=-2, step10=-2, ep10m=3, step10m=3)
    op = {"sets": {"RAND": {"mean_excess_nats": {"LR1": {k: {"overall": p[k]} for k in src.USED}}}}}
    src.attach_predictions(worlds, rows([p, dict(p, set="excluded", ep10="bad")]), op)
    assert worlds["LR1"]["p"]["predictions"]["ep10"] == -2
    for key, value in (("S", .1), ("S5", -.2), ("step10", 4), ("step10m", 4),
                       ("hist_len", 1), ("gen", "LR9"), ("probe_id", "q")):
        with pytest.raises(ValueError):
            src.attach_predictions(worlds, rows([dict(p, **{key: value})]), op)
    for case in ([], [p, p]):
        with pytest.raises(ValueError):
            src.attach_predictions(worlds, rows(case), op)
    op["sets"]["RAND"]["mean_excess_nats"]["LR1"]["S"]["overall"] = 1
    with pytest.raises(ValueError, match="prediction mean"):
        src.attach_predictions(worlds, rows([p]), op)


def test_literal_seed_and_historical_reproduction():
    x = np.zeros((12, 3, 4, 3))
    x[:, :, 0, 2] = np.arange(3, 15)[:, None]
    x[:, 1:, 2, 2] = 3
    records = [dict(seed=f"seed{s}", E_M=s, E_S=0) for s in reversed(src.SEEDS)]
    pub = {"tld": {"per_world": {"LR1": {"M10": {"rows": records}}}},
           "e3a": {"mean_excess_nats": {"LR1|M10m": dict(overall=2, len1to5=3),
                                        "LR1|S5": dict(overall=0, len1to5=0)}}}
    lens = np.arange(3)
    assert len(a.reproduce(x, lens, "LR1", pub)) == 28
    with pytest.raises(ValueError):
        a.reproduce(x[::-1], lens, "LR1", pub)
    with pytest.raises(KeyError):
        a.reproduce(x, lens, "LR9", pub)
    with pytest.raises(ValueError):
        a.reproduce(x, lens[::-1], "LR1", pub)
    records.pop()
    with pytest.raises(ValueError):
        a.reproduce(x, lens, "LR1", pub)


def fixture(n=7):
    lens = np.arange(n) % 6
    bands = np.arange(n) % 3
    # Two empty histories tie. Length one crosses two bands and length two repeats a band.
    if n == 7:
        lens = np.array([0, 0, 1, 1, 1, 2, 2])
        bands = np.array([0, 1, 1, 1, 2, 2, 2])
    return [dict(length=int(l), band=int(b), probabilities=[.2, .6, .4],
                 predictions=dict(S=0., S5=0., ep10=float(j+1), ep10m=float(j%2),
                                  step10=float(j+1 if not l else -j), step10m=float(j%2)))
            for j, (l, b) in enumerate(zip(lens, bands))]


def test_hand_example_forecasts_controls_and_product():
    items = fixture()
    _, pred = a.prediction(items, a.dimensions(items))
    # Independent arithmetic. The three length-one predictions are 3, 3, 5.
    assert_allclose(pred["episode"], [1, 1, 3, 3, 5, 5, 7])
    assert_allclose(pred["length"], [1, 1, 11/3, 11/3, 11/3, 6, 6])
    assert_allclose(pred["length_band"], [1, 1, 3, 3, 5, 6, 6])
    assert_allclose(pred["step"][:2], pred["episode"][:2])
    for name in ("episode", *a.CONTROLS):
        d = a.losses(np.stack([pred[name]]*2), pred)
        assert np.all(d["gain.step"][:, :2] == 0)
        if name == "episode":
            assert_allclose(d["gain.length"].mean(), 2/3)
            assert_allclose(d["gain.finer_over_length"].mean(), 8/21)
            assert_allclose(d["gain.length_band"].mean(), 2/7)
            assert d["gain.zero"].mean() > 0 and d["gain.step"].mean() > 0
        else:
            assert d["gain."+name].mean() < 0
        assert_allclose(d["twice_alignment"]-d["amplitude_penalty"], d["gain.length"])
    d = a.losses(np.zeros((2, 7)), {k: pred["episode"] for k in pred})
    assert all((d["gain."+c] == 0).all() for c in a.GAINS)


def test_neutral_roles_and_offset_errors():
    items = fixture()
    refs = a.references(items)
    comps, _ = a.prediction(items, a.dimensions(items))
    raw = np.tile(refs[None, :, None, :], (2, 1, 4, 1))
    raw[..., 0] += comps["episode"][:, :4]+4

    def measure(values):
        shifts = a.read_shifts(values, refs)
        x = a.excess(shifts, refs)
        return a.quantities(shifts, x, comps)

    d = measure(raw)
    for k in src.ARMS:
        assert_allclose(d["error.episode."+k], 4)
    assert_allclose(d["error.episode.interaction"], 0, atol=1e-12)
    for r, expected in enumerate(([2, 0, 2], [0, 2, -2], [-2, -2, 0])):
        v = raw.copy()
        v[:, :, 0, r] += 2
        changed = measure(v)
        for j, role in enumerate(a.ROLES):
            key = "excess."+role+".interaction"
            assert_allclose(changed[key]-d[key], expected[j], atol=1e-12)


def test_movement_within_between_redistribution_thresholds():
    q = {"x": np.array([[1., 1., 1.], [-1., -1., -1.]])}
    summary, _ = a.summarize(q, np.ones(3, bool))
    t = summary["x"][a.TYPICAL]
    assert t["mean_within_seed_cancellation"] == 0
    assert t["between_seed_cancellation"] == t["cancellation"] == 1
    assert t["absolute"] == t["normalized_cancellation"] == 1
    assert summary["x"][a.PATTERN]["absolute"] == 0
    assert summary["x"][a.PATTERN]["direction"] is None
    assert a.normalize({"signed": .01, "absolute": .01})["direction"] is None
    q = {"x": np.array([[-2., 2., -1., 1.]]*2)}
    dec = a.partition(q, np.array([0, 1, 1, 2]))["x"]
    assert_allclose(dec["average_within_seed"], [.5, 1., 1.5])
    m = a.movement(np.array([[-.25, .5, 1., 0.]]))
    assert_allclose([m["ge025"], m["ge050"], m["ge100"]], [[.75], [.5], [.25]])
    assert_allclose(m["q25"], [-.0625])
    x = np.zeros((2, 2, 4, 3))
    x[:, 0, 0, :] = 2
    x[:, 1, 1, :] = -2
    v = a.magnitude(x)["named_other"]["increment20"]
    assert [v[k]["mean"] for k in ("net", "gross_increase", "gross_decrease", "mean_absolute_movement")] == [0, 1, 1, 2]


def test_holm_ties_constants_and_student_reference():
    from wf.analysis.stats import holm as reference_holm
    ps = [.04, .001, .01, .01, 1, 0., .004, .2, .3]
    assert_allclose(a.holm(ps), [.16, .008, .06, .06, 1, 0, .028, .6, .6])
    oracle = reference_holm(dict(enumerate(ps)))
    assert_allclose(a.holm(ps), [oracle[k] for k in range(9)])
    # Independent closure of all Bonferroni intersection tests, including the constant cell.
    closed = np.zeros(len(ps))
    for subset in range(1, 2**len(ps)):
        idx = [k for k in range(len(ps)) if subset & (1 << k)]
        local = min(1., len(idx)*min(ps[k] for k in idx))
        closed[idx] = np.maximum(closed[idx], local)
    assert_allclose(a.holm(ps), closed)
    for v in (np.zeros(12), np.full(12, 7.1), np.arange(12)*1e-14+1):
        r = a.interval(v, test=True)
        assert r["constant"] and r["adjustment_input"] == 1 and r["p"] is r["ci95"] is None
    v = np.arange(12)-4.
    r = a.interval(v, test=True)
    ref = ttest_1samp(v, popmean=0)
    assert_allclose(r["p"], ref.pvalue)
    assert_allclose(r["ci95"], ref.confidence_interval(.95))
    assert_allclose(r["bonferroni_ci"], ref.confidence_interval(1-.05/9))


def test_opposed_worlds_length_omissions_and_mean_identity():
    loss, dims = {}, {}
    for w, n, sign in (("LR1", 7, 1), ("LR9", 10, -1)):
        y = np.zeros((12, n))
        y[:, 0] = np.arange(12)*sign
        y[:, -1] = -2*sign
        pred = {k: np.zeros(n) for k in a.FORECASTS}
        pred["episode"] = np.ones(n)
        length = np.arange(n)%6
        dims[w] = dict(length=length)
        loss[w] = a.losses(y, pred)
        g = loss[w]["gain.zero"]
        assert_allclose(g[-1], g[:-1].mean(0))
    tests = a.family(loss, dims)["tests"]
    assert len(tests) == 9
    for k in range(6):
        expected = np.mean([tests[p+".zero"]["leave_one_length_out"][k] for p in src.WORLDS])
        assert_allclose(tests["equal_world.zero"]["leave_one_length_out"][k], expected)
    assert tests["LR1.zero"]["positive"] and tests["LR1.zero"]["negative"]
    d = a.sensitivity(np.array([-1]*11+[12.]), [-1., 0., 1.])
    assert d["reversing_seeds"] == [14] and d["reversing_lengths"] == [0]


def test_resume_and_completion(tmp_path):
    out = tmp_path/"a"
    assert not cli.prepare(out, dict(code="a"))
    path = out/"blocks"/"x.gz"
    key = dict(seed=3)
    payload = dict(data=[1.2])
    assert cli.checkpoint(path, key, payload) == payload
    with pytest.raises(ValueError):
        cli.checkpoint(path, dict(seed=4))
    with pytest.raises(ValueError):
        cli.prepare(out, dict(code="b"))
    cli.atomic(out/"SHA256SUMS", cli.hashes(out))
    assert cli.prepare(out, dict(code="a"))
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        cli.prepare(out, dict(code="a"))
    with pytest.raises(ValueError):
        cli.encode({"bad": np.nan})


def test_synthetic_pipeline(tmp_path, monkeypatch):
    # Whole output path with the frozen world/seed/item dimensions, no external data.
    worlds = {w: {str(k): v for k, v in enumerate(fixture(900))} for w in src.WORLDS}
    public = {"tld": {"per_world": {}}, "e3a": {"mean_excess_nats": {}}}
    for w in worlds:
        records = [dict(seed=f"seed{s}", E_M=s, E_S=0) for s in src.SEEDS]
        public["tld"]["per_world"][w] = {"M10": {"rows": records}}
        for arm in ("M10m", "S5"):
            public["e3a"]["mean_excess_nats"][w+"|"+arm] = dict(overall=0., len1to5=0.)

    def planted(root, allowed, w, s, selected, universe):
        refs = a.references(list(selected.values()))
        raw = np.tile(refs[:, None, :], (1, 4, 1))
        raw[:, 0, 0] += s
        return raw, {arm: {"rows": 2700} for arm in src.ARMS}

    monkeypatch.setattr(cli, "read_block", planted)
    args = (None, tmp_path, {"allowed": {}}, worlds, dict(LR1={}, LR9={}), public)
    public["e3a"]["mean_excess_nats"]["LR9|S5"]["overall"] = .01
    with pytest.raises(ValueError):
        cli.collect(*args)
    assert not (tmp_path/"blocks").exists()
    public["e3a"]["mean_excess_nats"]["LR9|S5"]["overall"] = 0.
    observed, history, diag = cli.collect(*args)
    assert len(history) == 56 and len(list((tmp_path/"blocks").iterdir())) == 24
    monkeypatch.setattr(cli, "read_block", lambda *args: pytest.fail("unexpected re-read"))
    resumed, _, _ = cli.collect(*args)
    assert_allclose(observed["LR1"][0], resumed["LR1"][0])
    m, seeds, plot = cli.analyze(worlds, observed)
    json.loads(cli.encode(m))
    json.loads(cli.encode(seeds))
    assert len(m["tests"]) == 9
    assert m["results"]["LR1"]["joint_forecast_cells"]["0|1"]["prediction"] is None
    assert "OLMo-2-0425-1B" in display.report(m)
    assert display.figure(m, plot).startswith(b"\x89PNG")


def test_opposite_worlds_absolute_movement_and_constant_family():
    loss, dims, summaries = {}, {}, {}
    for w, sign in zip(src.WORLDS, (1., -1.)):
        y = sign*np.ones((12, 6))
        summaries[w] = a.summarize({"y": y}, np.ones(6, bool))[0]["y"][a.TYPICAL]
        pred = {k: np.zeros(6) for k in a.FORECASTS}
        pred["episode"] = np.ones(6)
        loss[w] = a.losses(y, pred)
        dims[w] = {"length": np.arange(6)}
    assert np.mean([d["signed"] for d in summaries.values()]) == 0
    assert np.mean([d["absolute"] for d in summaries.values()]) == 1
    result = a.family(loss, dims)
    assert not result["pooled_advantage"]
    assert all(r["decision"] == "constant" and r["holm"] == 1 for r in result["tests"].values())
    assert result["tests"]["LR1.zero"]["mean"] == 1
    assert result["tests"]["LR9.zero"]["mean"] == -3


def test_noise_levels_and_root_aggregation():
    y = np.array([[0., 0.], [4., 4.]])
    pred = {k: np.zeros(2) for k in a.FORECASTS}
    pred["episode"] = np.full(2, 2.)
    z = a.aggregate([a.losses(y, pred)], [np.ones(2, bool)])
    assert z["rmse.zero"]["root_of_average_mse"] == np.sqrt(8)
    assert z["rmse.zero"][a.PATTERN] == 2
    assert z["gain.zero"][a.PATTERN] == z["gain.zero"]["average_seed_loss"] == 4
    assert z["absolute_gain.zero"][a.PATTERN] == 2
    assert z["absolute_gain.zero"]["average_seed_loss"] == 0
