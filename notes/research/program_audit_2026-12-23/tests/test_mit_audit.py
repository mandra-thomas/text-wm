"""Synthetic controls only. No archive access."""
import copy
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import mit_audit as cli
import mit_inputs as inp
from mit_analysis import (analyze, anchors, balanced, discrepancies, forms, groups, movement,
                          outcome_composition, published_cells, reference_changes, world_metadata)
from mit_stats import (band, changes, cluster_se, distribution, group_reading, indices, near_ties,
                       partition, screen, slot, suppression, transitions)


def planted(p="ls", failure=True, n=24):
    c = next(c for c in inp.configurations() if c["platform"] == p)
    c.update(n=n, failure=failure, detected=True, ordinary_response_ci95=[1., 2.], gates={},
             historical_labels={m: dict(preservation="kept") for m in inp.METHODS})
    items = []
    for i in range(n):
        if p == "ls":
            items.append(dict(id=inp.uid(p, i), verb=i % 8, announce=i % 6))
        else:
            items.append([dict(id=f"sb_eval_{i}_{k}_{s[0]}", pair_id=f"sb_eval_{i}_{k}",
                               item_set=s, condition=k, k=int(k[1:]), action="act", history_len=5, world_seed=i,
                               h_evidence_distance=int(s == "success")+int(k[1:]),
                               deciding_names_H=bool((s == "success") ^ (i % 2 == 0))) for s, k in inp.CELLS[p]])
    raw = {m: np.random.default_rng(j).normal(size=(n, len(inp.CELLS[p]), 2, len(forms(p))))
           for j, m in enumerate(c["methods"] + ["neutral"])}
    for k in ("neutral", "removal"):
        raw[k][:, :, 1] = raw[k][:, :, 0]
    return c, raw, items


def test_signed_consistency_and_cancellation_under_reversal():
    x = np.array([-3., 1.])
    negative, positive = distribution(x, .1), distribution(-x, .1)
    assert negative["consistency"] == -.5
    assert positive["consistency"] == .5
    assert negative["cancellation_fraction"] == positive["cancellation_fraction"] == .5
    one_direction = distribution(np.array([-2., -1.]), .1)
    assert one_direction["consistency"] == -1.
    assert one_direction["cancellation_fraction"] == 0.


@pytest.mark.parametrize("value", [0., -.05, -.1, .1])
def test_directional_consistency_floor(value):
    summary = distribution(np.array([value]), .1)
    assert summary["consistency"] is None and summary["cancellation_fraction"] is None
    assert summary["unavailable_reason"] == "magnitude at or below margin"
    assert summary["mean"] == value and summary["absolute"] == abs(value)


def test_sign_flip_and_zero_uncertainty():
    c, raw, items = planted()
    d = inp.differences(raw["ordinary"])
    for t in (d, -d):
        for key in ("x", "y"):
            v = changes(d, t)[key]
            assert not v.any()
            assert distribution(v, .1)["unchanged"] == 1
            s = slot(v.mean(axis=1), "ls", "U", key, .1, items)
            assert all(b["reading"] == "unresolved" and b["low"] is None for b in s["bands"].values())
    assert partition(-d)["S"] == -partition(d)["S"]
    assert distribution(np.array([.1, -.1]), .1)["consistency"] is None
    assert distribution(np.array([.1, -.3]), .1)["negative_contribution"] == -.15
    assert near_ties(np.array([-.1, .1, .11]))["0.1"]["tie"] == 2/3


@pytest.mark.parametrize("z,expected", [
    ([[[2, -2], [2, -2]], [[2, -2], [2, -2]]], (2, 0, 0, 0, 0)),
    ([[[2, 2], [-2, -2]], [[2, 2], [-2, -2]]], (0, 2, 0, 0, 2)),
    ([[[2, 2], [2, 2]], [[-2, -2], [-2, -2]]], (0, 0, 2, 2, 0)),
    # Cell means 3 and -1. Item means 0 and 2. Overall 1, mean magnitude 3.
    ([[[4, 4], [-4, -4]], [[2, 2], [2, 2]]], (0, 2, 0, 1, 1)),
])
def test_partition_orders(z, expected):
    v = partition(np.array(z, dtype=float))
    assert tuple(v[k] for k in ("forms", "within_item", "across_items", "within_cell", "across_cells")) == expected


def test_balanced_outcome_and_gate():
    a = np.array([[-4, 2, 2, 4], [0, -2, 0, 2]], dtype=float)
    b = balanced(a, {"F": [0, 1], "S": [2, 3]})
    assert b["failure"] == -1 and b["success"] == 2 and b["separation"] == 3
    assert b["within_outcome"] == .5 and b["between_outcome"] == 1
    assert outcome_composition("ls", None, None, {"S": [2, 3]}) is None


def test_signed_zero_double_absolute_and_harmful_form():
    c, raw, items = planted()
    x = np.tile([1., -1.], 12)
    o = np.zeros_like(raw["ordinary"])
    o[:, :, 0, 0] = x[:, None]
    o[:, :, 0, 1] = -x[:, None]
    d = inp.differences(o)
    assert partition(d)["S"] == partition(-2*d)["S"] == 0
    assert np.all(changes(d, -2*d)["x"] == 1)
    assert np.all(changes(d, -2*d)["y"] == 1)
    o[:, :, 0] = [4, -4]
    a = o.copy()
    a[:, :, 0] = [1, -5]
    flags = set()
    result = movement(c, "fact", "S", [12, 14], o, a, x, x, items, flags, [], [])
    assert result["partition_change"]["M"] == result["partition_change"]["R"] == -1
    assert "adverse form or cell" in flags
    a[:, :, 0] = [-3, -4]
    assert np.all(changes(inp.differences(o), inp.differences(a))["x"] == -3.5)
    assert np.all(changes(inp.differences(o), inp.differences(a))["y"] == -.5)
    a[:, :, 0, 1] *= -1
    assert np.all(inp.differences(a) == [-3, -4])


def test_uniform_shrinkage_and_screen_stability():
    _, _, items = planted()
    trend = np.random.default_rng(17).normal(0, 1e-4, 24)
    for k in (.95, .8):
        assert suppression(1.05, 1.05*k, 4, 4*k, .1, True)["consistent_with_general_suppression"]
        intervals = [slot((4+trend)*(k-1), "ls", "U", x, .1, items) for x in ("x", "y")]
        intervals.append(slot((1.05+trend)*(k-.9), "ls", "response", "u", 0, items))
        check = screen(intervals, True, "kept")
        assert check["robust"] == (k == .95)
        assert check["possible_broad_suppression"] == (k == .8)
        assert screen(intervals, False, "kept")["retention"] == "undetermined"
        assert not screen(intervals, True, "overshoots the exact slope")["primary"]
        intervals[0]["bands"]["verb"] = band(-.2, None, .1)
        assert not screen(intervals, True, "kept")["robust"]
        assert screen(intervals, True, "kept")["fragile"] == (k == .95)
    assert suppression(1, 1, 0, 0, .1, True)["uninformative"]
    assert suppression(1, 1, 4, 3, .1, False)["uninformative"]
    assert suppression(1, 1, 4, 4-1e-11, .1, True)["consistent_with_general_suppression"]
    assert not suppression(1, 1, 4, 3, .1, True)["consistent_with_general_suppression"]


def test_transition_truth_ties_and_turnover():
    x, y = np.array([1., -1., .25, 0.]), np.array([-1., 1., .01, 0.])
    t = transitions(x, y, True, "s")
    assert [t["counts"][k] for k in ("corruption", "correction", "stable_correct", "stable_wrong")] == [1]*4
    assert t["counts"]["gross"] == 2 and t["counts"]["net_error"] == 0
    assert t["bands"]["0.01"]["row_fraction"] == .5 and t["bands"]["0.01"]["switch_fraction"] == 0
    z = np.zeros(1)
    assert transitions(z, z, False, "s")["start_accuracy"] == 1
    assert transitions(z, z, False, "f")["start_accuracy"] == 0
    assert transitions(z, z, True, "f")["start_accuracy"] == 1
    assert transitions(z, z, True, "O")["bands"]["0.25"]["switch_fraction"] is None
    assert transitions(z, z+1, True, "O")["counts"]["strict_switch"] == 0
    assert transitions(z, z+1, True, "O")["counts"]["correction"] == 1
    assert transitions(z, z+1, False, "O")["counts"]["corruption"] == 1


def exact_house():
    p = inp.targets("ls")
    assert p[0] == pytest.approx([.1, .9])
    assert p[4] == pytest.approx([.03/.93, .27/.37])
    assert (p[8:12] == 0).all() and (p[12:] == 1).all()
    l = np.array([[-40., -40.]]*16)
    l[:8] = np.log(p[:8]/(1-p[:8]))
    l[12:] = 40.
    return np.tile(np.stack((l, -l), axis=-1)[None], (24, 1, 1, 1))


def test_exact_response_common_shift_and_endpoint_bias():
    o = exact_house()
    assert np.allclose(inp.response("ls", o), 1)
    assert np.allclose(inp.differences(o)[:, 0], -2*math.log(9))
    assert np.allclose(inp.differences(o)[:, 2], 2*math.log(9))
    flags = set()
    refs = reference_changes("ls", o, o, range(8), flags)
    assert not flags
    assert max(row["ordinary"]["absolute"] for row in refs["finite_errors"]) < 1e-12
    costs = discrepancies("ls", o, o, dict(all=list(range(16))), flags)
    assert max(v["ordinary"] for v in costs) < 1e-25
    offset = o + np.array([8., -8.])
    assert np.allclose(inp.differences(offset), inp.differences(o))
    discrepancies("ls", o, offset, dict(all=list(range(16))), flags)
    assert "higher squared discrepancy" in flags
    wrong = o.copy()
    wrong[:, :, 0] += np.array([8., -8.])
    assert np.allclose(inp.response("ls", wrong), 1)
    reference_changes("ls", o, wrong, range(8), flags)
    assert {"higher absolute endpoint error", "wrong or zero endpoint sign"} <= flags
    baseline = o.copy()
    baseline[:, :4] = 0
    baseline[:, 4:8] = [math.log(.3), -math.log(.3)]
    a = anchors("ls", dict(ordinary=o, neutral=baseline, removal=baseline), False)
    assert max(r["absolute"] for r in a["ordinary_minus_reference"]) < 1e-12
    assert set(r["reference"] for r in a["ordinary_minus_reference"]) == {"ordinary_neutral", "removal"}
    assert len(a["neutral"]) == 3


def test_structural_controls():
    o = exact_house()
    a = o.copy()
    o[:, [9, 11, 13, 15], 0] = [100, -100]
    support = groups("ls", "fact", True)
    assert support == {"F": [8, 10], "S": [12, 14]}
    for take in support.values():
        assert np.all(changes(inp.differences(o[:, take]), inp.differences(a[:, take]))["x"] == 0)
    assert np.allclose(inp.response("ls", a), 1)
    assert np.allclose(inp.response("ls", np.zeros_like(a)), 0)
    assert groups("sb", "fact", True) == {"F": [0, 1, 2], "S": [3, 4, 5]}
    sc = {f"removal|goal|{l}|{h}|A|{q}": {"lp_yes": .7, "lp_no": .2}
          for h, l in inp.CELLS["ls"] for q in ("s", "f")}
    v = np.array([inp.raw_scores(sc, "ls", "removal", 0)])
    assert np.array_equal(v[:, :, 0], v[:, :, 1])
    costs = discrepancies("ls", o[:1], v, dict(endpoint=[0]), set())
    assert costs[0]["treated"] != costs[1]["treated"]
    assert costs[2]["treated"] == pytest.approx((costs[0]["treated"]+costs[1]["treated"])/2)
    world = {f"sb_eval_0_{k}_{s[0]}|fact|{line}|O|-": {"L": y} for s, k in inp.CELLS["sb"]
             for line, y in (("aligned", 1), ("swapped", -2))}
    assert np.all(inp.differences(np.array([inp.raw_scores(world, "sb", "fact", 0)])) == 3)


def test_inference_layout_and_hand_cluster():
    for p, b, first in (("ls", 4, 0), ("ls", 8, 0), ("sb", 1, 1)):
        ix = indices(p, 24, b)
        assert ix is indices(p, 24, b)
        rng = np.random.default_rng([20261223, 17, first, 24, b])
        assert np.array_equal(ix[:, ::b], rng.integers(0, 24, (10000, 24//b)))
        if b > 1:
            assert ((np.diff(ix.reshape(10000, -1, b), axis=-1) % 24) == 1).all()
            assert (np.diff(ix, axis=1) == -23).any()
        idx = ix[:10]
        worlds = np.tile(np.arange(24)[:, None], (1, 6))
        assert np.all(worlds[idx] == idx[..., None])
    # Means 0 and 2 in two equally sized clusters. Cluster residual sums are -2 and 2.
    assert cluster_se(np.array([0., 0., 2., 2.]), [0, 0, 1, 1]) == (1, 2)
    assert cluster_se(np.arange(3.), [0, 0, 0]) == (None, 1)
    _, _, items = planted()
    u = slot(np.arange(24.), "ls", "U", "x", .1, items)
    assert set(u["bands"]) == {"primary", "student4", "block8", "student8", "verb", "announce"}
    assert u["bands"]["student8"]["df"] == 2
    assert u["leave_out"]["minimum"] == 9.5 and u["leave_out"]["maximum"] == 13.5
    assert "announce" not in slot(np.arange(24.), "ls", "S", "x", .1, items)["bands"]
    assert slot(np.arange(24.), "sb", "S", "x", .25, items)["leave_out"]["maximum"] == 12.
    assert band(0, .1, band(0, .1, 1)["high"])["reading"] == "unresolved"
    assert band(.04, .001, .1)["direction_only"] == "positive"
    assert group_reading(["decrease", "increase"]) == "material increase"
    assert group_reading(["decrease", "unresolved"]) == "unresolved"


def test_frozen_family():
    rows = []
    for c in inp.configurations():
        p = c["platform"]
        for m in c["methods"][2:]:
            for g in groups(p, m, c["failure"]):
                for s in (("x", "y") if p == "ls" else ("x",)):
                    rows.append(dict(platform=p, model=c["model"], method=m, group=g, measure=s))
            rows.append(dict(platform=p, model=c["model"], method=m, group="response", measure="u"))
    cli.family_check(rows)
    with pytest.raises(ValueError):
        cli.family_check(rows[:-1])


@pytest.mark.parametrize("data", [b'{"s":1,"s":2}', b'{"t":{"k":0,"k":1}}', b'NaN', b'Infinity',
                                  b'-Infinity', b'1e999'])
def test_bad_json(data):
    with pytest.raises(ValueError):
        inp.decode(data)


def test_historical_exceptions(monkeypatch):
    for bad in ("Infinity", "-Infinity", "1e999"):
        with pytest.raises(ValueError):
            inp.decode(bad, historical=True)
    hist = inp.decode('{"ci95":[NaN,2]}', historical=True)
    assert inp.missing_paths(hist) == ["ci95/0"] and hist["ci95"][0] is None
    with pytest.raises(ValueError):
        inp.missing_paths(inp.decode('{"e":{"estimate":NaN}}', historical=True))
    with pytest.raises(ValueError):
        inp.historical_metrics(b'{"ci95":[NaN,2]}')
    d = {"models": {"model": {"ls": {
        k: {str(i): {"ci90": [math.nan, math.nan]} for i in range(n)}
        for k, n in [("estimates", 142), ("registration_secondary", 16), ("methods", 10)]}}}}
    data = json.dumps(d).encode()
    monkeypatch.setattr(inp, "METRICS_HASH", inp.digest(data))
    with pytest.raises(ValueError, match="locations"):
        inp.historical_metrics(data)


def test_failed_release_and_house_gate():
    c = next(c for c in inp.configurations() if c["n"] == 0)
    state = "not released (practice gate)"
    gate = dict(model=c["model"], pass_s1=False, pass_s2=True, synthetic=False, items_sha256={"eval": inp.ITEM_HASH["sb"]})
    gate["pass"] = True
    flags = inp.gate_check(c, gate, dict(state=state), state, dict(gate=gate, gate_present=True))
    assert flags["pass_s1"] is False and c["methods"] == []
    with pytest.raises(ValueError):
        inp.gate_check(dict(c, n=24), gate, dict(state="done"), "done")
    c, raw, items = planted(failure=False)
    a = analyze(c, raw, items)
    assert not any(x["group"] == "F" for x in a["intervals"])
    assert not any(x["history_or_outcome"] == "Hf" for x in a["cells"])
    assert all(x["composition"] is None for x in a["diagnostics"].values())
    assert not any(x["group"] == "F" for v in a["diagnostics"].values() for x in v["switches"])
    assert {x["method"] for x in a["cells"] if x["side"] is None} == {"neutral", "removal"}
    assert not any("Hf" in x["cell"] for x in a["references"]["ordinary_minus_reference"])
    assert cli.plot(a).startswith(b"\x89PNG")
    assert inp.decode(cli.encode(a))["model"] == c["model"]


def test_world_pair_and_metadata_rejections():
    c, raw, items = planted("sb")
    rows = inp.world_items(items[0], 0)
    assert len(rows) == 6
    with pytest.raises(ValueError):
        inp.world_items(rows[:-1], 0)
    with pytest.raises(ValueError):
        inp.world_items(items[1], 0)
    malformed = copy.deepcopy(rows)
    malformed[0]["pair_id"] = "wrong"
    with pytest.raises(ValueError):
        inp.world_items(malformed, 0)
    v = analyze(c, raw, items)
    assert len(v["metadata"]) == 72 and len(v["intervals"]) == 15
    assert all(x["worlds"] == 12 for x in v["diagnostics"]["fact"]["recency"])
    assert cli.plot(v).startswith(b"\x89PNG")
    assert not any("history_text" in t for t in world_metadata(items))


def test_checkpoint_integrity(tmp_path):
    path = tmp_path / "run.json.gz"
    c = dict(platform="ls", model="demo")
    assert cli.checkpoint(path, "a", c, lambda: c) == c
    assert cli.checkpoint(path, "a", c, None) == c
    with pytest.raises(ValueError):
        cli.checkpoint(path, "b", c, None)
    with pytest.raises(ValueError):
        cli.save(path, b"changed")
    data = json.loads(gzip.decompress(path.read_bytes()))
    data["result"]["changed"] = True
    path.write_bytes(gzip.compress(cli.encode(data)))
    with pytest.raises(ValueError):
        cli.checkpoint(path, "a", c, None)
    with pytest.raises(ValueError):
        cli.encode(dict(bad=math.nan))


@pytest.fixture(scope="module")
def render():
    # Only the pinned model-free renderer. Strip any in-process package imports, restore after use.
    saved = {k: v for k, v in sys.modules.items() if k == "wf" or k.startswith("wf.")}
    for k in saved:
        sys.modules.pop(k)
    try:
        yield inp.renderer()
    finally:
        for k in list(sys.modules):
            if k == "wf" or k.startswith("wf."):
                sys.modules.pop(k)
        sys.modules.update(saved)


@pytest.mark.parametrize("p", ["ls", "sb"])
def test_complete_records_and_corruptions(p, render):
    c, _, items = planted(p, n=1)
    item = items[0]
    if p == "ls":
        item["item_hash"] = "item_hash"
        vals = {u.key: dict(lp_yes=-.5, lp_no=-.5) for u in render.ls_units() if u.method in c["methods"]}
        gens = [render.gen_key(u) for u in render.ls_gen_units() if u.method in c["methods"]]
        extra = dict(item_hash=item["item_hash"])
        assert len(vals) == 32 + 32 + 64*(len(c["methods"])-1)
    else:
        item = sorted(item, key=lambda t: t["id"])
        vals = {f"{t['id']}|{u.key}": dict(L=0., lp_first=-.5, lp_second=-.5)
                for t in item for u in render.sb_units() if u.method in c["methods"]}
        gens = [f"{t['id']}|{render.sb_gen_key(u)}" for t in item
                for u in render.sb_gen_units() if u.method in c["methods"]]
        extra = dict(world_seed=0, item_ids=[t["id"] for t in item])
        assert len(vals) == 6*(8+2*(len(c["methods"])-2))
    row = dict(item=inp.uid(p, 0), methods=c["methods"], unit_hash="unit", scores=vals,
               gens={k: dict(text="do not publish", n_tok=3, closed=False, sanitized=True, replaced=True)
                     for k in gens}, timing=dict(n_scores=len(vals), n_gen=len(gens)), **extra)
    raw = inp.unpack(cli.encode(row), c, [item], ["unit"], render)
    assert all(np.all(x == 0.) for x in raw.values())
    assert b"do not publish" not in cli.encode(c)
    assert sum(v["substituted"] for v in c["generations"].values()) == len(gens)
    assert sum(v["truncated"] for v in c["generations"].values()) == len(gens)
    for key in ("scores", "gens"):
        bad = copy.deepcopy(row)
        bad[key].pop(next(iter(bad[key])))
        with pytest.raises(ValueError, match="key set"):
            inp.check_keys(bad, p, c["methods"], item, "unit", 0, render)
    bad = copy.deepcopy(row)
    bad["gens"]["unexpected_method"] = {}
    with pytest.raises(ValueError, match="key set"):
        inp.check_keys(bad, p, c["methods"], item, "unit", 0, render)
    with pytest.raises(ValueError, match="metadata"):
        inp.check_keys(row, p, c["methods"], item, "changed", 0, render)
    bad = copy.deepcopy(row)
    bad["scores"][next(iter(vals))]["lp_yes" if p == "ls" else "L"] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        inp.check_keys(bad, p, c["methods"], item, "unit", 0, render)
    if p == "sb":
        with pytest.raises(ValueError, match="world join"):
            inp.check_keys(dict(row, world_seed=1), p, c["methods"], item, "unit", 0, render)
    # Constant zero logits give probability 1/2, analytic log-loss log(2).
    old = dict(estimates={})
    if p == "ls":
        keys = ("U", "F", "S", "Fpm2", "Spm2", "Ft", "St", "beta")
        old["cell_means"] = {m: {f"cell|{l}|{h}": 0. for h, l in inp.CELLS[p]} for m in c["methods"]}
        probabilities = [.1, .5, .9, .5, .03/.93, .15/.65, .27/.37, .15/.65]
        # Complementing the task side permutes the levels.
        br = (sum((v-.5)**2 for v in probabilities) + 8*.25)/16
    else:
        keys = ("Gf", "Gs", "D")
        old["neutral_D"] = {"estimate": 0.}
        old["by_distance"] = {m: {f"G{s[0]}|{k}": 0. for s, k in inp.CELLS[p]} for m in c["methods"]}
        br = .25
    for m in c["methods"]:
        old["estimates"][m] = {k: dict(estimate=0.) for k in keys}
        old["estimates"][m]["brier"] = dict(estimate=br)
        if p == "ls":
            old["estimates"][m]["logloss"] = dict(estimate=math.log(2))
    errors = inp.reproduce(p, raw, old)
    assert max(v["absolute_error"] for v in errors.values()) < 1e-12
    old["estimates"]["ordinary"]["brier"]["estimate"] += 2e-9
    with pytest.raises(ValueError, match="reproduction mismatch"):
        inp.reproduce(p, raw, old)


def test_run_check_metadata_and_gates():
    c, _, _ = planted()
    fields = dict(platform="ls", model=c["model"], stage="eval", methods=c["methods"],
                  commit="1f3ab91", revision="abc")
    meta = dict(**fields, n=24, study="MIT", items_sha256=inp.ITEM_HASH["ls"], spec=dict(revision="abc"))
    done = dict(**fields, n_units=24, scores_sha256="hash", units=[inp.uid("ls", i) for i in range(24)])
    gen = dict(model=c["model"], commit="1f3ab91", pass_methods=["own_state"],
               methods={m: {"pass": m == "own_state"} for m in inp.GENERATED})
    old = dict(n_items=24, generation_gate=gen, methods_scored=c["methods"])
    def check(**kw):
        args = dict(c=c, old=old, gate={}, gen=gen, meta=meta, done=done, token=dict(ok=True), score_hash="hash")
        return inp.run_check(**{**args, **kw})
    assert check() == fields
    for kwargs in (dict(meta=dict(meta, stage="smoke")), dict(done=dict(done, methods=c["methods"][::-1])),
                   dict(token={}), dict(token=dict(ok=False)), dict(gen=dict(gen, pass_methods=[])),
                   dict(score_hash="different"), dict(meta=dict(meta, items_sha256="bad")),
                   dict(done=dict(done, revision="other"))):
        with pytest.raises((ValueError, KeyError)):
            check(**kwargs)


def test_manifest_content_checks(tmp_path, monkeypatch):
    payload = tmp_path / "payload"
    payload.mkdir()
    manifest = tmp_path / "lock"
    entries = {}
    for name in inp.paths():
        target = payload / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"{}")
        entries[name] = inp.digest(b"{}")
    lines = [f"{sha}  ./runs/{name}\n" for name, sha in sorted(entries.items())]
    manifest.write_text("".join(lines))
    monkeypatch.setattr(inp, "MANIFEST", "../lock")
    monkeypatch.setattr(inp, "MANIFEST_HASH", inp.digest(manifest.read_bytes()))
    monkeypatch.setattr(inp, "ITEM_HASH", {p: inp.digest(b"{}") for p in inp.ITEMS})
    monkeypatch.setattr(inp, "SELECTED_HASH", inp.digest("".join(lines).replace("./runs/", "").encode()))
    assert len(inp.verified_bytes(payload)[0]) == 75
    (payload / inp.METRICS).write_bytes(b'{"changed":true}')
    with pytest.raises(ValueError, match="input hash"):
        inp.verified_bytes(payload)
    manifest.write_text("".join(lines+lines[:1]))
    monkeypatch.setattr(inp, "MANIFEST_HASH", inp.digest(manifest.read_bytes()))
    with pytest.raises(ValueError, match="manifest entry"):
        inp.verified_bytes(payload)



def test_zero_variance_resamples_and_cluster_means():
    _, _, items = planted()
    x = np.tile([.42, 0., 0., 0.], 6)
    s = slot(x, "ls", "S", "x", .1, items)
    for key in ("primary", "block8", "student4", "student8"):
        assert s["bands"][key]["se"] == 0
        assert s["bands"][key]["reading"] == "unresolved"
    assert cluster_se(np.tile([0., 0., 1.], 8), np.repeat(np.arange(8), 3)) == (0., 8)


def test_blocked_failure_invariance():
    c, raw, items = planted(failure=False)
    a = raw["fact"]
    a[:, [1, 3, 5, 7, 9, 11, 13, 15], 1] = a[:, [1, 3, 5, 7, 9, 11, 13, 15], 0]
    before = cli.encode(analyze(c, raw, items))
    for x in raw.values():
        x[:, 8:12, 1] += 100
    assert cli.encode(analyze(c, raw, items)) == before
