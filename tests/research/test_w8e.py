"""W8e: route-isolating predictors, the runner's CPU gates, and the analysis readings with planted effects
(notes/research/W8e_design.md). CPU only, no model."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from wf.research.w8 import planner as PL
from wf.research.w8c import core as C
from wf.research.w8c.sym import EPISODE_BASE
from wf.research.w8e import analysis as AN
from wf.research.w8e import core as E
from wf.research.w8e import run as RN

HEAD = "e" * 40


# ---------------------------------------------------------------------------------------------- predictors


class Const:
    """A fake cached predictor: every take predicted at p; records each batch it is asked for."""

    def __init__(self, p, role):
        self.p, self.role, self.calls = p, role, []

    def get(self, keys):
        self.calls.append(list(keys))
        return [np.array([self.p, 1 - self.p]) if k[2][0] == "take" else np.array([0.25] * 4) for k in keys]


def _settled_and_open_keys():
    p = C.params(C.W8_CONFIG, "LR9")
    for spec in PL.make_specs(p, 77, 200):
        h = C.freeze_hist(spec.prefix)
        g = spec.task
        keys = [(g, h, ("take", g, b)) for b in range(1, 7)]
        sel = [E.settled_goal_take(k) for k in keys]
        if any(sel) and not all(sel):
            return keys, sel
    raise AssertionError("no mixed history found")


def test_settled_set_is_exact_zero():
    keys, sel = _settled_and_open_keys()
    for k, s in zip(keys, sel):
        assert s == (float(C.obs_dist("LR9", k[0], k[1], k[2])[0]) <= 1e-12)
    g, h, _ = keys[0]
    assert not E.settled_goal_take((g, h, ("look", 1)))
    assert not E.settled_goal_take((g, h, ("take", 1 - g, 1)))      # the other object is never in the set


def test_removed_routes_settled_to_the_neutral_line_in_one_batch():
    keys, sel = _settled_and_open_keys()
    w, n = Const(0.9, "aligned"), Const(0.3, "neutral")
    got = E.Removed(w, n).dists(keys)
    assert [float(d[0]) for d in got] == [0.3 if s else 0.9 for s in sel]
    assert len(w.calls) == 1 and len(n.calls) == 1
    assert set(n.calls[0]) == {k for k, s in zip(keys, sel) if s}


def test_iso_is_exact_except_settled():
    keys, sel = _settled_and_open_keys()
    m = Const(0.6, "aligned")
    got = E.Iso(m).dists(keys)
    for k, s, d in zip(keys, sel, got):
        want = 0.6 if s else float(C.obs_dist("LR9", k[0], k[1], k[2])[0])
        assert float(d[0]) == pytest.approx(want)
    assert len(m.calls) == 1 and set(m.calls[0]) == {k for k, s in zip(keys, sel) if s}


def test_routing_check_reproduces_the_oracle():
    assert E.routing_check(n=20)["ok"]


def test_iso_with_optimistic_settled_predictions_costs_the_planner():
    """A planted settled optimism (every settled goal take predicted at 0.6) must cost the isolated planner."""
    p = C.params(C.W8_CONFIG, "LR9")
    specs = PL.make_specs(p, 4031, 60)
    ora = C.run(specs, p, C.Cached(C.Exact("LR9")), "thr", diagnostics=False)

    class Opt:
        role = "aligned"

        def get(self, keys):
            return [np.array([0.6, 0.4]) for _ in keys]
    iso = C.run(specs, p, C.Cached(E.Iso(Opt())), "thr", diagnostics=False)
    assert np.mean([r["xsuccess"] for r in ora]) > np.mean([r["xsuccess"] for r in iso])
    assert np.mean([r["n_strict_settled_take"] for r in iso]) > 0.2


def test_episodes_are_w8c_and_w8d_sets():
    assert EPISODE_BASE[("b2", "w8")] == 4027
    assert RN.run_order()[:3] == [("P", 3), ("P", 4), ("P", 5)] and RN.run_order()[6] == ("PR", 3) and len(RN.run_order()) == 12


# ---------------------------------------------------------------------------------------------- runner gates


def test_upstream_needs_w8d_gate_at_its_commit(tmp_path):
    f = tmp_path / "tg.json"
    f.write_text(json.dumps({"pass": True, "commit": RN.W8D_COMMIT}))
    assert RN.upstream("7B", str(f))["ok"] and RN.upstream("1B", None)["ok"]
    f.write_text(json.dumps({"pass": True, "commit": "0" * 40}))
    assert not RN.upstream("7B", str(f))["ok"]
    assert not RN.upstream("7B", str(tmp_path / "missing.json"))["ok"]


def test_adapter_and_exposure_checks(tmp_path):
    runs = tmp_path / "runs"
    lines = []
    for arm, s in RN.run_order():
        d = runs / arm / f"seed{s}" / "adapter_final_bf16"
        d.mkdir(parents=True)
        (d / "adapter_model.safetensors").write_bytes(f"{arm}{s}".encode())
        (d.parent / "scores_final.jsonl").write_text("{}\n")
        lines.append(f"{hashlib.sha256(f'{arm}{s}'.encode()).hexdigest()} {arm}/seed{s}\n")
    (tmp_path / "sha.txt").write_text("".join(lines))
    assert RN.adapters(runs, tmp_path / "sha.txt", "1B")["ok"] and RN.adapters(runs, tmp_path / "sha.txt", "7B")["ok"]
    (runs / "PR" / "seed5" / "adapter_final_bf16" / "adapter_model.safetensors").write_bytes(b"x")
    r = RN.adapters(runs, tmp_path / "sha.txt", "7B")
    assert r["wrong"] == ["PR/seed5"] and not r["ok"]             # in the manifest but different: fails either size
    # W8d's manifest lists only usable runs: one run absent still passes at 7B (5 seeds), not at 1B (implementation I1)
    (runs / "PR" / "seed5" / "adapter_final_bf16" / "adapter_model.safetensors").write_bytes(b"PR5")
    (tmp_path / "sha7.txt").write_text("".join(l for l in lines if not l.endswith("PR/seed8\n")))
    r = RN.adapters(runs, tmp_path / "sha7.txt", "7B")
    assert r["ok"] and r["absent_from_manifest"] == ["PR/seed8"] and r["seeds_both_arms"] == [3, 4, 5, 6, 7]
    assert not RN.adapters(runs, tmp_path / "sha7.txt", "1B")["ok"]
    (tmp_path / "sha6.txt").write_text("".join(l for l in lines if not l.endswith(("PR/seed8\n", "P/seed7\n"))))
    assert not RN.adapters(runs, tmp_path / "sha6.txt", "7B")["ok"]           # only 4 seeds with both arms
    (tmp_path / "sha3.txt").write_text("".join(l for l in lines if not l.endswith("PR/seed3\n")))
    assert not RN.adapters(runs, tmp_path / "sha3.txt", "7B")["ok"]           # the smoke pair is required
    refs = tmp_path / "refs"
    refs.mkdir()
    ex = {f"{s}|thr|w8": {"availability": 0.8, "consequence": 0.25} for s in range(3, 15)}
    (refs / "refs_b2.json").write_text(json.dumps({"commit": RN.W8D_COMMIT, "exposure": ex}))
    assert RN.exposure(refs)["ok"]
    (refs / "refs_b2.json").write_text(json.dumps({"commit": "c" * 40, "exposure": ex}))
    assert not RN.exposure(refs)["ok"]                                     # W8d's references only (I7)
    ex["5|thr|w8"]["consequence"] = 0.05
    (refs / "refs_b2.json").write_text(json.dumps({"commit": RN.W8D_COMMIT, "exposure": ex}))
    assert not RN.exposure(refs)["ok"]


# ---------------------------------------------------------------------------------------------- planted analysis


def _recs(n, x, seed, settled=0, kind="retry", succ_shift=0):
    return [{"spec": f"w8-{seed}-{i}", "xsuccess": x, "success": int((i + succ_shift) % 2 == 0),
             "actions": [["take", 0, 1]], "n_strict_settled_take": settled,
             "settled_take_kinds": [kind] * settled} for i in range(n)]


def _gz(p: Path, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _scenario(tmp, h1, h7, n=40, gap7=0.0, bad7=frozenset(), seeds=AN.SEEDS, dep1=0.5, dep7=0.3):
    """h1, h7: dicts (arm, seed) -> isolated harm in points. The isolated run without the line sits at 0.40 (minus gap
    at 7B), with the line that minus the harm; the deployed runs carry dep points of settled-route harm."""
    root, refs = tmp / "w8e", tmp / "refs"
    for s in AN.SEEDS:
        _gz(refs / "b2" / f"seed{s}" / "oracle_thr_w8.jsonl.gz", _recs(n, 0.45, s))
    for size, H in (("1B", h1), ("7B", h7)):
        for (arm, s), h in H.items():
            if s not in seeds:
                continue
            d = root / f"lm{size}" / arm / f"seed{s}"
            g = gap7 if size == "7B" else 0.0
            dep = (dep1 if size == "1B" else dep7) if arm == "P" else 0.0
            _gz(d / "iso_without.jsonl.gz", _recs(n, 0.40 - g / 100, s))
            _gz(d / "iso_with.jsonl.gz", _recs(n, 0.40 - g / 100 - h / 100, s, settled=1))
            _gz(d / "with.jsonl.gz", _recs(n, 0.38, s))
            _gz(d / "without.jsonl.gz", _recs(n, 0.43, s))
            _gz(d / "removed.jsonl.gz", _recs(n, 0.38 + dep / 100, s))
            (d / "DONE").write_text(json.dumps({"commit": HEAD, "n": n}))
    runs = {f"{a}/seed{s}": {"competent": ("7B", a, s) not in bad7} for a in AN.ARMS for s in AN.SEEDS}
    (tmp / "tg.json").write_text(json.dumps({"pass": True, "runs": runs}))
    return AN.analyse(root, refs, tmp / "tg.json", HEAD)


def _h(p, pr):
    return {**{("P", s): v for s, v in zip(AN.SEEDS, p)}, **{("PR", s): v for s, v in zip(AN.SEEDS, pr)}}


def test_planted_reduction(tmp_path):
    M = _scenario(tmp_path, _h([10, 12, 9, 11, 10.5, 9.5], [0.3, -0.2, 0.1, -0.1, 0.2, -0.3]),
                  _h([3, 3.5, 3.2, 2.9, 3.6, 3.1], [0.1, -0.1, 0.2, 0.0, -0.2, 0.1]))
    t = M["primary"]
    assert t["n"] == 6 and t["estimate"] == pytest.approx(np.mean([7, 8.5, 5.8, 8.1, 6.9, 6.4]))
    assert t["reading"] == "difference (positive); the sizes' settled predictions without the line do not differ in cost"
    S = M["secondary"]
    dep = S["Deployed settled-route harm (removed minus with), P, 1B minus 7B"]
    assert dep["estimate"] == pytest.approx(0.2) and dep["reading"] == "no difference"     # zero spread: no p-value
    assert S["Isolated harm, P minus PR, 1B"]["n"] == 5                       # 1B PR seed 8 excluded
    assert S["Isolated avoidable retry takes per episode with the line, P, 1B minus 7B"]["estimate"] == pytest.approx(0)
    rep = AN.report(dict(M, written={}))
    assert "T1. settled-prediction cost in an otherwise exact planner (counterfactual)" in rep
    assert "Headline (both halves must be quoted together)" in rep and "never scale" in rep
    assert M["secondary"]["deployed_bound"]["1B"]["below_1"]


def test_pr_control_changes_the_wording(tmp_path):
    """Methodological review M5: when the replayed-action control also pays at 1B, T1 is worded as P's whole line
    response."""
    M = _scenario(tmp_path, _h([10, 12, 9, 11, 10.5, 9.5], [6, 7, 5.5, 6.5, 7.2, 6.1]),
                  _h([3, 3.5, 3.2, 2.9, 3.6, 3.1], [0.1, -0.1, 0.2, 0.0, -0.2, 0.1]))
    assert M["primary"]["reading"].endswith("so this is the cost of P's whole line response on settled takes")


def test_attribution_sums_to_the_isolated_harm():
    """Methodological review M2: contributions by the first settled take sum to the isolated harm (real episodes)."""
    p = C.params(C.W8_CONFIG, "LR9")
    specs = PL.make_specs(p, EPISODE_BASE[("b2", "w8")] + 3, 80)

    class Opt:
        role = "aligned"

        def get(self, keys):
            return [np.array([0.45, 0.55]) for _ in keys]
    R = {"iso_with": C.run(specs, p, C.Cached(E.Iso(Opt())), "thr", diagnostics=False),
         "iso_without": C.run(specs, p, C.Cached(C.Exact("LR9")), "thr", diagnostics=False)}
    a = AN.attribute(R, 3)
    harm = 100 * np.mean([y["xsuccess"] - x["xsuccess"] for x, y in zip(R["iso_with"], R["iso_without"])])
    for dim in ("step", "rule", "kind", "origin"):
        assert sum(a[dim].values()) == pytest.approx(harm)
    assert harm > 0 and a["rule"].get("forced", 0) + a["rule"].get("threshold", 0) == pytest.approx(harm, abs=1e-9) \
        or "no settled take" in a["rule"]


def test_settled_readouts():
    rows = [{"role": "aligned", "g": 0, "hist": [], "a": ["take", 0, 1], "p": 0.5, "kind": "retry", "on_path": True},
            {"role": "neutral", "g": 0, "hist": [], "a": ["take", 0, 1], "p": 0.1, "kind": "retry", "on_path": True},
            {"role": "aligned", "g": 0, "hist": [[["take", 0, 2], False]], "a": ["take", 0, 2], "p": 0.2,
             "kind": "locked", "on_path": False}]
    r = AN.settled_readouts(rows)
    assert r["retry"]["line_effect_logodds"] == pytest.approx(np.log(1) - np.log(0.1 / 0.9))
    assert r["all"]["off_path_aligned"] == pytest.approx(0.5) and r["all"]["n_both"] == 1


def test_no_difference_and_not_interpretable(tmp_path):
    M = _scenario(tmp_path / "a", _h([5, 5.2, 4.9, 5.1, 5.0, 4.8], [0] * 6), _h([5.1, 5.0, 5.0, 4.9, 5.2, 4.9], [0] * 6))
    assert M["primary"]["reading"].endswith("no difference; the sizes' settled predictions without the line do not differ in cost")
    M = _scenario(tmp_path / "b", _h([0.2, -0.3, 0.1, 0.0, -0.1, 0.2], [0] * 6), _h([0.1, 0, 0, 0, 0.1, 0], [0] * 6))
    assert "not interpretable (no isolated settled-route harm shown at 1B" in M["primary"]["reading"]


def test_gap_and_regret_qualifiers(tmp_path):
    # 7B's settled predictions without the line cost 6 points more; harm with the line identical in cost terms
    M = _scenario(tmp_path, _h([10, 12, 9, 11, 10.5, 9.5], [0] * 6), _h([4.2, 5.9, 3.1, 5.3, 4.4, 3.6], [0] * 6), gap7=6.0)
    r = M["primary"]["reading"]
    assert r.startswith("difference (positive)") and "not shown lower at 7B" in r
    assert r.endswith("not shown to match in cost")


def test_not_computed_and_exclusions(tmp_path):
    M = _scenario(tmp_path / "a", _h([10] * 6, [0] * 6), _h([3] * 6, [0] * 6), seeds=[3, 4, 5])
    assert M["primary"]["reading"] == "not computed" and any("not run" in p for p in M["problems"])
    M = _scenario(tmp_path / "b", _h([10, 12, 9, 11, 10.5, 9.5], [0] * 6), _h([3, 3.5, 3.2, 2.9, 3.6, 3.1], [0] * 6),
                  bad7={("7B", "P", 6)})
    assert M["primary"]["seeds"] == [3, 4, 5, 7, 8]


def test_episode_mismatch_drops_the_model(tmp_path):
    M = _scenario(tmp_path, _h([10, 12, 9, 11, 10.5, 9.5], [0] * 6), _h([3, 3.5, 3.2, 2.9, 3.6, 3.1], [0] * 6))
    d = tmp_path / "w8e" / "lm7B" / "P" / "seed4"
    _gz(d / "removed.jsonl.gz", _recs(40, 0.38, 99))
    M = AN.analyse(tmp_path / "w8e", tmp_path / "refs", tmp_path / "tg.json", HEAD)
    assert 4 not in M["primary"]["seeds"] and any("episodes differ" in p for p in M["problems"])


def test_settled_rows_from_a_cache():
    from wf.research.w8e.run import settled_rows
    p = C.params(C.W8_CONFIG, "LR9")
    specs = PL.make_specs(p, EPISODE_BASE[("b2", "w8")] + 5, 40)
    A = C.Cached(C.Exact("LR9"))
    C.run(specs, p, A, "thr", diagnostics=False)
    on = set(A.cache)
    C.run(specs, p, C.Cached(E.Iso(A)), "thr", diagnostics=False)
    rows = settled_rows(A, "aligned", on)
    assert rows and all(r["p"] == 0.0 and r["role"] == "aligned" for r in rows)
    assert {r["kind"] for r in rows} <= {"retry", "locked", "elsewhere", "other"}
    json.dumps(rows)                                                  # serialisable


def test_deployed_cap_and_beats_live():
    """Confirming review N3, N4."""
    p = C.params(C.W8_CONFIG, "LR9")
    specs = PL.make_specs(p, EPISODE_BASE[("b2", "w8")] + 4, 60)

    class Opt:
        role = "aligned"

        def get(self, keys):
            return [np.array([0.6, 0.4]) for _ in keys]
    wasted = C.run(specs, p, C.Cached(E.Iso(Opt())), "thr", diagnostics=False)
    exact = C.run(specs, p, C.Cached(C.Exact("LR9")), "thr", diagnostics=False)
    assert AN.deployed_cap({"with": wasted}, 4) > 0 and AN.deployed_cap({"with": exact}, 4) == 0
    assert AN.deployed_cap({"with": wasted}, 5) is None                    # other episodes
    rows = [{"role": "aligned", "g": 0, "hist": [], "a": ["take", 0, 1], "p": 0.99, "kind": "retry", "on_path": True},
            {"role": "aligned", "g": 0, "hist": [], "a": ["take", 0, 2], "p": 0.01, "kind": "retry", "on_path": True}]
    assert AN.settled_readouts(rows)["retry"]["beats_live_aligned"] == pytest.approx(0.5)


def test_negligible_difference_keeps_the_regret_qualifier(tmp_path):
    """Confirming review N1: a small positive T1 whose regret contrast is not shown keeps the qualifier."""
    M = _scenario(tmp_path, _h([1.1, 1.3, 0.9, 1.2, 1.0, 1.15], [0.1, -0.1, 0.2, 0.0, -0.2, 0.1]),
                  _h([0.2, 0.25, 0.1, 0.3, 0.15, 0.2], [0.1, -0.1, 0.2, 0.0, -0.2, 0.1]), gap7=1.0)
    r = M["primary"]["reading"]
    assert r.startswith("difference (positive, within the margin: negligible)") and "not shown lower at 7B" in r
