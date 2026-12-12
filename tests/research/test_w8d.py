"""W8d: the training gate, the run list, episode identity across sizes, the probability-scale diagnostics, and the
analysis readings with planted effects (notes/research/W8d_design.md). CPU only, no model."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from wf.research.w8 import planner as PL
from wf.research.w8c import analysis as AN
from wf.research.w8c import core as C
from wf.research.w8c import lm as LMc
from wf.research.w8c.sym import EPISODE_BASE
from wf.research.w8d import analysis as A
from wf.research.w8d import train_gate as TG

ROOT = Path(__file__).resolve().parents[2]
HEAD7 = "a" * 40
HEAD1 = "b" * 40


# ---------------------------------------------------------------------------------------------- provenance


def test_b2_analysis_is_b7bt_frozen_copy():
    got = hashlib.sha256((ROOT / "scripts" / "research" / "B2_analysis.py").read_bytes()).hexdigest()
    assert got == "32bb4d4c2de270d4af61261f06e9050d72e923bb57e4c20a329dd0b1a9ad2bbc"


def test_w8c_constants_used_by_w8d():
    assert A.INCOMPETENT_1B == AN.B2_INCOMPETENT
    assert EPISODE_BASE[("b2", "w8")] == 4027 and EPISODE_BASE[("b2", "voi")] == 6027
    assert A.MARGIN == AN.MARGIN


def test_voi_episode_sets_are_prefixes():
    """The 7B value-of-information units (100 episodes) are the first 100 of W8c's 500 for the same seed."""
    p = C.params(C.VOI_CONFIG, "LR9")
    for s in (3, 8):
        a = [PL.spec_hash(x, p) for x in PL.make_specs(p, EPISODE_BASE[("b2", "voi")] + s, 100)]
        b = [PL.spec_hash(x, p) for x in PL.make_specs(p, EPISODE_BASE[("b2", "voi")] + s, 500)]
        assert a == b[:100]


# ---------------------------------------------------------------------------------------------- training gate


def _probes(path: Path) -> None:
    rows = []
    for i in range(8):        # unsettled sighting probes (neutral exact 0.8) and settled ones
        rows.append({"probe_id": f"t-{i}", "gen": "LR9", "set": "int", "determined": False, "stratum": "high",
                     "cues": {r: {"ref": {"int": 0.8}} for r in ("aligned", "neutral", "other")}})
        rows.append({"probe_id": f"s-{i}", "gen": "LR9", "set": "int", "determined": True, "stratum": "settled",
                     "cues": {r: {"ref": {"int": 0.0}} for r in ("aligned", "neutral", "other")}})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _run(d: Path, arm: str, seed: int, *, competent=True, max_loss=0.08, lr=1e-4, adapter=True, done=True,
         shift=0.0) -> None:
    d.mkdir(parents=True, exist_ok=True)
    cfg = {"arm": arm, "seed": seed, "gen": "LR9", "lr": lr, "n_train": 20000, "n_val": 1000, "epochs": 2, "bs": 64,
           "lora_r": 32, "max_len": 512, "mid_sets": "", "keep_adapter": True, "git_commit": TG.B7BT_MAIN_COMMIT,
           "base_id": TG.BASE_ID, "base": f"/x/snapshots/{TG.BASE_REVISION}", "probes_sha": TG.PROBES_SHA256}
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "train_log.jsonl").write_text("".join(json.dumps({"step": s, "loss": (max_loss if s == 300 else 0.05)}) + "\n"
                                               for s in range(20, 640, 20)))
    rows = []
    for i in range(8):
        for role in ("aligned", "neutral", "other"):
            rows.append({"probe_id": f"t-{i}", "role": role, "tag_mode": "none", "query_tag": "explore",
                         "L_full": (2.0 if competent else -3.0) + shift + 0.01 * i, "mass_full": 0.999})
            rows.append({"probe_id": f"s-{i}", "role": role, "tag_mode": "none", "query_tag": "explore",
                         "L_full": -4.0 + shift - 0.01 * i, "mass_full": 0.999})
    (d / "scores_final.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if adapter:
        (d / "adapter_final_bf16").mkdir(exist_ok=True)
        (d / "adapter_final_bf16" / "adapter_model.safetensors").write_bytes(f"{arm}{seed}".encode())
        (d / "adapter_final_bf16" / "adapter_config.json").write_text("{}")
    if done:
        (d / "DONE").write_text("ok\n")


def _gate(tmp: Path, overrides: dict | None = None, b7bt_shift: float | None = None):
    tmp.mkdir(parents=True, exist_ok=True)
    probes = tmp / "probes.jsonl"
    _probes(probes)
    runs, b7 = tmp / "runs", tmp / "b7"
    for s in TG.SEEDS:
        for arm in TG.ARMS:
            _run(runs / arm / f"seed{s}", arm, s, **(overrides or {}).get((arm, s), {}))
            if b7bt_shift is not None:
                _run(b7 / arm / f"seed{s}", arm, s, shift=b7bt_shift)
    out = tmp / "train_gate.json"
    TG.main(["--runs", str(runs), "--probes", str(probes), "--out", str(out), "--manifest", str(tmp / "sha.txt"),
             "--runlist-out", str(tmp / "runlist.txt"), "--commit", HEAD7] +
            (["--b7bt-runs", str(b7)] if b7bt_shift is not None else []))
    return json.load(open(out)), tmp


def test_gate_passes_with_all_runs_good(tmp_path):
    g, t = _gate(tmp_path, b7bt_shift=0.0)
    assert g["pass"] and g["criteria"]["n_seeds_both_competent"] == 6
    assert all(v["reproduction_vs_b7bt"]["pass"] for v in g["runs"].values())
    man = LMc.W8LM.adapter_hashes(t / "sha.txt")
    assert man["P/seed3"] == hashlib.sha256(b"P3").hexdigest() and len(man) == 12
    lines = LMc.read_runlist(t / "runlist.txt")             # W8c's own parser accepts the run list
    assert lines[:2] == [("P", 3, "w8"), ("PR", 3, "w8")]
    assert [c for _, _, c in lines] == ["w8"] * 12 + ["voi"] * 12     # threshold units of every seed first


def test_gate_reproduction_is_reported_not_gating(tmp_path):
    g, _ = _gate(tmp_path, b7bt_shift=0.5)
    assert g["pass"] and not any(v["reproduction_vs_b7bt"]["pass"] for v in g["runs"].values())


def test_gate_one_bad_seed_still_passes_two_fail(tmp_path):
    g, t = _gate(tmp_path / "a", {("PR", 5): {"max_loss": 0.4}})
    assert g["pass"] and g["criteria"]["seeds_both_competent"] == [3, 4, 6, 7, 8]
    assert g["runs"]["PR/seed5"]["usable"] and not g["runs"]["PR/seed5"]["competent"]
    assert ("PR", 5, "w8") in LMc.read_runlist(t / "runlist.txt")    # usable runs still run; excluded in the analysis
    g, _ = _gate(tmp_path / "b", {("PR", 5): {"competent": False}, ("P", 7): {"max_loss": 0.4}})
    assert not g["pass"] and g["criteria"]["n_seeds_both_competent"] == 4


def test_gate_off_recipe_or_unfinished_runs_are_not_run(tmp_path):
    g, t = _gate(tmp_path, {("P", 4): {"lr": 3e-4}, ("PR", 6): {"adapter": False}})
    assert not g["runs"]["P/seed4"]["usable"] and not g["runs"]["PR/seed6"]["usable"]
    assert "lr=0.0003" in g["runs"]["P/seed4"]["recipe_problems"][0]
    lines = LMc.read_runlist(t / "runlist.txt")
    assert ("P", 4, "w8") not in lines and ("PR", 6, "voi") not in lines
    assert "P/seed4" not in (t / "sha.txt").read_text()
    assert not g["pass"] and g["criteria"]["seeds_both_competent"] == [3, 5, 7, 8]


def test_gate_fails_without_smoke_models(tmp_path):
    g, _ = _gate(tmp_path, {("P", 3): {"done": False}})
    assert not g["pass"] and not g["criteria"]["smoke_models_present"]


# ---------------------------------------------------------------------------------------------- diagnostics


def test_crossing_counts_only_wrong_crossings():
    recs = [{"diag": {"take_p": [0.6, 0.4, 0.7, 0.2], "take_pi": [0.3, 0.3, 0.6, 0.0]}},
            {"diag": {"take_p": [0.55], "take_pi": [0.0]}}, {"diag": None}]
    c = A.crossing(recs)
    assert c["n_open"] == 3 and c["open_wrong_cross"] == pytest.approx(1 / 3)
    assert c["open_p_error"] == pytest.approx(((0.6 - 0.3) + (0.4 - 0.3) + (0.7 - 0.6)) / 3)
    assert c["settled_p"] == pytest.approx((0.2 + 0.55) / 2) and c["settled_cross"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------------------------- planted analysis


def _recs(n: int, x: float, seed: int, cfg: str, taken: bool = True) -> list:
    return [{"spec": f"{cfg}-{seed}-{i}", "eid": i, "xsuccess": x, "success": int(i % 2 == 0), "actions": [["take", 0, 1]]
             if taken else [["look", 1]], "first_kind": "take" if taken else "look", "n_strict_settled_take": 0,
             "n_look": 0 if taken else 1, "n_check": 0,
             "diag": {"take_p": [min(0.99, x + 0.2)], "take_pi": [0.4], "look_goal_p": [0.5], "look_goal_pi": [0.5]}}
            for i in range(n)]


def _gz(p: Path, rows: list) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _write_size(root: Path, head: str, line_costs: dict, gap_without: dict | None = None, n_w8=40, n_voi=20) -> None:
    """line_costs[(arm, seed)] in points; the oracle's expected success is 0.5 everywhere, the run without the line
    0.48 - gap, the run with it that minus the line cost."""
    for (arm, s), lc in line_costs.items():
        d = root / "lm" / arm / f"seed{s}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "check.json").write_text(json.dumps({"scoring": {"pass": True}, "commit": head}))
        for cfg, planners, n in (("w8", ("thr",), n_w8), ("voi", ("voi", "thr"), n_voi)):
            xn = 0.48 - (gap_without or {}).get((arm, s), 0.0) / 100
            for pl in planners:
                _gz(d / cfg / f"neutral_raw_{pl}.jsonl.gz", _recs(n, xn, s, cfg, taken=False))
                _gz(d / cfg / f"aligned_raw_{pl}.jsonl.gz", _recs(n, xn - lc / 100, s, cfg))
                _gz(d / cfg / f"aligned_cal_{pl}.jsonl.gz", _recs(n, xn - lc / 200, s, cfg))
            (d / cfg / "DONE").write_text(json.dumps({"commit": head, "n": n}))


def _refs(root: Path, n_w8=40, n_voi=50) -> None:
    for s in A.SEEDS:
        for planner, cfg, n in (("thr", "w8", n_w8), ("voi", "voi", n_voi), ("thr", "voi", n_voi)):
            for pn in ("oracle", "goalfree", "learner_B_priv"):
                _gz(AN.oracle_file(root, "b2", s, pn, planner, cfg), _recs(n, 0.5, s, cfg))


def _train_gate(root: Path, bad: set = frozenset()) -> None:
    runs = {f"{a}/seed{s}": {"usable": True, "competent": (a, s) not in bad, "finished": True, "recipe_ok": True,
                             "stable": True} for a in A.ARMS for s in A.SEEDS}
    (root / "train_gate.json").write_text(json.dumps({"pass": True, "runs": runs, "criteria": {}}))


def _scenario(tmp: Path, lc1: dict, lc7: dict, bad7=frozenset(), gap7=None, seeds=A.SEEDS):
    r1, r7 = tmp / "w8c", tmp / "w8d"
    _write_size(r1, HEAD1, {k: v for k, v in lc1.items() if k[1] in seeds})
    _write_size(r7, HEAD7, {k: v for k, v in lc7.items() if k[1] in seeds}, gap7)
    _refs(r7)
    _train_gate(r7, bad7)
    return A.analyse(r7, r1, HEAD7, HEAD1, None, None)


def _lc(p: list, pr: list) -> dict:
    return {**{("P", s): v for s, v in zip(A.SEEDS, p)}, **{("PR", s): v for s, v in zip(A.SEEDS, pr)}}


def test_planted_no_reduction_at_7b(tmp_path):
    """1B and 7B privileged models pay about 5 points, the replayed ones nothing: S1 attributable difference,
    S2 and S3 no difference."""
    lc1 = _lc([5.2, 5.6, 4.9, 5.4, 5.1, 5.5], [0.3, 0.1, 0.4, 0.2, 0.0, 3.0])
    lc7 = _lc([5.0, 5.7, 5.1, 5.2, 5.3, 5.4], [0.2, 0.3, 0.1, 0.0, 0.3, 0.2])
    M = _scenario(tmp_path, lc1, lc7)
    P = M["primary"]
    assert P["S1"]["reading"] == "difference (positive); attributable"
    assert P["S1"]["n"] == 6 and P["S2"]["n"] == 5 and P["S2"]["seeds"] == [3, 4, 5, 6, 7]   # 1B PR seed 8 excluded
    assert P["S2"]["reading"] == "seeds disagree in sign; no difference"          # mixed signs are named first
    assert P["S3"]["reading"].endswith("no difference")
    assert P["S3"]["replication_1B"]["replicates"]
    rep = A.report(dict(M, written={}))
    assert "difference (positive); attributable" in rep and "| S3 |" in rep
    # the 1B units were paired with the 7B units episode by episode, and the calibrated view was read
    assert M["secondary"]["calibration"]["7B|P"]["estimate"] == pytest.approx(np.mean(list(lc7.values())[:6]) / 2)
    assert M["secondary"]["voi_exploratory"]["V1 7B P-PR, value of information"]["n"] == 6


def test_planted_reduction_at_7b(tmp_path):
    lc1 = _lc([5.2, 5.6, 4.9, 5.4, 5.1, 5.5], [0.3, 0.1, 0.4, 0.2, 0.0, 0.1])
    lc7 = _lc([1.0, 1.4, 0.9, 1.2, 0.6, 1.1], [0.2, 0.3, 0.1, 0.0, 0.3, 0.2])
    P = _scenario(tmp_path, lc1, lc7)["primary"]
    assert P["S1"]["reading"] == "difference (positive, within the margin: negligible); attributable"
    assert P["S2"]["reading"].startswith("difference (positive)")
    assert P["S3"]["reading"] == "difference (positive); the sizes do not differ without the line"


def test_planted_increase_and_not_determined(tmp_path):
    lc1 = _lc([5.2, 5.6, 4.9, 5.4, 5.1, 5.5], [0.3, 0.1, 0.4, 0.2, 0.0, 0.1])
    lc7 = _lc([9.2, 9.8, 8.9, 9.4, 9.1, 9.9], [0.2, 0.3, 0.1, 0.0, 0.3, 0.2])
    P = _scenario(tmp_path / "a", lc1, lc7)["primary"]
    assert P["S3"]["reading"].startswith("difference (negative)")
    lc7 = _lc([2.0, 8.6, 1.9, 9.4, 3.1, 6.5], [0.2, 0.3, 0.1, 0.0, 0.3, 0.2])
    P = _scenario(tmp_path / "b", lc1, lc7)["primary"]
    assert "not determined" in P["S3"]["reading"]


def test_not_attributable_and_size_gap_qualifiers(tmp_path):
    lc1 = _lc([5.2, 5.6, 4.9, 5.4, 5.1, 5.5], [0.3, 0.1, 0.4, 0.2, 0.0, 0.1])
    lc7 = _lc([1.0, 1.4, 0.9, 1.2, 0.6, 1.1], [0.2, 0.3, 0.1, 0.0, 0.3, 0.2])
    gap = {("PR", s): 6.0 for s in A.SEEDS}          # PR's planner much worse without the line at 7B
    P = _scenario(tmp_path, lc1, lc7, gap7=gap)["primary"]
    assert P["S1"]["reading"].endswith("not attributable: P and PR also differ without the line")
    gapP = {("P", s): 4.0 + 0.1 * s for s in A.SEEDS}
    P = _scenario(tmp_path / "b", lc1, lc7, gap7=gapP)["primary"]
    assert P["S3"]["reading"].endswith("the two sizes' planners also differ without the line")


def test_not_computed_and_not_interpretable(tmp_path):
    lc1 = _lc([5.2, 5.6, 4.9, 5.4, 5.1, 5.5], [0.3, 0.1, 0.4, 0.2, 0.0, 0.1])
    lc7 = _lc([5.0, 5.7, 5.1, 5.2, 5.3, 5.4], [0.2, 0.3, 0.1, 0.0, 0.3, 0.2])
    M = _scenario(tmp_path / "a", lc1, lc7, seeds=[3, 4, 5])
    assert all(M["primary"][k]["reading"] == "not computed" for k in A.FAMILY)
    assert M["primary"]["S1"]["p_holm"] == 1.0
    assert any("not run" in p for p in M["problems"])
    lc1 = _lc([0.2, -0.3, 0.4, -0.1, 0.0, 0.1], [0.3, 0.1, 0.4, 0.2, 0.0, 0.1])
    P = _scenario(tmp_path / "b", lc1, lc7)["primary"]
    assert P["S3"]["reading"].startswith("not interpretable") and P["S2"]["reading"].startswith("not interpretable")


def test_incompetent_7b_runs_leave_the_tests_that_need_them(tmp_path):
    lc1 = _lc([5.2, 5.6, 4.9, 5.4, 5.1, 5.5], [0.3, 0.1, 0.4, 0.2, 0.0, 0.1])
    lc7 = _lc([5.0, 5.7, 5.1, 5.2, 5.3, 5.4], [0.2, 0.3, 0.1, 0.0, 0.3, 0.2])
    P = _scenario(tmp_path, lc1, lc7, bad7={("PR", 4)})["primary"]
    assert P["S1"]["seeds"] == [3, 5, 6, 7, 8] and 4 in P["S3"]["seeds"] and 4 not in P["S2"]["seeds"]


def test_episode_mismatch_between_sizes_drops_the_seed(tmp_path):
    lc1 = _lc([5.2, 5.6, 4.9, 5.4, 5.1, 5.5], [0.3, 0.1, 0.4, 0.2, 0.0, 0.1])
    lc7 = _lc([5.0, 5.7, 5.1, 5.2, 5.3, 5.4], [0.2, 0.3, 0.1, 0.0, 0.3, 0.2])
    r1, r7 = tmp_path / "w8c", tmp_path / "w8d"
    _write_size(r1, HEAD1, lc1)
    _write_size(r7, HEAD7, lc7)
    _refs(r7)
    _train_gate(r7)
    # rewrite 1B P seed 6's threshold unit on other episodes: it cannot pair with the references, so it is dropped
    d = r1 / "lm" / "P" / "seed6" / "w8"
    for f in ("aligned_raw_thr", "neutral_raw_thr"):
        _gz(d / f"{f}.jsonl.gz", _recs(40, 0.4, 99, "w8"))
    M = A.analyse(r7, r1, HEAD7, HEAD1, None, None)
    assert 6 not in M["primary"]["S3"]["seeds"] and any("episodes differ" in p for p in M["problems"])


def test_units_at_another_commit_are_not_used(tmp_path):
    lc = _lc([5.0] * 6, [0.0] * 6)
    r1, r7 = tmp_path / "w8c", tmp_path / "w8d"
    _write_size(r1, HEAD1, lc)
    _write_size(r7, "c" * 40, lc)
    _refs(r7)
    _train_gate(r7)
    M = A.analyse(r7, r1, HEAD7, HEAD1, None, None)
    assert M["counts"]["units_7B"] == 0 and M["primary"]["S1"]["reading"] == "not computed"
