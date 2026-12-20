"""EXP3 design Section 13 test 7 (planted effect recovered), the floor-table check, and test 15's analysis part
(parameters: three vs four models, SWAPPED no vs yes, budget mark, refusals), run end to end through `run`."""
from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from exp3_mock import gates_ok, mock_LF, rows_from_LF, write_params, write_run  # noqa: E402

from wf.research.ds_pa import exp3_analyze as A  # noqa: E402
from wf.research.ds_pa import exp3_decide as X  # noqa: E402
from wf.research.ds_pa import exp3_stats as S  # noqa: E402

FL = A.FLOORS["qwen3.5-9b"]


@pytest.fixture(scope="module")
def ev():
    return A.load_eval()


def _run(ev, kw, b=S.B, seed=1):
    ctx = S.Ctx(ev, b=b)
    sc = mock_LF(ev, ["blind", "aware"], seed=seed, **kw)
    r = A.primaries(ctx, sc)
    return r, A.verdicts(r, FL, holm=True)


def test7_full_size(ev):
    _, v = _run(ev, dict(dN=3.0, dG=1.5))
    assert all(v[k]["category"] == "survives, full size" for k in ("P1", "P2", "P3"))


def test7_below_floor(ev):
    r, v = _run(ev, dict(dN=0.9, dG=0.4))
    for k in ("P2", "P3"):
        assert v[k]["category"] == "survives, smaller", (k, r[k]["estimate"])
        assert 0 < v[k]["signed_estimate"] < FL[k]


def test7_null_low_variance(ev):
    _, v = _run(ev, dict(cand_sd=0.01))
    assert all(v[k]["category"] == "no material change" for k in v)


def test7_null_high_variance(ev):
    _, v = _run(ev, dict(game_sd=1.5, cand_sd=1.0))
    assert v["P2"]["category"] == "not determined" and v["P3"]["category"] == "not determined"
    assert not any(v[k]["category"].startswith("survives") for k in v)


def test7_repeated_null_mocks(ev):
    """20 null mocks x 3 primaries with reduced B (parameter only; the frozen B is unchanged): "survives" may not
    exceed the one-sided 2.5% rate by more than chance (bound: 3 of 60)."""
    n = 0
    for sd in range(20):
        _, v = _run(ev, dict(cand_sd=0.5, game_sd=0.3), b=200, seed=100 + sd)
        n += sum(x["category"].startswith("survives") for x in v.values())
    assert S.B == 2000 and n <= 3


def test_floor_table_follows_from_metrics():
    met = json.loads(A.METRICS.read_text())
    for m, f in A.FLOORS.items():
        if m == "gemma4-31b-it":
            assert f == {"P1": 0.03, "P2": 0.05, "P3": 0.05}
            continue
        o = met[m]["operating_point_rates"]["fpr10"]
        yn = {"P1": met[m]["discrimination"]["aware_vs_blind_within_state"]["diff_game_boot"]["estimate"],
              "P2": o["aware"]["TPR_useful_nongoal"] - o["blind"]["TPR_useful_nongoal"],
              "P3": o["aware"]["FPR_fail_goal"] - o["blind"]["FPR_fail_goal"]}
        for k in ("P1", "P2", "P3"):
            want = max(S.SESOI[k], abs(yn[k]) / 2)
            assert abs(want - f[k]) <= 0.0006, (m, k, want, f[k])   # table precision: 0.001 / 0.1 point



# ---------------------------------------------------------------- test 15, analysis part (end to end)
STORED = Path(__file__).resolve().parents[3] / "text-wm-runs-archive/research_2026-12/DSPA/runs/conf_withlist"
ALLC = ["blind", "aware", "neutral", "note", "swapped"]
BB = 200          # reduced bootstrap for tests (parameter only; the frozen B is unchanged)
needs_store = pytest.mark.skipif(not STORED.is_dir(), reason="stored yes/no scores (archive) not present")


def _gpu(m):
    return "H200" if m.startswith("gemma") else "L40S"


@pytest.fixture(scope="module")
def mock_rows(ev):
    from wf.research.ds_pa.exp3_params import ALL_MODELS
    return {m: rows_from_LF(mock_LF(ev, ALLC, seed=7 + i, dN=1.2, dG=0.8, game_sd=0.2, cand_sd=0.3,
                                    shift_conds=("aware", "note")), gpu=_gpu(m))
            for i, m in enumerate(ALL_MODELS)}


def _sub(rows, conds):
    return {k: v for k, v in rows.items() if k[2] in conds}


def _make_run(root, name, rows, models, swapped, special=None):
    """special: model -> ("gates_failed" | "gates_failed_budget" | "budget" | "incomplete" | "budget_complete" |
    "other_addendum" | ("gpu", type))."""
    from wf.research.ds_pa.exp3_params import MODEL_SETS
    from wf.research.ds_pa.exp3_params import load as load_params
    special = special or {}
    conds = ALLC if swapped == "yes" else ALLC[:4]
    run = root / name / "run"
    (root / name).mkdir(parents=True, exist_ok=True)
    par = write_params(root / name / "EXP3_parameters.md", models, swapped)
    sha = load_params(par)["sha256"]
    budget = []
    for m in MODEL_SETS[models]:
        g, r, drop = {**gates_ok(conds), "params_sha256": sha}, _sub(rows[m], conds), 0
        sp = special.get(m)
        if sp == "other_addendum":
            g["params_sha256"] = "0" * 64
        if sp in ("gates_failed", "gates_failed_budget"):
            g = {**g, "stage2_allowed": False, "model_pass": False, "failed": ["G1 Q1 (blind AUROC)"]}
            drop = len(r) // 2
            if sp == "gates_failed_budget":
                budget.append(m)
        elif sp in ("budget", "incomplete"):
            drop = 500
            if sp == "budget":
                budget.append(m)
        elif sp == "budget_complete":
            budget.append(m)
        elif isinstance(sp, tuple):
            r = {k: {**v, "gpu_type": sp[1]} for k, v in r.items()}
        elif sp in ("g0_final_budget", "g0_unconfirmed_budget"):
            drop = len(r)                         # G0 stopped the model before any score
            budget.append(m)
        write_run(run, m, r, g, {"status": "matched", "ok": True}, drop=drop)
        if sp in ("g0_final_budget", "g0_unconfirmed_budget"):
            d = run / m
            (d / f"gates_{m}.json").unlink()      # the gates stage never ran (Stage 1 incomplete, exit 8)
            (d / f"bridge_{m}.json").unlink()
            (d / f"run_meta_{m}_1_shard00_1.json").write_text(json.dumps(
                {"model": m, "stage": "1", "status": "g0_failed", "params_sha256": sha,
                 "g0": {"tokens": {"ok": False}, "head": {"ok": False, "skipped": "token check failed"},
                        "leakage": {"ok": True}}}))
            if sp == "g0_final_budget":
                (d / f"g0_not_assessable_{m}.json").write_text(json.dumps(
                    {"model": m, "status": "not assessable (G0)", "gate": "G0", "failed": ["G0 token check"],
                     "params_sha256": sha, "reason": "test"}))
    if budget:
        (run / "not_run_budget.json").write_text(json.dumps({"models": budget, "reason": "test"}))
    return par, run, root / name / "out"


@pytest.fixture(scope="module")
def runs(tmp_path_factory, mock_rows):
    if not STORED.is_dir():
        pytest.skip("stored yes/no scores (archive) not present")
    root = tmp_path_factory.mktemp("exp3runs")
    out = {}
    for name, models, sw, kw in (("three", "three", "no", {}), ("four", "four", "no", {}),
                                 ("three_sw", "three", "yes", {}),
                                 ("mixed", "three", "no", dict(sec="parent_primary", special={
                                     "qwen3-8b": "gates_failed", "mistral-7b-v0.3": "budget"}))):
        sec = kw.pop("sec", "half_yesno_same_estimand")
        par, run, o = _make_run(root, name, mock_rows, models, sw, **kw)
        with floor(sec):
            A.run(par, run, STORED, o, b=BB, check_sha=True)
        out[name] = (json.loads((o / "metrics.json").read_text()), o)
    return out


THREE = ["qwen3.5-9b", "qwen3-8b", "mistral-7b-v0.3"]


@contextmanager
def floor(rule, direction="primary_estimate"):
    """Tests only: set the design constants exp3_stats.SECONDARY_FLOOR (C1) and exp3_decide.ATTRIBUTION_DIRECTION
    (C18), both None in the code until the owner fixes them."""
    old, old_d = S.SECONDARY_FLOOR, X.ATTRIBUTION_DIRECTION
    S.SECONDARY_FLOOR, X.ATTRIBUTION_DIRECTION = rule, direction
    try:
        yield
    finally:
        S.SECONDARY_FLOOR, X.ATTRIBUTION_DIRECTION = old, old_d


def _nosha(entry):
    e = dict(entry)
    if "gates" in e:
        e["gates"] = {k: v for k, v in e["gates"].items() if k != "params_sha256"}
    return e


def _flat(d, pre=""):
    if isinstance(d, dict):
        r = {}
        for k, v in d.items():
            r.update(_flat(v, f"{pre}/{k}"))
        return r
    return {pre: d}


@needs_store
def test15_outputs_written_and_hashed(runs):
    res, o = runs["three"]
    sums = dict(reversed(l.split("  ")) for l in (o / "SHA256SUMS").read_text().splitlines())
    assert set(sums) == {"metrics.json", "report.md"}
    for n, h in sums.items():
        assert A.sha256_file(o / n) == h
    assert len(res["params_sha256"]) == 64 and res["bootstrap_B"] == BB and "reduced bootstrap" in res["note"]
    rep = (o / "report.md").read_text()
    assert all(f"## {m}" in rep for m in THREE + ["gemma4-31b-it"]) and "true task minus goal-blind" in rep
    for m in THREE:
        v = res["models"][m]
        assert v["status"] == "analysed" and v["decision"]["table"] == "11.1"
        # planted acceptance shifts (aware and note): P2 survives; full size iff |estimate| >= the model's floor
        p2 = v["primary"]["P2"]
        want = "survives, full size" if -p2["L_F"]["estimate"] >= A.FLOORS[m]["P2"] else "survives, smaller"
        assert p2["final"]["category"] == want, (m, p2["L_F"]["estimate"])
        assert not any(v["primary"][k]["final"]["category"] == "opposite direction" for k in ("P1", "P2", "P3"))
        # note moves exactly like aware in the mock: the role statement (aware-note) is never licensed
        assert all(v["attribution"][k]["role_statement"] is False for k in ("P1", "P2", "P3"))
        # S1 has no planted first-move shift: never "survives"
        assert not v["S1"]["aware-blind"]["a_verdict_unadjusted"]["category"].startswith("survives")
        assert v["labels"] == ({"mixed_hardware": True} if m != "qwen3.5-9b" else {})


@needs_store
def test15_three_vs_four_identical_for_shared_models(runs):
    r3, r4 = runs["three"][0], runs["four"][0]
    for m in THREE:     # the gates records carry their own addendum's sha256, which differs by construction
        assert _nosha(r3["models"][m]) == _nosha(r4["models"][m]), m
    assert r3["models"]["gemma4-31b-it"]["status"] == "not run"
    g = r4["models"]["gemma4-31b-it"]
    assert g["status"] == "analysed" and g["decision"]["table"] == "11.2"
    assert r3["cross_model"] == r4["cross_model"]


@needs_store
def test15_swapped_only_adds_swapped_contrasts(runs):
    rn, ry = runs["three"][0], runs["three_sw"][0]
    for m in THREE:
        fn, fy = _flat(rn["models"][m]), _flat(ry["models"][m])
        assert set(fn) <= set(fy), (m, sorted(set(fn) - set(fy))[:5])
        diff = [k for k in fn if fn[k] != fy[k] and k != "/gates/params_sha256"]
        assert diff == [], (m, diff[:5])
        extra = set(fy) - set(fn)
        assert extra and all("swapped" in k or k.endswith("object_identity_statement") for k in extra), sorted(extra)[:5]
        for k in ("primary", "decision", "S1", "S_verb", "paired_qf_minus_yn"):
            assert rn["models"][m][k] == ry["models"][m][k]
        assert set(ry["models"][m]["attribution"]["P2"]) - set(rn["models"][m]["attribution"]["P2"]) == {
            "aware-swapped", "swapped-blind", "object_identity_statement"}


@needs_store
def test15_budget_and_gate_failed_leave_others_unchanged(runs):
    rm, r3 = runs["mixed"][0], runs["three"][0]
    assert rm["models"]["mistral-7b-v0.3"] == {"model": "mistral-7b-v0.3", "status": "not run (budget)"}
    q = rm["models"]["qwen3-8b"]
    assert q["status"] == "not assessable" and q["decision"]["row"] in (0, "0")
    a, b = rm["models"]["qwen3.5-9b"], r3["models"]["qwen3.5-9b"]
    for k in ("primary", "decision", "paired_qf_minus_yn", "S2_S3", "S6_pv10", "attribution"):
        assert a[k] == b[k], k
    # SECONDARY_FLOOR changes only secondary floors: parent_primary gives the P2/P3 table floor to the splits
    sv = a["S_verb"]["L_F"]
    assert sv["P2_go"]["verdict_unadjusted"]["floor"] == A.FLOORS["qwen3.5-9b"]["P2"]
    assert sv["S1_go"]["verdict_unadjusted"]["floor"] == S.SESOI["S1"]
    assert rm["cross_model"]["summary_sentence_allowed"] is False


@needs_store
def test15_gate_failed_and_budget_listed_is_not_assessable(tmp_path, mock_rows):
    """Review B2 / C5: a gate-failed model listed in not_run_budget.json is "not assessable" with the failed
    criterion named, never "not run (budget)"; the other models are unchanged."""
    par, run, o = _make_run(tmp_path, "r", mock_rows, "three", "no", special={"qwen3-8b": "gates_failed_budget"})
    with floor("sesoi"):
        res = A.run(par, run, STORED, o, b=BB)
    q = res["models"]["qwen3-8b"]
    assert q["status"] == "not assessable" and q["failed"] == ["G1 Q1 (blind AUROC)"]
    assert "budget_mark_ignored" in q and q["decision"]["row"] in (0, "0")
    assert "G1 Q1" in q["decision"]["statement"]
    assert res["models"]["qwen3.5-9b"]["status"] == "analysed"


@needs_store
def test15_g0_final_and_budget_listed_is_not_assessable(tmp_path, mock_rows):
    """Review round 2, finding 3: a model with a final G0 status file is "not assessable (G0)" with the criterion
    named, even when not_run_budget.json lists it; never "not run (budget)". The other models are unchanged."""
    par, run, o = _make_run(tmp_path, "r", mock_rows, "three", "no", special={"qwen3-8b": "g0_final_budget"})
    with floor("sesoi"):
        res = A.run(par, run, STORED, o, b=BB)
    q = res["models"]["qwen3-8b"]
    assert q["status"] == "not assessable" and q["gate"] == "G0" and q["failed"] == ["G0 token check"]
    assert q["status_detail"] == "not assessable (G0)" and "budget_mark_ignored" in q
    assert "G0 token check" in q["decision"]["statement"]
    assert res["models"]["qwen3.5-9b"]["status"] == "analysed"
    assert "not run (budget)" not in json.dumps(q)


@needs_store
def test15_g0_failed_without_final_status_is_refused(tmp_path, mock_rows):
    """A g0_failed run metadata file without the final G0 status file: refused (exit 3) even though the budget file
    lists the model, so a G0 failure can never be reported "not run (budget)"."""
    par, run, o = _make_run(tmp_path, "r", mock_rows, "three", "no", special={"qwen3-8b": "g0_unconfirmed_budget"})
    with floor("sesoi"), pytest.raises(SystemExit) as e:
        A.run(par, run, STORED, o, b=BB)
    assert e.value.code == 3 and not (o / "metrics.json").exists()


@needs_store
def test_attribution_direction_is_a_design_constant(tmp_path, mock_rows):
    """C18 (owner decision before freeze): None in the code; the analysis refuses (exit 4) while None or unknown."""
    assert X.ATTRIBUTION_DIRECTION is None
    par, run, o = _make_run(tmp_path, "r", mock_rows, "three", "no")
    for d in (None, "same"):
        with floor("sesoi", direction=d), pytest.raises(SystemExit) as e:
            A.run(par, run, STORED, o, b=BB)
        assert e.value.code == 4 and not (o / "metrics.json").exists()


@needs_store
def test15_holm_applied_to_LF_and_LR_primaries(runs):
    """Review M1.1 (and C2): every model's L_F and L_R primary verdicts use Holm-adjusted p over its three primaries.
    Switching Holm off at the call site makes p_adj equal p_raw and fails here."""
    from wf.research.ds_pa.analyze_dspa import holm_adjust
    seen_diff = False
    for m in THREE:
        pr = runs["three"][0]["models"][m]["primary"]
        for rd in ("verdict_L_F", "verdict_L_R"):
            raw = [pr[k][rd]["p_raw"] for k in ("P1", "P2", "P3")]
            adj = [pr[k][rd]["p_adj"] for k in ("P1", "P2", "P3")]
            assert adj == pytest.approx(list(holm_adjust(raw))), (m, rd)
            assert all(pr[k][rd]["holm"] is True for k in ("P1", "P2", "P3"))
            seen_diff |= any(abs(a - r) > 1e-12 for a, r in zip(adj, raw))
    assert seen_diff


def test_holm_changes_verdict_when_raw_p_below_005_but_adjusted_not():
    """Review M1.1: raw p 0.02/0.03/0.04 with a clear positive envelope; Holm gives 0.06/0.06/0.06, so "not
    determined", while without Holm the same results would "survive"."""
    def res(p):
        return {"estimate": -0.5, "env90": [-0.6, -0.4], "env95": [-0.62, -0.38], "boot95": [-0.6, -0.4],
                "jk95": [-0.62, -0.38], "loo": [-0.45, -0.55], "p": p}
    r = {"P1": res(0.02), "P2": res(0.03), "P3": {**res(0.04), "estimate": 0.5, "env90": [0.4, 0.6],
                                                     "env95": [0.38, 0.62], "boot95": [0.4, 0.6],
                                                     "jk95": [0.38, 0.62], "loo": [0.45, 0.55]}}
    v = A.verdicts(r, FL, holm=True)
    assert all(v[k]["category"] == "not determined" and v[k]["p_adj"] >= 0.05 for k in v)
    v0 = A.verdicts(r, FL, holm=False)
    assert all(v0[k]["category"].startswith("survives") for k in v0)


@needs_store
@pytest.mark.parametrize("case", ["incomplete", "budget_complete", ("gpu", "A40"), "other_addendum"])
def test15_refusals_exit3(tmp_path, mock_rows, case):
    par, run, o = _make_run(tmp_path, "r", mock_rows, "three", "no", special={"qwen3-8b": case})
    with floor("sesoi"), pytest.raises(SystemExit) as e:
        A.run(par, run, STORED, o, b=BB)
    assert e.value.code == 3 and not (o / "metrics.json").exists()


@needs_store
def test15_budget_names_model_outside_models(tmp_path, mock_rows):
    par, run, o = _make_run(tmp_path, "r", mock_rows, "three", "no")
    (run / "not_run_budget.json").write_text(json.dumps({"models": ["gemma4-31b-it"]}))
    with floor("sesoi"), pytest.raises(SystemExit) as e:
        A.run(par, run, STORED, o, b=BB)
    assert e.value.code == 3


def test15_params_missing_or_invalid_exit2(tmp_path):
    for bad in (None, tmp_path / "absent.md"):
        with pytest.raises(SystemExit) as e:
            A.run(bad, tmp_path, tmp_path, tmp_path / "o", b=BB)
        assert e.value.code == 2
    f = tmp_path / "p.md"
    f.write_text("```json\n{\"MODELS\": \"three\"}\n```\n")
    with pytest.raises(SystemExit) as e:
        A.run(f, tmp_path, tmp_path, tmp_path / "o", b=BB)
    assert e.value.code == 2


def test_sec_floor_options():
    assert A.sec_floor("half_yesno_same_estimand", -0.30, 0.05, False) == 0.15
    assert A.sec_floor("half_yesno_same_estimand", 0.04, 0.05, False) == 0.05
    assert A.sec_floor("half_yesno_same_estimand", -0.30, 0.05, True) == 0.05
    assert A.sec_floor("sesoi", -0.30, 0.05, False) == 0.05
    assert A.sec_floor("parent_primary", -0.30, 0.05, False, 0.166) == 0.166
    assert A.sec_floor("parent_primary", -0.30, 0.05, False, None) == 0.05
    with pytest.raises(ValueError):
        A.sec_floor("other", 0.1, 0.05, False)


@needs_store
def test_secondary_floor_is_a_design_constant(tmp_path, mock_rows):
    """Not an addendum key (Section 14); the analysis refuses (exit 4) while the constant is None or unknown."""
    from wf.research.ds_pa import exp3_params as PR
    assert "SECONDARY_FLOOR" not in PR.KEYS
    assert S.SECONDARY_FLOOR is None, "fixed only by the owner in design note Section 16 C1 before the freeze tag"
    par, run, o = _make_run(tmp_path, "r", mock_rows, "three", "no")
    for rule in (None, "half"):
        with floor(rule), pytest.raises(SystemExit) as e:
            A.run(par, run, STORED, o, b=BB)
        assert e.value.code == 4 and not (o / "metrics.json").exists()


@needs_store
def test15_mock_rows_need_allow_mock(tmp_path, mock_rows):
    par, run, o = _make_run(tmp_path, "r", mock_rows, "three", "no")
    f = next((run / "qwen3-8b").glob("scores_*.jsonl"))
    lines = f.read_text().splitlines()
    lines[0] = json.dumps({**json.loads(lines[0]), "mock": True})
    f.write_text("\n".join(lines) + "\n")
    with floor("sesoi"), pytest.raises(SystemExit) as e:
        A.run(par, run, STORED, o, b=BB)
    assert e.value.code == 3
