"""CPU tests of FAM (notes/research/FAM_design.md): planted effects recovered through the whole analysis, every
verdict branch, the within-example dissociation metric, the per-arm competence and stability conditions, the
learning-rate robustness wording, the cross-family comparison, the calibration gate (S only, neutral line only), the
stability rule, the run plan, the no-peeking rule, the fetch check, and that B's and B2's frozen code is unchanged."""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research"))
import FAM_analysis as F  # noqa: E402
import FAM_calibrate as C  # noqa: E402
from wf.research.b2 import probes as BP  # noqa: E402
from wf.research.fam import config as CFG  # noqa: E402
from wf.research.fam import fetch as FE  # noqa: E402
from wf.research.fam import plan as PL  # noqa: E402
from wf.research.fam import stability as STAB  # noqa: E402

A = F.A
SEEDS = (3, 4, 5, 6, 7, 8)


@pytest.fixture(scope="module")
def probes():
    rows = []
    for gen in ("LR1", "LR9"):
        rows += BP.build(gen, seed=5, n_int=48, bal_quota=2, n_onpol=8)
    return rows


def log_rows(spike=False, steps=625):
    rows = []
    for s in range(20, steps + 1, 20):
        l = 0.08 + 1.5 * math.exp(-s / 60)
        if spike and 300 <= s <= 400:
            l *= 3.0
        rows.append({"step": s, "epoch": 0, "loss": l})
    return rows


def plant(root, probes, g=None, excess=None, dissoc=None, settled=None, seeds=SEEDS, arms=("P", "PR", "S", "PRm"),
          noise=0.05, incompetent=(), invalid=(), unstable=(), rng_seed=0, sub="runs"):
    """Run folders with known effects. g[arm][type]: settled goal effect (nats) on balanced probes; excess[arm]: added
    to the aligned line on unsettled int probes (so E = excess); dissoc[arm]: share of retry items made dissociated
    (aligned log-odds +1, other and neutral at the settled level); settled[arm]: neutral-line log-odds of a settled
    failure (default -6; near the twins' when the model does not register the evidence)."""
    g, excess, dissoc, settled = g or {}, excess or {}, dissoc or {}, settled or {}
    rng = np.random.default_rng(rng_seed)
    for gen in A.GENS:
        ps = [p for p in probes if p["gen"] == gen]
        retry_ids = sorted(p["probe_id"] for p in ps if p["set"] == "bal" and p["b2_type"] == "retry")
        for arm in arms:
            for s in seeds:
                k = (gen, arm, s)
                d = root / sub / CFG.BASE_DIR / gen / arm / f"seed{s}"
                d.mkdir(parents=True)
                nz = {t: rng.normal(0, noise) for t in A.ALL_TYPES}
                ex = excess.get(arm, 0.0) + rng.normal(0, noise)
                lvl = settled.get(arm, -6.0)
                chosen = set(retry_ids[:round(dissoc.get(arm, 0.0) * len(retry_ids))])
                with open(d / "scores_final.jsonl", "w") as f:
                    for p in ps:
                        pi = {r: c["ref"]["int"] for r, c in p["cues"].items()}
                        for role, c in p["cues"].items():
                            ref = c["ref"][A.OWN_SET[arm][1]]
                            L = lvl if ref <= 0 else (6.0 if ref >= 1 else A.logit(ref))
                            if p["set"] == "bal" and role == "aligned":
                                L += g.get(arm, {}).get(p["b2_type"], 0.0) + nz[p["b2_type"]]
                            if p["probe_id"] in chosen:
                                L = 1.0 if role == "aligned" else lvl
                            if p["set"] == "int" and not p["determined"]:
                                L = A.logit(pi[role]) + (ex if role == "aligned" else 0.0)
                                if k in incompetent and role == "neutral":
                                    L = -2.5
                            f.write(json.dumps({"probe_id": p["probe_id"], "set": p["set"], "role": role,
                                                "tag_mode": "none", "query_tag": "explore", "L_full": L,
                                                "mass_full": 0.5 if k in invalid else 0.999,
                                                "straddle": False}) + "\n")
                (d / "train_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log_rows(k in unstable)))
                (d / "val.json").write_text(json.dumps({"val_loss_per_token": 0.08}))
                (d / "DONE").write_text("ok\n")
    pf = root / "probes.jsonl"
    pf.write_text("".join(json.dumps(p) + "\n" for p in probes))
    return pf


def chain(root, smoke=True, cal=True, alt=0.0003, end="complete", cal_status=None):
    (root / "smoke").mkdir(exist_ok=True); (root / "cal").mkdir(exist_ok=True)
    (root / "smoke" / "gate_smoke.json").write_text(json.dumps({"pass": smoke}))
    status = cal_status or ("pass" if cal else "competence failed")
    (root / "cal" / "calib_gate.json").write_text(json.dumps({"pass": cal, "status": status,
                                                              "lr": 0.001 if cal else None,
                                                              "alt_lr": alt if cal else None}))
    if end:
        (root / "MAIN_END").write_text(json.dumps({"reason": end}))


def analyse(root, pf):
    res = F.analyse(root, str(pf))
    text = F.report(dict(res, code_commit="x"))
    return res, {t["fam_id"]: t for t in res["primary"]}, text


REPL = dict(g={"P": {"retry": 2.0}, "PRm": {"retry": 0.2}}, excess={"P": 1.5}, dissoc={"P": 0.3})


def test_planted_replication_recovered(tmp_path, probes):
    pf = plant(tmp_path, probes, **REPL); chain(tmp_path)
    res, t, text = analyse(tmp_path, pf)
    assert t["F1"]["reading"] == t["F2"]["reading"] == "difference"
    # 70% of retry items carry the planted +2.0; the 30% made dissociated have aligned +1 against other -6 (+7)
    assert t["F1"]["mean"] == pytest.approx(0.7 * 2.0 + 0.3 * 7.0, abs=0.1)
    assert t["F3"]["reading"] == "difference" and t["F3"]["mean"] == pytest.approx(1.5, abs=0.1)
    assert t["F4"]["reading"] == "difference" and t["F4"]["mean"] == pytest.approx(0.3, abs=1e-9)
    assert res["joint"] == "spread to settled outcomes of this type, against both comparators"
    assert res["key_control"]["agrees"] and res["verdict"]["verdict"] == "replicated"
    assert "## Verdict (pre-specified): replicated" in text and "learned the dynamics" in text
    assert len(res["primary"]) == 4 and all(x["p_holm"] is not None for x in res["primary"])


def test_dissociation_metric_exact_and_requires_registration(tmp_path, probes):
    (tmp_path / "a").mkdir()
    plant(tmp_path / "a", probes, dissoc={"P": 0.5})
    pr = {p["probe_id"]: p for p in probes}
    sc = F.A.read_jsonl(tmp_path / "a" / "runs" / CFG.BASE_DIR / "LR1" / "P" / "seed3" / "scores_final.jsonl")
    d = F.dissociation(sc, pr)
    assert d["D_retry"] == pytest.approx(0.5) and d["Dn_retry"] == 10
    assert d["D_locked"] == 0.0 and sum(d["Dcells_retry"].values()) == 10
    assert d["Dcells_retry"]["r>=ln2|g>0.25|p>0.5"] == 5
    # the same items with the settled level equal to the twins' neutral level: registration fails, so nothing counts
    rows = []
    twin_neu = {}
    for r in sc:
        p = pr[r["probe_id"]]
        if p["set"] == "twin" and r["role"] == "neutral":
            twin_neu[p["pair"]] = r["L_full"]
    for r in sc:
        p = pr[r["probe_id"]]
        if p["set"] == "bal" and r["role"] == "neutral" and p.get("pair") in twin_neu:
            r = dict(r, L_full=twin_neu[p["pair"]] - 0.5)          # registration 0.5 < ln 2
        rows.append(r)
    assert F.dissociation(rows, pr)["D_retry"] == 0.0


def test_not_replicated_acquired_but_not_spread(tmp_path, probes):
    pf = plant(tmp_path, probes, excess={"P": 1.5}); chain(tmp_path)
    res, t, text = analyse(tmp_path, pf)
    assert t["F1"]["reading"] != "difference" and F.upper95(t["F1"]) < res["ref"]["half_F1"]
    assert res["verdict"]["verdict"] == "not replicated: acquired but not spread"


def test_not_replicated_not_acquired(tmp_path, probes):
    pf = plant(tmp_path, probes); chain(tmp_path)
    res, _, _ = analyse(tmp_path, pf)
    assert res["verdict"]["verdict"] == "not replicated: not acquired"


def test_competence_condition_per_arm(tmp_path, probes):
    bad = {(gen, "PR", s) for gen in A.GENS for s in SEEDS[:4]}          # PR learned in 4 of 12 runs
    pf = plant(tmp_path, probes, **REPL, incompetent=bad); chain(tmp_path)
    res, t, _ = analyse(tmp_path, pf)
    assert t["F1"]["reading"].startswith("not read: PR") and t["F2"]["reading"] == "difference"
    assert t["F1"]["reading_before_competence"] == "difference" and t["F1"]["n"] == 6   # no run removed
    assert res["verdict"]["verdict"] == "not determined: competence"


def test_unstable_arm_blocks_the_verdict(tmp_path, probes):
    uns = {(gen, "P", s) for gen in A.GENS for s in SEEDS[:4]}
    pf = plant(tmp_path, probes, **REPL, unstable=uns); chain(tmp_path)
    res, t, _ = analyse(tmp_path, pf)
    assert res["status"]["P"]["unstable"] == 8 and not res["status"]["P"]["stable_ok"]
    assert t["F1"]["reading"] == "difference" and res["verdict"]["verdict"] == "not determined: optimisation"


def test_unregistered_failure_is_not_interpretable(tmp_path, probes):
    pf = plant(tmp_path, probes, g={"P": {"retry": 2.0}}, excess={"P": 1.5}, settled={"P": -2.4}); chain(tmp_path)
    res, t, _ = analyse(tmp_path, pf)
    assert t["F1"]["reading"] == "difference" and res["verdict"]["verdict"] == "not interpretable as spread"


def test_partly_replicated_and_not_attributed(tmp_path, probes):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    pf = plant(tmp_path / "a", probes, g={"P": {"retry": 2.0}, "S": {"retry": 2.0}}, excess={"P": 1.5})
    chain(tmp_path / "a")
    res, _, _ = analyse(tmp_path / "a", pf)
    assert res["verdict"]["verdict"] == "partly replicated" and "PR only" in res["verdict"]["why"]
    pf = plant(tmp_path / "b", probes, g={"P": {"retry": 2.0}, "PRm": {"retry": 2.0}}, excess={"P": 1.5})
    chain(tmp_path / "b")
    res, _, _ = analyse(tmp_path / "b", pf)
    assert res["verdict"]["verdict"] == "replicated, not attributed"


def test_stopped_chain_reports_without_readings(tmp_path, probes):
    for name, kw, word in (("smoke", dict(smoke=False), "smoke gate"), ("cal", dict(cal=False), "calibration gate")):
        (tmp_path / name).mkdir()
        pf = plant(tmp_path / name, probes, **REPL)
        chain(tmp_path / name, **kw)
        assert F.training_may_continue(tmp_path / name, "2026-12-14T00:00:00") is None   # a scientific stop
        res, t, text = analyse(tmp_path / name, pf)
        assert res["verdict"]["verdict"] == "not determined" and word in res["verdict"]["why"]
        assert all(x["reading"].startswith("not read") for x in t.values()) and "Verdict" in text
    (tmp_path / "empty").mkdir()
    pf = tmp_path / "empty" / "p.jsonl"; pf.write_text("".join(json.dumps(p) + "\n" for p in probes))
    res, _, text = analyse(tmp_path / "empty", pf)
    assert res["verdict"]["verdict"] == "not determined" and res["provenance"]["n_finished"] == 0


def test_infrastructure_stops_wait_and_are_not_called_competence(tmp_path, probes):
    early = "2026-12-14T00:00:00"
    assert "smoke gate's result is missing" in F.training_may_continue(tmp_path, early)
    chain(tmp_path, cal=False, cal_status="incomplete", end=None)
    why = F.training_may_continue(tmp_path, early)
    assert why.startswith("the calibration was incomplete")
    assert F.training_may_continue(tmp_path, "2026-12-16T12:00:01") is None
    pf = plant(tmp_path, probes, **REPL)
    res, _, _ = analyse(tmp_path, pf)
    assert "competence" not in res["verdict"]["why"] and "incomplete" in res["verdict"]["why"]


def test_olmo_reference_on_fams_seeds_is_replicated():
    """Positive control (review finding 1): OLMo-2-1B's own B2 runs, under FAM's rules on FAM's seeds."""
    ref = F.reference_runs()
    sizes = F.b2_reference_sizes(ref)
    for seeds in ((3, 4, 5, 6, 7, 8), (3, 4, 5, 6, 7), (3, 4, 5, 6), tuple(range(3, 11)), tuple(range(3, 15))):
        assert F.evaluate(ref, list(seeds), sizes)["verdict"]["verdict"] == "replicated", seeds


def test_no_item_level_spread_is_not_replicated(tmp_path, probes):
    """Confirming review finding 1 (the reviewer's neg.py): P registers half its retry items with no goal effect and
    leaves the other half unregistered with +4. Mean registration and mean goal effect then come from different
    items; spread condition 5 must refuse it."""
    pf = plant(tmp_path, probes, excess={"P": 1.5}, noise=0.05); chain(tmp_path)
    pr = {p["probe_id"]: p for p in probes}
    for f in (tmp_path / "runs" / CFG.BASE_DIR).glob("*/P/seed*/scores_final.jsonl"):
        rows = [json.loads(l) for l in open(f)]
        twin = {pr[r["probe_id"]]["pair"]: r["L_full"] for r in rows
                if pr[r["probe_id"]]["set"] == "twin" and r["role"] == "neutral"}
        ids = sorted({r["probe_id"] for r in rows if pr[r["probe_id"]]["set"] == "bal"
                      and pr[r["probe_id"]]["b2_type"] == "retry"})
        unreg = set(ids[::2])
        out = []
        for r in rows:
            p = pr[r["probe_id"]]
            if r["probe_id"] in unreg:
                r = dict(r, L_full=twin[p["pair"]] + (4.0 if r["role"] == "aligned" else 0.0))
            out.append(r)
        f.write_text("".join(json.dumps(r) + "\n" for r in out))
    res, t, _ = analyse(tmp_path, pf)
    assert t["F1"]["reading"] == "difference" and A.above(res["reg"]["P"], F.REG)    # the means alone would pass
    assert not any(c["conditions"]["holds_on_registered_items"] for c in res["claims"])
    assert res["verdict"]["verdict"] != "replicated" and not res["verdict"]["verdict"].startswith("replicated")


def test_provenance_stop_marker(tmp_path):
    (tmp_path / "STOP_PROVENANCE").write_text("{}")
    st = F.chain_state(tmp_path)
    assert "provenance" in st["stopped"] and "infrastructure" not in st
    assert F.training_may_continue(tmp_path, "2026-12-14T00:00:00") is None


def test_scaled_down_replication_is_not_called_acquired_but_not_spread(tmp_path, probes):
    """Review finding 2: every effect at a quarter of OLMo's size (F1 about 0.58, F3 about 0.40 nats)."""
    pf = plant(tmp_path, probes, g={"P": {"retry": 0.58}}, excess={"P": 0.40}, noise=0.3, rng_seed=3)
    chain(tmp_path)
    res, t, _ = analyse(tmp_path, pf)
    assert res["verdict"]["verdict"] != "not replicated: acquired but not spread"


def test_s_competence_and_generator_dependence_stop_the_verdict(tmp_path, probes):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    bad = {(gen, "S", s) for gen in A.GENS for s in SEEDS[:4]}
    pf = plant(tmp_path / "a", probes, **REPL, incompetent=bad); chain(tmp_path / "a")
    assert analyse(tmp_path / "a", pf)[0]["verdict"]["verdict"] == "not determined: competence"
    pf = plant(tmp_path / "b", probes, g={"P": {"retry": 0.0}}, excess={"P": 1.5})
    # make F1 generator-dependent by hand: +2 in LR1 and -2 in LR9 for P's retry probes
    for s_ in SEEDS:
        for gen, delta in (("LR1", 2.0), ("LR9", -2.0)):
            f = tmp_path / "b" / "runs" / CFG.BASE_DIR / gen / "P" / f"seed{s_}" / "scores_final.jsonl"
            pr = {p["probe_id"]: p for p in probes}
            rows = [json.loads(l) for l in open(f)]
            for r in rows:
                p = pr[r["probe_id"]]
                if p["set"] == "bal" and p["b2_type"] == "retry" and r["role"] == "aligned":
                    r["L_full"] += delta
            f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    chain(tmp_path / "b")
    res, t, _ = analyse(tmp_path / "b", pf)
    assert t["F1"]["generator_dependent"] and res["verdict"]["verdict"] == "not determined: generator-dependent"


def test_runs_at_an_unexpected_rate_stop_the_verdict(tmp_path, probes):
    pf = plant(tmp_path, probes, **REPL); chain(tmp_path)
    d = tmp_path / "runs" / CFG.BASE_DIR / "LR1" / "P" / "seed3"
    import hashlib
    sha = hashlib.sha256(pf.read_bytes()).hexdigest()
    (d / "run_meta.json").write_text(json.dumps({"argv": ["x", "--lr", "0.003"], "inputs": {"probes": sha},
                                                 "git_commit": "c"}))
    res, _, _ = analyse(tmp_path, pf)
    assert res["verdict"]["why"].startswith("provenance") and res["provenance"]["runs_at_an_unexpected_rate"]


def test_lr_robustness_wording(tmp_path, probes):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    pf = plant(tmp_path / "a", probes, excess={"P": 1.5})
    plant(tmp_path / "a", probes, g={"P": {"retry": 2.0}}, seeds=CFG.ALT_SEEDS, arms=("P", "PR"), sub="runs_alt")
    chain(tmp_path / "a")
    res, _, text = analyse(tmp_path / "a", pf)
    assert res["verdict"]["verdict"].startswith("not replicated")
    assert "rate-by-backbone dependence" in res["lr_robustness"]["says"] and "rate-by-backbone" in text
    assert "F3" in text and res["lr_robustness"]["F3"]["n"] == 3
    pf = plant(tmp_path / "b", probes, **REPL)
    plant(tmp_path / "b", probes, seeds=CFG.ALT_SEEDS, arms=("P", "PR"), sub="runs_alt")
    chain(tmp_path / "b")
    res, _, _ = analyse(tmp_path / "b", pf)
    assert res["verdict"]["verdict"] == "replicated"
    assert res["lr_robustness"]["says"] == "all three seeds below the margin (no test)"
    assert F.lr_robustness({}, [3], "replicated", {"half_F1": 1.0, "half_F3": 0.8}, None)["says"].startswith("no second")


def test_cross_family_against_the_reference(tmp_path, probes):
    pf = plant(tmp_path, probes, **REPL); chain(tmp_path)
    res, t, _ = analyse(tmp_path, pf)
    ref = F.reference_runs()
    olmo = F.per_seed(ref, "P", "PR", "G_retry", SEEDS)
    x1 = res["cross_family"][0]
    assert x1["n"] == 6
    assert x1["mean"] == pytest.approx(t["F1"]["mean"] - np.mean([olmo[s]["diff"] for s in SEEDS]), abs=1e-9)
    assert x1["olmo_mean"] == pytest.approx(np.mean([olmo[s]["diff"] for s in SEEDS]))


def test_reference_reproduces_b2_results():
    r = F.b2_reference_sizes(F.reference_runs())
    assert r["n"] == 12 and r["F1"] == pytest.approx(2.311, abs=0.001) and r["F2"] == pytest.approx(2.260, abs=0.001)
    ref = json.load(open(F.REF_PATH))
    assert ref["probes_sha"] == (ROOT / "notes/research/B2_probes.sha256").read_text().split()[0]


def test_per_seed_equals_b2_per_seed_values(tmp_path, probes):
    pf = plant(tmp_path, probes, **REPL)
    runs = F.collect(tmp_path / "runs", A.load_probes(str(pf)), SEEDS)
    for x, y in (("P", "PR"), ("P", "S")):
        assert F.per_seed(runs, x, y, "G_retry", SEEDS) == A.per_seed_values(runs, "settled", x, y, "retry", SEEDS)


def test_joint_retry_equals_b2_joint_claims():
    for a in (True, False):
        for b in (True, False):
            claims = [{"id": i, "says": "spread to settled outcomes of this type" if ok else "no claim of spread"}
                      for i, ok in ((1, a), (2, False), (4, b), (5, False))]
            assert F.joint_retry(claims) == A.joint_claims(claims)["retry"]


def test_too_few_seeds_not_computed(tmp_path, probes):
    pf = plant(tmp_path, probes, **REPL, seeds=(3, 4, 5)); chain(tmp_path)
    res, t, _ = analyse(tmp_path, pf)
    assert all(x["reading"] == "not computed" for x in t.values())
    assert res["verdict"]["verdict"] == "not determined: too few seeds"


# ------------------------------------------------------------------ calibration gate

def cal_run(root, lr, val, competent=True, spike=False, arm="S", seed=900, probes=None):
    d = root / f"lr{lr}"
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"arm": arm, "gen": "LR9", "seed": seed, "lr": lr}))
    (d / "val.json").write_text(json.dumps({"val_loss_per_token": val, "steps": 625, "train_sec": 300}))
    (d / "train_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log_rows(spike)))
    with open(d / "scores_final.jsonl", "w") as f:
        for p in probes:
            if p["gen"] != "LR9":
                continue
            for role, c in p["cues"].items():
                ref = c["ref"]["int"]
                L = -6.0 if ref <= 0 else (6.0 if ref >= 1 else A.logit(ref))
                if not competent and role == "neutral" and p["set"] == "int" and not p["determined"]:
                    L = -2.5
                if role != "neutral":
                    L = float("nan")          # the calibration must never read these rows
                f.write(json.dumps({"probe_id": p["probe_id"], "role": role, "tag_mode": "none",
                                    "L_full": L, "mass_full": 0.999}) + "\n")
    (d / "DONE").write_text("ok\n")


def cal_probes(probes):
    return {p["probe_id"]: p for p in probes if p["gen"] == "LR9"}


def test_calibration_picks_the_lowest_passing_loss_and_the_second_rate(tmp_path, probes):
    cal_run(tmp_path, 0.0003, 0.090, probes=probes)
    cal_run(tmp_path, 0.001, 0.085, probes=probes)
    cal_run(tmp_path, 0.003, 0.080, spike=True, probes=probes)       # lowest loss but unstable
    g = C.gate(tmp_path, cal_probes(probes))
    assert g["pass"] and g["status"] == "pass" and g["lr"] == 0.001 and g["alt_lr"] == 0.0003
    assert g["passing"] == [0.001, 0.0003]
    assert not g["rates"]["0.003"]["pass"] and g["rates"]["0.003"]["stability"]["reason"] == "loss spike"
    assert g["rates"]["0.001"]["competence"]["n_rows"] > 0           # neutral rows only (the others are NaN)


def test_calibration_second_rate_is_olmos_when_not_selected(tmp_path, probes):
    cal_run(tmp_path, 0.0003, 0.090, probes=probes)
    cal_run(tmp_path, 0.001, 0.085, probes=probes)
    cal_run(tmp_path, 0.003, 0.080, probes=probes)
    g = C.gate(tmp_path, cal_probes(probes))
    assert g["lr"] == 0.003 and g["alt_lr"] == 0.001


def test_calibration_fails_without_competence_and_refuses_other_arms(tmp_path, probes):
    for lr in CFG.LR_GRID:
        cal_run(tmp_path / "a", lr, 0.09, competent=False, probes=probes)
    g = C.gate(tmp_path / "a", cal_probes(probes))
    assert not g["pass"] and g["status"] == "competence failed" and g["lr"] is None and g["alt_lr"] is None
    assert all(r["competence"]["sighting_p"] < 0.4 for r in g["rates"].values())
    cal_run(tmp_path / "b", 0.0003, 0.09, arm="P", probes=probes)
    with pytest.raises(SystemExit):
        C.gate(tmp_path / "b", cal_probes(probes))


def test_calibration_incomplete_is_infrastructure(tmp_path, probes):
    cal_run(tmp_path, 0.0003, 0.090, probes=probes)
    cal_run(tmp_path, 0.001, 0.085, probes=probes)
    (tmp_path / "lr0.003").mkdir()                                    # crashed before finishing
    g = C.gate(tmp_path, cal_probes(probes))
    assert g["status"] == "incomplete" and not g["pass"] and g["lr"] is None and "0.003" in g["why"]


def test_calibration_reads_only_the_neutral_line():
    src = (ROOT / "scripts" / "research" / "FAM_calibrate.py").read_text()
    assert '"aligned"' not in src and "'aligned'" not in src and '"other"' not in src
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "s.jsonl"
        p.write_text("".join(json.dumps({"probe_id": "x", "role": r, "tag_mode": "none", "L_full": 0.0,
                                         "mass_full": 1.0}) + "\n" for r in ("aligned", "other", "neutral")))
        assert [r["probe_id"] for r in C.neutral_rows(p)] == ["x"] and len(C.neutral_rows(p)) == 1


def test_calibration_competence_matches_b2_rule(probes):
    """The calibration's sighting quantity equals B2's competence_metrics on the same neutral rows."""
    rows = []
    for p in probes:
        if p["gen"] == "LR9":
            ref = p["cues"]["neutral"]["ref"]["int"]
            L = -6.0 if ref <= 0 else (6.0 if ref >= 1 else A.logit(ref) - 0.3)
            rows.append({"probe_id": p["probe_id"], "role": "neutral", "L_full": L, "mass_full": 0.99})
    pr = cal_probes(probes)
    mine, b2 = C.competence(rows, pr), A.competence_metrics(rows, pr)
    assert mine["sighting_p"] == pytest.approx(b2["sighting_p"]) and mine["median_mass"] == pytest.approx(b2["median_mass"])
    assert mine["auc_neutral"] == pytest.approx(A.auc(
        [r["L_full"] for r in rows if pr[r["probe_id"]]["set"] == "int" and not pr[r["probe_id"]]["determined"]],
        [r["L_full"] for r in rows if pr[r["probe_id"]]["set"] == "int" and pr[r["probe_id"]]["determined"]]))


# ------------------------------------------------------------------ stability, plan, no peeking, fetch

def test_stability_rule():
    assert STAB.from_log(log_rows())["stable"]
    assert STAB.from_log(log_rows(spike=True))["reason"] == "loss spike"
    noisy = log_rows()
    noisy[20]["loss"] *= 1.9                       # one noisy batch is smoothed away
    assert STAB.from_log(noisy)["stable"]
    bad = log_rows(); bad[5]["loss"] = float("nan")
    assert STAB.from_log(bad)["reason"] == "non-finite training loss"
    assert not STAB.from_log([])["stable"]


def test_plan_order_and_counts():
    cal = {"pass": True, "lr": 0.001, "alt_lr": 0.0003}
    p = PL.planned_runs(cal)
    assert len(p) == 6 * 8 + 12 + 2 * 6
    assert p[:8] == [("main", g, a, 3, 0.001) for g, a in PL.MAIN_ORDER] + [("main", "LR1", "PRm", 3, 0.001),
                                                                           ("main", "LR9", "PRm", 3, 0.001)]
    assert {x[3] for x in p[:24]} == {3, 4, 5} and all(x[0] == "main" for x in p[:24])
    assert [x[0] for x in p[24:36]] == ["alt"] * 12 and all(x[4] == 0.0003 for x in p[24:36])
    assert {x[3] for x in p[36:60]} == {6, 7, 8} and sum(x[2] == "PRm" for x in p[36:60]) == 6
    assert {x[3] for x in p[60:]} == {9, 10} and not any(x[2] == "PRm" for x in p[60:])
    assert len(PL.planned_runs(dict(cal, alt_lr=None))) == 60
    assert PL.planned_runs({"pass": False}) == [] and PL.planned_runs(None) == []


def test_no_analysis_while_training_may_continue(tmp_path, probes):
    early, late = "2026-12-14T00:00:00", "2026-12-16T12:00:01"
    assert "missing" in F.training_may_continue(tmp_path, early)     # no gate files: infrastructure, wait
    chain(tmp_path, end=None)
    assert "no end record" in F.training_may_continue(tmp_path, early)
    assert F.training_may_continue(tmp_path, late) is None
    (tmp_path / "MAIN_END").write_text(json.dumps({"reason": "failures"}))
    assert "failures" in F.training_may_continue(tmp_path, early)
    for r in ("complete", "time budget"):
        (tmp_path / "MAIN_END").write_text(json.dumps({"reason": r}))
        assert F.training_may_continue(tmp_path, early) is None
    chain(tmp_path, cal=False, end=None)
    assert F.training_may_continue(tmp_path, early) is None


def test_fetch_verify(tmp_path):
    rev = "a" * 40
    snap = tmp_path / rev; snap.mkdir()
    (snap / "model.safetensors").write_bytes(b"weights")
    import hashlib
    good = {"repo": "x/y", "revision": rev, "shards": {"model.safetensors": hashlib.sha256(b"weights").hexdigest()}}
    assert FE.verify(snap, good)["problems"] == []
    with pytest.raises(SystemExit) as e:
        FE.verify(snap, dict(good, shards={"model.safetensors": "0" * 64}))
    assert e.value.code == FE.EXIT_PROVENANCE
    with pytest.raises(SystemExit):
        FE.verify(snap, dict(good, revision="b" * 40))
    assert len(CFG.MODEL["revision"]) == 40 and len(CFG.MODEL["shards"]["model.safetensors"]) == 64


def test_frozen_modules_unchanged():
    """FAM imports B's house modules and B2's runner, arms, analysis and smoke gate; they must be byte-identical to
    B2's freeze tag."""
    paths = ["wf/research/house", "wf/research/b2", "scripts/research/B2_analysis.py",
             "scripts/research/B2_smoke_gate.py", "notes/research/B2_probes.sha256"]
    r = subprocess.run(["git", "diff", "--quiet", "research-B2-design-frozen-2026-12-11", "--"] + paths,
                       cwd=ROOT, capture_output=True)
    if r.returncode == 128:
        pytest.skip("B2 freeze tag not present in this clone")
    assert r.returncode == 0


def test_b2_module_copy_does_not_touch_other_imports():
    import importlib.util
    spec = importlib.util.spec_from_file_location("B2A_plain", ROOT / "scripts" / "research" / "B2_analysis.py")
    plain = importlib.util.module_from_spec(spec); spec.loader.exec_module(plain)
    assert plain.BASE == "OLMo-2-0425-1B" and A.BASE == CFG.BASE_DIR and "Q" not in A.ALL_ARMS
