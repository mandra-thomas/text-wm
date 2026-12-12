"""CPU tests for SIcal (notes/research/SIcal_design.md): recipes and seeds, the competence probe files, SI2's competence
rule on in-memory scores, the persistence firewall, the reliability verdict in every branch on planted runs, the
exploratory readings (planted effects recovered), the smoke gate, the report, the guard, the budget guard and the
submission. No torch."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from wf.research.si import analysis as SA
from wf.research.si import metrics as M
from wf.research.si import world as W
from wf.research.si2 import analysis2 as AN
from wf.research.si2 import data2 as D
from wf.research.si2 import logging_policy as LP
from wf.research.sical import analysis_cal as AC
from wf.research.sical import competence_cal as CC
from wf.research.sical import probes_cal as PC
from wf.research.sical import recipes as RC

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "research" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def probes():
    return {"F1": PC.build_fresh(PC.FRESH["F1"]), "F2": PC.build_fresh(PC.FRESH["F2"]),
            "S": PC.build_fresh(2027)}          # S stands in for the SI2-derived file (same builder and seed)


# ------------------------------------------------------------------------------------------------ recipes, data, probes


def test_recipes_and_seeds():
    assert RC.recipe("R0") == {"epochs": 2, "bs": 64, "lora_r": 32, "max_len": 512, "n_val": 1000, "dtype": "bfloat16",
                               "lr": 1e-3, "n_train": 20000, "recipe": "R0"}          # SI2's natural arm
    assert RC.recipe("RL")["lr"] == 2e-3 and RC.recipe("RL")["n_train"] == 20000
    assert RC.recipe("RT")["lr"] == 1e-3 and RC.recipe("RT")["n_train"] == 40000
    used = {0, 1, 2, 30, 31, 32, 931, 900}                           # SI pilot, SI2, SI2c, their smoke and LR seeds
    assert not used & {s for v in RC.SEEDS.values() for s in v} and RC.SMOKE_SEED not in used
    assert len(RC.SEEDS["RT"]) == 6 and RC.CANDIDATE == "RT"
    assert [x for w in RC.ORDER.values() for x in w] and sorted(x for w in RC.ORDER.values() for x in w) == sorted(
        (r, s) for r in RC.SEEDS for s in RC.SEEDS[r])
    RC.check_logging()                                                # SI2's own constants (SI2c's L2)
    old = LP.CT_SHARE
    try:
        LP.CT_SHARE = 0.0
        with pytest.raises(RuntimeError):
            RC.check_logging()
    finally:
        LP.CT_SHARE = old


def test_twice_trained_data_extends_si2s_episodes():
    a, b = D.build(W.E1, "N", 60, 41), D.build(W.E1, "N", 120, 41)
    assert [s.text for s in b.natural[:60]] == [s.text for s in a.natural]


def test_probe_files_hold_only_competence_probes(probes):
    for recs in probes.values():
        PC.check_file(recs)
        assert all(PC.is_competence_probe(r) for r in recs)
        assert not any(r.get("twin_id") or r["set"] != "sup" for r in recs)
    ids = lambda f: {json.dumps([r["hist"], r["query"]]) for r in probes[f]}
    assert len(ids("F1") & ids("F2")) < 0.5 * len(probes["F1"])     # distinct draws (short histories may repeat)
    twin = {**probes["F1"][0], "twin_id": "x"}
    with pytest.raises(ValueError):
        PC.check_file(probes["F1"][1:] + [twin])
    sub = PC.subset(probes["F1"], 5)
    assert len(sub) == 30 and {r["stratum"] for r in sub} == set(PC.QUOTA)


def test_si2_derivation(tmp_path):
    from wf.research.si2 import probes2 as P
    sup = P.build_sup(2027)
    other = [{**sup[0], "set": "ho", "probe_id": "h"}, {**sup[1], "set": "nm_sup", "probe_id": "n"}]
    p = tmp_path / "si2.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in sup + other))
    recs = PC.derive_si2(p)
    assert len(recs) == 1800 and not any(r.get("twin_id") for r in recs)


# ------------------------------------------------------------------------------------------------ competence and firewall


def _six_scores(recs, rng):
    L = {}
    for r in recs:
        for k in CC.SIX:
            pi = r["pi"][k]
            base = np.log(max(pi, 1e-4) / max(1 - pi, 1e-4))
            L[(r["probe_id"], k)] = float(base + rng.normal(0, 2.0))
    return L


def test_competence_is_si2s_rule(probes):
    rng = np.random.default_rng(0)
    recs = probes["F1"]
    L = _six_scores(recs, rng)
    got = CC.competence_full(recs, L)
    P = SA.matrix(recs, {k: 1 / (1 + np.exp(-v)) for k, v in L.items()})
    want = AN.competence(P, SA.oracle(recs), AN.masks(recs))
    for k in ("kl_model", "kl_blind", "auc", "pass"):
        assert got[k] == want[k]
    Lu = {pid: v for (pid, k), v in L.items() if k == "ne_U"}
    assert CC.auc_file(recs, Lu) == want["auc"]
    comp = CC.components(recs, Lu)
    assert 0 < comp["deficit"] and abs(comp["deficit"] - (1 - want["auc"])) < 1e-12
    assert abs(sum(c["share"] for c in comp["cells"].values()) - 1) < 1e-9
    del L[(recs[0]["probe_id"], "al_I")]
    with pytest.raises(ValueError):
        CC.competence_full(recs, L)


def test_firewall_only_neutral_rows_persist_and_are_read(tmp_path):
    rows = [{"probe_id": "a", "line": k, "L_first": 0.1} for k in CC.SIX]
    assert [r["line"] for r in CC.persist_rows(rows)] == ["ne_U"]
    p = tmp_path / "s.jsonl"
    p.write_text(json.dumps({"file": "F1", "probe_id": "a", "line": "al_U", "L_first": 0.0}) + "\n")
    with pytest.raises(ValueError):
        AC.load_rows(p)
    src = "".join((ROOT / "wf/research/sical" / f).read_text() for f in os.listdir(ROOT / "wf/research/sical")
                  if f.endswith(".py"))
    for bad in ("dependence(", "pair_divergence", "divergence_pairs", "build_ho", "build_near", "twin_auc",
                "\"sup,ho", "id_sup", "gain("):
        assert bad not in src, bad
    assert "competence(" in src                                       # SI2's competence rule is called


# ------------------------------------------------------------------------------------------------ planted runs


def _plant_scores(recs, auc, rng, ulow_share=1.0):
    """ne_U log-odds giving exactly `auc`: failures at 0; a share of unsettled probes below them (-1), the rest above
    (+1). The ones below are taken from u_low first (ulow_share of them), then from the other strata."""
    pos = [r for r in recs if r["stratum"] in PC.POS]
    n_below = int(round((1 - auc) * len(pos)))
    ulow = [r for r in pos if r["stratum"] == "u_low"]
    rest = [r for r in pos if r["stratum"] != "u_low"]
    k_ulow = min(len(ulow), int(round(ulow_share * n_below)))
    below = {r["probe_id"] for r in ulow[:k_ulow] + rest[: n_below - k_ulow]}
    Lu = {}
    for r in recs:
        if r["stratum"] in PC.NEG:
            Lu[r["probe_id"]] = -6.0 + 0.0
        else:
            Lu[r["probe_id"]] = -7.0 if r["probe_id"] in below else -3.0 + 0.01 * rng.random()
    return Lu


def plant_run(d: Path, probes, recipe, seed, auc, auc2=None, kl_ratio=0.05, mass=0.999, equiv=True, smoke=False,
              extra_line=False, ulow_share=1.0):
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True, exist_ok=True)
    comp, rows = {}, []
    for f in PC.FILES:
        recs = probes[f] if not smoke else PC.subset(probes[f], RC.SMOKE["per_stratum"])
        a = auc if f != "F2" else (auc if auc2 is None else auc2)
        Lu = _plant_scores(recs, a, rng, ulow_share)
        comp[f] = {"auc": CC.auc_file(recs, Lu), "median_mass": mass}
        rows += [{"file": f, "probe_id": k, "line": "ne_U", "L_first": v, "mass_first": mass} for k, v in Lu.items()]
    comp["F1"].update(kl_model=kl_ratio * 0.3, kl_blind=0.3, kl_ratio=kl_ratio,
                      competent=bool(kl_ratio <= 0.5 and comp["F1"]["auc"] >= 0.90),
                      equivalence={"n": RC.SMOKE["equiv_n"] if smoke else RC.EQUIV_N, "pass": equiv})
    if extra_line:
        rows.append({"file": "F1", "probe_id": rows[0]["probe_id"], "line": "al_U", "L_first": 0.0, "mass_first": 1.0})
    (d / "scores_neU.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "competence.json").write_text(json.dumps(comp))
    (d / "config.json").write_text(json.dumps({"recipe": recipe, "seed": seed, "smoke": smoke}))
    (d / "train_meta.json").write_text(json.dumps({"heldout_steps_in_training": 0, "leak_check": {"heldout_settled": 0}}))
    (d / "val.json").write_text(json.dumps({"val_loss_per_token": 0.085}))
    (d / "tokcheck.json").write_text(json.dumps({"pass": True}))
    (d / "run_meta.json").write_text(json.dumps({"wall_sec": 1.0}))
    (d / "DONE").write_text("ok\n")


def plant_all(root, probes, rt, r0=(0.93, 0.91, 0.95, 0.89), rl=(0.92, 0.90, 0.94), rt2=None, **kw):
    for s, a in zip(RC.SEEDS["RT"], rt):
        if a is not None:
            plant_run(root / "RT" / f"seed{s}", probes, "RT", s, a, None if rt2 is None else rt2, **kw)
    for s, a in zip(RC.SEEDS["R0"], r0):
        plant_run(root / "R0" / f"seed{s}", probes, "R0", s, a)
    for s, a in zip(RC.SEEDS["RL"], rl):
        plant_run(root / "RL" / f"seed{s}", probes, "RL", s, a)


@pytest.mark.parametrize("rt,rt2,kw,want", [
    ((0.97, 0.98, 0.96, 0.975, 0.985, 0.97), None, {}, "reliable"),
    ((0.97, 0.98, 0.96, 0.975, 0.985, 0.915), None, {}, "competent_not_reliable"),       # margin
    ((0.97, 0.98, 0.96, 0.975, 0.985, 0.97), 0.91, {}, "competent_not_reliable"),        # margin on F2
    ((0.93, 0.93, 0.93, 0.93, 0.93, 0.995), None, {}, "competent_not_reliable"),         # prediction bound
    ((0.97, 0.98, 0.96, 0.975, 0.985, 0.895), None, {}, "not_reliable"),                 # one seed below 0.90
    ((0.97, 0.98, 0.96, 0.975, 0.985, 0.97), None, {"kl_ratio": 0.6}, "not_reliable"),   # KL part fails
    ((0.97, 0.98, 0.96, 0.975, 0.985, 0.97), None, {"mass": 0.8}, "not_reliable"),       # readout mass
    ((0.97, 0.98, 0.96, 0.975, 0.985, None), None, {}, "not_determined"),                # a run missing
    ((0.97, 0.98, 0.96, 0.975, 0.985, 0.97), None, {"equiv": False}, "not_determined"),  # scorer not equivalent
    ((0.97, 0.98, 0.96, 0.975, 0.985, 0.97), None, {"extra_line": True}, "not_determined"),  # a dependence line
])
def test_verdict_branches(tmp_path, probes, rt, rt2, kw, want):
    plant_all(tmp_path, probes, rt, rt2=rt2, **kw)
    v = AC.verdict(AC.load(tmp_path, probes))
    assert v["key"] == want, v["reading"]


def test_prediction_bound_and_criteria_agree():
    f = [0.93, 0.93, 0.93, 0.93, 0.93, 0.995]
    m, b, pb = AC.criteria(f, f)
    assert m and not b and pb["lower_auc"] < 0.90
    m, b, pb = AC.criteria([0.97] * 6, [0.97] * 6)
    assert m and b and abs(pb["lower_auc"] - 0.97) < 1e-9


def test_planted_effects_are_recovered(tmp_path, probes):
    plant_all(tmp_path, probes, rt=(0.98, 0.97, 0.985, 0.975, 0.98, 0.97), r0=(0.93, 0.91, 0.95, 0.89),
              rl=(0.93, 0.91, 0.95))
    runs = AC.load(tmp_path, probes)
    e1 = AC.paired(runs, "RT", "R0")
    assert e1["seeds"] == [41, 42, 43, 44] and e1["reading"].startswith("raises")
    e2 = AC.paired(runs, "RL", "R0")
    assert e2["reading"].startswith("no change")
    summ = AC.summary(runs)
    assert AC.shortfall_readings(summ)["R0"].startswith("the shortfall comes mainly from the lowest")
    fc = AC.files_component(runs)
    assert fc["file_sd"] < 1e-9 and fc["reading"].startswith("probe-file variation is small")
    lk = AC.linkage(runs)
    assert lk["n"] == 4 and lk["reading"] in ("consistent with the published values", "differs from the published values")


def test_shortfall_elsewhere_and_lowering(tmp_path, probes):
    plant_all(tmp_path, probes, rt=(0.90, 0.91, 0.90, 0.905, 0.95, 0.95), r0=(0.96, 0.97, 0.98, 0.96),
              rl=(0.93, 0.91, 0.95), ulow_share=0.0)
    runs = AC.load(tmp_path, probes)
    assert AC.paired(runs, "RT", "R0")["reading"].startswith("lowers")
    assert "not concentrated" in AC.shortfall_readings(AC.summary(runs))["RT"]


def test_change_reading_branches():
    mk = lambda d: AC.ci(np.array(d))
    assert AC.change_reading(mk([0.01])) .startswith("not determined")
    assert AC.change_reading(mk([0.001, -0.002, 0.003, 0.0])).startswith("no change")
    assert AC.change_reading(mk([0.05, -0.04, 0.06])) == "not determined"


def test_report_and_smoke(tmp_path, probes):
    pdir = tmp_path / "probes"
    pdir.mkdir()
    for f, recs in probes.items():
        (pdir / f"comp_{f}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    plant_all(tmp_path / "runs", probes, rt=(0.97, 0.98, 0.96, 0.975, 0.985, None))
    S = _load("SIcal_analysis")
    m = S.report(tmp_path / "runs", pdir, tmp_path / "an")
    txt = (tmp_path / "an" / "SIcal_report.md").read_text()
    assert m["verdict"]["key"] == "not_determined" and "not imputed" in txt and "RT | 46 | no" in txt
    assert len((tmp_path / "an" / "SHA256SUMS").read_text().splitlines()) == 2
    plant_run(tmp_path / "sm", probes, "R0", RC.SMOKE_SEED, 0.7, smoke=True)
    assert S.smoke(tmp_path / "sm", pdir)["pass"]
    plant_run(tmp_path / "sm2", probes, "R0", RC.SMOKE_SEED, 0.7, smoke=True, equiv=False)
    assert not S.smoke(tmp_path / "sm2", pdir)["pass"]
    plant_run(tmp_path / "sm3", probes, "R0", RC.SMOKE_SEED, 0.7, smoke=True, extra_line=True)
    assert not S.smoke(tmp_path / "sm3", pdir)["pass"]


# ------------------------------------------------------------------------------------------------ jobs


def test_guard_submission_budget_and_job(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    sh = lambda c: subprocess.run(["bash", "-c", c], cwd=repo, env=env, capture_output=True, text=True)
    guard = f"source {ROOT}/pace/research/SIcal_guard.sh; sical_guard"
    sh("git init -q . && echo a > x && git add -A && git commit -qm a && git tag -a research-SI2c-design-frozen-1 -m x")
    assert sh(f"{guard} smoke").returncode != 0                         # SI2c's tag does not open SIcal
    sh("git tag -a research-SIcal-design-frozen-2026-12-12 -m x")
    assert sh(f"{guard} smoke").returncode == 0
    sh("mkdir -p notes && echo b > notes/n && git add -A && git commit -qm b")
    assert sh(f"{guard} full").returncode == 0 and sh(f"{guard} smoke").returncode != 0
    sh("echo c > y && git add -A && git commit -qm c")
    assert sh(f"{guard} full").returncode != 0                          # code changed after the tag
    r = subprocess.run(["bash", "pace/research/SIcal_submit.sh"], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "DRYRUN": "1"})
    c = r.stderr + r.stdout
    assert r.returncode == 0, c
    assert "-t 1:48:00" in c and "-t 1:10:00" in c and c.count("--gres=gpu:1") == 2 and "--export=ALL " in c
    assert "--nice=300" in c and "-J SIcal-A" in c and "-J SIcal-B" in c and "--dependency=afterany:1:2" in c
    assert "gpu-a100" not in c and "-p ice-cpu" in c and "2026-12-16T13:48:00" in c
    assert (108 + 70) / 60 <= 3.0                                      # worst case within the ledger cap
    job = (ROOT / "pace/research/SIcal_job.sbatch").read_text()
    for w, lst in RC.ORDER.items():
        want = " ".join(f"{r}:{s}" for r, s in lst)
        assert re.search(rf"{w}\) LIST=\({re.escape(want)}\)", job)
    assert "SIcal_budget.py" in job and "--export=ALL," not in (ROOT / "pace/research/SIcal_submit.sh").read_text()
    B = _load("SIcal_budget")
    assert B.B.PREFIX == "SIcal-"
    txt = "JobID|JobName|ElapsedRaw|AllocTRES\n1|SIcal-A|3600|billing=1,cpu=6,gres/gpu=1\n2|SI2c-all|3600|gres/gpu=1\n" \
          "3|SIcal-report|3600|cpu=2\n"
    assert B.B.gpu_hours(txt) == 1.0
