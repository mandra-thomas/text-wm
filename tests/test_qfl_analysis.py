"""QFL test 7 (design section 12): analysis readings against the frozen reading module, the Section 11 enumeration
and composition, planted-shift recovery, and the run-binding refusals. The reading-probability part runs on a CPU
node (wf/research/qfl/readprob.py)."""
import hashlib
import itertools
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from wf.research.ds_pa.analyze_dscl import holm, paired_boot_and_flip
from wf.research.qfl import analyze as A

S = A.SPEC
Rs = ["CP", "SC", "BEN", "BND", "ND", "NA"]; Is = ["SM", "LG", "RI", "ND", "NA"]  # noqa: E702
Ys = Rs; Reps = ["CONS", "SMALLER", "LARGER", "NA"]; recs = ["SUP", "BOTH", "NONE"]  # noqa: E702


def valid(R, I, Y, Rep):
    if R == "NA" and I != "NA": return False  # noqa: E701
    if Y == "NA" and (I != "NA" or Rep != "NA"): return False  # noqa: E701
    if Y != "NA" and Rep == "NA": return False  # noqa: E701
    return True


def test_spec_refused_unless_frozen_hash(tmp_path):
    p = tmp_path / "spec.py"
    p.write_bytes(A.SPEC_PATH.read_bytes() + b"\n")
    with pytest.raises(RuntimeError):
        A.load_spec(p)
    assert hashlib.sha256(A.SPEC_PATH.read_bytes()).hexdigest() == A.SPEC_SHA256


def test_exclusivity_grid():
    M, H = S.M, S.H
    ds = sorted(set(np.round(np.arange(-1.0, 1.0001, 0.01), 4)) | {M, -M, H, -H, M - 1e-9, M + 1e-9, -M + 1e-9, -M - 1e-9})
    ws = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5]
    ps = [0.0001, 0.01, 0.025, 0.0499999, 0.05, 0.0500001, 0.2, 1.0]
    n = 0
    for d in ds:
        for wl in ws:
            for wh in ws:
                lo, hi = d - wl, d + wh
                for extra in (0.0, H - (d + wh), -H - (d - wl)):
                    lo2, hi2 = (lo, hi + extra) if extra >= 0 else (lo + extra, hi)
                    if not lo2 <= d <= hi2:
                        continue
                    for p in ps:
                        n += 1
                        for rd in (S.CONTRAST_READINGS, S.INTERACTION_READINGS):
                            assert [A.one(rd, d, lo2, hi2, p)] == S.which(rd, d, lo2, hi2, p)
    for lo in np.arange(-1, 1.001, 0.01):
        for w in (0, 0.01, 0.3, 1.0):
            assert [A.one(S.REPLICATION_READINGS, lo, lo + w)] == S.which(S.REPLICATION_READINGS, lo, lo + w)
    assert n > 100000


def test_section11_rows_all_combinations():
    combos = [c for c in itertools.product(Rs, Is, Ys, Reps, Rs, recs)
              if valid(*c[:4]) and not (c[4] != "CP" and c[5] != "NONE")]
    assert len(combos) == 3168
    for R, I, Y, Rep, RB, rec in combos:
        c = dict(R=R, I=I, Y=Y, Rep=Rep)
        out = A.section11(c, c, RB, rec)          # raises if a fired row's claim does not hold
        for loc, rows in S.LOCATIONS.items():
            fired = [k for k, (f, a, t) in rows.items() if f(R, I, Y, Rep, RB, rec)]
            assert fired == [out[loc]["per_reference"]["B"]["row"]] == [out[loc]["per_reference"]["N"]["row"]]
            assert rows[fired[0]][1](R, I, Y, Rep, RB, rec)


def test_section11_compose_all_reference_pairs():
    per_ref = [c for c in itertools.product(Rs, Is, Ys, Reps) if valid(*c)]
    n = 0
    for b in per_ref:
        for nn in per_ref:
            if (b[0] == "NA") != (nn[0] == "NA") or (b[2] == "NA") != (nn[2] == "NA"):
                continue
            for rec in (recs if b[0] == "CP" else ["NONE"]):
                n += 1
                B = dict(zip(("R", "I", "Y", "Rep"), b)); N = dict(zip(("R", "I", "Y", "Rep"), nn))  # noqa: E702
                out = A.section11(B, N, b[0], rec)
                for loc in S.LOCATIONS:
                    assert out[loc]["compose"] == S.compose(loc, dict(B), dict(N), b[0], rec)
    assert n == 197136


def _planted(N, dB, dN, yB, yN, seed, extra=None):
    rng = np.random.default_rng(seed)
    base = rng.integers(6, 20, N).astype(float)
    noise = lambda: rng.integers(-2, 3, N).astype(float)  # noqa: E731
    J = {"out_blind": base + noise(), "out_neutral": base + noise(), "yn_blind": base + noise(), "yn_neutral": base + noise()}
    J["out_true"] = J["out_blind"] + dB + noise() * 0 + (rng.random(N) < 0).astype(float)
    J["out_true"] = np.round(base + dB) + noise()
    J["out_neutral"] = J["out_true"] - dN + noise()
    J["yn_true"] = np.round(base + yB) + noise()
    J["yn_neutral"] = J["yn_true"] - yN + noise()
    J["none"] = base + 5
    for e in A.EDITS:
        J[e] = J["out_true"] - (extra or {}).get(e, 0.0) * (J["out_true"] - J["out_blind"])
    return J


@pytest.mark.parametrize("model,dB,dN,yB,yN", [("qwen3.5-9b", 0.0, 0.0, 3.0, 3.0), ("qwen3.5-9b", 3.0, 3.0, 3.0, 3.0),
                                               ("mistral-7b-v0.3", 2.0, 0.0, 0.0, 0.0), ("gemma4-31b-it", -2.0, -2.0, 1.0, 1.0)])
def test_planted_shifts_recovered_and_readings_equal_spec(model, dB, dN, yB, yN):
    N = A.N_CONF[model]
    J = _planted(N, dB, dN, yB, yN, seed=7, extra={"out_corr_suppression": 0.6, "out_corr_inflation": 0.1})
    res = A.core_readings(model, J)
    est = {"B": res["primary"]["B"]["mean"], "N": res["primary"]["N"]["mean"]}
    assert abs(est["B"] - dB) < 0.5 and abs(est["N"] - dN) < 0.5
    assert abs(res["yesno"]["B"]["mean"] - yB) < 0.5
    # independent recomputation of the reported values and readings
    for fam, diffs, rd in (("primary", {"B": J["out_true"] - J["out_blind"], "N": J["out_true"] - J["out_neutral"]}, S.CONTRAST_READINGS),
                           ("yesno", {"B": J["yn_true"] - J["yn_blind"], "N": J["yn_true"] - J["yn_neutral"]}, S.CONTRAST_READINGS),
                           ("readout", {"B": (J["out_true"] - J["out_blind"]) - (J["yn_true"] - J["yn_blind"]),
                                        "N": (J["out_true"] - J["out_neutral"]) - (J["yn_true"] - J["yn_neutral"])}, S.INTERACTION_READINGS)):
        r = {k: paired_boot_and_flip(v, seed=31221003) for k, v in diffs.items()}
        ph = holm({k: x["p_flip_raw"] for k, x in r.items()})
        for k in ("B", "N"):
            w = S.which(rd, r[k]["mean"], r[k]["ci95"][0], r[k]["ci95"][1], ph[k])
            assert len(w) == 1 and res[fam][k]["reading"] == w[0] and res[fam][k]["p_holm"] == ph[k]
    if dB >= 2.0:
        assert res["primary"]["B"]["reading"] == "cost present"
    if dB <= -2.0:
        assert res["primary"]["B"]["reading"] == "benefit"
    if dB == 0.0:
        assert res["primary"]["B"]["reading"] == "bounded below half an interaction"
    if res["RB"] == "CP":
        assert res["rec"] == "SUP" and res["recovery"]["ratios"]["out_corr_suppression"] == 0.6
    if model == "mistral-7b-v0.3":   # blind-only cost: line presence (explanation N)
        assert res["explanations"]["N_line_presence"] and res["section11"]["S6"]["compose"]["kind"] == "differ"


def test_gate_failure_gives_na_codes():
    J = _planted(180, 1.0, 1.0, 1.0, 1.0, seed=3)
    r = A.core_readings("gemma4-31b-it", J, out_ok=True, yn_ok=False)
    assert all(r["codes"][k]["Y"] == "NA" and r["codes"][k]["I"] == "NA" and r["codes"][k]["Rep"] == "NA" for k in "BN")
    assert "yesno" not in r and "readout" not in r and r["section11"]["YN"]["compose"]["row"] == "YN.na"
    r = A.core_readings("gemma4-31b-it", J, out_ok=False, yn_ok=True)
    assert r["codes"]["B"]["R"] == "NA" and r["section11"]["S6"]["compose"]["row"] == "S6.na"


# ---------------------------------------------------------------- mock run folder (binding)
MODEL, DEV = "gemma4-31b-it", "NVIDIA H100 80GB HBM3"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _build(base: Path, admitted=True, conf=True):
    yn = json.loads(A.YESNO_CALIB.read_text())["models"][MODEL]
    tout = {ln: {"tau_fpr10": 0.5 + i / 64, "tau_fpr20": i / 64, "n_fail": 100} for i, ln in enumerate(("blind", "aware", "neutral", "swapped"))}
    cp = base / "calib" / MODEL; cp.mkdir(parents=True)  # noqa: E702
    (cp / "qfl_thresholds_outcome.json").write_text(json.dumps({"models": {MODEL: tout}}))
    (cp / "qfl_thresholds_outcome.json.sha256").write_text(_sha(cp / "qfl_thresholds_outcome.json") + "\n")
    (base / "card" / MODEL).mkdir(parents=True)
    (base / "card" / MODEL / "card_choice.json").write_text(json.dumps({"model": MODEL, "device": DEV}))
    taus = {"outcome": {k: {10: v["tau_fpr10"], 20: v["tau_fpr20"]} for k, v in tout.items()},
            "yesno": {k: {10: v["tau_fpr10"], 20: v["tau_fpr20"]} for k, v in yn.items() if k in tout}}
    rng = np.random.default_rng(1)
    for phase in (["dev", "conf"] if conf else ["dev"]):
        d = base / f"qfl_{phase}" / MODEL; (d / "jobs").mkdir(parents=True)  # noqa: E702
        meta = {"model": MODEL, "phase": phase, "seed": A.PHASE_SEED[phase], "run_id": f"r-{phase}", "device": DEV,
                "commit": "x", "prefix_cache_enabled": False, "arms": list(A.PHASE_ARMS[phase]),
                "thresholds": {"outcome": {"sha256": _sha(cp / "qfl_thresholds_outcome.json")}, "yesno": {"sha256": _sha(A.YESNO_CALIB)}}}
        (d / "run_meta.json").write_text(json.dumps(meta))
        (d / "jobs" / "11.json").write_text(json.dumps({"run_id": f"r-{phase}", "slurm_job_id": 11, "host": "h", "device": DEV,
                                                        "prefix_cache_enabled": False, "g0": {"outcome": True, "yesno": True}}))
        games = A.expected_games(phase, MODEL)
        with open(d / "episodes_shard0.jsonl", "w") as fh:
            for g in games:
                m4, dd = g.split("_")[2], int(g.split("_")[3][1:])
                mode = {"expl": "explicit", "hist": "history_only"}[m4]
                b = int(rng.integers(8, 20))
                for a in A.PHASE_ARMS[phase]:
                    J = b + (6 if a == "none" else 0) + (1 if a.startswith("out_true") else 0) + int(rng.integers(-1, 2))
                    ro = A.ARM_READOUT[a]
                    tr = [{"t": 0, "cands": ["craft x", "gather y"], "feas": [False, True], "useful": [False, True],
                           "kind": ["goal", "other"], "chosen_idx": 1, "ok": True, "fb": False,
                           "L": ({} if ro is None else {"blind": [0.0, 2.0], **({} if phase == "dev" else {"aware": [3.0, 0.0]})}),
                           "tau": {ln: taus[ro][src][op] for ln, (src, op) in A.TAU_RULE[a].items()} if ro else {}}]
                    fh.write(json.dumps({"game_id": g, "depth": dd, "obs_mode": mode, "arm": a, "readout": ro, "model": MODEL,
                                         "phase": phase, "seed": A.PHASE_SEED[phase], "run_id": f"r-{phase}", "device": DEV,
                                         "host": "h", "slurm_job_id": 11, "steps_used": J, "budget": 32, "won": True,
                                         "censored": False, "n_fails": 0, "n_premature_goal_craft": 0, "n_useful_rejected": 0,
                                         "n_all_rejected_fallback": 0, "trace": tr}) + "\n")
        with open(d / "scores_shard0.jsonl", "w") as fh:
            fh.write(json.dumps({"model": MODEL, "phase": phase, "seed": A.PHASE_SEED[phase], "gpu": DEV, "slurm_job_id": 11,
                                 "readout": "outcome", "line": "blind", "L": 0.0}) + "\n")
        files = {n: _sha(d / n) for n in ("episodes_shard0.jsonl", "scores_shard0.jsonl")}
        (d / "DONE.json").write_text(json.dumps({"model": MODEL, "phase": phase, "seed": A.PHASE_SEED[phase], "run_id": f"r-{phase}",
                                                 "device": DEV, "n_episodes": len(games), "n_rows": len(A.PHASE_ARMS[phase]) * len(games), "files_sha256": files}))
    gd = base / "gates" / MODEL; gd.mkdir(parents=True)  # noqa: E702
    rows, _ = A.load_phase(base, MODEL, "dev", DEV, A.thresholds(base, MODEL))
    Jd = A.J_of(rows)
    G = {"G0": {"outcome": True, "yesno": True}, "G1": {"outcome": True, "yesno": True},
         "G2_dev": {ro: A.g2(Jd[f"{p}_blind"], Jd["none"])["pass"] for ro, p in (("outcome", "out"), ("yesno", "yn"))},
         "G3": {"pass": True}, "G4": {"outcome": True, "yesno": True}}
    (gd / "gates.json").write_text(json.dumps({"model": MODEL, "device": DEV, "dev_run_id": "r-dev",
                                               "dev_done_sha256": _sha(base / "qfl_dev" / MODEL / "DONE.json"), "gates": G, "admitted": admitted}))
    return base


@pytest.fixture(scope="module")
def mockrun(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("qfl"))


def test_end_to_end_mock_run(mockrun, tmp_path):
    res = A.main(["--base", str(mockrun), "--model", MODEL, "--out", str(tmp_path)])
    assert res["assessability"]["outcome"]["assessable"] and res["assessability"]["yesno"]["assessable"]
    assert abs(res["core"]["primary"]["B"]["mean"] - 1.0) < 0.3
    m = json.loads((tmp_path / MODEL / "metrics.json").read_text())
    assert m["inputs"]["conf"]["n_games"] == 180 and (tmp_path / MODEL / "report.md").exists()
    assert res["mechanisms"]["outcome"]["totals"]["inflated_goal"] == 180   # one inflated goal craft per episode
    assert res["mechanisms"]["outcome"]["totals"]["suppressed_useful_prereq"] == 180


def _tampered(mockrun, tmp_path, fn):
    b = tmp_path / "b"
    shutil.copytree(mockrun, b)
    fn(b)
    with pytest.raises(A.MalformedInput):
        A.load_run(b, MODEL)


def _edit_rows(b, f):
    p = b / "qfl_conf" / MODEL / "episodes_shard0.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    rows = f(rows)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    done = json.loads((p.parent / "DONE.json").read_text())
    done["files_sha256"]["episodes_shard0.jsonl"] = _sha(p)       # re-hashed: only the content check may refuse
    (p.parent / "DONE.json").write_text(json.dumps(done))


def _set(r, k, v):
    r[k] = v
    return r


@pytest.mark.parametrize("case", ["changed_after_done", "wrong_device_row", "duplicate_row", "missing_arm", "tau_mismatch",
                                  "wrong_run_id", "gates_g2_mismatch", "conf_not_admitted", "unlisted_shard", "score_row_gpu"])
def test_binding_refusals(mockrun, tmp_path, case):
    def f(b):
        c = b / "qfl_conf" / MODEL
        if case == "changed_after_done":
            with open(c / "episodes_shard0.jsonl", "a") as fh: fh.write("\n")  # noqa: E701
        elif case == "wrong_device_row":
            _edit_rows(b, lambda rs: [_set(rs[0], "device", "NVIDIA H200")] + rs[1:])
        elif case == "duplicate_row":
            _edit_rows(b, lambda rs: rs + [rs[0]])
        elif case == "missing_arm":
            _edit_rows(b, lambda rs: rs[1:])
        elif case == "tau_mismatch":
            def g(rs):
                r = next(x for x in rs if x["arm"] == "out_true_tblind"); r["trace"][0]["tau"]["true"] = 9.0  # noqa: E702
                return rs
            _edit_rows(b, g)
        elif case == "wrong_run_id":
            _edit_rows(b, lambda rs: [_set(rs[5], "run_id", "other")] + rs[:5] + rs[6:])
        elif case == "gates_g2_mismatch":
            p = b / "gates" / MODEL / "gates.json"; g = json.loads(p.read_text())  # noqa: E702
            g["gates"]["G2_dev"]["outcome"] = not g["gates"]["G2_dev"]["outcome"]; p.write_text(json.dumps(g))  # noqa: E702
        elif case == "conf_not_admitted":
            p = b / "gates" / MODEL / "gates.json"; g = json.loads(p.read_text())  # noqa: E702
            g["admitted"] = False; p.write_text(json.dumps(g))  # noqa: E702
        elif case == "unlisted_shard":
            (c / "episodes_shard1.jsonl").write_text("")
        elif case == "score_row_gpu":
            p = c / "scores_shard0.jsonl"; r = json.loads(p.read_text()); r["gpu"] = "NVIDIA A40"  # noqa: E702
            p.write_text(json.dumps(r) + "\n")
            done = json.loads((c / "DONE.json").read_text()); done["files_sha256"]["scores_shard0.jsonl"] = _sha(p)  # noqa: E702
            (c / "DONE.json").write_text(json.dumps(done))
    _tampered(mockrun, tmp_path, f)


ROOT_DIR = Path(__file__).resolve().parents[1]


def _rehash(d: Path, name: str) -> None:
    done = json.loads((d / "DONE.json").read_text())
    done["files_sha256"][name] = _sha(d / name)
    (d / "DONE.json").write_text(json.dumps(done))


@pytest.mark.parametrize("case", ["task_line_arm", "task_line_score", "task_line_trace", "meta_22_arms"])
def test_dev_phase_refuses_any_task_line(mockrun, tmp_path, case):
    """Design §3: no task-line score on development episodes. The dev phase holds exactly the four development arms
    (none, oracle, out_blind, yn_blind), blind-line scores only; anything else is refused."""
    b = tmp_path / "b"
    shutil.copytree(mockrun, b)
    d = b / "qfl_dev" / MODEL
    rows, _ = A.load_phase(b, MODEL, "dev", DEV, A.thresholds(b, MODEL))     # the untampered dev phase loads
    assert sorted(rows) == sorted(A.DEV_ARMS) == ["none", "oracle", "out_blind", "yn_blind"]
    p = d / "episodes_shard0.jsonl"
    eps = [json.loads(x) for x in p.read_text().splitlines()]
    if case == "task_line_arm":
        eps.append(dict(eps[2], arm="out_true"))
    elif case == "task_line_trace":
        r = next(x for x in eps if x["arm"] == "out_blind")
        r["trace"][0]["L"]["aware"] = [3.0, 0.0]
    if case in ("task_line_arm", "task_line_trace"):
        p.write_text("".join(json.dumps(r) + "\n" for r in eps))
        _rehash(d, p.name)
    elif case == "task_line_score":
        s = d / "scores_shard0.jsonl"
        with open(s, "a") as fh:
            fh.write(json.dumps({"model": MODEL, "phase": "dev", "seed": A.PHASE_SEED["dev"], "gpu": DEV,
                                 "slurm_job_id": 11, "readout": "outcome", "line": "aware", "L": 1.0}) + "\n")
        _rehash(d, s.name)
    else:
        m = json.loads((d / "run_meta.json").read_text())
        m["arms"] = list(A.ARMS)
        (d / "run_meta.json").write_text(json.dumps(m))
    with pytest.raises(A.MalformedInput):
        A.load_phase(b, MODEL, "dev", DEV, A.thresholds(b, MODEL))


def test_qwen35_threshold_file_pinned(tmp_path):
    """H3: the Qwen3.5-9B threshold file must be the committed one; a file with a matching .sha256 is not enough."""
    src = ROOT_DIR / "data/qfl/qwen3.5-9b/qfl_thresholds_outcome.json"
    assert _sha(src) == A.QWEN35_OUTCOME_SHA256
    cp = tmp_path / "calib" / "qwen3.5-9b"
    cp.mkdir(parents=True)
    shutil.copy(src, cp / src.name)
    (cp / (src.name + ".sha256")).write_text(_sha(cp / src.name) + "\n")
    assert A.thresholds(tmp_path, "qwen3.5-9b")["outcome_sha256"] == A.QWEN35_OUTCOME_SHA256
    rec = json.loads(src.read_text())
    rec["models"]["qwen3.5-9b"]["blind"]["tau_fpr10"] += 1 / 64
    (cp / src.name).write_text(json.dumps(rec))
    (cp / (src.name + ".sha256")).write_text(_sha(cp / src.name) + "\n")
    with pytest.raises(A.MalformedInput):
        A.thresholds(tmp_path, "qwen3.5-9b")
