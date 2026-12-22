"""Tests for PB-E3A (notes/research/PB_E3A_design.md): arms, exploration shares, whole-episode mixture, pass-through of
B's and TLD's arms, run list, launcher registration with B2's frozen code, provenance, and the analysis on planted
learners. B2's frozen code is extracted from the repository's tag; the probe file comes from PB_E3_PROBES (default:
the local archive). Tests that need an absent input are skipped."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCR = ROOT / "scripts" / "research"
sys.path.insert(0, str(SCR))

import pb_e3a_arms as EA  # noqa: E402
from wf.research.house import data as D  # noqa: E402

B2_TAG = "research-B2-design-frozen-2026-12-11"
PROBES = Path(os.environ.get("PB_E3_PROBES", str(ROOT.parent / "text-wm-runs-archive/research_2026-12/B2/probes/probes.jsonl")))
PATTERNS = ROOT / "notes/research/PB_E3_analysis/per_probe_patterns.jsonl"
TLD_M10_SHA = "198dc0b5ea0f376bb988ce6cf0757292a5fb47f0b8a3214922cd0bb33ebd9080"

EA.register(D)


@pytest.fixture(scope="session")
def b2code(tmp_path_factory):
    d = tmp_path_factory.mktemp("b2code")
    paths = ["wf/__init__.py", "wf/research/__init__.py", "wf/research/b2", "wf/research/house",
             "scripts/research/B2_analysis.py"]
    try:
        tar = subprocess.run(["git", "-C", str(ROOT), "archive", B2_TAG, *paths], capture_output=True, check=True).stdout
    except Exception:  # noqa: BLE001
        pytest.skip("B2's freeze tag is not available")
    subprocess.run(["tar", "-x", "-C", str(d)], input=tar, check=True)
    return d


def test_local_house_code_is_b2s_frozen(b2code):
    for f in ("wf/research/house/data.py", "wf/research/house/world.py"):
        assert (ROOT / f).read_bytes() == (b2code / f).read_bytes()


def test_register_keeps_b_arms_and_adds_new():
    for a, spec in {"S": ("same", 0.2, "none"), "P": ("priv", 0.2, "none"), "P5": ("priv", 0.5, "none"),
                    "M25": ("mix", 0.2, "mix25"), "M10": ("mix", 0.2, "mix10")}.items():
        assert tuple(D.ARMS[a]) == spec
    assert tuple(D.ARMS["S5"]) == ("same", 0.5, "none") and tuple(D.ARMS["M10m"]) == ("mixm", 0.5, "mixm10")
    EA.register(D)                                   # idempotent: no double wrapping
    assert D.episodes_for_seed.__name__ == "episodes_for_seed" and D._pb_e3a_wrapped


@pytest.mark.parametrize("gen", EA.GENS)
def test_exploration_shares_as_specified(gen):
    n = 2000                                        # 12,000 steps per arm: sd of the share about 0.005
    for arm, target in (("S5", 0.5), ("P5", 0.5), ("M10m", 0.5), ("S", 0.2), ("P", 0.2)):
        el = D.episodes_for_seed(gen, arm, n, 3)
        ch = [s.chooser for ep in el for s in ep.steps]
        assert abs(np.mean([c == "explore" for c in ch]) - target) < 0.02, (arm, gen)
        if arm in EA.MAIN_ARMS:
            assert {ep.eps for ep in el} == {0.5}
    seqs = D.build_sequences(gen, "S5", 300, 3)    # the share B2's run records (train_meta informed_share)
    assert abs(np.mean([c == "informed" for s in seqs for c in s.meta["choosers"]]) - 0.5) < 0.05


@pytest.mark.parametrize("gen", EA.GENS)
def test_mixture_samples_whole_episodes(gen):
    n = 3000
    s5, p5, m = (D.episodes_for_seed(gen, a, n, 4) for a in ("S5", "P5", "M10m"))
    pick = EA.mixture_pick(D, gen, n, 4, 0.10)
    for i, ep in enumerate(m):
        src = p5[i] if pick[i] else s5[i]
        assert ep == src                            # the whole episode of that slot in every field, never a blend
        assert ep.policy == ("priv" if pick[i] else "same")
    assert abs(pick.mean() - 0.10) < 0.02
    tld = D.episodes_for_seed(gen, "M10", n, 4)    # same privileged slots as TLD's M10 of the seed
    assert [i for i, e in enumerate(tld) if e.policy == "priv"] == [i for i in range(n) if pick[i]]
    # common random numbers: tasks and layouts shared with B's S and P of the seed
    s = D.episodes_for_seed(gen, "S", n, 4)
    assert all((a.task, a.layout) == (b.task, b.layout) == (c.task, c.layout) for a, b, c in zip(s5, p5, s))


def test_wrapper_passes_other_arms_through(b2code):
    """Data hashes of B's and TLD's arms built by B2's unpatched frozen code equal those built through the wrapper."""
    arms = ("S", "P", "P5", "M25", "rand")
    code = ("import json; from wf.research.house import data as D\n"
            f"print(json.dumps({{a+'|'+g: D.sha256_jsonl([[s.text, s.spans] for s in D.build_sequences(g, a, 300, 5)])"
            f" for a in {arms!r} for g in ('LR1', 'LR9')}}))")
    env = dict(os.environ, PYTHONPATH=str(b2code))
    ref = json.loads(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                                    check=True, cwd=str(b2code)).stdout)
    for k, v in ref.items():
        a, g = k.split("|")
        assert D.sha256_jsonl([[s.text, s.spans] for s in D.build_sequences(g, a, 300, 5)]) == v, k


def test_tld_anchor_data_hash_reproduced():
    seqs = D.build_sequences("LR1", "M10", 20000, 3)
    assert D.sha256_jsonl([[s.text, s.spans] for s in seqs]) == TLD_M10_SHA


def test_run_list():
    import pb_e3a_runlist as RL
    rows = RL.rows()
    main = rows[1:]
    assert len(rows) == 73 and len(main) == 72 == 3 * 12 * 2
    assert rows[0][1:5] == (1, 3, "LR1", "M10")
    assert {(r[2], r[3], r[4]) for r in main} == {(s, g, a) for s in EA.SEEDS for g in EA.GENS for a in EA.MAIN_ARMS}
    assert len({r[5] for r in rows}) == 73
    for j in (1, 2, 3):
        assert sum(r[1] == j for r in main) == 24
    seeds_in_order = [r[2] for r in main]
    assert seeds_in_order == sorted(seeds_in_order)                    # whole seeds first
    committed = ROOT / "notes/research/PB_E3A_runlist.tsv"
    lines = ["order\tjob\tseed\tgen\tarm\tdir"] + ["\t".join(map(str, r)) for r in rows]
    assert committed.read_text() == "\n".join(lines) + "\n"


def test_launcher_registers_with_b2_frozen_code(b2code):
    code = (f"import sys; sys.path.insert(0, {str(SCR)!r}); import pb_e3a_arms as EA\n"
            "from wf.research.b2 import arms as R; from wf.research.house import data as D\n"
            "orig = tuple(R.ARMS); EA.register(D, R)\n"
            "assert R.ARMS[:len(orig)] == orig and {'S5', 'P5', 'M10m', 'M05', 'M10'} <= set(R.ARMS)\n"
            "a = R.build_sequences('LR9', 'M10m', 200, 3); b = D.build_sequences('LR9', 'M10m', 200, 3)\n"
            "assert [s.text for s in a] == [s.text for s in b]; print('ok')")
    env = dict(os.environ, PYTHONPATH=str(b2code))
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=str(b2code))
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


def test_provenance_refuses_other_commit(tmp_path):
    import pb_e3a_run as RUN
    RUN.check_provenance(tmp_path / "run", {"pb_e3a_commit": "aaa"})
    RUN.check_provenance(tmp_path / "run", {"pb_e3a_commit": "aaa"})          # same commit: continues
    with pytest.raises(SystemExit):
        RUN.check_provenance(tmp_path / "run", {"pb_e3a_commit": "bbb"})


# ------------------------------------------------------------------------------------------------ analysis

def _logit(p):
    return math.log(p) - math.log1p(-p)


def _clipped(p):
    return _logit(min(max(p, 1e-6), 1 - 1e-6))


@pytest.fixture(scope="module")
def planted_inputs():
    if not PROBES.exists():
        pytest.skip("B2 probe file not available")
    probes = {}
    for line in open(PROBES):
        r = json.loads(line)
        if r["set"] == "int":
            probes[r["probe_id"]] = r
    pat = {}
    for line in open(PATTERNS):
        r = json.loads(line)
        pat[r["probe_id"]] = r
    return probes, pat


def _write_run(d: Path, probes, gen, x_of, shrink=1.0, neutral_shift=0.0, informed=0.5):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "scores_final.jsonl", "w") as f:
        for pid, p in probes.items():
            if p["gen"] != gen:
                continue
            c = p["cues"]
            unsettled = not p["determined"]
            la = (_logit(c["aligned"]["ref"]["int"]) + shrink * x_of(pid)) if unsettled else _clipped(c["aligned"]["ref"]["int"])
            lo = _logit(c["other"]["ref"]["int"]) if unsettled else _clipped(c["other"]["ref"]["int"])
            ln = _clipped(c["neutral"]["ref"]["int"]) + neutral_shift
            for role, L in (("aligned", la), ("other", lo), ("neutral", ln)):
                f.write(json.dumps({"probe_id": pid, "role": role, "L_full": L, "mass_full": 0.99, "tag_mode": "none",
                                    "query_tag": "explore"}) + "\n")
    (d / "train_meta.json").write_text(json.dumps({"informed_share": informed, "data_sha": "x"}))
    (d / "val.json").write_text(json.dumps({"val_loss_per_token": 0.07}))
    (d / "DONE").write_text("ok\n")


def _plant(root: Path, probes, pat, r_of_seed, fail_s5=False, informed_bad=None, drop=None):
    """Main runs from the exact matched patterns; M10m = S5 + R(seed) * (P5 - S5) per probe; a shrinkage common to the
    three arms of a seed and world (cancels in R). TLD M10 and B2 S, P from TLD's exact patterns."""
    rng = np.random.default_rng(0)
    for s in EA.SEEDS:
        for g in EA.GENS:
            c = float(rng.uniform(0.5, 0.9))
            r = r_of_seed(s, g)
            arms = {"S5": lambda pid: pat[pid]["S_e0.5"], "P5": lambda pid: pat[pid]["Pe0.5"],
                    "M10m": (lambda pid: pat[pid]["ep10_matched0.5"]) if r is None else
                    (lambda pid, r=r: pat[pid]["S_e0.5"] + r * (pat[pid]["Pe0.5"] - pat[pid]["S_e0.5"]))}
            for a, fx in arms.items():
                if drop == (g, a, s):
                    continue
                ns = -8.0 if (fail_s5 and a == "S5" and s < 12) else 0.0
                inf = 0.8 if informed_bad == (g, a, s) else 0.5
                _write_run(root / "e3a/runs/OLMo-2-0425-1B" / g / a / f"seed{s}", probes, g, fx, c, ns, inf)
            for a, key, base in (("M10", "ep10", "tld"), ("S", "S", "b2"), ("P", "P", "b2")):
                _write_run(root / base / g / a / f"seed{s}", probes, g, lambda pid, k=key: pat[pid][k], c, 0.0, 0.8)


def _analyse(root, b2code, final=False):
    import pb_e3a_analysis as AN
    args = ["--e3a", str(root / "e3a"), "--tld", str(root / "tld"), "--b2", str(root / "b2"), "--probes", str(PROBES),
            "--b2-analysis", str(b2code / "scripts/research/B2_analysis.py"), "--outdir", str(root / "out")]
    return AN.main(args + (["--final"] if final else []))


def test_analysis_exact_learner_gives_recorded_values(tmp_path, planted_inputs, b2code):
    probes, pat = planted_inputs
    _plant(tmp_path, probes, pat, lambda s, g: None)
    out = _analyse(tmp_path, b2code)
    t = out["tests"]
    assert abs(t["primary"]["R"]["mean"] - 0.26371753219363353) < 1e-9
    assert abs(t["secondary_len1to5"]["R"]["mean"] - 0.23041972009228456) < 1e-9
    assert abs(t["secondary_diff_TLD"]["D"]["mean"] - (0.42790757072417374 - 0.26371753219363353)) < 1e-9
    # (identical seeds give a zero-width interval, so the readings are tested with seed noise below)
    assert out["competence_gate"]["status"] == "pass" and (tmp_path / "out/SHA256SUMS").exists()


@pytest.mark.parametrize("target,expect,diff", [(0.2637, "source posterior (H-SP) supported", "difference as"),
                                                (0.428, "H-scaled supported", "no difference"),
                                                (0.10, "H-linear supported", "neither prediction")])
def test_analysis_readings_of_planted_learners(tmp_path, planted_inputs, b2code, target, expect, diff):
    probes, pat = planted_inputs
    noise = {s: 0.01 * ((s * 7) % 5 - 2) for s in EA.SEEDS}
    _plant(tmp_path, probes, pat, lambda s, g: target + noise[s])
    t = _analyse(tmp_path, b2code)["tests"]
    assert t["primary"]["reading"] == expect
    assert t["secondary_diff_TLD"]["reading"].startswith(diff)


def test_analysis_competence_failure_blocks_readings(tmp_path, planted_inputs, b2code):
    probes, pat = planted_inputs
    _plant(tmp_path, probes, pat, lambda s, g: None, fail_s5=True)
    out = _analyse(tmp_path, b2code)
    assert out["competence_gate"]["status"] == "competence failed"
    assert out["tests"]["primary"]["reading"] == "no reading (competence failed)"
    assert out["tests"]["primary"]["R"] is not None                     # estimates still printed


def test_analysis_refuses_incomplete_and_checks_exploration(tmp_path, planted_inputs, b2code):
    probes, pat = planted_inputs
    _plant(tmp_path, probes, pat, lambda s, g: None, drop=("LR9", "P5", 14), informed_bad=("LR1", "S5", 13))
    with pytest.raises(SystemExit):
        _analyse(tmp_path, b2code)
    out = _analyse(tmp_path, b2code, final=True)
    assert out["tests"]["primary"]["n_seeds"] == 10                     # seed 14 incomplete, seed 13 off-share
    assert "LR1|S5|13" in out["competence_gate"]["invalid_runs"]


def test_excess_by_stratum_equals_tld_run_excess(tmp_path, planted_inputs):
    import pb_e3a_analysis as AN
    from theory_lowdose_analysis import run_excess, unsettled
    probes, pat = planted_inputs
    rng = np.random.default_rng(1)
    noise = {pid: float(rng.normal()) for pid in pat}
    _write_run(tmp_path / "r", probes, "LR1", lambda pid: noise[pid])
    d_int, st = AN.strata_ids(PROBES, probes, "LR1")
    got = AN.excess_by_stratum(AN.read_scores(tmp_path / "r/scores_final.jsonl"), d_int, st)
    full = unsettled(PROBES, "LR1")
    for k in ("overall", "len1to5", "len0", "len3"):
        want = run_excess(tmp_path / "r/scores_final.jsonl", {p: full[p] for p in st[k]})
        assert abs(got[k] - want) < 1e-12, k
