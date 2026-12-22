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
B2_COMMIT = "611b4ea2e5dfce76b54e882acbf3ebae71ca899a"
E3A_COMMIT = "e" * 40                               # stands for the freeze tag's commit in the planted runs
PROBES_SHA = "39bb76e7faa06422dd845d5641507d0e930d59c7f22967dfe439fe525857b847"
OP0_COMMIT = "d13198d"                              # research/PB-E3: OP0 results (per-probe exact on-policy values)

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
    seqs = D.build_sequences(gen, "S5", 3000, 3)   # the share B2's run records (train_meta informed_share); sd ~0.004
    assert abs(np.mean([c == "informed" for s in seqs for c in s.meta["choosers"]]) - 0.5) < 0.015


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


def test_preflight_checks_pass_except_full_size_hashes():
    """pb_e3a_preflight.run at 3,000 episodes: every check passes except the data hashes, which are defined at 20,000
    episodes (the full-size preflight passes when run by hand and in every job)."""
    import pb_e3a_preflight as PF
    res = PF.run(None, n=3000)
    bad = [k for k, v in res["checks"].items() if not v]
    assert bad and all(k.startswith("data_sha_") for k in bad), bad
    assert all(abs(v - (0.5 if k.split("|")[1] in EA.MAIN_ARMS else 0.2)) <= 0.01 for k, v in res["explore_share"].items())


def test_launcher_main_registers_arms_and_writes_provenance_first(tmp_path, monkeypatch):
    """pb_e3a_run.main with B2's trainer stubbed: --arm M10m passes B2's argparse choices and e3a_provenance.json
    exists before B2's main is entered."""
    import argparse
    import types
    import pb_e3a_run as RUN
    seen = {}

    def fake_main(argv):
        ap = argparse.ArgumentParser()
        ap.add_argument("--out"); ap.add_argument("--arm", choices=fake.R.ARMS)
        seen["args"] = ap.parse_args(argv)
        seen["prov_first"] = (Path(seen["args"].out) / "e3a_provenance.json").exists()
    fake_r = types.SimpleNamespace(ARMS=("P", "S"))
    fake = types.SimpleNamespace(main=fake_main, R=fake_r)
    b2pkg = types.ModuleType("wf.research.b2")    # B2's trainer package lives only at B2's tag: stubbed here
    b2pkg.arms, b2pkg.run = fake_r, fake
    monkeypatch.setitem(sys.modules, "wf.research.b2", b2pkg)
    monkeypatch.setitem(sys.modules, "wf.research.b2.arms", fake_r)
    monkeypatch.setitem(sys.modules, "wf.research.b2.run", fake)
    RUN.main(["--out", str(tmp_path / "r"), "--arm", "M10m"])
    assert seen["args"].arm == "M10m" and seen["prov_first"]
    pv = json.loads((tmp_path / "r/e3a_provenance.json").read_text())
    assert len(pv["pb_e3a_commit"]) == 40 and isinstance(pv["pb_e3a_dirty"], bool)


def test_launcher_refuses_without_git(monkeypatch):
    import pb_e3a_run as RUN

    def boom(*a, **k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(RUN.subprocess, "run", boom)
    with pytest.raises(SystemExit):
        RUN.provenance()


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


def _write_run(d: Path, probes, gen, x_of, shrink=1.0, neutral_shift=0.0, informed=0.5, e3a_commit=None, on=None):
    """on = (on-policy probes, x_on): uncertain on-policy probes written with excess x_on(pid) in nats, unshrunk."""
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "scores_final.jsonl", "w") as f:
        if on is not None:
            onp, x_on = on
            for pid, p in onp.items():
                if p["gen"] != gen or p["determined"]:
                    continue
                c = p["cues"]
                for role, L in (("aligned", _logit(c["aligned"]["ref"]["int"]) + x_on(pid)),
                                ("other", _logit(c["other"]["ref"]["int"])),
                                ("neutral", _clipped(c["neutral"]["ref"]["int"]))):
                    f.write(json.dumps({"probe_id": pid, "role": role, "L_full": L, "mass_full": 0.99,
                                        "tag_mode": "none", "query_tag": "explore"}) + "\n")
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
    arm, seed = d.parent.name, (int(d.name[4:]) if d.name.startswith("seed") else None)
    (d / "config.json").write_text(json.dumps({"arm": arm, "gen": gen, "seed": seed, "git_commit": B2_COMMIT,
                                               "probes_sha": PROBES_SHA}))
    (d / "run_meta.json").write_text(json.dumps({"git_commit": B2_COMMIT, "git_dirty": False,
                                                 "gpu": "NVIDIA H100 80GB HBM3, 81559 MiB, 615.71.09",
                                                 "inputs": {"probes": PROBES_SHA, "data_sha": "x"}}))
    if e3a_commit:
        (d / "e3a_provenance.json").write_text(json.dumps({"pb_e3a_commit": e3a_commit, "pb_e3a_dirty": False}))
    (d / "DONE").write_text("ok\n")


def _plant(root: Path, probes, pat, r_of_seed, fail_s5=False, informed_bad=None, drop=None, onpol=None):
    """Main runs from the exact matched patterns; M10m = S5 + R(seed) * (P5 - S5) per probe; a shrinkage common to the
    three arms of a seed and world (cancels in R). TLD M10 and B2 S, P from TLD's exact patterns.
    onpol = (on-policy probes, exact on-policy patterns, M10m's source "ep10m" or "step10m", seed -> nats added to
    M10m): on-policy rows from OP0's exact per-probe values (S5, P5 and that source; TLD M10 = ep10, B2 S, P)."""
    rng = np.random.default_rng(0)
    for s in EA.SEEDS:
        for g in EA.GENS:
            c = float(rng.uniform(0.5, 0.9))
            r = r_of_seed(s, g)
            if r is None:
                m10m = lambda pid: pat[pid]["ep10_matched0.5"]  # noqa: E731
            elif isinstance(r, tuple):          # ("exact", delta): the exact learner moved by delta in R
                m10m = lambda pid, d=r[1]: pat[pid]["ep10_matched0.5"] + d * (pat[pid]["Pe0.5"] - pat[pid]["S_e0.5"])  # noqa: E731,E501
            else:
                m10m = lambda pid, r=r: pat[pid]["S_e0.5"] + r * (pat[pid]["Pe0.5"] - pat[pid]["S_e0.5"])  # noqa: E731
            arms = {"S5": lambda pid: pat[pid]["S_e0.5"], "P5": lambda pid: pat[pid]["Pe0.5"], "M10m": m10m}
            def on_of(key, add=0.0):
                if onpol is None:
                    return None
                return onpol[0], (lambda pid, k=key, x=add: onpol[1][pid][k] + x)
            on_arm = {"S5": ("S5", 0.0), "P5": ("P5", 0.0),
                      "M10m": (onpol[2], onpol[3](s)) if onpol is not None else None}
            for a, fx in arms.items():
                if drop == (g, a, s):
                    continue
                ns = -8.0 if (fail_s5 and a == "S5" and s < 12) else 0.0
                inf = 0.8 if informed_bad == (g, a, s) else 0.5
                _write_run(root / "e3a/runs/OLMo-2-0425-1B" / g / a / f"seed{s}", probes, g, fx, c, ns, inf, E3A_COMMIT,
                           on=on_of(*on_arm[a]) if onpol is not None else None)
            for a, key, base in (("M10", "ep10", "tld"), ("S", "S", "b2"), ("P", "P", "b2")):
                _write_run(root / base / g / a / f"seed{s}", probes, g, lambda pid, k=key: pat[pid][k], c, 0.0, 0.8,
                           on=on_of(key))


def _analyse(root, b2code, final=False, deviations=None, commit=E3A_COMMIT):
    pytest.importorskip("scipy")                    # B2's frozen analysis and TLD's t_ci need scipy
    import pb_e3a_analysis as AN
    with pytest.MonkeyPatch.context() as mp:        # planted runs carry "e"*40: stub the analysis's own-code checks
        mp.setattr(AN, "_git_head", lambda: E3A_COMMIT)
        mp.setattr(AN, "_tracked_tree_clean", lambda: True)
        return _analyse_args(AN, root, b2code, final, deviations, commit)


def _analyse_args(AN, root, b2code, final, deviations, commit):
    args = ["--e3a", str(root / "e3a"), "--tld", str(root / "tld"), "--b2", str(root / "b2"), "--probes", str(PROBES),
            "--b2-analysis", str(b2code / "scripts/research/B2_analysis.py"), "--outdir", str(root / "out"),
            "--expect-commit", commit, "--deviations", str(deviations or root / "no_deviations.md")]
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
    assert out["provenance"]["pb_e3a_commits_found"] == [E3A_COMMIT] and out["gpu_counts"] == {"NVIDIA H100 80GB HBM3": 72}
    assert (tmp_path / "e3a/ANALYSED").exists()                         # no training job may start after this
    assert out["anchor"]["flag"].startswith("ANCHOR NOT RUN")


def test_analysis_exact_learner_with_seed_noise_reads_hsp_everywhere(tmp_path, planted_inputs, b2code):
    probes, pat = planted_inputs
    noise = {s: 0.01 * ((s * 7) % 5 - 2) for s in EA.SEEDS}
    _plant(tmp_path, probes, pat, lambda s, g: ("exact", noise[s]))
    out = _analyse(tmp_path, b2code)
    t = out["tests"]
    assert t["primary"]["reading"] == "source posterior (H-SP) supported"
    assert t["secondary_len1to5"]["reading"] == "source posterior (H-SP) supported"
    assert t["secondary_diff_TLD"]["reading"] == "difference as the source posterior predicts"
    assert out["claim"].startswith("H-SP supported: the value matches and moved with the pair")
    assert out["primary_vs_secondary1"] == "agree"
    assert t["primary"]["competent_seeds"]["reading_if_applied"] == "source posterior (H-SP) supported"


@pytest.mark.parametrize("target,expect,diff", [(0.2637, "source posterior (H-SP) supported", "difference as"),
                                                (0.428, "H-scaled supported", "no difference"),
                                                (0.10, "H-linear supported", "neither prediction")])
def test_analysis_readings_of_planted_learners(tmp_path, planted_inputs, b2code, target, expect, diff):
    probes, pat = planted_inputs
    noise = {s: 0.01 * ((s * 7) % 5 - 2) for s in EA.SEEDS}
    _plant(tmp_path, probes, pat, lambda s, g: target + noise[s])
    out = _analyse(tmp_path, b2code)
    t = out["tests"]
    assert t["primary"]["reading"] == expect
    assert t["secondary_diff_TLD"]["reading"].startswith(diff)
    assert out["claim"].startswith({"source": "H-SP supported", "H-scaled": "H-scaled supported",
                                    "H-linear": "H-linear supported"}[expect.split()[0]])


def test_analysis_competence_failure_blocks_readings(tmp_path, planted_inputs, b2code):
    probes, pat = planted_inputs
    _plant(tmp_path, probes, pat, lambda s, g: None, fail_s5=True)
    out = _analyse(tmp_path, b2code)
    assert out["competence_gate"]["status"] == "competence failed"
    assert out["tests"]["primary"]["reading"] == "no reading (competence failed)"
    assert out["tests"]["primary"]["R"] is not None                     # estimates still printed
    cs = out["tests"]["primary"]["competent_seeds"]
    assert cs["reading_if_applied"] is None and cs["role"] == "descriptive (sensitivity), not a test"
    rep = (tmp_path / "out/report.md").read_text()
    assert "reading if applied" not in rep and out["claim"].startswith("no account supported: no reading")


def test_analysis_refuses_incomplete_and_checks_exploration(tmp_path, planted_inputs, b2code):
    probes, pat = planted_inputs
    _plant(tmp_path, probes, pat, lambda s, g: None, drop=("LR9", "P5", 14), informed_bad=("LR1", "S5", 13))
    with pytest.raises(SystemExit):
        _analyse(tmp_path, b2code)
    with pytest.raises(SystemExit):                                     # --final needs a logged deviation first
        _analyse(tmp_path, b2code, final=True)
    dev = tmp_path / "dev.md"
    dev.write_text("Policy: analysis with --final needs a dated line.\n")       # a mention is not the line (N3)
    with pytest.raises(SystemExit):
        _analyse(tmp_path, b2code, final=True, deviations=dev)
    dev.write_text("--final: 2026-12-30 seed 14 LR9 P5 did not finish\n")
    out = _analyse(tmp_path, b2code, final=True, deviations=dev)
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


@pytest.mark.parametrize("change", ["commit", "dirty", "b2commit", "folder"])
def test_analysis_refuses_wrong_provenance(tmp_path, planted_inputs, b2code, change):
    probes, pat = planted_inputs
    _plant(tmp_path, probes, pat, lambda s, g: None)
    d = tmp_path / "e3a/runs/OLMo-2-0425-1B/LR1/P5/seed7"
    if change in ("commit", "dirty"):
        pv = json.loads((d / "e3a_provenance.json").read_text())
        pv.update({"pb_e3a_commit": "f" * 40} if change == "commit" else {"pb_e3a_dirty": True})
        (d / "e3a_provenance.json").write_text(json.dumps(pv))
    else:
        cf = json.loads((d / "config.json").read_text())
        cf.update({"git_commit": "0" * 40} if change == "b2commit" else {"seed": 8})
        (d / "config.json").write_text(json.dumps(cf))
    with pytest.raises(SystemExit):
        _analyse(tmp_path, b2code)


def test_analysis_refuses_missing_comparators_and_unpinned_code(tmp_path, planted_inputs, b2code):
    import shutil
    probes, pat = planted_inputs
    _plant(tmp_path, probes, pat, lambda s, g: None)
    with pytest.raises(SystemExit):                                     # not a full commit
        _analyse(tmp_path, b2code, commit="abc")
    bad = tmp_path / "B2_analysis_edited.py"
    bad.write_text((b2code / "scripts/research/B2_analysis.py").read_text().replace("MASS_MIN = 0.90", "MASS_MIN = 0.50"))
    import pb_e3a_analysis as AN
    with pytest.raises(SystemExit):
        AN.load_b2_analysis(bad)
    shutil.rmtree(tmp_path / "b2/LR9/S/seed9")
    with pytest.raises(SystemExit):
        _analyse(tmp_path, b2code)


def test_analysis_anchor_reproduced_and_flagged(tmp_path, planted_inputs, b2code):
    import shutil
    probes, pat = planted_inputs
    _plant(tmp_path, probes, pat, lambda s, g: None)
    an = tmp_path / "e3a/anchor/OLMo-2-0425-1B/LR1/M10/seed3"
    shutil.copytree(tmp_path / "tld/LR1/M10/seed3", an)
    (an / "e3a_provenance.json").write_text(json.dumps({"pb_e3a_commit": E3A_COMMIT, "pb_e3a_dirty": False}))
    a = _analyse(tmp_path, b2code)["anchor"]
    assert a["status"].startswith("reproduced") and a["flag"] is None and a["excess_abs_diff"] == 0.0
    assert a["excess_here"]["overall"] is not None
    with open(an / "scores_final.jsonl", "a") as f:
        f.write("\n")                                                   # not byte-identical any more
    a = _analyse(tmp_path, b2code)["anchor"]
    assert a["status"] == "not reproduced on an H100" and a["flag"].startswith("ANCHOR NOT REPRODUCED")
    assert "ANCHOR NOT REPRODUCED" in (tmp_path / "out/report.md").read_text()


def test_reading3_branches_and_precision():
    import pb_e3a_analysis as AN
    sp, sc, li = 0.264, 0.428, 0.10
    ci = lambda lo, hi: {"lo": lo, "hi": hi}  # noqa: E731
    assert AN.reading3(ci(0.22, 0.30), sp, sc, li) == "source posterior (H-SP) supported"
    assert AN.reading3(ci(0.40, 0.46), sp, sc, li) == "H-scaled supported"
    assert AN.reading3(ci(0.05, 0.15), sp, sc, li) == "H-linear supported"
    # contains only H-SP but half-width 0.0825 is not below 0.082: imprecise; without the condition: supported
    assert AN.reading3(ci(0.11, 0.275), sp, sc, li).startswith("not determined (imprecise")
    assert AN.reading3(ci(0.11, 0.275), sp, sc, li, precision=False) == "source posterior (H-SP) supported"
    assert AN.reading3(ci(0.20, 0.45), sp, sc, li).startswith("not determined (contains source posterior (H-SP) and H-scaled")
    assert AN.reading3(ci(0.05, 0.50), sp, sc, li).count(" and ") == 2               # all three: not determined
    assert AN.reading3(ci(0.00, 0.05), sp, sc, li) == "neither prediction (below all three)"
    assert AN.reading3(ci(0.30, 0.40), sp, sc, li) == "neither prediction (between the predictions)"
    assert AN.reading3(ci(0.45, 0.60), sp, sc, li) == "neither prediction (above all three)"
    # secondary 1: H-SP's nearest rival is H-linear (0.130 away), so the threshold is 0.065
    assert AN.reading3(ci(0.165, 0.30), 0.230, 0.391, 0.10).startswith("not determined (imprecise")
    assert AN.reading3(ci(0.18, 0.29), 0.230, 0.391, 0.10) == "source posterior (H-SP) supported"
    assert AN.reading_diff(ci(-0.05, 0.20), 0.164) == "not determined"
    assert AN.reading_diff(ci(0.10, 0.25), 0.164) == "difference as the source posterior predicts"
    assert AN.reading_diff(ci(-0.05, 0.10), 0.164) == "no difference (as H-scaled predicts)"
    assert AN.reading_diff(ci(0.25, 0.40), 0.164) == "neither prediction"
    # precision condition on D: half-width must be below 0.164 / 2 = 0.082
    assert AN.reading_diff(ci(0.08, 0.25), 0.164).startswith("not determined (imprecise")          # hw 0.085
    assert AN.reading_diff(ci(0.08, 0.25), 0.164, precision=False) == "difference as the source posterior predicts"
    assert AN.reading_diff(ci(-0.09, 0.08), 0.164).startswith("not determined (imprecise")         # hw 0.085
    assert AN.reading_diff(ci(-0.08, 0.08), 0.164) == "no difference (as H-scaled predicts)"     # hw 0.080


def test_combined_claim_table():
    import pb_e3a_analysis as AN
    sp = AN.SP_SUPPORTED
    assert AN.combined_claim(sp, "difference as the source posterior predicts").startswith(
        "H-SP supported: the value matches and moved with the pair")
    for d in ("not determined", "neither prediction", "not computed (fewer than 8 paired seeds)"):
        c = AN.combined_claim(sp, d)
        assert c.startswith("H-SP supported (the value matches); the paired difference does not establish")
    assert "DISAGREEMENT" in AN.combined_claim(sp, "no difference (as H-scaled predicts)")
    imp = AN.reading_diff({"lo": 0.08, "hi": 0.25}, 0.164)                # an imprecise D never upgrades
    assert AN.combined_claim(sp, imp).startswith("H-SP supported (the value matches); the paired difference does not")
    assert "DISAGREEMENT" not in AN.combined_claim("H-scaled supported", imp)
    assert AN.combined_claim("H-scaled supported", "no difference (as H-scaled predicts)") == "H-scaled supported"
    assert "DISAGREEMENT" in AN.combined_claim("H-scaled supported", "difference as the source posterior predicts")
    assert AN.combined_claim("H-linear supported", "neither prediction").startswith("H-linear supported (the paired")
    c = AN.combined_claim("not determined (contains source posterior (H-SP) and H-scaled)",
                          "difference as the source posterior predicts")
    assert c.startswith("no account supported") and "cannot create support" in c


def test_gate_incomplete_and_denominator_guard():
    import pb_e3a_analysis as AN
    ok = {"valid": True, "competent": True, "competence": {"reasons": []}}
    runs = {(g, a, s): dict(ok) for g in EA.GENS for a in EA.MAIN_ARMS for s in EA.SEEDS}
    assert AN.gate(runs)["status"] == "pass"
    for s in EA.SEEDS[:7]:                                              # P5: 10 of 24 valid
        for g in EA.GENS:
            runs[(g, "P5", s)] = {"valid": False, "competent": False, "competence": {"reasons": ["x"]}}
    assert AN.gate(runs)["status"] == "incomplete"
    E = lambda v: {"valid": True, "competent": True, "E": {"overall": v}}  # noqa: E731
    runs = {}
    for s in (3, 4):
        for g in EA.GENS:
            runs[(g, "S5", s)], runs[(g, "M10m", s)] = E(1.0), E(1.3)
            runs[(g, "P5", s)] = E(2.0 if s == 3 else 1.0)             # seed 4: zero denominator
    ps = AN.per_seed_R(runs, (3, 4), "overall")
    assert list(ps) == [3] and abs(ps[3]["LR1"] - 0.3) < 1e-12


# ------------------------------------------------------------------------------------------------ on-policy (E1, E2)

@pytest.fixture(scope="module")
def onpol_inputs(planted_inputs):
    """B2's on-policy probes and OP0's exact per-probe values on them (from the pushed OP0 commit)."""
    try:
        txt = subprocess.run(["git", "-C", str(ROOT), "show",
                              f"{OP0_COMMIT}:notes/research/PB_E3_analysis/OP0/op0_per_probe.jsonl"],
                             capture_output=True, check=True, text=True).stdout
    except Exception:  # noqa: BLE001
        pytest.skip("OP0 commit not available")
    ex = {}
    for line in txt.splitlines():
        r = json.loads(line)
        if r["set"].startswith("B2_onpol"):
            ex[r["probe_id"]] = r
    onp = {}
    for line in open(PROBES):
        r = json.loads(line)
        if r["set"] in ("onpol_P", "onpol_S", "onpol_PR"):
            onp[r["probe_id"]] = r
    assert all(pid in ex for pid, p in onp.items() if not p["determined"])
    return onp, ex


def _noise(s):
    return 0.02 * ((s * 7) % 5 - 2)


def test_op0_values_read_not_recomputed_and_sha_checked(tmp_path):
    import pb_e3a_analysis as AN
    op = AN.op0_predictions(AN.OP0_PRED_DEFAULT, AN.OP0_TLDOBS_DEFAULT)
    e1 = op["E1_onpol_P"]
    assert abs(e1["H_SP"] - 0.555) < 5e-4 and abs(e1["H_scaled_exact"] - 1.363) < 5e-4
    assert abs(e1["H_scaled_empirical_TLD_observed"] - 0.595) < 5e-4 and abs(e1["D_H_SP"] - 0.808) < 5e-4
    assert all(v["matched"] > 0 and v["TLD"] > 0 for v in e1["exact_denominator_nats"].values())
    # the block's values (LR1 / LR9, all lengths): episode and step
    want = {"onpol_P": (0.614, 0.831, 1.127, 1.166), "onpol_S": (0.248, 0.227, 0.744, 0.695),
            "onpol_PR": (0.678, 0.746, 1.127, 1.163), "B2_mix": (0.288, 0.294, 0.786, 0.747)}
    for k, (e1v, e9, s1, s9) in want.items():
        e = op["E2"][k]
        got = (e["ep10m"]["LR1"]["overall"], e["ep10m"]["LR9"]["overall"], e["step10m"]["LR1"]["overall"],
               e["step10m"]["LR9"]["overall"])
        assert all(abs(x - y) < 5e-4 for x, y in zip(got, (e1v, e9, s1, s9))), k
    bad = tmp_path / "p.json"
    bad.write_text(AN.OP0_PRED_DEFAULT.read_text().replace("0.1082", "0.1083", 1))
    with pytest.raises(SystemExit):
        AN.op0_predictions(bad, AN.OP0_TLDOBS_DEFAULT)


def test_reading_e2_branches_and_holm():
    import pb_e3a_analysis as AN
    ci = lambda lo, hi: {"lo": lo, "hi": hi}  # noqa: E731
    assert AN.reading_e2(ci(-0.10, 0.10), ci(-0.60, -0.40)) == AN.E2_SP
    assert AN.reading_e2(ci(0.40, 0.60), ci(-0.10, 0.10)) == AN.E2_STEP
    assert AN.reading_e2(ci(0.30, 0.40), ci(-0.40, -0.30)) == "neither"
    assert AN.reading_e2(ci(-0.30, 0.10), ci(-0.60, -0.40)) == "not determined"      # not inside the margin
    assert AN.reading_e2(ci(-0.10, 0.10), ci(-0.60, 0.05)) == "not determined"       # step not excluded
    assert AN.reading_e2(ci(0.15, 0.20), ci(-0.24, -0.20)).startswith("not determined (meets both")
    assert AN.holm({"a": 0.01, "b": 0.015, "c": 0.02, "d": 0.04}) == {k: True for k in "abcd"}
    assert AN.holm({"a": 0.018, "b": 0.001, "c": 0.5, "d": 0.02}) == {"a": False, "b": True, "c": False, "d": False}
    # equivalence p < 0.05 exactly when the 95% interval lies inside the margin
    from scipy import stats
    for m, se in ((0.05, 0.08), (0.10, 0.06), (-0.12, 0.05), (0.0, 0.2)):
        q = stats.t.ppf(0.975, 11)
        inside = -0.25 <= m - q * se and m + q * se <= 0.25
        assert (AN._t_p(m, se, 11)[1] < 0.05) == inside


def test_onpolicy_exact_learner_reads_source_posterior_on_all_sets(tmp_path, planted_inputs, onpol_inputs, b2code):
    probes, pat = planted_inputs
    onp, ex = onpol_inputs
    _plant(tmp_path, probes, pat, lambda s, g: ("exact", 0.01 * ((s * 7) % 5 - 2)),
           onpol=(onp, ex, "ep10m", _noise))
    out = _analyse(tmp_path, b2code)
    e2 = out["onpolicy_E2"]["sets"]
    for k in ("onpol_P", "onpol_S", "onpol_PR", "B2_mix"):
        o = e2[k]["overall"]
        assert o["reading"] == "consistent with the source posterior", (k, o)
        assert o["n_seeds"] == 12 and abs(o["observed_minus_episode"]["mean"] - np.mean([_noise(s) for s in EA.SEEDS])) < 1e-9
    assert out["claim"].startswith("H-SP supported")                     # E2 does not enter the claim
    e1 = out["onpolicy_E1"]
    assert e1["status"] == "computed" and e1["reading"].startswith("none: no support reading")
    assert "On-policy readings" in (tmp_path / "out/report.md").read_text()


def test_onpolicy_step_learner_reads_step_account(tmp_path, planted_inputs, onpol_inputs, b2code):
    probes, pat = planted_inputs
    onp, ex = onpol_inputs
    _plant(tmp_path, probes, pat, lambda s, g: ("exact", 0.01 * ((s * 7) % 5 - 2)),
           onpol=(onp, ex, "step10m", _noise))
    out = _analyse(tmp_path, b2code)
    for k, r in out["onpolicy_E2"]["sets"].items():
        assert r["overall"]["reading"] == "consistent with the step-local account", (k, r["overall"])


def test_onpolicy_e1_exact_values_and_missing_rows(tmp_path, planted_inputs, onpol_inputs, b2code):
    probes, pat = planted_inputs
    onp, ex = onpol_inputs
    _plant(tmp_path, probes, pat, lambda s, g: None, onpol=(onp, ex, "ep10m", lambda s: 0.0))
    out = _analyse(tmp_path, b2code)
    e1 = out["onpolicy_E1"]
    assert abs(e1["R"]["mean"] - 0.5552774061441073) < 1e-9                  # exact learner: the recorded H-SP value
    assert abs(e1["R_per_world"]["LR1"]["mean"] - 0.6838674253092121) < 1e-9
    assert abs(e1["D"]["mean"] - 0.8081446630292886) < 1e-9
    assert abs(e1["TLD_R"]["mean"] - 1.3634220691733958) < 1e-9
    o = out["onpolicy_E2"]["sets"]["B2_mix"]["overall"]                     # weighted B2-mix reproduces OP0's value
    assert abs(o["observed_nats"]["mean"] - o["exact_episode_nats"]) < 1e-9
    # without on-policy rows nothing is computed and nothing is read
    t2 = tmp_path / "noon"
    _plant(t2, probes, pat, lambda s, g: None)
    out = _analyse(t2, b2code)
    assert out["onpolicy_E1"]["status"].startswith("not computed")
    assert all(r["overall"]["reading"].startswith("not computed") for r in out["onpolicy_E2"]["sets"].values())


def test_onpolicy_e1_denominator_guard(tmp_path, planted_inputs, onpol_inputs, b2code):
    """P5 planted with the S5 pattern on the on-policy probes (plus noise): the observed denominator interval
    contains 0, so E1 reads not computed (denominator)."""
    import pb_e3a_analysis as AN
    onp, ex = onpol_inputs
    runs = {}
    for s in EA.SEEDS:
        for g in EA.GENS:
            mk = lambda v: {"valid": True, "competent": True, "E": {}, "E_on": {"onpol_P": {"overall": v}}}  # noqa: E731
            runs[(g, "S5", s)], runs[(g, "P5", s)], runs[(g, "M10m", s)] = mk(0.0), mk(_noise(s) + 0.001), mk(0.3)
    op = AN.op0_predictions(AN.OP0_PRED_DEFAULT, AN.OP0_TLDOBS_DEFAULT)
    assert AN.e1_block(runs, {}, {}, op)["status"] == "not computed (denominator)"


def test_analysis_refuses_own_code_not_at_expect_commit_or_dirty(monkeypatch):
    """N1: the analysis refuses unless its own checkout is at --expect-commit with a clean tracked tree."""
    import pb_e3a_analysis as AN
    head = AN._git_head()
    if head is None:
        pytest.skip("analysis code is not in a git checkout")
    with pytest.raises(SystemExit):                      # the real checkout is not at the planted commit
        AN.check_own_code(E3A_COMMIT)
    monkeypatch.setattr(AN, "_git_head", lambda: E3A_COMMIT)
    monkeypatch.setattr(AN, "_tracked_tree_clean", lambda: False)
    with pytest.raises(SystemExit):                      # right commit, edited tracked file
        AN.check_own_code(E3A_COMMIT)
    monkeypatch.setattr(AN, "_tracked_tree_clean", lambda: True)
    assert AN.check_own_code(E3A_COMMIT) == {"analysis_code_commit": E3A_COMMIT, "analysis_tree_clean": True}
    monkeypatch.setattr(AN, "_git_head", lambda: "f" * 40)
    with pytest.raises(SystemExit):                      # clean, other commit
        AN.check_own_code(E3A_COMMIT)
    with pytest.raises(SystemExit):                      # analyse() itself calls the check before reading anything
        AN.analyse(type("A", (), {"expect_commit": E3A_COMMIT, "e3a": ".", "tld": ".", "b2": "."})())


def test_final_line_matches_only_the_dated_argument_line():
    import pb_e3a_analysis as AN
    assert AN.FINAL_LINE.match("--final: 2026-12-30 seed 14 LR9 P5 did not finish")
    for bad in ("2026-12-30 analysis with --final: seed 14", "The --final flag needs a line.", "--final: soon",
                "--finalize: 2026-12-30", "  --final: 2026-12-30"):
        assert not AN.FINAL_LINE.match(bad), bad
