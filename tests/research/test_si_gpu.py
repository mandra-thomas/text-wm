"""CPU tests of the selective-invariance GPU side (SI design v2, section 11): arm plans, training sequences, probe
prompts, tokenization checks, resume, budget guard, gates and analysis on planted scores, the freeze guard and the
submit script. No torch is needed (the runner imports it only inside functions)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from wf.research.si import analysis as AN
from wf.research.si import arms as A
from wf.research.si import data as D
from wf.research.si import items as I
from wf.research.si import metrics as M
from wf.research.si import tokcheck
from wf.research.si import world as W

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "research"))


# ------------------------------------------------------------------------------------------------ arms and data


@pytest.fixture(scope="module")
def episodes():
    eps = I.gen_episodes(W.E1, "same", 0.2, 3000, 4)
    return eps, A.take_steps(eps)


def test_nsel_is_dataset_wide_step_matched_and_mostly_unsettled(episodes):
    eps, steps = episodes
    sel = A.plan_arm("SEL", eps, steps, 4)
    nsel = A.plan_arm("NSEL", eps, steps, 4)
    base = np.mean([f is not None for *_, f in steps])
    assert 0.08 < base < 0.16
    share = A.settled_share(nsel, steps)
    assert share < 0.25, share                       # v1's within-episode draw gave about 0.64 (review C1)
    assert A.settled_share(sel, steps) == 1.0
    # step-matched: same count per step index up to stochastic rounding, so the mean step index is close
    assert abs(len(nsel.touched) - len(sel.touched)) <= 0.05 * len(sel.touched) + 6
    assert abs(np.mean([t[1] for t in nsel.touched]) - np.mean([t[1] for t in sel.touched])) < 0.15
    eps_with_sel = {ei for ei, _ in sel.touched}
    assert len({ei for ei, _ in nsel.touched} - eps_with_sel) > 0.5 * len(nsel.touched)   # drawn from everywhere
    q = A.plan_arm("NSEL@0.25", eps, steps, 4)
    assert abs(len(q.touched) - 0.25 * len(sel.touched)) < 0.1 * len(sel.touched) + 6


def test_copies_redraw_a_different_line_and_dup_keeps_it(episodes):
    eps, steps = episodes
    sel = A.plan_arm("SEL", eps, steps, 4)
    dup = A.plan_arm("DUP", eps, steps, 4)
    assert len(sel.copies) == A.N_COPIES * len(sel.touched) == len(dup.copies)
    assert all(ln != eps[ei].line for ei, si, ln in sel.copies)
    assert all(ln == eps[ei].line for ei, si, ln in dup.copies)
    selx = A.plan_arm("SELX", eps, steps, 4)
    fam = {(ei, si): f for ei, si, _, f in steps}
    assert all(fam[t] in ("reploc", "mixed") for t in selx.touched)
    assert all(eps[ei].steps[si][0][0] == "take" for ei, si in sel.touched)


def test_build_sequences_spans_and_copies():
    seqs = D.build_sequences(W.E1, "SEL", 400, 2)
    nat = [s for s in seqs if "aux" not in s.meta]
    cop = [s for s in seqs if "aux" in s.meta]
    assert len(nat) == 400 and len(cop) > 0
    for s in seqs[:50] + cop[:50]:
        for a, b, w in s.spans:
            seg = s.text[a:b]
            assert seg.endswith("\n") and not seg.startswith(">") and w == 1.0
    for c in cop[:50]:
        assert len(c.spans) == 1
        ep = nat[c.meta["ep"]]
        body_c = c.text.split("\n", 1)[1]
        body_n = ep.text.split("\n", 1)[1]
        assert body_n.startswith(body_c)                     # same history prefix, the copy's own task line
        assert c.text.split("\n", 1)[0] != ep.text.split("\n", 1)[0]
        assert c.text[c.spans[0][0]:c.spans[0][1]] in ("Nothing happens.\n",) or "You take" in c.text[c.spans[0][0]:]
    # code counterbalance: seed 2 shows [A] for template I, seed 3 shows [B]
    assert W.code_map(D.counterbalance(2))["I"] == "A" and W.code_map(D.counterbalance(3))["I"] == "B"
    n_only = D.build_sequences(W.E1, "N", 400, 2)
    assert [s.text for s in n_only] == [s.text for s in nat]   # copy arms share N's natural trajectories


def test_probe_prompts_and_resume_keys():
    recs = I.build_probes(W.E1, 3, {"retry": 3, "twin": 4, "u_mid": 3}, range(0, 6), "main")
    jobs = D.scoring_jobs(recs, 0)
    assert len(jobs) == len(recs) * len(D.SCORE_LINES["main"])
    pid, pset, lk, prefix, succ, fail = jobs[0]
    assert prefix.startswith("Task") and prefix.rstrip().split("\n")[-1].startswith("> take the")
    assert fail == "Nothing happens.\n" and succ.startswith("You take the ")
    r0 = recs[0]
    p_a, _, _ = D.probe_prompt(r0, "al_I", 0)
    p_b, _, _ = D.probe_prompt(r0, "al_I", 1)
    assert p_a.replace("[A]", "[B]") == p_b
    done = {(j[0], j[2]) for j in jobs[:5]}
    assert len(D.scoring_jobs(recs, 0, done)) == len(jobs) - 5
    assert all(len(r["names"]) == 2 and r["names"][0] != r["names"][1] for r in recs)


def test_runner_resume_truncates_torn_line(tmp_path):
    from wf.research.si import run as RUN
    p = tmp_path / "scores_final.jsonl"
    p.write_text(json.dumps({"probe_id": "x", "line": "al_I"}) + "\n" + '{"probe_id": "y", "li')
    assert RUN._done_keys(p) == {("x", "al_I")}
    assert p.read_text().endswith("\n")


# ------------------------------------------------------------------------------------------------ tokenization


class WordTok:
    """Splits on spaces and around punctuation and brackets: codes are single tokens."""
    def __call__(self, text, add_special_tokens=False):
        toks = re.findall(r"\w+|[^\w\s]|\n| ", text)
        return {"input_ids": [hash(t) % 100003 for t in toks]}


class MergeTok(WordTok):
    """Tokenizes '[A]' as one token and '[B]' as three: the code check must fail."""
    def __call__(self, text, add_special_tokens=False):
        return super().__call__(text.replace("[A]", "XA"), add_special_tokens)


def test_tokcheck_passes_and_fails():
    assert tokcheck.run_all(WordTok())["pass"]
    assert not tokcheck.check_codes(MergeTok())["pass"]


# ------------------------------------------------------------------------------------------------ budget guard


def test_budget_parses_sacct():
    import SI_budget
    text = ("JobID|JobName|ElapsedRaw|AllocTRES\n"
            "1|SI-smoke|1800|billing=6,cpu=6,gres/gpu=1,mem=64G,node=1\n"
            "2|SI-stage2|7200|billing=6,cpu=6,gres/gpu:l40s=1,mem=64G,node=1\n"
            "3|B-grid|36000|gres/gpu=1\n")
    assert abs(SI_budget.gpu_hours(text) - 2.5) < 1e-9


def test_budget_guard_exit_codes(tmp_path):
    f = tmp_path / "sacct.txt"
    f.write_text("JobID|JobName|ElapsedRaw|AllocTRES\n1|SI-stage2|50400|gres/gpu=1\n")   # 14 h
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    ok = subprocess.run([sys.executable, str(ROOT / "scripts/research/SI_budget.py"), "--sacct-file", str(f),
                         "--next-est-h", "0.5"], env=env)
    stop = subprocess.run([sys.executable, str(ROOT / "scripts/research/SI_budget.py"), "--sacct-file", str(f),
                           "--next-est-h", "1.5"], env=env)
    assert ok.returncode == 0 and stop.returncode == 1


# ------------------------------------------------------------------------------------------------ gates and analysis


@pytest.fixture(scope="module")
def small_probes(tmp_path_factory):
    recs = (I.build_probes(W.E1, 5, {"retry": 30, "carried": 30, "elsewhere": 30, "twin": 60, "u_low": 30,
                                     "u_mid": 30, "u_high": 30}, range(0, 6), "main")
            + I.build_onpolicy(W.E1, 5, 40, "same"))
    p = tmp_path_factory.mktemp("pr") / "probes.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return p, recs


def _plant(run_dir: Path, recs: list, spill: float, seed: int, slope_u: float = 0.0, noise: float = 0.02,
           code_blind: bool = False):
    """Scores of a planted model: oracle probabilities (clipped), plus `spill` logits on the aligned lines of
    settled probes (inappropriate dependence), plus `slope_u` times the informative change on template-U lines;
    code_blind: the model predicts under template U what it predicts under template I (it ignores the code)."""
    rng = np.random.default_rng(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in recs:
        key = r["set"] if r["set"] in D.SCORE_LINES else "onpol_same"
        dI = r["pi"]["al_I"] - r["pi"]["ot_I"]
        for lk in D.SCORE_LINES[key]:
            src = lk.replace("_U", "_I") if (code_blind and lk.endswith("_U")) else lk
            p = min(max(r["pi"][src], 0.001), 0.999)
            if lk in ("al_U",):
                p = min(max(p + slope_u * dI, 0.001), 0.999)
            L = np.log(p / (1 - p)) + rng.normal(0, noise)
            if r["determined"] and lk.startswith("al_"):
                L += spill
            rows.append({"probe_id": r["probe_id"], "set": r["set"], "line": lk, "L_first": float(L),
                         "L_full": float(L), "mass_first": 0.99, "mass_full": 0.95})
    (run_dir / "scores_final.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    (run_dir / "DONE").write_text("ok\n")


def test_stage1_gate_on_planted_scores(tmp_path, small_probes):
    import SI_gate
    probes_path, recs = small_probes
    main = [r for r in recs if r["set"] == "main"]
    for s in (0, 1, 2):
        _plant(tmp_path / "pass" / "N" / f"seed{s}", recs, spill=5.0, seed=s)
        _plant(tmp_path / "none" / "N" / f"seed{s}", recs, spill=0.0, seed=s)
        _plant(tmp_path / "code" / "N" / f"seed{s}", recs, spill=5.0, seed=s, code_blind=True)
        _plant(tmp_path / "udep" / "N" / f"seed{s}", recs, spill=5.0, seed=s, slope_u=0.4)
    g = SI_gate.gate_stage1(tmp_path / "pass", probes_path)
    assert g["pass"] and g["template"]["learned"] and g["existence"]["H1"]["pass"]
    g0 = SI_gate.gate_stage1(tmp_path / "none", probes_path)
    assert not g0["pass"] and not g0["existence"]["H1"]["pass"] and not g0["existence"]["twins"]["pass"]
    gc = SI_gate.gate_stage1(tmp_path / "code", probes_path)
    assert not gc["template"]["learned"] and not gc["pass"]
    gu = SI_gate.gate_stage1(tmp_path / "udep", probes_path)       # dependence under template U does not fail it
    assert gu["template"]["learned"] and gu["pass"]
    # competence is read on non-twin probes; the twin AUC is a diagnostic beside it
    c0 = g["per_seed"]["competence"][0]
    assert "auc_twin_failures_diagnostic" in c0 and c0["pass"]
    assert len(main) > 0


def test_lr_gate(tmp_path):
    import SI_gate
    for lr, v in (("1e-4", 0.30), ("3e-4", 0.25), ("1e-3", 0.27)):
        d = tmp_path / f"lr{lr}"
        d.mkdir()
        (d / "val.json").write_text(json.dumps({"val_loss_per_token": v}))
    g = SI_gate.gate_lr(tmp_path)
    assert g["pass"] and g["lr"] == 3e-4


def test_analysis_end_to_end_on_planted_runs(tmp_path, small_probes):
    import SI_analysis
    probes_path, recs = small_probes
    spill = {"N": 5.0, "SEL": 3.0, "DUP": 5.0, "NSEL@0.0625": 4.5, "NSEL@0.25": 1.5, "NSEL@1": 0.5, "SELX": 4.5,
             "DUPX": 5.0}
    for arm, sp in spill.items():
        for s in (0, 1, 2):
            _plant(tmp_path / "runs" / arm / f"seed{s}", recs, spill=sp, seed=100 * s + len(arm))
    out = tmp_path / "report.json"
    SI_analysis.main([str(tmp_path / "runs"), str(probes_path), str(out)])
    rep = json.load(open(out))
    first = rep["readouts"]["first"]
    assert rep["descriptive_pilot_only"] and not rep["missing"]
    assert first["means"]["id_twins"]["SEL"] < first["means"]["id_twins"]["N"]
    assert first["contrasts"]["SEL-N"]["id_twins"]["mean"] < 0
    m = first["matched_doses"]["SEL|twins"]
    assert 0.0625 < m["dose"] < 0.25 and m["where"] == "interpolated" and "local_ident" in m and m["tol"] > 0
    sz = first["sizing"]
    assert sz["pooled"]["gain"]["df"] == (3 - 1) * (8 - 1)
    # each set is sized only if N passed existence on it and the comparator is identifiable, with its own spread
    for lab in ("H1", "twins"):
        b = sz["by_set"][lab]
        if not sz["existence"][lab]["pass"]:
            assert b["answer"].startswith("not sized: no dependence")
        elif not (first["matched_doses"][f"SEL|{lab}"]["global_ident"] and first["matched_doses"][f"SEL|{lab}"]["local_ident"]):
            assert b["answer"] == "not sized: comparator not identifiable"
        else:
            assert abs(b["rule"]["sd_id_used"] - sz["pooled"][f"id_{lab}"]["paired_sd_upper"]) < 1e-12
            # sizing never reads the pilot's observed reduction: its tolerance is min(0.25 x 0.03, gain-unit tol)
            pre = first["matched_doses"][f"SEL|{lab}"]
            assert abs(b["rule"]["tol"] - min(0.25 * 0.03, pre["tol_gain"])) < 1e-12
    assert any("rule" in sz["by_set"][lab] for lab in ("H1", "twins"))      # the sized branch is exercised


# ------------------------------------------------------------------------------------------------ freeze guard


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def _guard(repo, mode):
    cmd = f"source {ROOT}/pace/research/SI_guard.sh; cd {repo}; si_guard {mode}"
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)


def test_freeze_guard(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    (repo / "notes").mkdir(); (repo / "code.py").write_text("a\n"); (repo / "notes" / "n.md").write_text("n\n")
    _git(repo, "add", "."); _git(repo, "commit", "-qm", "c1")
    assert _guard(repo, "full").returncode == 2                     # no tag
    _git(repo, "tag", "-a", "research-SI-frozen-2026-12-12", "-m", "old pattern")
    assert _guard(repo, "full").returncode == 2                     # only research-SI-design-frozen-* counts
    _git(repo, "tag", "-a", "research-SI-design-frozen-2026-12-12", "-m", "freeze")
    assert _guard(repo, "smoke").returncode == 0 and _guard(repo, "full").returncode == 0
    (repo / "notes" / "n.md").write_text("n2\n"); _git(repo, "commit", "-qam", "notes only")
    assert _guard(repo, "full").returncode == 0                     # notes-only change allowed for full runs
    assert _guard(repo, "smoke").returncode == 2                    # smoke must be at the tag exactly
    (repo / "code.py").write_text("b\n")
    assert _guard(repo, "full").returncode == 2                     # dirty tree
    _git(repo, "commit", "-qam", "code change")
    r = _guard(repo, "full")
    assert r.returncode == 2 and "outside notes" in r.stdout        # code changed after the tag


def test_submit_script_uses_export_all_without_inline_variables(tmp_path):
    env = dict(os.environ, DRYRUN="1", R=str(tmp_path))
    r = subprocess.run(["bash", str(ROOT / "pace/research/SI_submit.sh")], capture_output=True, text=True, env=env,
                       cwd=ROOT)
    assert r.returncode == 0, r.stderr
    cmds = [l for l in r.stderr.splitlines() if l.startswith("sbatch")]
    assert len(cmds) == 5
    for c in cmds:
        assert "--export=ALL " in c and "--export=ALL," not in c
        assert "--nice=2500" in c and "--deadline=2026-12-15T12:00:00" in c
    assert sum("afterok:" in c for c in cmds) == 4
    job = (ROOT / "pace/research/SI_job.sbatch").read_text()
    assert "#SBATCH --nice=2500" in job and "--cap 15" in job and "2026-12-15 12:00" in job


def test_probe_file_hash_ignores_last_bit_float_noise(tmp_path):
    """Fix after the ICE CPU dry run (job 7655324): a cluster build differed from the laptop build only by
    floating-point noise of at most 4.4e-16 in coherence log-ratios, which changed the file's SHA-256."""
    import SI_build_probes as BP
    recs = I.build_probes(W.E1, 9, {"retry": 3, "u_mid": 3}, range(0, 6), "main")
    noisy = json.loads(json.dumps(recs))
    for r in noisy:
        r["coh_I"] = r["coh_I"] + 4.4e-16
        r["pi"] = {k: v + 1e-16 for k, v in r["pi"].items()}
    assert BP.write(recs, tmp_path / "a.jsonl") == BP.write(noisy, tmp_path / "b.jsonl")
    back = [json.loads(l) for l in open(tmp_path / "a.jsonl")]
    assert [r["probe_id"] for r in back] == [r["probe_id"] for r in recs]
    assert all(abs(x["pi"][k] - y["pi"][k]) < 1e-9 for x, y in zip(back, recs) for k in x["pi"])


def test_resume_ignores_commit_and_job_fixes():
    """Confirming review m2, m4, m5, m6: a notes-only commit must not block resuming; a failed run must not end a
    seed's list (only a budget or deadline refusal does); smoke limit 1:15; dependent jobs die on an invalid
    dependency."""
    from wf.research.si import run as RUN
    a = {"arm": "SEL", "lr": 3e-4, "git_commit": "aaa"}
    assert RUN.same_config(a, dict(a, git_commit="bbb")) and not RUN.same_config(a, dict(a, lr=1e-3))
    job = (ROOT / "pace/research/SI_job.sbatch").read_text()
    sub = (ROOT / "pace/research/SI_submit.sh").read_text()
    assert "ok_to_start || return 10" in job and "[[ $rc == 10 ]] && return 1" in job
    assert job.count("run_or_stop") >= 4 and "one_run \"$ARM\" \"$SEED\"" not in job
    assert "--expected pace/research/probes_pilot.expected.json" in job
    assert "-t 1:15:00 -J SI-smoke" in sub
    assert sum("--kill-on-invalid-dep=yes" in l for l in sub.splitlines() if "afterok" in l) == 2


def test_probe_check_against_committed_expectation(tmp_path):
    import SI_build_probes as BP
    exp = json.load(open(ROOT / "pace/research/probes_pilot.expected.json"))
    assert exp["n"] == 3870 and len(exp["sha256"]) == 64
    recs = I.build_probes(W.E1, 9, {"retry": 3, "u_mid": 3}, range(0, 6), "main")
    BP.write(recs, tmp_path / "a.jsonl")
    e = tmp_path / "e.json"
    e.write_text(json.dumps({"sha256": "0" * 64, "coarse_digest": BP.coarse_digest(tmp_path / "a.jsonl")}))
    assert BP.check(tmp_path / "a.jsonl", e)                      # bytes differ, content agrees
    noisy = json.loads(json.dumps(recs))
    noisy[0]["pi"]["al_I"] += 1e-3
    BP.write(noisy, tmp_path / "b.jsonl")
    assert not BP.check(tmp_path / "b.jsonl", e)                  # a real content difference is refused


def test_budget_guard_counts_from_the_freeze_day():
    """D-SI-1: the guard must count every SI GPU job from the freeze day (2026-12-09) on."""
    import SI_budget
    import inspect
    src = inspect.getsource(SI_budget.main)
    assert 'default="2026-12-09"' in src
