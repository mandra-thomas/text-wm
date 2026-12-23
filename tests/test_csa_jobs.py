"""CSA job scripts (pace/CSA_gpu.sbatch, pace/CSA_submit.sh): static checks and a local shell simulation.

The simulation runs the real submit script in a scratch git repository tagged like the frozen checkout, with fake
sbatch, squeue and scontrol on PATH and the test interpreter as the serve environment's python (no Slurm, no GPU).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from wf.research.csa import score as SC
from wf.research.ls.models import ROSTER

REPO = Path(__file__).resolve().parents[1]
SUB, JOB, ANA = REPO / "pace/CSA_submit.sh", REPO / "pace/CSA_gpu.sbatch", REPO / "pace/CSA_analysis.sbatch"
NODES = {"atl1-1-03-004-21-0", "atl1-1-03-004-23-0"}
EXCL_FLAG = "--exclude=atl1-1-03-004-21-0,atl1-1-03-004-23-0"
TAGP = "research-CSA-competing-sources"
ADDENDUM = "- `CARD_80GB`: `{card}`\n- `QUEUE_ORDER`: `gemma4-31b-it, qwen3-8b, qwen3.5-9b`\n"


def test_job_scripts_static():
    sub, job = SUB.read_text(), JOB.read_text()
    ana = ANA.read_text()
    for f in (SUB, JOB, ANA):
        assert subprocess.run(["bash", "-n", str(f)]).returncode == 0
    # one sbatch call, and it carries the exclude list; both ECC-error nodes are in the default list
    assert sub.count("sbatch --parsable") == 1 and '"--exclude=${EXCL}"' in sub
    m = re.search(r'^ECC_NODES="([^"]*)"', sub, re.M)
    assert m and set(m.group(1).split(",")) == NODES
    assert re.search(r'^EXCL="\$\{ECC_NODES\}\$\{EXCLUDE_NODES:\+,\$\{EXCLUDE_NODES\}\}"$', sub, re.M)
    assert 'ExcNodeList="${EXCL}"' in sub and sub.count("EXCL=") == 1
    assert SC.EXIT_STOPPED == 3 and "(( rc == 3 ))" in job
    # stop signal five minutes before the limit; a clean stop exits 0 (EXP1b/ADR convention) with a marker file and
    # a Slurm comment, so it is distinguishable from a finished stage
    assert "#SBATCH --signal=B:USR1@300" in job and "@120" not in job
    stop = job[job.index("(( rc == 3 ))"):]
    stop = stop[:stop.index("\nfi\n")]
    assert 'logs/chain/${SLURM_JOB_ID:-local}.clean_stop' in stop and 'Comment="CSA clean stop (resumable)"' in stop
    assert stop.rstrip().endswith("exit 0")
    for mode in ("smoke", "project", "main", "exclude-pending", "analysis"):
        assert re.search(rf"^  {mode}\)", sub, re.M), mode
    assert "--dependency" not in sub                      # per-model submission, no chain
    assert re.search(r'gemma4-31b-it\) echo "\$\{CSA_PART_H100:-ice-gpu\} gpu-h100 H100"', sub)
    assert re.search(r'qwen3-8b\|qwen3.5-9b\) echo "\$\{CSA_PART_L40S:-coc-gpu,ice-gpu\} gpu-l40s L40S"', sub)
    assert SC.GPU_OF == {"gemma4-31b-it": "H100", "qwen3-8b": "L40S", "qwen3.5-9b": "L40S"}
    # memory check from the roster, before the weights are fetched and before the scorer loads the model
    i_mem = job.index("SLURM_MEM_PER_NODE")
    assert "gpu_min_gb" in job and i_mem < job.index("wf.research.ls.weights") < job.index("wf.research.csa.score")
    assert "/Users/" not in sub + job + ana
    for word in ("budget", "BUDGET", "ledger"):
        assert word not in sub + job + ana
    # the analysis job (review round 1, R2): CPU, never requeued, one thread per BLAS, the tag checks, run once
    for line in ("#SBATCH --no-requeue", "#SBATCH --cpus-per-task=2", "#SBATCH --mem=16G", "#SBATCH --time=2:00:00"):
        assert line in ana, line
    assert "--gres" not in ana and "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1" in ana
    assert 'grep -qE "^${TAGP}-(params|deviation)-"' in ana and "for kind in design-frozen params" in ana
    assert ana.index('metrics.json" ]]') < ana.index("python -m wf.research.csa.run_analysis")
    assert "--finished" in ana and '--primary "${PRIMARY}"' in ana


def _git(code, *a):
    subprocess.run(["git", "-C", str(code), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True,
                   capture_output=True)


def _sim(tmp_path, card="H100", tags=("design-frozen-x", "params-x")):
    if shutil.which("bash") is None or shutil.which("git") is None:
        pytest.skip("bash and git needed")
    code, root, serve, fake = (tmp_path / n for n in ("code", "root", "serve", "fakebin"))
    for d in (code / "pace", code / "notes/research/paperA_cpu/designs", root, serve / "bin", fake):
        d.mkdir(parents=True)
    for f in ("CSA_gpu.sbatch", "CSA_submit.sh", "CSA_analysis.sbatch"):
        shutil.copy(REPO / "pace" / f, code / "pace" / f)
    (code / "notes/research/paperA_cpu/designs/CSA_parameters.md").write_text(ADDENDUM.format(card=card))
    (serve / "bin/python").write_text('#!/bin/bash\nPYTHONPATH="${SIM_WF_PATH}" exec "${SIM_REAL_PY}" "$@"\n')
    (fake / "sbatch").write_text('#!/bin/bash\necho "$*" >> "${SIM_LOG}.sbatch"\n'
                                 'echo "OUT=${CSA_OUT:-} PRIMARY=${CSA_PRIMARY:-} MODELS=${CSA_MODELS:-}" '
                                 '>> "${SIM_LOG}.sbatch_env"\n'
                                 'echo $((1000 + $(wc -l < "${SIM_LOG}.sbatch")))\n')
    (fake / "squeue").write_text('#!/bin/bash\n[[ -n "${SIM_SQUEUE_OUT:-}" ]] && tr " " "\\n" <<< "${SIM_SQUEUE_OUT}"\n'
                                 'exit "${SIM_SQUEUE_RC:-0}"\n')
    (fake / "scontrol").write_text('#!/bin/bash\necho "$*" >> "${SIM_LOG}.scontrol"\n')
    for p in (serve / "bin/python", fake / "sbatch", fake / "squeue", fake / "scontrol"):
        p.chmod(0o755)
    _git(code, "init", "-q")
    _git(code, "add", "-A")
    _git(code, "commit", "-qm", "sim")
    for t in tags:
        _git(code, "tag", f"{TAGP}-{t}")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "CSA_", "WF_", "EXCLUDE_NODES"))}
    env.update(PATH=f"{fake}:{os.environ['PATH']}", CSA_ROOT=str(root), CSA_CODE=str(code), CSA_SERVE_ENV=str(serve),
               CSA_HF_CACHE=str(tmp_path / "hf"), SIM_LOG=str(tmp_path / "log"), SIM_REAL_PY=sys.executable,
               SIM_WF_PATH=str(REPO), TMPDIR=str(tmp_path))
    return code, root, env


def _run(code, env, *args, script="CSA_submit.sh"):
    return subprocess.run(["bash", str(code / "pace" / script), *args], cwd=code, env=env, capture_output=True,
                          text=True, timeout=120)


def _read(p):
    return p.read_text() if p.exists() else ""


def _smoke(root, model, hours, ok=True):
    p = root / "scores" / model / "smoke" / "smoke.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"pass": ok, "projected_scoring_gpu_hours": hours}))


def test_smoke_every_sbatch_excludes_both_nodes_and_pins_cards(tmp_path):
    code, root, env = _sim(tmp_path)
    r = _run(code, env, "smoke")
    assert r.returncode == 0, r.stdout + r.stderr
    sb = _read(tmp_path / "log.sbatch").splitlines()
    assert len(sb) == 3, sb
    for line in sb:
        assert EXCL_FLAG in line and "--no-requeue" not in line   # the job script carries it
        m = re.search(r"--exclude=(\S+)", line)
        assert set(m.group(1).split(",")) == NODES
        assert line.endswith("/pace/CSA_gpu.sbatch") and "--dependency" not in line
    by = {re.search(r"model=(\S+)", j).group(1): j for j in _read(root / "jobs.txt").splitlines()}
    assert set(by) == {"gemma4-31b-it", "qwen3-8b", "qwen3.5-9b"}
    assert "-p ice-gpu --gres=gpu:1 --constraint=gpu-h100" in by["gemma4-31b-it"]
    assert "-t 2:00:00" in by["gemma4-31b-it"]
    for m in ("qwen3-8b", "qwen3.5-9b"):
        assert "-p coc-gpu,ice-gpu --gres=gpu:1 --constraint=gpu-l40s" in by[m] and "-t 1:00:00" in by[m]
    for m, j in by.items():
        assert f"--mem={ROSTER[m].mem_gb}G" in j and "stage=smoke" in j
    # EXCLUDE_NODES adds to the two ECC-error nodes and never replaces them
    for extra, want in (("n1,n2", NODES | {"n1", "n2"}), ("atl1-1-03-004-21-0", NODES)):
        (tmp_path / "log.sbatch").unlink()
        (root / "jobs.txt").unlink()
        r = _run(code, {**env, "EXCLUDE_NODES": extra}, "smoke", "qwen3-8b")
        assert r.returncode == 0, r.stdout + r.stderr
        m = re.search(r"--exclude=(\S+)", _read(tmp_path / "log.sbatch"))
        assert set(m.group(1).split(",")) == want


def test_marked_models_skipped_or_refused(tmp_path):
    code, root, env = _sim(tmp_path, card="none")
    st = root / "scores" / "status"
    st.mkdir(parents=True)
    (st / "qwen3-8b.json").write_text(json.dumps({"model": "qwen3-8b", "status": "not assessable (refused: tokenization)"}))
    r = _run(code, env, "smoke")
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout + r.stderr
    assert "gemma4-31b-it: not run (hardware); skipped" in out and "qwen3-8b: status marker" in out
    sb = _read(tmp_path / "log.sbatch").splitlines()
    assert len(sb) == 1 and "model=qwen3.5-9b" in _read(root / "jobs.txt")
    for m in ("qwen3-8b", "gemma4-31b-it", "not-a-model"):
        n = len(_read(tmp_path / "log.sbatch").splitlines())
        r = _run(code, env, "smoke", m)
        assert r.returncode != 0 and "refused" in r.stdout + r.stderr, m
        assert len(_read(tmp_path / "log.sbatch").splitlines()) == n
    # a queued job of the same model: named -> refused, default -> skipped; other models still go
    jid = re.search(r"^\S+ \S+ \S+ \S+ (\d+) ", _read(root / "jobs.txt")).group(1)
    env2 = {**env, "SIM_SQUEUE_OUT": jid}
    r = _run(code, env2, "smoke", "qwen3.5-9b")
    assert r.returncode != 0 and "still queued or running" in r.stdout + r.stderr
    r = _run(code, {**env2, "SIM_SQUEUE_RC": "1"}, "smoke", "qwen3.5-9b")
    assert r.returncode != 0 and "squeue failed" in r.stdout + r.stderr
    assert len(_read(tmp_path / "log.sbatch").splitlines()) == 1


def test_main_per_model_limits_and_smoke_required(tmp_path):
    code, root, env = _sim(tmp_path)
    r = _run(code, env, "main", "qwen3-8b")
    assert r.returncode != 0 and "smoke no-smoke: refused" in r.stdout + r.stderr
    _smoke(root, "qwen3-8b", 2.0)
    _smoke(root, "qwen3.5-9b", 0.1)
    _smoke(root, "gemma4-31b-it", 1.0, ok=False)
    r = _run(code, env, "main", "qwen3.5-9b", "qwen3-8b")
    assert r.returncode == 0, r.stdout + r.stderr
    by = {re.search(r"model=(\S+)", j).group(1): j for j in _read(root / "jobs.txt").splitlines()}
    assert set(by) == {"qwen3-8b", "qwen3.5-9b"}
    # 1.5 x (2.0 + 0.35) h = 211.5 min -> 225 min; 1.5 x 0.45 h = 40.5 min -> at least 60 min
    assert "-t 3:45:00" in by["qwen3-8b"] and "-t 1:00:00" in by["qwen3.5-9b"]
    for j in by.values():
        assert EXCL_FLAG in j and "stage=main" in j and "--dependency" not in j
    r = _run(code, env, "main", "gemma4-31b-it")
    assert r.returncode != 0 and "smoke failed: refused" in r.stdout + r.stderr
    # after a clean stop (marker, saved dev families, no DONE.json, job no longer queued) main resubmits the model
    (root / "logs" / "chain").mkdir(parents=True, exist_ok=True)
    (root / "logs" / "chain" / "1001.clean_stop").write_text("x")
    (root / "scores" / "qwen3-8b" / "dev" / "fam").mkdir(parents=True)
    n = len(_read(tmp_path / "log.sbatch").splitlines())
    r = _run(code, env, "main", "qwen3-8b")
    assert r.returncode == 0 and "main submitted" in r.stdout, r.stdout + r.stderr
    assert len(_read(tmp_path / "log.sbatch").splitlines()) == n + 1
    # ... but not while its job is still queued
    jid = _read(root / "jobs.txt").splitlines()[-1].split()[4]
    r = _run(code, {**env, "SIM_SQUEUE_OUT": jid}, "main", "qwen3-8b")
    assert r.returncode != 0 and "still queued or running: refused" in r.stdout + r.stderr
    # a finished model is skipped
    d = root / "scores" / "qwen3-8b" / "conf"
    d.mkdir(parents=True)
    (d / "DONE.json").write_text("{}")
    n = len(_read(tmp_path / "log.sbatch").splitlines())
    r = _run(code, env, "main", "qwen3-8b")
    assert r.returncode == 0 and "DONE.json exists; skipped" in r.stdout
    assert len(_read(tmp_path / "log.sbatch").splitlines()) == n
    r = _run(code, env, "project")
    assert r.returncode == 0 and "qwen3-8b passed 2.000" in r.stdout and "gemma4-31b-it failed" in r.stdout


def test_tags_required(tmp_path):
    # main needs HEAD at a params or deviation tag with design-frozen and params ancestors; smoke may run at a smoke tag
    code, root, env = _sim(tmp_path, tags=("smoke-x",))
    _smoke(root, "qwen3-8b", 0.5)
    r = _run(code, env, "main", "qwen3-8b")
    assert r.returncode != 0 and "not at a CSA tag" in r.stdout + r.stderr
    r = _run(code, env, "smoke", "qwen3.5-9b")
    assert r.returncode == 0, r.stdout + r.stderr
    _git(code, "tag", f"{TAGP}-params-x")
    r = _run(code, env, "main", "qwen3-8b")
    assert r.returncode != 0 and "design-frozen tag is an ancestor" in r.stdout + r.stderr
    assert len(_read(tmp_path / "log.sbatch").splitlines()) == 1
    # the job script refuses the same way before anything runs
    jenv = {**env, "CSA_MODEL": "qwen3-8b", "CSA_EXPECT_GPU": "L40S", "CSA_STAGE": "main"}
    r = _run(code, jenv, script="CSA_gpu.sbatch")
    assert r.returncode == 2 and "design-frozen tag is an ancestor" in r.stdout + r.stderr
    code2, _, env2 = _sim(tmp_path / "b", tags=())
    r = _run(code2, {**env2, "CSA_MODEL": "qwen3-8b", "CSA_EXPECT_GPU": "L40S", "CSA_STAGE": "smoke"},
             script="CSA_gpu.sbatch")
    assert r.returncode == 2 and "not at a CSA tag" in r.stdout + r.stderr
    # a dirty checkout is refused
    (code / "pace" / "CSA_submit.sh").write_text((code / "pace" / "CSA_submit.sh").read_text() + "\n")
    r = _run(code, env, "smoke", "qwen3-8b")
    assert r.returncode != 0 and "dirty checkout" in r.stdout + r.stderr


def test_exclude_pending_both_nodes(tmp_path):
    code, root, env = _sim(tmp_path)
    assert _run(code, env, "smoke").returncode == 0
    ids = re.findall(r"^\S+ \S+ \S+ \S+ (\d+) ", _read(root / "jobs.txt"), re.M)
    r = _run(code, {**env, "SIM_SQUEUE_OUT": " ".join(ids[:2] + ["99"])}, "exclude-pending")
    assert r.returncode == 0, r.stdout + r.stderr
    sc = _read(tmp_path / "log.scontrol").splitlines()
    assert len(sc) == 2 and {re.search(r"JobId=(\d+)", s).group(1) for s in sc} == set(ids[:2])
    for s in sc:
        assert set(re.search(r"ExcNodeList=(\S+)", s).group(1).split(",")) == NODES


def test_analysis_mode_primary_and_addendum(tmp_path):
    # review round 1, R2: `analysis` = the primary analysis into RUN/CSA_analysis (--finished in the job);
    # `analysis model...` = an addendum into its own folder, only after the primary exists; both on ice-cpu
    code, root, env = _sim(tmp_path)
    r = _run(code, env, "analysis", "gemma4-31b-it")
    assert r.returncode != 0 and "an addendum follows the primary: refused" in r.stdout + r.stderr
    r = _run(code, env, "analysis")
    assert r.returncode == 0 and "analysis submitted" in r.stdout, r.stdout + r.stderr
    sb = _read(tmp_path / "log.sbatch").splitlines()
    assert len(sb) == 1 and "-p ice-cpu" in sb[0] and EXCL_FLAG in sb[0] and "--gres" not in sb[0]
    assert sb[0].endswith("pace/CSA_analysis.sbatch")
    assert _read(tmp_path / "log.sbatch_env").splitlines()[-1] == f"OUT={root}/CSA_analysis PRIMARY= MODELS="
    job = _read(root / "jobs.txt").splitlines()[-1]
    assert "stage=analysis model=analysis/CSA_analysis" in job
    jid = job.split()[4]
    r = _run(code, {**env, "SIM_SQUEUE_OUT": jid}, "analysis")
    assert r.returncode != 0 and "still queued or running: refused" in r.stdout + r.stderr
    (root / "CSA_analysis").mkdir()
    (root / "CSA_analysis" / "metrics.json").write_text("{}")
    r = _run(code, env, "analysis")
    assert r.returncode != 0 and "metrics.json exists: refused" in r.stdout + r.stderr
    for bad in ("not-a-model",):
        r = _run(code, env, "analysis", bad)
        assert r.returncode != 0 and "not a CSA model: refused" in r.stdout + r.stderr
    r = _run(code, env, "analysis", "gemma4-31b-it", "qwen3.5-9b")
    assert r.returncode == 0, r.stdout + r.stderr
    last = _read(tmp_path / "log.sbatch_env").splitlines()[-1]
    assert last == (f"OUT={root}/CSA_analysis_addendum_gemma4-31b-it_qwen3.5-9b "
                         f"PRIMARY={root}/CSA_analysis/metrics.json MODELS=gemma4-31b-it qwen3.5-9b")
    assert len(_read(tmp_path / "log.sbatch").splitlines()) == 2
    # tags: the analysis needs design-frozen and params ancestors, in the submit script and in the job script
    code2, root2, env2 = _sim(tmp_path / "b", tags=("params-x",))
    r = _run(code2, env2, "analysis")
    assert r.returncode != 0 and "design-frozen tag is an ancestor" in r.stdout + r.stderr
    r = _run(code2, {**env2, "CSA_OUT": str(root2 / "o")}, script="CSA_analysis.sbatch")
    assert r.returncode == 2 and "design-frozen tag is an ancestor" in r.stdout + r.stderr
    code3, root3, env3 = _sim(tmp_path / "c", tags=("smoke-x",))
    r = _run(code3, {**env3, "CSA_OUT": str(root3 / "o")}, script="CSA_analysis.sbatch")
    assert r.returncode == 2 and "not at a CSA params or deviation tag" in r.stdout + r.stderr
