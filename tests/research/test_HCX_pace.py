"""HCX submit helper and job script, run end to end with stub sbatch, squeue and nvidia-smi and the mock scorer
(no GPU, no cluster)."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TAG = "research-HCX-scoring-frozen-test"
SWAP_TAG = "research-HCX-swap-frozen-test"
FILL = "archived without an aware score"
HAVE_SHA = shutil.which("sha256sum") or shutil.which("shasum")
pytestmark = pytest.mark.skipif(not HAVE_SHA or not shutil.which("git"), reason="needs git and sha256sum or shasum")


def _stub(p: Path, body: str) -> None:
    p.write_text("#!/bin/bash\n" + body)
    p.chmod(0o755)


def _shrink(d: Path) -> None:
    """Keep four states that both states files hold (with fresh checksums), so that the mock scorer runs in seconds."""
    names = ("admissible_states_v1.jsonl.gz", "admissible_states_swap_v1.jsonl.gz")
    rows = {n: [json.loads(x) for x in gzip.open(d / n, "rt")] for n in names}
    fill = [r for r in rows[names[1]] if any(c["reason"] == FILL for c in r["stress"])]
    keep = [r["sid"] for r in rows[names[1]] if r["swap"]][:3] + [next(r["sid"] for r in fill if r["swap"]),
                                                                  next(r["sid"] for r in fill if not r["swap"])]
    for n, rs in rows.items():
        with gzip.open(d / n, "wt") as f:
            f.writelines(json.dumps(r) + "\n" for r in rs if r["sid"] in keep)
        (d / (n + ".sha256")).write_text(f"{hashlib.sha256((d / n).read_bytes()).hexdigest()}  {n}\n")


@pytest.fixture()
def site(tmp_path):
    """A clone-like repository holding the working tree's files, an exec dir prepared from its tag, and stubs."""
    repo = tmp_path / "repo"
    repo.mkdir()
    for d in ("wf", "pace/research", "data/hc", "configs"):
        if (ROOT / d).exists():
            shutil.copytree(ROOT / d, repo / d, ignore=shutil.ignore_patterns("__pycache__"))
    _shrink(repo / "data/hc")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.hooksPath=/dev/null", "-C", str(repo)]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(git + ["add", "-Af"], check=True)
    subprocess.run(git + ["commit", "-qm", "x"], check=True)
    for t in (TAG, SWAP_TAG):
        subprocess.run(git + ["tag", "-a", t, "-m", "t"], check=True)
    b = tmp_path / "bin"
    b.mkdir()
    _stub(b / "sbatch", 'echo "$@" >> "$STUB/args"; env | grep ^HCX_ | sort > "$STUB/env"; '
                        'n=$(wc -l < "$STUB/args"); echo $((7000 + n))\n')
    _stub(b / "squeue", 'cat "$STUB/active" 2>/dev/null || true\n')
    _stub(b / "nvidia-smi", 'echo "${STUB_GPU:-NVIDIA L40S}"\n')
    if shutil.which("sha256sum") is None:  # macOS: the same checksum tool under another name
        _stub(b / "sha256sum", 'exec shasum -a 256 "$@"\n')
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "STUB": str(tmp_path), "HCX_ROOT": str(tmp_path / "HCX"),
           "USER": "u"}
    env.pop("SLURM_JOB_END_TIME", None)
    for t in (TAG, SWAP_TAG):
        r = subprocess.run(["bash", "pace/research/HCX_submit.sh", "prepare", t], cwd=repo, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
    return tmp_path, tmp_path / "HCX/exec" / TAG, env


def _submit(code, env, stage, **kw):
    return subprocess.run([str(code / "pace/research/HCX_submit.sh"), stage], env={**env, **kw}, capture_output=True, text=True)


def test_submit_flags_and_resume_guard(site):
    tmp, code, env = site
    r = _submit(code, env, "main-llama")
    assert r.returncode == 0, r.stdout + r.stderr
    args = (tmp / "args").read_text()
    for want in ("-p ice-gpu,coc-gpu", "--constraint=gpu-l40s", "--nice=500", "--deadline=2026-12-16T21:00:00",
                 "-t 5:00:00", "-J PAS-HCX-main-llama", "--export=ALL "):
        assert want in args, want
    assert "HCX_LIMIT_S=18000" in (tmp / "env").read_text()
    assert _submit(code, env, "main-llama").returncode == 1  # no silent second submission
    (tmp / "active").write_text("7001\n")
    assert "still active" in _submit(code, env, "main-llama", HCX_RESUBMIT="1").stdout
    (tmp / "active").write_text("")
    assert _submit(code, env, "main-llama", HCX_RESUBMIT="1").returncode == 0
    assert _submit(code, env, "main-llama", HCX_RESUBMIT="1").returncode == 0
    assert "twice" in _submit(code, env, "main-llama", HCX_RESUBMIT="1").stdout
    assert _submit(code, env, "main-mistral").returncode == 0  # independent of the other stage


def test_job_refusals_and_mock_run(site):
    tmp, code, env = site
    job = str(code / "pace/research/HCX_score.sbatch")
    e = {**env, "HCX_CODE": str(code), "HCX_MODEL": "llama3.1-8b", "HCX_RUN": "smoke", "HCX_MAX_STATES": "3",
         "HCX_LIMIT_S": "1800"}
    r = subprocess.run(["bash", job], env={**e, "STUB_GPU": "NVIDIA H200"}, capture_output=True, text=True)
    assert r.returncode == 2 and "need an L40S" in r.stdout
    # the scorer runs in mock mode through a wrapper, because the job unsets WF_MOCK_SCORE itself
    _stub(tmp / "bin/mockpy", f'WF_MOCK_SCORE=1 exec "{sys.executable}" "$@"\n')
    e["HCX_PY"] = str(tmp / "bin/mockpy")
    r = subprocess.run(["bash", job], env=e, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    out = tmp / "HCX/runs" / TAG / "smoke/llama3.1-8b"
    assert (out / "COMPLETE").exists()
    n = len((out / "scores_llama3.1-8b_shard00.jsonl").read_text().splitlines())
    r = subprocess.run(["bash", job], env=e, capture_output=True, text=True)  # resume: nothing is scored twice
    assert r.returncode == 0 and len((out / "scores_llama3.1-8b_shard00.jsonl").read_text().splitlines()) == n
    r = subprocess.run(["bash", job], env={**e, "HCX_RUN": "late", "HCX_LIMIT_S": "1"}, capture_output=True, text=True)
    assert r.returncode == 3 and not (tmp / "HCX/runs" / TAG / "late/llama3.1-8b/COMPLETE").exists()


def test_modified_exec_dir_refused(site):
    tmp, code, env = site
    f = code / "wf/research/natcons/score.py"
    f.chmod(0o644)
    f.write_text(f.read_text() + "\n")
    assert "modified" in _submit(code, env, "main-llama").stdout


def test_swapped_job_scores_only_the_third_prompt(site):
    tmp, main_code, env = site
    code = tmp / "HCX/exec" / SWAP_TAG
    assert "needs a swap-frozen tag" in _submit(main_code, env, "swap-llama").stdout
    assert "HCX_MAIN_TAG" in _submit(code, env, "swap-llama").stdout
    assert "needs a frozen tag" in _submit(code, env, "main-llama").stdout  # the main run cannot be repeated from here
    typo = _submit(code, env, "swap-llama", HCX_MAIN_TAG=TAG + "x", HCX_AFTER="7001")
    assert typo.returncode == 1 and "mistyped" in typo.stdout and not (tmp / "args").exists()
    assert "never submitted" in _submit(code, env, "swap-llama", HCX_MAIN_TAG=TAG, HCX_AFTER="7001").stdout
    assert _submit(main_code, env, "main-llama").returncode == 0  # job 7001
    assert "HCX_AFTER=7001" in _submit(code, env, "swap-llama", HCX_MAIN_TAG=TAG, HCX_AFTER="6999").stdout
    r = _submit(code, env, "swap-llama", HCX_MAIN_TAG=TAG, HCX_AFTER="7001")
    assert r.returncode == 0, r.stdout + r.stderr
    args = (tmp / "args").read_text()
    assert "--dependency=afterok:7001" in args and "-t 2:30:00" in args and "HCX_swap.sbatch" in args
    stub = dict(x.split("=", 1) for x in (tmp / "env").read_text().splitlines())
    _stub(tmp / "bin/mockpy", f'WF_MOCK_SCORE=1 exec "{sys.executable}" "$@"\n')
    e = {**env, **stub, "HCX_PY": str(tmp / "bin/mockpy")}
    job = str(code / "pace/research/HCX_swap.sbatch")
    r = subprocess.run(["bash", job], env=e, capture_output=True, text=True)
    assert r.returncode == 2 and "not COMPLETE" in r.stdout  # waits for the main run
    m = {**e, "HCX_CODE": str(main_code), "HCX_RUN": "main", "HCX_MAX_STATES": "0"}
    r = subprocess.run(["bash", str(main_code / "pace/research/HCX_score.sbatch")], env=m, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    main_scores = tmp / "HCX/runs" / TAG / "main/llama3.1-8b/scores_llama3.1-8b_shard00.jsonl"
    before = main_scores.read_bytes()
    r = subprocess.run(["bash", job], env=e, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    out = tmp / "HCX/runs" / SWAP_TAG / "swapped/llama3.1-8b"
    rows = [json.loads(x) for x in (out / "scores_llama3.1-8b_shard00.jsonl").read_text().splitlines()]
    main_rows = [json.loads(x) for x in before.decode().splitlines()]
    states = [json.loads(x) for x in gzip.open(code / "data/hc/admissible_states_swap_v1.jsonl.gz", "rt")]
    swap = {r["sid"] for r in states if r["swap"]}
    fill = {(r["sid"], c["action"]) for r in states for c in r["stress"] if c["reason"] == FILL}
    got = {(r["sid"], r["action"], r["prompt"]) for r in rows}
    had = {(r["sid"], r["action"], r["prompt"]) for r in main_rows}
    assert len(got) == len(rows) and not got & had and len(fill) == 2
    assert {k[:2] for k in got if k[2] != "swapped"} <= fill  # aware and blind only for the fill actions
    assert all((s, a, p) in got | had for s, a in fill for p in ("aware", "blind"))
    assert {k[:2] for k in got if k[2] == "swapped"} == {k[:2] for k in had if k[0] in swap} | {k for k in fill if k[0] in swap}
    assert main_scores.read_bytes() == before and (out / "COMPLETE").exists()
    n = len((tmp / "args").read_text().splitlines())
    r = _submit(code, env, "swap-llama", HCX_MAIN_TAG=TAG, HCX_RESUBMIT="1")  # the main run is COMPLETE: no dependency
    assert r.returncode == 0 and "afterok" not in (tmp / "args").read_text().splitlines()[n]
