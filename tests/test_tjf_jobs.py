"""TJF job scripts (pace/TJF_submit.sh, TJF_gpu.sbatch, TJF_agent.sbatch, TJF_cpu.sbatch) against stub Slurm commands:
sbatch strings (card, partition, constraint, memory, wall, exclusion list, comment), --dry-run, provenance refusals,
per-model skips, chain lengths and dependencies, the continuation guards, the clean-stop marker (only after SIGUSR1
without SIGTERM), the exact device-name check and the agent job's server-restart loop."""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from wf.research.tjf import params as PR

REPO = Path(__file__).resolve().parents[1]
EXCL = "atl1-1-03-004-21-0,atl1-1-03-004-23-0,atl1-1-02-003-31-0"
PY_BIN = str(Path(sys.executable).parent)

STUB_SBATCH = '''#!/usr/bin/env bash
if [[ -n "${STUB_FAIL:-}" && "$*" == *"${STUB_FAIL}"* ]]; then echo "stub: sbatch error" >&2; exit 1; fi
n=$(( $(wc -l < "$STUB_DIR/sbatch.log" 2>/dev/null || echo 0) + 1 ))
printf '%s\\n' "$*" >> "$STUB_DIR/sbatch.log"
printf '%s|%s|%s|%s\\n' "${TJF_PREV_JOB:-}" "${TJF_EXPECT_GPU:-}" "${TJF_STAGE:-}" "${TJF_DEVIATION_ID:-}" >> "$STUB_DIR/env.log"
echo $((9000 + n))
'''
STUB_SQUEUE = '''#!/usr/bin/env bash
cat "$STUB_DIR/queue" 2>/dev/null || true
'''
STUB_SCONTROL = '''#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$STUB_DIR/scontrol.log"
'''
SCRIPTS = ("TJF_submit.sh", "TJF_gpu.sbatch", "TJF_agent.sbatch", "TJF_cpu.sbatch")


def _git(code, *a):
    return subprocess.run(["git", "-C", str(code), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True,
                          capture_output=True, text=True).stdout


def _make_repo(dst, frozen=True, params_tag="research-TJF-params-test"):
    shutil.copytree(REPO / "wf", dst / "wf", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (dst / "pace").mkdir()
    for f in (*SCRIPTS, "_common.sh"):
        shutil.copy2(REPO / "pace" / f, dst / "pace" / f)
    (dst / ".gitignore").write_text("__pycache__/\n*.pyc\nlogs/\n")
    _git(dst, "init", "-q")
    _git(dst, "add", "-A")
    _git(dst, "commit", "-q", "-m", "design")
    if frozen:
        _git(dst, "tag", "research-TJF-design-frozen-test")
    (dst / "PARAMS.txt").write_text("params\n")
    _git(dst, "add", "PARAMS.txt")
    _git(dst, "commit", "-q", "-m", "params")
    if params_tag:
        _git(dst, "tag", params_tag)
    return dst


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    return _make_repo(tmp_path_factory.mktemp("code"))


def run_submit(code, tmp_path, *args, queue="", env_extra=None, games=True):
    stub = tmp_path / "stub"
    stub.mkdir(exist_ok=True)
    for name, txt in (("sbatch", STUB_SBATCH), ("squeue", STUB_SQUEUE), ("scontrol", STUB_SCONTROL)):
        (stub / name).write_text(txt)
        (stub / name).chmod(0o755)
    (stub / "queue").write_text(queue)
    root = tmp_path / "root"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("WF_", "TJF_"))}
    env.update(PATH=f"{stub}:{env['PATH']}", STUB_DIR=str(stub), TJF_ROOT=str(root), TJF_CODE=str(code),
               TJF_SERVE_ENV=str(Path(sys.executable).parents[1]), TJF_HF_CACHE=str(tmp_path / "hf"),
               TJF_DATA=str(tmp_path / "data"), PYTHONDONTWRITEBYTECODE="1")
    if games:
        env["TJF_GAMES"] = str(tmp_path / "games.json")
    env.update(env_extra or {})
    r = subprocess.run(["bash", str(code / "pace/TJF_submit.sh"), *args], env=env, capture_output=True, text=True)
    log = (stub / "sbatch.log").read_text().splitlines() if (stub / "sbatch.log").exists() else []
    envlog = (stub / "env.log").read_text().splitlines() if (stub / "env.log").exists() else []
    return r.returncode, r.stdout + r.stderr, log, root, envlog


def _arg(line, flag):
    m = re.search(rf"(?:^| ){re.escape(flag)}[= ](\S+)", line)
    return m.group(1) if m else None


def _smoke(root, m, h, ok=True, prec="fp32"):
    d = root / "scores" / m / "smoke"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"smoke_{prec}.json").write_text(json.dumps({"pass": ok, "projected_gpu_hours": h}))


def _episodes(root, which, agent, n, wall=60.0):
    d = root / "agents" / which / agent
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "episodes.jsonl", "w") as f:
        for i in range(n):
            f.write(json.dumps({"key": f"{'PF'[i % 2]}|g{i // 2}", "wall_seconds": wall}) + "\n")


# ------------------------------------------------------------------------------------------------ static checks

def test_exclusion_list_everywhere():
    assert ",".join(PR.EXCLUDE_NODES) == EXCL
    for f in ("TJF_gpu.sbatch", "TJF_agent.sbatch", "TJF_cpu.sbatch"):
        assert f"#SBATCH --exclude={EXCL}\n" in (REPO / "pace" / f).read_text(), f
    out = subprocess.run([sys.executable, "-m", "wf.research.tjf.params", "slurm", "qwen3-8b"], capture_output=True,
                         text=True, cwd=REPO, check=True).stdout.split()
    assert out == ["ice-gpu,coc-gpu", "gpu-l40s", "64", "44", "01:00:00", "06:00:00", "NVIDIA", "L40S"]
    for f in SCRIPTS:
        assert subprocess.run(["bash", "-n", str(REPO / "pace" / f)]).returncode == 0, f
        assert "/Users/" not in (REPO / "pace" / f).read_text()


# ------------------------------------------------------------------------------------------------ submit

def test_smoke_submits_every_judge_with_its_card(repo, tmp_path):
    rc, out, log, root, envlog = run_submit(repo, tmp_path, "smoke")
    assert rc == 0, out
    assert len(log) == len(PR.JUDGE_ORDER) == 7
    for line, m, e in zip(log, PR.JUDGE_ORDER, envlog):
        j = PR.JUDGES[m]
        assert _arg(line, "--exclude") == EXCL
        assert _arg(line, "-p") == PR.SLURM[j.device]["partition"]
        assert _arg(line, "--constraint") == PR.SLURM[j.device]["constraint"]
        assert _arg(line, "--mem") == f"{j.mem_gb}G" and _arg(line, "-t") == PR.SMOKE_WALL[j.device]
        assert f"--comment=TJF smoke {m}" in line and line.endswith("pace/TJF_gpu.sbatch")
        assert e == f"|{j.device}|smoke|"                                    # exact name with its space
    h200 = [x for x in log if "gpu-h200" in x]
    assert len(h200) == 2 and all(_arg(x, "-p") == "ice-gpu" and _arg(x, "-t") == "02:00:00" for x in h200)
    jl = (root / "jobs.txt").read_text().splitlines()
    assert [ln.split()[4] for ln in jl] == [str(9001 + i) for i in range(7)]
    assert [ln.split()[5] for ln in jl] == ["stage=smoke"] * 7
    assert [ln.split()[6] for ln in jl] == [f"model={m}" for m in PR.JUDGE_ORDER]
    assert all(ln.split()[2] == "research-TJF-params-test" for ln in jl)
    # queued job, or an existing smoke record: skipped; a gate marker does not skip, a refusal marker does
    q = "\n".join(ln.split()[4] for ln in jl if "model=qwen3-8b" in ln)
    _smoke(root, "llama3.1-8b", 1.0)
    PR.mark_not_assessable(root / "scores", "mistral-7b-v0.3", "G1", "A/event", "test")
    PR.mark_refused(root / "scores", "olmo2-7b-instruct", "tokenization", "test")
    os.remove(root / "jobs.txt")
    (root / "jobs.txt").write_text("\n".join(ln for ln in jl if "model=qwen3-8b" in ln) + "\n")
    rc, out, log2, _, _ = run_submit(repo, tmp_path, "smoke", queue=q + "\n")
    assert rc == 0, out
    new = log2[len(log):]
    assert "qwen3-8b: TJF judge job(s) 9001 queued or running; skipped" in out
    assert "llama3.1-8b: smoke_fp32.json exists (passed); skipped" in out
    assert "olmo2-7b-instruct: refusal marker exists" in out
    assert sorted(x.split("--comment=TJF smoke ")[1].split()[0] for x in new) == \
        sorted(["qwen3.5-9b", "mistral-7b-v0.3", "gemma4-31b-it", "qwen3.8-27b"])


def test_dry_run_prints_and_writes_nothing(repo, tmp_path):
    _smoke(tmp_path / "root", "qwen3.8-27b", 10.0)
    rc, out, log, root, _ = run_submit(repo, tmp_path, "--dry-run", "main", "qwen3.8-27b")
    assert rc == 0, out
    assert log == [] and not (root / "jobs.txt").exists() and not (root / "logs").exists()
    dry = [ln.replace("\\,", ",") for ln in out.splitlines() if ln.startswith("DRY-RUN:")]   # %q escapes commas
    # ceil(1.3 * 10 / (478 / 60 - 0.25)) = 2 continuations
    assert len(dry) == 3
    assert all("TJF_EXPECT_GPU=NVIDIA\\ H200" in ln and "sbatch --parsable --export=ALL" in ln for ln in dry)
    assert all(_arg(ln, "--exclude") == EXCL and _arg(ln, "-t") == "08:00:00" and _arg(ln, "-p") == "ice-gpu"
               for ln in dry)
    assert "TJF_PREV_JOB= " in dry[0] and "TJF_PREV_JOB=DRY1" in dry[1] and "--dependency=afterany:DRY2" in dry[2]
    assert dry[0].index("TJF_ROOT=") < dry[0].index(" sbatch ")                 # variables in front of sbatch
    rc, out, log, root, _ = run_submit(repo, tmp_path, "--dry-run", "agent-smoke", "qwen3-8b")
    assert rc == 0 and log == [] and "TJF_STAGE=agent-smoke" in out and "pace/TJF_agent.sbatch" in out, out


@pytest.mark.parametrize("case", ["untagged", "dirty", "no-frozen-ancestor", "deviation-tag"])
def test_provenance(tmp_path, case):
    code = tmp_path / "c"
    code.mkdir()
    if case == "untagged":
        _make_repo(code, params_tag=None)
    elif case == "no-frozen-ancestor":
        _make_repo(code, frozen=False)
    elif case == "deviation-tag":
        _make_repo(code)
        (code / "FIX.txt").write_text("x\n")
        _git(code, "add", "FIX.txt")
        _git(code, "commit", "-q", "-m", "fix")
        _git(code, "tag", "research-TJF-deviation-D1-test")
    else:
        _make_repo(code)
        (code / "PARAMS.txt").write_text("changed\n")
    rc, out, log, _, _ = run_submit(code, tmp_path, "smoke", "qwen3-8b")
    if case == "deviation-tag":
        assert rc == 0 and len(log) == 1, out
        return
    assert rc == 1 and log == [], out
    assert {"untagged": "not at a TJF params or deviation tag", "dirty": "dirty checkout",
            "no-frozen-ancestor": "no TJF design-frozen tag is an ancestor"}[case] in out


def test_main_needs_passed_smoke_and_chains(repo, tmp_path):
    root = tmp_path / "root"
    _smoke(root, "qwen3-8b", 5.0)            # ceil(1.3 * 5 / 7.7167) = 1
    _smoke(root, "llama3.1-8b", 200.0)       # capped at CHAIN_MAX
    _smoke(root, "qwen3.5-9b", 1.0, ok=False)
    rc, out, log, root, envlog = run_submit(repo, tmp_path, "main", "qwen3-8b", "llama3.1-8b", "qwen3.5-9b",
                                            "mistral-7b-v0.3")
    assert rc == 2, out
    assert "REFUSED qwen3.5-9b: smoke_fp32.json failed" in out and "REFUSED mistral-7b-v0.3: smoke_fp32.json no-smoke" in out
    assert len(log) == 2 + 1 + PR.CHAIN_MAX
    deps = [_arg(x, "--dependency") for x in log]
    assert deps == [None, "afterany:9001", None] + [f"afterany:{9003 + i}" for i in range(PR.CHAIN_MAX)]
    assert [e.split("|")[0] for e in envlog] == ["", "9001", ""] + [str(9003 + i) for i in range(PR.CHAIN_MAX)]
    assert all(_arg(x, "-t") == "08:00:00" and _arg(x, "--exclude") == EXCL for x in log)
    jl = (root / "jobs.txt").read_text().splitlines()
    assert [ln.split()[7] for ln in jl][:3] == ["prev=-", "prev=9001", "prev=-"]
    # DONE skips; TJF_CHAIN overrides
    (root / "scores" / "qwen3-8b" / "DONE_A.json").write_text("{}")
    os.remove(root / "jobs.txt")
    rc, out, log2, _, _ = run_submit(repo, tmp_path, "main", "qwen3-8b", "llama3.1-8b", env_extra={"TJF_CHAIN": "0"})
    assert rc == 0 and "qwen3-8b: DONE_A.json exists; skipped" in out and len(log2) == len(log) + 1, out
    rc, out, _, _, _ = run_submit(repo, tmp_path, "project", "qwen3-8b", "qwen3.5-9b")
    assert rc == 0 and "qwen3-8b passed 5.0 1" in out and "qwen3.5-9b failed nan nan" in out, out


def test_bf16_fallback_needs_a_deviation_id(repo, tmp_path):
    rc, out, log, _, _ = run_submit(repo, tmp_path, "smoke", "gemma4-31b-it", env_extra={"TJF_DEVIATION_ID": "D3"})
    assert rc == 1 and log == [] and "is not a deviation id" in out
    _smoke(tmp_path / "root", "gemma4-31b-it", 1.0, ok=False)          # the fp32 smoke exists (I5 failed)
    rc, out, log, root, envlog = run_submit(repo, tmp_path, "smoke", "gemma4-31b-it",
                                            env_extra={"TJF_DEVIATION_ID": "TJF-D3"})
    assert rc == 0 and len(log) == 1 and envlog[0].endswith("|smoke|TJF-D3"), out
    _smoke(root, "gemma4-31b-it", 2.0, prec="bf16")
    rc, out, log, _, envlog = run_submit(repo, tmp_path, "main", "gemma4-31b-it", env_extra={"TJF_DEVIATION_ID": "TJF-D3"},
                                         queue="")
    assert rc == 0 and envlog[-1].endswith("|main|TJF-D3"), out


def test_agent_modes(repo, tmp_path):
    rc, out, log, _, _ = run_submit(repo, tmp_path, "agent-smoke", games=False)
    assert rc != 0 and log == [] and "TJF_GAMES" in out
    rc, out, log, root, envlog = run_submit(repo, tmp_path, "agent-smoke")
    assert rc == 0 and len(log) == len(PR.AGENTS), out
    for line, m in zip(log, PR.AGENTS):
        dev = PR.JUDGES[m].device
        assert _arg(line, "-t") == PR.AGENT_WALL[dev] and _arg(line, "--exclude") == EXCL
        assert line.endswith("pace/TJF_agent.sbatch") and f"--comment=TJF agent-smoke {m}" in line
    os.remove(root / "jobs.txt")
    _episodes(root, "smoke", "qwen3-8b", 2 * PR.PILOT_SMOKE_GAMES, wall=60.0)
    _episodes(root, "smoke", "llama3.1-8b", 3)
    rc, out, log2, _, envlog = run_submit(repo, tmp_path, "agent-pilot", "qwen3-8b", "llama3.1-8b")
    assert rc == 2 and "REFUSED llama3.1-8b: agent smoke incomplete (3/10)" in out, out
    # 60 s x 300 episodes = 5 h; ceil(1.3 * 5 / ((360 - 2) / 60 - 0.25)) = 2 continuations
    new = log2[len(log):]
    assert len(new) == 3 and [_arg(x, "--dependency") for x in new][1:] == [f"afterany:{9006}", f"afterany:{9007}"]
    rc, out, _, _, _ = run_submit(repo, tmp_path, "agent-smoke", "qwen3-8b")
    assert "agent smoke complete (10 episodes); skipped" in out


def test_launch_failure_does_not_stop_other_models(repo, tmp_path):
    rc, out, log, _, _ = run_submit(repo, tmp_path, "smoke", env_extra={"STUB_FAIL": "gpu-h200"})
    assert rc == 1 and "LAUNCH FAILED gemma4-31b-it" in out and "LAUNCH FAILED qwen3.8-27b" in out, out
    assert len(log) == 5 and all(_arg(x, "--constraint") == "gpu-l40s" for x in log)
    t = tmp_path / "m"
    t.mkdir()
    _smoke(t / "root", "qwen3-8b", 5.0)
    rc, out, log, _, _ = run_submit(repo, t, "main", "qwen3-8b", env_extra={"STUB_FAIL": "afterany"})
    assert rc == 1 and len(log) == 1 and "continuation 1 of 1" in out, out


def test_cpu_modes(repo, tmp_path):
    rc, out, log, _, envlog = run_submit(repo, tmp_path, "g4")
    assert rc == 0 and len(log) == 1 and _arg(log[0], "-p") == "ice-cpu" and "--gres" not in log[0], out
    assert _arg(log[0], "--exclude") == EXCL and log[0].endswith("pace/TJF_cpu.sbatch") and envlog[0].endswith("|g4|")
    rc, out, log, _, _ = run_submit(repo, tmp_path, "agent-readout", "pilot")
    assert rc == 0 and len(log) == 2, out


# ------------------------------------------------------------------------------------------------ job scripts

def _block(script, start, end_re):
    txt = (REPO / "pace" / script).read_text()
    i = txt.index(start)
    m = re.compile(end_re, re.M).search(txt, i)
    return txt[i:m.end()]


def _bash(body, env_extra, tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TJF_", "SLURM_"))}
    env.update({"PATH": f"{PY_BIN}:{env['PATH']}", "PYTHONPATH": str(REPO), **env_extra})
    scr = "set -euo pipefail\n" + body + "\necho PROCEED\n"
    r = subprocess.run(["bash", "-c", scr], env=env, capture_output=True, text=True, cwd=tmp_path)
    return r.returncode, r.stdout + r.stderr


def test_gpu_continuation_guard(tmp_path):
    block = _block("TJF_gpu.sbatch", "# continuation job (main only)", r"^fi$")
    root = tmp_path / "root"
    (root / "logs" / "chain").mkdir(parents=True)
    env = dict(ROOT=str(root), MODEL="qwen3-8b", STAGE="main", POP="A", M=str(root / "scores/qwen3-8b"),
               TJF_PREV_JOB="9001")
    rc, out = _bash(block, env, tmp_path)
    assert rc == 2 and "did not end in a clean stop" in out and "PROCEED" not in out
    (root / "logs/chain/9001.clean_stop").write_text("x")
    rc, out = _bash(block, env, tmp_path)
    assert rc == 0 and "PROCEED" in out
    PR.mark_not_assessable(root / "scores", "qwen3-8b", "G2", "A/full", "test")    # a gate marker: still resumes
    rc, out = _bash(block, env, tmp_path)
    assert rc == 0 and "PROCEED" in out
    PR.mark_refused(root / "scores", "qwen3-8b", "tokenization", "test")
    rc, out = _bash(block, env, tmp_path)
    assert rc == 0 and "refusal marker" in out and "PROCEED" not in out
    shutil.rmtree(root / "scores" / "status")
    (root / "scores/qwen3-8b/DONE_A.json").parent.mkdir(parents=True, exist_ok=True)
    (root / "scores/qwen3-8b/DONE_A.json").write_text("{}")
    os.remove(root / "logs/chain/9001.clean_stop")
    rc, out = _bash(block, env, tmp_path)
    assert rc == 0 and "done; nothing to do" in out and "PROCEED" not in out
    rc, out = _bash(block, {**env, "TJF_PREV_JOB": ""}, tmp_path)
    assert rc == 0 and "PROCEED" in out                       # not a continuation
    rc, out = _bash(block, {**env, "STAGE": "smoke"}, tmp_path)
    assert rc == 2 and "main stage only" in out


def test_agent_continuation_guard(tmp_path):
    block = _block("TJF_agent.sbatch", "# continuation job (agent-pilot only)", r"^fi$")
    root = tmp_path / "root"
    (root / "logs" / "chain").mkdir(parents=True)
    out_dir = root / "agents" / "pilot"
    env = dict(ROOT=str(root), MODEL="qwen3-8b", STAGE="agent-pilot", OUT=str(out_dir), TJF_PREV_JOB="9001")
    _episodes(root, "pilot", "qwen3-8b", 299)
    rc, out = _bash(block, env, tmp_path)
    assert rc == 2 and "did not end in a clean stop" in out
    _episodes(root, "pilot", "qwen3-8b", 300)
    rc, out = _bash(block, env, tmp_path)
    assert rc == 0 and "pilot complete" in out and "PROCEED" not in out


@pytest.mark.parametrize("script", ["TJF_gpu.sbatch", "TJF_agent.sbatch"])
@pytest.mark.parametrize("name,ok", [("NVIDIA L40S", True), ("NVIDIA L40S-48GB", False), ("NVIDIA A100-SXM4-80GB", False)])
def test_exact_device_name(tmp_path, script, name, ok):
    block = _block(script, "read -r _ _ MEM_GB GPU_MIN_GB", r'^\[\[ "\$\{gname\}".*$')
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "nvidia-smi").write_text(f"#!/usr/bin/env bash\necho '{name}'\n")
    (stub / "nvidia-smi").chmod(0o755)
    rc, out = _bash(block, dict(MODEL="qwen3-8b", EXPECT="NVIDIA L40S", PATH=f"{stub}:{PY_BIN}:{os.environ['PATH']}"),
                    tmp_path)
    assert (rc == 0 and "PROCEED" in out) if ok else (rc == 2 and "refused" in out), out
    rc, out = _bash(block, dict(MODEL="qwen3-8b", EXPECT="NVIDIA H200", PATH=f"{stub}:{PY_BIN}:{os.environ['PATH']}"),
                    tmp_path)
    assert rc == 2 and "is not the parameters'" in out


SIG_HARNESS = r'''
ROOT="$PWD/root"; mkdir -p "$ROOT/logs/chain"; STAGE=main; MODEL=m; POP=A
child() { trap 'sleep 1; exit 3' USR1 TERM; touch "$PWD/started"; while true; do sleep 0.1; done; }
'''


@pytest.mark.parametrize("signals,marker", [(["USR1"], True), (["USR1", "TERM"], False), (["TERM"], False)])
def test_clean_stop_marker_only_after_usr1_without_term(tmp_path, signals, marker):
    fns = _block("TJF_gpu.sbatch", 'LOCAL=""', r"^trap 'forward USR1' USR1$")
    post = _block("TJF_gpu.sbatch", "if (( rc == 3 )); then", r"^fi$")
    body = SIG_HARNESS + fns + "\nrc=0\nrun_bg child || rc=$?\necho RC=$rc\n" + post
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TJF_", "SLURM_"))}
    env["SLURM_JOB_ID"] = "777"
    p = subprocess.Popen(["bash", "-c", "set -euo pipefail\n" + body], env=env, cwd=tmp_path, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    for _ in range(100):
        if (tmp_path / "started").exists():
            break
        time.sleep(0.05)
    for s in signals:
        p.send_signal(getattr(signal, f"SIG{s}"))
        time.sleep(0.3)
    out, _ = p.communicate(timeout=20)
    assert p.returncode == 0 and "RC=3" in out, out
    assert (tmp_path / "root/logs/chain/777.clean_stop").exists() is marker, out
    assert ("CLEAN STOP" in out) is marker


LOOP_HARNESS = r'''
GOT_USR1=0; GOT_TERM=0; CHILD=""; GIVE_UP=3; PER_SERVER=10; GAMES=g; OUT=o; EXPECT=e; MODEL=m; NARG=()
run_bg() { "$@"; }
start_alfworld_server() { echo START >> "$PWD/calls"; }
stop_alfworld_server() { echo STOP >> "$PWD/calls"; }
ensure_vllm() { echo ENSURE >> "$PWD/calls"; }
stop_vllm() { :; }; start_vllm() { :; }
python() { local i; i=$(wc -l < "$PWD/codes.used" 2>/dev/null || echo 0); i=$((i + 1))
  echo x >> "$PWD/codes.used"; return "$(sed -n "${i}p" "$PWD/codes")"; }
'''


@pytest.mark.parametrize("codes,final,plays,ensures", [
    ([5, 6, 6, 0], 0, 4, 2),          # restarts, two harness errors, then done
    ([6, 6, 6], 6, 3, 2),             # three harness errors in a row: give up
    ([6, 6, 5, 6, 6, 0], 0, 6, 4),    # a completed server batch resets the count
    ([4], 4, 1, 0),                   # refused: no retry
    ([3], 3, 1, 0),                   # clean stop
])
def test_agent_server_loop(tmp_path, codes, final, plays, ensures):
    loop = _block("TJF_agent.sbatch", "rc=0; errs=0", r"^done$")
    (tmp_path / "codes").write_text("\n".join(map(str, codes)) + "\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TJF_", "SLURM_"))}
    r = subprocess.run(["bash", "-c", "set -euo pipefail\n" + LOOP_HARNESS + loop + "\necho FINAL=$rc\n"], env=env,
                       cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0 and f"FINAL={final}" in r.stdout, r.stdout + r.stderr
    calls = (tmp_path / "calls").read_text().split()
    assert calls.count("START") == plays == calls.count("STOP") and calls.count("ENSURE") == ensures
