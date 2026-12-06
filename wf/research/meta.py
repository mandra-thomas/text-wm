"""run_meta.json for every Workstream A job (notes/research/README.md, "Every job records")."""
from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO, timeout=120).stdout.strip()
    except Exception as e:  # noqa: BLE001 - metadata must never kill a job
        return f"unavailable: {e}"


def _packages() -> dict:
    from importlib import metadata

    out = {}
    for name in ("torch", "transformers", "peft", "safetensors", "accelerate", "tokenizers", "numpy"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def collect(seed=None, models: dict | None = None, inputs: list | None = None, extra: dict | None = None) -> dict:
    freeze = _run([sys.executable, "-m", "pip", "freeze"])
    dirty = _run(["git", "status", "--porcelain"])
    return {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array": [os.environ.get("SLURM_ARRAY_JOB_ID"), os.environ.get("SLURM_ARRAY_TASK_ID")],
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "clean_tree": dirty == "",
        "dirty_files": dirty.splitlines()[:20],
        "gpu": _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
        "python": sys.version.split()[0],
        "env_prefix": sys.prefix,
        "pip_freeze_sha256": hashlib.sha256(freeze.encode()).hexdigest(),
        "packages": _packages(),  # pip freeze is empty in the uv environments (D-ENV-1); read the versions directly
        "a_backbone": os.environ.get("A_BACKBONE"),
        "seed": seed,
        "models": models or {},
        "inputs": {str(p): sha256_file(p) for p in (inputs or []) if Path(p).is_file()},
        **(extra or {}),
    }


def write(path: str | Path, **kw) -> dict:
    meta = collect(**kw)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(meta, indent=1))
    return meta
