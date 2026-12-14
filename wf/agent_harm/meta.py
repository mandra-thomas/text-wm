"""Run records: commit, dirty tree, GPU, software stack, seeds, configuration and input hashes (shared rules)."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any

PACKAGES = ("torch", "transformers", "peft", "vllm", "numpy", "requests", "accelerate")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, timeout=30,
                              cwd=Path(__file__).resolve().parents[2]).stdout.strip()
    except Exception:
        return ""


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def versions() -> dict[str, str | None]:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def gpu() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def run_meta(cfg: dict[str, Any], inputs: dict[str, Path | None], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "commit": _git("rev-parse", "HEAD"),
        "dirty_files": [ln for ln in _git("status", "--porcelain").splitlines() if ln.strip()],
        "gpu": gpu(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "env_prefix": sys.prefix,
        "packages": versions(),
        "config": cfg,
        "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest(),
        "inputs": {k: (file_sha(Path(v)) if v and Path(v).exists() else None) for k, v in inputs.items()},
        "mock": {k: os.environ.get(k) for k in ("WF_MOCK_ENV", "WF_MOCK_AGENT", "WF_MOCK_SCORE")},
        **(extra or {}),
    }


def check_gpu(required: str = "L40S") -> tuple[bool, str]:
    name = gpu()
    return (required in name, name)
