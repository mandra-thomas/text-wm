"""Atomic, resumable files for PAR (the Paper A conventions: per-unit appends, torn-tail repair, atomic DONE)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any


def write_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def repair_tail(path: Path) -> bool:
    """Cut a torn last line (a job killed while writing); True if something was cut."""
    if not path.exists():
        return False
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return False
    with path.open("r+b") as f:
        f.truncate(data.rfind(b"\n") + 1)
    return True


def read_jsonl(path: Path) -> list[dict]:
    """Records; a torn last line is dropped, any other bad line refused."""
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    out = []
    for i, x in enumerate(lines):
        if not x.strip():
            continue
        try:
            out.append(json.loads(x))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break
            raise SystemExit(f"{path}: line {i + 1} is not JSON")
    return out


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state(cwd: str | None = None) -> dict:
    def run(*a: str) -> str:
        try:
            return subprocess.run(["git", *a], capture_output=True, text=True, check=True, cwd=cwd).stdout.strip()
        except Exception:  # noqa: BLE001 - outside a checkout
            return ""
    return {"commit": run("rev-parse", "HEAD"),
            "clean": run("status", "--porcelain", "--untracked-files=normal", "--", "wf", "pace", "scripts") == ""
            and run("status", "--porcelain", "--untracked-files=no") == "",
            "tag": run("describe", "--tags", "--exact-match", "HEAD")}
