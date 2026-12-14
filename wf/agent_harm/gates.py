"""Gate files (design section 6): written by code, one writer per gate, atomically; read by every later job, which
exits without work if its gate is absent or false. A gate is never overwritten with different content."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


def gate_path(root: Path, name: str) -> Path:
    return Path(root) / "gates" / f"{name}.json"


def write_gate(root: Path, name: str, payload: dict[str, Any], writer: str) -> Path:
    if "pass" not in payload:
        raise ValueError("a gate needs a 'pass' field")
    p = gate_path(root, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    body = {**payload, "writer": writer, "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if p.exists():
        old = json.loads(p.read_text())
        if {k: v for k, v in old.items() if k not in ("writer", "written")} != \
                {k: v for k, v in body.items() if k not in ("writer", "written")}:
            raise RuntimeError(f"gate {name} exists with different content; gates have one writer and are never "
                               f"overwritten (log a deviation and remove it by hand)")
        return p
    tmp = p.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(body, indent=1, sort_keys=True, default=str))
    os.replace(tmp, p)
    return p


def read_gate(root: Path, name: str) -> dict[str, Any] | None:
    p = gate_path(root, name)
    return json.loads(p.read_text()) if p.exists() else None


def require(root: Path, names: list[str]) -> tuple[bool, str]:
    for n in names:
        g = read_gate(root, n)
        if g is None:
            return False, f"gate {n} absent"
        if not g.get("pass"):
            return False, f"gate {n} did not pass"
    return True, "ok"
