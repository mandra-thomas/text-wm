"""Crash-safe records: JSON lines, trace token ids compressed inside the line (zlib + base64 of little-endian uint32).
Append, torn-tail repair and atomic writes are LS's (`wf.research.ls.score`)."""
from __future__ import annotations

import base64
import zlib
from pathlib import Path

import numpy as np

from wf.research.ls.score import append_jsonl, file_sha, read_jsonl, repair_tail, write_atomic  # noqa: F401


def pack(ids: list[int]) -> str:
    return base64.b64encode(zlib.compress(np.asarray(ids, dtype="<u4").tobytes(), 9)).decode()


def unpack(s: str) -> list[int]:
    return np.frombuffer(zlib.decompress(base64.b64decode(s)), dtype="<u4").tolist()


def load_traces(path: Path) -> dict[str, dict]:
    """key -> {"ids", "end"} from the per-round segments: "end" is "natural" (the model closed the block), "eos" (it ended
    its turn without closing it) or "open" (still reasoning at the last round's boundary)."""
    out: dict[str, dict] = {}
    for r in read_jsonl(path):
        t = out.setdefault(r["key"], {"ids": [], "end": "open", "rounds": 0})
        if r["start"] != len(t["ids"]) or t["end"] != "open":
            raise SystemExit(f"{path}: segments of {r['key']} do not follow each other")
        t["ids"] += unpack(r["ids"])
        t["end"], t["rounds"] = r["end"], t["rounds"] + 1
    return out
