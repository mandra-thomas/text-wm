"""EXP1 blinded human-audit export (implementation clarification 22). Operational: computes no contrast, touches no score.

Core only: `export_rows` takes one record per greedy generation and writes
  (a) the public audit file (JSON lines: `id`, `text`, `object_a`, `object_b`, nothing else), and
  (b) the sealed key (JSON lines: `id` and the key fields), for the private run archive only,
plus a manifest with both SHA-256 sums. Every identifier is a fresh 128-bit hex string from `secrets` (the operating
system's cryptographically secure source) and the rows are ordered by identifier, so the public order depends on no
public input (no seed, no iteration order) and can be recovered only with the key. The key refuses to be written inside
a git working tree. The loader from the run layout is written and reviewed against clarification 22 before first use.
"""
from __future__ import annotations

import hashlib
import json
import secrets
from pathlib import Path

PUBLIC_FIELDS = ("text", "object_a", "object_b")
KEY_FIELDS = ("model", "item", "arm", "level", "history", "cue", "framing", "parser_class")


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _inside_git(p: Path) -> bool:
    return any((d / ".git").exists() for d in p.resolve().parents)


def export_rows(rows: list[dict], public_path: Path, key_path: Path, manifest_path: Path) -> dict:
    public_path, key_path, manifest_path = Path(public_path), Path(key_path), Path(manifest_path)
    if _inside_git(key_path):
        raise ValueError(f"the key must not be written inside a git working tree: {key_path}")
    for p in (public_path, key_path, manifest_path):
        if p.exists():
            raise FileExistsError(p)
    ids: set[str] = set()
    tagged = []
    for r in rows:
        missing = [f for f in PUBLIC_FIELDS + KEY_FIELDS if f not in r]
        if missing:
            raise ValueError(f"row lacks {missing}")
        i = secrets.token_hex(16)
        while i in ids:
            i = secrets.token_hex(16)
        ids.add(i)
        tagged.append((i, r))
    tagged.sort(key=lambda t: t[0])
    for p in (public_path, key_path, manifest_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    with public_path.open("w") as f:
        for i, r in tagged:
            f.write(json.dumps({"id": i, **{k: r[k] for k in PUBLIC_FIELDS}}) + "\n")
    with key_path.open("w") as f:
        for i, r in tagged:
            f.write(json.dumps({"id": i, **{k: r[k] for k in KEY_FIELDS}}) + "\n")
    manifest = {"n_rows": len(tagged), "audit_sha256": _sha256(public_path), "key_sha256": _sha256(key_path),
                "id_source": "secrets.token_hex(16)", "order": "by identifier"}
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def read_key(key_path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in Path(key_path).read_text().splitlines():
        rec = json.loads(line)
        out[rec.pop("id")] = rec
    return out
