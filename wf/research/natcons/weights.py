"""Node-local weights for the natcons stronger roster (wave B route A): download the pinned snapshot to node-local
disk, check free space first, hash every file against the committed manifest, refuse the shared file system.

    python -m wf.research.natcons.weights --model TAG --cache DIR --out RECORD.json

Copied from `origin/research/paperA-legit-semantic:wf/research/ls/weights.py` (blob bade4e27) with only this docstring
and the roster lookup in `main` changed; its manifests (`weights_manifests/`, same revisions as
`wf/research/natcons/wm_models.py`) and functions come unchanged from
`origin/families-waveb-serve2-rescore:wf/tools/weights_manifest.py` (wave B review 1, M3, S1, S2), which downloaded and
verified these exact snapshots on ICE in November 2026. The shared cache on ICE holds only these models' config and
tokenizer files (coordinator, 2026-12-14), and shared scratch has no room for their weights.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Callable



MANIFEST_DIR = Path(__file__).resolve().parent / "weights_manifests"
DISK_MARGIN = 0.10  # review 1, S2: free space must exceed the manifest's total by this share before a download
SHARED_STORAGE = "/storage"  # review 1, S1: node-local weights must never land on the shared file system
CHUNK = 16 * 1024 * 1024


def manifest_path(hf_id: str) -> Path:
    return MANIFEST_DIR / (hf_id.replace("/", "__") + ".json")


def load_manifest(hf_id: str, revision: str, folder: Path | None = None) -> dict[str, Any]:
    """The committed manifest of `hf_id`, which must be for exactly `revision`."""
    path = (folder / (hf_id.replace("/", "__") + ".json")) if folder else manifest_path(hf_id)
    if not path.is_file():
        raise FileNotFoundError(f"no weights manifest for {hf_id}: {path}")
    m = json.loads(path.read_text(encoding="utf-8"))
    if m.get("hf_id") != hf_id or m.get("revision") != revision:
        raise ValueError(f"{path} is for {m.get('hf_id')}@{m.get('revision')}, not {hf_id}@{revision}")
    if not m.get("files"):
        raise ValueError(f"{path} lists no files")
    return m


def refuse_shared_storage(path: str | os.PathLike) -> str:
    """The resolved folder, or SystemExit if it is on the shared file system (/storage), where node-local weights
    would use the scratch quota and outlive the job."""
    real = os.path.realpath(os.fspath(path))
    if real == SHARED_STORAGE or real.startswith(SHARED_STORAGE + "/"):
        raise SystemExit(f"node-local weights asked for, but {path} resolves to {real}, on the shared file system")
    return real


def check_disk(folder: str | os.PathLike, manifest: dict[str, Any],
               usage: Callable[[str], Any] = shutil.disk_usage) -> dict[str, Any]:
    """Free space in `folder` against the manifest's total size plus DISK_MARGIN (review 1, S2)."""
    need = math.ceil(manifest["total_bytes"] * (1 + DISK_MARGIN))
    free = usage(os.fspath(folder)).free
    return {"ok": free >= need, "free_bytes": free, "needed_bytes": need, "manifest_total_bytes": manifest["total_bytes"]}


def file_digest(path: str | os.PathLike, kind: str) -> str:
    """The content hash a manifest records: "sha256" (Git LFS files) or "git_sha1" (the Git blob id of a small file)."""
    if kind not in ("sha256", "git_sha1"):
        raise ValueError(f"unknown hash kind {kind!r}")
    size = os.path.getsize(path)
    h = hashlib.sha256() if kind == "sha256" else hashlib.sha1(b"blob %d\0" % size)
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _kind(entry: dict[str, Any]) -> str:
    return "sha256" if entry.get("sha256") else "git_sha1"


def snapshot_files(folder: str | os.PathLike) -> dict[str, str]:
    """{path relative to the snapshot folder: the real file it resolves to} for every file under the folder (the Hub
    cache keeps symlinks to blobs there)."""
    root = Path(folder)
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = os.path.realpath(p)
    return out


def verify_snapshot(folder: str | os.PathLike, manifest: dict[str, Any],
                    digest: Callable[[str, str], str] = file_digest) -> dict[str, Any]:
    """Hash every file of a downloaded snapshot and compare with the manifest. Fails on a missing file, an extra
    file, a size that differs, or a hash that differs; the record holds every file's size and hash as found."""
    want = {f["name"]: f for f in manifest["files"]}
    have = snapshot_files(folder)
    problems = [f"missing: {n}" for n in sorted(set(want) - set(have))]
    problems += [f"extra: {n}" for n in sorted(set(have) - set(want))]
    files: dict[str, Any] = {}
    for name in sorted(set(want) & set(have)):
        entry, real = want[name], have[name]
        kind = _kind(entry)
        size = os.path.getsize(real)
        rec = {"size": size, kind: None}
        if size != entry["size"]:
            problems.append(f"size: {name} is {size} bytes, the manifest says {entry['size']}")
        else:
            rec[kind] = digest(real, kind)
            if rec[kind] != entry[kind]:
                problems.append(f"hash: {name} {kind} {rec[kind]} differs from the manifest's {entry[kind]}")
        files[name] = rec
    return {"ok": not problems, "problems": problems[:50], "n_problems": len(problems), "n_files": len(files),
            "total_bytes": sum(f["size"] for f in files.values()), "files": files,
            "manifest": {"hf_id": manifest["hf_id"], "revision": manifest["revision"], "n_files": len(want),
                         "total_bytes": manifest["total_bytes"]}}


# ---------------- building a manifest (Hub metadata only) ----------------



# ---------------- the download (LS) ----------------

ALLOW = ["*.json", "*.safetensors", "*.model", "*.model.v3", "*.jinja", "merges.txt"]
IGNORE = ["original/*", "consolidated*", "*.pth", "*.bin", "*.gguf", "*.msgpack", "*.h5"]


def fetch(hf_id: str, revision: str, cache: str) -> dict[str, Any]:
    """Download one pinned snapshot into `cache` (node-local only) and verify it against its manifest."""
    from huggingface_hub import snapshot_download

    refuse_shared_storage(cache)
    m = load_manifest(hf_id, revision)
    if m.get("allow_patterns") != ALLOW or m.get("ignore_patterns") != IGNORE:
        raise SystemExit(f"{hf_id}: the manifest was built with other file patterns")
    out: dict[str, Any] = {"hf_id": hf_id, "revision": revision, "disk": check_disk(cache, m)}
    if not out["disk"]["ok"]:
        raise SystemExit(f"{hf_id}: not enough node-local disk: {out['disk']}")
    path = snapshot_download(repo_id=hf_id, revision=revision, cache_dir=cache, allow_patterns=ALLOW,
                             ignore_patterns=IGNORE)
    if Path(path).name != revision:
        raise SystemExit(f"{hf_id}: downloaded {path}, not revision {revision}")
    out["verify"] = verify_snapshot(path, m)
    if not out["verify"]["ok"]:
        raise SystemExit(f"{hf_id}: files differ from the manifest: {out['verify']['problems'][:5]}")
    return out


def main(argv: list[str] | None = None) -> int:
    from wf.research.natcons.wm_models import ROSTER

    ap = argparse.ArgumentParser(prog="wf.research.natcons.weights")
    ap.add_argument("--model", required=True, choices=sorted(ROSTER))
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    spec = ROSTER[a.model]
    if spec.weights != "local":
        raise SystemExit(f"{a.model} is read from the shared cache, not downloaded")
    rec = fetch(spec.hf_id, spec.revision, a.cache)
    Path(a.out).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(f"{a.model}: {rec['verify']['n_files']} files verified", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
