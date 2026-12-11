"""Study T: where a checkpoint's weights come from, with provenance (design section 9; coordinator approval
2026-12-11).

Shared checkpoints are read from the shared ICE cache (offline). Local checkpoints (OLMo-2 SFT and DPO, 7B and 1B;
Tulu 3 SFT, DPO and RL) are downloaded inside the scoring job to node-local /tmp at the pinned revision, Workstream C's
mechanism: nothing is written to scratch, and the job's trap deletes the directory at exit. The download runs in its
own process (`python -m wf.research.T.fetch`) with HF_HUB_OFFLINE unset only there; the scorer itself stays offline.

Checks (each failure exits with EXIT_INFRA, an infrastructure failure the job may retry once):
  - node-local free space at least 2 x the checkpoint's size + 5 GB before downloading;
  - the resolved snapshot directory is named by the pinned revision (otherwise the job fails);
  - the SHA-256 of every weight shard is computed and written to <dest>/fetch_record.json.
The Hub token is never read or printed by this code.

    python -m wf.research.T.fetch --ckpt KEY --dest /tmp/wf_T_<job>/hub     (prints the record path)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

EXIT_INFRA = 75
WEIGHT_SUFFIXES = (".safetensors", ".bin")
TOKENIZER_ONLY = ["*.json", "*.txt", "*.model", "tokenizer*"]
ALLOW = ["*.json", "*.safetensors", "*.bin", "*.txt", "*.model", "tokenizer*", "*.py"]


def sha256_file(p: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def weight_files(snapshot: Path) -> list[Path]:
    return sorted(p for p in snapshot.iterdir() if p.name.endswith(WEIGHT_SUFFIXES))


def space_ok(dest: Path, size_gb: float) -> tuple[bool, float, float]:
    need = 2 * size_gb + 5
    dest.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dest).free / 1e9
    return free >= need, free, need


def snapshot_record(snapshot: Path, revision: str, source: str, cache: Path | None = None) -> dict:
    """Provenance of a snapshot directory: its revision (the directory name must equal the pin) and each weight
    shard's SHA-256. `cache` (a JSON file) keeps computed hashes by shard path, size and modification time, so that a
    large shared checkpoint is hashed once, not on every load (GPU time)."""
    if snapshot.name != revision:
        raise SystemExit(f"resolved snapshot {snapshot.name} is not the pinned revision {revision}")
    shards = weight_files(snapshot)
    if not shards:
        raise SystemExit(f"{snapshot}: no weight files")
    known = json.loads(cache.read_text()) if cache is not None and cache.exists() else {}
    hashes = {}
    for p in shards:
        st = p.stat()
        key = f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}"
        if key not in known:
            known[key] = sha256_file(p)
        hashes[p.name] = known[key]
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(known, indent=1) + "\n")
        os.replace(tmp, cache)
    return {"source": source, "snapshot": str(snapshot), "revision": snapshot.name,
            "shards": hashes,
            "shard_bytes": {p.name: p.stat().st_size for p in shards}}


def shared_snapshot(repo: str, revision: str, cache: str) -> Path:
    return Path(cache) / ("models--" + repo.replace("/", "--")) / "snapshots" / revision


def fetch(ckpt: str, dest: Path, tokenizer_only: bool = False) -> dict:
    from huggingface_hub import snapshot_download

    from wf.research.T.config import CKPTS

    ck = CKPTS[ckpt]
    if ck["cache"] != "local":
        raise SystemExit(f"{ckpt} is read from the shared cache, not downloaded")
    ok, free, need = space_ok(dest, 0.5 if tokenizer_only else ck["size_gb"])
    if not ok:
        print(f"[fetch {ckpt}] node-local free space {free:.0f} GB < {need:.0f} GB needed: infrastructure failure",
              flush=True)
        sys.exit(EXIT_INFRA)
    t0 = time.time()
    try:
        path = snapshot_download(repo_id=ck["repo"], revision=ck["revision"], cache_dir=str(dest),
                                 allow_patterns=TOKENIZER_ONLY if tokenizer_only else ALLOW)
    except Exception as e:  # network or Hub failure: infrastructure
        print(f"[fetch {ckpt}] download failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
        sys.exit(EXIT_INFRA)
    if tokenizer_only:  # the CPU dry run: tokenizer and config files only, revision still checked
        if Path(path).name != ck["revision"]:
            raise SystemExit(f"resolved snapshot {Path(path).name} is not the pinned revision {ck['revision']}")
        rec = {"source": "node-local download (tokenizer only)", "snapshot": str(path), "revision": Path(path).name}
    else:
        rec = snapshot_record(Path(path), ck["revision"], "node-local download")
    rec.update({"ckpt": ckpt, "repo": ck["repo"], "download_s": round(time.time() - t0, 1),
                "free_gb_before": round(free, 1)})
    out = Path(dest) / f"fetch_record_{ckpt}.json"
    out.write_text(json.dumps(rec, indent=1) + "\n")
    if tokenizer_only:
        print(f"[fetch {ckpt}] tokenizer files only, {rec['download_s']} s", flush=True)
    else:
        print(f"[fetch {ckpt}] {len(rec['shards'])} shards, {sum(rec['shard_bytes'].values()) / 1e9:.1f} GB in "
              f"{rec['download_s']} s", flush=True)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.T.fetch")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--tokenizer-only", action="store_true")
    a = ap.parse_args(argv)
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise SystemExit("HF_HUB_OFFLINE=1 in the fetch process: the job script must unset it for this call only")
    fetch(a.ckpt, Path(a.dest), a.tokenizer_only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
