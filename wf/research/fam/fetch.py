"""FAM: download the backbone to node-local disk inside a job, with provenance (design section 4).

Adapted from Study T's mechanism (wf/research/T/fetch.py on research/T-stages): the checkpoint is downloaded at the
pinned revision into a node-local directory (the job's /tmp), never to scratch, and the job's trap deletes it at exit.
The download runs in its own process with HF_HUB_OFFLINE unset only there; training and scoring stay offline.

Checks:
  - node-local free space at least 2 x the checkpoint's size + 5 GB (otherwise exit 75, an infrastructure failure);
  - a network or Hub failure: exit 75 (infrastructure; the job may retry once);
  - the resolved snapshot directory must be named by the pinned revision, and every weight shard's SHA-256 must equal
    the pinned value (otherwise exit 2: a provenance failure, never retried).
Writes <dest>/fetch_record.json and prints the snapshot path on the last line of stdout. The Hub token is never read
or printed by this code.

    python -m wf.research.fam.fetch --dest /tmp/fam_<job>/hub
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

from wf.research.fam.config import MODEL

EXIT_INFRA = 75
EXIT_PROVENANCE = 2
ALLOW = ["*.json", "*.safetensors", "*.txt", "tokenizer*", "vocab*", "merges*", "LICENSE"]


def sha256_file(p: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def verify(snapshot: Path, model: dict = MODEL) -> dict:
    """Provenance of a snapshot directory. Raises SystemExit(EXIT_PROVENANCE) on any mismatch."""
    problems = []
    if snapshot.name != model["revision"]:
        problems.append(f"resolved snapshot {snapshot.name} is not the pinned revision {model['revision']}")
    found = sorted(p.name for p in snapshot.iterdir() if p.name.endswith((".safetensors", ".bin")))
    if found != sorted(model["shards"]):
        problems.append(f"weight files {found} differ from the pinned {sorted(model['shards'])}")
    hashes = {}
    for name in found:
        hashes[name] = sha256_file(snapshot / name)
        if hashes[name] != model["shards"].get(name):
            problems.append(f"{name}: SHA-256 {hashes[name]} differs from the pinned {model['shards'].get(name)}")
    rec = {"repo": model["repo"], "revision": snapshot.name, "snapshot": str(snapshot), "shards": hashes,
           "shard_bytes": {n: (snapshot / n).stat().st_size for n in found}, "problems": problems}
    if problems:
        print(json.dumps(rec, indent=1), flush=True)
        raise SystemExit(EXIT_PROVENANCE)
    return rec


def fetch(dest: Path, model: dict = MODEL) -> dict:
    from huggingface_hub import snapshot_download
    dest.mkdir(parents=True, exist_ok=True)
    need = 2 * model["size_gb"] + 5
    free = shutil.disk_usage(dest).free / 1e9
    if free < need:
        print(f"[fetch] node-local free space {free:.0f} GB < {need:.0f} GB: infrastructure failure", flush=True)
        sys.exit(EXIT_INFRA)
    t0 = time.time()
    try:
        path = snapshot_download(repo_id=model["repo"], revision=model["revision"], cache_dir=str(dest),
                                 allow_patterns=ALLOW)
    except Exception as e:  # noqa: BLE001  (network or Hub failure: infrastructure)
        print(f"[fetch] download failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
        sys.exit(EXIT_INFRA)
    rec = verify(Path(path), model)
    rec.update({"source": "node-local download", "download_s": round(time.time() - t0, 1),
                "free_gb_before": round(free, 1), "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    (dest / "fetch_record.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.fam.fetch")
    ap.add_argument("--dest", required=True)
    a = ap.parse_args(argv)
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise SystemExit("HF_HUB_OFFLINE=1 in the fetch process: the job script must unset it for this call only")
    rec = fetch(Path(a.dest))
    print(f"[fetch] {len(rec['shards'])} shard(s), {sum(rec['shard_bytes'].values()) / 1e9:.2f} GB in "
          f"{rec['download_s']} s; SHA-256 verified", flush=True)
    print(rec["snapshot"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
