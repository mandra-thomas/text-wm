"""ES-v2 training-data files (CPU; notes/research/ESv2_pipeline.md section 2).

One file per (arm, seed, size): JSON lines [text, spans], the episodes of wf.research.esv2.data.episodes rendered with
the seed's sensor names (data.render). Every observation line is supervised with weight 1 (B's and DR3's rule). The
validation file holds N_VAL episodes from the stream VAL_SEED_OFFSET + seed, rendered with the SAME seed design.
A run uses the first n_train lines of its training file, so a file of 80,000 episodes also serves 40,000 (the episode
streams are indexed per episode). Files are plain text (no compression header, so the bytes and the SHA-256 depend
only on the content). Each file's SHA-256, the seed's design and the matched-pattern support counts go into the
manifest; the GPU runner refuses a file whose SHA-256 differs from the manifest.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

from wf.research.esv2 import config as C
from wf.research.esv2 import data as D
from wf.research.esv2 import world as W


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def data_path(root, arm: str, seed: int, n: int, kind: str = "train") -> Path:
    return Path(root) / "data" / arm / f"seed{seed}_{kind}_n{n}.jsonl"


def write_lines(eps: list, sd: W.SeedDesign, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for ep in eps:
            text, spans = D.render(ep["task"], ep["steps"], sd)
            f.write(json.dumps([text, [[s, e] for s, e in spans]]) + "\n")
    os.replace(tmp, path)
    return file_sha256(path)


def seed_record(seed: int) -> dict:
    sd = W.seed_design(seed)
    return {"weights": sd.weights, "logw": {s: math.log(sd.weights[s]) for s in W.PRIMARY},
            "os_decisive": sd.os_decisive, "names": sd.names}


def make(task: tuple) -> dict:
    """One (root, arm, seed, n) unit: training and validation files, hashes and support counts. Skips files that
    exist with the recorded hash (a rerun after an interruption)."""
    root, arm, seed, n = task
    sd = W.seed_design(seed)
    rec = {"arm": arm, "seed": seed, "n": n}
    done = data_path(root, arm, seed, n).with_suffix(".json")
    if done.exists():
        old = json.loads(done.read_text())
        if all(Path(old[k]).exists() and file_sha256(old[k]) == old[k + "_sha256"] for k in ("train", "val")):
            return old
    eps = D.episodes(arm, n, seed, sd)
    p = data_path(root, arm, seed, n)
    rec["train"], rec["train_sha256"] = str(p), write_lines(eps, sd, p)
    rec["support"] = D.support(eps, sd)
    val = D.episodes(arm, C.N_VAL, C.VAL_SEED_OFFSET + seed, sd)
    pv = data_path(root, arm, seed, C.N_VAL, "val")
    rec["val"], rec["val_sha256"] = str(pv), write_lines(val, sd, pv)
    rec["design"] = seed_record(seed)
    tmp = done.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True))
    os.replace(tmp, done)
    return rec


def read_sequences(path, n: int | None, sha: str) -> list:
    """[(text, spans with weight 1)] from a data file whose SHA-256 must equal sha; the first n lines."""
    got = file_sha256(path)
    if got != sha:
        raise SystemExit(f"data file {path}: SHA-256 {got} differs from the manifest's {sha}")
    out = []
    with open(path) as f:
        for line in f:
            if n is not None and len(out) >= n:
                break
            text, spans = json.loads(line)
            out.append((text, [(s, e, 1.0) for s, e in spans]))
    if n is not None and len(out) < n:
        raise SystemExit(f"data file {path} has {len(out)} episodes, fewer than {n}")
    return out
