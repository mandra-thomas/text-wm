"""Shared parts of the QF studies: frozen-file check, prediction hashes, pinned inputs, cluster bootstrap.

File handling (atomic writes with fsync, torn-tail repair, appends with fsync) and the ratio readings are the reviewed
ones of wf/research/fu/common.py, imported unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wf.research.fu import common as FU

write_atomic, read_jsonl, append_jsonl, repair_tail = FU.write_atomic, FU.read_jsonl, FU.append_jsonl, FU.repair_tail
sha256_file, sha256_text, git_state, holm, ratio_reading = (FU.sha256_file, FU.sha256_text, FU.git_state, FU.holm,
                                                            FU.ratio_reading)
REPO = FU.REPO
HERE = Path(__file__).parent
FROZEN = HERE / "frozen_files.json"
PREDICTIONS = HERE / "predictions.json"
SEED = 20261216
B = 10000

# PA-SB's items as built on ICE (job 7751440) and used by its six models
PA_SHA = {"practice": "606f30e5629dbe41f95dfe6435f34e07975734688d0864aea1bb751ace6f333a",
          "eval": "a64f2e7dde2c4ae7daf690092b46d255cd3401908c5bdf153477d0bf275d5382"}


def read_json(p: Path) -> dict:
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return {}


def check_frozen() -> dict:
    """Every file of PA-SB and natcons this package runs must be byte-identical to its frozen tag."""
    spec = json.loads(FROZEN.read_text())
    bad = [f for ent in spec["studies"].values() for f, h in ent["files"].items()
           if not (REPO / f).exists() or FU.blob_hash(REPO / f) != h]
    return {"ok": not bad, "differ": bad, "n_files": sum(len(e["files"]) for e in spec["studies"].values())}


def predictions(study: str) -> dict:
    return json.loads(PREDICTIONS.read_text())[study]


def require_ready(study: str, mock: bool) -> dict:
    """Refuse a real run from a dirty tree, with changed frozen files or with a changed prediction text."""
    g = git_state()
    if not mock and not g["clean"]:
        raise SystemExit("uncommitted changes: refused")
    f = check_frozen()
    if not f["ok"]:
        raise SystemExit(f"frozen files differ from their tags: {f['differ'][:5]}")
    p = predictions(study)
    if sha256_text(p["text"]) != p["sha256"]:
        raise SystemExit("the prediction text does not match its hash: refused")
    return g


def gpu() -> str:
    from wf.research import x1

    return x1._gpu()


def gpu_type(name: str) -> str:
    """H100 and H200 count as one type: PA-SB's rescoring gave identical scores on both (4,416 of 4,416)."""
    return "H100 or H200" if any(x in name for x in ("H100", "H200")) else name


def start_run(d: Path, meta: dict) -> None:
    """Run record. A resumed run must have the same commit, items and GPU type (scores agree exactly on one GPU type
    and only to about 0.125 nats across types). Every job's card is listed."""
    import os

    d.mkdir(parents=True, exist_ok=True)
    mp = d / "run_meta.json"
    job = {"job": os.environ.get("SLURM_JOB_ID"), "gpu": meta["gpu"]}
    old = read_json(mp)
    if old:
        for k in ("commit", "model", "items_sha256", "gpu", "fmt", "studies"):
            f = gpu_type if k == "gpu" else (lambda x: x)
            if f(old.get(k)) != f(meta.get(k)):
                raise SystemExit(f"{d}: resumed with a different {k} ({old.get(k)} != {meta.get(k)})")
        meta = {**old, "jobs": old["jobs"] + [job]}
    else:
        meta = {**meta, "jobs": [job]}
    write_atomic(mp, meta)


def score_all(path: Path, todo: list, key, score, stop_epoch: float | None, log: str = "") -> dict:
    """Append one record per unit. `todo` holds (item hash, unit object); `key` gives a record's key. Done units are
    skipped; a saved unit with another item hash stops the run; after `stop_epoch` no new unit is started."""
    import time

    repair_tail(path)
    have = {}
    for r in read_jsonl(path):
        have[(r["id"], r["unit"])] = r["item_hash"]
    t0, n, buf = time.time(), 0, []
    for it in todo:
        k, h = key(it)
        if k in have:
            if have[k] != h:
                raise SystemExit(f"{path}: the saved score of {k} belongs to another item")
            continue
        if stop_epoch and time.time() > stop_epoch:
            break
        buf.append(score(it))
        n += 1
        if len(buf) >= 50:
            append_jsonl(path, buf)
            buf = []
        if n % 1000 == 0:
            print(f"[{log}] {n} scored in {time.time() - t0:.0f}s", flush=True)
    if buf:
        append_jsonl(path, buf)
    done = {(r["id"], r["unit"]) for r in read_jsonl(path)}
    missing = sum(1 for it in todo if key(it)[0] not in done)
    s = time.time() - t0
    return {"n_scored": n, "seconds": s, "s_per_unit": s / n if n else None, "n_missing": missing,
            "complete": missing == 0}


class Boot:
    """Cluster bootstrap with one set of resamples shared by every estimate, so ratios and differences are joint."""

    def __init__(self, clusters, b: int = B, seed: int = SEED):
        names = sorted(set(clusters))
        ix = {c: i for i, c in enumerate(names)}
        self.c = np.array([ix[c] for c in clusters])
        self.g = len(names)
        rng = np.random.default_rng(seed)
        self.w = rng.multinomial(self.g, np.full(self.g, 1 / self.g), size=b).astype(float)
        self.b = b

    def mean(self, v) -> tuple[float, np.ndarray]:
        """(estimate, draws) of the mean over the finite values."""
        v = np.asarray(v, float)
        ok = np.isfinite(v)
        if not ok.any():
            return float("nan"), np.full(self.b, np.nan)
        s = np.bincount(self.c[ok], v[ok], self.g)
        n = np.bincount(self.c[ok], minlength=self.g).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return float(v[ok].mean()), (self.w @ s) / (self.w @ n)


def summ(est: float, draws: np.ndarray, n: int | None = None) -> dict:
    """Percentile intervals and a two-sided bootstrap p against 0."""
    d = draws[np.isfinite(draws)]
    if not len(d) or not np.isfinite(est):
        return {"estimate": None, "ci90": [None, None], "ci95": [None, None], "p": None, "n": n}
    q = lambda x: float(np.quantile(d, x))  # noqa: E731
    p = min(1.0, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 2 / len(d)))
    return {"estimate": float(est), "ci90": [q(.05), q(.95)], "ci95": [q(.025), q(.975)], "p": float(p), "n": n}
