"""EXP1 deviation D2 (2026-12-22, orchestration only): start a model's main run in a fresh folder when its only saved
work is a smoke made from another commit.

The scorer writes RUN/<model>/run_meta.json (commit, GPU, stack, weights revision, addendum hash) at the start of every
stage and refuses to append when any of them changed (section 10; wf/research/lsq/score.py check_meta). A main job
from a later deviation tag therefore refuses a model folder whose run_meta.json was written by the smoke at the params
tag. This guard is left as it is. Instead, before `EXP1_submit.sh full` submits a model, this script

  check  refuses unless the folder holds nothing but run_meta.json and smoke/ (no practice, gates or evaluation
         record: no score of the study), the smoke passed, the smoke's checkout was clean, the scoring code (wf/) is
         byte-identical between the smoke's commit and HEAD, and the weights revision, the addendum hash, the GPU name
         and the stack (python, torch, transformers) recorded at the smoke equal the current ones;
  apply  moves the folder aside with the scorer's own set-aside (RUN/<model>.superseded-<UTC>, logged in
         RUN/set_aside.log; nothing is deleted), and copies the smoke records into a fresh RUN/<model>/smoke/ with
         seeded_from.json (source folder, source commit and tag, SHA-256 of every copied file, checked after the copy).

The main job then writes a new run_meta.json with its own commit, so no commit ever resumes another commit's work; the
smoke decisions it inherits (prefix and generation cache) come from a smoke run by the same scoring code. A folder with
no run_meta.json, or one written at HEAD, needs nothing ("fresh", "same-commit").

    python pace/EXP1_seed_full.py check|apply --root RUN --model TAG --params EXP1_parameters.md --expect L40S|H100
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from wf.research.ls.models import ROSTER
from wf.research.lsq.score import GPU_NAMES, set_aside

ALLOWED = {"run_meta.json", "smoke"}


def _git(*a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *a], capture_output=True, text=True)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _version(pkg: str):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def check(root: Path, model: str, params: Path, expect: str) -> tuple[str, dict]:
    d = root / model
    mp = d / "run_meta.json"
    if not mp.exists():
        return "fresh", {}
    old = json.loads(mp.read_text())
    head = _git("rev-parse", "HEAD").stdout.strip()
    src = (old.get("commit") or {}).get("commit", "")
    if src == head:
        return "same-commit", old
    bad = []
    extra = sorted(p.name for p in d.iterdir() if p.name not in ALLOWED)
    if extra:
        bad.append(f"saved work beyond the smoke exists ({', '.join(extra)}); the resume guard applies (section 10)")
    sp = d / "smoke" / "smoke.json"
    if not sp.exists() or not json.loads(sp.read_text()).get("pass"):
        bad.append("no passed smoke record")
    if not (old.get("commit") or {}).get("clean"):
        bad.append("the smoke's checkout was not clean")
    if not src or _git("cat-file", "-e", f"{src}^{{commit}}").returncode != 0:
        bad.append(f"the smoke's commit {src!r} is not in this checkout")
    else:
        diff = _git("diff", "--name-only", src, head, "--", "wf")
        if diff.returncode != 0:
            bad.append("git diff failed")
        elif diff.stdout.strip():
            bad.append(f"scoring code changed since the smoke: {diff.stdout.split()}")
    want = {"revision": ROSTER[model].revision if model in ROSTER else None,
            "params_sha256": hashlib.sha256(params.read_text().encode()).hexdigest(),
            "gpu": GPU_NAMES.get(expect)}
    for k, v in want.items():
        if old.get(k) != v:
            bad.append(f"{k} differs from the smoke ({old.get(k)!r} -> {v!r})")
    env = old.get("env") or {}
    now = {"python": platform.python_version(), "torch": _version("torch"), "transformers": _version("transformers")}
    for k, v in now.items():
        if env.get(k) != v:
            bad.append(f"env {k} differs from the smoke ({env.get(k)!r} -> {v!r})")
    if bad:
        raise SystemExit(f"{model}: cannot start a fresh folder from the smoke: " + "; ".join(bad))
    return "seed", old


def apply(root: Path, model: str, params: Path, expect: str) -> str:
    state, old = check(root, model, params, expect)
    if state != "seed":
        return state
    d = root / model
    files = {p.name: _sha(p) for p in sorted((d / "smoke").iterdir()) if p.is_file()}
    head = _git("rev-parse", "HEAD").stdout.strip()
    dst = set_aside(root, model, f"deviation D2: main run from commit {head[:12]} in a fresh folder; the smoke "
                                 f"(commit {old['commit']['commit'][:12]}) is kept here and copied")
    (d / "smoke").mkdir(parents=True)
    for name in files:
        shutil.copy2(dst / "smoke" / name, d / "smoke" / name)
    got = {p.name: _sha(p) for p in sorted((d / "smoke").iterdir()) if p.is_file()}
    if got != files:
        raise SystemExit(f"{model}: copied smoke records differ from the originals")
    rec = {"deviation": "D2", "from": dst.name, "source_commit": old["commit"], "head_commit": head,
           "files_sha256": files, "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    (d / "smoke" / "seeded_from.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return f"seeded from {dst.name}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="EXP1_seed_full")
    ap.add_argument("cmd", choices=("check", "apply"))
    ap.add_argument("--root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--params", required=True)
    ap.add_argument("--expect", required=True, choices=sorted(GPU_NAMES))
    a = ap.parse_args(argv)
    f = check if a.cmd == "check" else apply
    res = f(Path(a.root), a.model, Path(a.params), a.expect)
    print(res[0] if isinstance(res, tuple) else res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
