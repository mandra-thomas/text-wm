"""Launcher for one PB-E3A run (GPU; notes/research/PB_E3A_design.md). NOT submitted by this file.

Run with a clean checkout of B2's frozen code (tag research-B2-design-frozen-2026-12-11) on PYTHONPATH and as the
working directory, exactly as TLD did:

    cd $B2_CODE && PYTHONPATH=$B2_CODE python $E3A_CHECKOUT/scripts/research/pb_e3a_run.py \
        <wf.research.b2.run arguments> --arm S5|P5|M10m|M10

It registers PB-E3A's arms (scripts/research/pb_e3a_arms.py, which also registers TLD's M05 and M10 through TLD's own
function) and then calls wf.research.b2.run.main with the given arguments. B2's trainer, recipe, scorer, resume logic
and DONE marker are used unchanged. B2's config.json records the B2 checkout's commit (the working directory); this
launcher adds e3a_provenance.json with the commit of the PB-E3A checkout, and refuses to continue a run folder that was
started under another PB-E3A commit (a retry under a new commit needs a clean run folder).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pb_e3a_arms as EA  # noqa: E402


def _git(*args: str) -> str:
    """git in the PB-E3A checkout; any failure stops the launcher (no silent empty commit)."""
    try:
        return subprocess.run(["git", "-C", str(HERE), *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception as e:  # noqa: BLE001
        sys.exit(f"git {' '.join(args)} failed in the PB-E3A checkout ({e}): refusing to run without provenance")


def provenance() -> dict:
    commit = _git("rev-parse", "HEAD")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        sys.exit(f"PB-E3A commit {commit!r} is not a full commit hash: refusing to run without provenance")
    return {"pb_e3a_commit": commit, "pb_e3a_tags": _git("tag", "--points-at", "HEAD").split(),
            "pb_e3a_dirty": _git("status", "--porcelain") != "", "slurm_job": os.environ.get("SLURM_JOB_ID")}


def check_provenance(out: Path, prov: dict) -> None:
    p = out / "e3a_provenance.json"
    if p.exists():
        old = json.load(open(p))
        if old.get("pb_e3a_commit") != prov["pb_e3a_commit"]:
            sys.exit(f"{out} was started under PB-E3A commit {old.get('pb_e3a_commit')}, not "
                     f"{prov['pb_e3a_commit']}: refusing to mix runs (use a clean run folder)")
        return
    out.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(prov, indent=1))
    os.replace(tmp, p)


def main(argv=None) -> None:
    argv = list(argv if argv is not None else sys.argv[1:])
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--out", required=True)
    known, _ = ap.parse_known_args(argv)
    from wf.research.b2 import arms as R
    from wf.research.b2 import run as B2R
    from wf.research.house import data as D
    EA.register(D, R)
    B2R.R.ARMS = R.ARMS            # the run module validates --arm against this tuple at parse time
    check_provenance(Path(known.out), provenance())
    B2R.main(argv)


if __name__ == "__main__":
    main()
