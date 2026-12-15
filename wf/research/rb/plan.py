"""Which models go into which job, with what limit and on what card (no score is read): one line per job,
"models minutes constraint".

    python -m wf.research.rb.plan --root DIR --stage calib | main | full [--minutes M]

A model that has started keeps its card type (`cards/<model>.json`, written by its first job); one that has not may go to any
suitable card. calib: the small models not yet calibrated. main: the small models their calibration released and that are
not finished; limit = 1.5 x the projected hours plus 15 minutes (loading, download), capped at MAX_JOB_MIN (a job that is cut
resumes by block). full: Qwen3.8-27B's single job. Models on the same card share a job while the limit allows it.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

BIG = "qwen3.8-27b"
SMALL = ("qwen3-8b", "gemma4-e4b-it")
MAX_JOB_MIN = 480
FEATURE = {"L40S": "gpu-l40s", "A100-40GB": "A100-40GB", "A100-80GB": "A100-80GB", "H100": "gpu-h100", "H200": "gpu-h200"}
# Parentheses, not brackets: a bracketed list was placed on a card outside it in a scheduler test.
ANY = {"small": "(gpu-l40s|gpu-a100|gpu-h100|gpu-h200)", "big": "(A100-80GB|gpu-h100|gpu-h200)"}


def constraint(root: Path, tag: str) -> str:
    f = root / "cards" / f"{tag}.json"
    return FEATURE[json.loads(f.read_text())["card"]] if f.exists() else ANY["big" if tag == BIG else "small"]


def minutes(hours: float) -> int:
    return min(MAX_JOB_MIN, max(60, math.ceil((1.5 * hours * 60 + 15) / 15) * 15))


def jobs(root: Path, stage: str, fixed: int | None = None) -> list[tuple[str, int, str]]:
    done = lambda part, m: (root / part / m / "DONE.json").exists()  # noqa: E731
    if stage == "full":
        return [] if done("evaluation", BIG) else [(BIG, fixed or 330, constraint(root, BIG))]
    if stage == "calib":
        hours = {m: None for m in SMALL if not done("practice", m)}
    else:
        hours = {}
        for m in SMALL:
            f = root / "calibration" / f"{m}.json"
            c = json.loads(f.read_text()) if f.exists() else {"evaluate": False}
            if c["evaluate"] and not done("evaluation", m):
                hours[m] = c["projection"]["total_h"]
    by: dict[str, list[str]] = {}
    for m in hours:
        by.setdefault(constraint(root, m), []).append(m)
    out = []
    for con, ms in by.items():
        if stage == "calib":
            out.append((":".join(ms), fixed or 75 * len(ms), con))
        elif 1.5 * sum(hours[m] for m in ms) * 60 + 15 <= MAX_JOB_MIN:
            out.append((":".join(ms), fixed or minutes(sum(hours[m] for m in ms)), con))
        else:
            out += [(m, fixed or minutes(hours[m]), con) for m in ms]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.rb.plan")
    ap.add_argument("--root", required=True)
    ap.add_argument("--stage", required=True, choices=("calib", "main", "full"))
    ap.add_argument("--minutes", type=int)
    a = ap.parse_args(argv)
    for j in jobs(Path(a.root), a.stage, a.minutes):
        print(*j)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
