"""PA-SB on Gemma-4-31B (design section 5): PA-SB's frozen scorer, gates and analysis, unchanged, in their own root.

`prepare` copies PA-SB's items, build reports and cue gate (pinned hashes) into the root the frozen scorer reads.
`analyse` runs the frozen analysis once and adds the split of every contrast against the neutral line (line_split).

    python -m wf.research.qf.gemma prepare --root R --pa PA
    python -m wf.research.qf.gemma analyse --root R
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from wf.research.qf import common as C

MODEL = "gemma4-31b-it"


def prepare(root: Path, pa: Path, pinned: bool = True) -> None:
    C.require_ready("SB-GEMMA", not pinned)
    for part, sha in C.PA_SHA.items():
        src = pa / "items" / f"items_{part}.jsonl"
        if pinned and C.sha256_file(src) != sha:
            raise SystemExit(f"{src} is not PA-SB's item file: refused")
        for n in (f"items_{part}.jsonl", f"items_{part}.sha256", f"build_report_{part}.json"):
            _copy(pa / "items" / n, root / "items" / n)
    _copy(pa / "gates" / "cue_gate.json", root / "gates" / "cue_gate.json")


def _copy(a: Path, b: Path) -> None:
    if b.exists():
        if C.sha256_file(a) != C.sha256_file(b):
            raise SystemExit(f"{b} differs from {a}: refused")
        return
    b.parent.mkdir(parents=True, exist_ok=True)
    tmp = b.with_name(b.name + ".tmp")
    shutil.copyfile(a, tmp)
    tmp.replace(b)


def analyse(root: Path, b: int | None = None, extra: list[str] | None = None) -> dict:
    from wf.research import x1
    from wf.research.qf.fmt import _plain, line_split
    from wf.research.sb import analysis as A

    od = root / "analysis"
    if (od / "metrics.json").exists():
        raise SystemExit("the analysis runs once: metrics.json exists")
    gate = C.read_json(root / "gates" / f"practice_{MODEL}.json")
    if not gate:
        raise SystemExit("no practice gate: nothing to analyse")
    done = C.read_json(root / "eval" / MODEL / "DONE.json")
    if gate["pass"] and not done:
        raise SystemExit("evaluation incomplete: resume before the analysis")
    A.main(["--root", str(root), "--out-dir", str(od)] + (["--b", str(b)] if b else []) + (extra or []))
    if done:
        items = x1.load_items(str(root / "items" / "items_eval.jsonl"),
                              (root / "items" / "items_eval.sha256").read_text().strip())
        sp = _plain(line_split(items, x1._read_jsonl(root / "eval" / MODEL / "scores.jsonl")))
        C.write_atomic(od / "line_split.json", {"model": MODEL, "note": "descriptive; added to PA-SB's frozen analysis",
                                                "predictions_sha256": C.predictions("SB-GEMMA")["sha256"], "groups": sp})
    return json.loads((od / "metrics.json").read_text())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.qf.gemma")
    ap.add_argument("cmd", choices=("prepare", "analyse"))
    ap.add_argument("--root", required=True)
    ap.add_argument("--pa", default="")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        prepare(Path(a.root), Path(a.pa))
    else:
        analyse(Path(a.root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
