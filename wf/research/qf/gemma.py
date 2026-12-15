"""PA-SB on Gemma-4-31B (design section 5): PA-SB's frozen scorer, gates and analysis, unchanged, in their own root.

`prepare` copies PA-SB's items, build reports and cue gate (pinned hashes) into the root the frozen scorer reads.
`attention` refuses to go on if the frozen scorer's descriptive attention check failed, because that check could then have
left the model in another attention mode. `analyse` runs the frozen analysis once and adds the split of every contrast
against the neutral line (fmt.line_split), with the frozen inference-rule sensitivity printed beside the frozen labels.

    python -m wf.research.qf.gemma prepare --root R --pa PA
    python -m wf.research.qf.gemma attention --root R --stage smoke|practice|eval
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


def attention_ok(root: Path, stage: str) -> bool:
    a = C.read_json(root / stage / MODEL / "checks.json").get("attention_bf16_descriptive")
    ok = bool(a) and "error" not in a and a.get("restored") == a.get("loaded")
    print(f"attention check after {stage}: {'ok' if ok else a}")
    return ok


def analyse(root: Path, b: int | None = None, extra: list[str] | None = None) -> dict:
    from wf.research import x1
    from wf.research.qf.fmt import _plain, line_split, split_report
    from wf.research.sb import analysis as A

    od = root / "analysis"
    gate = C.read_json(root / "gates" / f"practice_{MODEL}.json")
    if not gate:
        raise SystemExit("no practice gate: nothing to analyse")
    done = C.read_json(root / "eval" / MODEL / "DONE.json")
    if gate["pass"] and not done:
        raise SystemExit("evaluation incomplete: resume before the analysis")
    if not (od / "metrics.json").exists():
        A.main(["--root", str(root), "--out-dir", str(od)] + (["--b", str(b)] if b else []) + (extra or []))
    elif not done or (od / "line_split.json").exists():
        raise SystemExit("the analysis runs once: it is complete")
    m = json.loads((od / "metrics.json").read_text())
    if done and m["models"][MODEL]["status"] != "analysed":
        raise SystemExit(f"PA-SB's frozen analysis refused the scores: {m['models'][MODEL]['status']}")
    if done:  # also when an interrupted job left only this part missing
        items = x1.load_items(str(root / "items" / "items_eval.jsonl"),
                              (root / "items" / "items_eval.sha256").read_text().strip())
        sp = _plain(line_split(items, x1._read_jsonl(root / "eval" / MODEL / "scores.jsonl")))
        (od / "line_split.md").write_text("\n".join(["# PA-SB on Gemma-4-31B: labels and split", ""]
                                                    + split_report(sp, m["models"][MODEL])) + "\n")
        C.write_atomic(od / "line_split.json", {
            "model": MODEL, "note": "descriptive; added to PA-SB's frozen analysis, whose labels are unchanged",
            "predictions_sha256": C.predictions("SB-GEMMA")["sha256"],
            "attention_ok": {s: attention_ok(root, s) for s in ("smoke", "practice", "eval")}, **sp})
    return m


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.qf.gemma")
    ap.add_argument("cmd", choices=("prepare", "attention", "analyse"))
    ap.add_argument("--root", required=True)
    ap.add_argument("--pa", default="")
    ap.add_argument("--stage", default="smoke", choices=("smoke", "practice", "eval"))
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        prepare(Path(a.root), Path(a.pa))
    elif a.cmd == "attention":
        return 0 if attention_ok(Path(a.root), a.stage) else 5
    else:
        analyse(Path(a.root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
