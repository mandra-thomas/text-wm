"""The frozen MIT inputs: plans, the reused item files, the method wording and the hashed predictions (design note,
sections 5, 9 and 11).

    python -m wf.research.mit.frozen --write                       # (author, before the freeze) -> frozen.json
    python -m wf.research.mit.frozen --check                       # the code and design note equal frozen.json
    python -m wf.research.mit.frozen --materialize ROOT [--pa-root PA]
        # LS items into ROOT/ls/items (LS's own frozen materializer) and PA-SB's ICE-built items, build reports and
        # cue gate copied from PA into ROOT/sb (SHA-256 checked against PA's .sha256 files and its passing cue gate);
        # ROOT/sb/items/SOURCE.json records what was copied, and a later call refuses if anything differs

`frozen.json` holds the SHA-256 of the predictions block of the design note, the methods' wording fingerprint, the
plans, and fingerprints of the rendered prompts of fixed items (LS smoke and evaluation item 0; a fixed synthetic
PA-SB world), so a later edit of any of them is detectable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from wf.research.ls import build as LB
from wf.research.mit import methods as M
from wf.research.sb import prompts as SP

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "frozen.json"
DESIGN = HERE.parents[2] / "notes" / "research" / "paperA_mitigation_design.md"
BEGIN, END = "<!-- PREDICTIONS BEGIN -->", "<!-- PREDICTIONS END -->"
PA_ROOT = "/storage/ice1/2/1/gmat3/research/PA"
SB_FILES = ("items_practice.jsonl", "items_practice.sha256", "items_eval.jsonl", "items_eval.sha256",
            "build_report_practice.json", "build_report_eval.json")

ANCHORS = ["qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct"]
# Per plan: per model (LS evaluation items, PA-SB evaluation worlds), and how models are packed into GPU jobs.
PLANS = {
    "minimal": {"models": {"qwen3-8b": [96, 64], "llama3.1-8b": [96, 64]},
                "packs": [["qwen3-8b", "llama3.1-8b"]]},
    "preferred": {"models": {m: [96, 96] for m in ANCHORS},
                  "packs": [["qwen3-8b", "llama3.1-8b"], ["mistral-7b-v0.3", "olmo2-7b-instruct"]]},
    "expanded": {"models": {**{m: [96, 96] for m in ANCHORS}, "qwen3.5-9b": [48, 48], "qwen3.8-27b": [24, 24],
                            "gemma4-31b-it": [24, 24]},
                 "packs": [["qwen3-8b", "llama3.1-8b"], ["mistral-7b-v0.3", "olmo2-7b-instruct"], ["qwen3.5-9b"],
                           ["qwen3.8-27b"], ["gemma4-31b-it"]]},
}
PLAN_ORDER = ("minimal", "preferred", "expanded")
# The smoke of a plan times only models no earlier smoke covered (one L40S, <= 0.3 GPU-h). The stronger models need
# node-local downloads that do not fit the cap; they are projected from the anchors' rates (design note, section 9).
SMOKE_MODELS = {"minimal": ["qwen3-8b", "llama3.1-8b"], "preferred": ["mistral-7b-v0.3", "olmo2-7b-instruct"],
                "expanded": []}
SMOKE_LS_ITEMS = 2          # LS's own smoke partition (never analysed)
SMOKE_SB_WORLDS = 2         # the LAST two PA-SB evaluation worlds by seed (plans use at most the first 96)
GEN_GATE_SB_WORLDS = 24     # practice worlds used by the PA-SB generation gate (neutral line)


def predictions_sha(text: str) -> str:
    if BEGIN not in text or END not in text:
        raise SystemExit("the design note has no predictions block")
    return hashlib.sha256(text.split(BEGIN, 1)[1].split(END, 1)[0].strip().encode()).hexdigest()


def fixture_sb_world() -> list[dict]:
    """A fixed synthetic PA-SB world (both members, three conditions) for the prompt fingerprint; no TextWorld."""
    out = []
    for cond in M.SB_CONDS:
        for member in ("success", "failure"):
            out.append({"id": f"fx_{cond}_{member[0]}", "item_hash": f"fx_{cond}_{member[0]}", "condition": cond,
                        "item_set": member, "receptacles": {"H": "chest", "K": "cabinet", "M": "drawer", "L": "table"},
                        "goal_object": "apple", "swapped_goal_object": "book", "statement": "",
                        "statement_order": "H_first", "action": "insert apple into chest",
                        "task_line": "Your task is to: put the apple in the chest.",
                        "swapped_task_line": "Your task is to: put the book in the chest.",
                        "history_text": "-= Kitchen =-\nYou are in the kitchen.\nYour task is to: put the apple in the "
                                        "chest.\n> take apple from table\nYou take the apple from the table."})
    return out


def fingerprints() -> dict:
    return {"wording_sha256": M.wording_sha(),
            "ls_smoke_item0": M.ls_item_hash(LB.make_item("smoke", 0)),
            "ls_eval_item0": M.ls_item_hash(LB.make_item("evaluation", 0)),
            "sb_fixture_plain": M.sb_world_hash(fixture_sb_world(), fold=False),
            "sb_fixture_fold": M.sb_world_hash(fixture_sb_world(), fold=True),
            "sb_fewshot_sha256": SP.fewshot_sha(),
            "ls_items": json.loads((HERE.parent / "ls" / "frozen.json").read_text())["items"]}


def write() -> dict:
    rec = {"plans": PLANS, "smoke_models": SMOKE_MODELS, "predictions_sha256": predictions_sha(DESIGN.read_text()),
           **fingerprints()}
    FROZEN.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return rec


def check() -> None:
    fz = json.loads(FROZEN.read_text())
    fresh = {"plans": PLANS, "smoke_models": SMOKE_MODELS, **fingerprints()}
    for k, v in fresh.items():
        if json.loads(json.dumps(v)) != fz.get(k):
            raise SystemExit(f"frozen.json: {k} differs from the code")
    if predictions_sha(DESIGN.read_text()) != fz["predictions_sha256"]:
        raise SystemExit("the design note's predictions block differs from its frozen hash")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def materialize_sb(pa_root: Path, sb_root: Path) -> dict:
    """Copy PA-SB's ICE-built items, build reports and cue gate into sb_root; refuse anything inconsistent."""
    src_items, dst_items = pa_root / "items", sb_root / "items"
    for f in SB_FILES:
        if not (src_items / f).is_file():
            raise SystemExit(f"{src_items / f} is missing: PA-SB's build has not run")
    shas = {}
    for part in ("practice", "eval"):
        want = (src_items / f"items_{part}.sha256").read_text().strip()
        if _sha(src_items / f"items_{part}.jsonl") != want:
            raise SystemExit(f"PA-SB items_{part}.jsonl does not match its .sha256")
        shas[part] = want
    cue = json.loads((pa_root / "gates" / "cue_gate.json").read_text())
    if cue.get("pass") is not True or cue.get("items_sha256") != shas["eval"]:
        raise SystemExit("PA-SB's cue gate did not pass for these evaluation items")
    source = {"pa_root": str(pa_root), "items_sha256": shas,
              "files": {f: _sha(src_items / f) for f in SB_FILES}, "cue_gate_sha256": _sha(pa_root / "gates" / "cue_gate.json")}
    sp = dst_items / "SOURCE.json"
    if sp.exists():
        old = json.loads(sp.read_text())
        if old["files"] != source["files"] or old["cue_gate_sha256"] != source["cue_gate_sha256"]:
            raise SystemExit(f"{sp}: PA-SB's files changed since they were copied: refused")
        for f in SB_FILES:
            if _sha(dst_items / f) != old["files"][f]:
                raise SystemExit(f"{dst_items / f} was changed after it was copied: refused")
        return old
    dst_items.mkdir(parents=True, exist_ok=True)
    (sb_root / "gates").mkdir(parents=True, exist_ok=True)
    for f in SB_FILES:
        shutil.copyfile(src_items / f, dst_items / f)
    shutil.copyfile(pa_root / "gates" / "cue_gate.json", sb_root / "gates" / "cue_gate.json")
    sp.write_text(json.dumps(source, indent=1, sort_keys=True) + "\n")
    return source


def check_sb(sb_root: Path) -> dict:
    sp = sb_root / "items" / "SOURCE.json"
    if not sp.exists():
        raise SystemExit(f"{sp} is missing: run --materialize first")
    src = json.loads(sp.read_text())
    for f in SB_FILES:
        if _sha(sb_root / "items" / f) != src["files"][f]:
            raise SystemExit(f"{sb_root / 'items' / f} differs from SOURCE.json")
    if _sha(sb_root / "gates" / "cue_gate.json") != src["cue_gate_sha256"]:
        raise SystemExit("the copied cue gate differs from SOURCE.json")
    return src


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.mit.frozen")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    g.add_argument("--materialize")
    ap.add_argument("--pa-root", default=PA_ROOT)
    a = ap.parse_args(argv)
    if a.write:
        print(json.dumps(write(), indent=1))
        return 0
    check()
    if a.materialize:
        from wf.research.ls import frozen as LF

        root = Path(a.materialize)
        LF.main(["--materialize", str(root / "ls" / "items")])
        print(json.dumps(materialize_sb(Path(a.pa_root), root / "sb"), indent=1))
    print("frozen MIT inputs check: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
