"""Workstream A/A2 backbone selection and run-tree guard (no torch; usable by every entry point).

The table is the committed file wf/research/backbones.json. A_BACKBONE selects an entry; unset means Workstream A's
backbone, with A's constants. A run tree ($A_OUT) belongs to one backbone: $A_OUT/backbone.json names it. A tree
without the file is Workstream A's and refuses any other backbone; a backbone's `forbidden_trees` (A2: A's tree) are
refused outright, whatever they contain (A2 design, section 3; review S1).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

TABLE_PATH = Path(__file__).with_name("backbones.json")
_TABLE = json.loads(TABLE_PATH.read_text())
BACKBONES: dict = _TABLE["backbones"]
DEFAULT_BACKBONE: str = _TABLE["default"]
BACKBONE_KEY = os.environ.get("A_BACKBONE", DEFAULT_BACKBONE)
if BACKBONE_KEY not in BACKBONES:
    raise SystemExit(f"A_BACKBONE={BACKBONE_KEY!r} is not one of {sorted(BACKBONES)}")
CFG: dict = BACKBONES[BACKBONE_KEY]
BACKBONE = {"repo": CFG["repo"], "revision": CFG["revision"]}
LORA_TARGETS = tuple(CFG["lora_targets"])
MAX_LEN = CFG["max_len"]
SWEEP_LRS = tuple(float(x) for x in CFG["sweep_lrs"])
EXTEND_EDGE = bool(CFG["extend_edge"])
SAVE_CURVE_ADAPTERS = bool(CFG["save_curve_adapters"])


def check_tree(root: Path) -> None:
    """Refuse a run tree that does not belong to the selected backbone (before any read that leads to a write)."""
    root = Path(root)
    for f in CFG.get("forbidden_trees", []):
        if root.resolve() == Path(f).resolve():
            raise SystemExit(f"{root} is forbidden for A_BACKBONE={BACKBONE_KEY} (it is another workstream's tree)")
    p = root / "backbone.json"
    if p.exists():
        got = json.loads(p.read_text())
        if (got.get("repo"), got.get("revision")) != (BACKBONE["repo"], BACKBONE["revision"]):
            raise SystemExit(f"{root} is for {got}, but A_BACKBONE={BACKBONE_KEY} selects {BACKBONE}")
    elif BACKBONE_KEY != DEFAULT_BACKBONE:
        raise SystemExit(f"{root} has no backbone.json; A_BACKBONE={BACKBONE_KEY} needs one naming {BACKBONE}")


def choose_lr(results: list[dict], grid: tuple[float, ...], extend_edge: bool) -> dict:
    """The sweep's choice (A2 design, section 4). `results`: one dict per finished point with "lr" and "val_loss_S".
    Returns {"next": rate to train next or None, "chosen": rate or None, "edge_extension_run": bool,
    "chosen_at_edge": bool}. Points must be grid points or the one recorded extension (twice the grid's largest);
    anything else is refused (review S4)."""
    top = max(grid)
    ext = 2 * top
    for r in results:
        if r["lr"] not in grid and not (extend_edge and r["lr"] == ext):
            raise SystemExit(f"sweep record at lr {r['lr']} is neither in the grid {list(grid)} nor its extension")
    done = {r["lr"]: r for r in results}
    for lr in grid:
        if lr not in done:
            return {"next": lr, "chosen": None, "edge_extension_run": False, "chosen_at_edge": False}
    in_grid = [done[lr] for lr in grid]
    best = min(in_grid, key=lambda r: r["val_loss_S"])
    if extend_edge and best["lr"] == top:
        if ext not in done:
            return {"next": ext, "chosen": None, "edge_extension_run": False, "chosen_at_edge": False}
        best = min(in_grid + [done[ext]], key=lambda r: r["val_loss_S"])
        return {"next": None, "chosen": best["lr"], "edge_extension_run": True, "chosen_at_edge": best["lr"] == ext}
    return {"next": None, "chosen": best["lr"], "edge_extension_run": False,
            "chosen_at_edge": best["lr"] == top}
