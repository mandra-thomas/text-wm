"""Where PAR's outputs live under the study root (ROOT = /storage/ice1/2/1/gmat3/research/PAR/runs on ICE)."""
from __future__ import annotations

from pathlib import Path


def unit_dir(root: Path, model: str, partition: str, cell: str) -> Path:
    return root / "scores" / model / partition / cell


def gen_dir(root: Path, model: str, partition: str) -> Path:
    return root / "scores" / model / partition / "gen_ref"


def think_dir(root: Path, model: str, partition: str) -> Path:
    return root / "scores" / model / partition / "think"


def gate_path(root: Path, model: str) -> Path:
    return root / "gates" / f"{model}.json"


def smoke_dir(root: Path, model: str) -> Path:
    return root / "smoke" / model
