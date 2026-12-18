"""Resumable generation. A mock backend exercises the path without a GPU.

Real weights load only when the hardware profile allows the pinned checkpoint.
Quantized substitutes are not accepted.
"""
from __future__ import annotations

import json
from pathlib import Path

from wf.research.local_sem.annotate import annotate_action
from wf.research.local_sem.hardware import detect_device, model_allowed


def _done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                ids.add(json.loads(line)["id"])
    return ids


class _GpuBackend:
    """Greedy completion with the pinned revision. One load for the process."""

    def __init__(self, tag: str):
        import torch
        from wf.research.ds.models import DSRModel, render
        self.torch = torch
        self.render = render
        self.wm = DSRModel(tag, mock=False)
        self.wm.load()

    def complete(self, messages: list[dict]) -> str:
        ids, _ = self.render(self.wm._tok, self.wm.spec, messages)
        tensor = self.torch.tensor([ids], device="cuda")
        output = self.wm._model.generate(tensor, max_new_tokens=64, do_sample=False)
        new = output[0, len(ids):]
        return self.wm._tok.decode(new, skip_special_tokens=True)


def mock_text(item: dict) -> str:
    if item.get("true_obs"):
        return item["true_obs"]
    exact = item.get("exact_p")
    if exact == 0:
        return "Nothing happens."
    if exact is not None and exact > 0.5:
        return "You take the key from box 3."
    return "Nothing happens."


def generate(items: list[dict], out: Path, model: str, mock: bool = False, limit: int = 0) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    finished = _done(out)
    pending = [item for item in items if item["id"] not in finished]
    if limit:
        pending = pending[:limit]
    backend = None
    if not mock:
        from wf.research.ds.models import ROSTER
        info = detect_device()
        spec = ROSTER[model]
        ok, why = model_allowed(model, info, spec.gpu_min_gb)
        if not ok:
            return {"started": False, "reason": why, "pending": len(pending)}
        backend = _GpuBackend(model)
    wrote = 0
    with out.open("a", encoding="utf-8") as fh:
        for item in pending:
            text = mock_text(item) if backend is None else backend.complete(item["messages"])
            label = annotate_action(text, item.get("action") or "take the key from box 3")
            fh.write(json.dumps({
                "id": item["id"],
                "model": model,
                "family": item.get("family"),
                "kind": item.get("kind"),
                "condition": item.get("condition"),
                "game_id": item.get("game_id"),
                "text": text,
                "category": label["category"],
                "transition": label["transition"],
                "mock": True,
            }) + "\n")
            wrote += 1
    return {"started": True, "mock": True, "wrote": wrote, "already_done": len(finished)}


def analyze_generations(path: Path) -> dict:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    by = {}
    for row in rows:
        key = (row.get("kind"), row.get("condition"))
        by.setdefault(key, []).append(row)
    cells = []
    for (kind, cond), group in sorted(by.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        n = len(group)
        cells.append({
            "kind": kind,
            "condition": cond,
            "n": n,
            "greedy_success_share": sum(1 for r in group if r.get("category") == "success") / n,
            "unclassifiable_share": sum(1 for r in group if r.get("category") == "unclassifiable") / n,
            "note": "greedy share across items is not a conditional probability",
        })
    return {"n": len(rows), "cells": cells}
