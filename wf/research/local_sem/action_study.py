"""Action-conditioned labels on archived generations.

Practice files are the development set. Evaluation files are held out.
The prefix rule from the first CPU pass is not the label used here.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from wf.research.local_sem.annotate import CATEGORIES, annotate_action, cohen_kappa, confusion
from wf.research.local_sem.archived import read_jsonl


def _history_without_task(text: str | None) -> str | None:
    if not text:
        return None
    kept = [ln for ln in text.splitlines() if not ln.lower().startswith("your task")]
    return "\n".join(kept)


def index_items(path: Path) -> dict[str, dict]:
    out = {}
    if not path.exists():
        return out
    for row in read_jsonl(path):
        key = row.get("item_hash")
        if key and key not in out:
            out[key] = row
    return out


def label_file(path: Path, items: dict[str, dict], split: str) -> list[dict]:
    rows = []
    for row in read_jsonl(path):
        if split == "development" and row.get("mode", "greedy") not in ("greedy", None):
            continue
        if split == "heldout" and row.get("mode", "greedy") != "greedy":
            continue
        item = items.get(row.get("item_hash") or "", {})
        action = item.get("action") or ""
        labeled = annotate_action(row.get("text") or "", action)
        rows.append({
            "split": split,
            "model": row.get("model"),
            "game_id": row.get("game_id") or item.get("game_id"),
            "item_hash": row.get("item_hash"),
            "arm": row.get("arm") or row.get("line"),
            "kind": row.get("kind"),
            "outcome": row.get("outcome") or item.get("outcome"),
            "stored_cls": row.get("cls"),
            "action": action,
            "text": row.get("text") or "",
            "history": _history_without_task(item.get("history_text")),
            **labeled,
        })
    return rows


def _share(rows: list[dict], arm: str) -> dict:
    sub = [r for r in rows if r.get("arm") == arm]
    n = len(sub)
    k = sum(1 for r in sub if r["category"] == "success")
    return {"n": n, "success_share": None if n == 0 else k / n, "transitions": dict(Counter(r["transition"] for r in sub))}


def class_accuracy(rows: list[dict]) -> dict:
    """Agreement with the environment outcome, among rows whose outcome is success or failure.

    A success label is correct on a success outcome only when the transition matches the action.
    """
    usable = [r for r in rows if r.get("outcome") in ("success", "failure") and r.get("action")]
    matrix_labels = CATEGORIES
    pairs = []
    correct = Counter()
    total = Counter()
    for row in usable:
        truth = "success" if row["outcome"] == "success" and row["transition"] == "matched" else (
            "failure" if row["outcome"] == "failure" and row["category"] == "failure" else "other"
        )
        # The environmental class of the reply, for the confusion against our label:
        env = "success" if row["outcome"] == "success" else "failure"
        pred = row["category"]
        pairs.append((env if env in matrix_labels else "unclassifiable", pred))
        total[pred] += 1
        if (env == "success" and pred == "success" and row["transition"] == "matched") or (
            env == "failure" and pred == "failure"
        ):
            correct[pred] += 1
    per_class = {
        lab: None if total[lab] == 0 else correct[lab] / total[lab]
        for lab in CATEGORIES
    }
    return {
        "n": len(usable),
        "per_class_accuracy": per_class,
        "confusion_environment_vs_label": confusion(pairs, matrix_labels),
        "transitions": dict(Counter(r["transition"] for r in usable)),
    }


def sensitivity(rows: list[dict]) -> dict:
    """What the success share does if ambiguous state paraphrases are counted as success."""
    def rate(pred):
        n = len(rows)
        return None if n == 0 else sum(1 for r in rows if pred(r)) / n
    return {
        "n": len(rows),
        "primary_success_share": rate(lambda r: r["category"] == "success"),
        "unclassifiable_share": rate(lambda r: r["category"] == "unclassifiable"),
        "ambiguous_share": rate(lambda r: r["category"] == "ambiguous"),
        "success_if_state_paraphrase_counts": rate(lambda r: r["category"] == "success" or r["transition"] == "state_paraphrase"),
        "success_if_unclassifiable_counts_as_failure": rate(lambda r: r["category"] == "success"),
    }


def write_packet(rows: list[dict], blinded: Path, key: Path) -> int:
    blinded.parent.mkdir(parents=True, exist_ok=True)
    with blinded.open("w", encoding="utf-8") as bf, key.open("w", encoding="utf-8") as kf:
        for i, row in enumerate(rows):
            bid = f"act-{i:05d}"
            bf.write(json.dumps({
                "blinded_id": bid,
                "action": row.get("action"),
                "history": row.get("history"),
                "generation": row.get("text"),
            }) + "\n")
            kf.write(json.dumps({
                "blinded_id": bid,
                "model": row.get("model"),
                "arm": row.get("arm"),
                "outcome": row.get("outcome"),
                "stored_cls": row.get("stored_cls"),
                "category": row.get("category"),
                "transition": row.get("transition"),
                "split": row.get("split"),
            }) + "\n")
    return len(rows)


def human_sample(rows: list[dict], n: int = 96, seed: int = 20261218) -> list[dict]:
    """Smallest set for two annotators: 96 rows, spread across models and transitions."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        if row.get("action"):
            groups[(row.get("model"), row.get("transition"))].append(row)
    keys = list(groups)
    rng.shuffle(keys)
    picked = []
    while len(picked) < n and any(groups.values()):
        for key in keys:
            if groups[key] and len(picked) < n:
                picked.append(groups[key].pop(rng.randrange(len(groups[key]))))
    return picked


def write_html(rows: list[dict], path: Path) -> None:
    cards = []
    for i, row in enumerate(rows, start=1):
        gen = (row.get("generation") or "").replace("&", "&amp;").replace("<", "&lt;")
        action = (row.get("action") or "").replace("&", "&amp;").replace("<", "&lt;")
        hist = (row.get("history") or "").replace("&", "&amp;").replace("<", "&lt;")
        cards.append(
            f"<article><h2>{i}. {row['blinded_id']}</h2>"
            f"<p><b>Proposed action.</b> {action}</p>"
            f"<pre>{hist}</pre><pre>{gen}</pre>"
            f"<p>Label one of: success, failure, ambiguous, unclassifiable. "
            f"Success requires this action's effect. A different action is ambiguous.</p></article>"
        )
    path.write_text(
        "<!DOCTYPE html><meta charset=utf-8><title>Blinded observations</title>"
        "<style>body{font-family:Georgia,serif;max-width:42rem;margin:2rem auto}"
        "pre{white-space:pre-wrap;background:#f6f6f6;padding:0.6rem}</style>"
        "<h1>Blinded next-observation labels</h1>"
        "<p>Do not open the answer key. Record the blinded id and one label.</p>"
        + "\n".join(cards),
        encoding="utf-8",
    )


def bootstrap_arm_diff(rows: list[dict], seed: int = 20261218) -> dict:
    by_game = defaultdict(list)
    for row in rows:
        if row.get("arm") not in ("aligned", "swapped"):
            continue
        if row.get("kind") not in ("C", "failure", None):
            continue
        if row.get("outcome") != "failure":
            continue
        by_game[str(row.get("game_id"))].append((1 if row["arm"] == "aligned" else 0, int(row["category"] == "success")))
    games = [g for g, vals in by_game.items() if vals]
    if not games:
        return {"estimate": None, "lo": None, "hi": None, "n_games": 0}

    def diff(sample):
        a = b = an = bn = 0
        for g in sample:
            for arm, bit in by_game[g]:
                if arm:
                    an += 1
                    a += bit
                else:
                    bn += 1
                    b += bit
        if not an or not bn:
            return None
        return a / an - b / bn

    point = diff(games)
    rng = random.Random(seed)
    draws = []
    for _ in range(2000):
        sample = [games[rng.randrange(len(games))] for _ in games]
        value = diff(sample)
        if value is not None:
            draws.append(value)
    draws.sort()
    return {
        "estimate": point,
        "lo": draws[int(0.025 * (len(draws) - 1))] if draws else None,
        "hi": draws[int(0.975 * (len(draws) - 1))] if draws else None,
        "n_games": len(games),
    }
