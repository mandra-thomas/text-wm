"""Render and independently validate every eligible non-goal screen prompt."""
from __future__ import annotations

import gzip
import hashlib
import json
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path

from wf.evidence_processing.stimuli import canonical_hash
from . import _bg as bg, _md as md, _world as world

NOTES = Path(__file__).resolve().parents[3] / "notes/research/sgu_screen_2026-12-24"
REFERENCE = "4a4d9cda725cbf3145b127501892de0fb8a52e2a7270b03aac8fd2690f3878c1"
TAG = "gemma4-31b-it"
SPLITS = ("calibration", "practice")
CONTROLS = tuple(md.Unit("ordinary", md.Cell("irrelevant", 5, 5, c).ptype(x, p, "poster"))
                 for c, x, p in product("AB", "SO", "yn"))
P = tuple(c.exact * F(4, 5) for c in md.PRACTICE_CUE)
BLIND = tuple(c.base * F(4, 5) for c in md.PRACTICE_CUE)


def oracle():
    denominator = [(a-b)**2/2 for a, b in zip(P, BLIND, strict=True)]
    constant = sum((a-F(2, 5))**2/2 for a in P)/8
    if (P != tuple(F(x, 100) for x in (72, 8, 40, 40, 8, 72, 40, 40))
            or denominator != [F(32, 625)]*8 or constant != F(16, 625)):
        raise ValueError("wrong decision grid")
    return {"take": list(map(str, P)), "cue_blind": list(map(str, BLIND)),
            "blind_regret_per_cell": str(denominator[0]), "constant_regret": str(constant),
            "constant_share": str(1-constant/denominator[0])}


def _items(split, technical):
    if not technical:
        return md.items_for(split)
    items = md.items_for("smoke")
    for i, item in enumerate(items):
        pair = md.POOLS["smoke"][2*i:2*i+2]
        item["A"], item["B"] = pair if split == "calibration" else pair[::-1]
        item.pop("item_hash")
        item.update(id=f"technical-{split}-{i:03d}", partition=f"technical-{split}")
        item["item_hash"] = bg._hash(item)
    return items


def _row(item, family, split, u, j):
    pt = u.pt
    answer = bg.exact(pt)
    if answer != world.closed_form(pt.kind, pt.r, pt.q, pt.h, pt.cue, pt.hist, pt.ques):
        raise ValueError("oracle disagreement")
    messages = md.messages(item, u)
    text = messages[1]["content"]
    role = ("stated" if split == "calibration" else "decision" if j < 32 else
            "posterior" if j < 52 else "plain" if j < 76 else "random")
    if (text.count(f'''The player's task reads: "{item["neutral"]}".''') != 1
            or not text.endswith(bg.QUESTIONS[pt.ques, pt.pol].format(a=item["A"]))
            or (pt.chan == "poster" and text.count(md._cue_line(item, pt)) != int(role != "posterior"))
            or ("Known fact about this house: with" in text) != (role == "posterior")):
        raise ValueError("unexpected task, question, cue or posterior")
    return {"key": item["id"]+"|"+u.key, "family_id": family, "item": item["id"], "split": split,
            "kind": role, "unit": u.key, "question": pt.ques, "polarity": pt.pol,
            "target": str(answer), "yes_target": str(answer if pt.pol == "y" else 1-answer),
            "messages": messages, "prompt_sha256": bg._hash(messages)}


@lru_cache(maxsize=1)
def generate():
    groups, all_items, rows = {}, [], []
    words = sum(md.POOLS.values(), ())
    if len(words) != len(set(words)):
        raise ValueError("object reused across pools")
    for technical, split in product((False, True), SPLITS):
        items = _items(split, technical)
        all_items.extend(items)
        units = md.units(split) + (CONTROLS if split == "practice" else ())
        if len(units) != (36 if split == "calibration" else 84):
            raise ValueError("wrong cell roster")
        families = []
        for i, item in enumerate(items):
            family = f"technical-{i:03d}" if technical else item["id"]
            group = [_row(item, family, split, u, j) for j, u in enumerate(units)]
            families.append(group)
            rows.extend(group)
        groups[technical, split] = families
    digests = [r["prompt_sha256"] for r in rows]
    aggregate = hashlib.sha256("".join(digests).encode()).hexdigest()
    if (len(rows) != 4848 or len(set(digests)) != len(rows)
            or len({r["key"] for r in rows}) != len(rows) or aggregate != REFERENCE):
        raise ValueError("prompt identity drift")
    summary = {"model": TAG, "oracle": oracle(), "messages_sha256": aggregate,
               "rows_sha256": canonical_hash(rows), "items": all_items,
               "counts": {"technical": [240, 240, 240], "calibration": [576, 72, 72],
                          "practice": [4032, 168, 168]}}
    return groups, rows, summary


def partition(split, pass_id):
    groups = generate()[0]
    if split == "technical":
        return [a+b for a, b in zip(*(groups[True, s] for s in SPLITS), strict=True)]
    return groups[False, split][:None if pass_id == "primary" else 2]


def write_manifest(dest):
    _, rows, summary = generate()
    dest.mkdir(exist_ok=True, parents=True)
    examples = [rows[i] for i in (12, 32, 578, 579, 583, 594, 599, 610, 642, 654, 659)]
    for name, data in (("manifest", summary), ("examples", examples)):
        with (dest / (name+".json")).open("x") as file:
            json.dump(data, file, indent=2, sort_keys=True)
            file.write("\n")
    with (dest / "prompts.jsonl.gz").open("xb") as out, gzip.GzipFile(
            filename="", mode="wb", fileobj=out, mtime=0) as stream:
        for r in rows:
            stream.write((json.dumps(r, sort_keys=True)+"\n").encode())
    return {"manifest": summary["rows_sha256"], "messages": len(rows)}


@lru_cache(maxsize=1)
def verify_frozen():
    _, rows, summary = generate()
    with gzip.open(NOTES / "prompts.jsonl.gz", "rt") as stream:
        if (summary != json.loads((NOTES / "manifest.json").read_text())
                or any(r != json.loads(line) for r, line in zip(rows, stream, strict=True))):
            raise ValueError("literal manifest mismatch")
    return summary["rows_sha256"]
