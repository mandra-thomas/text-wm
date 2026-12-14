"""Blind audit of the generated-outcome classifier (gap audit flag 4), before any Study 7 contrast is read.

    python -m wf.paperA.parser_audit export  --root ROOT     (CPU; after the practice generations exist)
    python -m wf.paperA.parser_audit certify --root ROOT --labels LABELS.csv

`export` draws a seeded sample of practice generations (neutral line only, so no contrast can be seen), stratified by
model, by the item's true outcome and by greedy against sampled, and writes two files under ROOT/audit/:
`blind_sample.csv` (audit_id, action, the engine's success reply, the generated text; nothing else) for the labeller,
and `key.jsonl` (the classifier's class and the item) which the labeller must not see. The labeller, a person or an
agent with no access to the classifier, its code or the key, labels each row success, failure or other by the rule in
the design note (section 5.3) and returns `labels.csv` (audit_id,label).

`certify` compares the labels with the classifier and writes ROOT/gates/parser_audit.json. Certified if all hold:
at least 200 rows labelled; agreement at least 0.95; reversals (classifier success where the label is failure, or the
reverse) at most 1% of rows; at least 20 rows labelled success and 20 labelled failure. Uncertified: no Study 7
contrast is read; a revised classifier needs a logged deviation and a fresh sample (a new seed).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from wf.paperA import common as K
from wf.paperA import models as M

N_PER_CELL = 30  # per model x true outcome x mode: 2 x 2 x 30 = 120 per model, 240 for the minimal pair
MIN_ROWS = 200
AGREE_MIN = 0.95
REVERSAL_MAX = 0.01
MIN_PER_LABEL = 20
LABELS = ("success", "failure", "other")


def export(root: Path, models: tuple[str, ...], seed_tag: str = "audit1") -> dict:
    prac = {t["id"]: t for t in K.load_items(root / "items" / "items_practice.jsonl",
                                               (root / "items" / "items_practice.sha256").read_text().strip())}
    rows, key = [], []
    for m in models:
        gens = [g for g in K.read_jsonl(root / "runs" / m / "practice_gens.jsonl") if g["arm"] == "absent"]
        for outcome in ("success", "failure"):
            for mode in ("greedy", "sample"):
                cell = sorted((g for g in gens if g["outcome"] == outcome and g["mode"] == mode),
                              key=lambda g: (g["item_id"], g["k"]))
                K.rng(seed_tag, m, outcome, mode).shuffle(cell)
                for g in cell[:N_PER_CELL]:
                    key.append({"model": m, "item_id": g["item_id"], "mode": mode, "k": g["k"], "cls": g["cls"],
                                "text": g["text"]})
    K.rng(seed_tag, "order").shuffle(key)
    for i, r in enumerate(key):
        r["audit_id"] = f"a{i:04d}"
        t = prac[r["item_id"]]
        rows.append({"audit_id": r["audit_id"], "action": t["action"], "success_reply": t["candidates"]["o_plus"],
                     "generated_text": r["text"]})
    d = root / "audit"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "blind_sample.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["audit_id", "action", "success_reply", "generated_text"])
        w.writeheader()
        w.writerows(rows)
    K.write_jsonl_atomic(d / "key.jsonl", key)
    rec = {"n": len(rows), "seed_tag": seed_tag, "blind_sha256": K.sha256_file(d / "blind_sample.csv"),
           "key_sha256": K.sha256_file(d / "key.jsonl"), "models": list(models)}
    K.write_json_atomic(d / "export.json", rec)
    return rec


def certify(root: Path, labels_path: Path) -> dict:
    key = {r["audit_id"]: r for r in K.read_jsonl(root / "audit" / "key.jsonl")}
    with Path(labels_path).open(newline="") as fh:
        labels = {r["audit_id"].strip(): r["label"].strip().lower() for r in csv.DictReader(fh)}
    bad = sorted(a for a, lab in labels.items() if lab not in LABELS or a not in key)
    rows = [(key[a]["cls"], lab) for a, lab in labels.items() if a in key and lab in LABELS]
    n = len(rows)
    agree = sum(c == lab for c, lab in rows) / n if n else 0.0
    rev = sum((c, lab) in (("success", "failure"), ("failure", "success")) for c, lab in rows) / n if n else 1.0
    per = {lab: sum(x == lab for _, x in rows) for lab in LABELS}
    problems = []
    if n < MIN_ROWS:
        problems.append(f"{n} labelled rows < {MIN_ROWS}")
    if agree < AGREE_MIN:
        problems.append(f"agreement {agree:.3f} < {AGREE_MIN}")
    if rev > REVERSAL_MAX:
        problems.append(f"reversals {rev:.3f} > {REVERSAL_MAX}")
    for lab in ("success", "failure"):
        if per[lab] < MIN_PER_LABEL:
            problems.append(f"{per[lab]} rows labelled {lab} < {MIN_PER_LABEL}")
    if bad:
        problems.append(f"{len(bad)} rows with an unknown id or label, first {bad[:3]}")
    confusion = {f"{c}->{lab}": sum(1 for x, y in rows if (x, y) == (c, lab)) for c in LABELS for lab in LABELS}
    out = {"pass": not problems, "problems": problems, "n": n, "agreement": agree, "reversal_rate": rev,
           "labels": per, "confusion_classifier_to_label": confusion,
           "labels_sha256": K.sha256_file(Path(labels_path)),
           "key_sha256": K.sha256_file(root / "audit" / "key.jsonl"), "provenance": K.provenance()}
    K.write_json_atomic(root / "gates" / "parser_audit.json", out)
    return out


def certified(root: Path) -> bool:
    p = root / "gates" / "parser_audit.json"
    try:
        rec = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return rec.get("pass") is True and rec.get("key_sha256") == K.sha256_file(root / "audit" / "key.jsonl")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="wf.paperA.parser_audit")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--root", required=True)
    e.add_argument("--tier", default="minimal")
    c = sub.add_parser("certify")
    c.add_argument("--root", required=True)
    c.add_argument("--labels", required=True)
    a = p.parse_args(argv)
    if a.cmd == "export":
        models = tuple(m for m in M.TIERS[a.tier] if m != M.THINK)
        print(json.dumps(export(Path(a.root), models)))
        return 0
    out = certify(Path(a.root), Path(a.labels))
    print(json.dumps({k: out[k] for k in ("pass", "problems", "n", "agreement", "reversal_rate", "labels")}))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
