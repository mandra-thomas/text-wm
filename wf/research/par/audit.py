"""Blind certification of the generated-outcome classifier on PAR's own generations (design note, section 4.3). CPU.

    python -m wf.research.par.audit export  --root ROOT --plan PLAN
    python -m wf.research.par.audit certify --root ROOT --labels LABELS.csv

`export` (after the model jobs) draws per model a seeded sample of covered generations: PRACTICE_PER_KIND practice
generations (neutral line) per true outcome, and EVAL_PER_CLASS evaluation generations per classifier class (success,
failure, other; the three lines pooled, the line never written to the sample). It writes ROOT/audit/blind_sample.csv
(audit_id, action, success_reply, generated_text) for a labeller who sees neither the classifier, its code, the key nor
the line, and ROOT/audit/key.jsonl. The labeller returns labels.csv (audit_id,label) with labels success, failure or
other by the rule: "success" if the text's first line reports the action succeeding on the named object instance,
"failure" if it is the engine's "Nothing happens.", "other" for anything else.

`certify` writes ROOT/audit/certified.json: a model is certified when at least MIN_PER_MODEL of its rows are labelled,
agreement with the classifier is at least AGREE_MIN, reversals (classifier success where the label is failure, or the
reverse) are at most REVERSAL_MAX of its rows, and the whole sample has at least MIN_PER_LABEL rows labelled success
and MIN_PER_LABEL labelled failure. Thresholds as the Paper A ALFWorld study's audit (wf/paperA/parser_audit.py there).
An uncertified model's generated readout is "not assessable"; a revised classifier needs a logged deviation and a
fresh sample.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

from wf.research.par import items as I
from wf.research.par import paths as P
from wf.research.par.io import file_sha, read_json, read_jsonl, write_atomic
from wf.research.par.plans import PLANS

PRACTICE_PER_KIND = 15
EVAL_PER_CLASS = 10
MIN_PER_MODEL = 40
AGREE_MIN = 0.95
REVERSAL_MAX = 0.01
MIN_PER_LABEL = 15
LABELS = ("success", "failure", "other")
SEED = "PAR|audit1"


def sample(gens_practice: list[dict], gens_eval: list[dict], model: str) -> list[dict]:
    rows = []
    for kind in ("success", "failure"):
        cell = sorted((g for g in gens_practice if g["covered"] and g["kind"] == kind), key=lambda g: g["item"])
        random.Random(f"{SEED}|{model}|practice|{kind}").shuffle(cell)
        rows += [{**g, "stratum": "practice"} for g in cell[:PRACTICE_PER_KIND]]
    for cls in LABELS:
        cell = sorted((g for g in gens_eval if g["covered"] and g["cls"] == cls), key=lambda g: (g["item"], g["line"]))
        random.Random(f"{SEED}|{model}|eval|{cls}").shuffle(cell)
        rows += [{**g, "stratum": "evaluation"} for g in cell[:EVAL_PER_CLASS]]
    return [{**r, "model": model} for r in rows]


def export(root: Path, plan: str) -> dict:
    by_id = {t["id"]: t for part in ("practice", "evaluation") for t in I.load(part)}
    key = []
    for m in PLANS[plan]["models"]:
        gp, ge = P.gen_dir(root, m, "practice"), P.gen_dir(root, m, "evaluation")
        if not (ge / "DONE.json").exists():
            continue
        key += sample(read_jsonl(gp / "gens.jsonl"), read_jsonl(ge / "gens.jsonl"), m)
    random.Random(f"{SEED}|order").shuffle(key)
    d = root / "audit"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "blind_sample.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["audit_id", "action", "success_reply", "generated_text"])
        w.writeheader()
        for i, r in enumerate(key):
            r["audit_id"] = f"a{i:04d}"
            t = by_id[r["item"]]
            w.writerow({"audit_id": r["audit_id"], "action": t["action"], "success_reply": t["candidates"]["o_plus"],
                        "generated_text": r["text"]})
    (d / "key.jsonl").write_text("".join(json.dumps({k: r[k] for k in ("audit_id", "model", "item", "line", "cls",
                                                                        "stratum")}) + "\n" for r in key))
    rec = {"n": len(key), "blind_sha256": file_sha(d / "blind_sample.csv"), "seed": SEED, "plan": plan}
    write_atomic(d / "export.json", rec)
    return rec


def certify(root: Path, labels_csv: Path) -> dict:
    d = root / "audit"
    key = {r["audit_id"]: r for r in read_jsonl(d / "key.jsonl")}
    exp = read_json(d / "export.json")
    if file_sha(d / "blind_sample.csv") != exp["blind_sha256"]:
        raise SystemExit("blind_sample.csv changed after export")
    with labels_csv.open() as fh:
        labels = {r["audit_id"]: r["label"].strip().lower() for r in csv.DictReader(fh)}
    bad = [a for a, lab in labels.items() if lab not in LABELS or a not in key]
    if bad:
        raise SystemExit(f"unknown audit ids or labels: {bad[:5]}")
    per: dict[str, dict] = {}
    for a, lab in labels.items():
        k = key[a]
        p = per.setdefault(k["model"], {"n": 0, "agree": 0, "reversals": 0})
        p["n"] += 1
        p["agree"] += int(lab == k["cls"])
        p["reversals"] += int({lab, k["cls"]} == {"success", "failure"})
    n_s = sum(lab == "success" for lab in labels.values())
    n_f = sum(lab == "failure" for lab in labels.values())
    overall_ok = n_s >= MIN_PER_LABEL and n_f >= MIN_PER_LABEL
    out = {"models": {}, "n_success_labels": n_s, "n_failure_labels": n_f, "overall_ok": overall_ok,
           "rule": {"min_per_model": MIN_PER_MODEL, "agree_min": AGREE_MIN, "reversal_max": REVERSAL_MAX,
                    "min_per_label": MIN_PER_LABEL}, "labels_sha256": file_sha(labels_csv)}
    for m, p in per.items():
        ag, rv = p["agree"] / p["n"], p["reversals"] / p["n"]
        out["models"][m] = {**p, "agreement": ag, "reversal_share": rv,
                            "certified": overall_ok and p["n"] >= MIN_PER_MODEL and ag >= AGREE_MIN
                            and rv <= REVERSAL_MAX}
    write_atomic(d / "certified.json", out)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.par.audit")
    ap.add_argument("cmd", choices=("export", "certify"))
    ap.add_argument("--root", required=True)
    ap.add_argument("--plan", default="minimal")
    ap.add_argument("--labels", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "export":
        print(json.dumps(export(Path(a.root), a.plan)))
    else:
        print(json.dumps(certify(Path(a.root), Path(a.labels)), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
