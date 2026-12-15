"""Blind audit of the generated-outcome classifier (gap audit flag 4), before any Study 7 contrast is read.

    python -m wf.paperA.parser_audit export  --root ROOT     (CPU; after the practice generations exist)
    python -m wf.paperA.parser_audit certify --root ROOT --labels LABELS.csv

`export` draws a seeded sample per model of (1) practice generations under the neutral line, stratified by the item's
true outcome and by greedy against sampled, and (2) after review finding 4, greedy evaluation generations on C items
under the aligned and swapped lines pooled, stratified by the classifier's class (success, failure, other) so that
paraphrases and other texts are represented. The line is never shown to the labeller and nobody summarises the
sample by line. It writes two files under ROOT/audit/:
`blind_sample.csv` (audit_id, action, the engine's success reply, the generated text; nothing else) for the labeller,
and `key.jsonl` (the classifier's class and the item) which the labeller must not see. The labeller, a person or an
agent with no access to the classifier, its code or the key, labels each row success, failure or other by the rule in
the design note (section 5.3) and returns `labels.csv` (audit_id,label).

`certify` compares the labels with the classifier and writes ROOT/gates/parser_audit.json. Certified if all hold:
at least 160 rows labelled (80 per model, each model agreeing at 0.95 or more); agreement at least 0.95; reversals (classifier success where the label is failure, or the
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

N_PER_CELL = 15  # practice: per model x true outcome x mode, 2 x 2 x 15 = 60 per model
N_EVAL_PER_CLASS = 20  # evaluation C items, per model x classifier class: up to 3 x 20 = 60 per model
MIN_ROWS = 160
MIN_PER_MODEL = 80
AGREE_MIN = 0.95
REVERSAL_MAX = 0.01
MIN_PER_LABEL = 20
LABELS = ("success", "failure", "other")


N_THINK_PER_CLASS = 40  # D1: the reasoning condition's sampled answers, line hidden, per classifier class


def audit_dir(root: Path, tier: str = "minimal") -> Path:
    """D1: each tier audits its own models in its own folder; the frozen minimal tier keeps `audit/`."""
    return root / ("audit" if tier == "minimal" else f"audit_{tier}")


def audit_gate(root: Path, tier: str = "minimal") -> Path:
    return root / "gates" / ("parser_audit.json" if tier == "minimal" else f"parser_audit_{tier}.json")


def export(root: Path, models: tuple[str, ...], seed_tag: str = "audit1", tier: str = "minimal") -> dict:
    prac = {t["id"]: t for t in K.load_items(root / "items" / "items_practice.jsonl",
                                               (root / "items" / "items_practice.sha256").read_text().strip())}
    rows, key = [], []
    evs = {t["id"]: t for t in K.load_items(root / "items" / "items_eval.jsonl")} \
        if (root / "items" / "items_eval.jsonl").exists() else {}
    for m in models:
        d = root / "runs" / m
        if m == M.THINK:  # D1: reasoning answers (the trace is kept; the classifier reads the final answer)
            tg = [g for g in K.read_jsonl(d / "validity_gens.jsonl") if g["mode"] == "sample"]
            for cls in ("success", "failure", "other"):
                cell = sorted((g for g in tg if g["cls"] == cls), key=lambda g: (g["item_id"], g["arm"], g["k"]))
                K.rng(seed_tag, m, "think", cls).shuffle(cell)
                for g in cell[:N_THINK_PER_CLASS]:
                    key.append({"model": m, "item_id": g["item_id"], "mode": "sample", "k": g["k"], "cls": cls,
                                "text": g["text"], "stratum": "think", "arm_hidden": g["arm"]})
            continue
        gens = [g for g in K.read_jsonl(d / "practice_gens.jsonl") + K.read_jsonl(d / "practice_samples.jsonl")
                if g["arm"] == "absent"]
        for outcome in ("success", "failure"):
            for mode in ("greedy", "sample"):
                cell = sorted((g for g in gens if g["outcome"] == outcome and g["mode"] == mode),
                              key=lambda g: (g["item_id"], g["k"]))
                K.rng(seed_tag, m, outcome, mode).shuffle(cell)
                for g in cell[:N_PER_CELL]:
                    key.append({"model": m, "item_id": g["item_id"], "mode": mode, "k": g["k"], "cls": g["cls"],
                                "text": g["text"], "stratum": "practice"})
        ev = [g for g in K.read_jsonl(d / "eval_greedy.jsonl") if g["kind"] == "C" and g["mode"] == "greedy"]
        for cls in ("success", "failure", "other"):
            cell = sorted((g for g in ev if g["cls"] == cls), key=lambda g: (g["item_id"], g["arm"]))
            K.rng(seed_tag, m, "eval", cls).shuffle(cell)
            for g in cell[:N_EVAL_PER_CLASS]:
                key.append({"model": m, "item_id": g["item_id"], "mode": "greedy", "k": 0, "cls": cls,
                            "text": g["text"], "stratum": "eval", "arm_hidden": g["arm"]})
    K.rng(seed_tag, "order").shuffle(key)
    for i, r in enumerate(key):
        r["audit_id"] = f"a{i:04d}"
        t = prac.get(r["item_id"]) or evs[r["item_id"]]
        rows.append({"audit_id": r["audit_id"], "action": t["action"], "success_reply": t["candidates"]["o_plus"],
                     "generated_text": r["text"]})
    d = audit_dir(root, tier)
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


def certify(root: Path, labels_path: Path, tier: str = "minimal") -> dict:
    key = {r["audit_id"]: r for r in K.read_jsonl(audit_dir(root, tier) / "key.jsonl")}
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
    per_model: dict = {}
    for a_, lab in labels.items():
        if a_ in key and lab in LABELS:
            mm = per_model.setdefault(key[a_]["model"], [0, 0, 0])
            mm[0] += 1
            mm[1] += key[a_]["cls"] == lab
            mm[2] += (key[a_]["cls"], lab) in (("success", "failure"), ("failure", "success"))
    model_ok = {m: n_m >= MIN_PER_MODEL and ok_m / n_m >= AGREE_MIN and rv_m / n_m <= REVERSAL_MAX
                for m, (n_m, ok_m, rv_m) in per_model.items()}
    if tier == "minimal":  # frozen: every model must pass, or nothing is certified
        for m, (n_m, ok_m, _) in per_model.items():
            if n_m < MIN_PER_MODEL or ok_m / n_m < AGREE_MIN:
                problems.append(f"{m}: {ok_m}/{n_m} agree (needs {MIN_PER_MODEL} rows and {AGREE_MIN})")
        certified_models = sorted(per_model) if not problems else []
    else:  # D1 (review of D1, finding 7): each model certified on its own rows (agreement, reversals, row count);
        # the tier-level structure checks (labels known, enough rows of each label) still apply
        problems = [p_ for p_ in problems if not p_.startswith(("agreement", "reversals"))]
        certified_models = sorted(m for m, ok in model_ok.items() if ok) if not problems else []
    confusion = {f"{c}->{lab}": sum(1 for x, y in rows if (x, y) == (c, lab)) for c in LABELS for lab in LABELS}
    out = {"pass": bool(certified_models), "problems": problems, "n": n, "agreement": agree, "reversal_rate": rev,
           "models": certified_models, "models_sampled": sorted(per_model),
           "per_model": {m: {"n": v[0], "agree": v[1], "reversals": v[2], "certified": model_ok[m]}
                         for m, v in per_model.items()},
           "labels": per, "confusion_classifier_to_label": confusion,
           "labels_sha256": K.sha256_file(Path(labels_path)),
           "key_sha256": K.sha256_file(audit_dir(root, tier) / "key.jsonl"), "tier": tier,
           "provenance": K.provenance()}
    K.write_json_atomic(audit_gate(root, tier), out)
    return out


def certified(root: Path, model: str | None = None, tier: str | None = None) -> bool:
    """An audit passed for its key file and, with a model, certified that model ("models" lists the certified ones).
    Without a tier, any tier's audit counts for a model (each model is sampled by one tier's audit); callers asking
    about a tier as a whole pass the tier (review of D1, finding 1)."""
    tiers = [tier] if tier else ["minimal"] + [t for t in M.TIERS if t != "minimal"]
    for t in tiers:
        try:
            rec = json.loads(audit_gate(root, t).read_text())
            ok = rec.get("pass") is True and rec.get("key_sha256") == K.sha256_file(audit_dir(root, t) / "key.jsonl")
        except (OSError, json.JSONDecodeError):
            continue
        if ok and (model is None or model in rec.get("models", [])):
            return True
    return False


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="wf.paperA.parser_audit")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--root", required=True)
    e.add_argument("--tier", default="minimal")
    c = sub.add_parser("certify")
    c.add_argument("--root", required=True)
    c.add_argument("--labels", required=True)
    c.add_argument("--tier", default="minimal")
    a = p.parse_args(argv)
    if a.cmd == "export":
        models = tuple(m for m in M.TIERS[a.tier] if m != M.THINK or a.tier == "strong")
        def finished(m: str) -> bool:  # D1 review finding 2: a gen-scope strong model ends with GEN_DONE
            d = Path(a.root) / "runs" / m
            if (d / "DONE").exists():
                return True
            return a.tier == "strong" and m != M.THINK and (d / "GEN_DONE").exists() and \
                json.loads((d / "GEN_DONE").read_text()).get("tier") == "strong"
        missing = [m for m in models if (m != M.THINK and not (Path(a.root) / "gates" / f"{m}.json").exists())
                   or not finished(m)]
        if missing:  # review finding 14: never freeze an export before every model's generations exist
            print(f"audit export waits for {missing}")
            return 2
        if (audit_dir(Path(a.root), a.tier) / "export.json").exists():
            print("audit export already written for this tier; never redrawn")
            return 0
        print(json.dumps(export(Path(a.root), models, tier=a.tier)))
        return 0
    out = certify(Path(a.root), Path(a.labels), a.tier)
    print(json.dumps({k: out[k] for k in ("pass", "problems", "n", "agreement", "reversal_rate", "labels")}))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
