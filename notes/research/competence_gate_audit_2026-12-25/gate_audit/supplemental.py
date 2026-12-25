"""Recompute TextCraft and validate additional historical metric artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

import run
from run import CHECKS, FILES, GATES, baseline, check, gate, read, unique


def blob(repo, branch, path):
    commit = subprocess.check_output(["git", "-C", repo, "rev-parse", branch], text=True).strip()
    raw = subprocess.check_output(["git", "-C", repo, "show", f"{commit}:{path}"])
    key = f"git:{commit}:{path}"
    FILES[key] = hashlib.sha256(raw).hexdigest()
    return raw, key


def tc(repo, archive):
    branch = "65227845c42ddea9a732232fc2b4d961b61dc392"
    raw, source = blob(repo, branch, "wf/textcraft/data/items.jsonl")
    items = {r["id"]: r for r in map(json.loads, raw.splitlines())}
    raw, _ = blob(repo, branch, "notes/textcraft_llama_competence_metrics.json")
    frozen = json.loads(raw)["textcraft"]
    root = archive / "text-wm-fix24/runs/textcraft_score"
    all_paths = sorted(root.glob("shard*/scoring.jsonl"))
    score = unique([r for p in all_paths for r in read(p)], ("model", "condition", "transition_id"))
    out = {}
    for short, model in (("llama","llama3.1-8b-fewshot"), ("qwen","qwen3-8b-fewshot")):
        out[model] = {}
        for label, bucket in (("main", {"main", "success"}), ("with_usefulness", {"main","success","usefulness"})):
            out[model][label] = {}
            for r in ("neutral", "yn_neutral"):
                use = [t for t in items.values() if t["population"] in bucket]
                pairs = [(int(t["population"] == "success"), score[(model, r, t["id"])]["L"], t["pair_id"],
                          t["pair_id"], t["failure_class"]) for t in use]
                b = out[model][label][r] = baseline(pairs)
                field = "competence" if label == "main" else "competence_with_usefulness"
                record = frozen[short][field][r]
                record = record.get("all", record)
                stored = record["est"]
                check(f"TextCraft {model} {label} {r} published AUROC", round(b["pooled"]["auc"], 4), stored)
                if r == "yn_neutral":
                    readout = "yes/no"
                    b["role_auc"] = {}
                    from diagnostics import curves
                    for role in ("goal","ingredient"):
                        ix = [row for t, row in zip(use, pairs) if t["role"] == role]
                        b["role_auc"][role] = curves([row[0] for row in ix], [row[1] for row in ix])["auc"]
                    gate("TextCraft Families sensitivity", model, readout, label, "AUROC",
                         "baseline discrimination / calibration", b["pooled"]["auc"], .70, ">=",
                         len(use), "retrospective rule", source, "robustness only")
                else:
                    gate("TextCraft original", model, "two candidate", label, "pooled AUROC point",
                         "baseline discrimination / calibration", b["pooled"]["auc"], .60, ">=",
                         len(use), "pass", source, "interpretation under original rule")
                    gate("TextCraft original", model, "two candidate", label, "pooled AUROC lower 95%",
                         "baseline discrimination / calibration", record["ci"][0],
                         .50, ">", len(use), "pass", source, "interpretation under original rule",
                         value="historical interval from metrics")
                for row in GATES[-(1 if r == "yn_neutral" else 2):]:
                    row["environment"] = "TextCraft"
    return out


def families(repo):
    for wave, branch, path in [
            ("A", "d01e8cde0babbc89dc75e530ee17cd5efc2ae18f", "notes/families_metrics.json"),
            ("B", "d01e8cde0babbc89dc75e530ee17cd5efc2ae18f", "notes/families_waveb_metrics_2026-11-26.json")]:
        raw, source = blob(repo, branch, path)
        a = json.loads(raw)
        for role in ("models", "reference"):
            for model, b in a[role].items():
                if "competence" not in b:
                    continue
                for metric, v in b["competence"]["checks"].items():
                    limit, relation, n = {
                        "auc_neutral": (.7, ">=", a["items"]["n_primary"] + a["items"]["n_successes"]),
                        "median_yes_no_mass_neutral": (.5, ">=", a["items"]["n_primary"] + a["items"]["n_successes"]),
                        "yes_share_neutral_failures": (.95, "<=", a["items"]["n_primary"]),
                        "yes_share_neutral_successes": (.05, ">=", a["items"]["n_successes"]),
                    }[metric]
                    gate(f"Families wave {wave}", model, "yes/no", "neutral task matched panel",
                         metric, "baseline discrimination / calibration" if "mass" not in metric else
                         "semantic readout validity", v["value"], limit, relation, n,
                         "pass" if v["pass"] else "fail", source, "roster for the model-level claim",
                         value="predicate checked on archived aggregate")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run.archive_root = a.archive
    a.out.mkdir(parents=True, exist_ok=True)
    metrics = tc(str(a.repo), a.archive)
    families(str(a.repo))
    for k, v in (("metrics", metrics), ("gate_ledger", GATES), ("frozen_checks", CHECKS),
                 ("source_manifest", FILES)):
        (a.out / f"{k}.json").write_text(json.dumps(v, indent=2, sort_keys=True) + "\n")
    print(f"{len(GATES)} gate rows and {len(CHECKS)} frozen metric checks")
    print([r for r in CHECKS if not r["matches"]])


if __name__ == "__main__":
    main()
