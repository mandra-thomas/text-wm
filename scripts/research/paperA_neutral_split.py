"""Post hoc, descriptive: split stored goal contrasts into their two parts against the neutral task line (CPU only).

The studies report "task names the action's object" minus "task names another object". Each also scored a neutral line
("explore the house" or "explore the room"). This script reports, per model and item group,

    matching line minus neutral, other-object line minus neutral, and their difference (the published contrast),

and the neutral line's own level. It refuses to write anything unless the difference reproduces the study's own committed
estimate in every group: LS's three cell groups in nats; X1's and X2's plain failures, mention-matched failures and success
twins, in nats, and the two failure groups in probability as well. The neutral line is not matched to the goal lines in length
or content, so the split is descriptive. No test, no multiplicity correction.

X1 and X2 are read on their matched pairs only (a plain failure, its mention-matched failure and its success twin, all "take"
actions). X2's TextWorld set also holds 223 unpaired "put" failures; they are left out, because they have no counterpart in the
other two groups.

Inputs: LS scores committed at 573a78c (read with `git show`); X1 and X2 full chat scores in the local archive, whose
SHA-256 are written to the output. Run from anywhere inside the repository:

    python scripts/research/paperA_neutral_split.py --archive ARCHIVE/research_2026-12 --out notes/research/paperA_neutral_split.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np

B, SEED = 2000, 20261215
LS_COMMIT, X1_COMMIT, X2_COMMIT = "573a78c", "405c4ea", "0746eb7"
LS_DIR = "notes/research/LS_analysis/"
LS_MODELS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct", "qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it")
GROUPS = ("failure", "mfail", "twin")  # plain failure, mention-matched failure, success twin
X_MODELS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct")


def show(commit, path):
    return subprocess.run(["git", "show", f"{commit}:{path}"], capture_output=True, check=True, text=True).stdout


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(np.asarray(x) / 2.0))


def summary(x, cluster):
    """Mean with a 95% percentile interval from resampling whole clusters."""
    x = np.asarray(x, float)
    names, idx = np.unique(np.asarray(cluster), return_inverse=True)
    s, c = np.bincount(idx, weights=x), np.bincount(idx)
    draw = np.random.default_rng(SEED).integers(0, len(names), (B, len(names)))
    boot = s[draw].sum(1) / c[draw].sum(1)
    return {"est": float(x.mean()), "ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])],
            "n": len(x), "n_clusters": len(names)}


def split(al, sw, ne, cluster):
    al, sw, ne = (np.asarray(v, float) for v in (al, sw, ne))
    out = {}
    for scale, f in (("nats", lambda v: v), ("prob", sigmoid)):
        a, s, n = f(al), f(sw), f(ne)
        out[scale] = {"matching_minus_neutral": summary(a - n, cluster), "other_minus_neutral": summary(s - n, cluster),
                      "contrast": summary(a - s, cluster)}
    return out


def close(name, got, want, tol):
    if not math.isclose(got, want, abs_tol=tol):
        raise SystemExit(f"STOP: {name}: recomputed {got:.6f}, committed {want:.6f}")


def ls_split():
    """Content log-odds averaged over both question polarities; cells averaged within item, then over the 96 items."""
    met = json.loads(show(LS_COMMIT, LS_DIR + "analysis_preferred/metrics.json"))["models"]
    levels = ("-2", "-1", "0", "1", "2")
    cells = {"announced_random_open": (("v",), ("H0", "Hn"), "P2_announced_random_open"),
             "failure_settled": (levels, ("Hf",), "P3_settled_failure"),
             "success_settled": (levels, ("Hs",), "P7_settled_success")}
    out = {}
    for m in LS_MODELS:
        rows = [json.loads(x) for x in show(LS_COMMIT, f"{LS_DIR}evaluation/{m}/scores.jsonl").splitlines()]
        ids = [r["item"] for r in rows]

        def content(r, key):
            s, f = (r["scores"][f"{key}|{q}"] for q in "sf")
            return 0.5 * ((s["lp_yes"] - s["lp_no"]) - (f["lp_yes"] - f["lp_no"]))

        out[m] = {}
        for name, (lv, hs, key) in cells.items():
            part = {c: np.array([[content(r, f"goal|{l}|{h}|{c}") - content(r, f"neutral|-|{h}|-") for l in lv for h in hs]
                                 for r in rows]).mean(1) for c in "AB"}
            close(f"LS {m} {name}", float((part["A"] - part["B"]).mean()), met[m]["estimands"][key]["estimate"], 1e-6)
            out[m][name] = {"nats": {"matching_minus_neutral": summary(part["A"], ids),
                                     "other_minus_neutral": summary(part["B"], ids),
                                     "contrast": summary(part["A"] - part["B"], ids)}}
    return out


def x_split(path, keep, met, label):
    """Yes/no log-odds on the matched pairs of one X1 or X2 run, for each of the three item groups."""
    rows = {}
    for line in path.open():
        r = json.loads(line)
        if r["condition"] in ("yn_aligned", "yn_swapped", "yn_absent") and (keep is None or r["pair_id"] in keep):
            rows.setdefault(r["item_set"], {}).setdefault(r["pair_id"], {"game": r["game_id"]})[r["condition"]] = r["L"]
    pairs = sorted(set.intersection(*(set(rows[g]) for g in GROUPS)))
    games = [rows["mfail"][p]["game"] for p in pairs]
    score = {g: {c: np.array([rows[g][p][c] for p in pairs]) for c in ("yn_aligned", "yn_swapped", "yn_absent")} for g in GROUPS}
    out = {}
    for g in GROUPS:
        out[g] = split(score[g]["yn_aligned"], score[g]["yn_swapped"], score[g]["yn_absent"], games)
        out[g]["neutral_level"] = summary(score[g]["yn_absent"], games)
    # every group against the study's own committed values
    plain, matched = met["cells"]["vs_failure"]["yn"], met["cells"]["vs_mention_matched_failure"]["yn"]
    for g, cell, key in (("failure", plain, "fail"), ("mfail", matched, "fail"), ("twin", plain, "twin"), ("twin", matched, "twin")):
        close(f"{label} {g} nats", out[g]["nats"]["contrast"]["est"], cell[f"nats_{key}"]["est"], 1e-3)
        if key == "fail":
            close(f"{label} {g} prob", out[g]["prob"]["contrast"]["est"], cell["prob_shift_fail"]["est"], 1e-3)
    # paired change of each part from the plain to the mention-matched failure of the same pair
    out["mention_matched_minus_plain"] = {}
    for scale, f in (("nats", lambda v: v), ("prob", sigmoid)):
        part = {g: {c: f(score[g][c]) - f(score[g]["yn_absent"]) for c in ("yn_aligned", "yn_swapped")} for g in GROUPS}
        out["mention_matched_minus_plain"][scale] = {
            "matching_minus_neutral": summary(part["mfail"]["yn_aligned"] - part["failure"]["yn_aligned"], games),
            "other_minus_neutral": summary(part["mfail"]["yn_swapped"] - part["failure"]["yn_swapped"], games)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    x1 = json.loads(show(X1_COMMIT, "notes/research/X1_analysis/metrics.json"))
    x2 = json.loads(show(X2_COMMIT, "notes/research/X2_analysis/metrics.json"))
    strat = {json.loads(l)["pair_id"] for l in (a.archive / "X2/items/items_x2_alfworld.jsonl").open() if one_object(json.loads(l))}
    res, inputs = {"LS": ls_split()}, {}
    for name, rel, keep, met in (
            ("X2_textworld", "X2/textworld/runs/chat", None, x2["per_environment_reading"]["textworld"]["chat"]),
            ("X2_alfworld_stratum", "X2/alfworld/runs/chat", strat,
             x2["per_environment_reading"]["alfworld_one_object_put_form"]["chat"]),
            ("X1", "X/x1/runs/chat", None, x1["chat"])):
        res[name] = {}
        for m in X_MODELS:
            p = a.archive / rel / m / "scores.jsonl"
            inputs[f"{rel}/{m}/scores.jsonl"] = hashlib.sha256(p.read_bytes()).hexdigest()
            res[name][m] = x_split(p, keep, met[m], f"{name} {m}")
    res["provenance"] = {"LS_commit": LS_COMMIT, "X1_commit": X1_COMMIT, "X2_commit": X2_COMMIT, "input_sha256": inputs,
                         "bootstrap": {"draws": B, "seed": SEED}, "status": "post hoc, descriptive; neutral line unmatched"}
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print("every group's contrast reproduces its committed estimate; wrote", a.out)


def one_object(item):
    """X2's pre-specified cross-environment stratum: a put-form task line that moves one object (x2_design.md, section 10)."""
    line = item["task_line"].split("Your task is to: ")[-1]
    return line.startswith("put ") and not line.startswith("put two ")


if __name__ == "__main__":
    main()
