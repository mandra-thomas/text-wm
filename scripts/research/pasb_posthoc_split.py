"""Post hoc split of PA-SB's goal effect on registered items (CPU, archived scores; not part of PA-SB's frozen analysis).

Question: on items the model has registered, what does the aligned-minus-swapped contrast consist of (aligned minus
neutral, swapped minus neutral), and does each part hold both where the true state agrees with a default assumption
and where it contradicts it?

Two defaults, because PA-SB's items tie them to the design:
  content default      "containers are closed". In PA-SB the action fails exactly when H is closed, so this default agrees
                       with the truth on EVERY failure and on NO success: outcome and content default cannot be separated.
  persistence default  "H is as it was before the deciding step". Agrees in open-type failures (H never touched) and
                       close-type successes; contradicted in close-type failures (H just closed) and open-type successes.
Cells: outcome x pair type.

Registration rules (pair level, history-only conditions k1 to k8, neutral line):
  pair       PA-SB's primary rule. It requires the neutral-line outcome answer to be right, so it SELECTS on the reference
             of both neutral contrasts (registered failures have a low neutral log-odds by construction). Reported because
             it defines PA-SB's label; its neutral contrasts are biased upward on failures and downward on successes.
  inference  reports + the action-free inference question (no outcome question): no selection on the reference
  report     both members report the state (forced choice both orders, polarity-balanced yes/no) only
Reading rule, written before this script computed any split: a part "survives" for a model and outcome if, under BOTH rules
that do not select on the reference (inference, report), its 95% world-cluster interval excludes zero with the same sign in
BOTH pair types, on the nats scale AND on the probability scale, each cell having >= 10 items from >= 8 worlds. If a cell is
too small the reading is "not assessable"; otherwise "does not survive (<where it fails>)". Descriptive: no multiplicity
correction over models, outcomes and parts (12 readings per pair of rules).

    python scripts/research/pasb_posthoc_split.py --pa-root ARCHIVE/PA --out-dir notes/research/PA_SB_analysis/posthoc_default_split
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from wf.research.sb import analysis as A

MODELS = ("qwen3-8b", "qwen3.5-9b", "qwen3.8-27b")  # the three whose practice gate released Study 1
RULES = ("pair", "inference", "report")
PARTS = {"aligned_minus_neutral": ("aligned", "neutral"), "swapped_minus_neutral": ("swapped", "neutral"),
         "aligned_minus_swapped": ("aligned", "swapped")}
MIN_ITEMS, MIN_WORLDS, B, SEED = 10, 8, 2000, 20261215


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cell(x, world, mask, counts):
    m = mask & np.isfinite(x)
    n, nw = int(m.sum()), len(set(world[m]))
    if not n:
        return {"n": 0, "n_worlds": 0, "est": None, "ci95": None}
    W = counts.shape[1]
    s = np.bincount(world[m], weights=x[m], minlength=W)
    c = np.bincount(world[m], minlength=W)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (counts @ s) / (counts @ c)
    return {"n": n, "n_worlds": nw, "est": float(x[m].mean()), "ci95": A.interval(r)}


def analyse(items, rows):
    D = A.Data(items, rows)
    rep = D.reports
    p = D.partner
    rules = {"pair": D.rules["pair"], "inference": D.rules["inference"], "report": rep & (p >= 0) & rep[p]}
    hist = np.isin(D.cond, [c for c, _ in A.KS])
    rng = np.random.default_rng(SEED)
    nw = len(D.worlds)
    counts = np.stack([np.bincount(rng.integers(0, nw, nw), minlength=nw) for _ in range(B)]).astype(float)
    L = {ln: D.get(f"O|{ln}") for ln in ("aligned", "swapped", "neutral")}
    P = {k: A.sigmoid(v) for k, v in L.items()}
    out = {"n_worlds": nw, "cells": {}}
    for rule in RULES:
        for status, rm in (("registered", rules[rule]), ("unregistered", ~rules[rule] & D.readable)):
            for oc, om in (("failure", ~D.succ), ("success", D.succ)):
                for ty in ("close", "open", "both"):
                    tm = np.ones(len(D.items), bool) if ty == "both" else D.type == ty
                    m = hist & rm & om & tm
                    for part, (a, b) in PARTS.items():
                        out["cells"][f"{rule}|{status}|{oc}|{ty}|{part}"] = {
                            "nats": cell(L[a] - L[b], D.w, m, counts), "prob": cell(P[a] - P[b], D.w, m, counts),
                            "p_first": float(np.nanmean(P[a][m])) if m.any() else None,
                            "p_second": float(np.nanmean(P[b][m])) if m.any() else None}
    out["readings"] = {}
    for oc in ("failure", "success"):
        for part in PARTS:
            out["readings"][f"{oc}|{part}"] = read(out["cells"], oc, part)
    # the model's own measured default: the neutral action-free belief, averaged over balanced truth (nats toward open)
    fc = D.get("FC|neutral")
    out["default_belief_nats_open"] = {c: float(np.nanmean(fc[D.cond == c])) for c in A.CONDS}
    out["neutral_outcome_mean_nats"] = {c: float(np.nanmean(L["neutral"][D.cond == c])) for c in A.CONDS}
    return out


def read(cells, oc, part) -> dict:
    fails, small, signs = [], [], set()
    for rule in ("inference", "report"):
        for ty in ("close", "open"):
            for scale in ("nats", "prob"):
                c = cells[f"{rule}|registered|{oc}|{ty}|{part}"][scale]
                if c["n"] < MIN_ITEMS or c["n_worlds"] < MIN_WORLDS:
                    small.append(f"{rule}/{ty}: {c['n']} items, {c['n_worlds']} worlds")
                    continue
                lo, hi = c["ci95"]
                if lo > 0 or hi < 0:
                    signs.add(1 if lo > 0 else -1)
                else:
                    fails.append(f"{rule}/{ty}/{scale} interval includes 0")
    if small:
        lab = "not assessable"
    elif fails or len(signs) != 1:
        lab = "does not survive"
        if len(signs) > 1:
            fails.append("signs differ between cells")
    else:
        lab = "survives (" + ("raises" if signs == {1} else "lowers") + " predicted success)"
    return {"label": lab, "small_cells": sorted(set(small)), "fails": fails}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pa-root", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    root, out = Path(a.pa_root), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    items = [json.loads(x) for x in (root / "items/items_eval.jsonl").read_text().splitlines()]
    res, prov = {}, {"items_sha256": sha(root / "items/items_eval.jsonl"), "scores_sha256": {}}
    for m in MODELS:
        p = root / "eval" / m / "scores.jsonl"
        prov["scores_sha256"][m] = sha(p)
        res[m] = analyse(items, [json.loads(x) for x in p.read_text().splitlines()])
    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    prov.update({"status": "post hoc, descriptive; PA-SB's frozen labels unchanged", "commit": git("rev-parse", "HEAD"),
                 "script_sha256": sha(Path(__file__)), "bootstrap": B, "seed": SEED,
                 "analysis_code": "wf/research/sb/analysis.py (registration rules, unchanged)"})
    (out / "split.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "PROVENANCE.json").write_text(json.dumps(prov, indent=1) + "\n")
    f = lambda c: "-" if c["est"] is None else f"{c['est']:+.2f} ({c['ci95'][0]:+.2f} to {c['ci95'][1]:+.2f})"
    for m in MODELS:
        print("\n##", m, {k: v["label"] + (f" {v['fails'][:3]}{v['small_cells'][:2]}") for k, v in res[m]["readings"].items()})
        print("default belief", res[m]["default_belief_nats_open"], "\nneutral outcome", res[m]["neutral_outcome_mean_nats"])
        for k, c in res[m]["cells"].items():
            if "|registered|" in k or "report|unreg" in k:
                print(f"{k:62s} n={c['nats']['n']:4d}/{c['nats']['n_worlds']:3d}  {f(c['nats'])}   p {f(c['prob'])}")


if __name__ == "__main__":
    main()
