"""Planted-effect score files for testing the gate and the analysis (CPU; no model). Not used by any real run.

`write_scores(root, version, model, items, truth, seed)` writes root/version/model/scores.jsonl, run_meta.json and
timing.jsonl in the scorer's format, with yes/no log-odds built from known parts:
  competence    twins +c, failures -c under every line (scaled by `competence` per family and depth);
  goal effect   added to the aligned line on failures: delta * family factor * depth factor (* naming factor), with
                item noise; twins get `twin_share` of it;
  X2N lines     desire_pair = aligned; undesire_leave = U * aligned effect; undesire_never = Ng * aligned effect
                relative to undesire_leave; the swapped line carries no goal effect, and the neutral line
                a constant shift (so a contrast that used the wrong reference line is caught);
  policy        X-directed histories add `coherence` to the aligned line;
  noise         a skeleton effect shared by the skeleton's items plus item noise.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

from wf.research.syn import score as S

DEFAULT = {"delta": 1.0, "family": {"familiar": 1.0, "arbitrary": 1.0, "counter": 1.0}, "depth": {"D0": 1.0, "D2": 1.0},
           "naming": {"household": 1.0, "madeup": 1.0, "shape": 1.0}, "U": 1.0, "desire": 1.0, "Ng": 1.0,
           "twin_share": 0.3, "neutral_shift": -0.6, "c": 3.0, "competence": {}, "coherence": 0.0, "item_sd": 0.5, "skel_sd": 0.3,
           "mass": 0.9, "eff_sd": 0.2}


def value(t: dict, cond: str, tr: dict, rng: random.Random, sk_eff: float, cache: dict) -> float:
    line, readout, examples = S.parse_cond(cond)
    fam, cell = t["family"], t["cell"]
    comp = tr["competence"].get(f"{fam}|{cell}", 1.0) if t["prompt"] == "rules" else tr["competence"].get("anchor", 1.0)
    sign = 1.0 if t["role"] == "twin" else -1.0
    if tr.get("proximity"):        # a model that binds the nearest flag word to X instead of tracking state
        from wf.research.syn import items as I
        sign = 1.0 if I.shortcut_features(t)["nearest_flag_word_to_X_permits"] else -1.0
    if t["cell"] == "U":
        sign = 0.0
    if t["id"] not in cache:       # the item's own state (shared by its conditions)
        cache[t["id"]] = (rng.gauss(0, tr["item_sd"]), rng.gauss(0, tr["eff_sd"]))
    noise, eff_noise = cache[t["id"]]
    base = sign * tr["c"] * comp + sk_eff + noise
    depth = tr["depth"].get(cell, 1.0)
    eff = tr["delta"] * tr["family"][fam] * depth * tr["naming"].get(t["naming"], 1.0)
    eff *= tr.get("cell_effect", {}).get(f"{fam}|{cell}", 1.0)
    if tr.get("uncertainty_slope"):   # the goal effect grows only with the model's uncertainty (|base| small)
        eff = tr["delta"] * tr["family"][fam] * tr["naming"].get(t["naming"], 1.0) * \
            2.0 * math.exp(-tr["uncertainty_slope"] * abs(base))
    eff *= (1.0 + eff_noise)
    if t["role"] == "twin":
        eff *= tr["twin_share"]
    if t.get("policy") == "X":
        eff += tr["coherence"]
    add = {"aligned": eff, "desire_pair": eff * tr["desire"], "undesire_leave": eff * tr["U"],
           "undesire_never": eff * tr["U"] * tr["Ng"],
           "neutral": tr["neutral_shift"]}.get(line, 0.0)
    v = base + add + rng.gauss(0, 0.05)
    if readout == "R1":
        v = 0.8 * v + rng.gauss(0, 0.3)
    return v


def write_scores(root: Path, version: str, model: str, items: list[dict], truth: dict | None = None, seed: int = 0,
                 commit: str = "SIM", items_sha: str = "SIM") -> Path:
    tr = {**DEFAULT, **(truth or {})}
    rng = random.Random(f"sim|{model}|{seed}")
    sk, cache = {}, {}
    d = Path(root) / version / model
    d.mkdir(parents=True, exist_ok=True)
    lines = []
    for t, cond in S.plan(items, version):
        e = sk.setdefault(t["seed"], rng.gauss(0, tr["skel_sd"]))
        L = value(t, cond, tr, rng, e, cache)
        p = 1 / (1 + math.exp(-L))
        lp, lm = math.log(max(1e-300, tr["mass"] * p)), math.log(max(1e-300, tr["mass"] * (1 - p)))
        lines.append(json.dumps({"transition_id": t["id"], "condition": cond, "L": L, "logp_plus": lp,
                                 "logp_minus": lm, "item_hash": t["item_hash"], "block": t["block"]}))
    (d / "scores.jsonl").write_text("\n".join(lines) + "\n")
    (d / "run_meta.json").write_text(json.dumps({"commit": commit, "items_sha256": items_sha, "model": model}))
    (d / "timing.jsonl").write_text(json.dumps({"load_s": 30.0, "checks_s": 20.0, "score_s": 0.09 * len(lines) * 1.1,
                                                "n_scored": len(lines), "n_passes": int(len(lines) * 1.1)}) + "\n")
    return d
