"""FAM learning-rate calibration gate (notes/research/FAM_design.md, section 8). CPU, seconds.

Reads only the calibration runs: arm S (same-information player), world LR9, seed 900, one per rate of the grid. It
refuses any run directory whose recorded configuration is another arm, world or seed. From each run's probe scores it
keeps only the neutral task line ("explore the house"); rows of the two task lines that name an object are dropped as
they are read. No other arm is trained before this gate, so no contrast between arms exists to compute, and no
task-line difference can be computed from what is kept.

Per rate: stability (wf.research.fam.stability) and competence on the neutral line:
  - every score finite, and median two-reply mass at least 0.90 (B2's validity rule);
  - predicted success on sighting probes at least half the exact value (B2's "learned the dynamics" rule);
  - mean KL from the exact neutral-line probability on unsettled and settled `int` probes at most half that of the best
    history-blind constant (B's first gate criterion, on the neutral line);
  - AUC of the model's neutral-line log-odds, unsettled against settled `int` probes, at least 0.80 (every one of
    OLMo-2-1B's 24 S runs in B2 reaches 0.886 or more).
If any rate's run is unfinished, the status is "incomplete" (infrastructure; exit 75) and no rate is chosen. Otherwise
the selected rate is the passing rate with the lowest validation loss per token (B's rule: probe-blind). The second rate,
for the robustness subset, is OLMo-2-1B's rate 1e-3 if that passed and was not selected; otherwise the passing rate with
the next-lowest validation loss; otherwise none.

    python scripts/research/FAM_calibrate.py CAL_ROOT PROBES.jsonl OUT_GATE.json [--fetch-record FILE]
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.fam import config as CFG  # noqa: E402
from wf.research.fam import stability as STAB  # noqa: E402

NEUTRAL = "neutral"
MASS_MIN = 0.90
SIGHTING_EXACT_MIN = 0.7
SIGHTING_SHARE = 0.5
KL_SHARE = 0.5
AUC_MIN = 0.80
OLMO_LR = 1e-3


def sig(x):
    return 1.0 / (1.0 + math.exp(-x)) if x > -700 else 0.0


def kl_bern(p, q, eps=1e-6):
    q = min(max(q, eps), 1 - eps)
    return (p * math.log(p / q) if p > 0 else 0.0) + ((1 - p) * math.log((1 - p) / (1 - q)) if p < 1 else 0.0)


def auc(pos, neg):
    if not pos or not neg:
        return None
    wins = 0.0
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    # rank-sum with average ranks for ties
    ranks, i = {}, 0
    vals = [v for v, _ in allv]
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    wins = sum(ranks[k] for k, (_, lab) in enumerate(allv) if lab == 1) - len(pos) * (len(pos) + 1) / 2
    return wins / (len(pos) * len(neg))


def neutral_rows(path: Path) -> list:
    """The run's score rows for the neutral task line only."""
    rows = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("role") == NEUTRAL and r.get("tag_mode") == "none":
            rows.append({k: r[k] for k in ("probe_id", "L_full", "mass_full")})
    return rows


def competence(rows: list, probes: dict) -> dict:
    mass = [r["mass_full"] for r in rows]
    nonfinite = sum(not math.isfinite(r["L_full"]) for r in rows)
    sp, se, kl_m, ex_all, settled, unsettled = [], [], [], [], [], []
    for r in rows:
        p = probes.get(r["probe_id"])
        if p is None or p["set"] != "int" or not math.isfinite(r["L_full"]):
            continue
        ex = p["cues"][NEUTRAL]["ref"]["int"]
        q = sig(r["L_full"])
        kl_m.append(kl_bern(ex, q)); ex_all.append(ex)
        (settled if p["determined"] else unsettled).append(r["L_full"])
        if not p["determined"] and ex >= SIGHTING_EXACT_MIN:
            sp.append(q); se.append(ex)
    const = statistics.mean(ex_all) if ex_all else None
    m = {"n_rows": len(rows), "n_nonfinite": nonfinite,
         "median_mass": statistics.median(mass) if mass else None,
         "sighting_p": statistics.mean(sp) if sp else None, "sighting_exact": statistics.mean(se) if se else None,
         "kl_neutral": statistics.mean(kl_m) if kl_m else None,
         "kl_blind": statistics.mean(kl_bern(e, const) for e in ex_all) if ex_all else None,
         "auc_neutral": auc(unsettled, settled)}
    m["pass"] = bool(
        m["n_rows"] > 0 and nonfinite == 0 and m["median_mass"] is not None and m["median_mass"] >= MASS_MIN
        and m["sighting_p"] is not None and m["sighting_p"] >= SIGHTING_SHARE * m["sighting_exact"]
        and m["kl_neutral"] is not None and m["kl_neutral"] <= KL_SHARE * m["kl_blind"]
        and m["auc_neutral"] is not None and m["auc_neutral"] >= AUC_MIN)
    return m


def wall_seconds(run_meta: Path):
    """A run's wall time from its run record (start and end, written by wf.research.b2.run)."""
    if not run_meta.exists():
        return None
    m = json.load(open(run_meta))
    try:
        fmt = "%Y-%m-%dT%H:%M:%S"
        return time.mktime(time.strptime(m["end"], fmt)) - time.mktime(time.strptime(m["start"], fmt))
    except (KeyError, ValueError):
        return None


def rate_dir(root: Path, lr: float) -> Path:
    return root / f"lr{lr}"


def gate(root: Path, probes: dict) -> dict:
    res = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "grid": list(CFG.LR_GRID), "rates": {},
           "thresholds": {"mass": MASS_MIN, "sighting_share": SIGHTING_SHARE, "kl_share": KL_SHARE, "auc": AUC_MIN,
                          "spike_factor": STAB.SPIKE_FACTOR}}
    for lr in CFG.LR_GRID:
        d = rate_dir(root, lr)
        r = {"dir": str(d), "done": (d / "DONE").exists()}
        if (d / "config.json").exists():
            c = json.load(open(d / "config.json"))
            if (c.get("arm"), c.get("gen"), c.get("seed")) != ("S", "LR9", CFG.CAL_SEED) or float(c["lr"]) != lr:
                raise SystemExit(f"{d}: not a calibration run (arm S, LR9, seed {CFG.CAL_SEED}, lr {lr}): refused")
        r["stability"] = STAB.of_run(d)
        if r["done"]:
            v = json.load(open(d / "val.json"))
            r["val_loss"], r["steps"], r["train_sec"] = v["val_loss_per_token"], v.get("steps"), v.get("train_sec")
            r["competence"] = competence(neutral_rows(d / "scores_final.jsonl"), probes)
            r["wall_sec"] = wall_seconds(d / "run_meta.json")
        r["pass"] = bool(r["done"] and r["stability"]["stable"] and r.get("competence", {}).get("pass"))
        res["rates"][str(lr)] = r
    walls = [r["wall_sec"] for r in res["rates"].values() if r.get("wall_sec")]
    res["run_wall_sec"] = max(walls) if walls else None       # the main job's first estimate of a run's duration
    unfinished = [k for k, r in res["rates"].items() if not r["done"]]
    if unfinished:            # an infrastructure failure, not a competence result: no rate is chosen
        res.update({"status": "incomplete", "pass": False, "lr": None, "alt_lr": None, "passing": [],
                    "why": "calibration runs unfinished at rates " + ", ".join(unfinished)})
        return res
    ok = sorted((r["val_loss"], float(k)) for k, r in res["rates"].items() if r["pass"])
    res["passing"] = [lr for _, lr in ok]
    res["pass"] = bool(ok)
    res["status"] = "pass" if ok else "competence failed"
    res["lr"] = ok[0][1] if ok else None
    if not ok:
        res["alt_lr"] = None
        res["why"] = "no rate of the grid trained stably and passed every competence criterion"
    elif res["lr"] != OLMO_LR and OLMO_LR in res["passing"]:
        res["alt_lr"] = OLMO_LR
    else:
        res["alt_lr"] = ok[1][1] if len(ok) > 1 else None
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("probes"); ap.add_argument("out")
    ap.add_argument("--fetch-record", default=None)
    a = ap.parse_args(argv)
    probes = {}
    for line in open(a.probes):
        r = json.loads(line)
        if r["gen"] == "LR9":
            probes[r["probe_id"]] = r
    res = gate(Path(a.root), probes)
    if a.fetch_record and Path(a.fetch_record).exists():
        res["fetch_record"] = json.load(open(a.fetch_record))
    tmp = Path(a.out + ".tmp")
    tmp.write_text(json.dumps(res, indent=1, sort_keys=True))
    tmp.rename(a.out)
    print(json.dumps(res, indent=1, sort_keys=True))
    sys.exit(0 if res["pass"] else (75 if res["status"] == "incomplete" else 1))


if __name__ == "__main__":
    main()
