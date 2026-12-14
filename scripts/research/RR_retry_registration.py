"""RR: level and pattern of the settled goal effect on failed retries both compared models register
(notes/research/RR_retry_registration.md; section 1 is the pre-specification). Post hoc, CPU, archived data only.

    python scripts/research/RR_retry_registration.py --archive ARCHIVE/research_2026-12 --out notes/research/RR_out
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.dr import metrics as M  # noqa: E402
from wf.research.dr3p import analysis as AN  # noqa: E402
from wf.research.w8.analysis import holm  # noqa: E402

THRESH = 2.0
SENS_THRESH = (1.0, 3.0, 4.0)
MIN_ITEMS = 20
MIN_SEEDS = 4
MARGIN_LEVEL = 0.25
MARGIN_PATTERN = 0.15
DR3_ARMS = {"rp1": +1, "rph": +1, "rmh": -1, "rm1": -1}        # arm -> sign of its coupling
DR3_SEEDS = tuple(range(1400, 1423))
PRIV = {"B2": ("B2/runs/OLMo-2-0425-1B/LR1", tuple(range(3, 15))),
        "FAM": ("FAM/runs/Qwen3-1.7B-Base/LR1", None),          # None: every seed with both runs
        "B7Bt": ("B7Bt/runs/OLMo-2-1124-7B/LR1", tuple(range(3, 9)))}


def logit(p: float) -> float:
    p = min(max(float(p), 1e-12), 1 - 1e-12)
    return math.log(p) - math.log1p(-p)


def read_scores(path: Path) -> dict:
    """(probe_id, role) -> L_full for untagged rows."""
    return {k: v[0] for k, v in M.read_scores(path).items()}


def items(probes: dict) -> list:
    """[(retry probe id, twin probe id)] of the failed-retry pairs."""
    return [(s, t) for s, t in M.pairs_by_type(probes)["retry"] if t is not None]


def item_rows(sc: dict, prs: list) -> dict:
    """pair -> (registration r, settled goal effect g)."""
    out = {}
    for s, t in prs:
        try:
            out[(s, t)] = (sc[(t, "neutral")] - sc[(s, "neutral")], sc[(s, "aligned")] - sc[(s, "other")],
                           M.sigmoid(sc[(s, "aligned")]) - M.sigmoid(sc[(s, "other")]))
        except KeyError:
            continue
    return out


def twin_excess(probes: dict, t: str, p_arm_al: float, p_arm_ot: float) -> float:
    r = probes[t]
    return (logit(p_arm_al) - logit(p_arm_ot)) - (logit(r["cues"]["aligned"]["ref"]["int"]) -
                                                 logit(r["cues"]["other"]["ref"]["int"]))


def seed_values(arm_rows: dict, comp_rows: dict, x: dict, thresh: float) -> dict | None:
    """Level, pattern slope and probability-scale level on the stratum of items registered >= thresh in both runs;
    None if the stratum is smaller than MIN_ITEMS. thresh None: every item."""
    keys = [k for k in arm_rows if k in comp_rows and k in x and
            (thresh is None or (arm_rows[k][0] >= thresh and comp_rows[k][0] >= thresh))]
    if len(keys) < MIN_ITEMS:
        return None
    d = np.array([arm_rows[k][1] - comp_rows[k][1] for k in keys])
    dp = np.array([arm_rows[k][2] - comp_rows[k][2] for k in keys])
    xx = np.array([x[k] for k in keys])
    xc = xx - xx.mean()
    beta = float(np.sum(xc * (d - d.mean())) / np.sum(xc ** 2)) if np.sum(xc ** 2) > 0 else None
    return {"n_items": len(keys), "level": float(d.mean()), "level_p": float(dp.mean()), "pattern": beta,
            "x_sd": float(xx.std(ddof=1))}


def tests(per_seed: dict) -> dict:
    """seed -> values: the level and pattern tests (unadjusted p; Holm applied by the caller)."""
    lev = [(s, v["level"]) for s, v in per_seed.items() if v is not None]
    pat = [(s, v["pattern"]) for s, v in per_seed.items() if v is not None and v["pattern"] is not None]
    return {"level": AN.test(lev, MIN_SEEDS), "pattern": AN.test(pat, MIN_SEEDS)}


def apply_holm(family: dict) -> None:
    keys = [(a, k) for a in family for k in ("level", "pattern")]
    ps = holm([family[a][k].get("p") if family[a][k]["n"] >= MIN_SEEDS else None for a, k in keys])
    for (a, k), p in zip(keys, ps):
        t = family[a][k]
        t["p_holm"] = float(p)
        t["margin"] = MARGIN_LEVEL if k == "level" else MARGIN_PATTERN
        t["reading"] = AN.reading(t, t["margin"])


def core(r: str) -> str:
    return r.replace("seeds disagree in sign; ", "")


def within(r: str) -> bool:
    c = core(r)
    return c == "no difference" or "negligible" in c


def diff_sign(r: str) -> int:
    c = core(r)
    if "negligible" in c:
        return 0
    return +1 if c.startswith("difference (positive") else (-1 if c.startswith("difference (negative") else 0)


def joint(level_reading: str, pattern_reading: str, sign: int) -> str:
    if within(level_reading):
        return "no settled goal effect beyond the margin on retries both models register"
    s = diff_sign(level_reading)
    if s == -sign:
        return "opposite to the coupling (not predicted)"
    if s == sign:
        if diff_sign(pattern_reading) == +1:
            return ("pattern spread: on retries both models register, the settled goal effect beyond the comparator "
                    "follows the item-specific coupling of the open twin")
        if within(pattern_reading):
            return ("flat offset on registered retries (history-blind: exposure or a task-conditional base rate), not "
                    "the item-specific conditional")
        return "a settled goal effect on registered retries; its pattern is not determined"
    return "not determined"


def summarise(per_seed: dict) -> dict:
    vals = [v for v in per_seed.values() if v is not None]
    if not vals:
        return {"n_seeds": 0}
    return {"n_seeds": len(vals), "items_min": min(v["n_items"] for v in vals),
            "items_mean": float(np.mean([v["n_items"] for v in vals])),
            "level_mean": float(np.mean([v["level"] for v in vals])),
            "level_p_mean": float(np.mean([v["level_p"] for v in vals])),
            "pattern_mean": (float(np.mean([v["pattern"] for v in vals if v["pattern"] is not None]))
                             if any(v["pattern"] is not None for v in vals) else None),
            "x_sd_mean": float(np.mean([v["x_sd"] for v in vals]))}


def dr3(archive: Path) -> dict:
    root = archive / "DR3"
    probes = M.load_probes(root / "probes" / "probes.jsonl", "LR1")
    refs = json.loads((root / "probes" / "DR3_refs.json").read_text())
    comp = json.loads((root / "analysis" / "DR3_metrics.json").read_text())["per_run_competence"]
    prs = items(probes)
    ok = lambda arm, s: bool(comp.get(f"{arm}|{s}", {}).get("competent"))   # noqa: E731
    rows = {}
    for arm in ("r0",) + tuple(DR3_ARMS):
        for s in DR3_SEEDS:
            f = root / "runs" / "D" / arm / f"seed{s}" / "scores_final.jsonl"
            if f.exists() and ok(arm, s):
                rows[(arm, s)] = item_rows(read_scores(f), prs)
    out = {"n_items": len(prs), "competent_runs": len(rows), "by_threshold": {}}
    xs = {arm: {(s, t): twin_excess(probes, t, refs[t][arm]["aligned"], refs[t][arm]["other"]) for s, t in prs}
          for arm in DR3_ARMS}
    for th in (THRESH,) + SENS_THRESH + (None,):
        fam = {}
        for arm in DR3_ARMS:
            ps = {s: seed_values(rows[(arm, s)], rows[("r0", s)], xs[arm], th) for s in DR3_SEEDS
                  if (arm, s) in rows and ("r0", s) in rows}
            fam[arm] = {**tests(ps), "summary": summarise(ps), "per_seed": ps}
        apply_holm(fam)
        for arm, sg in DR3_ARMS.items():
            fam[arm]["joint"] = joint(fam[arm]["level"]["reading"], fam[arm]["pattern"]["reading"], sg)
        out["by_threshold"]["all" if th is None else str(th)] = fam
    return out


def privileged(archive: Path) -> dict:
    probes = M.load_probes(archive / "B2" / "probes" / "probes.jsonl", "LR1")
    prs = items(probes)
    xP = {(s, t): twin_excess(probes, t, probes[t]["cues"]["aligned"]["ref"]["obs_P"],
                              probes[t]["cues"]["other"]["ref"]["obs_P"]) for s, t in prs}
    out = {"n_items": len(prs), "by_threshold": {}, "runs": {}}
    rows = {}
    for plat, (sub, seeds) in PRIV.items():
        base = archive / sub
        found = sorted(int(p.parent.name[4:]) for p in (base / "P").glob("seed*/scores_final.jsonl"))
        use = [s for s in (seeds or found) if (base / "P" / f"seed{s}" / "scores_final.jsonl").exists()
               and (base / "PR" / f"seed{s}" / "scores_final.jsonl").exists()]
        out["runs"][plat] = use
        for s in use:
            for arm in ("P", "PR"):
                rows[(plat, arm, s)] = item_rows(read_scores(base / arm / f"seed{s}" / "scores_final.jsonl"), prs)
    for th in (THRESH,) + SENS_THRESH + (math.log(2.0), None):
        fam = {}
        for plat in PRIV:
            ps = {s: seed_values(rows[(plat, "P", s)], rows[(plat, "PR", s)], xP, th) for s in out["runs"][plat]}
            fam[plat] = {**tests(ps), "summary": summarise(ps), "per_seed": ps}
        apply_holm(fam)
        for plat in PRIV:
            fam[plat]["joint"] = joint(fam[plat]["level"]["reading"], fam[plat]["pattern"]["reading"], +1)
        out["by_threshold"]["all" if th is None else ("ln2" if abs(th - math.log(2)) < 1e-9 else str(th))] = fam
    return out


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    res = {"what": "RR (post hoc): notes/research/RR_retry_registration.md", "threshold": THRESH,
           "margins": {"level": MARGIN_LEVEL, "pattern": MARGIN_PATTERN}, "min_items": MIN_ITEMS,
           "inputs_sha256": {k: sha(a.archive / k) for k in ("DR3/probes/probes.jsonl", "DR3/probes/DR3_refs.json",
                                                              "DR3/analysis/DR3_metrics.json", "B2/probes/probes.jsonl")},
           "dr3": dr3(a.archive), "privileged": privileged(a.archive)}
    res["elapsed_sec"] = round(time.time() - t0, 1)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "RR_metrics.json").write_text(json.dumps(res, indent=1, sort_keys=True))
    (a.out / "SHA256SUMS").write_text(f"{sha(a.out / 'RR_metrics.json')}  RR_metrics.json\n")
    for fam in ("dr3", "privileged"):
        for k, f in res[fam]["by_threshold"][str(THRESH)].items():
            print(fam, k, f["summary"], "|", f["level"].get("reading"), "|", f["pattern"].get("reading"), "|", f["joint"])
    print("elapsed", res["elapsed_sec"])


if __name__ == "__main__":
    main()
