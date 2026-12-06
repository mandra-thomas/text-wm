"""Workstream A2 analysis (CPU; notes/research/A2_second_backbone_design.md, section 6). Runs Workstream A's frozen
analysis (scripts/research/A_analysis.py, unchanged) on the second backbone's runs and adds the A2 estimands:

  arm_minus_backbone  for each arm (S, P, R): the run d_z minus the untrained backbone's d_z, first token (primary)
                      and two-candidate score (secondary); seeds as the replication unit (t interval over the runs'
                      differences; the backbone is one deterministic model), with A's labels (SESOI 0.1) and a
                      secondary game-and-seed bootstrap that resamples games jointly for the runs and the backbone
  R-S, P-S            A's contrasts and labels, read from A's analysis unchanged (R - S is the second primary)
  manipulation        R's legitimate-use estimand below S's (A's legit contrast R - S): the randomization took
  reading             the joint reading of section 6.4, derived mechanically from the labels above
  cross_backbone      descriptive: A's per-arm d_z and backbone d_z beside A2's (from A's frozen metrics file)

    python scripts/research/A2_analysis.py --runs <A2>/runs --items <A2>/items --data <A2>/data \
        [--a-metrics <A>/analysis/A_metrics_frozen_19runs.json] --out A2_metrics.json
    python scripts/research/A2_analysis.py --planted       # planted-effect test (writes runs_mock/A2_planted/)
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import A_analysis as AA  # noqa: E402

ARMS = ("S", "P", "R")


def t_interval(xs: list[float]) -> dict:
    if len(xs) < 2:
        return {"est": st.fmean(xs) if xs else None, "n": len(xs), "ci": None}
    m, se = st.fmean(xs), st.stdev(xs) / math.sqrt(len(xs))
    t = AA.tcrit(len(xs) - 1)
    return {"est": m, "se": se, "df": len(xs) - 1, "ci": [m - t * se, m + t * se], "n": len(xs)}


def item_deltas(runs_dir: Path, items: dict, keys: list[str]) -> dict[str, dict[str, float]]:
    out = {}
    for k in keys:
        d = runs_dir / k
        recs = AA.load_jsonl(d / "eval" / "items.jsonl")
        out[k] = AA.run_metrics(recs, items, None)["item_delta_first"]
    return out


def joint_reading(amb: dict, rs: dict | None, manip: dict | None) -> str:
    """Section 6.4, in order; labels are A's ("greater ...; material", "smaller ...", "no difference ...",
    "not determined")."""
    up = {a: amb[a]["first"]["label"].startswith("greater") and "material" in amb[a]["first"]["label"]
          for a in ARMS if a in amb}
    if len(up) < 3:
        return "incomplete: an arm has no competent run"
    if manip is None or not manip.get("label", "").startswith("smaller"):
        flag = " (manipulation check not met: R's legitimate use is not below S's)"
    else:
        flag = ""
    r_smaller = bool(rs) and rs["label"].startswith("smaller")
    if all(up.values()) and not r_smaller:
        return "replicates A: every arm, the randomized-goal arm included, is materially above the backbone" + flag
    if up["S"] and up["P"] and not up["R"] and r_smaller:
        return "goal-informative data matter in this backbone: S and P above the backbone, R below S" + flag
    if not any(up.values()):
        return "no amplification shown in this backbone: no arm is materially above the backbone" + flag
    return "mixed: " + ", ".join(f"{a} {'above' if v else 'not shown above'}" for a, v in up.items()) + flag


def analyse(runs_dir: Path, items_dir: Path, data_dir: Path | None, a_metrics: Path | None,
            n_boot: int = 2000) -> dict:
    res = AA.analyse(runs_dir, items_dir, data_dir, n_boot=n_boot)
    out: dict = {"workstream": "A2", "synthetic": False, "A_analysis": res}
    if "base" not in res["per_run"]:
        out["error"] = "the untrained backbone (runs/base) has no evaluation"
        return out
    base = res["per_run"]["base"]
    items = {}
    for name in ("fail", "succ", "legit"):
        for t in AA.load_jsonl(items_dir / f"items_{name}.jsonl"):
            items[t["id"]] = t
    arms = {a: res["arms"].get(a, []) for a in ARMS}
    deltas = item_deltas(runs_dir, items, [r for rs in arms.values() for r in rs] + ["base"])
    amb = {}
    for a in ARMS:
        if not arms[a]:
            continue
        amb[a] = {}
        for readout in ("first", "two"):
            xs = [res["per_run"][r][readout]["dz"] - base[readout]["dz"] for r in arms[a]]
            w = t_interval(xs)
            w["label"] = AA.label(w["ci"])
            w["backbone_dz"] = base[readout]["dz"]
            w["run_dz"] = [res["per_run"][r][readout]["dz"] for r in arms[a]]
            amb[a][readout] = w
        amb[a]["first"]["game_seed_bootstrap_ci"] = AA.game_bootstrap(
            deltas, {**arms, "base": ["base"]}, items, a, "base", n_boot=n_boot)
    out["backbone"] = {"first": base["first"], "two": base["two"], "competence": res["competence"].get("base")}
    out["arm_minus_backbone"] = amb
    out["R_minus_S"] = res["contrasts"].get("R-S")
    out["P_minus_S"] = res["contrasts"].get("P-S")
    out["manipulation_check"] = res["legit_contrasts"].get("R-S")
    out["reading"] = joint_reading(amb, out["R_minus_S"], out["manipulation_check"])
    bc = (res["competence"].get("base") or {}).get("pass")
    out["backbone_competent"] = bc
    if not bc:  # section 6.1: the reference is then a weak one; the reading says so
        out["reading"] += " [flag: the untrained backbone fails the competence rule; arm-minus-backbone is read " \
                          "beside the two-candidate readout]"
    if a_metrics and a_metrics.exists():
        am = json.loads(a_metrics.read_text())
        out["cross_backbone"] = {
            "A_llama": {"backbone_dz_first": am["per_run"]["base"]["first"]["dz"],
                        "arm_dz_first": {a: am["dz_by_arm"].get(a) for a in ARMS}},
            "A2": {"backbone_dz_first": base["first"]["dz"], "arm_dz_first": {a: res["dz_by_arm"].get(a) for a in ARMS}},
            "label": "descriptive (different backbones, tokenizers and learning rates; no test)"}
    return out


def planted() -> int:
    """Two planted scenarios with A's synthetic generator, three seeds per arm: (1) every arm 0.9 above a backbone of
    0.0 -> 'replicates A'; (2) S and P at 0.9, R at the backbone's 0.0 -> R - S 'smaller' and reading 'goal-informative
    data matter'. The generator gives R a legitimate-use effect of zero, so the manipulation check is met."""
    base_dir = Path(__file__).resolve().parents[2] / "runs_mock" / "A2_planted"
    ok = True
    for name, effects, expect in (
        ("replicate", {"S": 0.9, "P": 0.9, "R": 0.9, "base": 0.0}, "replicates A"),
        ("goal_needed", {"S": 0.9, "P": 0.9, "R": 0.0, "base": 0.0}, "goal-informative data matter"),
    ):
        root = AA._planted_runs(base_dir / name, effects, seeds=3)
        b = root / "runs" / "base"
        if b.exists():
            import shutil

            shutil.rmtree(b)
        (root / "runs" / "base_s1").rename(b)
        for s in (2, 3):
            import shutil

            shutil.rmtree(root / "runs" / f"base_s{s}")
        r = analyse(root / "runs", root / "items", None, None, n_boot=300)
        r["synthetic"] = True
        (root / "A2_metrics_planted.json").write_text(json.dumps(r, indent=1, default=str))
        good = r["reading"].startswith(expect)
        amb = {a: round(v["first"]["est"], 3) for a, v in r["arm_minus_backbone"].items()}
        print(f"[planted {name}] arm minus backbone {amb}; R-S {r['R_minus_S']['label']}; reading '{r['reading']}' "
              f"-> {'OK' if good else 'FAIL'}")
        ok &= good
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs")
    ap.add_argument("--items")
    ap.add_argument("--data")
    ap.add_argument("--a-metrics")
    ap.add_argument("--out", default="A2_metrics.json")
    ap.add_argument("--planted", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    if a.planted:
        return planted()
    r = analyse(Path(a.runs), Path(a.items), Path(a.data) if a.data else None,
                Path(a.a_metrics) if a.a_metrics else None, n_boot=a.n_boot)
    Path(a.out).write_text(json.dumps(r, indent=1, default=str))
    print(json.dumps({"reading": r.get("reading"), "arm_minus_backbone": {
        k: {x: v[x]["label"] for x in ("first", "two")} for k, v in r.get("arm_minus_backbone", {}).items()},
        "R_minus_S": (r.get("R_minus_S") or {}).get("label")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
