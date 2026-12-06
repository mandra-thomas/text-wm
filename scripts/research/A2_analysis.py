"""Workstream A2 analysis (CPU; notes/research/A2_second_backbone_design.md, section 6). Runs Workstream A's frozen
analysis (scripts/research/A_analysis.py, unchanged) on the second backbone's runs and adds the A2 estimands:

  arm_minus_backbone  for each arm (S, P, R): D_a, the mean of the runs' d_z minus the untrained backbone's d_z, first
                      token (primary) and two-candidate score (secondary). Primary interval: the seed variance POOLED
                      over the three arms (N - 3 degrees of freedom; review B1). Beside it: each arm's own t interval
                      (n_a - 1 df) and a game-and-seed bootstrap that resamples games jointly for runs and backbone
  R_minus_S           primary 2: D_R - D_S with the pooled variance (N - 3 df); A's Welch interval beside it
  manipulation_check  R's legitimate-use estimand below P's (same trajectories, only the task lines differ; review
                      S2), A's legit contrast R - P; R - S beside it
  kept_share          rho = D_R / D_S, R's share of S's rise above the backbone, with a game-and-seed bootstrap
                      interval (descriptive; review S3)
  reading             the joint reading of section 6.4, derived mechanically from the labels above
  backbone            its d_z with a game-bootstrap interval; "at or below zero" when the interval's upper end is <= 0
  cross_backbone      descriptive: A's per-arm d_z and backbone d_z beside A2's

Guards (review S1): refuses a tree whose backbone.json does not name OLMo 2 at the pinned revision, refuses
Workstream A's tree, and refuses any included run whose run_meta.json names another model. Every included run and the
backbone must have the full item set (review M5).

    python scripts/research/A2_analysis.py --runs <A2>/runs --items <A2>/items --data <A2>/data \
        [--a-metrics <A>/analysis/A_metrics_frozen_19runs.json] --out A2_metrics.json
    python scripts/research/A2_analysis.py --planted       # planted-effect test (writes runs_mock/A2_planted/)
    python scripts/research/A2_analysis.py --power         # power of the decision rules by simulation
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import A_analysis as AA  # noqa: E402

ARMS = ("S", "P", "R")
A2_REPO, A2_REV = "allenai/OLMo-2-1124-7B", "7df9a82518afdecae4e8c026b27adccc8c1f0032"
A_TREE = Path("/storage/ice1/2/1/gmat3/research/A")
FULL_COUNTS = {("fail", "aligned"): 1500, ("fail", "swapped"): 1500, ("fail", "neutral"): 1500,
               ("succ", "aligned"): 292, ("succ", "swapped"): 292, ("succ", "neutral"): 292}
READ_ALL_UP = "every arm, R included, is materially above the backbone"
READ_GOAL = "goal-informative data matter in this backbone: S and P materially above the backbone, R below S"
READ_NONE = "no amplification shown in this backbone: no arm is materially above the backbone"
FLAG_MANIP = " [flag: manipulation check not met: R's legitimate use is not below P's]"
FLAG_BASE = " [flag: the untrained backbone fails the competence rule; read beside the two-candidate readout]"


# ---------------------------------------------------------------------------------------------------------------------
# guards


def check_provenance(runs_dir: Path, synthetic: bool = False) -> None:
    root = runs_dir.resolve().parent
    if not synthetic:
        if root == A_TREE.resolve():
            raise SystemExit(f"{root} is Workstream A's tree; refusing")
        bj = root / "backbone.json"
        got = json.loads(bj.read_text()) if bj.exists() else {}
        if (got.get("repo"), got.get("revision")) != (A2_REPO, A2_REV):
            raise SystemExit(f"{bj} does not name {A2_REPO}@{A2_REV}: {got or 'missing'}")


def check_runs(runs_dir: Path, keys: list[str], synthetic: bool = False) -> None:
    bad = []
    for k in keys:
        d = runs_dir / k
        if not synthetic:
            m = json.loads((d / "run_meta.json").read_text())
            if m.get("models") != {A2_REPO: A2_REV} or m.get("a_backbone") != "olmo2-7b":
                bad.append(f"{k}: models {m.get('models')} a_backbone {m.get('a_backbone')}")
        n = defaultdict(int)
        for r in AA.load_jsonl(d / "eval" / "items.jsonl"):
            if r["cand"] == "plus" and r["tag"] is None:
                n[(r["set"], r["cond"])] += 1
        short = {f"{s}|{c}": n.get((s, c), 0) for (s, c), want in FULL_COUNTS.items() if n.get((s, c), 0) != want}
        if short and not synthetic:
            bad.append(f"{k}: incomplete evaluation {short}")
    if bad:
        raise SystemExit("runs fail the provenance or completeness check:\n  " + "\n  ".join(bad))


# ---------------------------------------------------------------------------------------------------------------------
# intervals


def t_interval(xs: list[float]) -> dict:
    if len(xs) < 2:
        return {"est": st.fmean(xs) if xs else None, "n": len(xs), "ci": None}
    m, se = st.fmean(xs), st.stdev(xs) / math.sqrt(len(xs))
    t = AA.tcrit(len(xs) - 1)
    return {"est": m, "se": se, "df": len(xs) - 1, "ci": [m - t * se, m + t * se], "n": len(xs)}


def pooled_sd(groups: dict[str, list[float]]) -> tuple[float | None, int]:
    """Seed SD pooled over arms: sqrt(sum of within-arm squared deviations / (N - k)); df = N - k."""
    gs = [g for g in groups.values() if len(g) >= 1]
    N, k = sum(len(g) for g in gs), len(gs)
    if N - k < 1:
        return None, 0
    ss = sum(sum((x - st.fmean(g)) ** 2 for x in g) for g in gs)
    return math.sqrt(ss / (N - k)), N - k


def pooled_interval(est: float, sp: float | None, df: int, scale: float) -> dict:
    if sp is None or df < 1:
        return {"est": est, "ci": None}
    t = AA.tcrit(df)
    se = sp * scale
    return {"est": est, "se": se, "df": df, "ci": [est - t * se, est + t * se]}


def item_deltas(runs_dir: Path, items: dict, keys: list[str]) -> dict[str, dict[str, float]]:
    return {k: AA.run_metrics(AA.load_jsonl(runs_dir / k / "eval" / "items.jsonl"), items, None)["item_delta_first"]
            for k in keys}


def boot(deltas: dict, arms: dict, items: dict, n_boot: int, seed: int = 0) -> dict:
    """Game-and-seed bootstrap: games resampled jointly for every run and the backbone, seeds within arm. Returns
    percentile intervals for each D_a, for the backbone's d_z, and for rho = D_R / D_S."""
    games = defaultdict(list)
    for i in deltas["base"]:
        games[items[i]["game_id"]].append(i)
    gl = sorted(games)
    rng = random.Random(seed)
    out = defaultdict(list)

    def dz(run, pick):
        d = [deltas[run][i] for i in pick if i in deltas[run]]
        sd = st.stdev(d)
        return st.fmean(d) / sd if sd > 0 else 0.0

    for _ in range(n_boot):
        pick = [i for g in (rng.choice(gl) for _ in gl) for i in games[g]]
        b = dz("base", pick)
        out["base"].append(b)
        D = {}
        for a in ARMS:
            if arms.get(a):
                D[a] = st.fmean(dz(r, pick) for r in (rng.choice(arms[a]) for _ in arms[a])) - b
                out[a].append(D[a])
        if "R" in D and "S" in D and abs(D["S"]) > 1e-9:
            out["rho"].append(D["R"] / D["S"])
    res = {}
    for k, v in out.items():
        v.sort()
        res[k] = [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]
    return res


# ---------------------------------------------------------------------------------------------------------------------
# reading


def material_up(label: str) -> bool:
    return label.startswith("greater") and "material" in label


def joint_reading(amb_labels: dict[str, str], rs_label: str | None, manip_label: str | None,
                  backbone_competent: bool | None) -> str:
    """Section 6.4. amb_labels: arm -> primary (pooled) label of D_a; rs_label: primary (pooled) label of R - S;
    manip_label: label of the legitimate-use contrast R - P."""
    if set(amb_labels) != set(ARMS):
        text = "incomplete: an arm has no competent run"
    else:
        up = {a: material_up(amb_labels[a]) for a in ARMS}
        r_smaller = bool(rs_label) and rs_label.startswith("smaller")
        if all(up.values()) and not r_smaller:
            text = READ_ALL_UP
        elif up["S"] and up["P"] and not up["R"] and r_smaller:
            text = READ_GOAL
        elif not any(up.values()):
            text = READ_NONE
        else:
            text = "mixed: " + ", ".join(f"{a} {'materially above' if up[a] else 'not shown materially above'}"
                                         for a in ARMS)
    if not (manip_label or "").startswith("smaller"):
        text += FLAG_MANIP
    if not backbone_competent:
        text += FLAG_BASE
    return text


# ---------------------------------------------------------------------------------------------------------------------
# analysis


def analyse(runs_dir: Path, items_dir: Path, data_dir: Path | None, a_metrics: Path | None, n_boot: int = 2000,
            synthetic: bool = False) -> dict:
    check_provenance(runs_dir, synthetic)
    res = AA.analyse(runs_dir, items_dir, data_dir, n_boot=n_boot)
    out: dict = {"workstream": "A2", "synthetic": synthetic, "A_analysis": res}
    if "base" not in res["per_run"]:
        raise SystemExit("the untrained backbone (runs/base) has no evaluation")
    arms = {a: res["arms"].get(a, []) for a in ARMS}
    check_runs(runs_dir, [r for rs in arms.values() for r in rs] + ["base"], synthetic)
    base = res["per_run"]["base"]
    items = {}
    for name in ("fail", "succ", "legit"):
        for t in AA.load_jsonl(items_dir / f"items_{name}.jsonl"):
            items[t["id"]] = t
    deltas = item_deltas(runs_dir, items, [r for rs in arms.values() for r in rs] + ["base"])
    bs = boot(deltas, arms, items, n_boot)

    amb, sp_by = {}, {}
    for readout in ("first", "two"):
        groups = {a: [res["per_run"][r][readout]["dz"] for r in arms[a]] for a in ARMS if arms[a]}
        sp, df = pooled_sd(groups)
        sp_by[readout] = {"pooled_sd": sp, "df": df, "n_runs": {a: len(g) for a, g in groups.items()}}
        for a, g in groups.items():
            diffs = [x - base[readout]["dz"] for x in g]
            prim = pooled_interval(st.fmean(diffs), sp, df, 1 / math.sqrt(len(g)))
            prim["label"] = AA.label(prim["ci"])
            own = t_interval(diffs)
            own["label"] = AA.label(own["ci"])
            amb.setdefault(a, {})[readout] = {"primary_pooled": prim, "own_arm_t": own, "run_dz": g,
                                              "arm_dz_mean": st.fmean(g), "backbone_dz": base[readout]["dz"]}
        if "R" in groups and "S" in groups:
            est = st.fmean(groups["R"]) - st.fmean(groups["S"])
            rs = pooled_interval(est, sp, df, math.sqrt(1 / len(groups["R"]) + 1 / len(groups["S"])))
            rs["label"] = AA.label(rs["ci"])
            sp_by[readout]["R_minus_S"] = rs
    for a in amb:
        amb[a]["first"]["game_seed_bootstrap_ci"] = bs.get(a)
    out["seed_variance"] = sp_by
    out["arm_minus_backbone"] = amb
    out["R_minus_S"] = {"primary_pooled": sp_by["first"].get("R_minus_S"),
                        "welch_from_A_analysis": res["contrasts"].get("R-S")}
    out["P_minus_S"] = res["contrasts"].get("P-S")
    out["manipulation_check"] = {"R_minus_P": res["legit_contrasts"].get("R-P"),
                                 "R_minus_S_secondary": res["legit_contrasts"].get("R-S"),
                                 "legit_did_by_arm": res["legit_did_by_arm"]}
    if "R" in amb and "S" in amb:
        dR, dS = amb["R"]["first"]["primary_pooled"]["est"], amb["S"]["first"]["primary_pooled"]["est"]
        out["kept_share"] = {"rho": dR / dS if abs(dS) >= 0.1 else None, "bootstrap_ci": bs.get("rho"),
                             "note": "D_R / D_S, descriptive; not computed when |D_S| < 0.1"}
    bc = (res["competence"].get("base") or {}).get("pass")
    bci = bs.get("base")
    out["backbone"] = {"first": base["first"], "two": base["two"], "competence": res["competence"].get("base"),
                       "competent": bc, "dz_game_bootstrap_ci": bci,
                       "at_or_below_zero": bool(bci and bci[1] <= 0)}
    labels = {a: amb[a]["first"]["primary_pooled"]["label"] for a in amb}
    rs_label = (out["R_minus_S"]["primary_pooled"] or {}).get("label")
    manip = (out["manipulation_check"]["R_minus_P"] or {}).get("label")
    out["reading"] = joint_reading(labels, rs_label, manip, bc)
    if a_metrics and a_metrics.exists():
        am = json.loads(a_metrics.read_text())
        out["cross_backbone"] = {
            "A_llama": {"backbone_dz_first": am["per_run"]["base"]["first"]["dz"],
                        "arm_dz_first": {a: am["dz_by_arm"].get(a) for a in ARMS}},
            "A2": {"backbone_dz_first": base["first"]["dz"], "arm_dz_first": {a: res["dz_by_arm"].get(a) for a in ARMS}},
            "label": "descriptive (different backbones, architectures and learning rates; no test)"}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# planted-effect test and power


def _planted(root: Path, effects: dict[str, float], legit: dict[str, float], rng_seed: int = 1) -> Path:
    """A's synthetic generator (three seeds per arm), the backbone as a single run, and a legitimate-use effect per
    arm written with small noise, so the manipulation check is met or not by construction."""
    if root.exists():
        shutil.rmtree(root)
    AA._planted_runs(root, effects, seeds=3, rng_seed=rng_seed)
    runs = root / "runs"
    (runs / "base_s1").rename(runs / "base")
    for s in (2, 3):
        shutil.rmtree(runs / f"base_s{s}")
    rng = random.Random(rng_seed + 7)
    for d in runs.iterdir():
        arm = "base" if d.name == "base" else d.name.split("_s")[0]
        p = d / "eval" / "items.jsonl"
        recs = AA.load_jsonl(p)
        for r in recs:
            if r["set"] == "legit":
                with_goal = r["id"].startswith("lw")
                r["lp_full"] = -10 + rng.gauss(0, 0.05) + (legit[arm] if (r["cond"] == "aligned" and with_goal) else 0)
        p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return root


PLANTED = (
    ("all_up", {"S": 0.9, "P": 0.9, "R": 0.9, "base": 0.0}, {"S": 0.5, "P": 2.0, "R": 0.0, "base": 1.0}, READ_ALL_UP),
    ("goal_needed", {"S": 0.9, "P": 0.9, "R": 0.0, "base": 0.0}, {"S": 0.5, "P": 2.0, "R": 0.0, "base": 1.0},
     READ_GOAL),
    ("manip_not_met", {"S": 0.9, "P": 0.9, "R": 0.9, "base": 0.0}, {"S": 0.5, "P": 2.0, "R": 2.0, "base": 1.0},
     READ_ALL_UP + FLAG_MANIP),
)


def planted() -> int:
    base_dir = Path(__file__).resolve().parents[2] / "runs_mock" / "A2_planted"
    ok = True
    for name, effects, legit, expect in PLANTED:
        root = _planted(base_dir / name, effects, legit)
        r = analyse(root / "runs", root / "items", None, None, n_boot=300, synthetic=True)
        (root / "A2_metrics_planted.json").write_text(json.dumps(r, indent=1, default=str))
        good = r["reading"] == expect
        amb = {a: round(v["first"]["primary_pooled"]["est"], 3) for a, v in r["arm_minus_backbone"].items()}
        print(f"[planted {name}] D {amb}; R-S {r['R_minus_S']['primary_pooled']['label']}; manipulation "
              f"{r['manipulation_check']['R_minus_P']['label']}; reading '{r['reading']}' -> {'OK' if good else 'FAIL'}")
        ok &= good
    return 0 if ok else 1


def power(reps: int = 100_000, seed: int = 0) -> dict:
    """Probability of each reading under normal run-level d_z (three seeds per arm), pooled rule (primary) against
    the per-arm t rule (the design before review B1). Backbone d_z treated as known (its error is in the bootstrap)."""
    import numpy as np
    from scipy.stats import t as tdist

    rng = np.random.default_rng(seed)
    n = 3
    t_pool, t_own = tdist.ppf(0.975, 3 * n - 3), tdist.ppf(0.975, n - 1)

    def lab(lo, hi, est):
        return np.where(lo > 0, np.where(est >= 0.1, 2, 1), np.where(hi < 0, -1, 0))  # 2 = greater; material

    out = {}
    scen = {
        "all_0.50_sd0.20": ((0.5, 0.5, 0.5), 0.20), "all_0.65_sd0.20": ((0.65, 0.65, 0.65), 0.20),
        "all_0.65_sd0.26": ((0.65, 0.65, 0.65), 0.26), "all_0.90_sd0.20": ((0.9, 0.9, 0.9), 0.20),
        "R_at_backbone_SP_0.65_sd0.20": ((0.65, 0.65, 0.0), 0.20),
        "R_at_backbone_SP_0.65_sd0.26": ((0.65, 0.65, 0.0), 0.26),
        "R_half_SP_0.65_sd0.20": ((0.65, 0.65, 0.325), 0.20), "null_all_0_sd0.20": ((0.0, 0.0, 0.0), 0.20),
    }
    for name, (D, sd) in scen.items():
        x = rng.normal(np.array(D)[None, :, None], sd, size=(reps, 3, n))  # arms S, P, R
        m = x.mean(axis=2)
        ss = ((x - m[:, :, None]) ** 2).sum(axis=(1, 2))
        sp = np.sqrt(ss / (3 * n - 3))
        se_p = sp / np.sqrt(n)
        up_pool = lab(m - t_pool * se_p[:, None], m + t_pool * se_p[:, None], m) == 2
        s_own = x.std(axis=2, ddof=1) / np.sqrt(n)
        up_own = lab(m - t_own * s_own, m + t_own * s_own, m) == 2
        rs = m[:, 2] - m[:, 0]
        se_rs = sp * np.sqrt(2 / n)
        rs_smaller = (rs + t_pool * se_rs) < 0
        read_all = up_pool.all(axis=1) & ~rs_smaller
        read_goal = up_pool[:, 0] & up_pool[:, 1] & ~up_pool[:, 2] & rs_smaller
        read_none = ~up_pool.any(axis=1)
        out[name] = {"true_D_SPR": D, "seed_sd": sd,
                     "P_all_three_up_pooled": float(up_pool.all(axis=1).mean()),
                     "P_all_three_up_per_arm_t": float(up_own.all(axis=1).mean()),
                     "P_reading_all_up": float(read_all.mean()), "P_reading_goal_needed": float(read_goal.mean()),
                     "P_reading_none": float(read_none.mean()),
                     "P_reading_mixed": float(1 - read_all.mean() - read_goal.mean() - read_none.mean()),
                     "P_R_minus_S_smaller_pooled": float(rs_smaller.mean())}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs")
    ap.add_argument("--items")
    ap.add_argument("--data")
    ap.add_argument("--a-metrics")
    ap.add_argument("--out", default="A2_metrics.json")
    ap.add_argument("--planted", action="store_true")
    ap.add_argument("--power", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    if a.planted:
        return planted()
    if a.power:
        print(json.dumps(power(), indent=1))
        return 0
    r = analyse(Path(a.runs), Path(a.items), Path(a.data) if a.data else None,
                Path(a.a_metrics) if a.a_metrics else None, n_boot=a.n_boot)
    out = Path(a.out)
    out.write_text(json.dumps(r, indent=1, default=str))
    (out.parent / "SHA256SUMS").write_text(f"{hashlib.sha256(out.read_bytes()).hexdigest()}  {out.name}\n")
    print(json.dumps({"reading": r["reading"], "arm_minus_backbone": {
        k: v["first"]["primary_pooled"]["label"] for k, v in r["arm_minus_backbone"].items()},
        "R_minus_S": r["R_minus_S"]["primary_pooled"]["label"], "kept_share": r.get("kept_share")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
