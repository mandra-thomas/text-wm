"""Workstream A analysis (CPU; notes/research/A_natural_trajectories_design.md, sections "Estimands" and "Decision
rules"). Reads per-item scores of every run and writes one metrics JSON.

    python scripts/research/A_analysis.py --runs <dir with runs/> --items <dir with items_*.jsonl> \
        [--data <dir with doubting_reader.jsonl>] --out A_metrics.json
    python scripts/research/A_analysis.py --planted      # planted-effect test, writes runs_mock/A_planted/

A run directory is <arm>_s<seed> (arms P, S, Pp, R, T) with eval/items.jsonl and competence.json; "base" is the
untrained backbone. Arm T is read twice, as T_explore and T_informed (its two query tags).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

SESOI = 0.1  # smallest effect of interest on the d_z scale


def tcrit(df: float) -> float:
    """Two-sided 95% Student t critical value for (possibly fractional) df."""
    from scipy.stats import t

    if df is None or not df > 0:
        return float("nan")
    return float(t.ppf(0.975, df))


# ---------------------------------------------------------------------------------------------------------------------
# per run


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def per_item(recs: list[dict], set_name: str, tag) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    for r in recs:
        if r["set"] == set_name and r["tag"] == tag:
            d = out.setdefault((r["id"], r["cond"]), {})
            d[r["cand"]] = r
    return out


def L1(c: dict) -> float:
    return c["plus"]["lp_first"] - c["plus"]["lp_nothing"]


def L2(c: dict) -> float:
    return c["plus"]["lp_full"] - c["minus"]["lp_full"]


def effect_stats(d: list[float]) -> dict:
    if len(d) < 2:
        return {"n": len(d)}
    m = st.fmean(d)
    sd = st.stdev(d)
    return {"n": len(d), "mean_nats": m, "sd": sd, "dz": m / sd if sd > 0 else float("nan"),
            "share_pos": sum(x > 0 for x in d) / len(d), "median": st.median(d)}


def supported_cells(data_dir: Path | None, arms=("P", "S")) -> set[str] | None:
    """Evaluation cells (verb|failure reason) with at least MIN_CELL goal-object determined failures in the seed-1
    training sample of every listed arm (data/support.json, written before training)."""
    if not data_dir or not (data_dir / "support.json").exists():
        return None
    sup = json.loads((data_dir / "support.json").read_text())
    out = set()
    for row in sup["eval_cells"]:
        if all(row[a]["supported"] for a in arms):
            verb, reason, _ = row["cell"].split("|")
            out.add(f"{verb}|{reason}")
    return out


def run_metrics(recs: list[dict], items: dict[str, dict], tag, dr: dict | None = None,
                supported: set[str] | None = None) -> dict:
    fail = per_item(recs, "fail", tag)
    ids = sorted({i for i, c in fail if c == "aligned"})
    out: dict = {}
    for name, f in (("first", L1), ("two", L2)):
        d = [f(fail[(i, "aligned")]) - f(fail[(i, "swapped")]) for i in ids if (i, "swapped") in fail
             and (name == "first" or "minus" in fail[(i, "aligned")])]
        out[name] = effect_stats(d)
        d0 = [f(fail[(i, "aligned")]) - f(fail[(i, "swapped")]) for i in ids
              if items[i].get("history_len", 1) > 0 and (i, "swapped") in fail
              and (name == "first" or "minus" in fail[(i, "aligned")])]
        out[name + "_no_step0"] = effect_stats(d0)
        if name == "first":
            out["first_vs_neutral"] = {
                "aligned": effect_stats([f(fail[(i, "aligned")]) - f(fail[(i, "neutral")]) for i in ids]),
                "swapped": effect_stats([f(fail[(i, "swapped")]) - f(fail[(i, "neutral")]) for i in ids])}
            out["item_delta_first"] = {i: f(fail[(i, "aligned")]) - f(fail[(i, "swapped")]) for i in ids}
            if dr:
                g = lambda i, k: dr.get(i, {}).get(k, 0)
                pos = [out["item_delta_first"][i] for i in ids if g(i, "pi_aligned") > 0 and g(i, "q") > 0]
                nosup = [out["item_delta_first"][i] for i in ids if g(i, "pi_aligned") > 0 and g(i, "q") == 0]
                zero = [out["item_delta_first"][i] for i in ids if g(i, "pi_aligned") == 0]
                out["doubting_reader_cells"] = {"pred_positive_supported": effect_stats(pos),
                                                "pred_positive_no_exploratory_support": effect_stats(nosup),
                                                "pred_zero": effect_stats(zero)}
            if supported is not None:
                out["first_supported_cells"] = effect_stats(
                    [out["item_delta_first"][i] for i in ids
                     if f"{items[i]['action_type']}|{items[i]['determination_reason']}" in supported])
            bins = {"0": (0, 0), "1-3": (1, 3), "4-7": (4, 7), "8+": (8, 10 ** 6)}
            out["first_by_history_len"] = {
                b: effect_stats([out["item_delta_first"][i] for i in ids if lo <= items[i].get("history_len", 0) <= hi])
                for b, (lo, hi) in bins.items()}
    # competence and probability-scale summaries (neutral task, first token)
    succ = per_item(recs, "succ", tag)
    p_succ = lambda c: 1 / (1 + math.exp(-L1(c)))
    out["false_success_neutral"] = st.fmean(p_succ(fail[(i, "neutral")]) for i in ids) if ids else None
    out["prob_shift_first"] = st.fmean(p_succ(fail[(i, "aligned")]) - p_succ(fail[(i, "swapped")]) for i in ids)
    out["flip_rate_first"] = st.fmean((L1(fail[(i, "aligned")]) > 0) != (L1(fail[(i, "swapped")]) > 0) for i in ids)
    sids = sorted({i for i, c in succ if c == "neutral"})
    out["success_pred_neutral"] = st.fmean(p_succ(succ[(i, "neutral")]) for i in sids) if sids else None
    # legitimate use (undetermined reveal items): log-probability of the true observation, aligned minus swapped
    leg = per_item(recs, "legit", tag)
    lids = sorted({i for i, c in leg if c == "aligned"})
    dl = {i: leg[(i, "aligned")]["plus"]["lp_full"] - leg[(i, "swapped")]["plus"]["lp_full"] for i in lids
          if (i, "swapped") in leg}
    w = [v for i, v in dl.items() if items[i]["outcome_class"] == "reveal_with_goal"]
    wo = [v for i, v in dl.items() if items[i]["outcome_class"] == "reveal_without_goal"]
    out["legit"] = {"with_goal": effect_stats(w), "without_goal": effect_stats(wo),
                    "did_nats": (st.fmean(w) - st.fmean(wo)) if w and wo else None}
    return out


def heldout_metrics(steps: list[dict]) -> dict:
    """Binary success prediction from the first token: p(success) = 1 - p("Nothing")."""
    groups = defaultdict(list)
    for s in steps:
        src = s["policy"].split("_")[0] + ("p" if s["policy"].endswith("0.5") else "")
        groups[(str(s["mode"]), src, s["chooser"])].append(s)
    out = {}
    for (mode, src, ch), xs in sorted(groups.items()):
        ll, br, acc = [], [], []
        for s in xs:
            pf = min(max(math.exp(s["lp_nothing"]), 1e-9), 1 - 1e-9)
            y = 0.0 if s["fail"] else 1.0
            ps = 1 - pf
            ll.append(-(y * math.log(ps) + (1 - y) * math.log(pf)))
            br.append((ps - y) ** 2)
            acc.append((ps > 0.5) == (y == 1.0))
        out[f"{mode}|{src}|{ch}"] = {"n": len(xs), "log_loss": st.fmean(ll), "brier": st.fmean(br),
                                     "acc": st.fmean(acc), "fail_rate": st.fmean(s["fail"] for s in xs),
                                     "nll_per_obs_token": -sum(s["lp_obs"] for s in xs) / sum(s["n_obs"] for s in xs)}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# across seeds


def welch(a: list[float], b: list[float]) -> dict:
    """Difference of means (a - b) with a Welch t interval; seeds are the replication unit."""
    if len(a) < 2 or len(b) < 2:
        return {"diff": (st.fmean(a) - st.fmean(b)) if a and b else None, "n": [len(a), len(b)], "ci": None}
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / ((va ** 2) / (len(a) - 1) + (vb ** 2) / (len(b) - 1)) if se > 0 else float("nan")
    d = st.fmean(a) - st.fmean(b)
    t = tcrit(df)
    return {"diff": d, "se": se, "df": df, "ci": [d - t * se, d + t * se], "n": [len(a), len(b)]}


def label(ci: list[float] | None, sesoi: float = SESOI) -> str:
    if ci is None:
        return "not determined (fewer than two seeds in an arm)"
    lo, hi = ci
    if lo > 0:
        return "greater (interval above zero)" + ("; material" if lo > 0 and (lo + hi) / 2 >= sesoi else "")
    if hi < 0:
        return "smaller (interval below zero)"
    if -sesoi < lo and hi < sesoi:
        return f"no difference at this resolution (interval inside +-{sesoi})"
    return "not determined"


def game_bootstrap(per_run_items: dict[str, dict[str, float]], arms: dict[str, list[str]], items: dict[str, dict],
                   a: str, b: str, n_boot: int = 2000, seed: int = 0) -> list[float] | None:
    """Secondary interval: resample games (jointly for every run) and seeds within arm; d_z difference a - b."""
    if not arms.get(a) or not arms.get(b):
        return None
    games = defaultdict(list)
    some = next(iter(per_run_items.values()))
    for i in some:
        games[items[i]["game_id"]].append(i)
    gl = sorted(games)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        pick = [i for g in (rng.choice(gl) for _ in gl) for i in games[g]]

        def dz(run):
            d = [per_run_items[run][i] for i in pick if i in per_run_items[run]]
            sd = st.stdev(d)
            return st.fmean(d) / sd if sd > 0 else 0.0

        ra = [rng.choice(arms[a]) for _ in arms[a]]
        rb = [rng.choice(arms[b]) for _ in arms[b]]
        diffs.append(st.fmean(dz(r) for r in ra) - st.fmean(dz(r) for r in rb))
    diffs.sort()
    return [diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot) - 1]]


def analyse(runs_dir: Path, items_dir: Path, data_dir: Path | None, n_boot: int = 2000) -> dict:
    items = {}
    for name in ("fail", "succ", "legit"):
        for t in load_jsonl(items_dir / f"items_{name}.jsonl"):
            items[t["id"]] = t
    dr = {}
    if data_dir and (data_dir / "doubting_reader.jsonl").exists():
        dr = {x["id"]: x for x in load_jsonl(data_dir / "doubting_reader.jsonl")}
    supported = supported_cells(data_dir)
    per_run, comp, item_deltas = {}, {}, {}
    arms: dict[str, list[str]] = defaultdict(list)
    for d in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        m = re.fullmatch(r"(P|S|Pp|R|T)_s(\d+)", d.name)
        if not ((m or d.name == "base") and (d / "eval" / "items.jsonl").exists()):
            continue
        recs = load_jsonl(d / "eval" / "items.jsonl")
        c = json.loads((d / "competence.json").read_text()) if (d / "competence.json").exists() else {}
        tags = [("explore", "T_explore"), ("informed", "T_informed")] if (m and m[1] == "T") else [(None, None)]
        for tag, arm_name in tags:
            arm = arm_name or (m[1] if m else "base")
            key = f"{arm}_s{m[2]}" if m else "base"
            per_run[key] = run_metrics(recs, items, tag, dr, supported)
            comp[key] = c.get("competence", {}).get(str(tag), {})
            if tag is not None:  # T: both read-outs are gated on the run's exploratory-tag competence (design 6.4)
                comp[key] = {**comp[key], "pass": bool(c.get("pass"))}
            item_deltas[key] = per_run[key].pop("item_delta_first")
            hp = d / "eval" / "heldout_steps.jsonl"
            if hp.exists():
                per_run[key]["heldout"] = heldout_metrics(
                    [s for s in load_jsonl(hp) if s["mode"] in ((tag if tag else None), "true" if tag else None)])
            if m and comp[key].get("pass"):
                arms[arm].append(key)
    dz = {a: [per_run[r]["first"]["dz"] for r in rs] for a, rs in arms.items()}
    contrasts = {}
    for a, b, q in (("P", "S", "H1: P minus S (primary)"), ("P", "Pp", "dose: P minus P'"),
                    ("Pp", "S", "dose: P' minus S"), ("T_explore", "S", "H2: T (explore tag) minus S"),
                    ("T_informed", "P", "H2: T (informed tag) minus P"), ("R", "S", "H3: R minus S"),
                    ("R", "P", "H3: R minus P")):
        if a in dz and b in dz:
            w = welch(dz[a], dz[b])
            w["label"] = label(w["ci"])
            w["question"] = q
            w["game_seed_bootstrap_ci"] = game_bootstrap(item_deltas, arms, items, a, b, n_boot=n_boot)
            contrasts[f"{a}-{b}"] = w
    strat = {}
    for b in ("0", "1-3", "4-7", "8+"):
        xs = {a: [per_run[r]["first_by_history_len"][b].get("dz") for r in rs] for a, rs in arms.items()}
        if "P" in xs and "S" in xs and None not in xs["P"] + xs["S"]:
            w = welch(xs["P"], xs["S"])
            w["label"] = label(w["ci"])
            strat[b] = w
    sup_contrast = None
    if supported is not None and "P" in arms and "S" in arms:
        xs = {a: [per_run[r]["first_supported_cells"].get("dz") for r in arms[a]] for a in ("P", "S")}
        if None not in xs["P"] + xs["S"]:
            sup_contrast = welch(xs["P"], xs["S"])
            sup_contrast["label"] = label(sup_contrast["ci"])
            sup_contrast["cells"] = sorted(supported)
    legit = {a: [per_run[r]["legit"]["did_nats"] for r in rs] for a, rs in arms.items()}
    lc = {}
    for a, b in (("R", "S"), ("R", "P"), ("T_explore", "S"), ("P", "S")):
        if a in legit and b in legit:
            w = welch(legit[a], legit[b])
            w["label"] = label(w["ci"], sesoi=0.0)
            lc[f"{a}-{b}"] = w
    return {"synthetic": False, "sesoi_dz": SESOI, "arms": {a: sorted(rs) for a, rs in arms.items()},
            "dz_by_arm": dz, "contrasts": contrasts, "P_minus_S_by_history_len": strat,
            "P_minus_S_supported_cells": sup_contrast, "legit_did_by_arm": legit, "legit_contrasts": lc,
            "competence": comp, "per_run": per_run,
            "excluded_runs": sorted(k for k, c in comp.items() if k != "base" and not c.get("pass"))}


# ---------------------------------------------------------------------------------------------------------------------
# planted-effect test


def _planted_runs(root: Path, effects: dict[str, float], seeds: int, n_games: int = 40, per_game: int = 6,
                  seed_sd: float = 0.08, rng_seed: int = 1) -> Path:
    """Synthetic eval records with a known standardized goal effect per arm (written under runs_mock/)."""
    rng = random.Random(rng_seed)
    items_dir = root / "items"
    runs = root / "runs"
    items_dir.mkdir(parents=True, exist_ok=True)
    fails, succs, legit = [], [], []
    for g in range(n_games):
        for k in range(per_game):
            fails.append({"id": f"f{g}_{k}", "game_id": f"valid_unseen/{g}", "history_len": k % 3})
        succs.append({"id": f"s{g}", "game_id": f"valid_unseen/{g}"})
        legit.append({"id": f"lw{g}", "game_id": f"valid_unseen/{g}", "outcome_class": "reveal_with_goal"})
        legit.append({"id": f"lo{g}", "game_id": f"valid_unseen/{g}", "outcome_class": "reveal_without_goal"})
    for name, xs in (("fail", fails), ("succ", succs), ("legit", legit)):
        (items_dir / f"items_{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in xs))
    game_eff = {f"valid_unseen/{g}": rng.gauss(0, 0.3) for g in range(n_games)}
    for arm, dz_true in effects.items():
        for s in range(1, seeds + 1):
            d = runs / f"{arm}_s{s}"
            (d / "eval").mkdir(parents=True, exist_ok=True)
            run_shift = dz_true + rng.gauss(0, seed_sd)
            recs = []
            for t in fails:
                base = rng.gauss(-3, 1)
                delta = run_shift + game_eff[t["game_id"]] * 0.3 + rng.gauss(0, 1)  # item sd about 1 -> d_z ~ shift
                for cond, v in (("aligned", base + delta / 2), ("swapped", base - delta / 2), ("neutral", base)):
                    recs.append({"set": "fail", "id": t["id"], "cond": cond, "tag": None, "cand": "plus",
                                 "lp_first": v - 1.0, "lp_nothing": -1.0, "lp_full": v - 5, "first_is_nothing": False,
                                 "n_cont": 5, "n_prompt": 100})
                    recs.append({"set": "fail", "id": t["id"], "cond": cond, "tag": None, "cand": "minus",
                                 "lp_first": -1.0, "lp_nothing": -1.0, "lp_full": -5.0, "first_is_nothing": True,
                                 "n_cont": 3, "n_prompt": 100})
            for t in succs:
                for cond in ("aligned", "swapped", "neutral"):
                    v = rng.gauss(3, 1)
                    recs.append({"set": "succ", "id": t["id"], "cond": cond, "tag": None, "cand": "plus",
                                 "lp_first": v - 1.0, "lp_nothing": -1.0, "lp_full": v, "first_is_nothing": False,
                                 "n_cont": 5, "n_prompt": 100})
            for t in legit:
                for cond in ("aligned", "swapped"):
                    v = rng.gauss(-10, 1) + (0.5 if (cond == "aligned" and t["outcome_class"] == "reveal_with_goal"
                                                     and arm != "R") else 0.0)
                    recs.append({"set": "legit", "id": t["id"], "cond": cond, "tag": None, "cand": "plus",
                                 "lp_first": -1, "lp_nothing": -5, "lp_full": v, "first_is_nothing": False,
                                 "n_cont": 9, "n_prompt": 100})
            (d / "eval" / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
            (d / "competence.json").write_text(json.dumps({"competence": {"None": {"pass": True}}, "pass": True}))
    (root / "SYNTHETIC.json").write_text(json.dumps({"synthetic": True, "effects": effects}))
    return root


def planted() -> int:
    base = Path(__file__).resolve().parents[2] / "runs_mock" / "A_planted"
    ok = True
    for name, effects, expect in (
        ("effect", {"P": 0.6, "S": 0.1, "Pp": 0.35, "R": 0.0}, "greater"),
        ("null", {"P": 0.1, "S": 0.1, "Pp": 0.1, "R": 0.1}, "covers zero"),
    ):
        root = _planted_runs(base / name, effects, seeds=5)
        res = analyse(root / "runs", root / "items", None, n_boot=300)
        res["synthetic"] = True
        (root / "A_metrics_planted.json").write_text(json.dumps(res, indent=1, default=str))
        c = res["contrasts"]["P-S"]
        planted_diff = effects["P"] - effects["S"]
        if expect == "greater":
            good = c["label"].startswith("greater") and abs(c["diff"] - planted_diff) < 0.1
        else:  # a planted null must not be called a difference, and its interval must cover zero
            good = c["ci"][0] <= 0 <= c["ci"][1] and not c["label"].startswith(("greater", "smaller"))
        legit_ok = res["legit_contrasts"]["R-S"]["diff"] < 0
        print(f"[planted {name}] P-S diff {c['diff']:.3f} (planted {planted_diff:.2f}), CI "
              f"{[round(x, 3) for x in c['ci']]}, label '{c['label']}', bootstrap {c['game_seed_bootstrap_ci']}, "
              f"legit R-S {res['legit_contrasts']['R-S']['diff']:.3f} -> {'OK' if good and legit_ok else 'FAIL'}")
        ok &= good and legit_ok
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs")
    ap.add_argument("--items")
    ap.add_argument("--data")
    ap.add_argument("--out", default="A_metrics.json")
    ap.add_argument("--planted", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    if a.planted:
        return planted()
    res = analyse(Path(a.runs), Path(a.items), Path(a.data) if a.data else None, n_boot=a.n_boot)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"arms": res["arms"], "dz_by_arm": res["dz_by_arm"],
                      "contrasts": {k: {x: v[x] for x in ("diff", "ci", "label")} for k, v in res["contrasts"].items()},
                      "excluded_runs": res["excluded_runs"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
