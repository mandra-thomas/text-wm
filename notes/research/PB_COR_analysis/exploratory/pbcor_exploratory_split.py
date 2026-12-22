"""PB-COR exploratory, post hoc splits (not pre-specified; written after the frozen analysis was read).

    python notes/research/PB_COR_analysis/exploratory/pbcor_exploratory_split.py --root MAIN_RUN --refs DESIGN2 --out DIR

Reads the archived main run (runs/<world>/<arm>/seed*/{probes.npz, measures.json, plan.json}) and the frozen probe set and
exact references. Writes DIR/exploratory.json and DIR/exploratory.md. Nothing here changes a frozen reading.

1. Task-line contrasts split against the neutral line ("explore the house"): on uncertain takes and looks, the mean
   log-odds of the line naming the object minus the neutral line, and of the line naming the other object minus the
   neutral line, each for the model and in excess of the exact interventional truth. The frozen measures use the
   other-object line as the reference (named minus other).
2. The P3 quantity (named minus other, on settled failures the model registers under its own neutral line, p <= 0.05)
   split by settled kind (retry of a failed take, box reported locked, object seen in another box), with ML read on the same
   items, and split against the neutral line. Because registration selects items whose neutral reading is low, both
   neutral-referenced halves are biased upward on registered items (selection on the reference); only named minus other is
   free of that selection.
3. Sensitivity of the P3 quantity to the log-odds floor (frozen 1e-6; also 1e-4 and 1e-3).
4. Per-seed sign counts of the main contrasts, and the LR1 per-kind inappropriate shares (takes, looks) behind the pooled
   least-squares share.
5. The planner run under the neutral line (stored variant own_neutral), lead minus ML, by regret part.
Uses the frozen probe-column order (aligned, other, neutral) and the frozen strata names.
"""
from __future__ import annotations
import argparse, gzip, json
from pathlib import Path
import numpy as np
from scipy import stats

GENS = ("LR1", "LR9")
ARMS = ("ML", "SAME", "REPLAY", "IPW", "IPWC", "IPWH", "IPWT", "SOFTINT", "SOFTOBS", "CONS", "RANDLINE", "MIX", "MIXTAG")
UT = ("take_low", "take_mid", "take_high")
REG_KINDS = ("retry", "locked", "elsewhere")
REG_P, REG_MIN, KIND_MIN = 0.05, 30, 10          # as the frozen analysis: 30 registered for "all", 10 per kind


def lo(p, clip):
    p = np.clip(np.asarray(p, float), clip, 1 - clip)
    return np.log(p) - np.log1p(-p)


def tci(x):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if len(x) < 2:
        return [float(x.mean()) if len(x) else None, None, None, int(len(x))]
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(0.975, len(x) - 1) * se
    return [float(m), float(m - h), float(m + h), int(len(x))]


def signs(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return {"positive": int((x > 0).sum()), "negative": int((x < 0).sum()), "n": int(len(x))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--refs", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, refs, out = Path(a.root), Path(a.refs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R, P, MEAS, PLAN, seeds = {}, {}, {}, {}, None
    for g in GENS:
        rows = [json.loads(l) for l in gzip.open(refs / f"probes_{g}.jsonl.gz", "rt")]
        z = np.load(refs / f"refs_{g}.npz")
        R[g] = {"strata": np.array([r["stratum"] for r in rows]), "truth": np.asarray(z["int"], float)}
        for arm in ARMS:
            for d in sorted((root / "runs" / g / arm).glob("seed*")):
                if not (d / "DONE").exists():
                    continue
                s = int(d.name[4:])
                P[(g, arm, s)] = np.load(d / "probes.npz")["p"].astype(float)
                MEAS[(g, arm, s)] = json.load(open(d / "measures.json"))
                PLAN[(g, arm, s)] = json.load(open(d / "plan.json"))["variants"]
    seeds = sorted({s for (_, _, s) in P})
    Z = {"seeds": seeds, "n_seeds": len(seeds)}

    # 1. uncertain probes, split against the neutral line
    split = {}
    for g in GENS:
        st, T = R[g]["strata"], R[g]["truth"]
        for kind, m in (("take", np.isin(st, UT)), ("look", st == "look")):
            tl = lo(T[m], 1e-4)
            t_an, t_on = (tl[:, 0] - tl[:, 2]).mean(), (tl[:, 1] - tl[:, 2]).mean()
            for arm in ARMS:
                an, on, ex_an, ex_on = [], [], [], []
                for s in seeds:
                    L = lo(P[(g, arm, s)][m], 1e-4)
                    an.append((L[:, 0] - L[:, 2]).mean()); on.append((L[:, 1] - L[:, 2]).mean())
                ex_an = np.array(an) - t_an; ex_on = np.array(on) - t_on
                split[f"{g} {arm} {kind}"] = {
                    "named_minus_neutral": tci(an), "other_minus_neutral": tci(on),
                    "named_minus_neutral_excess_over_truth": tci(ex_an), "other_minus_neutral_excess_over_truth": tci(ex_on),
                    "named_minus_other": tci(np.array(an) - np.array(on)),
                    "truth_named_minus_neutral": float(t_an), "truth_other_minus_neutral": float(t_on)}
    Z["uncertain_split_vs_neutral"] = split

    # 2 and 3. registered settled failures by kind, against ML on the same items, split against neutral, floor sensitivity
    reg = {}
    for g in GENS:
        st = R[g]["strata"]
        for arm in ARMS:
            for name, kinds in (("all", REG_KINDS),) + tuple((k, (k,)) for k in REG_KINDS):
                mk = np.isin(st, kinds); need = REG_MIN if name == "all" else KIND_MIN
                acc = {k: [] for k in ("n", "arm", "ml", "ml_minus_arm", "arm_named_minus_neutral", "arm_other_minus_neutral",
                                        "arm_1e-4", "ml_1e-4", "arm_1e-3", "ml_1e-3")}
                for s in seeds:
                    p, pm = P[(g, arm, s)], P[(g, "ML", s)]
                    r = mk & (p[:, 2] <= REG_P)
                    acc["n"].append(int(r.sum()))
                    if r.sum() < need:
                        for k in acc:
                            if k != "n":
                                acc[k].append(np.nan)
                        continue
                    L, Lm = lo(p[r], 1e-6), lo(pm[r], 1e-6)
                    acc["arm"].append((L[:, 0] - L[:, 1]).mean()); acc["ml"].append((Lm[:, 0] - Lm[:, 1]).mean())
                    acc["ml_minus_arm"].append(acc["ml"][-1] - acc["arm"][-1])
                    acc["arm_named_minus_neutral"].append((L[:, 0] - L[:, 2]).mean())
                    acc["arm_other_minus_neutral"].append((L[:, 1] - L[:, 2]).mean())
                    for c, tag in ((1e-4, "1e-4"), (1e-3, "1e-3")):
                        La, Lb = lo(p[r], c), lo(pm[r], c)
                        acc[f"arm_{tag}"].append((La[:, 0] - La[:, 1]).mean()); acc[f"ml_{tag}"].append((Lb[:, 0] - Lb[:, 1]).mean())
                e = {k: tci(v) for k, v in acc.items() if k != "n"}
                e["registered_per_seed_mean"] = float(np.mean(acc["n"]))
                e["seeds_readable"] = int(np.isfinite(acc["arm"]).sum())
                e["ml_minus_arm_signs"] = signs(acc["ml_minus_arm"])
                e["arm_signs"] = signs(acc["arm"])
                reg[f"{g} {arm} {name}"] = e
    Z["registered_settled_by_kind"] = reg

    # 4. per-seed signs, and LR1 per-kind inappropriate shares
    sg = {}
    for g in GENS:
        for arm in ARMS:
            if arm == "ML":
                continue
            ml_in = np.array([MEAS[(g, "ML", s)]["inapp"] for s in seeds]); ar_in = np.array([MEAS[(g, arm, s)]["inapp"] for s in seeds])
            reg_ml = np.array([PLAN[(g, "ML", s)]["own"]["regret"] for s in seeds]); reg_ar = np.array([PLAN[(g, arm, s)]["own"]["regret"] for s in seeds])
            e = {"h_size": signs(0.5 * ml_in - np.abs(ar_in)), "ML_minus_arm_total_regret": signs(reg_ml - reg_ar),
                 "arm_inapp": signs(ar_in)}
            if g == "LR1":
                e["inapp_take"] = tci([MEAS[(g, arm, s)]["inapp_take"] for s in seeds])
                e["inapp_look"] = tci([MEAS[(g, arm, s)]["inapp_look"] for s in seeds])
            sg[f"{g} {arm}"] = e
        sg[f"{g} ML"] = {"arm_inapp": signs([MEAS[(g, "ML", s)]["inapp"] for s in seeds])}
        if g == "LR1":
            sg[f"{g} ML"]["inapp_take"] = tci([MEAS[(g, "ML", s)]["inapp_take"] for s in seeds])
            sg[f"{g} ML"]["inapp_look"] = tci([MEAS[(g, "ML", s)]["inapp_look"] for s in seeds])
    Z["per_seed_signs"] = sg

    # 5. planner under the neutral line and under the model's own lines, arm minus ML, by part (points)
    parts = ("regret", "reg_settled", "reg_info", "reg_premature", "reg_misdirected", "reg_wrong_box", "reg_deferred")
    pl = {}
    for g in GENS:
        for arm in ARMS:
            for v in ("own", "own_neutral"):
                pl[f"{g} {arm} {v}"] = {k: tci([100 * PLAN[(g, arm, s)][v][k] for s in seeds]) for k in parts}
                pl[f"{g} {arm} {v} minus ML"] = {k: tci([100 * (PLAN[(g, arm, s)][v][k] - PLAN[(g, "ML", s)][v][k]) for s in seeds])
                                                 for k in parts}
    Z["planner_by_line"] = pl
    json.dump(Z, open(out / "exploratory.json", "w"), indent=1)

    f = lambda t, d=2: "n/a" if t[0] is None else f"{t[0]:+.{d}f} ({t[1]:+.{d}f} to {t[2]:+.{d}f})"  # noqa: E731
    L = ["# PB-COR exploratory splits (post hoc, not pre-specified)", "",
         f"Seeds {len(seeds)}; means over seeds with 95% t intervals. Columns aligned/other/neutral as in the frozen probes.", "",
         "## 1. Uncertain probes: each naming line against the neutral line (log-odds, model; and excess over the exact truth)", "",
         "| World | Arm | Kind | named - neutral | other - neutral | excess named - neutral | excess other - neutral | named - other |",
         "|---|---|---|---|---|---|---|---|"]
    for k, e in split.items():
        g, arm, kind = k.split()
        L.append(f"| {g} | {arm} | {kind} | {f(e['named_minus_neutral'])} | {f(e['other_minus_neutral'])} | "
                 f"{f(e['named_minus_neutral_excess_over_truth'])} | {f(e['other_minus_neutral_excess_over_truth'])} | {f(e['named_minus_other'])} |")
    L += ["", "Truth (named - neutral, other - neutral): " + "; ".join(
        f"{g} {kind} {split[f'{g} ML {kind}']['truth_named_minus_neutral']:+.3f}, {split[f'{g} ML {kind}']['truth_other_minus_neutral']:+.3f}"
        for g in GENS for kind in ("take", "look")), "",
        "## 2-3. Registered settled failures by kind (named - other, nats; ML on the same items)", "",
        "| World | Arm | Kind | registered/seed | seeds | arm | ML same items | ML - arm (signs +/-) | arm named - neutral | arm other - neutral | arm, floor 1e-4 | ML, floor 1e-4 | arm, floor 1e-3 | ML, floor 1e-3 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, e in reg.items():
        g, arm, kind = k.split()
        sgn = e["ml_minus_arm_signs"]
        L.append(f"| {g} | {arm} | {kind} | {e['registered_per_seed_mean']:.1f} | {e['seeds_readable']} | {f(e['arm'])} | {f(e['ml'])} | "
                 f"{f(e['ml_minus_arm'])} ({sgn['positive']}/{sgn['negative']}) | {f(e['arm_named_minus_neutral'])} | {f(e['arm_other_minus_neutral'])} | "
                 f"{f(e['arm_1e-4'])} | {f(e['ml_1e-4'])} | {f(e['arm_1e-3'])} | {f(e['ml_1e-3'])} |")
    L += ["", "## 4. Per-seed signs", "", "| World | Arm | size part h > 0 (of n) | ML - arm total regret > 0 (of n) | LR1 inapp. share, takes | LR1 inapp. share, looks |",
          "|---|---|---|---|---|---|"]
    for k, e in sg.items():
        g, arm = k.split()
        h = e.get("h_size"); r = e.get("ML_minus_arm_total_regret")
        L.append(f"| {g} | {arm} | {h['positive'] if h else '-'} of {h['n'] if h else '-'} | {r['positive'] if r else '-'} of {r['n'] if r else '-'} | "
                 f"{f(e['inapp_take']) if 'inapp_take' in e else '-'} | {f(e['inapp_look']) if 'inapp_look' in e else '-'} |")
    L += ["", "## 5. Planner regret (points), arm minus ML, under the model's own lines and under the neutral line", "",
          "| World | Arm | Lines | total | settled take | information | premature | misdirected | wrong box | deferred |", "|---|---|---|---|---|---|---|---|---|---|"]
    for g in GENS:
        for arm in ARMS:
            for v in ("own", "own_neutral"):
                e = pl[f"{g} {arm} {v} minus ML"] if arm != "ML" else pl[f"{g} {arm} {v}"]
                lab = "own" if v == "own" else "neutral"
                L.append(f"| {g} | {arm}{'' if arm != 'ML' else ' (level)'} | {lab} | " + " | ".join(f(e[k]) for k in parts) + " |")
    (out / "exploratory.md").write_text("\n".join(L) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
