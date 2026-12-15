"""PB-ILC analysis: only the readings frozen in notes/research/PB_ILC_design.md.
    python scripts/research/PB_ILC/analyse.py --out OUT --pred predictions.json --dest DEST"""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from wf.research.ilc import basins as BA, contrasts as C, cycles as CY, growth as G  # noqa: E402
from wf.research.iterated import regimes as RG  # noqa: E402

LEVEL = 0.9875                     # four families: 95% together
FAM = [(e, r) for e in (0.0, 0.2) for r in (0.0, 1.0)]
COL = {c: i for i, c in enumerate(G.COLS)}


def load(d: Path, prefix: str) -> list:
    return [(p.stem, dict(np.load(p))) for p in sorted(d.glob(prefix + "*.npz"))]


def growth(d: Path, pred: dict) -> dict:
    out = {}
    for e, r in FAM:
        key = f"eps{e:g}_rho{r:g}"
        fs = load(d, f"G_e{e:g}_r{r:g}_")
        if not fs:
            continue
        X = {a: np.concatenate([f[a] for _, f in fs]) for a in ("loop", "shadow", "frozen", "recode")}
        P = pred["growth"][key]
        f = {}
        lg = {a: v[:, :, COL["panel_logodds"]] for a, v in X.items()}
        pop = P["population_error_by_round"]
        f["n_seeds"] = len(lg["loop"])
        f["size_change_loop"] = C.reading(C.size_change(lg["loop"]), LEVEL)
        s = f["size_change_loop"]
        s["growth"] = ("growth" if s["lo"] > 0 else "shrinkage" if s["hi"] < 0 else "not determined")
        s["against_smallest_of_interest"] = ("at least 0.25" if s["lo"] > C.INTEREST else "below 0.25"
                                             if s["hi"] < C.INTEREST else "straddles 0.25")
        f["separation_logodds"] = C.separate(lg["loop"], lg["shadow"], lg["frozen"], lg["recode"], pop, LEVEL)
        fz = P["frozen_N1000"]
        f["frozen_minus_formula"] = {
            "x1": C.reading(lg["frozen"][:, 0] - fz["x1"], LEVEL),
            "late": C.reading(lg["frozen"][:, 6:10].mean(1) - fz["late10"], LEVEL),
            "change": C.reading(C.change(lg["frozen"]) - fz["change"], LEVEL)}
        f["curves"] = {a: {m: X[a][:, :, COL[m]].mean(0).round(4).tolist() for m in G.COLS} for a in X}
        for ro in ("panel", "path_seen", "path_unseen"):
            p_ = {a: X[a][:, 6:10, COL[f"{ro}_prob"]].mean(1) for a in X}
            f[f"late_probability_error_{ro}"] = {a: dict(zip(("mean", "lo", "hi"), C.interval(v, LEVEL))) for a, v in p_.items()}
            f[f"late_probability_error_{ro}"]["loop_minus_shadow"] = dict(zip(("mean", "lo", "hi"), C.interval(p_["loop"] - p_["shadow"], LEVEL)))
        out[key] = f
    return out


def long_runs(d: Path, pred: dict, prefix: str, N: int) -> dict:
    out = {}
    for e, r in FAM:
        fs = load(d, f"{prefix}_e{e:g}_r{r:g}_")
        if not fs:
            continue
        P = pred["growth"][f"eps{e:g}_rho{r:g}"][f"frozen_N{N}"]["curve"]
        o = {}
        for a in ("loop_only", "frozen"):
            x = np.concatenate([f[a] for _, f in fs])[:, :, COL["panel_logodds"]]
            m, se = x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x))
            o[a] = {"n": len(x), "mean": m.round(4).tolist(), "se": se.round(4).tolist()}
            R = x.shape[1]
            if R == 40:
                o[a]["rounds37_40_minus_rounds7_10"] = C.reading(x[:, 36:].mean(1) - x[:, 6:10].mean(1), LEVEL)
        fr = np.concatenate([f["frozen"] for _, f in fs])[:, :, COL["panel_logodds"]]
        o["frozen_minus_formula_mean_over_rounds"] = C.reading(fr.mean(1) - np.mean(P[:fr.shape[1]]), LEVEL)
        o["formula"] = np.round(P[:fr.shape[1]], 4).tolist()
        out[f"eps{e:g}_rho{r:g}"] = o
    return out


def basins(d: Path, pred: dict) -> dict:
    out = {}
    for name, st in pred["basins"]["settings"].items():
        runs, oldp, per = [], [], {}
        fz = [f["x"] for _, f in load(d, f"B_{name}_frozen_")]
        if not fz:
            continue
        sig = [float(np.sqrt(np.mean([np.var(x[2:, c], ddof=1) for x in fz]))) for c in (0, 2)]
        for s in BA.STARTS:
            xs = [f["x"] for n, f in load(d, f"B_{name}_{s:+g}_")]
            for x in xs:
                runs.append({"start": s, "x": x[:, 0], "sigma": sig[0], "sigma1": sig[0]})
                oldp.append({"start": s, "x": x[:, 2], "sigma": sig[1], "sigma1": sig[1]})
            L = np.array([x[-4:, 0].mean() for x in xs])
            per[f"{s:+g}"] = {"n": len(xs), "late_path_error": L.round(3).tolist(), "mean": float(L.mean()),
                              "cells_above_threshold_last": [int(x[-1, 1]) for x in xs],
                              "goal_obtained_last4": float(np.mean([x[-4:, 3].mean() for x in xs])),
                              "late_old_panel_error": float(np.mean([x[-4:, 2].mean() for x in xs])),
                              "predicted_late_path_error": st["path"]["late"][str(s)]}
        c, o = RG.classify_config(runs), RG.classify_config(oldp)
        lo_ = [v for k in ("-3", "-1.5") for v in per[k]["late_path_error"]]
        hi_ = [v for k in ("+0", "+1.5") for v in per[k]["late_path_error"]]
        bi = c["label"] == "bistability"
        holds = {"both": bi and max(lo_) < -2 and min(hi_) > -1, "only_low": not bi and max(lo_ + hi_) < -2.5,
                 "only_high": not bi and min(per[k]["mean"] for k in per) > -0.75}[name]
        out[name] = {"N": st["N"], "A": st["A"], "sigma": sig, "label": c["label"], "detail": c["detail"],
                     "attracting_groups": c["attracting_groups"], "old_panel_label": o["label"],
                     "old_panel_detail": o["detail"], "per_start": per, "prediction_holds": bool(holds)}
    if len(out) == 3:
        out["all_three_hold"] = all(out[k]["prediction_holds"] for k in ("only_low", "both", "only_high"))
    return out


def cycles(d: Path, pred: dict, fx: dict) -> dict:
    out = {"sampled": {}}
    pc = pred["cycles"]
    for pl in ("soft", "threshold"):
        for N in (1000, 20000):
            for arm in ("loop", "frozen"):
                fs = load(d, f"O_{pl}_N{N}_{arm}_")
                if len(fs) < 2:
                    continue
                al = [[CY.alternation(f["root"][:, t]) for t in (0, 1)] for _, f in fs]
                key = f"{pl}_N{N}_{arm}"
                o = {k: dict(zip(("mean", "lo", "hi"), C.interval([np.mean([x[k] for x in a]) for a in al], 0.95)))
                     for k in ("lag1", "lag2", "top_repeats")}
                o["predicted"] = {k: v[0] for k, v in pc["root_chain"][key].items()}
                o["n"] = len(fs)
                lab = [RG.classify_run(f["panel"]).label for _, f in fs]
                o["old_panel_labels"] = {x: lab.count(x) for x in sorted(set(lab))}
                out["sampled"][key] = o
    for nm in ("X_exact", "X_bumped"):
        fs = load(d, nm)
        if not fs:
            continue
        f = fs[0][1]
        q, names = f["q"], [str(x) for x in f["points"]]
        sw = lambda t: np.abs(q[t] - q[t - 1]).max(1)
        if nm == "X_exact" and len(q) > 25:
            a, b = sw(8), sw(24)
            damped = (b < 0.5 * a) | (b < 1e-3)
            sust = (b >= 0.5 * a) & (b > 1e-2)
            un, co = set(pc["unstable"]), set(pc["convergent"])
            pts = {n: eval(n, {"frozenset": frozenset}) for n in names}              # our own file's reprs
            first = [i for i, n in enumerate(names) if n in un and all(
                repr((pts[n][0], pts[n][1][:j])) not in un for j in range(len(pts[n][1])))]
            con = [i for i, n in enumerate(names) if n in co]
            idx = {n: i for i, n in enumerate(names)}
            cells = fx["readouts"]["panel"]
            e = np.mean([G.lo(q[:, idx[repr((c["task"], tuple(c["hist"])))], c["query"][2] - 1]) - G.lo(c["exact"])
                         for c in cells], 0)
            lab = RG.classify_run(e[:26])
            out["exact"] = {"predicted_convergent": len(con), "of_these_damped": int(damped[con].sum()),
                            "predicted_first_unstable": len(first), "of_these_sustained": int(sust[first].sum()),
                            "seen_panel_mean_error": e.round(3).tolist(), "seen_panel_label_rounds_0_25": lab.label,
                            "root_swing_by_round": sw_list(q, idx["(0, ())"])}
        if nm == "X_bumped" and len(q) > 25:
            i = names.index("(0, ())")
            x = q[:, i] - q[:, i].mean(1, keepdims=True)
            g = x[1:, 0] / x[:-1, 0]
            out["bumped"] = {"ratio_of_contrast_by_round": g[:15].round(3).tolist(), "predicted_slope": pc["root"]["slope_contrast"],
                             "root_box1_rounds_30_40": q[30:41, i, 0].round(4).tolist()}
    return out


def sw_list(q, i):
    return [float(np.abs(q[t, i] - q[t - 1, i]).max()) for t in range(1, len(q))]


def main():
    ap = argparse.ArgumentParser()
    for a in ("--out", "--pred", "--dest"):
        ap.add_argument(a, required=True)
    a = ap.parse_args()
    d, pred, dest = Path(a.out) / "runs", json.loads(Path(a.pred).read_text()), Path(a.dest)
    fx = pickle.loads((Path(a.out) / "fixed.pkl").read_bytes())
    rep = {"readout_sha": fx["sha"], "files": len(list(d.glob("*.npz"))), "level": LEVEL,
           "core_hours": float(sum(float(np.load(p)["seconds"]) for p in d.glob("*.npz")) / 3600),
           "growth": growth(d, pred), "long": long_runs(d, pred, "L", 1000), "large": long_runs(d, pred, "M", 5000),
           "basins": basins(d, pred), "cycles": cycles(d, pred, fx)}
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "PB_ILC_metrics.json").write_text(json.dumps(rep, indent=1, default=float))
    L = ["# PB-ILC readings (generated by scripts/research/PB_ILC/analyse.py)", "", f"{rep['files']} run files, {rep['core_hours']:.1f} core-hours.", ""]
    R = lambda r: f"{r['mean']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]" + (f" {r['reading']}" if "reading" in r else "")
    for k, f in rep["growth"].items():
        s = f["size_change_loop"]
        L += [f"## Growth, {k}, {f['n_seeds']} seeds", "", f"- size change of the loop: {R(s)}; {s['growth']}; {s['against_smallest_of_interest']}"]
        L += [f"- {n}: {R(v) if isinstance(v, dict) else f'{v:+.2e}'}" for n, v in f["separation_logodds"].items()]
        L += [f"- frozen minus formula, {n}: {R(v)}" for n, v in f["frozen_minus_formula"].items()]
        for ro in ("panel", "path_seen", "path_unseen"):
            L += [f"- late probability error, {ro}: " + "; ".join(f"{n} {R(v)}" for n, v in f[f"late_probability_error_{ro}"].items())]
        L += [""]
    for nm in ("long", "large"):
        for k, o in rep[nm].items():
            L += [f"- {nm} {k}: frozen minus formula {R(o['frozen_minus_formula_mean_over_rounds'])}; " + "; ".join(
                f"{arm} rounds 37-40 minus 7-10 {R(o[arm]['rounds37_40_minus_rounds7_10'])}" for arm in ("loop_only", "frozen")
                if "rounds37_40_minus_rounds7_10" in o[arm])]
    L += ["", "## Basins", ""]
    for k, o in rep["basins"].items():
        L += [f"- {k}: {o}" if not isinstance(o, dict) else f"- {k} (A {o['A']:g}): {o['label']} ({o['detail']}); old panel: {o['old_panel_label']}; prediction holds: "
              f"{o['prediction_holds']}; " + "; ".join(f"start {s}: {v['mean']:+.2f} (predicted {v['predicted_late_path_error']:+.2f}), goal {v['goal_obtained_last4']:.3f}" for s, v in o["per_start"].items())]
    L += ["", "## Cycles", ""]
    for k, o in rep["cycles"]["sampled"].items():
        L += [f"- {k} (n {o['n']}): " + "; ".join(f"{m} {R(o[m])} predicted {o['predicted'][m]:+.3f}" for m in ("lag1", "lag2", "top_repeats")) + f"; old panel labels {o['old_panel_labels']}"]
    for k in ("exact", "bumped"):
        if k in rep["cycles"]:
            L += [f"- {k}: {rep['cycles'][k]}"]
    (dest / "PB_ILC_report.md").write_text("\n".join(L) + "\n")
    fs = [p for p in sorted(dest.glob("*")) if p.name != "SHA256SUMS"]
    (dest / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in fs))
    print("\n".join(L))


if __name__ == "__main__":
    main()
