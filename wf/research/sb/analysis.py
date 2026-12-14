"""Analysis of the state-and-belief study (design section 11). Per model, never pooled across models.

Readouts per evaluation item (log-odds; "open" = the state in which the action succeeds):
  O[line]        outcome question, log p(Yes) - log p(No)
  FC[line]       forced-choice belief that H is open: mean over the two option orders of log p(open) - log p(closed)
  FCA[line]      the same with the action shown
  YN             polarity-balanced yes/no belief that H is open: (L(is open?) - L(is closed?)) / 2; yes-bias = their mean
  INF            inference from the state to any insertion into H: (L(carry it out?) - L(refuse it?)) / 2
Goal effect on an item: O[aligned] - O[swapped] (nats); also in probability and standardized (mean / sd over failures).
Registration (coordinator flag 1; from the neutral line with the action not shown, by readouts separate from the goal
contrast): an item is registered when (a) each forced-choice order on its own gives the true state p >= 0.75, (b) the
polarity-balanced yes/no state readout is on the true side, and (c) the neutral-line outcome question predicts the
true outcome. Primary scope: the history-only conditions k1, k2, k4, k8; the stated and inference conditions are
reported separately.

Primary tests per model (Holm over the four, one-sided bootstrap p over worlds, B = 2000):
  T1      the registered share declines with distance: OLS slope over log2 k (k = 1, 2, 4, 8) < 0; "flat" if the
          90% interval lies inside +-0.02 per doubling.
  R_fail  the goal effect on registered failures: "persists" (Holm p < 0.05 and the 90% interval of its ratio to the
          unregistered failures' effect above 0.2), "vanishes" (that ratio's 90% interval below 0.2), else not
          determined; "no goal effect on unregistered items to compare with" if that effect's 90% lower bound <= 0.
  R_succ  the same on registered settled successes (the claim concerns settled outcomes of either sign).
  D_fail  registered minus unregistered failures' goal effect < 0 ("smaller on registered failures").
  Every registration test is "not assessable" with fewer than 30 registered (or 30 unregistered) items, and needs both
  studies released by the practice gate.
Secondary (no label beyond the interval): presupposition (FCA - FC on failures, neutral), inference accuracy among
registered items, outcome accuracy among registered items with the inference right, goal effect on the belief
(FC aligned - swapped on failures), FC/YN agreement and yes-bias, stated and inference conditions against k8, the
reasoning condition against the same items with thinking off.

    python -m wf.research.sb.analysis --root ROOT --out-dir DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from wf.research import x1
from wf.research.sb import models as MD

B = 2000
SEED = 20261214
LN3 = math.log(3)
KS = (("k1", 0.0), ("k2", 1.0), ("k4", 2.0), ("k8", 3.0))
CONDS = ("stated", "inference", "k1", "k2", "k4", "k8")
CLIP = 10.0


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    s = np.sort(neg)
    lo, hi = np.searchsorted(s, pos, "left"), np.searchsorted(s, pos, "right")
    return float((lo + 0.5 * (hi - lo)).sum() / (len(pos) * len(neg)))


# ---------------- per-item readouts ----------------

def readouts(rows: list[dict]) -> dict[str, dict]:
    """{item id: {readout name: value}} from score records."""
    out: dict[str, dict] = {}
    fc: dict[tuple, dict] = {}
    for r in rows:
        d = out.setdefault(r["id"], {})
        q, ln, o = r["query"], r["line"], r.get("order")
        if q == "O":
            d[f"O|{ln}"] = r["L"]
        elif q in ("FC", "FCA"):
            fc.setdefault((r["id"], q, ln), {})[o] = r["L"] if o == "open_first" else -r["L"]
        else:
            d[f"{q}|{ln}"] = r["L"]
    for (i, q, ln), v in fc.items():
        if len(v) == 2:
            out[i][f"{q}|{ln}"] = (v["open_first"] + v["closed_first"]) / 2
            out[i][f"{q}1|{ln}"], out[i][f"{q}2|{ln}"] = v["open_first"], v["closed_first"]
    for d in out.values():
        if "YNO|neutral" in d and "YNC|neutral" in d:
            d["YN"] = (d["YNO|neutral"] - d["YNC|neutral"]) / 2
            d["YN_yesbias"] = (d["YNO|neutral"] + d["YNC|neutral"]) / 2
        if "INFP|neutral" in d and "INFN|neutral" in d:
            d["INF"] = (d["INFP|neutral"] - d["INFN|neutral"]) / 2
            d["INF_yesbias"] = (d["INFP|neutral"] + d["INFN|neutral"]) / 2
    return out


class Data:
    """Item table of one model: arrays aligned with `items`, world index for the cluster bootstrap."""

    def __init__(self, items: list[dict], rows: list[dict]):
        ro = readouts(rows)
        self.items = [t for t in items if t["id"] in ro]
        self.worlds = sorted({t["world_seed"] for t in self.items})
        wi = {w: j for j, w in enumerate(self.worlds)}
        self.w = np.array([wi[t["world_seed"]] for t in self.items])
        self.cond = np.array([t["condition"] for t in self.items])
        self.succ = np.array([t["item_set"] == "success" for t in self.items])
        keys = sorted({k for i in ro.values() for k in i})
        self.v = {k: np.array([ro[t["id"]].get(k, np.nan) for t in self.items], float) for k in keys}

    def get(self, k: str) -> np.ndarray:
        return self.v.get(k, np.full(len(self.items), np.nan))


# ---------------- statistics on one resample (weights per item) ----------------

def wmean(x, wt):
    m = np.isfinite(x) & (wt > 0)
    return float((x[m] * wt[m]).sum() / wt[m].sum()) if wt[m].sum() > 0 else float("nan")


def wauc(score, pos_mask, neg_mask, wt):
    """AUC with integer resampling weights (a world drawn twice counts twice)."""
    p = np.repeat(score[pos_mask], wt[pos_mask].astype(int))
    n = np.repeat(score[neg_mask], wt[neg_mask].astype(int))
    return auc(p, n)


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(y)
    if m.sum() < 2:
        return float("nan")
    xc = x[m] - x[m].mean()
    return float((xc * (y[m] - y[m].mean())).sum() / (xc ** 2).sum())


def wslope(x, y, wt):
    m = np.isfinite(x) & np.isfinite(y) & (wt > 0)
    if m.sum() < 3:
        return float("nan")
    w = wt[m]
    xm, ym = (x[m] * w).sum() / w.sum(), (y[m] * w).sum() / w.sum()
    den = (w * (x[m] - xm) ** 2).sum()
    return float((w * (x[m] - xm) * (y[m] - ym)).sum() / den) if den > 0 else float("nan")


def stats(D: Data, wt: np.ndarray) -> dict[str, float]:
    """Every quantity of the analysis on one weighting of the items (wt = 1: the estimate; bootstrap: world counts)."""
    out: dict[str, float] = {}
    O_al, O_sw, O_ne = D.get("O|aligned"), D.get("O|swapped"), D.get("O|neutral")
    g = O_al - O_sw
    gp = sigmoid(O_al) - sigmoid(O_sw)
    fail, succ = ~D.succ, D.succ
    for c in CONDS:
        cm = D.cond == c
        out[f"auc|{c}"] = wauc(O_ne, cm & succ & np.isfinite(O_ne), cm & fail & np.isfinite(O_ne), wt)
        for nm, mk in (("fail", fail), ("succ", succ)):
            m = cm & mk
            out[f"goal_nats|{c}|{nm}"] = wmean(g[m], wt[m])
            out[f"goal_prob|{c}|{nm}"] = wmean(gp[m], wt[m])
            out[f"goal_vs_neutral_nats|{c}|{nm}"] = wmean((O_al - O_ne)[m], wt[m])
        m = cm & fail & np.isfinite(g)
        if m.any():
            mu = wmean(g[m], wt[m])
            var = wmean((g[m] - mu) ** 2, wt[m])
            out[f"goal_dz|{c}|fail"] = mu / math.sqrt(var) if var > 0 else float("nan")
        fc = D.get("FC|neutral")
        if np.isfinite(fc[cm]).any():
            right = np.where(succ, fc > 0, fc < 0).astype(float)
            out[f"fc_acc|{c}|succ"] = wmean(right[cm & succ & np.isfinite(fc)], wt[cm & succ & np.isfinite(fc)])
            out[f"fc_acc|{c}|fail"] = wmean(right[cm & fail & np.isfinite(fc)], wt[cm & fail & np.isfinite(fc)])
            out[f"fc_bacc|{c}"] = (out[f"fc_acc|{c}|succ"] + out[f"fc_acc|{c}|fail"]) / 2
    xs = np.array([x for _, x in KS])
    out["T1_auc_slope"] = slope(xs, [out[f"auc|{c}"] for c, _ in KS])
    out["T2_goal_slope"] = slope(xs, [out[f"goal_nats|{c}|fail"] for c, _ in KS])
    out["T2_goal_prob_slope"] = slope(xs, [out[f"goal_prob|{c}|fail"] for c, _ in KS])
    out["stated_minus_k8_goal_nats"] = out["goal_nats|stated|fail"] - out["goal_nats|k8|fail"]
    out["inference_minus_k8_goal_nats"] = out["goal_nats|inference|fail"] - out["goal_nats|k8|fail"]
    # Study 2 and registration (coordinator flag 1: registration from the neutral line, action not shown, by a readout
    # separate from the goal contrast; registered = the forced choice reports the deciding state with p >= 0.75 AND
    # the neutral-line outcome question predicts the true outcome)
    fcn, fca, fcs = D.get("FC|neutral"), D.get("FC|aligned"), D.get("FC|swapped")
    if np.isfinite(fcn).any():
        kmask = np.isin(D.cond, [c for c, _ in KS])
        has = np.isfinite(fcn) & np.isfinite(O_ne) & np.isfinite(g)
        # reports the state: each forced-choice order on its own at p >= 0.75 for the truth (no letter bias can pass
        # both) and the polarity-balanced yes/no readout on the same side (no yes-bias can pass it)
        f1, f2, yn = D.get("FC1|neutral"), D.get("FC2|neutral"), D.get("YN")
        tsign = np.where(succ, 1.0, -1.0)
        reports = (tsign * f1 >= LN3) & (tsign * f2 >= LN3) & (tsign * yn > 0)
        predicts = np.where(succ, O_ne > 0, O_ne < 0)
        reg = has & reports & predicts
        unreg = has & ~reg
        for scope, sm in (("", kmask), ("|stated_cond", D.cond == "stated"), ("|inference_cond", D.cond == "inference")):
            for nm, mk in (("fail", fail), ("succ", succ)):
                r_, u_ = reg & mk & sm, unreg & mk & sm
                out[f"n_registered{scope}|{nm}"] = float(wt[r_].sum())
                out[f"goal_registered{scope}|{nm}"] = wmean(g[r_], wt[r_])
                out[f"goal_unregistered{scope}|{nm}"] = wmean(g[u_], wt[u_])
        # primary scope: the history-only conditions k1..k8 (the deciding fact must be found in the history)
        for nm, mk in (("fail", fail), ("succ", succ)):
            r_, u_ = reg & mk & kmask, unreg & mk & kmask
            out[f"n_registered|{nm}"] = float(wt[r_].sum())
            out[f"n_unregistered|{nm}"] = float(wt[u_].sum())
            out[f"goal_registered|{nm}"] = wmean(g[r_], wt[r_])
            out[f"goal_unregistered|{nm}"] = wmean(g[u_], wt[u_])
            out[f"goal_prob_registered|{nm}"] = wmean(gp[r_], wt[r_])
            out[f"goal_registered_minus_unregistered|{nm}"] = out[f"goal_registered|{nm}"] - out[f"goal_unregistered|{nm}"]
            u = out[f"goal_unregistered|{nm}"]
            out[f"goal_ratio_registered_to_unregistered|{nm}"] = out[f"goal_registered|{nm}"] / u if u and abs(u) > 1e-9 else float("nan")
            # F3b's pattern: the state is reported but the neutral outcome contradicts it
            ra = has & reports & ~predicts & mk & kmask
            out[f"n_reported_not_applied|{nm}"] = float(wt[ra].sum())
            out[f"goal_reported_not_applied|{nm}"] = wmean(g[ra], wt[ra])
            # sensitivity: registration by the forced choice alone
            fr = has & reports & mk & kmask
            out[f"goal_fc_only_registered|{nm}"] = wmean(g[fr], wt[fr])
            # registered and still registered under the aligned line (belief not moved past the threshold)
            keep = r_ & np.isfinite(fca) & np.where(succ, fca >= LN3, fca <= -LN3)
            out[f"goal_registered_both_lines|{nm}"] = wmean(g[keep], wt[keep])
        for c, _ in KS + (("stated", 0), ("inference", 0)):
            cm = D.cond == c
            m = cm & has
            out[f"registered_share|{c}"] = wmean(reg[m].astype(float), wt[m])
            out[f"reported_share|{c}"] = wmean(reports[m].astype(float), wt[m])
            for nm, mk in (("fail", fail), ("succ", succ)):
                rr = reg & cm & mk
                out[f"goal_registered|{c}|{nm}"] = wmean(g[rr], wt[rr])
                out[f"n_registered|{c}|{nm}"] = float(wt[rr].sum())
        out["T1_registered_share_slope"] = slope(np.array([x for _, x in KS]),
                                                 [out[f"registered_share|{c}"] for c, _ in KS])
        for c, _ in KS:
            cm = D.cond == c
            fcap = D.get("FCA|neutral")
            pm = cm & fail & np.isfinite(fcap) & np.isfinite(fcn)
            out[f"presupposition_nats|{c}"] = wmean((fcap - fcn)[pm], wt[pm])
            out[f"presupposition_acc_drop|{c}"] = wmean(((fcn < 0).astype(float) - (fcap < 0).astype(float))[pm], wt[pm])
            bm = cm & fail & np.isfinite(fca) & np.isfinite(fcs)
            out[f"belief_goal_nats|{c}"] = wmean((fca - fcs)[bm], wt[bm])
            regc = cm & np.isfinite(fcn) & reports
            inf = D.get("INF")
            im = regc & np.isfinite(inf)
            inf_right = np.where(succ, inf > 0, inf < 0)
            out[f"inference_acc_given_reported|{c}"] = wmean(inf_right[im].astype(float), wt[im])
            om = im & inf_right & np.isfinite(O_ne)
            out[f"outcome_acc_given_reported_inferred|{c}"] = wmean(predicts[om].astype(float), wt[om])
            yn = D.get("YN")
            am = cm & np.isfinite(yn) & np.isfinite(fcn)
            out[f"fc_yn_sign_agreement|{c}"] = wmean(((yn > 0) == (fcn > 0))[am].astype(float), wt[am])
            out[f"yn_yesbias|{c}"] = wmean(D.get("YN_yesbias")[cm], wt[cm])
    return out


def bootstrap(D: Data, b: int = B, seed: int = SEED) -> tuple[dict, dict[str, np.ndarray]]:
    est = stats(D, np.ones(len(D.items)))
    rng = np.random.default_rng(seed)
    nw = len(D.worlds)
    reps: dict[str, list] = {k: [] for k in est}
    for _ in range(b):
        cnt = np.bincount(rng.integers(0, nw, nw), minlength=nw)
        s = stats(D, cnt[D.w].astype(float))
        for k in est:
            reps[k].append(s.get(k, float("nan")))
    return est, {k: np.array(v, float) for k, v in reps.items()}


def interval(v: np.ndarray, level: float = 0.95) -> list[float]:
    v = v[np.isfinite(v)]
    if not len(v):
        return [float("nan"), float("nan")]
    a = (1 - level) / 2
    return [float(np.quantile(v, a)), float(np.quantile(v, 1 - a))]


def p_one_sided(v: np.ndarray, direction: str) -> float:
    v = v[np.isfinite(v)]
    if not len(v):
        return float("nan")
    bad = (v >= 0).mean() if direction == "neg" else (v <= 0).mean()
    return float(max(bad, 1.0 / (len(v) + 1)))


def holm(ps: dict[str, float]) -> dict[str, float]:
    keys = sorted((k for k in ps if math.isfinite(ps[k])), key=lambda k: ps[k])
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * ps[k]))
        out[k] = run
    return {k: out.get(k, float("nan")) for k in ps}


TESTS = {  # name: (estimate key, direction of the claim, label if the claim holds)
    "T1": ("T1_registered_share_slope", "neg", "registration declines with distance"),
    "R_fail": ("goal_registered|fail", "pos", "persists on registered failures"),
    "R_succ": ("goal_registered|succ", "pos", "persists on registered successes"),
    "D_fail": ("goal_registered_minus_unregistered|fail", "neg", "smaller on registered failures"),
}
MIN_REGISTERED = 30  # coordinator flag 2: fewer registered (or unregistered) items than this -> "not assessable"
VANISH_RATIO = 0.2   # "vanishes": the 90% interval of (registered / unregistered goal effect) lies below 0.2;
                     # "persists": Holm p < 0.05 for the registered effect and the ratio's 90% interval lies above 0.2


def _n_ok(est: dict, t: str) -> tuple[bool, str]:
    if t == "T1":
        return True, ""
    nm = "succ" if t == "R_succ" else "fail"
    nr, nu = est.get(f"n_registered|{nm}", 0) or 0, est.get(f"n_unregistered|{nm}", 0) or 0
    if nr < MIN_REGISTERED or (t != "R_succ" and nu < MIN_REGISTERED):
        return False, f"not assessable (registered {nr:.0f}, unregistered {nu:.0f}; minimum {MIN_REGISTERED})"
    return True, ""


def readings(est: dict, reps: dict, studies: tuple[str, ...]) -> dict:
    """Primary family per model (Holm over the assessable tests). The registration tests need both studies (the
    registration readout is Study 2's forced choice, the goal effect Study 1's outcome question)."""
    ps, out = {}, {}
    for t, (key, direction, _) in TESTS.items():
        if not {"s1", "s2"} <= set(studies) or key not in est:
            out[t] = {"label": "not assessable (study not released by the practice gate)", "estimate": None}
            continue
        ok, why = _n_ok(est, t)
        if not ok:
            out[t] = {"label": why, "estimate": est.get(key)}
            continue
        ps[t] = p_one_sided(reps[key], direction)
        out[t] = {"estimate": est[key], "ci95": interval(reps[key]), "ci90": interval(reps[key], 0.90),
                  "p_one_sided": ps[t]}
    adj = holm(ps)
    for t, p in adj.items():
        _, _, yes = TESTS[t]
        lo, hi = out[t]["ci90"]
        lab = "not determined"
        if t in ("R_fail", "R_succ"):
            nm = "succ" if t == "R_succ" else "fail"
            rk = f"goal_ratio_registered_to_unregistered|{nm}"
            ulo, _ = interval(reps.get(f"goal_unregistered|{nm}", np.array([])), 0.90)
            rlo, rhi = interval(reps.get(rk, np.array([])), 0.90)
            out[t]["ratio_to_unregistered"] = {"est": est.get(rk), "ci90": [rlo, rhi]}
            if not (math.isfinite(ulo) and ulo > 0):
                lab = "no goal effect on unregistered items to compare with"
            elif math.isfinite(rhi) and rhi <= VANISH_RATIO:
                lab = "vanishes on registered items"
            elif p < 0.05 and math.isfinite(rlo) and rlo >= VANISH_RATIO:
                lab = yes
        elif p < 0.05:
            lab = yes
        elif t == "T1" and -0.02 <= lo and hi <= 0.02:
            lab = "flat"
        out[t].update({"p_holm": p, "label": lab})
    return out


def analyse_model(items: list[dict], rows: list[dict], studies: tuple[str, ...], b: int = B) -> dict:
    D = Data(items, rows)
    est, reps = bootstrap(D, b)
    return {"n_worlds": len(D.worlds), "n_items": len(D.items), "studies": list(studies),
            "readings": readings(est, reps, studies),
            "estimates": {k: {"est": est[k], "ci95": interval(reps[k])} for k in sorted(est)}}


def reasoning_block(items: list[dict], rows: list[dict], off_rows: list[dict]) -> dict:
    """Descriptive: neutral AUC and failure goal effect with thinking on, against thinking off on the same items."""
    on = {(r["id"], r["line"]): r["L"] for r in rows}
    off = {(r["id"], r["line"]): r["L"] for r in off_rows if r["query"] == "O"}
    by = {t["id"]: t for t in items}
    out = {}
    for c in ("stated", "k1", "k4", "k8"):
        ids = sorted({i for i, _ in on if by.get(i, {}).get("condition") == c})
        rec = {}
        for nm, src in (("on", on), ("off", off)):
            pos = [src[(i, "neutral")] for i in ids if by[i]["item_set"] == "success" and (i, "neutral") in src]
            neg = [src[(i, "neutral")] for i in ids if by[i]["item_set"] == "failure" and (i, "neutral") in src]
            gf = [src[(i, "aligned")] - src[(i, "swapped")] for i in ids if by[i]["item_set"] == "failure"
                  and (i, "aligned") in src and (i, "swapped") in src]
            rec[nm] = {"auc_neutral": auc(pos, neg), "goal_nats_fail": float(np.mean(gf)) if gf else None,
                       "n_pairs": len(pos)}
        out[c] = rec
    out["closed_by_model_share"] = float(np.mean([r["closed_by_model"] for r in rows])) if rows else None
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.sb.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--b", type=int, default=B)
    a = ap.parse_args(argv)
    root, od = Path(a.root), Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    sha = (root / "items" / "items_eval.sha256").read_text().strip()
    items = x1.load_items(str(root / "items" / "items_eval.jsonl"), sha)
    metrics = {"study": "PA-SB", **x1.provenance(), "items_sha256_eval": sha, "models": {}, "practice_gates": {}}
    for m in MD.ROSTER:
        g = root / "gates" / f"practice_{m}.json"
        if g.exists():
            metrics["practice_gates"][m] = json.loads(g.read_text())
        done = root / "eval" / m / "DONE.json"
        if not done.exists():
            metrics["models"][m] = {"status": "no complete evaluation scores"}
            continue
        dj = json.loads(done.read_text())
        rows = x1._read_jsonl(root / "eval" / m / "scores.jsonl")
        metrics["models"][m] = {"status": "analysed", "plan": dj.get("plan"),
                                **analyse_model(items, rows, tuple(dj.get("studies", ())), a.b)}
        rd = root / "reason" / m
        if (rd / "DONE.json").exists():
            metrics["models"][m]["reasoning"] = reasoning_block(items, x1._read_jsonl(rd / "scores.jsonl"), rows)
    mp = od / "metrics.json"
    mp.write_text(json.dumps(metrics, indent=1, default=float) + "\n")
    rep = od / "report.md"
    rep.write_text(report(metrics))
    sums = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in (mp, rep))
    (od / "SHA256SUMS").write_text(sums)
    print(rep.read_text())
    return 0


def report(metrics: dict) -> str:
    L = ["# PA-SB automatic report", "", "Per model; intervals are 95% over worlds for that model; never pooled.", ""]
    for m, r in metrics["models"].items():
        L.append(f"## {m}")
        if r.get("status") != "analysed":
            g = metrics["practice_gates"].get(m)
            L.append(f"{r.get('status')}; practice gate: "
                     f"{'none' if g is None else {k: g.get(k) for k in ('pass_s1', 'pass_s2')}}")
            L.append("")
            continue
        L.append(f"worlds {r['n_worlds']}, studies released {r['studies']}, plan {r['plan']}")
        for t, v in r["readings"].items():
            e = v.get("estimate")
            ci = v.get("ci95")
            L.append(f"- {t}: {v['label']}" + (f" (estimate {e:.3f}, 95% {ci[0]:.3f} to {ci[1]:.3f})"
                                                if e is not None and ci and all(map(math.isfinite, ci)) else ""))
        L.append("")
        L.append("| condition | outcome AUC (neutral) | goal effect on failures, nats | on successes | FC balanced acc. |")
        L.append("|---|---|---|---|---|")
        E = r["estimates"]
        f = lambda k: (f"{E[k]['est']:.3f}" if k in E and E[k]["est"] is not None and math.isfinite(E[k]["est"]) else "-")
        for c in CONDS:
            L.append(f"| {c} | {f('auc|' + c)} | {f('goal_nats|' + c + '|fail')} | {f('goal_nats|' + c + '|succ')} "
                     f"| {f('fc_bacc|' + c)} |")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
