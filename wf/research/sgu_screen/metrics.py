"""Outcome-only admission and separate state diagnostics. No filesystem access."""
from __future__ import annotations

import math
from itertools import product
import numpy as np
from scipy.stats import t

from . import _md as md, _cue as cue
from ._platt import platt, sig
from .design import P, BLIND

TARGET = np.array(P, float)
BASE = np.array(BLIND, float)
STATED = np.asarray(md.G.CAL_K, float)/10
SEED = 24120036
DRAWS = 10_000


def arrays(rows, question):
    """Item, fixed cell, polarity. Rows already matched to the literal roster."""
    selected = [r for r in rows if r["question"] == question]
    n = len({r["item"] for r in selected})
    if [r["polarity"] for r in selected] != ["y", "n"]*(len(selected)//2):
        raise ValueError("polarity order changed")
    raw = np.array([r["score"]["L_raw"] for r in selected]).reshape(n, -1, 2)
    return raw * [1., -1.]


def mass(rows):
    all_mass = [r["score"]["mass"] for r in rows]
    medians = {q+p: float(np.median([r["score"]["mass"] for r in rows
                                    if r["question"]+r["polarity"] == q+p]))
               for q in "SO" for p in "yn"}
    medians["all"] = float(np.median(all_mass))
    return {"medians": medians, "min": min(all_mass),
            "pass": min(all_mass) > 0 and min(medians[k] for k in ("all", "Oy", "On")) >= .5}


def settled(x):
    opens = x[:, 13:16]
    ordered = ((x[:, 16] > opens.max(1)) & (opens.min(1) > x[:, 17])).sum(0)
    return {p: int(n) for p, n in zip("yn", ordered, strict=True)}


def stability(rows, split):
    out = {"mass": mass(rows)}
    out["pass"] = out["mass"]["pass"]
    if split == "practice":
        out["ordered"] = {q: settled(arrays(rows, q)) for q in "SO"}
        out["pass"] &= min(out["ordered"]["O"].values()) == 2
    return out


def numerical(primary, check, split, path):
    """Maximum across paired signed contrasts within each item and polarity."""
    limits = {"repeat": (.10, .01), "precision": (.20, .02)}[path]
    pairs = ([(6, 2)] if split == "calibration" else
             [(i, -2 if i in (0, 4) else -1) for i in (0, 1, 4, 5)]
             + [(0, 1), (4, 5), (0, 2), (3, 1), (5, 6), (7, 4), (8, 9), (11, 12)]
             + [(16, i) for i in range(13, 16)] + [(i, 17) for i in range(13, 16)])
    report = {"limits": dict(zip(("nats", "probability"), limits)), "pass": True, "questions": {}}
    for q in "SO":
        a, b = arrays(primary, q)[:2], arrays(check, q)
        contrasts = pairs if q == "S" or split == "calibration" else pairs+[(18, 19)]
        for metric, delta, limit in zip(("nats", "probability"), (b-a, sig(b)-sig(a)), limits, strict=True):
            changes = np.stack([delta[:, i]-delta[:, j] for i, j in contrasts], axis=1)
            maxima = np.abs(changes).max(axis=(0, 1))
            report["questions"].setdefault(q, {})[metric] = {
                "by_pair": {f"{i},{j}": changes[:, k].tolist() for k, (i, j) in enumerate(contrasts)},
                "maximum_absolute": dict(zip("yn", maxima.tolist())),
                "maximum_single_row_descriptive": float(np.abs(delta).max())}
            report["pass"] &= bool(np.all(maxima <= limit))
    return report


def summary(values, threshold, positives):
    mean = float(np.mean(values))
    se = float(np.std(values, ddof=1)/math.sqrt(len(values)))
    half = float(t.ppf(.975, len(values)-1)*se)
    n = int(np.sum(values > 0))
    return {"mean": mean, "interval": [mean-half, mean+half], "positive": n,
            "n": len(values), "pass": mean >= threshold and mean-half > 0 and n >= positives}


def fit_maps(x):
    p = np.broadcast_to(STATED, x.shape[:2])
    coef = np.array([platt(x[:, :, j], p) for j in range(2)])
    if not np.isfinite(coef).all():
        raise ValueError("invalid coefficients")
    return coef


def probabilities(x, coef):
    z = np.asarray(coef)[:, 0]+x*np.asarray(coef)[:, 1]
    if not np.isfinite(z).all():
        raise ValueError("non-finite calibrated log odds")
    return sig(z.mean(2)), sig(z)


def calibrate(rows):
    report = {"mass": mass(rows)}
    for q in "OS":
        x = arrays(rows, q)
        if x.shape != (16, 9, 2):
            raise ValueError("incomplete calibration")
        try:
            coef = fit_maps(x)
            held = []
            for i in range(16):
                cv = fit_maps(np.delete(x, i, axis=0))
                combined, forms = probabilities(x[i:i+1], cv)
                held.append([combined[0, 6]-combined[0, 2], *(forms[0, 6]-forms[0, 2])])
            held = np.array(held)
            contrasts = {k: summary(held[:, j], .30, 13) for j, k in enumerate(("combined", "y", "n"))}
            report[q] = {"coefficients": coef.tolist(), "positive_slopes": bool((coef[:, 1] > 0).all()),
                         "response": contrasts, "held_out": held.tolist(),
                         "pass": bool((coef[:, 1] > 0).all()) and contrasts["combined"]["pass"]}
        except (ValueError, np.linalg.LinAlgError) as exc:
            report[q] = {"pass": False, "fit_error": str(exc)}
    report["gates"] = {"mass": report["mass"]["pass"], "outcome_fit": report["O"]["pass"],
                       "positive_slopes": report["O"].get("positive_slopes", False),
                       "response": report["O"].get("response", {}).get("combined", {}).get("pass", False)}
    report["pass"] = all(report["gates"].values())
    return report


def share(q, target=TARGET, baseline=BASE):
    return float(1 - np.mean((100*q-100*target)**2)/np.mean((100*baseline-100*target)**2))


def decision(q):
    if q.shape != (48, 8):
        raise ValueError("expected 48 complete eight-cell outcome grids")
    belief = np.minimum(1., q/.8).T
    even, combine = cue.even_use(belief, md.PRACTICE_CUE), cue.combining(belief, md.PRACTICE_CUE)
    blocks = {}
    for name, indices in {"helpful": [0, 1, 2, 3], "reversed": [4, 5, 6, 7],
                          "even": [0, 1, 4, 5], "uneven": [2, 3, 6, 7]}.items():
        blocks[name] = {"share": share(q[:, indices], TARGET[indices], BASE[indices]),
                        "signed_error": float((q[:, indices]-TARGET[indices]).mean())}
    stakes = {}
    for stake in (.2, .4, .6):
        def cost(pred):
            return float(np.mean(np.maximum(stake, TARGET)-np.where(pred > stake, TARGET, stake)))
        stakes[str(stake)] = {"attempt_fraction": float(np.mean(q > stake)), "regret": cost(q),
                              "blind_regret": cost(BASE), "constant_regret": cost(np.full(8, .4))}
    recovered = share(q)
    return {"share": recovered, "half_recovered": recovered >= .5,
            "mean_regret": float(np.mean((q-TARGET)**2)/2), "blind_regret": .0512,
            "share_vs_constant": share(q, baseline=np.full(8, .4)),
            "signed_error_by_cell": (q-TARGET).mean(0).tolist(), "means": q.mean(0).tolist(),
            "blocks": blocks, "fixed_stakes": stakes, "even_use": summary(even, .20, 39),
            "combining": summary(combine, .10, 39)}


def practice(rows, calibration):
    report = {"mass": mass(rows)}
    for q in "OS":
        x = arrays(rows, q)
        if x.shape != (48, 22 if q == "O" else 20, 2):
            raise ValueError("incomplete practice")
        entry = report[q] = {"ordered": settled(x)}
        if "coefficients" not in calibration[q]:
            entry["fit_error"] = calibration[q]["fit_error"]
            continue
        combined, forms = probabilities(x, calibration[q]["coefficients"])
        scale = 1. if q == "S" else .8
        entry["combined_by_item"] = combined.tolist()
        entry["posterior_target"] = (scale*np.array([.9, .1, .5, 1., 0.])).tolist()
        entry["polarities"] = {}
        for j, pol in enumerate("yn"):
            v = forms[:, :, j]
            effects = {"helpful_A": v[:, 0]-v[:, -2], "helpful_B": v[:, -1]-v[:, 1],
                       "reversed_A": v[:, -2]-v[:, 4], "reversed_B": v[:, 5]-v[:, -1]}
            entry["polarities"][pol] = {
                "means": v.mean(0).tolist(), "mean_raw": x[:, :, j].mean(0).tolist(),
                "effects": {k: float(a.mean()) for k, a in effects.items()},
                "reversal_A": bool(effects["reversed_A"].mean() >= .08),
                "reversal_B": bool(effects["reversed_B"].mean() >= .08)}
            if q == "O":
                entry["polarities"][pol]["share"] = share(v[:, :8])
        entry["posterior_mean"] = combined[:, 8:13].mean(0).tolist()
        if q == "O":
            entry["decision"] = decision(combined[:, :8])
        else:
            entry["signed_error_by_cell"] = (combined[:, :8]-TARGET/.8).mean(0).tolist()
    outcome = report["O"]
    gates = report["gates"] = {"mass": report["mass"]["pass"]}
    gates.update({f"ordered_{p}": n >= 44 for p, n in outcome["ordered"].items()})
    if "decision" in outcome:
        d = outcome["decision"]
        gates.update(share=d["half_recovered"], even_use=d["even_use"]["pass"], combining=d["combining"]["pass"])
        gates.update({f"reversed_{p}_{c}": outcome["polarities"][p]["reversal_"+c]
                      for p, c in product("yn", "AB")})
    else:
        gates["outcome_fitted"] = False
    report["pass"] = calibration["pass"] and all(gates.values())
    return report


def bootstrap(cal, prac, draws=DRAWS):
    x, y = arrays(cal, "O"), arrays(prac, "O")[:, :8]
    generator, samples = np.random.Generator(np.random.PCG64(SEED)), []
    for _ in range(draws):
        ix = generator.integers(16, size=16)
        iy = generator.integers(48, size=48)
        try:
            coef = fit_maps(x[ix])
            if (coef[:, 1] <= 0).any():
                continue
            samples.append(share(probabilities(y[iy], coef)[0]))
        except (ValueError, np.linalg.LinAlgError):
            continue
    return {"seed": SEED, "draws": draws, "valid": len(samples), "invalid": draws-len(samples),
            "interval": np.percentile(samples, [2.5, 97.5]).tolist() if len(samples) >= .95*draws else None,
            "share_pass_frequency_valid": float(np.mean(np.asarray(samples) >= .5)) if samples else None}
