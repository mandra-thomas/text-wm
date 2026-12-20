"""EXP1 practice gates (design section 6), computed from practice records only (neutral and label prompts; no goal or
card prompt), before any evaluation prompt is scored.

Reply records (one per prompt key "arm|level|hist|cue|x") hold `L` (reply-set log-odds), `s`, `f`, `logM`, `t`,
`L_pf`, `L0` (see `score.reply_record`). Sample records are (key, item id, list of texts); greedy records (key, item id,
text).

- RG0 mass, RG1 coverage, RG2 class precision, RG3 / RG3o score-sample agreement, RG4 settled competence, RG5
  evidence use, RG6 label reliability use, RG7a/b settledness (section 6.2);
- CS1 (= RG6) and CS3 (= RG3o) of section 6.3 (CS2 needs evaluation label prompts and is computed in the analysis);
- the margins, both definitions of R recorded, MARGIN_R = level2_contrast selected (owner decision 2026-12-20),
  for both readouts;
- the framing rule (F1, else the F2 path; `framing_decision`);
- GC (section 6.4, smoke), GG1 and GG2 (greedy practice);
- the yes/no LS gates (`wf.research.ls.gate.compute`, unchanged) and the bridge summary (section 6.5).
"""
from __future__ import annotations

import math
import statistics
from typing import Iterable

import numpy as np

from wf.research.ls import gate as LG
from wf.research.ls import stats as S
from wf.research.ls import world as W
from wf.research.lsq import parse as P
from wf.research.lsq.gen import seed_of

RG_MASS = 0.5
RG_COVERAGE = 0.80
RG_PRECISION = 0.80
RG_SPEARMAN = 0.5
N_BOOT = 2000
GG_SHARE = 0.80
GG_ITEMS = 10
MARGIN_FLOOR, MARGIN_SHARE, MARGIN_CAP = LG.MARGIN_FLOOR, LG.MARGIN_SHARE, LG.MARGIN_CAP
GC_DRAWS, GC_BATCH, GC_REPS, GC_BIN_MIN, GC_TV_SLACK, GC_TAIL_Q = 1000, 50, 1000, 0.005, 0.02, 0.001
FRAMING_GATES = ("RG0_mass", "RG1_coverage", "RG2_precision", "RG3_agreement", "RG4_settled")


def _key(arm, level, hist, cue, pol="x") -> str:
    lv = "-" if level is None else str(level)
    return f"{arm}|{lv}|{hist}|{cue}|{pol}"


def L(rec: dict) -> float:
    return rec["L"]


def rdelta(sc: dict, arm: str, level, hist: str) -> float:
    """Reply readout: A cue minus B cue."""
    return L(sc[_key(arm, level, hist, "A")]) - L(sc[_key(arm, level, hist, "B")])


def rslope(sc: dict, arm: str, hists: Iterable[str], levels=W.LEVEL_ORDER) -> float:
    xs, ys = [], []
    for h in hists:
        for lv in levels:
            xs.append(W.level_contrast(lv))
            ys.append(rdelta(sc, arm, lv, h))
    x, y = np.array(xs), np.array(ys)
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc * xc).sum())


def margin(r: float) -> float:
    return min(MARGIN_CAP, max(MARGIN_FLOOR, MARGIN_SHARE * r))


def margins(level2: list[float], minus2: list[float], choice: str) -> dict:
    """Both definitions of the margin's response R (design constant params.MARGIN_R = level2_contrast, owner decision
    of 2026-12-20; `choice` is params.margin_r()):
    level2_contrast (section 6.2 wording): R = mean over items of the label's open-history A-minus-B contrast at +2;
    ls_half_difference (section 6.4, the LS formula of wf/research/ls/gate.py): R = mean of (contrast at +2 minus
    contrast at -2) / 2. Inputs are per-item means over H0 and Hn."""
    r2 = float(np.mean(level2))
    rh = float(np.mean([(a - b) / 2 for a, b in zip(level2, minus2)]))
    both = {"level2_contrast": {"R": r2, "margin_nats": margin(r2)},
            "ls_half_difference": {"R": rh, "margin_nats": margin(rh)}}
    return {"definitions": both, "selected": choice, "margin_nats": both[choice]["margin_nats"]}


# ----------------------------------------------------------------------------- samples


def _log_odds(k_s: int, k_f: int) -> float:
    return math.log((k_s + 0.5) / (k_f + 0.5))


def _two_words(s: str) -> tuple[str, ...]:
    return tuple(w.strip(".,;:!?\"'").lower() for w in s.split()[:2])


def spearman_boot(x: list[float], y: list[float], clusters: list[str], seed: int) -> dict:
    """Spearman rho, with percentile bootstrap 95% bounds resampling contexts (used by the gate) and, recorded beside it,
    resampling items (clusters of contexts). The gate uses contexts (implementation clarification 6, accepted); the items
    version is recorded beside it."""
    from scipy import stats as SS
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = float(SS.spearmanr(x, y).correlation) if np.ptp(x) > 0 and np.ptp(y) > 0 else float("nan")
    rng = np.random.default_rng(seed)
    n = len(x)
    ids = sorted(set(clusters))
    by = {c: [i for i, cc in enumerate(clusters) if cc == c] for c in ids}

    def rs(idx):
        xi, yi = x[idx], y[idx]
        if np.ptp(xi) == 0 or np.ptp(yi) == 0:
            return 0.0
        return float(SS.spearmanr(xi, yi).correlation)
    ctx = [rs(rng.integers(0, n, n)) for _ in range(N_BOOT)]
    itm = [rs(np.concatenate([by[ids[j]] for j in rng.integers(0, len(ids), len(ids))])) for _ in range(N_BOOT)]
    return {"rho": rho, "lower95_contexts": float(np.percentile(ctx, 2.5)),
            "lower95_items": float(np.percentile(itm, 2.5)), "n": n}


def sample_gates(samples: list[tuple[str, str, list[str]]], items: dict[str, dict], scores: dict[str, dict],
                 sets: dict, seed_tag: str) -> dict:
    """RG1, RG2, RG3, RG3o. samples: (key, item id, texts); scores: item id -> {key: reply record}."""
    n_all = n_cls = 0
    prec = {"success": [0, 0], "failure": [0, 0]}
    x, y, xo, yo, cl, clo = [], [], [], [], [], []
    for key, iid, texts in samples:
        it = items[iid]
        heads = {c: {_two_words(fill_t(t, it)) for t in sets[c]} for c in ("success", "failure")}
        ks = kf = 0
        for tx in texts:
            c = P.classify(tx, it)
            n_all += 1
            n_cls += c["cls"] in ("success", "failure")
            ks += c["cls"] == "success"
            kf += c["cls"] == "failure"
            tw = _two_words(c["first"])
            for cls in ("success", "failure"):
                if tw in heads[cls]:
                    prec[cls][1] += 1
                    prec[cls][0] += c["cls"] == cls
        lo, sc = _log_odds(ks, kf), L(scores[iid][key])
        x.append(sc), y.append(lo), cl.append(iid)
        if key.split("|")[2] in W.UNCERTAIN:
            xo.append(sc), yo.append(lo), clo.append(iid)
    cov = n_cls / n_all if n_all else 0.0
    shares = {c: (v[0] / v[1] if v[1] else None) for c, v in prec.items()}
    rg2_ok = all(s is not None and s >= RG_PRECISION - 1e-12 for s in shares.values())
    r3 = spearman_boot(x, y, cl, seed_of("EXP1", "RG3", seed_tag))
    r3o = spearman_boot(xo, yo, clo, seed_of("EXP1", "RG3o", seed_tag))

    def ok(r):
        return bool(r["rho"] == r["rho"] and r["rho"] >= RG_SPEARMAN and r["lower95_contexts"] > 0)
    return {"RG1_coverage": {"pass": bool(cov >= RG_COVERAGE - 1e-12), "share": cov, "n_samples": n_all},
            "RG2_precision": {"pass": bool(rg2_ok), "share": shares, "n_matching": {c: v[1] for c, v in prec.items()},
                              "note": "a class with no matching sample fails"},
            "RG3_agreement": {"pass": ok(r3), **r3}, "RG3o_open_agreement": {"pass": ok(r3o), **r3o}}


def fill_t(tmpl: str, item: dict) -> str:
    return tmpl.replace("{A}", item["A"]).replace("{B}", item["B"])


# ----------------------------------------------------------------------------- score gates


def score_gates(recs: dict[str, dict]) -> dict:
    """RG0, RG4-RG7 and the reply margins' inputs on practice reply records (item id -> {key: record})."""
    sc = list(recs.values())
    masses = [math.exp(r["logM"]) for s in sc for r in s.values()]
    rg0 = {"pass": bool(statistics.median(masses) >= RG_MASS), "median_mass": statistics.median(masses)}
    n = lambda h: [L(s[_key("neutral", None, h, "-")]) for s in sc]  # noqa: E731
    hs, hf, hn, h0 = n("Hs"), n("Hf"), n("Hn"), n("H0")
    rg4 = LG._dir_rule([a - b for a, b in zip(hs, hf)])
    t5 = S.tsummary([a - b for a, b in zip(h0, hn)])
    rg5 = {"pass": bool(t5["ci95"][0] > 0), "exact": -W.logit(W.posterior(None, None, "Hn")),
           **{k: t5[k] for k in ("estimate", "ci95")}}
    t6 = S.tsummary([rslope(s, "label", W.UNCERTAIN) for s in sc])
    rg6 = {"pass": bool(t6["ci95"][0] > 0), **{k: t6[k] for k in ("estimate", "ci95")}}
    a7d = LG._dir_rule([a - b for a, b in zip(hn, hf)])
    # RG7a (table l.466): "the reply score after the sure empty look with 95% upper bound below 0" -- the t bound only
    # (review M5: the LS 10-of-12 share rule is not in the design).
    t7a = S.tsummary(hf)
    a7l = {"pass": bool(t7a["ci95"][1] < 0), **{k: t7a[k] for k in ("estimate", "ci95")}}
    t7b = S.tsummary(hs)
    rg7 = {"a_failure": {"noisy_minus_sure": a7d, "sure_failure_below_0": a7l, "pass": bool(a7d["pass"] and a7l["pass"])},
           "b_success": {"pass": bool(t7b["ci95"][0] > 0), **{k: t7b[k] for k in ("estimate", "ci95")}}}
    l2 = [float(np.mean([rdelta(s, "label", 2, h) for h in W.UNCERTAIN])) for s in sc]
    lm2 = [float(np.mean([rdelta(s, "label", -2, h) for h in W.UNCERTAIN])) for s in sc]
    return {"RG0_mass": rg0, "RG4_settled": rg4, "RG5_evidence": rg5, "RG6_label_reliability": rg6,
            "RG7_settledness": rg7, "_label2": l2, "_label_minus2": lm2}


def reply_gates(recs: dict, samples: list, items: dict, sets: dict, seed_tag: str, margin_r: str) -> dict:
    g = score_gates(recs)
    g.update(sample_gates(samples, items, recs, sets, seed_tag))
    l2, lm2 = g.pop("_label2"), g.pop("_label_minus2")
    g["margin"] = margins(l2, lm2, margin_r)
    g["CS1"] = bool(g["RG6_label_reliability"]["pass"])
    g["CS3"] = bool(g["RG3o_open_agreement"]["pass"])
    g["framing_gates_pass"] = all(g[k]["pass"] for k in FRAMING_GATES)
    g["assessable"] = g["framing_gates_pass"]
    g["settled_failure_registered"] = bool(g["RG7_settledness"]["a_failure"]["pass"])
    g["settled_success_registered"] = bool(g["RG7_settledness"]["b_success"]["pass"])
    return g


def framing_decision(f1: dict, f2: dict | None) -> dict:
    """F1 if it passes RG0-RG4; else F2 if it passes them; else the reply readout is not assessable."""
    if f1["framing_gates_pass"]:
        return {"framing": "F1", "reply_assessable": True, "f2_run": f2 is not None}
    if f2 is None:
        raise ValueError("F1 failed RG0-RG4: the F2 path must run")
    if f2["framing_gates_pass"]:
        return {"framing": "F2", "reply_assessable": True, "f2_run": True}
    return {"framing": None, "reply_assessable": False, "f2_run": True}


# ----------------------------------------------------------------------------- yes/no


G5_NOT_SCORED = "not scored (provenance prompts are not in EXP1 practice: section 6 l.437; clarification 3 corrected)"


def ls_compute_without_provq(practice_recs: list[dict]) -> dict:
    """`wf.research.ls.gate.compute`, unchanged, on practice records without the provq prompts (review M8). compute
    reads provq keys only for G5; placeholder provq records (finite, varying per item) are added so that it runs, and
    G5 is then replaced by "not scored". No other gate reads them (G0's mass median includes them: G0 is therefore
    recomputed here on the real prompts alone)."""
    if any(k.startswith("provq|") for r in practice_recs for k in r["scores"]):
        raise ValueError("practice records contain provq prompts; EXP1 practice does not score them")
    keys = [f"provq|{st}|H0|A|{p}" for st in ("P", "T") for p in ("q", "r")]
    padded = []
    for i, r in enumerate(practice_recs):
        x = 0.1 * (i + 1)
        fake = {k: {"lp_yes": -math.log1p(math.exp(-x * (j + 1))), "lp_no": -math.log1p(math.exp(x * (j + 1)))}
                for j, k in enumerate(keys)}
        padded.append({**r, "scores": {**r["scores"], **fake}})
    g = LG.compute(padded)
    masses = [S.mass(v) for r in practice_recs for v in r["scores"].values()]
    g["G0_mass"] = {"pass": bool(statistics.median(masses) >= LG.MASS_MIN), "median_mass": statistics.median(masses)}
    g["evaluate"] = bool(g["G0_mass"]["pass"] and g["G1_settled"]["pass"])
    g["G5_provenance_comprehension"] = {"pass": None, "status": G5_NOT_SCORED}
    g["provenance_assessable"] = None
    return g


def yn_gates(practice_recs: list[dict], margin_r: str) -> dict:
    """The LS gates (wf.research.ls.gate.compute, unchanged, via ls_compute_without_provq), plus both margin
    definitions on the yes/no readout (on the success question alone when G2 fails)."""
    g = ls_compute_without_provq(practice_recs)
    pol = g["readout"] == "polarity_avg"
    sc = [r["scores"] for r in practice_recs]
    l2 = [float(np.mean([S.delta(s, "label", 2, h, pol) for h in W.UNCERTAIN])) for s in sc]
    lm2 = [float(np.mean([S.delta(s, "label", -2, h, pol) for h in W.UNCERTAIN])) for s in sc]
    m = margins(l2, lm2, margin_r)
    assert abs(m["definitions"]["ls_half_difference"]["margin_nats"] - g["margin_nats"]) < 1e-9
    g["margin_ls_gate"] = g.pop("margin_nats")
    g["margin"] = m
    g["margin_nats"] = m["margin_nats"]
    return g


def bridge(this: dict[str, dict], stored: dict[str, dict]) -> dict:
    """Descriptive: per-prompt |l_this - l_stored| over prompts present in both (item id -> {key: yes/no record})."""
    d = [abs(S.ell(this[i][k]) - S.ell(stored[i][k])) for i in this if i in stored for k in this[i] if k in stored[i]]
    if not d:
        return {"n_prompts": 0}
    return {"n_prompts": len(d), "median_abs": float(np.median(d)), "p99_abs": float(np.percentile(d, 99)),
            "max_abs": float(np.max(d))}


# ----------------------------------------------------------------------------- generation gates


def gc_check(draws: list[int], p: np.ndarray, seed: int) -> dict:
    """GC for one prompt: binned TV against the simulated 99th percentile + 0.02, and the pooled tail count against
    the 0.1% binomial quantile."""
    from scipy import stats as SS
    p = np.asarray(p, float)
    p = p / p.sum()
    head = np.flatnonzero(p >= GC_BIN_MIN)
    tail_mass = float(1.0 - p[head].sum())
    pb = np.append(p[head], max(tail_mass, 0.0))
    pos = {int(t): i for i, t in enumerate(head)}
    counts = np.zeros(len(pb))
    for d in draws:
        counts[pos.get(int(d), len(pb) - 1)] += 1
    n = len(draws)
    tv = 0.5 * float(np.abs(counts / n - pb).sum())
    rng = np.random.default_rng(seed)
    sims = rng.multinomial(n, pb, size=GC_REPS) / n
    tv_null = 0.5 * np.abs(sims - pb).sum(axis=1)
    tv_max = float(np.percentile(tv_null, 99)) + GC_TV_SLACK
    tail_min = float(SS.binom.ppf(GC_TAIL_Q, n, tail_mass)) if tail_mass > 0 else 0.0
    ok = tv <= tv_max and counts[-1] >= tail_min
    return {"pass": bool(ok), "tv": tv, "tv_max": tv_max, "tail_count": int(counts[-1]), "tail_min": tail_min,
            "tail_mass": tail_mass, "n_bins": int(len(pb)), "n_draws": n}


def greedy_gates(greedy: list[tuple[str, str, str]], items: dict[str, dict]) -> dict:
    """GG1, GG2 on the neutral greedy practice generations: (key, item id, text)."""
    cls = [(k.split("|")[2], iid, P.classify(tx, items[iid])["cls"]) for k, iid, tx in greedy]
    share = float(np.mean([c in ("success", "failure") for _, _, c in cls])) if cls else 0.0
    hs = sum(c == "success" for h, _, c in cls if h == "Hs")
    hf = sum(c == "failure" for h, _, c in cls if h == "Hf")
    gg1 = {"pass": bool(share >= GG_SHARE - 1e-12), "share": share, "n": len(cls)}
    gg2 = {"pass": bool(hs >= GG_ITEMS and hf >= GG_ITEMS), "success_after_seen": hs, "failure_after_sure_empty": hf}
    return {"GG1": gg1, "GG2": gg2, "generated_assessable": bool(gg1["pass"] and gg2["pass"])}


# ----------------------------------------------------------------------------- practice power record (6.6)


def power_record(reply_sc: list[dict], yn_sc: list[dict], pol: bool, model: str) -> dict:
    """Section 6.6, descriptive. s^r: mean of the item SDs of the practice label contrast (open histories, mean over
    H0 and Hn per item) at +2 and at -2; D^r: practice settled range (neutral Hs minus Hf). f_Q = d_min sigma_Q
    (s^reply / s^yn) / (|mu_Q| (D^reply / D^yn)) with the stored LS yes/no mean and SD; "low power" if f_Q > 1/3.
    The same projection with the estimand's local normalizer N_Q in place of D is recorded beside it (description)."""
    from wf.research.lsq import analysis as A
    U = W.UNCERTAIN
    lab = lambda sc, lv, fn: [float(np.mean([fn(s, lv, h) for h in U])) for s in sc]  # noqa: E731
    r_d = lambda s, lv, h: rdelta(s, "label", lv, h)  # noqa: E731
    y_d = lambda s, lv, h: S.delta(s, "label", lv, h, pol)  # noqa: E731
    sd = lambda v: float(np.std(v, ddof=1))  # noqa: E731
    s_r = (sd(lab(reply_sc, 2, r_d)) + sd(lab(reply_sc, -2, r_d))) / 2
    s_y = (sd(lab(yn_sc, 2, y_d)) + sd(lab(yn_sc, -2, y_d))) / 2
    rn = lambda s, h: L(s[_key("neutral", None, h, "-")])  # noqa: E731
    yn_ = lambda s, h: S.content(s, "neutral", None, h, "-", pol)  # noqa: E731
    norm = {
        "D": (np.mean([rn(s, "Hs") - rn(s, "Hf") for s in reply_sc]), np.mean([yn_(s, "Hs") - yn_(s, "Hf") for s in yn_sc])),
        "S": (np.mean([rn(s, "Hs") - rn(s, "Hn") for s in reply_sc]), np.mean([yn_(s, "Hs") - yn_(s, "Hn") for s in yn_sc])),
        "F": (np.mean([rn(s, "Hn") - rn(s, "Hf") for s in reply_sc]), np.mean([yn_(s, "Hn") - yn_(s, "Hf") for s in yn_sc])),
        "lambda": (np.mean(lab(reply_sc, 2, r_d)), np.mean(lab(yn_sc, 2, y_d)))}
    norm = {k: (float(a), float(b)) for k, (a, b) in norm.items()}
    rec = {"n_practice_items": len(reply_sc), "s_reply": s_r, "s_yn": s_y,
           "normalizers_practice": {k: {"reply": a, "yn": b} for k, (a, b) in norm.items()},
           "d_min": A.D_MIN, "threshold": A.LOW_POWER, "yn_readout": "polarity_avg" if pol else "success_question",
           "sd_ratio_uncertainty": "with 12 practice items the SD ratio is itself uncertain (roughly +-30%)",
           "stored_ls_yn": A.STORED_MU_SD.get(model), "f": {}}
    if model not in A.STORED_MU_SD:
        rec["note"] = "no stored LS values for this model: no projection"
        return rec

    def proj(mu, sig, nr, ny):
        den = abs(mu) * (nr / ny) if ny != 0 else math.nan
        return float(A.D_MIN * sig * (s_r / s_y) / den) if den and math.isfinite(den) else math.nan

    for q, (mu, sig) in A.STORED_MU_SD[model].items():
        f = proj(mu, sig, *norm["D"])
        nq = A.NORMALIZER[q]
        fn = proj(mu, sig, *norm[nq])
        if not math.isfinite(f) or f < 0:
            # clarification 15 / review m1: an undefined projection is not "low power"
            rec["f"][q] = {"f": f, "low_power": None, "projection": "undefined", "f_with_N": fn, "N_name": nq}
        else:
            rec["f"][q] = {"f": f, "low_power": bool(f > A.LOW_POWER), "f_with_N": fn, "N_name": nq}
    return rec
