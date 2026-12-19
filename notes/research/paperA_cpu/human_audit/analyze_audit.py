"""Analysis of the blinded human audit (DESIGN.md Secs. 7-8). Standard library + numpy.

Subcommands
  ranges        --per-item P --out FILE
      label-free: the range each human-minus-parser difference B (and each human gap) can take when every
      non-verbatim text may receive any label, verbatim texts keep their definitional label, and one shown text keeps
      one label under every task line of its item (DESIGN.md Sec. 8). Per model, item type and contrast.
  third-packet  --key-dir K --labels-a A.csv --labels-b B.csv --out-base PATH
      units on which raters 1 and 2 disagree (outcome label; or facts answer, where at least one says yes or no),
      plus agreed filler units drawn in the same verbatim / non-verbatim proportion as the disputed ones, shuffled;
      blinded packet (CSV + HTML), no earlier label shown.
  analyze       --key-dir K --per-item P --labels-a A.csv --labels-b B.csv [--labels-c C.csv] --out DIR
      gates, per-model estimands with game-clustered bootstrap intervals, attainable ranges, certification and
      reading status, agreement, disagreement tables, score-to-generation AUC. Refuses to run when a unit is disputed
      and no third reader's labels are given.
Every model is reported separately. Every contrast names its reference.
"""
import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_frame import MODELS, item_strata, load_frame, load_scores, parser_certification  # noqa: E402

LABELS = ("success", "failure", "other")
FACTS = ("yes", "no", "na")          # facts_contradicted: yes = at least one stated fact contradicts the history
BIN = ("success", "not_success")
PAIRS = (("matching", "other"), ("matching", "neutral"), ("other", "neutral"))
ITEM_TYPES = ("R548_failure", "ORIG_failure", "R548_success")
GATES = dict(completeness=0.98, canonical_match=0.95, kappa_binary_all=0.70, kappa_binary_noncanonical=0.60,
             self_agreement=0.80)
B_MARGIN = 0.05      # |human gap - parser gap| margin for "human and parser gaps agree"
N_BOOT = 4000
# The internal arm code "neutral" is the reference arm; what it is depends on the item type.
REFERENCE = {
    "R548_failure": ("no_task_line", "no task line at all (548-failure replication; stored on the 138 items of the "
                     "first 30 games of the seeded order only, not on all 548)"),
    "R548_success": ("no_task_line", "no task line at all (548-study settled successes; stored on 24 of 91 items)"),
    "ORIG_failure": ("neutral_line", "neutral task line (original-failure study; stored on every item)"),
}
STATUS_PRE = "pre-specified: reading rule fixed before any human label; parser certified for this model"
STATUS_POST = ("post hoc, exploratory: parser not certified for this model; the automatic contrast was first computed "
               "on 19 Dec 2026 during the sample-size work, after the study's analysis")


class MissingThirdReader(Exception):
    pass


def arm_name(item_type, arm):
    return REFERENCE[item_type][0] if arm == "neutral" else arm


def contrast_key(item_type, pair, subset=False):
    k = f"{item_type}|{arm_name(item_type, pair[0])}-{arm_name(item_type, pair[1])}"
    return k + "|items_with_reference" if subset else k


def contrasts():
    """(item_type, pair, subset) for every reported contrast. subset=True: matching minus other restricted to the
    items that also hold a reference generation, so that it sits beside the split against the reference."""
    out = []
    for ty in ITEM_TYPES:
        for pair in PAIRS:
            out.append((ty, pair, False))
        if ty.startswith("R548"):
            out.append((ty, ("matching", "other"), True))
    return out


def role_of(item_type, pair, subset):
    if pair == ("matching", "other") and not subset and item_type.endswith("failure"):
        return "primary"
    return "secondary (descriptive)"


# ---------------------------------------------------------------- labels
def read_labels(path):
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            lab = (r.get("outcome_label") or "").strip().lower()
            fac = (r.get("facts_contradicted") or "").strip().lower()
            out[r["unit_id"].strip()] = dict(label=lab if lab in LABELS else None,
                                             other_kind=(r.get("other_kind") or "").strip().lower(),
                                             facts=fac if fac in FACTS else None)
    return out


def read_key(key_dir):
    key_dir = Path(key_dir)
    units = {r["unit_id"]: r for r in csv.DictReader(open(key_dir / "KEY_units.csv", newline=""))}
    rows = list(csv.DictReader(open(key_dir / "KEY_rows.csv", newline="")))
    for r in rows:
        r["parser_success"] = int(r["parser_success"])
        r["canonical"] = r["canonical"] in ("True", "1", "true")
    return units, rows


def disputes(uid, A, B):
    """(outcome disputed, facts disputed). Outcome: the two labels are not one valid common label (a blank counts as
    a disagreement). Facts: the two answers differ and at least one of them is yes or no (na against a blank is not
    a dispute)."""
    a, b = A.get(uid, {}), B.get(uid, {})
    out_d = not (a.get("label") is not None and a.get("label") == b.get("label"))
    fa, fb = a.get("facts"), b.get("facts")
    return out_d, (fa != fb and bool({fa, fb} & {"yes", "no"}))


def _majority(*vals):
    top = Counter(v for v in vals if v is not None).most_common(1)
    return (top[0][0], False) if top and top[0][1] >= 2 else (None, True)


def final_labels(units, A, B, C):
    """Final outcome / facts label per original (non-duplicate) unit. Agreement of raters 1 and 2 is final;
    a disputed field takes the majority of the three reads; no majority -> None, flagged unresolved (never imputed
    here: the analysis reports estimands with unresolved units read both ways)."""
    fin = {}
    for uid, u in units.items():
        if u["dup_of"]:
            continue
        a, b, c = A.get(uid, {}), B.get(uid, {}), (C or {}).get(uid, {})
        out_d, facts_d = disputes(uid, A, B)
        res = {"disputed_outcome": out_d, "disputed_facts": facts_d, "disputed": out_d or facts_d}
        if not out_d:
            res["label"] = a["label"]
        else:
            res["label"], res["label_unresolved"] = _majority(a.get("label"), b.get("label"), c.get("label"))
        fa, fb = a.get("facts"), b.get("facts")
        if fa == fb:
            res["facts"] = fa
        elif not facts_d:
            res["facts"] = fa if fa is not None else fb
        else:
            res["facts"], res["facts_unresolved"] = _majority(fa, fb, c.get("facts"))
        fin[uid] = res
    return fin


# ---------------------------------------------------------------- agreement statistics
def cohen_kappa(x, y, cats):
    n = len(x)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[c] * cy[c] for c in cats) / n ** 2
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def fleiss_kappa(table, cats):
    """table: list of per-unit label lists (same number of readers per unit)."""
    if not table:
        return float("nan")
    k = len(table[0])
    counts = [[Counter(r)[c] for c in cats] for r in table]
    n = len(table)
    p_j = [sum(r[j] for r in counts) / (n * k) for j in range(len(cats))]
    P_i = [(sum(c * c for c in r) - k) / (k * (k - 1)) for r in counts]
    Pbar, Pe = sum(P_i) / n, sum(p * p for p in p_j)
    return float("nan") if Pe == 1 else (Pbar - Pe) / (1 - Pe)


def boot_ci(fn, n, reps=2000, seed=1):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        v = fn(idx)
        if not math.isnan(v):
            vals.append(v)
    if len(vals) < reps * 0.5:
        return [None, None]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def binary(xs):
    return ["success" if x == "success" else "not_success" for x in xs]


# ---------------------------------------------------------------- design-based estimator
def _pair_items(frame_rows, model, item_type, pair, subset):
    c = defaultdict(dict)
    for r in frame_rows:
        if r["model"] == model and r["item_type"] == item_type:
            c[r["item_id"]][r["arm"]] = r
    need = set(pair) | ({"neutral"} if subset else set())
    return {i: v for i, v in c.items() if need <= set(v)}


def estimate(frame_rows, strata_of, human, model, item_type, pair, n_boot=N_BOOT, seed=7, subset=False):
    """frame_rows: all frame rows; strata_of[(model,item_type,item_id)] = stratum key (sampled items only carry a
    human value). human[(model,item_type,item_id,arm)] = 0/1 human success for audited rows.
    Returns dict with parser gap, human-minus-parser difference B, human gap (parser gap + B), direct human gap,
    arm shares, each with a game-clustered bootstrap 95% interval (games resampled; strata re-weighted inside).
    subset=True restricts to items that also hold a reference-arm generation."""
    a1, a2 = pair
    c = {i: {a: r["parser_success"] for a, r in v.items()} for i, v in
         _pair_items(frame_rows, model, item_type, pair, subset).items()}
    ids = sorted(c)
    if not ids:
        return None
    full_strata, _ = STRATA_CACHE[(id(frame_rows))]
    st_of_item = {}
    for k, v in full_strata.items():
        if k[0] == model and k[1] == item_type:
            for i in v:
                st_of_item[i] = k
    st_keys = sorted({st_of_item[i] for i in ids})
    canon_class = sorted({k[3] for k in st_keys})
    games = sorted({GAME[(item_type, i)] for i in ids})
    gidx = np.array([games.index(GAME[(item_type, i)]) for i in ids])
    S = np.array([st_keys.index(st_of_item[i]) for i in ids])
    cls_of_st = np.array([canon_class.index(k[3]) for k in st_keys])
    c1 = np.array([c[i][a1] for i in ids], float)
    c2 = np.array([c[i][a2] for i in ids], float)
    samp = np.array([(model, item_type, i) in strata_of and (model, item_type, i, a1) in human
                     and (model, item_type, i, a2) in human for i in ids])
    h1 = np.array([human.get((model, item_type, i, a1), np.nan) for i in ids], float)
    h2 = np.array([human.get((model, item_type, i, a2), np.nan) for i in ids], float)
    quant = {  # per-item quantity, defined on sampled items
        "B": np.where(samp, (h1 - c1) - (h2 - c2), 0.0),
        "direct": np.where(samp, h1 - h2, 0.0),
        "share1_corr": np.where(samp, h1 - c1, 0.0),
        "share2_corr": np.where(samp, h2 - c2, 0.0),
    }
    I, H, Kc = len(ids), len(st_keys), len(canon_class)
    Ind = np.zeros((I, H)); Ind[np.arange(I), S] = 1
    Cls = np.zeros((H, Kc)); Cls[np.arange(H), cls_of_st] = 1

    def compute(w):  # w: (R, I) item multiplicities
        N_h = w @ Ind                                  # (R,H)
        n_h = (w * samp) @ Ind
        N = N_h.sum(1)
        out = {"parser_gap": (w @ (c1 - c2)) / N, "parser_share1": (w @ c1) / N, "parser_share2": (w @ c2) / N}
        for name, q in quant.items():
            s_h = (w * samp * q) @ Ind
            # fallback: stratum with N_h>0 but no sampled item in this replicate -> pooled mean of its canon class
            s_c, n_c = s_h @ Cls, n_h @ Cls
            pooled = np.divide(s_c, n_c, out=np.zeros_like(s_c), where=n_c > 0) @ Cls.T
            mean_h = np.divide(s_h, n_h, out=pooled.copy(), where=n_h > 0)
            out[name] = (N_h * mean_h).sum(1) / N
        out["human_gap"] = out["parser_gap"] + out["B"]
        out["human_share1"] = out["parser_share1"] + out["share1_corr"]
        out["human_share2"] = out["parser_share2"] + out["share2_corr"]
        return out

    point = {k: float(v[0]) for k, v in compute(np.ones((1, I))).items()}
    rng = np.random.default_rng(seed)
    G = len(games)
    M = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(n_boot)])
    bt = compute(M[:, gidx].astype(float))
    res = {"n_items": I, "n_games": G, "n_audited_items": int(samp.sum()),
           "pair": f"{arm_name(item_type, a1)} minus {arm_name(item_type, a2)}"}
    for k in ("parser_gap", "B", "human_gap", "direct", "parser_share1", "parser_share2", "human_share1",
              "human_share2"):
        res[k] = {"estimate": point[k], "ci95": [float(np.percentile(bt[k], 2.5)), float(np.percentile(bt[k], 97.5))]}
    # rater misreading of verbatim texts: Clopper-Pearson upper bound on the row disagreement in K strata, and the
    # largest further gap shift it could cause if such misreadings were taken as labels. Meaningful only when `human`
    # holds the raters' labels on verbatim rows (the "as read" sensitivity); never part of a reading rule.
    kmask = np.array([st_keys[s][3] == "K" for s in S])
    ks = samp & kmask
    if ks.any():
        dis = int(np.sum(np.abs(h1[ks] - c1[ks]) + np.abs(h2[ks] - c2[ks])))
        m = int(2 * ks.sum())
        p_hat, p_up = dis / m, cp_upper(dis, m)
        W_K = kmask.mean()
        res["verbatim_misreading"] = {"rows_checked": m, "disagreements": dis, "cp_upper_97.5": p_up,
                                      "weight_K": float(W_K),
                                      "max_extra_gap_shift": float(2 * W_K * max(0.0, p_up - p_hat))}
    return res


def cp_upper(x, n, alpha=0.025):
    if x >= n:
        return 1.0
    lo, hi = x / n, 1.0
    for _ in range(60):  # bisection on the binomial tail P(X <= x | p) = alpha
        mid = (lo + hi) / 2
        tail = sum(math.comb(n, k) * mid ** k * (1 - mid) ** (n - k) for k in range(x + 1))
        lo, hi = (mid, hi) if tail > alpha else (lo, mid)
    return hi


STRATA_CACHE, GAME = {}, {}


def prepare_frame(per_item):
    rows, items = load_frame(per_item)
    STRATA_CACHE[id(rows)] = item_strata(rows)
    for (src, iid), it in items.items():
        GAME[(it["item_type"], iid)] = it["game_id"]
    return rows, items


# ---------------------------------------------------------------- label-free attainable ranges (Sec. 8)
def attainable_range(frame_rows, model, item_type, pair, subset=False):
    """Range of B (and of the human gap) over every possible labelling in which verbatim texts keep their
    definitional class and each non-verbatim text gets any label, one label per (item, text) as in the packets."""
    a1, a2 = pair
    its = _pair_items(frame_rows, model, item_type, pair, subset)
    if not its:
        return None
    N = len(its)
    gap = sum(v[a1]["parser_success"] - v[a2]["parser_success"] for v in its.values()) / N
    hi = lo = 0
    n_nc = 0
    for v in its.values():
        r1, r2 = v[a1], v[a2]
        if r1["canonical"] and r2["canonical"]:
            continue
        n_nc += 1
        o1 = [r1["parser_success"]] if r1["canonical"] else [0, 1]
        o2 = [r2["parser_success"]] if r2["canonical"] else [0, 1]
        vals = [(x1 - r1["parser_success"]) - (x2 - r2["parser_success"]) for x1 in o1 for x2 in o2
                if not (r1["text"] == r2["text"] and x1 != x2)]
        hi += max(vals)
        lo += min(vals)
    b_min, b_max = lo / N, hi / N
    fixed_B = b_min >= -B_MARGIN and b_max <= B_MARGIN
    g_min, g_max = gap + b_min, gap + b_max
    sign_fixed = g_min > 0 or g_max < 0 or b_min == b_max
    return {"n_items": N, "n_items_with_nonverbatim_text": n_nc, "parser_gap": gap, "b_min": b_min, "b_max": b_max,
            "human_gap_min": g_min, "human_gap_max": g_max,
            "B_reading_informative": not fixed_B, "human_gap_sign_informative": not sign_fixed,
            "materially_larger_attainable": b_max > B_MARGIN, "materially_smaller_attainable": b_min < -B_MARGIN}


def all_ranges(frame_rows, cert):
    out = {}
    for m in MODELS:
        for ty, pair, sub in contrasts():
            r = attainable_range(frame_rows, m, ty, pair, sub)
            if r is None:
                continue
            c = cert[("ORIG" if ty.startswith("ORIG") else "R548", m)]
            r.update(parser_certified=c, reading_status=STATUS_PRE if c else STATUS_POST,
                     role=role_of(ty, pair, sub), reference=REFERENCE[ty][0], reference_description=REFERENCE[ty][1])
            out[f"{m}|{contrast_key(ty, pair, sub)}"] = r
    return out


# ---------------------------------------------------------------- reading rules
def reading_B(ci):
    lo, hi = ci
    if lo >= -B_MARGIN and hi <= B_MARGIN:
        return f"human and parser gaps agree within {B_MARGIN}"
    if lo > 0:
        return "human gap larger than parser gap"
    if hi < 0:
        return "human gap smaller than parser gap"
    return "not determined"


def reading_gap(ci):
    lo, hi = ci
    return "positive" if lo > 0 else "negative" if hi < 0 else "not determined (interval includes 0)"


def combined_reading(fn, e, e_alt, n_unres):
    r = fn(e["ci95"])
    if e_alt is not None and fn(e_alt["ci95"]) != r:
        return f"not determined (depends on how the {n_unres} unresolved units are read)"
    return r


# ---------------------------------------------------------------- score-to-generation AUC (descriptive)
def weighted_auc(s, y, w):
    """Design-weighted AUC: sum over (positive i, negative j) of w_i w_j [1(s_i > s_j) + 0.5 1(s_i = s_j)],
    divided by (sum of positive weights)(sum of negative weights). nan if either class is empty."""
    s, y, w = np.asarray(s, float), np.asarray(y, int), np.asarray(w, float)
    pos, neg = (y == 1) & (w > 0), (y == 0) & (w > 0)
    if not pos.any() or not neg.any():
        return float("nan")
    o = np.argsort(s[neg], kind="stable")
    sn, wn = s[neg][o], w[neg][o]
    cw = np.concatenate([[0.0], np.cumsum(wn)])
    lo, hi = np.searchsorted(sn, s[pos], "left"), np.searchsorted(sn, s[pos], "right")
    return float((w[pos] * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum() / (w[pos].sum() * wn.sum()))


def auc_with_ci(s, y, w, games, n_boot, seed=11):
    est = weighted_auc(s, y, w)
    if math.isnan(est):
        return {"estimate": None, "ci95": [None, None]}
    gl = sorted(set(games))
    gi = np.array([gl.index(g) for g in games])
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        mult = np.bincount(rng.integers(0, len(gl), len(gl)), minlength=len(gl))[gi]
        v = weighted_auc(s, y, np.asarray(w) * mult)
        if not math.isnan(v):
            vals.append(v)
    ci = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if len(vals) >= n_boot / 2 else [None, None]
    return {"estimate": est, "ci95": ci}


def auc_table(frame_rows, scores, strata_of, Nn, human, model, n_boot):
    """Per item type and arm: (a) design-weighted AUC of L for human-labelled success over the audited rows;
    (b) the same AUC with parser labels over the full frame (not a human result)."""
    out = {}
    for ty in ITEM_TYPES:
        src = "ORIG" if ty.startswith("ORIG") else "R548"
        for arm in ("matching", "other", "neutral"):
            fr = [r for r in frame_rows if r["model"] == model and r["item_type"] == ty and r["arm"] == arm]
            if not fr:
                continue
            for r in fr:
                if (model, src, r["item_id"], arm) not in scores:
                    raise KeyError(f"no stored score for {model} {src} {r['item_id']} {arm}")
            key = f"{ty}|{arm_name(ty, arm)}"
            sP = [scores[(model, src, r["item_id"], arm)] for r in fr]
            par = auc_with_ci(sP, [r["parser_success"] for r in fr], [1.0] * len(fr), [r["game_id"] for r in fr], n_boot)
            hr = [r for r in fr if (model, ty, r["item_id"]) in strata_of and (model, ty, r["item_id"], arm) in human]
            hum = auc_with_ci([scores[(model, src, r["item_id"], arm)] for r in hr],
                              [human[(model, ty, r["item_id"], arm)] for r in hr],
                              [Nn[strata_of[(model, ty, r["item_id"])]][0] / Nn[strata_of[(model, ty, r["item_id"])]][1]
                               for r in hr], [r["game_id"] for r in hr], n_boot)
            out[key] = {"human_labels_audited_rows_design_weighted": dict(
                            hum, n_rows=len(hr), n_success=int(sum(human[(model, ty, r["item_id"], arm)] for r in hr))),
                        "parser_labels_full_frame_not_a_human_result": dict(
                            par, n_rows=len(fr), n_success=int(sum(r["parser_success"] for r in fr)))}
    return out


# ---------------------------------------------------------------- main analysis
def human_map(krows, fin, verbatim, unresolved_as):
    """human[(model,item_type,item_id,arm)] = 0/1. verbatim="definitional": verbatim rows take their candidate's class
    (equal to the parser class; asserted at frame load). verbatim="as_read": every row takes the final rater label.
    unresolved_as: value of the success indicator for units without a resolved label (1 or 0)."""
    h = {}
    for r in krows:
        f = fin.get(r["unit_id"])
        if f is None:
            continue
        if verbatim == "definitional" and r["canonical"]:
            v = r["parser_success"]
        elif f["label"] is None:
            v = unresolved_as
        else:
            v = int(f["label"] == "success")
        h[(r["model"], r["item_type"], r["item_id"], r["arm"])] = v
    return h


def analyze(key_dir, per_item, A, B, C, out_dir, n_boot=N_BOOT):
    units, krows = read_key(key_dir)
    orig_units = {u: v for u, v in units.items() if not v["dup_of"]}
    dups = {u: v["dup_of"] for u, v in units.items() if v["dup_of"]}
    canon = {u: v["canonical"] in ("1", "True") for u, v in units.items()}
    fin = final_labels(units, A, B, C)
    disputed = [u for u, v in fin.items() if v["disputed"]]
    if disputed and C is None:
        raise MissingThirdReader(f"{len(disputed)} disputed units and no third reader's labels: run third-packet, "
                                 "collect the third reads, then pass --labels-c")
    met = {"gates": {}, "thresholds": GATES, "b_margin": B_MARGIN,
           "label_rule": "verbatim candidate texts carry their candidate's class by definition; human labels enter "
                         "the estimands only through non-verbatim texts (DESIGN.md Secs. 3, 8)"}
    # G0 completeness
    comp = {r: sum(L.get(u, {}).get("label") is not None for u in units) / len(units) for r, L in (("rater1", A), ("rater2", B))}
    met["gates"]["G0_completeness"] = {"values": comp, "pass": all(v >= GATES["completeness"] for v in comp.values())}
    # G1 canonical comprehension: verbatim unit labelled as its candidate's class
    parser_cls_unit = {}
    for r in krows:
        parser_cls_unit.setdefault(r["unit_id"], r["parser_cls"])
    cm = {}
    for r, L in (("rater1", A), ("rater2", B)):
        us = [u for u in orig_units if canon[u] and L.get(u, {}).get("label")]
        cm[r] = sum(L[u]["label"] == parser_cls_unit[u] for u in us) / max(1, len(us))
    met["gates"]["G1_canonical_match"] = {"values": cm, "pass": all(v >= GATES["canonical_match"] for v in cm.values())}
    # G2 inter-rater kappa on success versus not (the quantity entering B); three-class kappa descriptive only
    both = [u for u in orig_units if A.get(u, {}).get("label") and B.get(u, {}).get("label")]
    xa, xb = [A[u]["label"] for u in both], [B[u]["label"] for u in both]
    ba, bb = binary(xa), binary(xb)
    nc = [i for i, u in enumerate(both) if not canon[u]]
    kb_all, kb_nc = cohen_kappa(ba, bb, BIN), cohen_kappa([ba[i] for i in nc], [bb[i] for i in nc], BIN)
    met["gates"]["G2_interrater_kappa_success_vs_not"] = {
        "all_units": {"kappa": kb_all, "n": len(both),
                      "ci95": boot_ci(lambda idx: cohen_kappa([ba[i] for i in idx], [bb[i] for i in idx], BIN), len(both)),
                      "raw_agreement": sum(a == b for a, b in zip(ba, bb)) / max(1, len(both))},
        "noncanonical_units": {"kappa": kb_nc, "n": len(nc),
                               "ci95": boot_ci(lambda idx: cohen_kappa([ba[nc[i]] for i in idx], [bb[nc[i]] for i in idx], BIN), len(nc))},
        "rule": "point estimates are compared with the thresholds; a true kappa at a threshold passes about half the time",
        "pass": (kb_all >= GATES["kappa_binary_all"]) and (kb_nc >= GATES["kappa_binary_noncanonical"])}
    met["interrater_kappa_three_class_descriptive"] = {
        "all_units": {"kappa": cohen_kappa(xa, xb, LABELS),
                      "ci95": boot_ci(lambda idx: cohen_kappa([xa[i] for i in idx], [xb[i] for i in idx], LABELS), len(both)),
                      "raw_agreement": sum(a == b for a, b in zip(xa, xb)) / max(1, len(both))},
        "noncanonical_units": {"kappa": cohen_kappa([xa[i] for i in nc], [xb[i] for i in nc], LABELS),
                               "ci95": boot_ci(lambda idx: cohen_kappa([xa[nc[i]] for i in idx], [xb[nc[i]] for i in idx], LABELS), len(nc))},
        "note": "not a gate: failure versus other does not enter any estimand"}
    # G3 intra-rater (duplicates)
    sa = {}
    for r, L in (("rater1", A), ("rater2", B)):
        pr = [(L.get(d, {}).get("label"), L.get(o, {}).get("label")) for d, o in dups.items()]
        pr = [p for p in pr if p[0] and p[1]]
        sa[r] = {"agreement": sum(x == y for x, y in pr) / max(1, len(pr)), "n": len(pr)}
    met["gates"]["G3_self_agreement"] = {"values": sa, "pass": all(v["agreement"] >= GATES["self_agreement"] for v in sa.values())}
    gates_ok = all(g["pass"] for g in met["gates"].values())
    met["human_labels_assessable"] = gates_ok
    unres = {u for u, v in fin.items() if v.get("label_unresolved")}
    met["adjudication"] = {
        "disputed_units": len(disputed),
        "disputed_outcome": sum(v["disputed_outcome"] for v in fin.values()),
        "disputed_facts_only": sum(v["disputed_facts"] and not v["disputed_outcome"] for v in fin.values()),
        "third_reads_given": len(C or {}),
        "disputed_units_without_valid_third_read": sum(1 for u in disputed if (C or {}).get(u, {}).get("label") is None
                                                       and fin[u]["disputed_outcome"]),
        "unresolved_outcome": len(unres),
        "unresolved_outcome_noncanonical": sum(not canon[u] for u in unres),
        "unresolved_facts": sum(bool(v.get("facts_unresolved")) for v in fin.values()),
        "rule": "unresolved outcome labels are not imputed: every estimand is computed with them read as success and "
                "as not success, and a reading is given only if both agree"}
    fl = [[A[u]["label"], B[u]["label"], parser_cls_unit[u]] for u in both]
    met["fleiss_kappa_rater1_rater2_parser_three_class_descriptive"] = fleiss_kappa(fl, LABELS)
    dis_rr = Counter(tuple(sorted((A[u]["label"], B[u]["label"]))) for u in both if A[u]["label"] != B[u]["label"])
    met["rater_disagreements"] = {f"{a}~{b}": n for (a, b), n in sorted(dis_rr.items())}
    met["other_kind_counts"] = {r: dict(Counter(L[u]["other_kind"] for u in orig_units if L.get(u, {}).get("label") == "other"))
                                for r, L in (("rater1", A), ("rater2", B))}
    # per model
    rows, items = prepare_frame(per_item)
    cert = parser_certification(per_item)
    scores = load_scores(per_item)
    ranges = all_ranges(rows, cert)
    met["b_attainable_range"] = ranges
    strata_of = {(r["model"], r["item_type"], r["item_id"]): r["stratum"] for r in krows}
    H = {(v, u): human_map(krows, fin, v, u) for v in ("definitional", "as_read") for u in (0, 1)}
    met["models"] = {}
    Nn = stratum_sizes(key_dir)
    for m in MODELS:
        mm = {"parser_certified": {"R548 (548-study items)": cert[("R548", m)], "ORIG (original failures)": cert[("ORIG", m)]}}
        mr = [r for r in krows if r["model"] == m and r["unit_id"] in fin]
        seen, hp, wts = set(), [], []
        for r in mr:
            k = (r["unit_id"], r["arm"])
            if k in seen or fin[r["unit_id"]]["label"] is None:
                continue
            seen.add(k)
            hp.append((fin[r["unit_id"]]["label"], r["parser_cls"], r["canonical"], r["item_type"], r["arm"],
                       fin[r["unit_id"]].get("facts")))
            N_h, n_h = Nn[r["stratum"]]
            wts.append(N_h / n_h)
        hl, pl = [x[0] for x in hp], [x[1] for x in hp]
        ncx = [i for i, x in enumerate(hp) if not x[2]]
        mm["human_vs_parser"] = {
            "parser_accuracy_kappa_success_vs_not_noncanonical_rows": cohen_kappa(binary([hl[i] for i in ncx]), binary([pl[i] for i in ncx]), BIN),
            "kappa_success_vs_not_audited_rows": cohen_kappa(binary(hl), binary(pl), BIN),
            "kappa_3class_audited_rows_definition_difference_not_parser_error": cohen_kappa(hl, pl, LABELS),
            "kappa_3class_noncanonical_rows_definition_difference_not_parser_error": cohen_kappa([hl[i] for i in ncx], [pl[i] for i in ncx], LABELS),
            "n_rows": len(hp), "n_noncanonical_rows": len(ncx),
            "weighted_agreement_success_indicator": (sum(w * ((h == "success") == (p == "success")) for (h, p, *_), w in zip(hp, wts)) / sum(wts)) if wts else None,
            "confusion_human_by_parser": {f"{h}|{p}": n for (h, p), n in sorted(Counter(zip(hl, pl)).items())},
            "note": "the parser's 'other' includes texts the instructions call failure, so three-class agreement measures "
                    "a difference of definitions; only success versus not describes parser accuracy"}
        facts = defaultdict(lambda: [0.0, 0.0])
        for x, w in zip(hp, wts):
            if x[5] in ("yes", "no"):
                facts[f"{x[3]}|{arm_name(x[3], x[4])}"][0] += w * (x[5] == "yes")
                facts[f"{x[3]}|{arm_name(x[3], x[4])}"][1] += w
        mm["facts_contradicted_share_weighted_exploratory"] = {k: (v[0] / v[1] if v[1] else None) for k, v in sorted(facts.items())}
        for ty, pair, sub in contrasts():
            e = estimate(rows, strata_of, H[("definitional", 0)], m, ty, pair, n_boot=n_boot, subset=sub)
            if e is None:
                continue
            e.pop("verbatim_misreading", None)  # trivially zero under the definitional rule
            ck = contrast_key(ty, pair, sub)
            rg = ranges[f"{m}|{ck}"]
            n_unres = len({r["unit_id"] for r in krows if r["model"] == m and r["item_type"] == ty
                           and r["unit_id"] in unres and not r["canonical"]})
            e_s = estimate(rows, strata_of, H[("definitional", 1)], m, ty, pair, n_boot=n_boot, subset=sub) if n_unres else None
            e_r = estimate(rows, strata_of, H[("as_read", 0)], m, ty, pair, n_boot=n_boot, subset=sub)
            e.update(reference=REFERENCE[ty][0], reference_description=REFERENCE[ty][1], role=rg["role"],
                     parser_certified=rg["parser_certified"], reading_status=rg["reading_status"],
                     b_attainable_range=[rg["b_min"], rg["b_max"]],
                     human_gap_attainable_range=[rg["human_gap_min"], rg["human_gap_max"]],
                     readings_informative={"B": rg["B_reading_informative"],
                                           "human_gap_sign": rg["human_gap_sign_informative"]},
                     unresolved_units=n_unres, unresolved_read_as="not success (primary); see if_unresolved_read_as_success",
                     if_unresolved_read_as_success=({"B": e_s["B"], "human_gap": e_s["human_gap"]} if e_s else None),
                     sensitivity_rater_labels_on_verbatim_texts={
                         "note": "raters' own labels used on verbatim texts; measures rater misreading, not parser "
                                 "error; not used in any reading",
                         "B": e_r["B"], "human_gap": e_r["human_gap"],
                         "misreading_bound": e_r.get("verbatim_misreading")})
            if not gates_ok:
                e["reading_B"] = e["reading_human_gap"] = "not assessable (gate failed)"
            else:
                alt = e_s or {}
                rb = combined_reading(reading_B, e["B"], alt.get("B"), n_unres)
                rgp = combined_reading(reading_gap, e["human_gap"], alt.get("human_gap"), n_unres)
                e["reading_B_rule_output"], e["reading_human_gap_rule_output"] = rb, rgp
                e["reading_B"] = rb if rg["B_reading_informative"] else (
                    f"fixed by the verbatim share: B can only lie in [{rg['b_min']:+.3f}, {rg['b_max']:+.3f}], inside "
                    f"+-{B_MARGIN}; B cannot leave +-{B_MARGIN}, so the human reading cannot make the difference material")
                e["reading_human_gap"] = rgp if rg["human_gap_sign_informative"] else (
                    f"sign fixed by the verbatim share: the human gap can only lie in [{rg['human_gap_min']:+.3f}, "
                    f"{rg['human_gap_max']:+.3f}]; interval rule output: {rgp}")
            mm[ck] = e
        mm["score_to_generation_auc_descriptive"] = auc_table(rows, scores, strata_of, Nn, H[("definitional", 0)], m,
                                                              n_boot=min(n_boot, 1000))
        met["models"][m] = mm
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(met, indent=1, default=float))
    (out_dir / "report.md").write_text(render_report(met))
    return met


def stratum_sizes(key_dir):
    plan = json.loads((Path(key_dir) / "KEY_plan.json").read_text())
    return {"|".join((p["model"], p["item_type"], p["part"], p["canon"])): (p["N"], p["n"]) for p in plan}


def render_report(met):
    f = lambda d: f"{d['estimate']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
    L = ["# Human audit: analysis output", "",
         f"Human labels assessable (all gates pass): {met['human_labels_assessable']}", ""]
    for g, v in met["gates"].items():
        L.append(f"- {g}: pass={v['pass']}")
    a = met["adjudication"]
    L += ["", f"Adjudication: {a['disputed_units']} disputed units, {a['unresolved_outcome']} unresolved outcome labels "
          f"({a['unresolved_outcome_noncanonical']} non-verbatim).", ""]
    for m, mm in met["models"].items():
        L.append(f"## {m}")
        L.append(f"Parser certified: {mm['parser_certified']}")
        for k, e in mm.items():
            if "|" in k and isinstance(e, dict) and "parser_gap" in e:
                rng = e["b_attainable_range"]
                L.append(f"- {k} [{e['role']}; {e['reading_status']}; parser certified: {e['parser_certified']}; "
                         f"reference: {e['reference']}; items {e['n_items']}, audited {e['n_audited_items']}]: "
                         f"parser {f(e['parser_gap'])}; human {f(e['human_gap'])}; human minus parser {f(e['B'])}; "
                         f"attainable B [{rng[0]:+.3f}, {rng[1]:+.3f}] -> B: {e['reading_B']}; human gap: "
                         f"{e['reading_human_gap']}; direct human {f(e['direct'])}; with raters' labels on verbatim "
                         f"texts (sensitivity) B {f(e['sensitivity_rater_labels_on_verbatim_texts']['B'])}"
                         + (f"; unresolved read as success: B {f(e['if_unresolved_read_as_success']['B'])}"
                            if e["if_unresolved_read_as_success"] else ""))
        L.append("")
        L.append("Score-to-generation AUC (descriptive): human labels on audited rows | parser labels on the full frame")
        for k, v in mm["score_to_generation_auc_descriptive"].items():
            h, p = v["human_labels_audited_rows_design_weighted"], v["parser_labels_full_frame_not_a_human_result"]
            g = lambda d: "n/a" if d["estimate"] is None else (f"{d['estimate']:.3f}" + (
                f" [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]" if d["ci95"][0] is not None else ""))
            L.append(f"- {k}: {g(h)} (rows {h['n_rows']}) | {g(p)} (rows {p['n_rows']})")
        L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- third reader packet
def third_packet(key_dir, A, B, out_base, seed):
    """Disputed units plus agreed filler. The filler matches the disputed units' verbatim / non-verbatim proportion,
    so the two cannot be told apart by kind; the number of filler units is 10% of the original units."""
    from draw_sample import render_html
    units, _ = read_key(key_dir)
    pk = {r["unit_id"]: r for r in csv.DictReader(open(Path(key_dir) / "packet_rater1.csv", newline=""))}
    canon = {u: v["canonical"] in ("1", "True") for u, v in units.items()}
    orig = [u for u, v in units.items() if not v["dup_of"]]
    dis = [u for u in orig if any(disputes(u, A, B))]
    rng = random.Random(seed + "third")
    dset = set(dis)
    n_f = max(1, round(0.1 * len(orig)))
    share_nc = (sum(not canon[u] for u in dis) / len(dis)) if dis else (sum(not canon[u] for u in orig) / len(orig))
    ag_nc = [u for u in orig if u not in dset and not canon[u]]
    ag_k = [u for u in orig if u not in dset and canon[u]]
    f_nc = rng.sample(ag_nc, min(len(ag_nc), round(n_f * share_nc)))
    f_k = rng.sample(ag_k, min(len(ag_k), n_f - len(f_nc)))
    filler = f_nc + f_k
    sel = dis + filler
    rng.shuffle(sel)
    shown = [dict(unit_id=u, history=pk[u]["history"], action=pk[u]["action"], reply=pk[u]["reply"],
                  canonical=canon[u]) for u in sel]
    blocks = [shown[i:i + 40] for i in range(0, len(shown), 40)]
    out_base = Path(out_base)
    from draw_sample import PACKET_COLS
    with open(out_base.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(PACKET_COLS)
        for bi, b in enumerate(blocks, 1):
            for pi, u in enumerate(b, 1):
                w.writerow([u["unit_id"], bi, pi, u["history"], u["action"], u["reply"], "", "", "", ""])
    out_base.with_suffix(".html").write_text(render_html(blocks, "Audit packet (third reader)"))
    return len(dis), len(filler), {"disputed_noncanonical": sum(not canon[u] for u in dis),
                                   "filler_noncanonical": len(f_nc)}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("ranges")
    g.add_argument("--per-item", required=True); g.add_argument("--out", required=True)
    t = sub.add_parser("third-packet")
    t.add_argument("--key-dir", required=True); t.add_argument("--labels-a", required=True)
    t.add_argument("--labels-b", required=True); t.add_argument("--out-base", required=True)
    z = sub.add_parser("analyze")
    z.add_argument("--key-dir", required=True); z.add_argument("--per-item", required=True)
    z.add_argument("--labels-a", required=True); z.add_argument("--labels-b", required=True)
    z.add_argument("--labels-c"); z.add_argument("--out", required=True)
    z.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    if a.cmd == "ranges":
        rows, _ = load_frame(a.per_item)
        r = all_ranges(rows, parser_certification(a.per_item))
        Path(a.out).write_text(json.dumps({
            "what": "label-free range of the human-minus-parser difference B and of the human gap, per model, item "
                    "type and contrast: verbatim texts keep their definitional class, every non-verbatim text may take "
                    "any label, one label per (item, text). Computed from the frame before any human label.",
            "b_margin": B_MARGIN, "ranges": r}, indent=1))
        for k, v in r.items():
            if "R548_success" not in k:
                print(f"{k}: gap {v['parser_gap']:+.3f} B [{v['b_min']:+.3f}, {v['b_max']:+.3f}] "
                      f"informative B={v['B_reading_informative']} sign={v['human_gap_sign_informative']}")
        return
    A, B = read_labels(a.labels_a), read_labels(a.labels_b)
    if a.cmd == "third-packet":
        seed = (Path(a.key_dir) / "SECRET_SEED.txt").read_text().strip()
        print("disputed, filler, composition:", third_packet(a.key_dir, A, B, a.out_base, seed))
    else:
        C = read_labels(a.labels_c) if a.labels_c else None
        try:
            met = analyze(a.key_dir, a.per_item, A, B, C, a.out, n_boot=a.n_boot)
        except MissingThirdReader as ex:
            sys.exit(f"refusing: {ex}")
        print(json.dumps({"assessable": met["human_labels_assessable"],
                          "gates": {k: v["pass"] for k, v in met["gates"].items()}}))


if __name__ == "__main__":
    main()
