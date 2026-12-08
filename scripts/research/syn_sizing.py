"""Sizing and cost for the synthetic design (CPU, no model; notes/research/synthetic_tsys_design.md sections 4-5 and
notes/research/pilot_feasibility_2026-12-08.md).

Everything here is arithmetic on stated assumptions; nothing is measured from a model. Assumptions are written into
the output next to the numbers they produce.

Scale. Goal effects are on the design's common scale: an item's aligned-minus-swapped difference divided by the
model's pooled within-cell SD of that difference (section 3.2), so a cell's SD is 1 and a cell's mean is comparable to
a standardized effect d_z.

Variance components of an item's difference, as shares of the within-cell variance (three scenarios, because no
synthetic score exists): a part shared by every rendering of a skeleton (s), parts shared only by renderings with the
same rule family (f), naming (n) or depth (d), and a residual (e). A contrast between levels of one factor, averaged
over the other factors' cells inside each skeleton, cancels every component except its own and the residual.

    python scripts/research/syn_sizing.py notes/research/syn_sizing.json
"""
import json
import math
import sys

from scipy import stats

SCEN = {  # shares of the within-cell variance (sum 1)
    "low sharing": {"s": 0.10, "f": 0.10, "n": 0.10, "d": 0.10, "e": 0.60},
    "moderate": {"s": 0.30, "f": 0.10, "n": 0.10, "d": 0.10, "e": 0.40},
    "high sharing": {"s": 0.50, "f": 0.05, "n": 0.05, "d": 0.10, "e": 0.30},
}
DESIGNS = {  # cells per skeleton in the primary factorial: families, namings, primary depths
    "minimal": {"K_f": 3, "K_n": 3, "K_d": 2},
    "full": {"K_f": 3, "K_n": 3, "K_d": 3},
}
G_REF = (0.4, 0.8)   # assumed goal effect in a contrast's reference condition (common scale); ALFWorld C1 d_z ~ 1


def se_contrast(S, sc, own, K_other):
    """SE of (level a - level b) of one factor, averaged over K_other cells of the other factors, S skeletons."""
    return math.sqrt((2 * sc[own] + 2 * sc["e"] / K_other) / S)


def se_overall_mean(S, sc, K):
    c = K["K_f"] * K["K_n"] * K["K_d"]
    v = sc["s"] + sc["f"] / K["K_f"] + sc["n"] / K["K_n"] + sc["d"] / K["K_d"] + sc["e"] / c
    return math.sqrt(v / S)


def se_valence(S, rho_v, n_cells=9, skel_share=0.3):
    """win-minus-lose difference on the same failure item (D0 cells, 9 per skeleton); rho_v = correlation of the item's
    goal effect under the two frames; a share of the line-difference variance is common to a skeleton."""
    v_item = 2 * (1 - rho_v)
    return math.sqrt(v_item * (skel_share + (1 - skel_share) / n_cells) / S)


def hm_var(A, n1, n2):
    q1, q2 = A / (2 - A), 2 * A * A / (1 + A)
    return (A * (1 - A) + (n1 - 1) * (q1 - A * A) + (n2 - 1) * (q2 - A * A)) / (n1 * n2)


def dauc_halfwidth90(A1, A2, n, r, infl):
    v1, v2 = hm_var(A1, n, n), hm_var(A2, n, n)
    return 1.645 * infl * math.sqrt(v1 + v2 - 2 * r * math.sqrt(v1 * v2))


def hk_interval(est, se):
    """Hartung-Knapp-Sidik-Jonkman 95% interval for a random-effects mean (DerSimonian-Laird tau^2)."""
    k = len(est)
    w = [1 / s ** 2 for s in se]
    mu_fe = sum(wi * yi for wi, yi in zip(w, est)) / sum(w)
    q = sum(wi * (yi - mu_fe) ** 2 for wi, yi in zip(w, est))
    c = sum(w) - sum(wi ** 2 for wi in w) / sum(w)
    tau2 = max(0.0, (q - (k - 1)) / c)
    ws = [1 / (s ** 2 + tau2) for s in se]
    mu = sum(wi * yi for wi, yi in zip(ws, est)) / sum(ws)
    var_hk = sum(wi * (yi - mu) ** 2 for wi, yi in zip(ws, est)) / ((k - 1) * sum(ws))
    t = stats.t.ppf(0.975, k - 1)
    return {"mu": round(mu, 3), "tau": round(math.sqrt(tau2), 3), "lo": round(mu - t * math.sqrt(var_hk), 3),
            "hi": round(mu + t * math.sqrt(var_hk), 3), "t_quantile": round(t, 3),
            "normal_lo": round(mu - 1.96 / math.sqrt(sum(ws)), 3), "normal_hi": round(mu + 1.96 / math.sqrt(sum(ws)), 3)}


# ---- cost
PASSES_PER_SKELETON = {
    # items per skeleton x passes per item (prompts.passes): see wf/research/syn/items.specs
    "competence": 24 * 3,
    "minimal": 37 * 5 + 18 * 4,
    "full": 61 * 5 + 18 * 8,
}
RATE = {  # seconds per forward pass, batch 1, L40S-class; 7-8B measured (0.15-0.26 s at ALFWorld lengths),
    # others ASSUMED by size (not measured for these prompts)
    "small (0.6-4B)": (0.09, 0.16), "7-9B": (0.15, 0.26), "14B": (0.25, 0.45), "32B (80 GB GPU)": (0.5, 0.9)}
STARTUP_PER_JOB = 0.3      # GPU-h, the project's figure
LOAD_PER_EXTRA_MODEL = 0.08  # GPU-h, when several models share one job (assumed: a few minutes per 7-8B load)
MODEL_SETS = {
    "core four (Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct)":
        {"7-9B": 4},
    "Qwen3 scale ladder, sizes not in core (0.6B, 1.7B, 4B, 14B, 32B)": {"small (0.6-4B)": 3, "14B": 1,
                                                                          "32B (80 GB GPU)": 1},
    "Llama 3.x ladder, sizes not in core (3.2-1B, 3.2-3B)": {"small (0.6-4B)": 2},
    "OLMo-2-1124-7B stages not in core (base, SFT, DPO)": {"7-9B": 3},
}


def cost(version, S, mset):
    lo = hi = 0.0
    for cls, n in mset.items():
        p = PASSES_PER_SKELETON[version] * S
        lo += n * (p * RATE[cls][0] / 3600)
        hi += n * (p * RATE[cls][1] / 3600)
    nmod = sum(mset.values())
    one_job = (STARTUP_PER_JOB + LOAD_PER_EXTRA_MODEL * (nmod - 1))
    per_model_jobs = STARTUP_PER_JOB * nmod
    return {"scoring_gpu_h": [round(lo, 2), round(hi, 2)],
            "total_if_one_job": [round(lo + one_job, 2), round(hi + one_job, 2)],
            "total_if_one_job_per_model": [round(lo + per_model_jobs, 2), round(hi + per_model_jobs, 2)]}


def main(out):
    res = {"assumptions": {"scenarios": SCEN, "g_ref": G_REF, "rates_s_per_pass": RATE,
                           "startup_gpu_h_per_job": STARTUP_PER_JOB, "load_per_extra_model_gpu_h": LOAD_PER_EXTRA_MODEL,
                           "passes_per_skeleton": PASSES_PER_SKELETON,
                           "anchor": "ALFWorld stored scores: SD of d_z 0.036-0.074 at 324-600 items "
                                     "(xenv_harmonized_design.md section 4); normal theory sqrt((1+d^2/2)/n) gives "
                                     "0.050 at n=600, d=1, so the design effect of ALFWorld's game clustering is ~1"}}
    # C1 in one cell (S failure items), normal theory, d = 0, 0.5, 1
    res["c1_one_cell_se"] = {f"S={S}": {f"d={d}": round(math.sqrt((1 + d * d / 2) / S), 3) for d in (0, 0.5, 1.0)}
                             for S in (45, 90, 180, 270)}
    res["contrasts"] = {}
    for dname, K in DESIGNS.items():
        for S in (45, 90, 180, 270):
            row = {}
            for sname, sc in SCEN.items():
                fam = se_contrast(S, sc, "f", K["K_n"] * K["K_d"])
                nam = se_contrast(S, sc, "n", K["K_f"] * K["K_d"])
                dep = se_contrast(S, sc, "d", K["K_f"] * K["K_n"])
                row[sname] = {
                    "overall_mean_se": round(se_overall_mean(S, sc, K), 3),
                    "family_contrast_se": round(fam, 3), "naming_contrast_se": round(nam, 3),
                    "depth_contrast_se": round(dep, 3),
                    "ratio_se_at_g_ref": {str(g): {"family": round(fam / g, 3), "naming": round(nam / g, 3),
                                                   "depth": round(dep / g, 3)} for g in G_REF},
                }
            res["contrasts"][f"{dname}, S={S}"] = row
    res["valence_contrast_se"] = {f"S={S}": {f"rho_v={r}": round(se_valence(S, r), 3) for r in (0.3, 0.6, 0.8)}
                                  for S in (45, 90, 180, 270)}
    # dAUC 90% half-widths (Hanley-McNeil as X2, correlation r between aligned and swapped AUCs, inflation for
    # clustering by skeleton: sqrt of a design effect 1 + (c - 1) * ICC over c pairs per skeleton)
    res["dauc_halfwidth90"] = {}
    for dname, c in (("minimal", 18), ("full", 27)):
        for S in (90, 180, 270):
            n = S * c
            for icc in (0.1, 0.3):
                infl = math.sqrt(1 + (c - 1) * icc)
                for A1, A2 in ((0.85, 0.80), (0.92, 0.85)):
                    for r in (0.8, 0.5):
                        res["dauc_halfwidth90"][f"{dname} S={S} pairs={n} icc={icc} AUC {A1}/{A2} r={r}"] = round(
                            dauc_halfwidth90(A1, A2, n, r, infl), 4)
    # competence pilot: 95% half-width of one model's neutral-line AUC in one family x depth cell
    res["competence_auc_halfwidth95"] = {}
    for npairs in (60, 90, 120, 180):
        for A in (0.6, 0.7, 0.8, 0.9):
            res["competence_auc_halfwidth95"][f"pairs={npairs} AUC={A}"] = round(
                1.96 * 1.3 * math.sqrt(hm_var(A, npairs, npairs)), 3)
    # Hartung-Knapp: pooling the three arbitrary-rule instances, and four environments, against the normal interval
    res["hartung_knapp_examples"] = {
        "three arbitrary instances 0.6, 0.4, 0.2 (SE 0.08 each)": hk_interval([0.6, 0.4, 0.2], [0.08] * 3),
        "three arbitrary instances 0.45, 0.40, 0.35 (SE 0.08 each)": hk_interval([0.45, 0.40, 0.35], [0.08] * 3),
        "four environments 0.9, 0.8, 0.7, 0.0 (review X34 S1)": hk_interval([0.9, 0.8, 0.7, 0.0],
                                                                             [0.06, 0.06, 0.08, 0.08]),
    }
    res["cost"] = {}
    for version, Ss in (("competence", (30, 45, 60)), ("minimal", (90,)), ("full", (180,))):
        for S in Ss:
            res["cost"][f"{version}, S={S}"] = {
                "passes_per_model": PASSES_PER_SKELETON[version] * S,
                **{k: cost(version, S, v) for k, v in MODEL_SETS.items()}}
    # per-model cost of the competence pilot with two, three and four core models
    res["cost_competence_pilot_core"] = {}
    for S in (30, 45, 60):
        for nm in (2, 3, 4):
            res["cost_competence_pilot_core"][f"S={S}, {nm} core models"] = cost("competence", S, {"7-9B": nm})
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res["cost"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
