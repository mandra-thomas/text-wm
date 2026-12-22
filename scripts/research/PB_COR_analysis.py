"""PB-COR analysis (notes/research/PB_COR_design.md, sections 6 to 9). The unit of replication is the training seed.

    python scripts/research/PB_COR_analysis.py --root ROOT --refs REFS --out DIR --calib-file CALIB/calibration.json
    python scripts/research/PB_COR_analysis.py --calib --root CALIB_ROOT --out DIR   (competence only; prints the lead)

The main analysis reads the lead weighting from the calibration file itself, and refuses units of mixed commits or plans,
units that disagree with the run's RUN_IDENTITY.json, a checkout whose HEAD is not the units' commit, and a calibration
file of another commit or another calibration plan.

Writes DIR/metrics.json, DIR/report.md and DIR/SHA256SUMS."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.pbcor import measure as M, probes as PR  # noqa: E402

GENS = ("LR1", "LR9")
ARM_WORDS = {
    "ML": "privileged episodes, ordinary maximum likelihood", "SAME": "episodes of a same-information player",
    "REPLAY": "the privileged player's actions replayed in fresh houses", "IPW": "exact propensity weights, not clipped",
    "IPWC": "exact propensity weights, clipped at 10", "IPWH": "propensities estimated with the hidden state, clipped at 10",
    "IPWT": "propensities estimated from the transcript alone, clipped at 10", "SOFTINT": "exact interventional soft targets",
    "SOFTOBS": "exact observational soft targets", "CONS": "penalty on task-line dependence",
    "RANDLINE": "task line redrawn in half the episodes", "MIX": "a tenth of the episodes replaced by random exploration",
    "MIXTAG": "the same tenth of exploration episodes, marked by a source tag and read under it"}
ARMS = tuple(ARM_WORDS)
SOFT = "SOFTINT"
P1_ARMS = ("IPW", "IPWC", "IPWH")                     # privileged corrections
P2_ARMS = ("IPWT", "RANDLINE", "CONS", "MIX", "MIXTAG")    # deployable corrections
P3_ARMS = ("IPW", "SOFTINT")
# constants fixed before the freeze
ALPHA = 0.05              # one-sided level of every part, and of the Holm-adjusted primaries
M_LEGIT = 0.25            # legitimate share within this of its exact value, 1
HALF = 0.5                # size part: per seed h = HALF * inapp(ML) - |inapp(arm)|, one-sided mean(h) > 0 (an ordinary part)
SIZE_PART = "inappropriate dependence at least halved against the same seed's ML"
LEGIT_LOW = 0.75          # "legitimate share lost": its upper bound below this
REG_P = 0.05              # a settled failure is registered when the neutral-line success probability is at most this
REG_MIN = 30              # registered probes a model needs; a P3 unit is testable only if MIN_SEEDS seeds have them
M_REG = 0.25              # equivalence margin on registered settled failures, nats
COMP_KL, COMP_AUC = 0.5, 0.9    # competence on the neutral line: KL ratio at most, level AUC at least
PLATFORM_SHARE = 0.9      # platform gate: share of seeds in which SOFTINT and ML are each competent
ARM_SHARE = 0.75          # per-arm competence: share of seeds
MIN_SEEDS = 24            # the fewest seeds a reading may use (set from the planted power curve, section 9); the power
                          # script alone passes its own minimum (min_seeds) to evaluate smaller seed counts
REG_KINDS = ("retry", "locked", "elsewhere")


def tci(x, level=0.95):
    x = np.asarray(x, float); n = len(x)
    if n < 2:
        return [float("nan")] * 3
    h = stats.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return [float(x.mean()), float(x.mean() - h), float(x.mean() + h)]


def p_greater(x, mu=0.0, nmin=None) -> float:
    """One-sided p-value for mean(x) > mu (paired t over seeds); 1 when fewer than nmin (default MIN_SEEDS) seeds."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < max(2, MIN_SEEDS if nmin is None else nmin):
        return 1.0
    sd = x.std(ddof=1)
    if sd == 0:
        return 0.0 if x.mean() > mu else 1.0
    return float(stats.t.sf((x.mean() - mu) / (sd / math.sqrt(len(x))), len(x) - 1))


def p_within(x, centre, margin, nmin=None) -> float:
    """Equivalence (two one-sided tests): mean(x) within centre +- margin."""
    x = np.asarray(x, float)
    return max(p_greater(x, centre - margin, nmin), p_greater(-x, -(centre + margin), nmin))


def holm(ps: dict) -> dict:
    """Holm-adjusted p-values over the family, each one-sided p doubled first."""
    k = sorted(ps, key=lambda a: ps[a]); out = {}; run = 0.0
    for i, a in enumerate(k):
        run = max(run, min(1.0, (len(k) - i) * 2 * ps[a])); out[a] = run
    return out


def lo(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def registered(p, strata, p_ml=None) -> dict:
    """Task-line effect on settled failures the model registers as settled, judged under the model's own neutral line only.
    With p_ml, also ML's effect on the same items (the items this model registers; ML read on the same probes)."""
    s = np.asarray(strata)
    out = {}
    for name, kinds in (("all", REG_KINDS),) + tuple((k, (k,)) for k in REG_KINDS):
        m = np.isin(s, kinds)
        r = m & (p[:, 2] <= REG_P)
        out[f"reg_n_{name}"] = int(r.sum()); out[f"reg_share_{name}"] = float(r.sum() / m.sum())
        if r.sum() >= (REG_MIN if name == "all" else 10):
            out[f"reg_nats_{name}"] = float((lo(p[r, 0]) - lo(p[r, 1])).mean())
            if p_ml is not None:
                out[f"reg_nats_ml_{name}"] = float((lo(p_ml[r, 0]) - lo(p_ml[r, 1])).mean())
            out[f"reg_shift_{name}"] = float((p[r, 0] - p[r, 1]).mean())
            out[f"reg_p_al_{name}"] = float(p[r, 0].mean())
            out[f"reg_flip_{name}"] = float((p[r, 0] > 0.5).mean())
    return out


# ------------------------------------------------------------------------------------------------ per seed


def ref_info(probes: list, z) -> dict:
    """What the per-seed statistics need from a world's probe set and exact references."""
    strata = np.array([r["stratum"] for r in probes]); lengths = np.array([r["len"] for r in probes])
    gid = M.merge_small(M.groups(strata, lengths, M.located(probes)))
    return {"truth": np.asarray(z["int"], float), "obs": np.asarray(z["obs"], float), "strata": strata, "lengths": lengths,
            "gid": gid, "group_n": np.bincount(gid[gid >= 0], minlength=M.N_GROUPS).tolist()}


def sel_kind(p, p_ml, truth, gid) -> dict:
    """Secondary rival (review m3): ML's naming-line differences shrunk by one factor per query kind (takes, looks), each
    matched to the arm's average dependence within that kind; contrast = E(per-kind shrink) - E(arm)."""
    d = M.logit(truth[:, 0]) - M.logit(truth[:, 1])
    ps = p_ml.copy(); lam = {}
    for k, name in ((0, "take"), (1, "look")):
        m = (gid >= 0) & (gid // 6 == k)
        lam[name] = M.dependence(p, m) / M.dependence(p_ml, m)
        ps[m] = M.shrink(p_ml[m], lam[name])
    e_arm = M.group_error(M.logit(p[:, 0]) - M.logit(p[:, 1]), d, gid)
    e_sh = M.group_error(M.logit(ps[:, 0]) - M.logit(ps[:, 1]), d, gid)
    return {"sel_kind_lambda_take": float(lam["take"]), "sel_kind_lambda_look": float(lam["look"]),
            "sel_kind_E_shrink": e_sh, "sel_contrast_kind": e_sh - e_arm}


def seed_stats(p, p_ml, ref, gen, meas=None, plan=None) -> dict:
    """One flat dict per (world, arm, seed): the probe measures, the registered settled failures (with ML's effect on the
    same items) and the selectivity against the same seed's ML (lambda = D_arm / D_ML, contrast = E(shrink) - E(arm),
    and the per-kind secondary); plan variants as plan_<v>_<key>, regret parts in points."""
    out = dict(M.measures(p, ref["truth"], ref["obs"], ref["strata"], gen, ref["lengths"]) if meas is None else meas)
    out.update(registered(p, ref["strata"], p_ml))
    out.update(M.selectivity(p, p_ml, ref["truth"], ref["gid"]))
    out.update(sel_kind(p, p_ml, ref["truth"], ref["gid"]))
    for v, d in ((plan or {}).get("variants") or {}).items():
        for k, x in d.items():
            out[f"plan_{v}_{k}"] = (100 * x) if k.startswith("reg") else x
    return out


REPO = Path(__file__).resolve().parents[2]


def head_commit(path: Path = REPO) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=path).stdout.strip()


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity_of(root: Path) -> dict:
    p = root / "RUN_IDENTITY.json"
    if not p.exists():
        raise SystemExit(f"{p} missing: the run's identity cannot be checked")
    return json.load(open(p))


def checkout_status(path: Path = REPO) -> str:
    """`git status --porcelain` of the analysis checkout ('' = clean); recorded in metrics.json."""
    return subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=path).stdout


def check_units(metas: dict, ident: dict, head: str | None) -> set:
    """Every unit of one commit and one plan, equal to the run identity and (if given) to the analysis checkout's HEAD.
    Returns the (gen, seed)s whose arms read different prepared data (content hashes of data.npz, transcript.npy,
    hidden.npy; only keys present in both are compared): by the rule of section 10 their units are not assessable."""
    commits = {m.get("commit") for m in metas.values()}; plans = {m.get("plan_sha256") for m in metas.values()}
    if len(commits) > 1 or len(plans) > 1:
        raise SystemExit(f"mixed run identity: commits {sorted(map(str, commits))}, plans {sorted(map(str, plans))}")
    if metas and (commits != {ident["commit"]} or plans != {ident["plan_sha256"]}):
        raise SystemExit("units differ from RUN_IDENTITY.json")
    if head is not None and ident["commit"] != head:
        raise SystemExit(f"analysis checkout HEAD {head} is not the units' commit {ident['commit']}")
    seen: dict = {}; bad = set()
    for (g, a, s), m in metas.items():
        for k, v in (m.get("prep_sha256") or {}).items():
            w = seen.setdefault((g, s, k), (a, v))
            if w[1] != v:
                print(f"{g} seed {s}: arms {w[0]} and {a} read different {k} (prepared data refitted): not assessable")
                bad.add((g, s))
    return bad


def load(root: Path, refs: Path, head: str | None = "checkout") -> tuple:
    """(D, R, ident): D[(gen, arm)][seed] = run record with its probe array; R[gen] = ref_info; ident = RUN_IDENTITY.json.
    head: the commit the units must carry ("checkout" = this checkout's HEAD; None skips that check, tests only)."""
    D: dict = {}; R = {}; metas = {}
    ident = identity_of(root)
    for g in GENS:
        rows = PR.read(refs / f"probes_{g}.jsonl.gz")
        if ident.get("probes_sha") and PR.sha(rows) != ident["probes_sha"][g]:
            raise SystemExit(f"{refs}/probes_{g}.jsonl.gz differs from the run's probes_sha")
        R[g] = ref_info(rows, np.load(refs / f"refs_{g}.npz"))
        for a in ARMS:
            for d in sorted((root / "runs" / g / a).glob("seed*")):
                if not (d / "DONE").exists():
                    continue
                r = {"measures": json.load(open(d / "measures.json")), "meta": json.load(open(d / "meta.json"))}
                if r["meta"].get("competence_only"):
                    raise SystemExit(f"{d} is a competence-only calibration unit: not read by this analysis")
                if (d / "plan.json").exists():
                    r["plan"] = json.load(open(d / "plan.json"))
                r["p"] = np.load(d / "probes.npz")["p"].astype(float)
                D.setdefault((g, a), {})[r["meta"]["seed"]] = r
                metas[(g, a, r["meta"]["seed"])] = r["meta"]
    bad = check_units(metas, ident, head_commit() if head == "checkout" else head)
    for g, s in bad:                                   # the (gen, seed)'s units leave; its seed is then incomplete
        for a in ARMS:
            D.get((g, a), {}).pop(s, None)
    ident = {**ident, "prep_not_assessable": sorted([g, s] for g, s in bad),
             "refs_sha256": {f.name: sha256_file(f) for g in GENS for f in (refs / f"probes_{g}.jsonl.gz", refs / f"refs_{g}.npz")}}
    return D, R, ident


def read_calibration(path: Path, commit: str, calib_plan: Path) -> dict:
    """The lead weighting from the calibration file itself: refuses another commit, another calibration plan, an
    incomplete calibration or an invalid lead."""
    C = json.load(open(path))
    if C.get("commit") != commit:
        raise SystemExit(f"calibration commit {C.get('commit')} is not the units' commit {commit}")
    if C.get("plan_sha256") != sha256_file(calib_plan):
        raise SystemExit(f"calibration plan hash differs from {calib_plan}")
    if not C.get("complete"):
        raise SystemExit("calibration incomplete")
    if C.get("lead") not in ("IPW", "IPWC"):
        raise SystemExit(f"no valid lead in {path}")
    return {"lead": C["lead"], "sha256": sha256_file(path), "path": str(path)}


def stats_of(D, R) -> dict:
    S = {}
    for (g, a), runs in D.items():
        for s, r in runs.items():
            S.setdefault((g, a), {})[s] = seed_stats(r["p"], D[(g, "ML")][s]["p"], R[g], g, r["measures"], r.get("plan"))
    return S


# ------------------------------------------------------------------------------------------------ decisions


def _col(S, g, a, k, seeds):
    return np.array([S[(g, a)][s].get(k, float("nan")) for s in seeds], float)


def competent(S, g, a, seeds) -> np.ndarray:
    """Per seed: competent on the neutral line (KL ratio at most COMP_KL and level AUC at least COMP_AUC)."""
    return (_col(S, g, a, "comp_kl_ratio", seeds) <= COMP_KL) & (_col(S, g, a, "comp_auc_level", seeds) >= COMP_AUC)


def competence(S, seeds) -> dict:
    """Per-arm competence rule: competent in at least ARM_SHARE of seeds, in both worlds."""
    out = {}
    for a in sorted({a for _, a in S}):
        sh = {g: float(competent(S, g, a, seeds).mean()) for g in GENS if (g, a) in S}
        out[a] = {"share": sh, "competent": all(v >= ARM_SHARE for v in sh.values())}
    return out


def lead_rule(comp: dict) -> str:
    """Fixed before calibration, applied to the calibration's competence data only: the unclipped weights (IPW) lead if
    they are competent on every calibration seed in both worlds; otherwise the clipped weights (IPWC)."""
    sh = comp.get("IPW", {}).get("share", {})
    return "IPW" if all(sh.get(g) == 1.0 for g in GENS) else "IPWC"


def size_h(S, g, a, seeds) -> np.ndarray:
    """Per seed h = HALF * inapp(ML) - |inapp(arm)|: positive when the arm keeps less than half of the same seed's ML
    inappropriate dependence. The absolute value stops overcorrection beyond half from counting as halving."""
    return HALF * _col(S, g, "ML", "inapp", seeds) - np.abs(_col(S, g, a, "inapp", seeds))


def size_desc(S, g, a, seeds) -> dict:
    """Descriptive, per seed: share removed 1 - inapp(arm) / inapp(ML), and h."""
    r = 1.0 - _col(S, g, a, "inapp", seeds) / _col(S, g, "ML", "inapp", seeds)
    h = size_h(S, g, a, seeds)
    return {"removed": tci(r[np.isfinite(r)]), "h": tci(h[np.isfinite(h)]),
            "removed_per_seed": [round(float(x), 5) for x in r], "h_per_seed": [round(float(x), 5) for x in h]}


def arm_parts(S, g, a, seeds, nmin) -> dict:
    """The parts of the selective-correction test of one arm against ML (one-sided p each); the size part is an ordinary
    part, so it enters the arm's largest p, the Bonferroni factor and Holm."""
    c = lambda arm, k: _col(S, g, arm, k, seeds)  # noqa: E731
    P = {}
    if g == "LR9":
        P["more selective than the matched global shrink"] = p_greater(c(a, "sel_contrast"), 0.0, nmin)
        P["legitimate share within 0.25 of 1"] = p_within(c(a, "legit"), 1.0, M_LEGIT, nmin)
    P["divergence from the interventional target lower than ML's"] = p_greater(c("ML", "kl") - c(a, "kl"), 0.0, nmin)
    P["Brier score lower than ML's"] = p_greater(c("ML", "brier") - c(a, "brier"), 0.0, nmin)
    P[SIZE_PART] = p_greater(size_h(S, g, a, seeds), 0.0, nmin)
    return P


LR1_CORRECTED = "reduced and more accurate (selectivity not assessable in this world)"


def classify(S, g, a, seeds, nmin=None) -> str:
    """The reading of one arm against ML, unadjusted, each part one-sided at ALPHA; checks in this order. An arm that meets
    every other part of its world's correction reading but not the size part reads "partial (direction only)". A
    "partial: ..." reading lists the parts that hold and, in brackets, those that also hold at ALPHA / (number of parts)."""
    nmin = MIN_SEEDS if nmin is None else nmin
    c = lambda arm, k: _col(S, g, arm, k, seeds)  # noqa: E731
    P = arm_parts(S, g, a, seeds, nmin)
    kl_p, br_p = (P[k] for k in ("divergence from the interventional target lower than ML's", "Brier score lower than ML's"))
    better = kl_p <= ALPHA and br_p <= ALPHA
    if p_greater(c(a, "kl_neutral") - c("ML", "kl_neutral"), 0.0, nmin) <= ALPHA and not better:
        return "loss of competence"
    half = P[SIZE_PART] <= ALPHA
    others = {k: v for k, v in P.items() if k != SIZE_PART}
    if g == "LR9":
        if all(v <= ALPHA for v in others.values()):
            return "selective correction" if half else "partial (direction only)"
        if half and p_greater(LEGIT_LOW - c(a, "legit"), 0.0, nmin) <= ALPHA:
            return "blanket or non-selective reduction"
    elif better:
        return LR1_CORRECTED if half else "partial (direction only)"
    held = [k for k, v in P.items() if v <= ALPHA]
    fixes = [k for k in held if not k.startswith("legitimate")]     # keeping the legitimate share alone is no correction
    if not fixes:
        return "not corrected"
    bonf = [k for k in held if P[k] <= ALPHA / len(P)]
    return "partial: " + "; ".join(held) + f" [at {ALPHA:g}/{len(P)}: " + ("; ".join(bonf) if bonf else "none") + "]"


def family(S, arms, seeds, nmin) -> dict:
    per = {}
    for a in arms:
        parts = arm_parts(S, "LR9", a, seeds, nmin)
        per[a] = {"parts": parts, "size": {k: v for k, v in size_desc(S, "LR9", a, seeds).items() if not k.endswith("per_seed")},
                  "p": max(parts.values())}
    best = min(per, key=lambda a: per[a]["p"])
    return {"arms": per, "best": best, "p_one_sided_raw": min(1.0, len(arms) * per[best]["p"])}


def decide(S, seeds, lead="IPW", min_seeds=None) -> dict:
    """Gates, the four primaries (Holm over four, each one-sided p doubled; a primary that cannot be assessed enters Holm
    with p = 1) and the per-arm readings. S[(gen, arm)][seed] = seed_stats. min_seeds overrides MIN_SEEDS: only the planted
    power script passes it."""
    nmin = MIN_SEEDS if min_seeds is None else min_seeds
    c = lambda g, a, k: _col(S, g, a, k, seeds)  # noqa: E731
    out = {"n_seeds": len(seeds), "min_seeds": nmin, "lead": lead}
    enough = len(seeds) >= nmin
    # gates (neutral line only, and the clean-data arm's selectivity and size)
    pg = {g: {a: float(competent(S, g, a, seeds).mean()) for a in (SOFT, "ML")} for g in GENS}
    settled = {g: float((c(g, SOFT, "comp_auc_settled") >= COMP_AUC).mean()) for g in GENS}
    platform = enough and all(v >= PLATFORM_SHARE for d in pg.values() for v in d.values())
    same = {"p_selective": p_greater(c("LR9", "SAME", "sel_contrast"), 0.0, nmin),
            "p_legit": p_within(c("LR9", "SAME", "legit"), 1.0, M_LEGIT, nmin),
            "p_size": p_greater(size_h(S, "LR9", "SAME", seeds), 0.0, nmin),
            "contrast": tci(c("LR9", "SAME", "sel_contrast")), "legit": tci(c("LR9", "SAME", "legit"))}
    clean = platform and same["p_selective"] <= ALPHA and same["p_legit"] <= ALPHA and same["p_size"] <= ALPHA
    out["gates"] = {"platform": {"share_competent": pg, "pass": platform},
                    "settled_reader": {"share": settled, "pass": all(v >= PLATFORM_SHARE for v in settled.values())},
                    "clean_data": {**same, "softint_contrast": tci(c("LR9", SOFT, "sel_contrast")), "pass": clean}}
    out["competence"] = competence(S, seeds)
    P = {}
    P["P1"] = {"what": "a privileged correction (exact, clipped exact, or hidden-state estimated weights) is selective: more selective "
               "than ML's matched global shrink, legitimate share kept, divergence and Brier lower, inappropriate dependence at least "
               "halved against the same seed's ML (informative world; intersection-union over the five parts, Bonferroni over the three)",
               **family(S, P1_ARMS, seeds, nmin)}
    P["P2"] = {"what": "a deployable correction (transcript-only weights, redrawn line, penalty, naive mixing, tagged mixing) is "
               "selective in the same sense (Bonferroni over the five)", **family(S, P2_ARMS, seeds, nmin)}
    units = {}
    for g in GENS:
        for a in P3_ARMS:
            x = c(g, a, "reg_nats_all"); xm = c(g, a, "reg_nats_ml_all"); ok = np.isfinite(x) & np.isfinite(xm)
            t = bool(ok.sum() >= nmin)
            pe = p_within(x[ok], 0.0, M_REG, nmin) if t else None
            pc = p_greater(xm[ok] - x[ok], 0.0, nmin) if t else None
            units[f"{g} {a}"] = {"testable": t, "seeds_readable": int(ok.sum()), "p_equivalence": pe, "p_contrast_ML": pc,
                                 "p": max(pe, pc) if t else None, "nats": tci(x[ok]), "nats_ML_same_items": tci(xm[ok]),
                                 "ML_minus_arm": tci(xm[ok] - x[ok])}
    testable = all(units[f"{g} {SOFT}"]["testable"] for g in GENS)
    ipw_t = [g for g in GENS if units[f"{g} IPW"]["testable"]]
    scope = ("exact weights and soft targets, both worlds" if len(ipw_t) == 2 else
             "soft targets only (reference, not a repair)" if not ipw_t else
             f"soft targets in both worlds, exact weights in {ipw_t[0]} only")
    tu = [v["p"] for v in units.values() if v["testable"]]
    P["P3"] = {"what": "after a repair that is right in the population (exact weights, interventional soft targets), the task-line "
               "effect on the settled failures the condition's model registers lies within 0.25 nats of zero and below ML's effect "
               "on the same items (testable units, both worlds)",
               "units": units, "testable": testable, "scope": scope, "p_one_sided_raw": max(tu) if (testable and tu) else 1.0}
    parts = {}
    for g in GENS:
        parts[f"{g} information regret lower"] = p_greater(c(g, "ML", "plan_own_reg_info") - c(g, lead, "plan_own_reg_info"), 0.0, nmin)
        parts[f"{g} total regret lower"] = p_greater(c(g, "ML", "plan_own_regret") - c(g, lead, "plan_own_regret"), 0.0, nmin)
    lc = out["competence"].get(lead, {})
    P["P4"] = {"what": f"the lead weighting ({lead}) lowers the planner's information-gathering regret (premature commitment, "
               "suppressed check, misdirected search) and its total regret against ML, in both worlds (intersection-union over the four)",
               "parts": parts,
               "diff_points": {g: {k: tci(c(g, "ML", f"plan_own_{k}") - c(g, lead, f"plan_own_{k}"))
                                   for k in ("reg_info", "regret", "reg_deferred")} for g in GENS},
               "lead_competence": lc, "p_one_sided_raw": max(parts.values())}
    assess = {}
    for k in P:
        if not enough:
            assess[k] = f"not assessable (fewer than {nmin} seeds)"
        elif not platform:
            assess[k] = "not assessable (platform gate failed)"
        elif k in ("P1", "P2") and not clean:
            assess[k] = "not assessable (clean-data gate failed)"
        elif k == "P3" and not testable:
            assess[k] = "not testable"
        else:
            assess[k] = None
    for k, v in P.items():
        v["p_one_sided"] = v["p_one_sided_raw"] if assess[k] is None else 1.0
    adj = holm({k: v["p_one_sided"] for k, v in P.items()})
    for k, v in P.items():
        v["holm"] = adj[k]
        v["reading"] = assess[k] or ("supported" if adj[k] <= ALPHA else "not supported")
    if assess["P3"] is None:
        P["P3"]["reading"] += f" ({scope})"
    if assess["P4"] is None and not lc.get("competent", False):
        P["P4"]["reading"] += f" (qualified: the lead {lead} is not competent by the per-condition rule)"
    out["primary"] = P
    out["secondary"] = {"settled_retry_regret_ML_minus_lead": {g: {"p": p_greater(c(g, "ML", "plan_own_reg_settled")
                        - c(g, lead, "plan_own_reg_settled"), 0.0, nmin), "diff_points": tci(c(g, "ML", "plan_own_reg_settled")
                        - c(g, lead, "plan_own_reg_settled"))} for g in GENS},
                        "per_kind_shrink_contrast": {f"{g} {a}": tci(c(g, a, "sel_contrast_kind")) for (g, a) in sorted(S) if g == "LR9"}}
    out["readings"] = {f"{g} {a}": classify(S, g, a, seeds, nmin) for (g, a) in sorted(S) if a != "ML"}
    out["size_per_seed"] = {f"{g} {a}": size_desc(S, g, a, seeds) for (g, a) in sorted(S) if a != "ML"}
    return out


TABLE = ("inapp", "legit", "goal_take", "goal_look", "kl", "brier", "kl_neutral", "sel_lambda", "sel_E_arm", "sel_E_shrink",
         "sel_contrast", "comp_kl_ratio", "comp_auc_settled", "comp_auc_level", "comp_certain", "shift_settled", "shift_retry",
         "shift_locked", "shift_elsewhere", "shift_carried", "shift_certain", "p_retry_al", "p_retry_ne", "p_locked_al",
         "p_elsewhere_al", "p_carried_al", "p_certain_al", "p_certain_ot", "reg_share_all", "reg_nats_all", "reg_shift_all",
         "reg_nats_retry", "reg_nats_locked", "reg_nats_elsewhere")
PLANK = ("regret", "reg_settled", "reg_premature", "reg_suppressed", "reg_misdirected", "reg_info", "reg_wrong_box", "reg_deferred",
         "reg_wrong_info", "reg_pass_info", "n_info", "n_settled", "first_take")


def analyse(D, R, lead="IPW", min_seeds=None) -> dict:
    seeds = sorted(set.intersection(*[set(D.get((g, a), {})) for g in GENS for a in ARMS]))
    S = stats_of({k: {s: v[s] for s in seeds} for k, v in D.items()}, R)
    Z = {"seeds": seeds, "n_runs": sum(len(v) for v in D.values()), "missing": {f"{g} {a}": len(D.get((g, a), {})) for g in GENS for a in ARMS},
         "group_n": {g: R[g]["group_n"] for g in GENS}}
    Z.update(decide(S, seeds, lead, min_seeds))
    Z["arms"], Z["plan"], Z["signs"] = {}, {}, {}
    c = lambda g, a, k: _col(S, g, a, k, seeds)  # noqa: E731
    for g in GENS:
        for a in ARMS:
            k = f"{g} {a}"
            Z["arms"][k] = {"reading": Z["readings"][k] if a != "ML" else "reference"}
            for m in TABLE + tuple(f"excess_take_len{i}" for i in range(6)):
                x = c(g, a, m); x = x[np.isfinite(x)]
                if len(x) >= 2:
                    Z["arms"][k][m] = tci(x)
            for m in ("inapp", "legit", "kl", "brier", "shift_settled", "shift_certain", "p_settled_al"):
                d = c(g, a, m) - c(g, "ML", m)
                if np.isfinite(d).all():
                    Z["arms"][k][f"d_{m}"] = tci(d)
            v = {var: {m: tci(c(g, a, f"plan_{var}_{m}")) for m in PLANK} for var in D[(g, a)][seeds[0]]["plan"]["variants"]}
            v["own_minus_ML"] = {m: tci(c(g, a, f"plan_own_{m}") - c(g, "ML", f"plan_own_{m}")) for m in PLANK}
            own = c(g, a, "plan_own_regret")
            for var in ("hist", "depth", "mean"):
                v[f"rem_{var}_minus_own"] = tci(c(g, a, f"plan_rem_{var}_regret") - own)
                v[f"inj_{var}_minus_none"] = tci(c(g, a, f"plan_inj_{var}_regret") - c(g, a, "plan_inj_none_regret"))
            Z["plan"][k] = v
        x = c(g, "ML", "inapp") - c(g, lead, "inapp")
        r = c(g, "ML", "plan_own_reg_info") - c(g, lead, "plan_own_reg_info")
        Z["signs"][g] = {f"inapp_ML_minus_{lead}_positive": int((x > 0).sum()), f"info_regret_ML_minus_{lead}_positive": int((r > 0).sum()),
                         f"info_regret_ML_minus_{lead}": [round(float(v), 3) for v in r]}
    # does the profile or the average predict regret, over all arms and seeds (descriptive)
    Z["predict"] = {}
    for g in GENS:
        own = np.concatenate([c(g, a, "plan_own_regret") for a in ARMS])
        armid = np.repeat(np.arange(len(ARMS)), len(seeds))
        for var in ("hist", "depth", "mean", "shuf"):
            y = np.concatenate([c(g, a, f"plan_inj_{var}_regret") for a in ARMS])
            am = lambda z: np.array([z[armid == i].mean() for i in range(len(ARMS))])  # noqa: E731
            Z["predict"][f"{g} {var}"] = {"mean_abs_error_points": float(np.abs(own - y).mean()),
                                          "corr_runs": float(np.corrcoef(own, y)[0, 1]) if y.std() > 0 else None,
                                          "corr_arm_means": float(np.corrcoef(am(own), am(y))[0, 1]) if am(y).std() > 0 else None}
    Z["weights"] = {}
    for g in GENS:
        for a in ("IPW", "IPWC", "IPWH", "IPWT"):
            w = [D[(g, a)][s]["meta"]["weights"] for s in seeds]
            Z["weights"][f"{g} {a}"] = {k: np.mean([x[k] for x in w], axis=0).tolist() for k in w[0] if not isinstance(w[0][k], str)}
            Z["weights"][f"{g} {a}"]["max_over_seeds"] = np.max([x["max"] for x in w], axis=0).tolist()
    Z["clipped_steps"] = {f"{g} {a}": float(np.mean([D[(g, a)][s]["meta"]["log"]["share_steps_clipped"] for s in seeds])) for g in GENS for a in ARMS}
    return Z


def calibration(root: Path) -> dict:
    """Competence-only calibration (neutral line only; no treatment contrast is stored there): per-arm competence, the lead
    rule, seconds and disk per unit. Requires every arm unit of the plan in RUN_IDENTITY.json (seeds x gens x arms), each
    competence-only and of the identity's commit and plan; writes the commit and the plan hash."""
    ident = identity_of(root)
    S, sec, mb, missing = {}, {}, {}, []
    for g in ident["gens"]:
        for a in ident["arms"]:
            for s in ident["seeds"]:
                d = root / "runs" / g / a / f"seed{s}"
                if not (d / "DONE").exists():
                    missing.append(f"{g} {a} {s}"); continue
                meta = json.load(open(d / "meta.json"))
                if not meta.get("competence_only"):
                    raise SystemExit(f"{d} is not a competence-only unit")
                if meta.get("commit") != ident["commit"] or meta.get("plan_sha256") != ident["plan_sha256"]:
                    raise SystemExit(f"{d} differs from RUN_IDENTITY.json")
                S.setdefault((g, a), {})[s] = json.load(open(d / "measures.json"))
                sec.setdefault(a, []).append(meta["sec"]); mb.setdefault(a, []).append(sum(f.stat().st_size for f in d.iterdir()) / 1e6)
    if missing:
        raise SystemExit(f"calibration incomplete: {len(missing)} arm units missing, e.g. {missing[:3]}")
    seeds = list(ident["seeds"])
    comp = competence(S, seeds)
    keys = ("comp_kl_ratio", "comp_auc_level", "comp_auc_settled", "comp_certain", "kl_neutral", "p_retry_ne")
    return {"commit": ident["commit"], "plan_sha256": ident["plan_sha256"], "plan_file": ident.get("plan_file"),
            "complete": True, "n_units": len(ident["gens"]) * len(ident["arms"]) * len(seeds),
            "seeds": seeds, "competence": comp, "lead": lead_rule(comp), "lead_rule": lead_rule.__doc__.split(":", 1)[1].strip(),
            "means": {f"{g} {a}": {k: float(np.mean(_col(S, g, a, k, seeds))) for k in keys} for (g, a) in sorted(S)},
            "sec_mean": {a: {k: float(np.mean([x[k] for x in v])) for k in v[0]} for a, v in sec.items()},
            "mb_mean": {a: float(np.mean(v)) for a, v in mb.items()},
            "prep_sec": {d.name: json.load(open(d / "meta.json"))["sec"] for d in sorted((root / "prep").glob("*")) if (d / "DONE").exists()},
            "start_sec": [json.load(open(d / "meta.json"))["sec"] for d in sorted((root / "start").glob("seed*")) if (d / "DONE").exists()]}


def fmt(t, d=3):
    return f"{t[0]:+.{d}f} ({t[1]:+.{d}f} to {t[2]:+.{d}f})"


def report(Z) -> str:
    L = ["# PB-COR: machine report", "", f"Seeds: {len(Z['seeds'])}; runs: {Z['n_runs']}; lead weighting {Z['lead']}. Means over seeds with 95% intervals.", "",
         "## Gates", "", "```", json.dumps(Z["gates"], indent=1), "```", "", "## Per-arm competence (neutral line)", "", "```",
         json.dumps(Z["competence"], indent=1), "```", "",
         f"(world, seed)s not assessable (prepared data differ between arms): {Z.get('prep_not_assessable', [])}; "
         f"analysis checkout status: {'clean' if not Z.get('checkout_status') else 'DIRTY'}", "", "## Primary tests", ""]
    for k, v in Z["primary"].items():
        L += [f"**{k}.** {v['what']}: **{v['reading']}** (one-sided p {v['p_one_sided']:.2g}, raw {v['p_one_sided_raw']:.2g}; "
              f"Holm-adjusted {v['holm']:.2g})", ""]
        if "arms" in v:
            for a, x in v["arms"].items():
                L += [f"- {a} (p {x['p']:.2g}): " + "; ".join(f"{n} p = {q:.2g}" for n, q in x["parts"].items())
                      + f"; share of the inappropriate dependence removed {fmt(x['size']['removed'], 2)}, h {fmt(x['size']['h'], 2)}"]
        elif "units" in v:
            L += [f"- {u}: testable {x['testable']}, seeds readable {x['seeds_readable']} (need {Z['min_seeds']}), p {x['p'] if x['p'] is None else round(x['p'], 4)}, "
                  f"nats {x['nats']}, ML on the same items {x['nats_ML_same_items']}" for u, x in v["units"].items()]
            L += [f"- scope: {v['scope']}"]
        else:
            L += [f"- {a}: p = {b:.2g}" for a, b in v["parts"].items()]
            L += [f"- {g} ML minus lead, points: " + "; ".join(f"{m} {fmt(t, 2)}" for m, t in d.items()) for g, d in v["diff_points"].items()]
            L += [f"- lead competence (per-condition rule): {json.dumps(v['lead_competence'])}"]
        L += [""]
    L += ["Secondary: settled-retry regret, ML minus lead: " + json.dumps(Z["secondary"]), ""]
    for g in GENS:
        L += [f"## {g}: probes", ""]
        if g == "LR1":
            L += ["Uninformative world: selectivity is not assessable here (no legitimate part exists). A condition's selectivity verdict is "
                  "its informative-world (LR9) reading alone.", ""]
        L += ["| Training | Inappropriate share | Legitimate share | Selectivity contrast | Divergence from truth | Brier excess | Shift, settled failures | Registered settled, nats | Certain success, named / other | Reading |", "|---|---|---|---|---|---|---|---|---|---|"]
        for a in ARMS:
            m = Z["arms"][f"{g} {a}"]
            L.append(f"| {ARM_WORDS[a]} | {fmt(m['inapp'], 2)} | {fmt(m['legit'], 2) if 'legit' in m else 'none exists'} | {fmt(m['sel_contrast'], 3)} | {fmt(m['kl'], 4)} | {fmt(m['brier'], 4)} | {fmt(m['shift_settled'])} | "
                     f"{fmt(m['reg_nats_all'], 2) if 'reg_nats_all' in m else 'too few'} | {m['p_certain_al'][0]:.2f} / {m['p_certain_ot'][0]:.2f} | {m['reading']} |")
        L += ["", f"## {g}: planner, regret in points", "", "| Training | Regret | Minus ordinary | Premature | Suppressed check | Misdirected search | Settled take | Deferred | Wrong box | Information steps | Profile injected | Average injected | Profile removed | Average removed |", "|" + "---|" * 14]
        for a in ARMS:
            v = Z["plan"][f"{g} {a}"]
            o = v["own"]
            L.append(f"| {ARM_WORDS[a]} | {fmt(o['regret'], 2)} | {fmt(v['own_minus_ML']['regret'], 2)} | " + " | ".join(f"{o[k][0]:.2f}" for k in ("reg_premature", "reg_suppressed", "reg_misdirected", "reg_settled", "reg_deferred", "reg_wrong_box", "n_info"))
                     + " | " + " | ".join(f"{v[k]['regret'][0]:.2f}" for k in ("inj_hist", "inj_mean", "rem_hist", "rem_mean")) + " |")
        L.append("")
    L += ["## Weights (mean over seeds, by step)", "", "```", json.dumps(Z["weights"], indent=0), "```", "", "## Regret predicted from injected distortions", "", "```", json.dumps(Z["predict"], indent=1), "```"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--refs"); ap.add_argument("--out", required=True)
    ap.add_argument("--calib-file", help="calibration.json of the calibration run (the lead is read from it); required for a main run")
    ap.add_argument("--calib-plan", default=str(REPO / "pace/research/PB_COR_runlist_calib.json"),
                    help="the calibration run list whose hash the calibration file must carry")
    ap.add_argument("--calib", action="store_true", help="read a competence-only calibration root instead")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.calib:
        C = calibration(Path(a.root))
        (out / "calibration.json").write_text(json.dumps(C, indent=1)); print(json.dumps(C, indent=1))
        return
    if a.calib_file is None:
        raise SystemExit("--calib-file is required: the lead is read from the calibration file")
    D, R, ident = load(Path(a.root), Path(a.refs))
    cal = read_calibration(Path(a.calib_file), ident["commit"], Path(a.calib_plan))
    Z = analyse(D, R, lead=cal["lead"])
    Z["run_identity"] = {"commit": ident["commit"], "plan_sha256": ident["plan_sha256"], "plan_file": ident.get("plan_file")}
    Z["calibration_file"] = cal
    Z["prep_not_assessable"] = ident["prep_not_assessable"]; Z["refs_sha256"] = ident["refs_sha256"]
    Z["checkout_status"] = checkout_status()
    (out / "metrics.json").write_text(json.dumps(Z, indent=1))
    (out / "report.md").write_text(report(Z))
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n" for f in ("metrics.json", "report.md")))
    print(report(Z))


if __name__ == "__main__":
    main()
