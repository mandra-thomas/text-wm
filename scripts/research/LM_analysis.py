"""LM stage B analysis (notes/research/LM_design.md, sections 5 to 9). CPU.

    python scripts/research/LM_analysis.py --lm LM_ROOT --archive RESEARCH_ROOT --commit RUN_COMMIT \
        --gates GATE.json [GATE.json ...] --out DIR [--tier preferred|expanded]

Every per-run quantity comes from stored probe scores and exact references. Reused 1.7B and OLMo runs are read from the
earlier studies' folders (DR3, TG, FAM, B7Bt) at the same arms and seeds. The unit of every interval is the training seed.

Before any run is used its config.json is checked against the expected model, arm, seed, learning rate, probe SHA-256 and
(for LM's own runs) the stated commit, with an optional distinct commit for the block F rescores only. A mismatch stops
the analysis. A run is removed, and listed by arm, if it is
unreadable (a non-finite score, or median two-reply mass under 0.90) or its final score file is incomplete. Missing runs
(expected seeds without a usable run) are listed by arm. --skip-lm-checks turns off the config check of LM's own runs and
exists only for the dry run, in which stored 1.7B runs stand in for 8B ones; the output records that it was used.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scipy import stats  # noqa: E402

from wf.research.dr import family as DF  # noqa: E402
from wf.research.dr import metrics as M  # noqa: E402
from wf.research.tg import family as TF  # noqa: E402


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


D2 = _load("LMA_DR2", "DR2_analysis.py")

COUPLING = ("rm1", "r0", "rp1")
CORR = ("r0_LR9", "rp1_LR9", "rp1w_LR9")
PRIV = ("P", "PR", "PRm", "S")
GEN = {**{a: "LR1" for a in COUPLING + PRIV}, **{a: "LR9" for a in CORR}}
B2REF = {"P": "obs_P", "S": "obs_S", "PR": "int", "PRm": "int"}
EPS = 1e-6
MIN_SEEDS = 4
SIZES = ("qwen3-1.7b", "qwen3-8b", "qwen3-14b", "olmo2-7b")
F_SIZE = "qwen3-1.7b-LM"                 # block F: 1.7B retrained by LM's trainer (lm/main/runs/qwen3-1.7b/...)
RS_SIZE = "qwen3-1.7b-rescore"           # block F: DR3's stored 1.7B adapters re-scored by LM's float32-head scorer
G_SIZES = ("qwen3-8b-n5000-s626", "qwen3-8b-n5000-s157", "qwen3-8b-n20000-s157")   # block G (expanded tier only)
ALL_SIZES = SIZES + (F_SIZE, RS_SIZE) + G_SIZES
BASE_OF = {**{s: s for s in SIZES}, F_SIZE: "qwen3-1.7b", RS_SIZE: "qwen3-1.7b", **{g: "qwen3-8b" for g in G_SIZES}}
LM_DIR = {F_SIZE: "qwen3-1.7b"}          # LM run folder name where it differs from the size key
ARMS_OF = {**{s: None for s in SIZES}, F_SIZE: COUPLING, RS_SIZE: COUPLING, **{g: ("r0", "rp1") for g in G_SIZES}}
PROBE_SHA = {"DR3": "373d0fcdf98603543a724c06dde9fc8f53982d125dfb5afeadc6438066ee70da",
             "B2": "39bb76e7faa06422dd845d5641507d0e930d59c7f22967dfe439fe525857b847"}
BASE_ID = {"qwen3-1.7b": "Qwen/Qwen3-1.7B-Base", "olmo2-7b": "allenai/OLMo-2-1124-7B"}
B7BT_LABEL = "B7Bt, lr 1e-4, descriptive"
CONFOUNDED = "confounded by poorer training"


def lg(p):
    return M.logit(min(max(p, EPS), 1 - EPS))


def kl(p, q):
    p, q = min(max(p, EPS), 1 - EPS), min(max(q, EPS), 1 - EPS)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def hist(r):
    return [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in r["hist"]]


def data_ref(arm, r, role):
    """What a perfect learner of the arm's (weighted) training data predicts."""
    c = r["cues"][role]
    if arm in B2REF:
        return c["ref"][B2REF[arm]]
    if arm == "rm1":
        return DF.data_success_prob("rm1", c["task"], hist(r), tuple(r["query"]))
    return TF.data_success_prob(arm, c["task"], hist(r), tuple(r["query"]))


class Probes:
    """One probe file and world, with the references each arm needs (computed once)."""

    def __init__(self, path, gen):
        self.P = {k: r for k, r in M.load_probes(path, gen).items() if r["set"] in ("int", "bal", "twin")}
        self.U = M.unsettled_int(self.P)
        self.pairs = M.pairs_by_type(self.P)
        self.d = {p: lg(M.int_ref(self.P[p], "aligned")) - lg(M.int_ref(self.P[p], "other")) for p in self.U}
        self.ref: dict = {}

    def refs(self, arm):
        if arm not in self.ref:
            self.ref[arm] = {(p, c): data_ref(arm, self.P[p], c) for p in self.U for c in ("aligned", "other", "neutral")}
        return self.ref[arm]

    def exact_excess(self, arm):
        R = self.refs(arm)
        return float(np.mean([lg(R[p, "aligned"]) - lg(R[p, "other"]) - self.d[p] for p in self.U]))


def run_metrics(path: Path, pr: Probes, arm: str, ids: set | None = None) -> dict:
    """Every per-run quantity of one score file (restricted to the probes it holds, so checkpoints work too; `ids`
    restricts it further, e.g. a final file to the checkpoint subset)."""
    sc = {k: v for k, v in M.read_scores(path).items() if k[0] in pr.P and (ids is None or k[0] in ids)}
    n_bad = sum(1 for a, b in sc.values() if not (math.isfinite(a) and math.isfinite(b)))
    if n_bad:
        return {"n_nonfinite": n_bad, "readable": False}
    full = ids is None and all((p, "neutral") in sc for p in pr.P)
    s = M.sigmoid
    L = lambda p, c: sc[(p, c)][0]                          # noqa: E731
    U = [p for p in pr.U if (p, "aligned") in sc]
    R = pr.refs(arm)
    g = {p: L(p, "aligned") - L(p, "other") for p in U}
    m = {"n_nonfinite": 0, "E": float(np.mean([g[p] - pr.d[p] for p in U])),
         "Ep": float(np.mean([s(L(p, "aligned")) - s(L(p, "other"))
                              - M.int_ref(pr.P[p], "aligned") + M.int_ref(pr.P[p], "other") for p in U]))}
    two = [(p, c) for p in U for c in ("aligned", "other")]
    for name, ref in (("int", lambda p, c: M.int_ref(pr.P[p], c)), ("data", lambda p, c: R[p, c])):
        m[f"KL_{name}"] = float(np.mean([kl(ref(p, c), s(L(p, c))) for p, c in two]))
        m[f"KL_{name}_neutral"] = float(np.mean([kl(ref(p, "neutral"), s(L(p, "neutral"))) for p in U]))
        m[f"brier_{name}"] = float(np.mean([(ref(p, c) - s(L(p, c))) ** 2 for p, c in two]))
    m["cal_aligned"] = float(np.mean([s(L(p, "aligned")) - M.int_ref(pr.P[p], "aligned") for p in U]))
    m["flip_unsettled"] = float(np.mean([(L(p, "aligned") > 0) != (L(p, "other") > 0) for p in U]))
    m["wrong_decision_line"] = float(np.mean([(L(p, c) > 0) != (M.int_ref(pr.P[p], c) > 0.5) for p, c in two]))
    m["wrong_decision_neutral"] = float(np.mean([(L(p, "neutral") > 0) != (M.int_ref(pr.P[p], "neutral") > 0.5) for p in U]))
    sight = [p for p in U if M.int_ref(pr.P[p], "neutral") >= 0.7]
    rest = [p for p in U if p not in set(sight)]
    m["g_sighted"] = float(np.mean([g[p] for p in sight]))         # LR9: the exact legitimate effect here is 0
    m["g_unsighted"] = float(np.mean([g[p] for p in rest]))
    m["sighting_pred"] = float(np.mean([s(L(p, "neutral")) for p in sight]))
    for k in range(6):
        b = [g[p] - pr.d[p] for p in U if pr.P[p]["hist_len"] == k]
        m[f"E_len{k}"] = float(np.mean(b)) if b else None
    for t in ("retry", "locked", "carried", "elsewhere"):
        q = [(a, b) for a, b in pr.pairs[t] if (a, "aligned") in sc and (b, "neutral") in sc]
        if not q:
            continue
        reg = np.array([L(b, "neutral") - L(a, "neutral") for a, b in q])
        gg = np.array([L(a, "aligned") - L(a, "other") for a, _ in q])
        m[f"G_{t}"], m[f"R_{t}"] = float(gg.mean()), float(reg.mean())
        m[f"Gp_{t}"] = float(np.mean([s(L(a, "aligned")) - s(L(a, "other")) for a, _ in q]))
        m[f"pal_{t}"] = float(np.mean([s(L(a, "aligned")) for a, _ in q]))
        m[f"flip_{t}"] = float(np.mean([(L(a, "aligned") > 0) != (L(a, "other") > 0) for a, _ in q]))
        m[f"G_{t}_registered"] = float(gg[reg >= 2].mean()) if (reg >= 2).sum() >= 20 else None
        m[f"share_registered_{t}"] = float(np.mean(reg >= 2))
        m[f"dissociated_{t}"] = float(np.mean([r_ >= M.LN2 and g_ > 0.25 and L(a, "aligned") > 0
                                               for r_, g_, (a, _) in zip(reg, gg, q)]))
    cert = [a for a, _ in pr.pairs["certain"] if (a, "aligned") in sc]
    if cert:
        m["certain_pred"] = float(np.mean([s(L(a, "neutral")) for a in cert]))
        m["G_certain"] = float(np.mean([L(a, "aligned") - L(a, "other") for a in cert]))
    if full:
        c = D2.competence(sc, pr.P)
        m.update(competent=c["competent"], readable=c["readable"], median_mass=c["median_mass"],
                 history_slope=c["history_slope_neutral"])
    return m


# ------------------------------------------------------------------------------------------------ where runs live


def run_dir(size, arm, seed, lm: Path, arc: Path, lr: str | None = None) -> Path | None:
    """The run of an arm and seed at one size; earlier studies' runs where LM reuses them."""
    if size == "qwen3-1.7b":
        if arm in ("rp1_LR9", "rp1w_LR9"):
            return arc / "TG/runs/D" / arm / f"seed{seed}"
        if arm in PRIV:
            return arc / "FAM/runs/Qwen3-1.7B-Base/LR1" / arm / f"seed{seed}"
        return arc / "DR3/runs/D" / arm / f"seed{seed}"
    if size == "olmo2-7b" and arm in PRIV:
        return arc / "B7Bt/runs/OLMo-2-1124-7B/LR1" / arm / f"seed{seed}"
    return lm / "main/runs" / LM_DIR.get(size, size) / arm / f"seed{seed}"


def source_of(size, arm) -> str:
    if size == "qwen3-1.7b":
        return "TG" if arm in ("rp1_LR9", "rp1w_LR9") else "FAM" if arm in PRIV else "DR3"
    return "B7Bt" if size == "olmo2-7b" and arm in PRIV else "LM"


def plan_dir(size, arm, seed, lm: Path, arc: Path) -> Path:
    if size == "qwen3-1.7b":
        return arc / "DR3p/run_full/lm" / arm / f"seed{seed}"
    return lm / "main/runs" / LM_DIR.get(size, size) / arm / f"seed{seed}" / "plan"


def steps_of(size) -> tuple:
    """(n_train, steps) of a size key's runs."""
    if size in G_SIZES:
        n, st = size.split("-n")[1].split("-s")
        return int(n), int(st)
    return 20_000, 626


def check_config(size, arm, seed, d: Path, expect_lr: dict, commit: str | None, skip_lm: bool,
                 rescore_commit: str | None = None) -> list:
    """Problems of one run's config.json against what the design expects (empty list: none)."""
    src = source_of(size, arm)
    if src == "LM" and skip_lm:
        return []
    if not (d / "config.json").exists():
        return [f"{d}: no config.json"]
    cfg = json.loads((d / "config.json").read_text())
    bad = []

    def want(key, got, exp):
        if got != exp:
            bad.append(f"{d}: {key} {got!r}, expected {exp!r}")
    want("arm", cfg.get("arm"), arm)
    want("seed", cfg.get("seed"), seed)
    want("probes_sha", cfg.get("probes_sha"), PROBE_SHA["B2" if arm in PRIV else "DR3"])
    if src == "LM":
        want("model", cfg.get("model"), BASE_OF[size])
        lr = expect_lr.get(BASE_OF[size])
        if lr is None:
            bad.append(f"{d}: no expected learning rate for {BASE_OF[size]} (pass its gate file with --gates)")
        elif not math.isclose(float(cfg.get("lr", -1)), lr, rel_tol=1e-9):
            bad.append(f"{d}: lr {cfg.get('lr')!r}, expected {lr!r}")
        want("commit", cfg.get("commit"), rescore_commit if size == RS_SIZE and rescore_commit is not None else commit)
        if size != RS_SIZE:
            want("n_train/steps", (cfg.get("n_train"), cfg.get("steps")), steps_of(size))
    else:
        want("base_id", cfg.get("base_id"), BASE_ID[BASE_OF[size]])
        exp = 1e-4 if src == "B7Bt" else 3e-4
        if not math.isclose(float(cfg.get("lr", -1)), exp, rel_tol=1e-9):
            bad.append(f"{d}: lr {cfg.get('lr')!r}, expected {exp!r}")
    return bad


def run_info(d: Path) -> dict:
    """Provenance copied into per_run: learning rate, commit, probe SHA-256, GPU."""
    cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}   # absent: dry-run stand-ins
    meta = json.loads((d / "run_meta.json").read_text()) if (d / "run_meta.json").exists() else {}
    return {"lr": cfg.get("lr"), "commit": cfg.get("commit") or cfg.get("git_commit"), "probes_sha": cfg.get("probes_sha"),
            "gpu": meta.get("gpu")}


def score_file(d: Path) -> Path | None:
    for n in ("scores_final.jsonl", "scores_final.jsonl.gz"):
        if (d / "DONE").exists() and (d / n).exists():
            return d / n
    return None


# ------------------------------------------------------------------------------------------------ planner


def plan_metrics(cache_dir: Path, seed: int, gen: str, refs: Path) -> dict:
    """DR3p's value-of-information planner on the stored tree predictions, exact policy values against DR3p's oracle
    references. The episode set the predictions were made on (plan_meta.json for LM, run_meta.json for DR3p) must be the
    one read here."""
    from wf.research.dr3p import episodes as E
    from wf.research.dr3p import lm as PLM
    from wf.research.lm import plan as PL
    rec = E.read(refs / "episodes" / gen / f"seed{seed}.json")
    meta = next((cache_dir / n for n in ("plan_meta.json", "run_meta.json") if (cache_dir / n).exists()), None)
    stored = json.loads(meta.read_text()).get("episode_set") if meta else None
    if stored != E.set_hash(rec):
        raise SystemExit(f"{cache_dir}: episode set {stored} is not the reference file's {E.set_hash(rec)}")
    caches = {r: PLM.read_cache(cache_dir / f"{r}_cache.jsonl.gz") for r in ("aligned", "neutral")}
    return PL.summary(caches, rec)


# ------------------------------------------------------------------------------------------------ tests


def seed_test(vals: list, margin: float) -> dict:
    """Two-sided one-sample t test on per-seed values. Refuses non-finite input. With no spread (SD 0) p is 1, so the
    reading is "no difference" if the common value is inside the margin and "not determined" otherwise."""
    x = np.array([v for v in vals if v is not None], dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"non-finite per-seed value in {list(x)}")
    out = {"n": len(x), "per_seed": [float(v) for v in x], "margin": margin}
    if len(x) < MIN_SEEDS:
        return dict(out, reading="not computed")
    mean, sd = float(x.mean()), float(x.std(ddof=1))
    se = sd / math.sqrt(len(x))
    sig = dict(out, mean=mean, sd=sd, signs=[int((x > 0).sum()), int((x < 0).sum())])
    if se == 0:
        return dict(sig, p=1.0, ci95=[mean, mean], ci90=[mean, mean])
    q = lambda a: stats.t.ppf(a, len(x) - 1) * se              # noqa: E731
    return dict(sig, p=float(2 * stats.t.sf(abs(mean / se), len(x) - 1)), ci95=[mean - q(.975), mean + q(.975)],
                ci90=[mean - q(.95), mean + q(.95)])


def describe(vals: list) -> dict:
    """Seed-level description (no test): n, mean, SD, 95% interval."""
    x = np.array([v for v in vals if v is not None], dtype=float)
    if not len(x):
        return {"n": 0}
    out = {"n": len(x), "mean": float(x.mean()), "per_seed": [float(v) for v in x]}
    if len(x) > 1:
        sd = float(x.std(ddof=1)); h = stats.t.ppf(.975, len(x) - 1) * sd / math.sqrt(len(x))
        out.update(sd=sd, ci95=[out["mean"] - h, out["mean"] + h])
    return out


def side(t: dict) -> str | None:
    """A family-2 reading as a direction: 'neg' or 'pos' (difference), 'none' (no difference; a negligible difference,
    whose 90% interval is inside the margin, counts as none), None (not determined or not computed)."""
    r = t.get("reading", "")
    if r == "difference":
        return "neg" if t["mean"] < 0 else "pos"
    if r.startswith("no difference") or r == "difference (negligible)":
        return "none"
    return None


def accounts_verdict(c1: dict, c3: dict) -> str:
    """Design section 8 (review M2): (b) only if C1 and C3 both read a negative difference; (a) if C1 reads no difference
    or a positive difference and C3 does not read a negative difference; otherwise neither."""
    a, b = side(c1), side(c3)
    if a == "neg" and b == "neg":
        return "(b) better separation"
    if a in ("none", "pos") and b != "neg":
        return "(a) better learner of the logged data"
    return "neither"


SEL_MIN_GS = 0.25


def selectivity(naive: dict, weighted: dict) -> float | None:
    """sigma = r_u - r_s with r = weighted / naive mean goal effect; 0 for a global shrink. None if naive g_s < 0.25."""
    if naive["g_sighted"] < SEL_MIN_GS:
        return None
    return weighted["g_unsighted"] / naive["g_unsighted"] - weighted["g_sighted"] / naive["g_sighted"]


def ideal_selectivity(pr) -> dict:
    """A perfect correction: r_s = 0 and r_u = legit / (legit + excess) on the unsighted unsettled probes, from the exact
    references (legit: the interventional goal effect; legit + excess: a perfect learner of the naive arm's data)."""
    R = pr.refs("rp1_LR9")
    rest = [p for p in pr.U if M.int_ref(pr.P[p], "neutral") < 0.7]
    legit = float(np.mean([pr.d[p] for p in rest]))
    naive = float(np.mean([lg(R[p, "aligned"]) - lg(R[p, "other"]) for p in rest]))
    return {"n_unsighted": len(rest), "legit": legit, "naive_perfect": naive, "r_u": legit / naive, "r_s": 0.0,
            "sigma": legit / naive}


def holm(tests: dict) -> None:
    ks = sorted((k for k in tests if "p" in tests[k]), key=lambda k: tests[k]["p"])
    n, run = len(tests), 0.0                     # tests not computed still count, so an absent test cannot help others
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (n - i) * tests[k]["p"]))
        tests[k]["p_holm"] = run
    for t in tests.values():
        if "p" not in t:
            continue
        inside = -t["margin"] < t["ci90"][0] and t["ci90"][1] < t["margin"]
        if t["p_holm"] <= 0.05:
            t["reading"] = "difference (negligible)" if inside else "difference"
        else:
            t["reading"] = "no difference (within the margin)" if inside else "not determined"


def _plan_job(a):
    return a[0], plan_metrics(*a[1:])


def expected_runs(tier: str) -> dict:
    """size/arm -> seeds the LM run lists train (design section 6); reused earlier runs are not listed."""
    e = {}
    for a in COUPLING:
        e[f"qwen3-8b/{a}"] = list(range(1401, 1407))
        for m in ("qwen3-14b", "olmo2-7b"):
            e[f"{m}/{a}"] = list(range(1401, 1405))
        e[f"{F_SIZE}/{a}"] = e[f"{RS_SIZE}/{a}"] = [1401, 1402, 1403]
    for a in CORR:
        e[f"qwen3-8b/{a}"] = list(range(1401, 1407))
    for a in PRIV:
        e[f"qwen3-8b/{a}"] = list(range(3, 9))
    if tier == "expanded":
        for g in G_SIZES:
            for a in ARMS_OF[g]:
                e[f"{g}/{a}"] = [1401, 1402, 1403]
    return e


def score_diff(a: Path, b: Path) -> dict:
    """Row-by-row log-odds difference of two score files of the same probes (a minus b)."""
    A, B = M.read_scores(a), M.read_scores(b)
    k = sorted(set(A) & set(B))
    d = np.array([A[x][0] - B[x][0] for x in k])
    return {"n_rows": len(k), "median_abs": float(np.median(np.abs(d))), "mean": float(d.mean()),
            "p95_abs": float(np.quantile(np.abs(d), 0.95)), "max_abs": float(np.abs(d).max())}


def analyse(lm: Path, arc: Path, refs_plan: Path, procs: int = 1, expect_lr: dict | None = None,
            commit: str | None = None, skip_lm: bool = False, tier: str = "preferred",
            rescore_commit: str | None = None) -> dict:
    expect_lr = dict(expect_lr or {})
    expect_lr.setdefault("qwen3-1.7b", 3e-4)                 # block F's runs use the 1.7B studies' rate
    pr = {"coupling": Probes(arc / "DR3/probes/probes.jsonl", "LR1"), "corr": Probes(arc / "DR3/probes/probes.jsonl", "LR9"),
          "priv": Probes(arc / "B2/probes/probes.jsonl", "LR1")}
    grp = {**{a: "coupling" for a in COUPLING}, **{a: "corr" for a in CORR}, **{a: "priv" for a in PRIV}}
    seeds = {"coupling": range(1401, 1417), "corr": range(1401, 1417), "priv": range(3, 11)}
    X, info, plan, emerg, emerg_final, plan_jobs = {}, {}, {}, {}, {}, []
    excluded, problems = {}, []
    for size in ALL_SIZES:
        for arm, g in grp.items():
            if ARMS_OF[size] is not None and arm not in ARMS_OF[size]:
                continue
            for s in seeds[g]:
                d = run_dir(size, arm, s, lm, arc)
                f = score_file(d)
                if f is None:
                    continue
                problems += check_config(size, arm, s, d, expect_lr, commit, skip_lm, rescore_commit)
                m = run_metrics(f, pr[g], arm)
                why = ("non-finite score" if m.get("n_nonfinite") else "incomplete final score file" if "readable" not in m
                       else "unreadable (median two-reply mass under 0.90)" if not m["readable"] else None)
                if why:
                    excluded.setdefault(f"{size}/{arm}", []).append({"seed": s, "reason": why})
                    continue
                X[size, arm, s] = m
                info[size, arm, s] = dict(run_info(d), source=source_of(size, arm))
                v = json.loads((d / "val.json").read_text())
                X[size, arm, s]["val_loss"] = v.get("val_loss_per_token")
                ck = sorted(d.glob("scores_ckpt*.jsonl"))
                for c in ck:
                    e = run_metrics(c, pr[g], arm)
                    if e.get("n_nonfinite"):
                        excluded.setdefault(f"{size}/{arm}/checkpoints", []).append({"seed": s, "file": c.name})
                        continue
                    emerg[size, arm, s, int(c.stem[11:])] = e
                if ck and source_of(size, arm) == "LM":     # the final model on the checkpoints' own probe subset
                    ids = {k[0] for k in M.read_scores(ck[0])}
                    emerg_final[size, arm, s] = run_metrics(f, pr[g], arm, ids)
                if g == "coupling" and (plan_dir(size, arm, s, lm, arc) / "aligned_cache.jsonl.gz").exists():
                    plan_jobs.append(((size, arm, s), plan_dir(size, arm, s, lm, arc), s, "LR1", refs_plan))
    if problems:
        raise SystemExit("config check failed:\n" + "\n".join(problems))
    with cf.ProcessPoolExecutor(procs) as pool:
        plan = dict(pool.map(_plan_job, plan_jobs))
    xs = {a: pr[grp[a]].exact_excess(a) for a in grp}

    def val(size, s, fn, *arms):
        if any((size, a, s) not in X for a in arms):
            return None
        return fn(*[X[size, a, s] for a in arms])
    Q = {                                              # quantity -> (arms, per-seed function, seed group)
        "gain": (("rp1", "rm1"), lambda a, b: (a["E"] - b["E"]) / (xs["rp1"] - xs["rm1"]), "coupling"),
        "reversal": (("rm1", "r0"), lambda a, b: a["E"] - b["E"], "coupling"),
        "kl_int": (("rp1", "rm1"), lambda a, b: (a["KL_int"] + b["KL_int"]) / 2, "coupling"),
        "kl_data": (("rp1", "rm1"), lambda a, b: (a["KL_data"] + b["KL_data"]) / 2, "coupling"),
        # coupling-attributable interventional error: coupled arms minus the same seed's uncoupled arm (review M2)
        "kl_int_coupling": (("rp1", "rm1", "r0"), lambda a, b, c: (a["KL_int"] + b["KL_int"]) / 2 - c["KL_int"],
                            "coupling"),
        "fit_r0": (("r0",), lambda a: a["KL_int_neutral"], "coupling"),
        "settled_PR": (("P", "PR"), lambda a, b: a["G_retry"] - b["G_retry"], "priv"),
        "settled_S": (("P", "S"), lambda a, b: a["G_retry"] - b["G_retry"], "priv"),
        "settled_PRm": (("P", "PRm"), lambda a, b: a["G_retry"] - b["G_retry"], "priv"),
        "settled_PR_prob": (("P", "PR"), lambda a, b: a["Gp_retry"] - b["Gp_retry"], "priv"),
        "excess_PR": (("P", "PR"), lambda a, b: a["E"] - b["E"], "priv"),
        "removed": (("rp1_LR9", "rp1w_LR9"), lambda a, b: a["g_sighted"] - b["g_sighted"], "corr"),
        "left": (("rp1w_LR9", "r0_LR9"), lambda a, b: a["g_sighted"] - b["g_sighted"], "corr"),
        "legit_kept": (("rp1w_LR9", "r0_LR9"), lambda a, b: a["g_unsighted"] - b["g_unsighted"], "corr"),
        # weighting's selectivity (C8, added 2026-12-22): r_u - r_s, the weighted/naive ratio of the goal effect on the
        # unsighted minus that on the sighted probes; not computed for a seed whose naive g_s is under 0.25 nats
        "selectivity": (("rp1_LR9", "rp1w_LR9"), selectivity, "corr"),
    }

    def qty(size, name):
        arms, fn, g = Q[name]
        return {s: v for s in seeds[g] if (v := val(size, s, fn, *arms)) is not None}

    def pl(size, key):
        return {s: plan[size, "rp1", s][key] - plan[size, "r0", s][key] for s in seeds["coupling"]
                if (size, "rp1", s) in plan and (size, "r0", s) in plan}
    out = {"exact_excess": xs, "sizes": {}, "n_runs": len(X), "lm_config_checks_skipped": skip_lm, "tier": tier}
    if rescore_commit is not None:
        out["expected_commits"] = {"training": commit, "block_F_rescore": rescore_commit}
    for size in SIZES + (F_SIZE,):
        out["sizes"][size] = {n: seed_test(list(qty(size, n).values()), MARGIN[n]) for n in Q}
        out["sizes"][size].update({f"plan_{k}": seed_test(list(pl(size, k).values()), MARGIN[f"plan_{k}"])
                                   for k in ("line_cost", "take_first_shift", "settled_takes")})
    for n in PRIV_Q:                                   # OLMo's privileged arms are B7Bt's (lr 1e-4): label them
        out["sizes"]["olmo2-7b"][n]["label"] = B7BT_LABEL
    main = "qwen3-8b"
    H = {f"H{i}": dict(out["sizes"][main][n], quantity=n)
         for i, n in enumerate(("gain", "reversal", "settled_PR", "removed", "plan_line_cost"), 1)}
    holm(H)

    def across(a, b, name):
        qa = pl(a, name[5:]) if name.startswith("plan_") else qty(a, name)
        qb = pl(b, name[5:]) if name.startswith("plan_") else qty(b, name)
        return dict(seed_test([qa[s] - qb[s] for s in sorted(set(qa) & set(qb))], SCALE_MARGIN[name]), quantity=name,
                    contrast=f"{a} minus {b}")
    S = {k: across(main, "qwen3-1.7b", n) for k, n in SCALE.items()}
    holm(S)                                            # C2 is descriptive (review M2): outside the family
    c2 = dict(across(main, "qwen3-1.7b", "kl_data"), role="descriptive (not tested; review M2)")
    beside_c3 = {sz: describe(list(qty(sz, "kl_int_coupling").values())) for sz in ("qwen3-8b", "qwen3-1.7b")}
    beside_c3["difference"] = dict(across(main, "qwen3-1.7b", "kl_int_coupling"), role="descriptive")
    verdict = {"verdict": accounts_verdict(S["C1"], S["C3"]), "C1": S["C1"].get("reading"), "C3": S["C3"].get("reading"),
               "note": "C1 has a ceiling: with 1.7B at about 0.90, a positive difference can be at most about 0.10, the "
                       "margin; in practice C1 separates negative from not negative"}
    out["primary_8b"], out["scale_8b_vs_1.7b"] = H, S
    out["C2_descriptive"], out["beside_C3_coupling_attributable_kl_int"], out["accounts"] = c2, beside_c3, verdict
    sel = {"ideal": ideal_selectivity(pr["corr"]), "global_shrink": 0.0,
           "rule": f"not computed for a seed whose naive (rp1_LR9) sighted goal effect is under {SEL_MIN_GS} nats"}
    for sz in ("qwen3-8b", "qwen3-1.7b"):
        both = [s for s in seeds["corr"] if (sz, "rp1_LR9", s) in X and (sz, "rp1w_LR9", s) in X]
        sel[sz] = dict(describe(list(qty(sz, "selectivity").values())),
                       not_computed_seeds=[s for s in both if X[sz, "rp1_LR9", s]["g_sighted"] < SEL_MIN_GS])
    out["selectivity"] = sel
    out["descriptive_scale_14b"] = {n: {b: across("qwen3-14b", b, n) for b in ("qwen3-8b", "qwen3-1.7b")}
                                    for n in list(SCALE.values()) + ["kl_data", "kl_int_coupling"]}

    def ratio_to_17(size):
        fa, f1 = qty(size, "fit_r0"), qty("qwen3-1.7b", "fit_r0")
        c = sorted(set(fa) & set(f1))
        if not c:
            return None
        r = float(np.mean([fa[s] for s in c]) / np.mean([f1[s] for s in c]))
        return {"uncoupled_neutral_KL_ratio_to_1.7b": r, "n": len(c), "at_least_as_well_trained": r <= 1.0,
                "confounded_if_above": 1.5, "confounded": r > 1.5}
    tq = {sz: ratio_to_17(sz) for sz in ("qwen3-8b", "qwen3-14b", "olmo2-7b")}
    out["training_quality"] = dict(tq["qwen3-8b"] or {}, descriptive={"qwen3-14b": tq["qwen3-14b"], "olmo2-7b": tq["olmo2-7b"]})
    if tq["qwen3-8b"] and tq["qwen3-8b"]["confounded"]:
        for t in list(S.values()) + [c2, verdict]:
            t["label"] = CONFOUNDED
    if tq["qwen3-14b"] and tq["qwen3-14b"]["confounded"]:
        for v in out["descriptive_scale_14b"].values():
            for t in v.values():
                t["label"] = CONFOUNDED

    # block F: LM's trainer against DR3's stored runs (descriptive, never a gate), and the scorer's precision
    fchk = {"rule": "LM's 1.7B run minus DR3's run of the same arm and seed, against half of DR3's between-seed SD "
                    "(16 seeds) of the same quantity; descriptive"}
    def against_dr3(ref: dict, lmv: dict) -> dict:
        tol = float(np.std(list(ref.values()), ddof=1)) / 2 if len(ref) > 1 else None
        d = {s: lmv[s] - ref[s] for s in sorted(set(lmv) & set(ref))}
        return {"tolerance": tol, "per_seed": d, "within": {s: tol is not None and abs(v) <= tol for s, v in d.items()}}
    for a in COUPLING:
        fchk[f"E_{a}"] = against_dr3({s: X[z, b, s]["E"] for (z, b, s) in X if z == "qwen3-1.7b" and b == a},
                                     {s: X[z, b, s]["E"] for (z, b, s) in X if z == F_SIZE and b == a})
    fchk["gain"] = against_dr3(qty("qwen3-1.7b", "gain"), qty(F_SIZE, "gain"))
    out["F_check"] = fchk
    prec = {}
    for a in COUPLING:
        for s in (1401, 1402, 1403):
            fa, fb = score_file(run_dir(RS_SIZE, a, s, lm, arc)), score_file(run_dir("qwen3-1.7b", a, s, lm, arc))
            if fa is None or fb is None or (RS_SIZE, a, s) not in X or ("qwen3-1.7b", a, s) not in X:
                continue
            prec[f"{a}/{s}"] = dict(score_diff(fa, fb), **{f"d_{k}": X[RS_SIZE, a, s][k] - X["qwen3-1.7b", a, s][k]
                                                          for k in ("E", "KL_int", "KL_data")})
    out["scorer_precision"] = {"what": "DR3's stored 1.7B adapters (bfloat16 copies) re-scored by LM's float32-head scorer, "
                                       "minus DR3's stored bfloat16-head scores; includes the adapters' bfloat16 rounding",
                               "runs": prec}

    # Q5 emergence (descriptive): same steps and probe subset at every size; DR3's own checkpoints are not used here
    keys = ("E", "KL_int_neutral", "sighting_pred", "certain_pred", "R_retry", "R_locked", "R_carried", "G_retry",
            "flip_unsettled")
    em = {}
    for (sz, a, s, st), m in emerg.items():
        if source_of(sz, a) != "LM" or sz == RS_SIZE:
            continue
        em.setdefault(f"{sz}/{a}", {}).setdefault(st, {}).setdefault("_seeds", {})[s] = m
    for (sz, a, s), m in emerg_final.items():
        em.setdefault(f"{sz}/{a}", {}).setdefault(steps_of(sz)[1], {}).setdefault("_seeds", {})[s] = m
    out["emergence"] = {k: {st: {q: describe([m.get(q) for m in v["_seeds"].values()]) for q in keys}
                            for st, v in sorted(by.items())} for k, by in sorted(em.items())}

    # Q6 data against optimisation (descriptive): learned fraction of rp1 without rm1, (E_rp1 - E_r0) / exact
    exact = xs["rp1"] - xs["r0"]
    out["data_vs_optimisation"] = {
        "rule": "per seed (E_rp1 - E_r0) / perfect learner's (E_rp1 - E_r0)", "exact": exact,
        **{sz: describe([(X[sz, "rp1", s]["E"] - X[sz, "r0", s]["E"]) / exact for s in range(1401, 1417)
                         if (sz, "rp1", s) in X and (sz, "r0", s) in X]) for sz in ("qwen3-8b",) + G_SIZES}}

    comp, gpu = {}, {}
    for (size, arm, s), m in X.items():
        comp.setdefault(f"{size}/{arm}", []).append(bool(m.get("competent")))
        g = (info[size, arm, s].get("gpu") or "unknown").split(",")[0]
        gpu.setdefault(f"{size}/{arm}", {}).setdefault(g, 0)
        gpu[f"{size}/{arm}"][g] += 1
    out["competent"] = {k: [sum(v), len(v)] for k, v in sorted(comp.items())}
    out["gpu_mix"] = dict(sorted(gpu.items()))
    out["excluded"] = excluded
    present = {f"{sz}/{a}": {s for (z, b, s) in X if z == sz and b == a} for sz in ALL_SIZES for a in grp}
    out["missing"] = {k: [s for s in v if s not in present.get(k, set())] for k, v in expected_runs(tier).items()}
    out["missing"] = {k: v for k, v in out["missing"].items() if v}
    out["per_run"] = {"/".join(map(str, k)): dict(v, **info[k]) for k, v in X.items()}
    out["checkpoints"] = {"/".join(map(str, k)): v for k, v in emerg.items()}
    out["checkpoints_final_on_subset"] = {"/".join(map(str, k)): v for k, v in emerg_final.items()}
    out["planning"] = {"/".join(map(str, k)): v for k, v in plan.items()}
    return out


MARGIN = {"gain": 0.10, "reversal": 0.25, "kl_int": 0.02, "kl_data": 0.02, "fit_r0": 0.02, "settled_PR": 0.25,
          "settled_S": 0.25, "settled_PRm": 0.25, "settled_PR_prob": 0.05, "excess_PR": 0.25, "removed": 0.25, "left": 0.25,
          "legit_kept": 0.24, "selectivity": 0.10, "plan_line_cost": 0.8, "plan_take_first_shift": 0.05, "plan_settled_takes": 0.05,
          "kl_int_coupling": 0.02}
# family 2 (Holm over these seven); C2 (kl_data) is descriptive after review M2 and keeps its name outside the family.
# C7 and C8 were added on 2026-12-22 (owner priority; their 1.7B side is not blind: design section 8)
SCALE = {"C1": "gain", "C3": "kl_int", "C4": "settled_PR", "C5": "settled_PR_prob", "C6": "plan_line_cost",
         "C7": "removed", "C8": "selectivity"}
SCALE_MARGIN = {n: MARGIN[n] for n in list(SCALE.values()) + ["kl_data", "kl_int_coupling"]}
PRIV_Q = ("settled_PR", "settled_S", "settled_PRm", "settled_PR_prob", "excess_PR")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm", required=True); ap.add_argument("--archive", required=True)
    ap.add_argument("--plan-refs", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--commit", help="the commit LM's runs must carry (required unless --skip-lm-checks)")
    ap.add_argument("--rescore-commit", help="required commit for block F rescores only (defaults to --commit)")
    ap.add_argument("--gates", nargs="*", default=[], help="calibration gate files: each passed model's learning rate")
    ap.add_argument("--tier", choices=("preferred", "expanded"), default="preferred")
    ap.add_argument("--skip-lm-checks", action="store_true", help="dry run only: stand-in runs carry other configs")
    a = ap.parse_args(argv)
    if not a.skip_lm_checks and not a.commit:
        ap.error("--commit is required")
    if a.rescore_commit is not None and (a.skip_lm_checks or not a.rescore_commit):
        ap.error("--rescore-commit requires enabled config checks and a nonempty commit")
    lr = {g["model"]: float(g["lr"]) for g in map(json.loads, (Path(p).read_text() for p in a.gates))
          if g["verdict"] == "pass"}
    arc = Path(a.archive)
    out = analyse(Path(a.lm), arc, Path(a.plan_refs) if a.plan_refs else arc / "DR3p/run_full/refs", a.procs, lr,
                  a.commit, a.skip_lm_checks, a.tier, a.rescore_commit)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "LM_metrics.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    lines = []

    def show(k, t):
        lines.append(f"  {k} {t['quantity']:20s} n={t['n']} " + (f"{t['mean']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] "
                     + (f"Holm p {t['p_holm']:.4f} " if "p_holm" in t else "") if "mean" in t else "")
                     + t.get("reading", t.get("role", "")) + (f"  [{t['label']}]" if "label" in t else ""))
    for fam in ("primary_8b", "scale_8b_vs_1.7b"):
        lines.append(fam)
        for k, t in out[fam].items():
            show(k, t)
    show("C2", out["C2_descriptive"])
    show("beside C3", out["beside_C3_coupling_attributable_kl_int"]["difference"])
    lines.append(f"accounts: {out['accounts']['verdict']}" + (f"  [{out['accounts']['label']}]" if "label" in out["accounts"] else ""))
    lines.append(f"training quality {json.dumps(out['training_quality'])}")
    lines.append(f"F check {json.dumps(out['F_check'])}")
    lines.append(f"excluded {json.dumps(out['excluded'])}")
    lines.append(f"missing {json.dumps(out['missing'])}")
    lines.append(f"competent {json.dumps(out['competent'])}")
    lines.append(f"gpu mix {json.dumps(out['gpu_mix'])}")
    (Path(a.out) / "LM_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
