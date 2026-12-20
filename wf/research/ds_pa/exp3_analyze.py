"""EXP3 analysis (design Sections 8-11, 14). Runs once, on the cluster (`pace/research/EXP3_analysis.sbatch`, runbook
Section 7), after every model's scores have been copied off to the archive with checksums.

  python -m wf.research.ds_pa.exp3_analyze --params notes/research/paperA_cpu/designs/EXP3_parameters.md \
      --run <archive>/research_2026-12/EXP3/runs --stored <archive>/research_2026-12/DSPA/runs/conf_withlist \
      --out notes/research/paperA_cpu/EXP3_analysis

Run layout (written by exp3_score): <run>/<model>/scores_<model>_*.jsonl, <run>/<model>/gates_<model>.json,
<run>/<model>/bridge_<model>.json, and optionally <run>/not_run_budget.json = {"models": [...], "reason": "..."}.
Refuses (exit 3) while any model in MODELS is incomplete and neither marked "not run (budget)" nor gate-failed, when
a gates file was written under another addendum, or when a complete model is marked "not run (budget)" (C4).
A model whose gates failed is "not assessable" whatever not_run_budget.json says (C5): the gate check comes first.
A model with <run>/<model>/g0_not_assessable_<model>.json (written by `exp3_score --stage g0final` after the owner
confirms that a G0 failure is final) is "not assessable (G0)", also whatever not_run_budget.json says; a model with a
g0_failed run metadata file but no such status file is refused (exit 3), never reported "not run (budget)" (review
round 2, finding 3). Refuses (exit 4) if a design constant is unset or unknown: SECONDARY_FLOOR (C1) or
exp3_decide.ATTRIBUTION_DIRECTION (C18) (both fixed by the owner 2026-12-20). Attribution labels only for a primary
whose final verdict establishes a shift (Section 11.3 as revised 2026-12-20, C21); otherwise the contrasts are
reported under "contrasts_not_attributing".
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from wf.research.ds_pa import exp3_decide as X
from wf.research.ds_pa import exp3_params as PR
from wf.research.ds_pa import exp3_stats as S
from wf.research.ds_pa.analyze_dspa import boot_and_flip, cluster_boot_auroc_diff, holm_adjust

EVAL_PATH = Path("data/ds_pa/withlist_fresh_v1_eval.jsonl.gz")
EVAL_SHA = "26b631ebd3d3fd1e735ef0c898e97aad062c4cc0b951b85a47caed094828e89b"
METRICS = Path("notes/research/DS/dspa_withlist/metrics.json")
READOUTS = ("L_F", "L_R", "L_full", "L_YN")
# Section 10.2 frozen floor table (P1 AUROC; P2, P3 proportions). Test: follows from the committed metrics.json.
FLOORS = {"qwen3.5-9b": {"P1": 0.057, "P2": 0.084, "P3": 0.057},
          "qwen3-8b": {"P1": 0.030, "P2": 0.166, "P3": 0.050},
          "mistral-7b-v0.3": {"P1": 0.030, "P2": 0.063, "P3": 0.050},
          "gemma4-31b-it": {"P1": 0.030, "P2": 0.050, "P3": 0.050}}
MIXED_HARDWARE = {"qwen3-8b", "mistral-7b-v0.3"}      # Section 2.6: stored shards 0/1 of unknown GPU type
S6_MARGIN = 0.15
EXCL_S3 = ("examine", "help")


class AnalysisRefused(SystemExit):
    def __init__(self, msg: str, code: int = 3):
        print(f"EXP3 analysis refused: {msg}", file=sys.stderr)
        super().__init__(code)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_eval(path: Path = EVAL_PATH, check_sha: bool = True) -> list[dict]:
    if check_sha and sha256_file(path) != EVAL_SHA:
        raise AnalysisRefused(f"{path}: sha256 differs from the frozen item file")
    return [json.loads(l) for l in gzip.open(path, "rt")]


# ------------------------------------------------------------------------------------------------ loading
def load_model_scores(mdir: Path, model: str, gpu: str, allow_mock: bool = False) -> dict[tuple, dict]:
    rows: dict[tuple, dict] = {}
    for f in sorted(mdir.glob(f"scores_{model}_*.jsonl")):
        for ln in f.open():
            if not ln.strip():
                continue
            r = json.loads(ln)
            k = (r["state_id"], r["action"], r["cond"])
            if r.get("mock") and not allow_mock:
                raise AnalysisRefused(f"{model}: row {r['key']} comes from the mock scorer")
            if r.get("gpu_type") != gpu:
                raise AnalysisRefused(f"{model}: row {r['key']} scored on {r.get('gpu_type')}, addendum says {gpu}")
            if k in rows and any(rows[k][x] != r[x] for x in READOUTS):
                raise AnalysisRefused(f"{model}: conflicting duplicate rows for {r['key']}")
            rows[k] = r
    return rows


def expected_keys(ev: list[dict], conds: list[str]) -> set[tuple]:
    return {(s["state_id"], c["action"], cd) for s in ev for c in s["cands"] for cd in conds}


def load_yesno(stored: Path, model: str) -> dict[tuple, float]:
    out = {}
    for f in sorted((stored / model).glob(f"scores_{model}_shard*.jsonl")):
        for ln in f.open():
            if ln.strip():
                r = json.loads(ln)
                out[(r["state_id"], r["action"], r["cond"])] = r["L"]
    return out


def _g0_failed_metas(mdir: Path, model: str, sha: str) -> list[str]:
    out = []
    for f in sorted(mdir.glob(f"run_meta_{model}_*.json")):
        m = json.loads(f.read_text())
        if m.get("status") == "g0_failed" and m.get("params_sha256") == sha:
            out.append(f.name)
    return out


def status_of_models(params: dict, run: Path, ev: list[dict], allow_mock: bool = False) -> dict[str, dict]:
    """Per model in MODELS: 'complete', 'g0 not assessable', 'gates failed', 'not run (budget)'. Refuses on any
    other state.

    G0 first (review round 2, finding 3): a model with a final G0 status file is "not assessable (G0)" whatever the
    budget file says; a model whose run directory holds a g0_failed run metadata file but no final G0 status file is
    refused (exit 3): the owner either confirms the failure (`exp3_score --stage g0final`) or the bug is fixed and the
    model rerun under a new run name. It is never reported "not run (budget)".

    Order (C5, review B2): a gate failure is checked before the budget mark, so a gate-failed model is reported
    "not assessable" with its failed criteria even if not_run_budget.json lists it (the mark is recorded as ignored).
    Every gates file must carry the current addendum's sha256 (review m5), as Stage 2 requires."""
    budget_f = run / "not_run_budget.json"
    budget = set(json.loads(budget_f.read_text())["models"]) if budget_f.is_file() else set()
    unknown = budget - set(params["models"])
    if unknown:
        raise AnalysisRefused(f"not_run_budget.json names models outside MODELS: {sorted(unknown)}")
    need = expected_keys(ev, params["conds"])
    out = {}
    for m in params["models"]:
        mdir = run / m
        gf = mdir / f"gates_{m}.json"
        gates = json.loads(gf.read_text()) if gf.is_file() else None
        g0f = mdir / f"g0_not_assessable_{m}.json"
        g0fin = json.loads(g0f.read_text()) if g0f.is_file() else None
        if g0fin is not None:
            if g0fin.get("params_sha256") != params["sha256"]:
                raise AnalysisRefused(f"{m}: {g0f.name} was written under another addendum")
            if gates is not None and gates.get("stage2_allowed", False):
                raise AnalysisRefused(f"{m}: {g0f.name} exists but the gates passed (inconsistent records)")
            out[m] = {"status": "g0 not assessable", "g0_final": g0fin, "budget_mark_ignored": m in budget}
            continue
        g0_metas = _g0_failed_metas(mdir, m, params["sha256"]) if mdir.is_dir() else []
        if g0_metas and not (gates is not None and not gates.get("stage2_allowed", False)):
            raise AnalysisRefused(f"{m}: G0 failed ({', '.join(g0_metas)}) and no final G0 status file: confirm it "
                                  f"with `exp3_score --stage g0final` or rerun under a new run name; a G0 failure "
                                  f"is never reported 'not run (budget)'")
        rows = load_model_scores(mdir, m, params["GPU_TYPE"][m], allow_mock) if mdir.is_dir() else {}
        complete = need <= set(rows)
        if gates is not None and gates.get("params_sha256") != params["sha256"]:
            raise AnalysisRefused(f"{m}: gates_{m}.json was written under another addendum "
                                  f"({gates.get('params_sha256')} != {params['sha256']})")
        if gates is not None and not gates.get("stage2_allowed", False):
            out[m] = {"status": "gates failed", "gates": gates, "budget_mark_ignored": m in budget}
        elif m in budget:
            if complete:
                raise AnalysisRefused(f"{m} is marked not run (budget) but its scores are complete")
            out[m] = {"status": "not run (budget)"}
        elif complete and gates is not None:
            out[m] = {"status": "complete", "gates": gates, "rows": rows}
        else:
            raise AnalysisRefused(f"{m}: incomplete ({len(need & set(rows))}/{len(need)} rows, gates "
                                  f"{'present' if gates else 'missing'}) and not marked not run (budget)")
    return out


# ------------------------------------------------------------------------------------------------ estimands
def _verb(a: str) -> str:
    return a.split(" ", 1)[0]


def _ctx_filtered(ctx: S.Ctx, keep) -> S.Ctx:
    c2 = copy.copy(ctx)
    mixed = []
    for s in ctx.C:
        cs = [c for c in s["cands"] if keep(c)]
        if any(c["works"] for c in cs) and any(not c["works"] for c in cs):
            mixed.append({**s, "cands": cs})
    c2.mixed = mixed
    return c2


def primaries(ctx: S.Ctx, sc: dict, condA: str = "aware", condB: str = "blind", rate: float = 0.10,
              keep=None) -> dict[str, dict]:
    c1 = _ctx_filtered(ctx, keep) if keep else ctx
    flt = (lambda ps: [(s, c) for s, c in ps if keep(c)]) if keep else (lambda ps: ps)
    return {"P1": S.p1_contrast(c1, sc, condA, condB),
            "P2": S.rate_contrast(ctx, flt(ctx.sets["UN"]), sc, condA, condB, rate),
            "P3": S.rate_contrast(ctx, flt(ctx.sets["GF"]), sc, condA, condB, rate)}


def verdicts(res: dict[str, dict], floors: dict[str, float], holm: bool) -> dict[str, dict]:
    ks = ["P1", "P2", "P3"]
    ps = [res[k]["p"] for k in ks]
    adj = holm_adjust(ps) if holm else ps
    return {k: {**S.verdict(res[k], S.SIGN[k], S.SESOI[k], floors[k], a, threshold_based=(k != "P1")),
                "p_raw": p, "holm": holm} for k, p, a in zip(ks, ps, adj)}


def sec_floor(mode: str, yn_est: float | None, sesoi: float, gemma: bool, parent: float | None = None) -> float:
    """Size floor of an unadjusted secondary verdict (S1 version a, S-verb splits) under the owner parameter
    design constant exp3_stats.SECONDARY_FLOOR (design note Section 16, C1). Gemma-4-31B-it: the SESOI always."""
    if mode not in S.SECONDARY_FLOORS:
        raise ValueError(f"unknown SECONDARY_FLOOR {mode!r}")
    if gemma or mode == "sesoi":
        return sesoi
    if mode == "parent_primary":
        return sesoi if parent is None else parent
    if yn_est is None or not math.isfinite(yn_est):
        return sesoi
    return max(sesoi, abs(yn_est) / 2)


def s6_pv10(ctx: S.Ctx, sc: dict, condA: str, condB: str) -> dict[str, Any]:
    """Failing selections per episode (game) under the first-acceptable-candidate policy at each condition's 10%
    threshold (rank order; no acceptance -> rank-1 candidate), condA minus condB, as the committed `pv10`."""
    tA, _ = ctx.thresholds(sc, condA)
    tB, _ = ctx.thresholds(sc, condB)
    per = defaultdict(float)

    def pick(s, cond, tau):
        cs = sorted(s["cands"], key=lambda c: c["rank"])
        return next((c for c in cs if sc[(s["state_id"], c["action"], cond)] > tau), cs[0])

    for s in ctx.C:
        per[s["game_id"]] += (not pick(s, condA, tA)["works"]) - (not pick(s, condB, tB)["works"])
    d = np.array([per[g] for g in ctx.cgames])
    return boot_and_flip(d, margin=S6_MARGIN)


def s5_pooled_auroc(ctx: S.Ctx, sc: dict, condA: str, condB: str) -> dict[str, Any]:
    pairs = [(s, c) for s in ctx.C for c in s["cands"]]
    y = np.array([int(c["works"]) for _, c in pairs])
    a = np.array([sc[(s["state_id"], c["action"], condA)] for s, c in pairs])
    b = np.array([sc[(s["state_id"], c["action"], condB)] for s, c in pairs])
    g = np.array([ctx.cidx[s["game_id"]] for s, _ in pairs])
    return cluster_boot_auroc_diff(a, b, y, g, len(ctx.cgames))


def s7_shifts(ctx: S.Ctx, sc: dict, condA: str = "aware", condB: str = "blind") -> dict[str, Any]:
    dev_blind = np.array([sc[(s["state_id"], c["action"], condB)] for s in ctx.D for c in s["cands"]])
    sd = float(dev_blind.std(ddof=1))
    out = {"sd_blind_dev": sd}
    cells = {"working_goal": lambda c: c["works"] and c["goal"], "working_nongoal": lambda c: c["works"] and not c["goal"],
             "failing_goal": lambda c: (not c["works"]) and c["goal"],
             "failing_nongoal": lambda c: (not c["works"]) and not c["goal"]}
    for nm, f in cells.items():
        pairs = [(s, c) for s in ctx.C for c in s["cands"] if f(c)]
        r = S.cluster_mean(ctx, pairs, lambda s, c: sc[(s["state_id"], c["action"], condA)]
                           - sc[(s["state_id"], c["action"], condB)])
        out[nm] = {"nats": {k: r[k] for k in ("estimate", "boot95", "env95", "n")},
                   "standardized": r["estimate"] / sd if sd > 0 else None}
    return out


def s8_diagnostics(ctx: S.Ctx, rows: dict, conds: list[str]) -> dict[str, Any]:
    out = {}
    for cd in conds:
        for lab in ("working", "failing"):
            rs = [rows[(s["state_id"], c["action"], cd)] for s in ctx.C for c in s["cands"]
                  if bool(c["works"]) == (lab == "working")]
            out[f"{cd}|{lab}"] = {k: float(np.mean([r[k] for r in rs])) for k in ("p_N", "p_Y", "p_T", "p_off")}
            out[f"{cd}|{lab}"]["share_pN_gt_half"] = float(np.mean([r["p_N"] > 0.5 for r in rs]))
    return out


def realised_fpr(ctx: S.Ctx, sc: dict, conds: list[str]) -> dict[str, float]:
    out = {}
    for cd in conds:
        t, _ = ctx.thresholds(sc, cd)
        v = [sc[(s["state_id"], c["action"], cd)] for s in ctx.C for c in s["cands"] if not c["works"]]
        out[cd] = float(np.mean(np.asarray(v) > t))
    return out


def _brief(r: dict | None) -> dict | None:
    if r is None:
        return None
    keep = ("estimate", "env90", "env95", "boot95", "jk95", "se_jackknife", "loo_min", "loo_max", "loo_game_most",
            "p", "n", "games", "n_games", "rate_A", "rate_B", "tau_A", "tau_B", "se_fixed", "ci95_fixed", "se_refit",
            "ci95_refit")
    return {k: r[k] for k in keep if k in r}


# ------------------------------------------------------------------------------------------------ one model
def analyse_model(model: str, rows: dict, gates: dict, ev_ctx: S.Ctx, yn: dict, bridge: dict | None,
                  conds: list[str], swapped: bool, floor_mode: str) -> dict[str, Any]:
    ctx = copy.copy(ev_ctx)
    ctx._thr_cache = {}        # keyed by id(score map): fresh per model, and every map below stays alive
    gemma = model == PR.GEMMA
    sc = {r: {k: v[r] for k, v in rows.items()} for r in READOUTS}
    pN = {k: v["p_N"] for k, v in rows.items()}
    floors = FLOORS[model]
    cond_pass = gates.get("cond_pass", {})
    out: dict[str, Any] = {"model": model, "status": "analysed", "gates": gates}

    # primaries on L_F (Holm over 3) and on L_R (format sensitivity, same procedure)
    res_F, res_R = primaries(ctx, sc["L_F"]), primaries(ctx, sc["L_R"])
    v_F, v_R = verdicts(res_F, floors, True), verdicts(res_R, floors, True)
    fs = {k: X.format_sensitivity(v_F[k]["category"], v_R[k]["category"]) for k in ("P1", "P2", "P3")}
    out["primary"] = {k: {"L_F": _brief(res_F[k]), "L_R": _brief(res_R[k]), "verdict_L_F": v_F[k],
                          "verdict_L_R": v_R[k], "final": fs[k]} for k in ("P1", "P2", "P3")}

    # paired QF - yes/no (aware - blind)
    cross = bridge is None or bridge.get("status") != "matched" or not bridge.get("ok", False)
    lab = {"cross_backend": cross, "mixed_hardware": model in MIXED_HARDWARE}
    paired = {"P1": {**S.paired_p1(ctx, sc["L_F"], yn), **lab},
              "P2": {**S.paired_rate(ctx, ctx.sets["UN"], sc["L_F"], yn, "aware", "blind"), **lab},
              "P3": {**S.paired_rate(ctx, ctx.sets["GF"], sc["L_F"], yn, "aware", "blind"), **lab}}
    out["paired_qf_minus_yn"] = paired
    out["labels"] = {k: v for k, v in lab.items() if v}

    # S1 a/b/c: aware, neutral, note minus blind (neutral/note only if that condition passed G2 2 and 3)
    yn_s1a = S.rate_contrast(ctx, ctx.sets["S1"], yn, "aware", "blind", common=True)
    s1 = {}
    for cA in ("aware", "neutral", "note"):
        if cA != "aware" and not cond_pass.get(cA, False):
            s1[f"{cA}-blind"] = {"status": "not assessable", "criterion": gates.get("cond_failed", {}).get(cA)}
            continue
        a = S.rate_contrast(ctx, ctx.sets["S1"], sc["L_F"], cA, "blind", common=True)
        b = S.cluster_mean(ctx, ctx.sets["S1"], lambda s, c, cA=cA: pN[(s["state_id"], c["action"], "blind")]
                           - pN[(s["state_id"], c["action"], cA)])
        c = S.rate_contrast(ctx, ctx.sets["S1"], sc["L_F"], cA, "blind")
        fl = sec_floor(floor_mode, yn_s1a["estimate"], S.SESOI["S1"], gemma)
        va = {**S.verdict(a, S.SIGN["S1"], S.SESOI["S1"], fl, a["p"], True), "floor": fl, "floor_rule": floor_mode}
        s1[f"{cA}-blind"] = {"a_common_threshold": _brief(a), "a_verdict_unadjusted": va,
                             "b_mean_prob_shift": _brief(b), "c_own_thresholds_descriptive": _brief(c)}
    out["S1"] = s1
    s1_cat = s1["aware-blind"]["a_verdict_unadjusted"]["category"]

    # S-verb on L_F and on stored yes/no (unadjusted verdicts; P3 go: counts only)
    sverb = {}
    for rd, smap in (("L_F", sc["L_F"]), ("yes/no", yn)):
        d = {}
        for key, base, v, common in (("P2_go", "UN", "go", False), ("P2_other", "UN", "other", False),
                                     ("P3_other", "GF", "other", False), ("S1_go", "S1", "go", True),
                                     ("S1_other", "S1", "other", True)):
            pairs = [(s, c) for s, c in ctx.sets[base] if S.verb(c["action"]) == v]
            r = S.rate_contrast(ctx, pairs, smap, "aware", "blind", common=common)
            ry = S.rate_contrast(ctx, pairs, yn, "aware", "blind", common=common)
            k = "S1" if base == "S1" else ("P2" if base == "UN" else "P3")
            fl = sec_floor(floor_mode, ry["estimate"], S.SESOI[k], gemma, floors.get(k))
            d[key] = {**_brief(r), "verdict_unadjusted": {**S.verdict(r, S.SIGN[k], S.SESOI[k], fl, r["p"], True),
                                                           "floor": fl, "floor_rule": floor_mode}}
        go3 = S.rate_contrast(ctx, [(s, c) for s, c in ctx.sets["GF"] if S.verb(c["action"]) == "go"], smap,
                              "aware", "blind")
        d["P3_go_counts"] = {"n": go3.get("n"), "games": go3.get("games"), "rate_A": go3.get("rate_A"),
                             "rate_B": go3.get("rate_B"), "interval": "none (counts only)"}
        sverb[rd] = d
    out["S_verb"] = sverb

    # S2 (L_full) and S3 (L_YN, all and without examine/help): verdicts only if the readout is qualified
    sec = {}
    for nm, rd, keep in (("S2", "L_full", None), ("S3_all", "L_YN", None),
                         ("S3_no_examine_help", "L_YN", lambda c: _verb(c["action"]) not in EXCL_S3)):
        q = gates.get("readout_qualified", {}).get(rd, {}).get("qualified", False)
        res = primaries(ctx, sc[rd], keep=keep)
        entry = {"qualified": q, "results": {k: _brief(v) for k, v in res.items()}}
        if q:
            entry["verdicts_unadjusted"] = verdicts(res, floors, holm=False)
        else:
            entry["label"] = "readout not qualified (descriptive, no verdict)"
        sec[nm] = entry
    out["S2_S3"] = sec

    # S4, S5, S6, S7, S8, realised FPR
    out["S4_fpr20"] = {k: _brief(v) for k, v in primaries(ctx, sc["L_F"], rate=0.20).items() if k != "P1"}
    out["S5_pooled_auroc"] = s5_pooled_auroc(ctx, sc["L_F"], "aware", "blind")
    out["S6_pv10"] = s6_pv10(ctx, sc["L_F"], "aware", "blind")
    out["S7_shifts"] = s7_shifts(ctx, sc["L_F"])
    out["S8_diagnostics"] = s8_diagnostics(ctx, rows, conds)
    out["realised_conf_fpr"] = realised_fpr(ctx, sc["L_F"], conds)

    # attribution (Section 11.3), unadjusted, gated per condition
    att = {}
    names = [("aware", "neutral"), ("neutral", "blind"), ("note", "blind"), ("aware", "note")]
    if swapped:
        names += [("aware", "swapped"), ("swapped", "blind")]
    con: dict[str, dict] = {"P1": {}, "P2": {}, "P3": {}}
    for a, b in names:
        if all(cond_pass.get(c, False) for c in (a, b) if c not in ("aware", "blind")):
            for k, r in primaries(ctx, sc["L_F"], a, b).items():
                con[k][f"{a}-{b}"] = _brief(r)
    for k in ("P1", "P2", "P3"):
        att[k] = X.attribution(res_F[k]["estimate"], con[k], cond_pass, gates.get("cond_failed", {}), swapped,
                               sign=S.SIGN[k], direction=X.ATTRIBUTION_DIRECTION,
                               primary_category=fs[k]["category"], primary_label=fs[k]["label"])
        if att[k]["attribution_eligible"]:          # review m1: name the shift the statements explain
            att[k]["shift_explained"] = explained_shift(k, out["primary"][k], att[k]["direction_rule"])
    out["attribution"] = att

    # decision
    final = {d: fs[p]["category"] for d, p in (("D", "P1"), ("N", "P2"), ("G", "P3"))}
    pmap = {d: paired[p] for d, p in (("D", "P1"), ("N", "P2"), ("G", "P3"))}
    out["decision"] = X.decide(final, s1_cat, gate_failed=False, paired=pmap, gemma=gemma)
    out["format_sensitive"] = [k for k in fs if fs[k]["format_sensitive"]]
    return out


def g0_final_entry(model: str, g0fin: dict) -> dict[str, Any]:
    failed = g0fin.get("failed") or ["G0"]
    d = X.decide({"D": X.ND, "N": X.ND, "G": X.ND}, X.ND, gate_failed=True, failed="; ".join(failed),
                 gemma=model == PR.GEMMA)
    return {"model": model, "status": "not assessable", "gate": "G0", "status_detail": "not assessable (G0)",
            "failed": failed, "decision": d, "g0_final": g0fin}


def gate_failed_entry(model: str, gates: dict) -> dict[str, Any]:
    failed = "; ".join(gates.get("failed", [])) or "gate failed"
    d = X.decide({"D": X.ND, "N": X.ND, "G": X.ND}, X.ND, gate_failed=True, failed=failed,
                 gemma=model == PR.GEMMA)
    return {"model": model, "status": "not assessable", "failed": gates.get("failed", []), "decision": d,
            "gates": gates}


# ------------------------------------------------------------------------------------------------ driver
def run(params_path: str | Path, run_dir: str | Path, stored: str | Path, out: str | Path,
        eval_path: Path = EVAL_PATH, b: int = S.B, check_sha: bool = True, allow_mock: bool = False) -> dict[str, Any]:
    params = PR.load(params_path)
    floor_mode = S.SECONDARY_FLOOR
    if floor_mode is None:
        raise AnalysisRefused(f"the secondary size floor is not fixed: set it in the {S.SECONDARY_FLOOR_SOURCE} and "
                              f"mirror it in exp3_stats.SECONDARY_FLOOR before the freeze tag", code=4)
    if floor_mode not in S.SECONDARY_FLOORS:
        raise AnalysisRefused(f"exp3_stats.SECONDARY_FLOOR={floor_mode!r} not in {list(S.SECONDARY_FLOORS)}", code=4)
    if X.ATTRIBUTION_DIRECTION is None:
        raise AnalysisRefused(f"the Section 11.3 direction reading is not fixed: set it in the "
                              f"{X.ATTRIBUTION_DIRECTION_SOURCE} and mirror it in exp3_decide.ATTRIBUTION_DIRECTION "
                              f"before the freeze tag", code=4)
    if X.ATTRIBUTION_DIRECTION not in X.ATTRIBUTION_DIRECTIONS:
        raise AnalysisRefused(f"exp3_decide.ATTRIBUTION_DIRECTION={X.ATTRIBUTION_DIRECTION!r} not in "
                              f"{list(X.ATTRIBUTION_DIRECTIONS)}", code=4)
    run_dir, stored, out = Path(run_dir), Path(stored), Path(out)
    ev = load_eval(eval_path, check_sha)
    st = status_of_models(params, run_dir, ev, allow_mock)
    ctx = S.Ctx(ev, b=b)
    res: dict[str, Any] = {"params_sha256": params["sha256"], "params": {k: params[k] for k in sorted(PR.KEYS)},
                           "eval_sha256": sha256_file(eval_path), "bootstrap_B": b, "models": {},
                           "secondary_floor": {"rule": floor_mode, "source": S.SECONDARY_FLOOR_SOURCE},
                           "attribution_direction": {"rule": X.ATTRIBUTION_DIRECTION,
                                                     "source": X.ATTRIBUTION_DIRECTION_SOURCE}}
    if b != S.B:
        res["note"] = f"reduced bootstrap B={b} (tests only; the frozen value is {S.B})"
    if params["MODELS"] == "three":
        res["models"][PR.GEMMA] = {"model": PR.GEMMA, "status": "not run",
                                   "statement": "Not run (MODELS = three); the existing Gemma-4-31B-it statement stays "
                                                "a statement about the yes/no readout."}
    for m in params["models"]:
        info = st[m]
        if info["status"] == "not run (budget)":
            res["models"][m] = {"model": m, "status": "not run (budget)"}
        elif info["status"] == "g0 not assessable":
            res["models"][m] = g0_final_entry(m, info["g0_final"])
            if info.get("budget_mark_ignored"):
                res["models"][m]["budget_mark_ignored"] = ("listed in not_run_budget.json; a final G0 failure gives "
                                                           "'not assessable (G0)' whatever the budget record says")
        elif info["status"] == "gates failed":
            res["models"][m] = gate_failed_entry(m, info["gates"])
            if info.get("budget_mark_ignored"):
                res["models"][m]["budget_mark_ignored"] = ("listed in not_run_budget.json; a failed gate gives "
                                                           "'not assessable' whatever the budget record says (C5)")
        else:
            bf = run_dir / m / f"bridge_{m}.json"
            bridge = json.loads(bf.read_text()) if bf.is_file() else None
            res["models"][m] = analyse_model(m, info["rows"], info["gates"], ctx, load_yesno(stored, m), bridge,
                                             params["conds"], params["SWAPPED"] == "yes", floor_mode)
    for m in params["models"]:
        sf = run_dir / m / "sealed" / f"gates_sealed_{m}.json"
        if sf.is_file() and res["models"][m].get("status") != "not run (budget)":
            res["models"][m]["g2_sealed_descriptive"] = json.loads(sf.read_text())   # read after the gates only
    rows11 = {m: v["decision"]["row"] for m, v in res["models"].items()
              if v.get("decision") and v["decision"]["table"] == "11.1"}
    res["cross_model"] = {"rows_11_1": rows11,
                          "summary_sentence_allowed": len(rows11) == 3 and len(set(rows11.values())) == 1}
    res = S.strip_private(res)
    write_outputs(res, out)
    return res


def _clean(o):
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return _clean(o.item())
    return o


PRIMARY_WORDS = {"P1": "within-state AUROC", "P2": "useful non-goal acceptance",
                 "P3": "goal-related failure acceptance"}
STATEMENT_WORDS = {"role_statement": "Role statement (true task minus note, unadjusted)",
                   "object_identity_statement": "Object-identity statement (true task minus swapped, unadjusted)"}


def explained_shift(k: str, prim: dict, direction_rule: str) -> str:
    """Review m1 (2026-12-20): name the shift an attribution statement explains. Under C18 = primary_estimate it is
    the question-free shift on L_F in the direction of its own estimate; for an "opposite direction" primary that is
    the opposite of the yes/no direction, and the statements never explain the yes/no shift (row 1 of Section 11.1
    forbids summarising it)."""
    est = prim["L_F"]["estimate"]
    up = (est > 0) if direction_rule == "primary_estimate" else (S.SIGN[k] > 0)
    s = (f"Shift explained: {PRIMARY_WORDS[k]} {'rises' if up else 'falls'} under the true task "
         f"(true task minus goal-blind on L_F {est:+.4f}")
    if prim["final"]["category"] == X.OPP:
        s += ("; this is opposite to the yes/no direction, so the statements explain this question-free shift, "
              "not the yes/no shift")
    return s + ")."


def report_md(res: dict[str, Any]) -> str:
    L = ["# EXP3 results: question-free feasibility readout (ALFWorld logged decision population)", "",
         f"Parameters sha256 `{res['params_sha256']}`; item file sha256 `{res['eval_sha256']}`; "
         f"bootstrap B = {res['bootstrap_B']}.", "",
         "Every model is reported separately. Every contrast names its reference: primaries are true task minus "
         "goal-blind.", ""]
    for m, v in res["models"].items():
        L += [f"## {m}", "", f"Status: {v['status']}."]
        d = v.get("decision")
        if d:
            L += ["", f"Decision table {d['table']}, row {d['row']}: {d['statement']}"]
            L += [f"- {c}" for c in d.get("components", [])]
        if v["status"] == "analysed":
            L += ["", "| Primary (true task minus goal-blind) | Estimate L_F | 95% envelope | Holm p | Verdict L_F | "
                  "Verdict L_R | Final |", "|---|---|---|---|---|---|---|"]
            for k, p in v["primary"].items():
                e = p["L_F"]
                L.append(f"| {k} | {e['estimate']:+.4f} | [{e['env95'][0]:+.4f}, {e['env95'][1]:+.4f}] | "
                         f"{p['verdict_L_F'].get('p_adj')} | {p['verdict_L_F']['label']} | "
                         f"{p['verdict_L_R']['label']} | {p['final']['label']} |")
            s1 = v["S1"]["aware-blind"]
            L += ["", f"S1 version (a), true task minus goal-blind at the goal-blind threshold: "
                  f"{s1['a_common_threshold']['estimate']:+.4f} ({s1['a_verdict_unadjusted']['label']}, unadjusted)."]
            if v.get("labels"):
                L += ["", "Labels on question-free versus yes/no comparisons: " + ", ".join(
                    k.replace("_", "-") for k in v["labels"]) + "."]
            for k, a in v["attribution"].items():
                if a["attribution_eligible"]:
                    st = {n: x["status"] for n, x in a["contrasts"].items()}
                    L.append(f"- Attribution {k} (unadjusted; primary: {a['primary_verdict']}). "
                             f"{a['shift_explained']} "
                             + " ".join(f"{STATEMENT_WORDS[n]}: {a[n]} ({a['statement_reasons'][n]})."
                                        for n in ("role_statement", "object_identity_statement") if n in a)
                             + f" Contrasts {json.dumps(st)}")
                else:
                    st = {n: x["status"] for n, x in a["contrasts_not_attributing"].items()}
                    L.append(f"- Contrasts beside {k}, reported separately and attributing nothing: "
                             f"{a['no_attribution']} Contrasts {json.dumps(st)}")
        L.append("")
    cm = res["cross_model"]
    L += ["## Across models", "", f"Rows of Section 11.1: {json.dumps(cm['rows_11_1'])}. A sentence summarising the "
          f"models is {'allowed' if cm['summary_sentence_allowed'] else 'not allowed'} (it needs all three in the same row).", ""]
    return "\n".join(L)


def write_outputs(res: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(_clean(res), indent=1, sort_keys=True) + "\n")
    (out / "report.md").write_text(report_md(res) + "\n")
    lines = [f"{sha256_file(out / n)}  {n}" for n in ("metrics.json", "report.md")]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--params", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--stored", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval", default=str(EVAL_PATH))
    ap.add_argument("--allow-mock", action="store_true", help="CPU tests only: read rows marked mock")
    a = ap.parse_args(argv)
    if a.allow_mock and os.environ.get("EXP3_CLUSTER") == "1":
        raise AnalysisRefused("--allow-mock is refused in a cluster job", code=2)
    res = run(a.params, a.run, a.stored, a.out, Path(a.eval), allow_mock=a.allow_mock)
    for m, v in res["models"].items():
        d = v.get("decision") or {}
        print(f"{m}: {v['status']} row={d.get('row')}")


if __name__ == "__main__":
    main()
