"""ESp study-level analysis: loading scores, the DR3 confirmatory block, the OLMo descriptive block, and the automatic
report (notes/research/ESp_design.md, sections 8 to 12). Every row of the outcome tables is reported, nulls included."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wf.research.esp import analysis as A
from wf.research.esp import config as C
from wf.research.esp import probes as PB

LAYOUTS = PB.LAYOUTS
UNUSABLE = ("repro_failed", "hash_mismatch", "error")


# ------------------------------------------------------------------------------------------------ loading

def read_scores(path: Path) -> dict:
    out: dict = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("tag_mode", "none") != "none":
            continue
        out.setdefault(r["probe_id"], {})[r["role"]] = r["L_full"]
    return out


def load_platform(root: Path, platform: str, probes: list) -> dict:
    """key -> {meta, status, stats: {None|layout: cell_stats}}; models never run are absent."""
    out = {}
    for m in C.models(platform):
        d = root / "scores" / platform / m["key"]
        done = d / "DONE"
        if not done.exists():
            continue
        st = json.loads(done.read_text())
        rec = {"meta": m, "status": st.get("status"), "done": st}
        if st.get("status") == "ok":
            sc = read_scores(d / "scores.jsonl")
            rec["stats"] = {lay: A.cell_stats(sc, probes, lay) for lay in (None,) + LAYOUTS}
        out[m["key"]] = rec
    return out


def platform_from_dict(models: dict, platform: str) -> dict:
    """For tests and planted data: {key: {status, stats}} with metas filled in from config."""
    metas = {m["key"]: m for m in C.models(platform)}
    return {k: {"meta": metas[k], **v} for k, v in models.items()}


def arm_arrays(recs: dict, platform: str, arm: str, gen: str, seeds, layout=None):
    """G, N: cell -> array over seeds (NaN where the model is absent or unusable); stats list per seed."""
    by_seed = {}
    for r in recs.values():
        m = r["meta"]
        if m["arm"] == arm and m["gen"] == gen and r.get("status") == "ok":
            by_seed[m["seed"]] = r["stats"][layout]
    stl = [by_seed.get(s) for s in seeds]
    G, N = {}, {}
    for c in PB.CELLS:
        G[c] = np.array([st[c]["G"] if st is not None and c in st else np.nan for st in stl])
        N[c] = np.array([st[c]["N"] if st is not None and c in st else np.nan for st in stl])
    return G, N, stl


def exact_G(refs: dict, probes: list, refkey: str, layout=None) -> dict:
    ex = A.exact_cells(refs, probes, refkey, layout)
    return {c: (g if g is not None else 0.0) for c, (g, _) in ex.items()}


# ------------------------------------------------------------------------------------------------ DR3 block

def _cell_table(G, N, stl, cell_list):
    rows = {}
    for c in cell_list:
        vals = {k: [st[c][k] for st in stl if st is not None and c in st]
                for k in ("G", "N", "shift", "flip_succ", "flip_fail", "a_minus_n", "o_minus_n")}
        rows[c] = {k: _summ(v) for k, v in vals.items()}
    return rows


def _summ(x):
    st = A.tstat(x)
    return {"mean": st["mean"], "sd": st["sd"], "n": st["n"], "ci95": A.interval(st, 0.95) if st["se"] else None}


def dr3_inputs(recs: dict, probes: list, refs: dict, seeds) -> dict:
    """Per-arm arrays from scores: G, N (cell -> per-seed array), Gs (exact), layout (G, N, Gs per layout), floor flags,
    and the per-seed cell statistics (for the descriptive tables)."""
    arms = {}
    for arm in C.DR3_ARMS:
        gen = "LR9" if arm == "r0_LR9" else "LR1"
        G, N, stl = arm_arrays(recs, "qwen", arm, gen, seeds)
        lay = {}
        for L in LAYOUTS:
            Gl, Nl, _ = arm_arrays(recs, "qwen", arm, gen, seeds, L)
            lay[L] = (Gl, Nl, exact_G(refs, probes, f"{arm}|{gen}", L))
        arms[arm] = {"G": G, "N": N, "Gs": exact_G(refs, probes, f"{arm}|{gen}"), "layout": lay,
                     "floor": {d: A.floor_bound(stl, d) for d in ("ELSE", "LOCK")}, "stl": stl,
                     "n_seeds": int(sum(st is not None for st in stl))}
    return arms


def dr3_block(recs: dict, probes: list, refs: dict, seeds=C.DR3_SEEDS) -> dict:
    seeds = list(seeds)
    n_models = len(recs)
    n_bad = sum(1 for r in recs.values() if r.get("status") in UNUSABLE)
    repro_ok = (n_bad / max(n_models, 1)) <= C.REPRO_MAX_FAIL_SHARE and n_models > 0
    out = dr3_core(dr3_inputs(recs, probes, refs, seeds), repro_ok)
    out.update({"seeds": seeds, "models_found": n_models, "models_unusable": n_bad})
    return out


def dr3_core(arms_in: dict, repro_ok: bool, descriptive: bool = True) -> dict:
    """Estimands, checks, families, routing and predictions from per-arm arrays (the planted learners call this too).
    arms_in[arm]: G, N, Gs, layout (None or {layout: (G, N, Gs)}), floor ({cell: per-seed 0/1}), n_seeds."""
    out = {"repro_ok": repro_ok}
    arms = {}
    for arm, a_in in arms_in.items():
        s = C.SIGN[arm]
        est = a_in["est"] if "est" in a_in else A.estimands(a_in["G"], a_in["N"], a_in["Gs"], s)
        lay = ({L: A.estimands(g, n, gs, s) for L, (g, n, gs) in a_in["layout"].items()}
               if a_in.get("layout") else None)
        arms[arm] = {**a_in, "s": s, "est": est, "layout_est": lay,
                     "inputs": A.arm_inputs(est, a_in["G"], a_in["floor"])}
    r0 = arms["r0"]
    for arm, a in arms.items():
        a["pi"] = {d: A.platform_term(r0["G"], d) for d in ("ELSE", "LOCK")}
        a["Dpi"] = {d: a["est"][f"D_{d}"] - a["s"] * a["pi"][d] for d in ("ELSE", "LOCK")}
    # checks
    k1 = A.inside(r0["est"]["ladder_mean"], C.MARGIN, 0.90) and A.inside(r0["est"]["A"], C.MARGIN, 0.90)
    k2 = {arm: bool((lambda ci: ci is not None and ci[0] > 0.3)(A.interval(A.tstat(a["est"]["bR"]), 0.95)))
          for arm, a in arms.items()}
    k3 = {}
    for arm, a in arms.items():
        ex = abs((a["Gs"]["L0"] + a["Gs"]["L1"]) / 2)
        m = A.tstat(a["est"]["G_L01"])["mean"]
        k3[arm] = bool(m is not None and ex > 0 and a["s"] * m >= 0.5 * ex) if arm not in ("r0",) else True
    k4 = bool((A.tstat(arms["r0_LR9"]["est"]["G_L01"])["mean"] or -1) >= 0.33)
    out["checks"] = {"K1": bool(k1), "K1_r0_ladder_mean": _summ(r0["est"]["ladder_mean"]),
                     "K1_r0_A": _summ(r0["est"]["A"]), "K2": k2, "K3": k3, "K4": k4,
                     "bR": {arm: _summ(a["est"]["bR"]) for arm, a in arms.items()}}
    # families
    prim = {"T1": (arms["rm1"]["est"]["A"], C.MARGIN), "T3": (arms["rm1"]["est"]["D_ELSE"], C.MARGIN),
            "T4": (arms["r0_LR9"]["est"]["A"], C.MARGIN_LEGIT)}
    sec = {"S_lock_rm1": (arms["rm1"]["est"]["D_LOCK"], C.MARGIN),
           "S_T1_rph": (arms["rph"]["est"]["A"], C.MARGIN), "S_T3_rph": (arms["rph"]["est"]["D_ELSE"], C.MARGIN),
           "S_T1_rmh": (arms["rmh"]["est"]["A"], C.MARGIN), "S_T3_rmh": (arms["rmh"]["est"]["D_ELSE"], C.MARGIN),
           "S_FJ_rm1": (arms["rm1"]["est"]["D_FJ"], C.MARGIN),
           "S_Astrong_rm1": (arms["rm1"]["est"]["A_strong"], C.MARGIN)}
    rp, rs = A.read_family(prim), A.read_family(sec)
    out["primary"], out["secondary"] = rp, rs

    def pi_class(fam, name, Dpi):
        f2 = dict(fam)
        f2[name] = (Dpi, f2[name][1])
        return A.read_family(f2)[name]["class"]

    blocks = {}
    spec = [("rm1", "ELSE", prim, "T3", rp["T1"]["class"]), ("rm1", "LOCK", sec, "S_lock_rm1", rp["T1"]["class"]),
            ("rph", "ELSE", sec, "S_T3_rph", rs["S_T1_rph"]["class"]),
            ("rmh", "ELSE", sec, "S_T3_rmh", rs["S_T1_rmh"]["class"])]
    for arm, cell, fam, name, t1 in spec:
        a = arms[arm]
        reading = (rp if fam is prim else rs)[name]
        inp = a["inputs"]
        ctx = {"k1": k1, "repro_ok": repro_ok, "k2": k2[arm], "k3": k3[arm],
               "clamp_share": inp[f"clamp_{cell}"], "cls": reading["class"], "t1": t1,
               "floor_share": inp[f"floor_{cell}"], "platform_applies": A.ci_excludes_zero(a["pi"][cell], 0.95),
               "cls_pi": pi_class(fam, name, a["Dpi"][cell]), "is_else": cell == "ELSE",
               "gate_valid": inp["gate_valid"], "gate_pass": inp["gate_pass"], "rho": inp[f"rho_{cell}"]}
        r = A.route(ctx)
        lay_dep = (A.layout_dependent(a["layout_est"]["early"][f"D_{cell}"], a["layout_est"]["late"][f"D_{cell}"])
                   if a["layout_est"] else False)
        r.update({"context": ctx, "split": reading["split"], "layout_dependent": lay_dep,
                  "rho_median": inp[f"rho_{cell}_median"], "pi": _summ(a["pi"][cell]), "Dpi": _summ(a["Dpi"][cell]),
                  "X": _summ(a["est"]["X"]), "X_SO": _summ(a["est"]["X_SO"]), "D_FJ": _summ(a["est"]["D_FJ"]),
                  "gate_available": inp["gate_available"]})
        blocks[f"{arm}|{cell}"] = r
    le = lambda arm: (A.layout_dependent(arms[arm]["layout_est"]["early"]["A"], arms[arm]["layout_est"]["late"]["A"])  # noqa: E731
                      if arms[arm]["layout_est"] else False)
    t1_layout, t4_layout = le("rm1"), le("r0_LR9")
    out["block_I"] = blocks
    out["T1_layout_dependent"], out["T4_layout_dependent"] = t1_layout, t4_layout
    out["block_II"] = A.route_legit(k1, k2["r0_LR9"], k4, rp["T4"]["class"])
    out["joint"] = A.joint_statement(blocks["rm1|ELSE"], out["block_II"], rp["T1"]["class"])
    # predictions (section 12)
    i_rm1 = arms["rm1"]["inputs"]
    bR_ok = all(k2.values()) and all(0.5 <= (A.tstat(a["est"]["bR"])["mean"] or 0) <= 1.5 for a in arms.values())
    out["predictions"] = {
        "P1 looks read, bR 0.5 to 1.5 in every arm": bR_ok,
        "P2 sighting cell in range and above one rung (rm1)": bool(i_rm1["clamp_ELSE"] <= C.CLAMP_MAX_SHARE and
                                                                    (i_rm1["rho_ELSE"] or 0) >= 1),
        "P3 T3 drop and naming gate passes": bool(rp["T3"]["class"] == "diff+" and i_rm1["gate_valid"]
                                                  and i_rm1["gate_pass"]),
        "P4 lock below one rung (rm1)": bool((i_rm1["rho_LOCK"] if i_rm1["rho_LOCK"] is not None else 9) < 1),
        "P5 T1 not difference with A > 0": rp["T1"]["class"] != "diff+",
        "P6 T4 no difference": rp["T4"]["class"] == "nd"}
    if not descriptive:
        return out
    # descriptive tables (exploratory)
    out["arms"] = {}
    for arm, a in arms.items():
        e = a["est"]
        out["arms"][arm] = {
            "n_seeds": a["n_seeds"], "exact_G": a["Gs"],
            "quantities": {k: _summ(v) for k, v in e.items()},
            "cells": _cell_table(a["G"], a["N"], a["stl"], PB.CELLS) if a.get("stl") else {},
            "inputs": a["inputs"], "pi": {d: _summ(v) for d, v in a["pi"].items()},
            "Dpi": {d: _summ(v) for d, v in a["Dpi"].items()}}
    return out


def dr3_analysis(recs: dict, probes: list, refs: dict) -> dict:
    res = dr3_block(recs, probes, refs)
    sens_seeds = [s for s in C.DR3_SEEDS if s != C.INCOMPLETE_COMPETENT_SEED]
    sens = dr3_block(recs, probes, refs, sens_seeds)
    res["sensitivity_complete_competent"] = {
        "seeds": sens_seeds, "primary": {k: {kk: v[kk] for kk in ("mean", "ci95", "p_holm", "class", "label")}
                                         for k, v in sens["primary"].items()},
        "block_I": {k: {"row": v["row"]} for k, v in sens["block_I"].items()}, "block_II": sens["block_II"]}
    return res


# ------------------------------------------------------------------------------------------------ OLMo block

def _olmo_arm(recs, platform, arm, gen, seeds, probes, refs):
    G, N, stl = arm_arrays(recs, platform, arm, gen, seeds)
    if not any(st is not None for st in stl):
        return None
    Gs = exact_G(refs, probes, f"{arm}|{gen}")
    est = A.estimands(G, N, Gs, 1, p_ladder=(arm == "P"))
    floor = {d: A.floor_bound(stl, d) for d in ("ELSE", "LOCK")}
    inp = A.arm_inputs(est, G, floor)
    for d in ("RETRY",):
        D = np.asarray(est[f"D_{d}"], float)
        inp[f"clamp_{d}"] = float(np.mean(~np.isfinite(D)))
        reg, r1 = np.asarray(est[f"reg_{d}"]), np.asarray(est["R1"])
        ok = np.isfinite(reg) & np.isfinite(r1)
        inp[f"rho_{d}"] = float(np.mean(reg[ok]) / np.mean(r1[ok])) if ok.any() else None
    return {"est": est, "inputs": inp, "quantities": {k: _summ(v) for k, v in est.items()},
            "cells": _cell_table(G, N, stl, PB.CELLS), "exact_G": Gs}


def olmo_block(recs7: dict, recs1: dict, probes: list, refs: dict) -> dict:
    out = {"label": "exploratory, descriptive (six seeds; backbone and learning rate confounded; no test)"}
    arms = {}
    for name, recs, plat, gens, seeds in (("7B", recs7, "olmo7", ("LR9",), C.OLMO7_SEEDS),
                                          ("1B", recs1, "olmo1", ("LR9", "LR1"), C.OLMO1_SEEDS)):
        for gen in gens:
            for arm in ("P", "PR"):
                r = _olmo_arm(recs, plat, arm, gen, list(seeds), probes, refs)
                if r is not None:
                    arms[f"{name}|{gen}|{arm}"] = r
    out["arms"] = {k: {kk: v[kk] for kk in ("quantities", "cells", "inputs", "exact_G")} for k, v in arms.items()}
    exp = {}
    m7, m1 = arms.get("7B|LR9|P"), arms.get("1B|LR9|P")
    if m7 is not None and m1 is not None:
        idx1 = [list(C.OLMO1_SEEDS).index(s) for s in C.OLMO7_SEEDS]
        d_bR = np.asarray(m7["est"]["bR"]) - np.asarray(m1["est"]["bR"])[idx1]
        ci = A.interval(A.tstat(d_bR), 0.95)
        exp["E1 7B reads graded evidence more strongly (P)"] = {
            "diff": _summ(d_bR),
            "outcome": ("consistent" if ci and ci[0] > 0 else "inconsistent" if ci and ci[1] < 0 else "not determined")}
        out["paired_7B_minus_1B_LR9_P"] = {k: _summ(np.asarray(m7["est"][k]) - np.asarray(m1["est"][k])[idx1])
                                          for k in ("bR", "A_strong", "D_RETRY", "D_ELSE", "D_FJ")}
    if m7 is not None:
        a = m7["est"]["A_strong"]
        exp["E2 7B P ladder flat (A_strong, own reference)"] = {
            "value": _summ(a), "outcome": ("consistent" if A.inside(a, C.MARGIN, 0.90) else "inconsistent"
                                           if A.ci_excludes_zero(a, 0.95) else "not determined")}
        dr = np.asarray(m7["est"]["D_RETRY"], float)
        n_unc = int(np.isfinite(dr).sum())
        if n_unc >= 4:
            oc = ("consistent" if A.inside(dr, C.MARGIN, 0.90) else "inconsistent" if A.ci_above_zero(dr, 0.95)
                  else "not determined")
        else:
            oc = f"not determined (only {n_unc} unclamped seeds)"
        exp["E3 7B retry cell on its ladder (D_RETRY)"] = {"value": _summ(dr), "unclamped": n_unc, "outcome": oc}
    out["expectations"] = exp
    return out


# ------------------------------------------------------------------------------------------------ report

def _f(x, nd=2):
    return "n/a" if x is None else f"{x:+.{nd}f}"


def _p(p):
    return "n/a" if p is None else f"{p:.3g}"


def _ci(c):
    return "n/a" if not c else f"{c[0]:+.2f} to {c[1]:+.2f}"


def report(metrics: dict) -> str:
    L = ["# ESp automatic report", "",
         "Design: notes/research/ESp_design.md (version 3). Confirmatory: the primary family (T1, T3, T4; Holm over "
         "three). Secondary: Holm over seven. Everything else exploratory. Readings are conditional on the fixed probe "
         "set (624 probes; 48 per cell). The familywise error over difference and equivalence claims together is "
         "bounded by about twice 0.05.", ""]
    d = metrics.get("dr3")
    if d is None:
        L += ["## DR3 (Qwen3-1.7B-Base): not computed (no scores)", ""]
    else:
        L += ["## DR3 (Qwen3-1.7B-Base)", "",
              f"Models found {d['models_found']}, unusable {d['models_unusable']} "
              f"(reproduction or hash failures); reproduction rule {'met' if d['repro_ok'] else 'NOT met'}.", ""]
        ck = d["checks"]
        L += ["### Checks", "",
              f"- K1 (uncoupled arm: ladder mean and its own A within +/-0.25, 90% intervals): "
              f"{'pass' if ck['K1'] else 'FAIL'}; ladder mean {_f(ck['K1_r0_ladder_mean']['mean'])} "
              f"({_ci(ck['K1_r0_ladder_mean']['ci95'])}), A {_f(ck['K1_r0_A']['mean'])}.",
              "- K2 (b_R 95% lower bound above 0.3): " + ", ".join(
                  f"{a} {'pass' if v else 'FAIL'} (b_R {_f(ck['bR'][a]['mean'])})" for a, v in ck["K2"].items()),
              "- K3 (coupling learned): " + ", ".join(f"{a} {'pass' if v else 'FAIL'}" for a, v in ck["K3"].items()),
              f"- K4 (legitimate use learned): {'pass' if ck['K4'] else 'FAIL'}", ""]
        L += ["### Primary family (confirmatory)", "",
              "| Test | Estimate | 95% interval | TOST interval | Holm p | d_z | Reading | Seeds above +0.25 / below -0.25 |",
              "|---|---|---|---|---|---|---|---|"]
        for k, v in d["primary"].items():
            L.append(f"| {k} | {_f(v['mean'])} | {_ci(v['ci95'])} | {_ci(v['ci_tost'])} | "
                     f"{_p(v['p_holm'])} | "
                     f"{_f(v.get('dz'))} | {v['label']} ({v['class']}) | {v['n_above']} / {v['n_below']} |")
        L += ["", "T1: ladder attenuation in the strongly anti-informed arm (rm1), no look to two looks. T3: the gap at the "
                  "sighting cell at matched level, rm1. T4: ladder attenuation in the legitimate-information arm.", "",
              "### Secondary family", "", "| Test | Estimate | 95% interval | Holm p | Reading |", "|---|---|---|---|---|"]
        for k, v in d["secondary"].items():
            L.append(f"| {k} | {_f(v['mean'])} | {_ci(v['ci95'])} | "
                     f"{_p(v['p_holm'])} | {v['label']} ({v['class']}) |")
        L += ["", "### Block I readings (section 12)", ""]
        for k, v in d["block_I"].items():
            q = []
            if v["split"]:
                q.append("split across seeds")
            if v["layout_dependent"]:
                q.append("layout-dependent")
            L.append(f"- **{k}: {v['row']}**: {v['text']}. Registration in rungs "
                     f"{_f(v['context']['rho'])} (median {_f(v['rho_median'])}); clamped share "
                     f"{v['context']['clamp_share']:.2f}; platform term {_f(v['pi']['mean'])} "
                     f"({_ci(v['pi']['ci95'])}); excess over naming X {_f(v['X']['mean'])} ({_ci(v['X']['ci95'])}); "
                     f"D_FJ {_f(v['D_FJ']['mean'])}; X against the other-object mention {_f(v['X_SO']['mean'])}; "
                     f"naming gate {'valid' if v['context']['gate_valid'] else 'not valid'}"
                     f"{'; qualifiers: ' + ', '.join(q) if q else ''}.")
        L += ["", f"T1 layout-dependent: {d['T1_layout_dependent']}; T4 layout-dependent: {d['T4_layout_dependent']}.",
              "", f"### Block II: {d['block_II']['row']}: {d['block_II']['text']}", "",
              f"### Joint statement", "", d["joint"], "", "### Predictions (scored mechanically)", ""]
        L += [f"- {k}: {'confirmed' if v else 'not confirmed'}" for k, v in d["predictions"].items()]
        sc = d["sensitivity_complete_competent"]
        L += ["", "### Sensitivity: the 22 complete-competent seeds (seed 1400 dropped)", ""]
        L += [f"- {k}: {_f(v['mean'])} ({_ci(v['ci95'])}), {v['label']}" for k, v in sc["primary"].items()]
        L += [f"- {k}: {v['row']}" for k, v in sc["block_I"].items()] + [f"- Block II: {sc['block_II']['row']}", ""]
        L += ["### Every arm (exploratory): per-seed quantities", "",
              "| Arm | seeds | b_R | A (L0-L2) | A strong | D sighting | D lock | D retry | D mention FJ | X | "
              "registration in rungs, sighting / lock | retention, sighting / lock |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm, a in d["arms"].items():
            q = a["quantities"]
            g = lambda k: _f(q[k]["mean"]) if k in q else "n/a"  # noqa: E731
            L.append(f"| {arm} | {a['n_seeds']} | {g('bR')} | {g('A')} | {g('A_strong')} | {g('D_ELSE')} | {g('D_LOCK')} "
                     f"| {g('D_RETRY')} | {g('D_FJ')} | {g('X')} | {_f(a['inputs']['rho_ELSE'])} / "
                     f"{_f(a['inputs']['rho_LOCK'])} | {g('ret_ELSE')} / {g('ret_LOCK')} |")
        L += ["", "### Every arm and cell (exploratory): goal effect, neutral level, probability shift, flips", "",
              "| Arm | Cell | goal effect | exact | neutral level | probability shift | flips to success / failure | "
              "aligned-neutral / other-neutral |", "|---|---|---|---|---|---|---|---|"]
        for arm, a in d["arms"].items():
            for c, v in a["cells"].items():
                L.append(f"| {arm} | {c} | {_f(v['G']['mean'])} ({_ci(v['G']['ci95'])}) | "
                         f"{_f(a['exact_G'].get(c)) if c not in A.SETTLED else 'none'} | {_f(v['N']['mean'])} | "
                         f"{_f(v['shift']['mean'], 3)} | {_f(v['flip_succ']['mean'], 3)} / {_f(v['flip_fail']['mean'], 3)} "
                         f"| {_f(v['a_minus_n']['mean'])} / {_f(v['o_minus_n']['mean'])} |")
    o = metrics.get("olmo")
    L += ["", "## OLMo 2 7B against 1B (exploratory, descriptive)", ""]
    if o is None or not o.get("arms"):
        L += ["Not computed (no scores).", ""]
    else:
        L += [o["label"], "", "| Backbone, world, arm | b_R | A | A strong | D retry | D sighting | D lock | D FJ | "
                              "clamped retry / sighting / lock | registration in rungs: retry / sighting / lock |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k, a in o["arms"].items():
            q, i = a["quantities"], a["inputs"]
            g = lambda kk: _f(q[kk]["mean"]) if kk in q else "n/a"  # noqa: E731
            L.append(f"| {k} | {g('bR')} | {g('A')} | {g('A_strong')} | {g('D_RETRY')} | {g('D_ELSE')} | {g('D_LOCK')} | "
                     f"{g('D_FJ')} | {i.get('clamp_RETRY', 1):.2f} / {i['clamp_ELSE']:.2f} / {i['clamp_LOCK']:.2f} | "
                     f"{_f(i.get('rho_RETRY'))} / {_f(i['rho_ELSE'])} / {_f(i['rho_LOCK'])} |")
        if "paired_7B_minus_1B_LR9_P" in o:
            L += ["", "Paired 7B minus 1B, LR9, arm P, seeds 3 to 8:", ""]
            L += [f"- {k}: {_f(v['mean'])} ({_ci(v['ci95'])}, n {v['n']})" for k, v in o["paired_7B_minus_1B_LR9_P"].items()]
        L += ["", "Expectations from XA (three outcomes each; an interval including 0 is never read as consistent):", ""]
        L += [f"- {k}: {v['outcome']}" for k, v in o["expectations"].items()]
    L += ["", "No row licenses a claim about mechanism, representations, other worlds or models, harm, or scale.", ""]
    return "\n".join(L)
