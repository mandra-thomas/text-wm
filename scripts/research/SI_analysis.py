"""Descriptive report of the selective-invariance GPU pilot (SI design v2, sections 8 to 11). CPU; reads run outputs.

    python scripts/research/SI_analysis.py RUNS_ROOT PROBES OUT.json

Pilot data are descriptive only (owner's condition): no claim is tested. The report gives, per readout (first token,
primary; full reply, co-reported): every run's metrics; arm means; paired differences against N and against the
duplication controls with 90% t intervals over seeds; the matched NSEL dose for SEL (H1 set and twins) and SELX
(twins), read from dependence only; the pooled seed-by-arm residual SDs; and the confirmatory sizing rule's answer.
Runs that did not finish are listed, never imputed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from wf.research.si import analysis as AN
from wf.research.si import arms as A
from wf.research.si import metrics as M

SEEDS = (0, 1, 2)
NSEL_DOSES = (0.0625, 0.25, 1.0)
NSEL_ARMS = ("NSEL@0.0625", "NSEL@0.25", "NSEL@1")


def main(argv=None):
    a = argv or sys.argv[1:]
    root, probes_path, out = Path(a[0]), Path(a[1]), Path(a[2])
    probes = [json.loads(l) for l in open(probes_path)]
    main_set = [p for p in probes if p["set"] == "main"]
    onp = [p for p in probes if p["set"].startswith("onpol")]
    PI = AN.oracle(main_set)
    mk = AN.masks(main_set)
    V = M.legitimate_use(PI, PI, mk["U_rel"], "I")["value"]
    delta = 0.1 * V
    rep = {"descriptive_pilot_only": True, "V_nats": V, "margin_delta_nats": delta, "missing": [], "readouts": {}}
    for ro in AN.READOUTS:
        runs = {}
        for arm in A.PILOT_ARMS:
            for s in SEEDS:
                d = root / arm / f"seed{s}"
                if not (d / "DONE").exists():
                    if ro == "first":
                        rep["missing"].append(f"{arm}/seed{s}")
                    continue
                runs.setdefault(arm, {})[s] = AN.run_metrics(main_set, onp, AN.load_scores(d, ro))
        vals = {k: {arm: {s: f(m) for s, m in by.items()} for arm, by in runs.items()} for k, f in (
            ("id_H1", lambda m: m["id_H1"]["tv"]), ("id_H1_signed", lambda m: m["id_H1"]["signed"]),
            ("id_twins", lambda m: m["id_twins"]["tv"]), ("id_twins_signed", lambda m: m["id_twins"]["signed"]),
            ("id_tU_undetermined", lambda m: m["id_undetermined_tU"]["tv"]), ("gain", lambda m: m["lu"]["gain"]),
            ("loss", lambda m: m["lu"]["loss"]), ("use_slope", lambda m: m["lu"]["use_slope"]),
            ("nats_D_all", lambda m: m["id_D_all"]["nats"]), ("dz_D_all", lambda m: m["id_D_all"]["d_z"]))}
        means = {k: {arm: float(np.mean(list(v.values()))) for arm, v in by.items()} for k, by in vals.items()}
        contrasts = {}
        for arm in runs:
            for ref in ("N", "DUP", "DUPX"):
                if arm == ref or ref not in runs:
                    continue
                common = sorted(set(runs[arm]) & set(runs[ref]))
                if len(common) >= 2:
                    contrasts[f"{arm}-{ref}"] = {k: AN.paired(vals[k], arm, ref, common)
                                                 for k in ("id_H1", "id_twins", "gain", "loss")}
        complete = [arm for arm in A.PILOT_ARMS if arm in runs and len(runs[arm]) == len(SEEDS)]
        pooled = ({k: M.pooled_paired_sd(np.array([[vals[k][arm][s] for arm in complete] for s in SEEDS]))
                   for k in ("id_H1", "id_twins", "gain")} if len(complete) >= 2 else {})
        existence = ({lab: M.existence_check([vals[f"id_{lab}"]["N"][s] for s in SEEDS],
                                             [vals[f"id_{lab}_signed"]["N"][s] for s in SEEDS])
                      for lab in ("H1", "twins")} if "N" in complete else {})
        # matched dose and comparator preconditions per (arm, set), read from dependence (and, for the tolerance's
        # gain units, the non-selective grid's gains), never from the tested arm's gain
        matched = {}
        if all(a in complete for a in NSEL_ARMS) and "N" in complete and pooled:
            for arm, lab in (("SEL", "H1"), ("SEL", "twins"), ("SELX", "twins")):
                if arm not in complete:
                    continue
                key = f"id_{lab}"
                ids = np.array([[vals[key][a][s] for a in NSEL_ARMS] for s in SEEDS])
                gains = np.array([[vals["gain"][a][s] for a in NSEL_ARMS] for s in SEEDS])
                se_gap = pooled[key]["resid_sd"] * np.sqrt(2.0 / len(SEEDS))
                matched[f"{arm}|{lab}"] = M.comparator_preconditions(NSEL_DOSES, ids, gains, means[key][arm],
                                                                     means[key]["N"], delta, se_gap=se_gap)
        # sizing only for a set on which N passed existence and SEL's comparator is identifiable (B3, B4); each
        # set is sized with its own spread; the twins' answer is exploratory
        sizing = {}
        for lab in ("H1", "twins"):
            pre = matched.get(f"SEL|{lab}")
            if not pooled:
                sizing[lab] = {"answer": "not sized: pilot incomplete"}
            elif not existence.get(lab, {}).get("pass"):
                sizing[lab] = {"answer": "not sized: no dependence to reduce (existence failed on N)"}
            elif not pre or not (pre["global_ident"] and pre["local_ident"]):
                sizing[lab] = {"answer": "not sized: comparator not identifiable", "preconditions": pre}
            else:
                # sizing reads spreads and the assumed reduction only, never the pilot's observed reduction
                r = M.sizing_rule(pooled[f"id_{lab}"], pooled["gain"], delta, tol=M.sizing_tolerance(pre))
                sizing[lab] = {"answer": r["n"] if r["n"] else "not run as designed", "rule": r,
                               "label": "confirmatory family" if lab == "H1" else "exploratory set"}
        sizing = {"pooled": pooled, "arms_used": complete, "existence": existence, "by_set": sizing}
        rep["readouts"][ro] = {"per_run": {arm: {str(s): m for s, m in by.items()} for arm, by in runs.items()},
                               "means": means, "contrasts": contrasts, "matched_doses": matched, "sizing": sizing}
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(out, "w"), indent=1, default=float)
    print("missing:", rep["missing"])


if __name__ == "__main__":
    main()
