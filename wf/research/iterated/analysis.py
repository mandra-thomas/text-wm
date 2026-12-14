"""W9 v2: regime analysis of house-loop runs, CPU or neural (notes/research/W9v2_design.md, sections 5 and 6.3).

A run is a dict {"config": house_dynamics.Config fields, "initial": metrics of the start predictor, "rounds": [per-round
metrics], "block": label}. Runs are grouped into configuration families (every field but start, seed and freeze);
each family's noise scale comes from its frozen-policy runs (0 for the exact learner); every family and start is
classified by regimes.classify_config, and compared with the predictions fixed before any run (`predicted`).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from wf.research.iterated import house_dynamics as H
from wf.research.iterated import regimes as RG

COLLECTORS = {"same": (0.0, "informed"), "priv": (1.0, "informed"), "mixinf": (0.5, "informed"),
              "mixanti": (0.5, "anti")}


def collector_name(cfg: dict) -> str:
    for k, (lam, kind) in COLLECTORS.items():
        if cfg["priv_mix"] == lam and (lam == 0.0 or cfg["priv_kind"] == kind):
            return k
    return f"l{cfg['priv_mix']}{cfg['priv_kind']}"


def predicted(cfg: dict, start: float) -> set:
    """Predictions from the reduced theory (iterated_learning_dynamics.md) for the primary measure (error on seen
    cells), per configuration and start: the set of regime labels the theory allows. Version 1 was committed at 7b9f2e8
    before any run; this version 2 was written after the independent review (findings 3 and 5) and before any result
    was read; the design note, section 6.3, gives both and the reasons for every change."""
    col = collector_name(cfg)
    if col == "priv":
        return {"preservation"}
    if col == "mixanti":
        return {"amplification"} if start == 0.0 else {"preservation", "lock-in", "amplification"}
    if col == "mixinf":
        return {"oscillation"} if cfg["planner"] == "threshold" and cfg["rho"] == 0.0 else {"preservation"}
    no_error = {"accurate", "preservation"}            # same-information, exact start: only learner bias, not grown
    if cfg["A"] > 0:                                    # prior pseudo-count centred on a FIXED pessimistic predictor
        if start < 0:
            if cfg["planner"] == "threshold":
                return {"lock-in"} if cfg["rho"] == 0.0 else {"lock-in", "correction"}
            return {"correction"}
        return no_error | {"correction"}
    if start == 0.0:
        return no_error | ({"drift"} if cfg["N"] <= 200 else set())
    if cfg["eps"] == 0.0 and cfg["planner"] == "threshold":
        return {"lock-in"}
    return {"correction"}


def predicted_family(cfg: dict) -> bool:
    """True where the theory predicts bistability across starts (a fixed pessimistic prior plus the threshold rule and
    fresh data, S4/S5)."""
    return collector_name(cfg) == "same" and cfg["A"] > 0 and cfg["planner"] == "threshold" and cfg["rho"] == 0.0


MEASURES = ("error_seen", "error_all", "probe_excess_unsettled")


def _sigma(frozen: list, m: str) -> float:
    """Late noise of a measure: root mean square over frozen-policy control runs of the standard deviation of the
    measure over rounds 1 to the end (round 0 is excluded: it is the first fit)."""
    per = [np.std([rr[m] for rr in fr["rounds"][1:]], ddof=1) for fr in frozen]
    return float(np.sqrt(np.mean(np.square(per)))) if per else 0.0


def _sigma1(frozen_fresh: list, frozen: list, m: str) -> float:
    """Noise of the one-update value x[1] (a fit to one round's data, the same in fresh and kept mode, because round 0
    has no earlier data): the late noise of the FRESH-mode frozen controls of the same collector, planner and
    exploration, whose every round is an independent single-round fit; without them, the between-seed standard
    deviation of the frozen controls' round-0 value."""
    if frozen_fresh:
        return _sigma(frozen_fresh, m)
    v = [fr["rounds"][0][m] for fr in frozen]
    return float(np.std(v, ddof=1)) if len(v) >= 2 else 0.0


def analyse_runs(runs: list, dest: Path, extra_files: dict | None = None, prefix: str = "W9v2_cpu") -> dict:
    fams: dict = {}
    for r in runs:
        c = dict(r["config"])
        key = json.dumps({k: v for k, v in c.items() if k not in ("start", "seed", "freeze")}, sort_keys=True)
        fams.setdefault(key, {"runs": [], "frozen": []})["frozen" if c["freeze"] else "runs"].append(r)

    def fresh_twin(key: str) -> list:
        d = json.loads(key)
        d["rho"] = 0.0
        return fams.get(json.dumps(d, sort_keys=True), {}).get("frozen", [])
    report = {"families": [], "n_runs": len(runs), "params": asdict(RG.Params()),
              "note": "sigma 0 for the exact (population) learner; for sample learners from frozen-policy controls"}
    for key, f in sorted(fams.items()):
        if not f["runs"]:
            continue
        cfg = json.loads(key)
        rs = sorted(f["runs"], key=lambda r: (r["config"]["start"], r["config"]["seed"]))
        fam = {"config": cfg, "block": rs[0]["block"], "collector": collector_name(cfg), "n_runs": len(rs),
               "n_frozen": len(f["frozen"]),
               "no_noise_control": cfg["learner"] != "population" and not f["frozen"],
               "predicted_bistable": predicted_family(cfg), "measures": {},
               "starts": {}}
        for m in MEASURES:
            # sample and neural learners: the noise scale of the frozen-policy controls; without one (allowed only in
            # the minimal neural plan) the margin alone, and the family is flagged
            noisy = cfg["learner"] != "population" and bool(f["frozen"])
            sig = _sigma(f["frozen"], m) if noisy else 0.0
            sig1 = _sigma1(fresh_twin(key), f["frozen"], m) if noisy else 0.0
            items = []
            for r in rs:
                x, s_ = H.trajectory(r, m)
                items.append({"x": x, "support": s_, "sigma": sig, "sigma1": sig1, "start": r["config"]["start"]})
            whole = RG.classify_config(items)
            per_start = {}
            for st in sorted({it["start"] for it in items}):
                sub = [it for it in items if it["start"] == st]
                c1 = RG.classify_config(sub)
                per_start[str(st)] = {"label": c1["label"], "detail": c1["detail"],
                                      "runs": [{"seed": r["config"]["seed"], "label": rr["label"], "detail":
                                                rr["detail"], "x": [round(float(v), 4) for v in it["x"]],
                                                "support": [None if not np.isfinite(v) else round(float(v), 4)
                                                            for v in it["support"]]}
                                               for it, rr, r in zip(sub, c1["runs"],
                                                                     [r for r in rs if r["config"]["start"] == st])]}
            fam["measures"][m] = {"sigma": sig, "sigma1": sig1, "family_label": whole["label"],
                                  "attracting_groups": whole.get("attracting_groups"), "family_detail": whole["detail"],
                                  "groups": whole["groups"], "by_start": per_start}
        prim = fam["measures"]["error_seen"]
        for st, d in prim["by_start"].items():
            pred = predicted(cfg, float(st))
            fam["starts"][st] = {"predicted": sorted(pred), "label": d["label"], "match": d["label"] in pred}
        fam["bistable"] = prim["family_label"] == "bistability"
        fam["bistable_match"] = (fam["bistable"] == fam["predicted_bistable"]) if len(fam["starts"]) >= 2 else None
        fam["incompetent_rounds"] = sum(1 for r in rs for rr in r["rounds"] if rr.get("competence_pass") is False)
        for tag, idx in (("first", 0), ("last", -1)):
            fam[f"regret_{tag}"] = float(np.mean([r["rounds"][idx]["regret"] for r in rs]))
            fam[f"goal_obtained_{tag}"] = float(np.mean([r["rounds"][idx]["collector"]["goal_obtained"] for r in rs]))
            fam[f"support_{tag}"] = float(np.nanmean([r["rounds"][idx]["support_seen"] for r in rs]))
        report["families"].append(fam)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{prefix}_metrics.json").write_text(json.dumps(report, indent=1, default=float))
    (dest / f"{prefix}_report.md").write_text(render(report))
    for name, text in (extra_files or {}).items():
        (dest / name).write_text(text)
    lines = []
    for p in sorted(dest.glob("*")):
        if p.name != "SHA256SUMS":
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}")
    (dest / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return report


def _fmt_cfg(c: dict) -> str:
    s = f"{c['planner']}, explore {c['eps']:g}, {'kept' if c['rho'] else 'fresh'}"
    if c["A"]:
        s += f", prior {c['A']:g}" + (f" at {c['prior_shift']:+g}" if c.get("prior_shift") is not None else "")
    if c["N"] != 1000:
        s += f", N {c['N']}"
    if c["learner"] == "population":
        s += ", exact learner"
    return s


def render(rep: dict) -> str:
    out = ["# W9 v2 house loop: regimes by configuration and start", "",
           "Generated by wf/research/iterated/analysis.py. Primary measure: mean log-odds error of the predictor on "
           "seen cells (nats; 0 is correct). Each row is one configuration and one start (planted log-odds shift of "
           "the start predictor); its seeds are classified together by wf/research/iterated/regimes.py. 'predicted' "
           "is the set of labels allowed by the predictions (version 2, design note section 6.3). Trajectory: start "
           "value, after round 0 (one update), after the last round, for the first seed. Support: fresh data on seen "
           "cells relative to the same collector on the exact predictor, last round, mean over seeds. sigma / sigma1: "
           "late noise and noise of the one-update value from frozen-policy controls (0 for the exact learner; "
           "'none' if the family has no frozen control and only the margin is used).", "",
           "| block | collector | configuration | start | predicted | observed | match | trajectory | "
           "support last | sigma / sigma1 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for f in rep["families"]:
        prim = f["measures"]["error_seen"]
        for st, d in f["starts"].items():
            r0 = prim["by_start"][st]["runs"][0]
            sup = [rr["support"][-1] for rr in prim["by_start"][st]["runs"] if rr["support"][-1] is not None]
            noise = "none" if f.get("no_noise_control") else f"{prim['sigma']:.3f} / {prim['sigma1']:.3f}"
            match = "undetermined" if d["label"] == "undetermined" else ("yes" if d["match"] else "no")
            out.append(f"| {f['block']} | {f['collector']} | {_fmt_cfg(f['config'])} | {float(st):+g} | "
                       f"{'/'.join(d['predicted'])} | {d['label']} | {match} | "
                       f"{r0['x'][0]:+.2f}, {r0['x'][1]:+.2f}, {r0['x'][-1]:+.2f} | "
                       f"{np.mean(sup) if sup else float('nan'):.2f} | {noise} |")
    rows = [d for f in rep["families"] for d in f["starts"].values()]
    det = [d for d in rows if d["label"] != "undetermined"]
    out += ["", f"Per-start predictions matched in {sum(d['match'] for d in det)} of {len(det)} classified rows "
                f"({len(rows) - len(det)} undetermined).", "",
            "## Bistability across starts (configurations with two or more starts)", "",
            "| block | collector | configuration | predicted bistable | observed family label | attracting groups | "
            "groups of late values |", "|---|---|---|---|---|---|---|"]
    for f in rep["families"]:
        if len(f["starts"]) < 2:
            continue
        prim = f["measures"]["error_seen"]
        out.append(f"| {f['block']} | {f['collector']} | {_fmt_cfg(f['config'])} | "
                   f"{'yes' if f['predicted_bistable'] else 'no'} | {prim['family_label']} ({prim['family_detail']}) |"
                   f" {prim.get('attracting_groups', '')} | "
                   f"{'; '.join(', '.join(f'{v:+.2f}' for v in g) for g in prim['groups'])} |")
    return "\n".join(out) + "\n"
