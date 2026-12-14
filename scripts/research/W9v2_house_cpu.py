"""W9 v2: the CPU house iterated-loop experiments (notes/research/W9v2_design.md, section 6). Exploratory.

    python scripts/research/W9v2_house_cpu.py run --out runs_mock/W9v2_cpu [--blocks A B C D] [--limit N]
    python scripts/research/W9v2_house_cpu.py analyse --out runs_mock/W9v2_cpu --dest notes/research/W9v2_analysis

`run` executes every configuration of the chosen blocks, one process, one run at a time; each run is saved as
OUT/runs/<cid>.json (atomic) when it finishes, and a rerun skips runs whose file exists (per-run checkpoint). The fixed
sets (panel, probes, deployment episodes) are built once and cached in OUT/fixed_LR1.pkl.

`analyse` groups runs into configuration families (everything but start and seed), takes each family's noise scale
from its frozen-policy control runs, classifies every family's runs with wf.research.iterated.regimes, compares the
labels with the predictions fixed in PREDICTIONS (written before any run), and writes the metrics JSON, a markdown
report and SHA256SUMS to DEST.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import pickle
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.iterated import house_dynamics as H  # noqa: E402
from wf.research.iterated import regimes as RG  # noqa: E402

COLLECTORS = {"same": (0.0, "informed"), "priv": (1.0, "informed"), "mixinf": (0.5, "informed"),
              "mixanti": (0.5, "anti")}


def blocks() -> dict[str, list[H.Config]]:
    out: dict[str, list[H.Config]] = {}
    A = []
    for col, planner, eps, rho, start, seed in itertools.product(COLLECTORS, ("soft", "threshold"), (0.0, 0.2),
                                                                 (0.0, 1.0), (0.0, -3.0), (0, 1)):
        lam, kind = COLLECTORS[col]
        A.append(H.Config(planner=planner, eps=eps, priv_mix=lam, priv_kind=kind, key="summary", N=1000, rho=rho,
                          start=start, rounds=10, seed=seed))
    for col, planner, eps, rho, seed in itertools.product(COLLECTORS, ("soft", "threshold"), (0.0, 0.2), (0.0, 1.0),
                                                          (0, 1)):
        lam, kind = COLLECTORS[col]
        A.append(H.Config(planner=planner, eps=eps, priv_mix=lam, priv_kind=kind, key="summary", N=1000, rho=rho,
                          start=0.0, rounds=10, seed=seed, freeze=True))
    out["A"] = A
    B = []
    for planner, rho, start, seed in itertools.product(("soft", "threshold"), (0.0, 1.0), (-3.0, -1.5, 0.0, 1.5),
                                                       (0, 1)):
        B.append(H.Config(planner=planner, eps=0.05, key="summary", N=1000, rho=rho, A=20.0, start=start, rounds=10,
                          seed=seed))
    for planner, rho, seed in itertools.product(("soft", "threshold"), (0.0, 1.0), (0, 1)):
        B.append(H.Config(planner=planner, eps=0.05, key="summary", N=1000, rho=rho, A=20.0, start=0.0, rounds=10,
                          seed=seed, freeze=True))
    out["B"] = B
    C = []
    for col, N, seed, freeze in itertools.product(("same", "mixinf", "mixanti"), (200, 5000), (0, 1, 2),
                                                  (False, True)):
        lam, kind = COLLECTORS[col]
        C.append(H.Config(planner="soft", eps=0.2, priv_mix=lam, priv_kind=kind, key="summary", N=N, rho=0.0,
                          start=0.0, rounds=10, seed=seed, freeze=freeze))
    out["C"] = C
    D = []
    for col, planner, eps, start in (("same", "threshold", 0.0, -3.0), ("same", "threshold", 0.0, -1.5),
                                     ("same", "threshold", 0.05, -3.0), ("mixanti", "soft", 0.2, 0.0),
                                     ("mixinf", "soft", 0.2, 0.0), ("priv", "soft", 0.2, 0.0)):
        lam, kind = COLLECTORS[col]
        D.append(H.Config(planner=planner, eps=eps, priv_mix=lam, priv_kind=kind, learner="population", N=1000,
                          rho=0.0, start=start, rounds=6, seed=0))
    out["D"] = D
    return out


def collector_name(cfg: dict) -> str:
    for k, (lam, kind) in COLLECTORS.items():
        if cfg["priv_mix"] == lam and (lam == 0.0 or cfg["priv_kind"] == kind):
            return k
    return f"l{cfg['priv_mix']}{cfg['priv_kind']}"


def predicted(cfg: dict, start: float) -> set:
    """Pre-specified predictions from the reduced theory (iterated_learning_dynamics.md) for the primary measure (error
    on seen cells), per configuration and start: the set of regime labels the theory allows. Written before any
    configuration was run; the reasoning is in the design note, section 6.3."""
    col = collector_name(cfg)
    if col == "priv":
        return {"preservation"}
    if col == "mixanti":
        return {"amplification"} if start == 0.0 else {"preservation", "lock-in"}
    if col == "mixinf":
        return {"oscillation"} if cfg["planner"] == "threshold" and cfg["rho"] == 0.0 else {"preservation"}
    no_error = {"accurate", "preservation"}            # same-information, exact start: only learner bias, not grown
    if cfg["A"] > 0:                                    # prior pseudo-count 20 centred on the start
        if cfg["planner"] == "threshold" and start < 0:
            return {"lock-in"}
        return no_error if start == 0.0 else {"correction"}
    if start == 0.0:
        return no_error | ({"drift"} if cfg["N"] <= 200 else set())
    if cfg["eps"] == 0.0 and cfg["planner"] == "threshold":
        return {"lock-in"}
    return {"correction"}


def predicted_family(cfg: dict) -> bool:
    """True where the theory predicts bistability across starts (prior plus threshold rule, S4/S5)."""
    return collector_name(cfg) == "same" and cfg["A"] > 0 and cfg["planner"] == "threshold"


def run(out: Path, which: list[str], limit: int) -> None:
    (out / "runs").mkdir(parents=True, exist_ok=True)
    fxp = out / "fixed_LR1.pkl"
    if fxp.exists():
        fx = pickle.loads(fxp.read_bytes())
    else:
        fx = H.Fixed("LR1")
        fxp.write_bytes(pickle.dumps(fx))
    (out / "fixed_LR1.json").write_text(json.dumps(fx.describe(), indent=1))
    from wf.research.iterated.core import run_metadata
    meta = run_metadata()
    if not meta["git_clean"]:
        print("warning: the working tree is not clean; runs record the commit but not the edits", flush=True)
    todo = [(b, c) for b, cs in blocks().items() if b in which for c in cs]
    t0 = time.time()
    n = 0
    for b, cfg in todo:
        p = out / "runs" / f"{cfg.cid()}.json"
        if p.exists():
            continue
        res = H.run_config(cfg, fx)
        res["block"] = b
        res["meta"] = meta
        H.write_json_atomic(res, p)
        n += 1
        print(f"[{time.time() - t0:7.0f} s] {b} {cfg.cid()} {res['seconds']} s  ({n} new of {len(todo)})", flush=True)
        if limit and n >= limit:
            break


MEASURES = ("error_seen", "error_all", "probe_excess_unsettled")


def _sigma(frozen: list, m: str) -> float:
    """Noise scale of a measure: root mean square over frozen-policy control runs of the standard deviation of the
    measure over rounds 1 to the end (round 0 is excluded: it is the first fit)."""
    per = [np.std([rr[m] for rr in fr["rounds"][1:]], ddof=1) for fr in frozen]
    return float(np.sqrt(np.mean(np.square(per)))) if per else 0.0


def analyse(out: Path, dest: Path) -> dict:
    runs = [json.loads(p.read_text()) for p in sorted((out / "runs").glob("*.json"))]
    fams: dict = {}
    for r in runs:
        c = dict(r["config"])
        key = json.dumps({k: v for k, v in c.items() if k not in ("start", "seed", "freeze")}, sort_keys=True)
        fams.setdefault(key, {"runs": [], "frozen": []})["frozen" if c["freeze"] else "runs"].append(r)
    report = {"families": [], "n_runs": len(runs), "params": asdict(RG.Params()),
              "note": "sigma 0 for the exact (population) learner; for sample learners from frozen-policy controls"}
    for key, f in sorted(fams.items()):
        if not f["runs"]:
            continue
        cfg = json.loads(key)
        rs = sorted(f["runs"], key=lambda r: (r["config"]["start"], r["config"]["seed"]))
        fam = {"config": cfg, "block": rs[0]["block"], "collector": collector_name(cfg), "n_runs": len(rs),
               "n_frozen": len(f["frozen"]), "predicted_bistable": predicted_family(cfg), "measures": {},
               "starts": {}}
        for m in MEASURES:
            sig = _sigma(f["frozen"], m) if cfg["learner"] == "sample" else 0.0
            if cfg["learner"] == "sample" and not f["frozen"]:
                raise RuntimeError(f"no frozen control for {key}")
            items = []
            for r in rs:
                x, s_ = H.trajectory(r, m)
                items.append({"x": x, "support": s_, "sigma": sig, "start": r["config"]["start"]})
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
            fam["measures"][m] = {"sigma": sig, "family_label": whole["label"], "family_detail": whole["detail"],
                                  "groups": whole["groups"], "by_start": per_start}
        prim = fam["measures"]["error_seen"]
        for st, d in prim["by_start"].items():
            pred = predicted(cfg, float(st))
            fam["starts"][st] = {"predicted": sorted(pred), "label": d["label"], "match": d["label"] in pred}
        fam["bistable"] = prim["family_label"] == "bistability"
        fam["bistable_match"] = fam["bistable"] == fam["predicted_bistable"]
        for tag, idx in (("first", 0), ("last", -1)):
            fam[f"regret_{tag}"] = float(np.mean([r["rounds"][idx]["regret"] for r in rs]))
            fam[f"goal_obtained_{tag}"] = float(np.mean([r["rounds"][idx]["collector"]["goal_obtained"] for r in rs]))
            fam[f"support_{tag}"] = float(np.mean([r["rounds"][idx]["support_seen"] for r in rs]))
        report["families"].append(fam)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "W9v2_cpu_metrics.json").write_text(json.dumps(report, indent=1, default=float))
    (dest / "W9v2_cpu_report.md").write_text(render(report))
    if (out / "fixed_LR1.json").exists():
        (dest / "W9v2_fixed_LR1.json").write_text((out / "fixed_LR1.json").read_text())
    lines = []
    for p in sorted(dest.glob("*")):
        if p.name != "SHA256SUMS":
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}")
    (dest / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return report


def _fmt_cfg(c: dict) -> str:
    s = f"{c['planner']}, explore {c['eps']:g}, {'kept' if c['rho'] else 'fresh'}"
    if c["A"]:
        s += f", prior {c['A']:g}"
    if c["N"] != 1000:
        s += f", N {c['N']}"
    if c["learner"] == "population":
        s += ", exact learner"
    return s


def render(rep: dict) -> str:
    out = ["# W9 v2 CPU house loop: regimes by configuration and start", "",
           "Generated by scripts/research/W9v2_house_cpu.py analyse. Primary measure: mean log-odds error of the "
           "predictor on seen cells (nats; 0 is correct). Each row is one configuration and one start (planted "
           "log-odds shift of the start predictor); its seeds are classified together by "
           "wf/research/iterated/regimes.py. 'predicted' is the set fixed before any run. Trajectory: start value, "
           "after round 0 (one update), after the last round, for seed 0. Support: fresh data on seen cells relative "
           "to the same collector on the exact predictor, last round, mean over seeds.", "",
           "| block | collector | configuration | start | predicted | observed | match | trajectory (seed 0) | "
           "support last | sigma |", "|---|---|---|---|---|---|---|---|---|---|"]
    for f in rep["families"]:
        prim = f["measures"]["error_seen"]
        for st, d in f["starts"].items():
            r0 = prim["by_start"][st]["runs"][0]
            sup = [rr["support"][-1] for rr in prim["by_start"][st]["runs"] if rr["support"][-1] is not None]
            out.append(f"| {f['block']} | {f['collector']} | {_fmt_cfg(f['config'])} | {float(st):+g} | "
                       f"{'/'.join(d['predicted'])} | {d['label']} | {'yes' if d['match'] else 'no'} | "
                       f"{r0['x'][0]:+.2f}, {r0['x'][1]:+.2f}, {r0['x'][-1]:+.2f} | "
                       f"{np.mean(sup) if sup else float('nan'):.2f} | {prim['sigma']:.3f} |")
    rows = [d for f in rep["families"] for d in f["starts"].values()]
    out += ["", f"Per-start predictions matched in {sum(d['match'] for d in rows)} of {len(rows)} rows.", "",
            "## Bistability across starts (configurations with two or more starts)", "",
            "| block | collector | configuration | predicted bistable | observed family label | groups of late values |",
            "|---|---|---|---|---|---|"]
    for f in rep["families"]:
        if len(f["starts"]) < 2:
            continue
        prim = f["measures"]["error_seen"]
        out.append(f"| {f['block']} | {f['collector']} | {_fmt_cfg(f['config'])} | "
                   f"{'yes' if f['predicted_bistable'] else 'no'} | {prim['family_label']} ({prim['family_detail']}) |"
                   f" {'; '.join(', '.join(f'{v:+.2f}' for v in g) for g in prim['groups'])} |")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyse", "list"])
    ap.add_argument("--out", default=str(ROOT / "runs_mock" / "W9v2_cpu"))
    ap.add_argument("--dest", default=str(ROOT / "notes" / "research" / "W9v2_analysis"))
    ap.add_argument("--blocks", nargs="+", default=["A", "B", "C", "D"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for b, cs in blocks().items():
            print(b, len(cs))
        return
    if a.cmd == "run":
        run(Path(a.out), a.blocks, a.limit)
    else:
        rep = analyse(Path(a.out), Path(a.dest))
        print(render(rep))


if __name__ == "__main__":
    main()
