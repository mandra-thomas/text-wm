"""IL3 language-model pilot (IL3_lora_design.md): plans, the round-0 calibration choice, the analysis.

    python scripts/research/IL3_lora.py plan calibration DEST
    python scripts/research/IL3_lora.py choose OUTDIR DEST_DIR
    python scripts/research/IL3_lora.py plan main DEST share=0.25 epochs=2 [first_seed=0 n_seeds=3]
    python scripts/research/IL3_lora.py analyse OUTDIR DEST_DIR [POPULATION_JSON]
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

G_KL, G_AUC = 0.25, 0.90                          # fixed before the calibration
SETTINGS = [dict(share=0.25, epochs=2), dict(share=0.25, epochs=4), dict(share=0.5, epochs=4)]       # tried in this order
CAL_SEEDS = (910, 911)
ROUNDS, LATE = 6, (2, 3, 4, 5)
FB, FP = "feedback", "frozen_policy"
MEASURES = ["excess", "excess_logged", "excess_learner", "excess_prob", "settled_named", "settled_named_retry", "kl_int",
            "kl_obs", "on_kl_obs", "dep_regret", "dep_premature", "dep_retries", "dep_looks_before", "col_settled_retries",
            "col_blind_takes", "col_obtained"]


def gate(r: dict) -> dict:
    v = {"on_ratio": r["on_kl_obs"] / r["on_kl_blind"], "on_auc": r["on_auc"], "probe_ratio": r["kl_obs"] / r["kl_blind"],
         "auc_named": r["auc_named"], "auc_explore": r["auc_explore"]}
    v["pass"] = bool(v["on_ratio"] <= G_KL and v["probe_ratio"] <= G_KL
                     and min(v["on_auc"], v["auc_named"], v["auc_explore"]) >= G_AUC)
    return v


def plan_calibration() -> list:
    return [dict(collector="same", loop=FP, seed=s, rounds=1, **st) for st in SETTINGS for s in CAL_SEEDS]


def plan_main(setting: dict, first_seed: int = 0, n_seeds: int = 3) -> list:
    """Seed by seed: the same-information gate run, then feedback, then frozen policy (round 0 shared)."""
    out = []
    for s in range(first_seed, first_seed + n_seeds):
        out.append(dict(collector="same", loop=FP, seed=s, rounds=1, **setting))
        out += [dict(collector="informed", loop=lp, seed=s, rounds=ROUNDS, **setting) for lp in (FB, FP)]
    return out


def load(root: Path) -> list:
    out = []
    for d in sorted((root / "runs").iterdir()):
        rr = [json.load(gzip.open(d / f"round_{k}.json.gz")) for k in range(20) if (d / f"round_{k}.json.gz").exists()]
        out.append({"config": json.loads((d / "config.json").read_text()), "rounds": rr, "done": (d / "DONE").exists()})
    return out


def write(dest: Path, name: str, obj, md: str) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))
    (dest / f"{name}.md").write_text(md)
    files = sorted(p.name for p in dest.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    (dest / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((dest / f).read_bytes()).hexdigest()}  {f}\n" for f in files))


def choose(root: Path, dest: Path) -> None:
    rows = [{"setting": {k: r["config"][k] for k in ("share", "epochs")}, "seed": r["config"]["seed"],
             **gate(r["rounds"][0]), "sec": r["rounds"][0]["sec"]} for r in load(root) if r["rounds"]]
    pick = None
    for st in SETTINGS:
        g = [r for r in rows if r["setting"] == st]
        if pick is None and len(g) == len(CAL_SEEDS) and all(r["pass"] for r in g):
            pick = st
    md = "# IL3 language-model pilot: round-0 competence calibration\n\n" + "\n".join(
        f"- {r['setting']} seed {r['seed']}: own-data ratio {r['on_ratio']:.3f}, area {r['on_auc']:.3f}; probe ratio "
        f"{r['probe_ratio']:.3f}, areas {r['auc_named']:.3f} / {r['auc_explore']:.3f}; {'pass' if r['pass'] else 'FAIL'}; {r['sec']}"
        for r in rows) + f"\n\nChosen: {pick}\n"
    write(dest, "lora_calibration", {"rows": rows, "chosen": pick}, md)
    print(md)


def analyse(root: Path, dest: Path, pop: dict | None) -> dict:
    from scipy import stats
    runs = {(r["config"]["collector"], r["config"]["loop"], r["config"]["seed"]): r["rounds"] for r in load(root) if r["done"]}
    gates = {s: gate(rr[0]) for (c, _, s), rr in runs.items() if c == "same"}
    seeds = sorted(s for (c, lp, s) in runs if c == "informed" and lp == FB and ("informed", FP, s) in runs)
    out = {"pilot": True, "gates": gates, "seeds": seeds, "gate_pass": bool(gates) and all(gates[s]["pass"] for s in seeds
                                                                                             if s in gates), "m": {}}
    L = ["# IL3 language-model PILOT: mixed informed collector with rehearsal, OLMo-2 1B with LoRA", "",
         f"{len(seeds)} seeds; a pilot, so no test is read. Late = mean of rounds 2 to 5. Intervals: 95% t over seeds.", "",
         "| seed | own-data ratio | own-data area | probe ratio | probe areas, named / explore | gate |", "|---" * 6 + "|"]
    for s, g in sorted(gates.items()):
        L.append(f"| {s} | {g['on_ratio']:.3f} | {g['on_auc']:.3f} | {g['probe_ratio']:.3f} | {g['auc_named']:.3f} / "
                 f"{g['auc_explore']:.3f} | {'pass' if g['pass'] else 'FAIL'} |")
    L += ["", "| quantity | feedback by round | frozen policy by round | late difference | interval | per seed | unlimited learner |",
          "|---" * 7 + "|"]
    for m in MEASURES:
        a = np.array([[r[m] for r in runs[("informed", FB, s)]] for s in seeds], float)
        b = np.array([[r[m] for r in runs[("informed", FP, s)]] for s in seeds], float)
        d = (a - b)[:, list(LATE)].mean(1)
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        e = {"feedback": a.mean(0).tolist(), "frozen_policy": b.mean(0).tolist(), "per_seed": d.tolist(),
             "mean": float(d.mean()), "lo": float(d.mean() - h), "hi": float(d.mean() + h)}
        if pop:
            x = [pop[f"hub__informed__{lp}"]["rounds"] for lp in (FB, FP)]
            e["unlimited"] = float(np.mean([x[0][k][m] - x[1][k][m] for k in LATE]))
        out["m"][m] = e
        f = lambda v: ", ".join(f"{t:+.2f}" for t in v)                                                   # noqa: E731
        L.append(f"| {m} | {f(e['feedback'])} | {f(e['frozen_policy'])} | {e['mean']:+.3f} | {e['lo']:+.3f} to {e['hi']:+.3f} | "
                 f"{f(d)} | {e.get('unlimited', float('nan')):+.3f} |")
    write(dest, "lora_metrics", out, "\n".join(L) + "\n")
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "plan":
        if a[1] == "calibration":
            rows = plan_calibration()
        else:
            kv = {k: (int(v) if v.isdigit() else float(v)) for k, v in (x.split("=") for x in a[3:])}
            rows = plan_main({k: kv.pop(k) for k in ("share", "epochs")}, **kv)
        Path(a[2]).write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(len(rows), "runs")
    elif a[0] == "choose":
        choose(Path(a[1]), Path(a[2]))
    else:
        analyse(Path(a[1]), Path(a[2]), json.load(open(a[3])) if len(a) > 3 else None)
