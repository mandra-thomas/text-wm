"""W6 smoke and competence gate (notes/research/W6_design.md, section 7.1). CPU.

    python scripts/research/W6_gate.py --root ROOT --probes PROBES.jsonl --out GATE.json [--workers 15]

1. Smoke (pipeline only). One short run (200 steps) of every arm (rand, S, P, P5, PR) at LR1, seed 0, symbolic
   reference configuration, plus one word-rendering run (S). Passes if every run completes and its final scores have
   one finite row per probe x task line for the int, onpol_P and onpol_S sets. No score is read beyond that check.
2. Learning rate, probe-blind, per configuration (rendering|config in KEYS): the S arm at LR9, seed 900, 20,000
   training trajectories, full step budget, at each rate in LRS; the rate with the lowest validation loss per
   supervised token is chosen.
3. Competence of the chosen run of each configuration: B's four gate criteria (B_postprocess.competence, the same
   function B used) on the LR9 int probes: KL to the exact interventional probability at most half that of the best
   history-blind baseline; settled-against-unsettled AUC >= 0.90 and high-against-low AUC >= 0.90 (aligned task line);
   median two-candidate mass >= 0.90.

gate.json: "pass" is true iff the smoke passes and the symbolic reference configuration ("sym|ref") passes
competence. Each configuration carries its own "pass" and "lr"; the batch runner skips lines whose configuration
did not pass. Nothing here reads a contrast between arms.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.w6 import run as R  # noqa: E402
from wf.research.w6.batch import STEPS  # noqa: E402

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("B_postprocess", _HERE / "B_postprocess.py")
BP = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(BP)

KEYS = ("sym|ref", "sym|xs", "sym|s", "sym|l", "word|ref")
LRS = (3e-4, 1e-3, 3e-3)
HP_SEED = 900
SMOKE_STEPS = 200
SMOKE_ARMS = ("rand", "S", "P", "P5", "PR")


def _run(argv):
    os.environ["W6_THREADS"] = "1"
    try:
        R.run(argv)
        return None
    except BaseException as e:  # noqa: BLE001
        return repr(e)


def smoke_check(d: Path, n_expected: int) -> dict:
    if not (d / "DONE").exists():
        return {"ok": False, "why": "no DONE"}
    rows = R.read_gz(d / "scores_final.jsonl.gz")
    keys = {(r["probe_id"], r["role"]) for r in rows}
    finite = all(math.isfinite(r["L_full"]) and math.isfinite(r["mass_full"]) for r in rows)
    ok = len(rows) == n_expected and len(keys) == n_expected and finite
    return {"ok": bool(ok), "rows": len(rows), "expected": n_expected, "finite": finite}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--keys", default=",".join(KEYS))
    a = ap.parse_args(argv)
    root = Path(a.root)
    sha = R.file_sha(a.probes)
    keys = a.keys.split(",")
    jobs = {}
    for arm in SMOKE_ARMS:
        d = root / "smoke" / "sym" / arm
        jobs[("smoke", "sym", arm)] = ["--out", str(d), "--gen", "LR1", "--arm", arm, "--seed", "0", "--probes", a.probes,
                                       "--probes-sha", sha, "--steps", str(SMOKE_STEPS)]
    d = root / "smoke" / "word" / "S"
    jobs[("smoke", "word", "S")] = ["--out", str(d), "--gen", "LR1", "--arm", "S", "--seed", "0", "--probes", a.probes,
                                    "--probes-sha", sha, "--steps", str(SMOKE_STEPS), "--rendering", "word"]
    for key in keys:
        rend, cfg = key.split("|")
        for lr in LRS:
            d = root / "hp" / rend / cfg / f"lr{lr:g}"
            jobs[("hp", key, lr)] = ["--out", str(d), "--gen", "LR9", "--arm", "S", "--seed", str(HP_SEED),
                                     "--probes", a.probes, "--probes-sha", sha, "--rendering", rend, "--config", cfg,
                                     "--steps", str(a.steps), "--lr", repr(lr)]
    t0 = time.time()
    # longest jobs first (word rendering and the large configuration), so the pool finishes together
    order = sorted(jobs, key=lambda k: (k[0] != "hp", "word" not in str(k[1]), "|l" not in str(k[1])))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {k: ex.submit(_run, jobs[k]) for k in order}
        errs = {str(k): f.result() for k, f in futs.items()}
    for k, e in errs.items():
        if e:
            print("FAILED", k, e, flush=True)

    probes1 = R.load_probes(a.probes, "LR1")
    n_exp = 3 * len(probes1)
    smoke = {f"{k[1]}/{k[2]}": smoke_check(Path(jobs[k][1]), n_exp) for k in jobs if k[0] == "smoke"}
    smoke_pass = all(v["ok"] for v in smoke.values())

    int9 = {p["probe_id"]: p for p in R.load_probes(a.probes, "LR9", ("int",))}
    configs = {}
    for key in keys:
        vals = {}
        for lr in LRS:
            d = Path(jobs[("hp", key, lr)][1])
            if (d / "DONE").exists():
                vals[lr] = json.load(open(d / "val.json"))["val_loss_per_token"]
        if not vals:
            configs[key] = {"pass": False, "why": "no learning-rate run completed"}
            continue
        lr = min(vals, key=lambda x: (vals[x], x))
        d = Path(jobs[("hp", key, lr)][1])
        by = BP.variant_rows(R.read_gz(d / "scores_final.jsonl.gz"), "none", "explore")
        comp = BP.competence(by, int9)
        configs[key] = {"lr": lr, "val_loss_by_lr": {repr(k): v for k, v in vals.items()}, "competence": comp,
                        "pass": bool(comp["pass"]), "n_params": json.load(open(d / "train_meta.json"))["n_params"],
                        "train_sec": json.load(open(d / "val.json"))["train_sec"]}
    ref_pass = configs.get("sym|ref", {}).get("pass") is True
    out = {"pass": bool(smoke_pass and ref_pass), "smoke_pass": smoke_pass, "smoke": smoke, "configs": configs,
           "probes_sha": sha, "steps": a.steps, "hp_seed": HP_SEED, "lrs": list(LRS),
           "git_commit": subprocess.run(["git", "-C", str(_HERE), "rev-parse", "HEAD"], capture_output=True,
                                        text=True).stdout.strip(),
           "wall_sec": round(time.time() - t0), "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({"pass": out["pass"], "smoke_pass": smoke_pass,
                      "configs": {k: {"pass": v.get("pass"), "lr": v.get("lr")} for k, v in configs.items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
