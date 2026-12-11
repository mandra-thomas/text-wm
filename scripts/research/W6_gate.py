"""W6 smoke and competence gate (notes/research/W6_design.md, section 8). CPU.

    python scripts/research/W6_gate.py --root ROOT --probes PROBES.jsonl --out GATE.json [--workers 24]

1. Smoke (pipeline only), seed 990 (never a grid seed): a short goal-free pretraining run, then a short training run
   of every arm from it and one from scratch, symbolic reference. Passes if each completes with one finite score row
   per probe x task line.
2. Per configuration in KEYS (rendering|configuration), three learning rates, each chosen probe-blind by the lowest
   validation loss per supervised token, seed 900:
     lr_pre  goal-free pretraining (history-focused tester, LR1)
     lr_ft   training the S arm (LR9) from the chosen pretraining run
     lr_scr  training the S arm (LR9) from random weights
3. Competence, on a fresh seed (901) not used for any choice: the pretraining run at lr_pre must meet B's four gate
   criteria (B_postprocess.competence) on the LR1 int probes: KL to the exact interventional probability at most half
   that of the best history-blind constant; settled-against-unsettled AUC >= 0.90 and high-against-low AUC >= 0.90
   (aligned task line); median two-candidate mass >= 0.90. Reported beside it, not gating: the goal-free model's own
   goal effect on settled and unsettled LR1 probes (expected near zero), and the competence of the seed-901 model after
   training on S (LR9 int probes).

gate.json: "pass" is true iff the smoke passes, every rate of PRIMARY_KEY was chosen among all three, and PRIMARY_KEY
passes competence. Each configuration carries its own "pass" and rates; wf.research.w6.batch skips configurations that
did not pass. Nothing here reads a contrast between arms: the only arm trained besides the goal-free tester is S.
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
from wf.research.w6 import batch as BT  # noqa: E402
from wf.research.w6 import run as R  # noqa: E402

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("B_postprocess", _HERE / "B_postprocess.py")
BP = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(BP)

PRIMARY_KEY = "sym|ref"
KEYS = ("sym|ref", "fac|ref", "sym|s")
LRS = (3e-4, 1e-3, 3e-3)
HP_SEED, FRESH_SEED, SMOKE_SEED = 900, 901, 990
SMOKE_STEPS, SMOKE_N = 200, 2000
SMOKE_ARMS = ("P", "PR", "S", "rand", "P5")


def _run(argv):
    os.environ["W6_THREADS"] = "1"
    try:
        R.run(argv)
        return None
    except BaseException as e:  # noqa: BLE001
        return repr(e)


class Gate:
    def __init__(self, root, probes, workers):
        self.root, self.probes, self.workers = Path(root), probes, workers
        self.sha = R.file_sha(probes)
        self.errors: dict[str, str] = {}
        self.head = subprocess.run(["git", "-C", str(_HERE), "rev-parse", "HEAD"], capture_output=True,
                                   text=True).stdout.strip()

    def args(self, out, gen, arm, seed, key, steps, lr, n, init=None, save=False):
        rend, cfg = key.split("|")
        a = ["--out", str(out), "--gen", gen, "--arm", arm, "--seed", str(seed), "--probes", self.probes,
             "--probes-sha", self.sha, "--rendering", rend, "--config", cfg, "--steps", str(steps), "--lr", repr(lr),
             "--n-train", str(n)]
        if init:
            a += ["--init-from", str(init)]
        return a + (["--save-model"] if save else [])

    def pool(self, jobs: dict[str, list]) -> None:
        """Run every job not already done; errors are recorded, never raised."""
        todo = {}
        for k, v in jobs.items():
            d = Path(v[1])
            if (d / "DONE").exists():
                if json.load(open(d / "config.json")).get("git_commit") == self.head:
                    continue
                self.errors[k] = f"{d} was made by another commit"
                continue
            todo[k] = v
        with ProcessPoolExecutor(max_workers=self.workers) as ex:
            futs = {k: ex.submit(_run, v) for k, v in todo.items()}
            for k, f in futs.items():
                try:
                    e = f.result()
                except Exception as err:  # noqa: BLE001  (a worker was killed)
                    e = repr(err)
                if e:
                    self.errors[k] = e
                    print("FAILED", k, e, flush=True)

    def val(self, d: Path):
        """Validation loss of a finished run of this commit; anything else counts as missing."""
        try:
            if not (d / "DONE").exists() or json.load(open(d / "config.json")).get("git_commit") != self.head:
                return None
            v = json.load(open(d / "val.json"))["val_loss_per_token"]
            return v if v is not None and math.isfinite(v) else None
        except (OSError, json.JSONDecodeError):
            return None

    def pick(self, dirs: dict[float, Path]):
        vals = {lr: self.val(d) for lr, d in dirs.items()}
        if any(v is None for v in vals.values()):
            return None, vals
        return min(vals, key=lambda lr: (vals[lr], lr)), vals


def smoke_check(d: Path, n_expected: int) -> dict:
    if not (d / "DONE").exists():
        return {"ok": False, "why": "no DONE"}
    rows = R.read_gz(d / "scores_final.jsonl.gz")
    finite = all(math.isfinite(r["L_full"]) and math.isfinite(r["mass_full"]) for r in rows)
    ok = len({(r["probe_id"], r["role"]) for r in rows}) == n_expected and finite
    return {"ok": bool(ok), "rows": len(rows), "expected": n_expected, "finite": finite}


def goal_free_readout(d: Path, probes_gen: dict) -> dict:
    """The goal-free pretrained model's own goal effect on int probes (a control, not a gate)."""
    by = BP.variant_rows(R.read_gz(d / "scores_final.jsonl.gz"), "none", "explore")
    E, Ep, G0, Gp0 = [], [], [], []
    for pid, roles in by.items():
        p = probes_gen.get(pid)
        if p is None or p["set"] != "int" or len(roles) < 3:
            continue
        la, lo = roles["aligned"]["L_full"], roles["other"]["L_full"]
        pa, po = BP.A.sig(la), BP.A.sig(lo)
        if p["determined"]:
            if BP.settled_class(p) == "p0":
                G0.append(la - lo); Gp0.append(pa - po)
        else:
            ra, ro = p["cues"]["aligned"]["ref"]["int"], p["cues"]["other"]["ref"]["int"]
            if 0 < ra < 1 and 0 < ro < 1:
                E.append((la - lo) - (BP.A.logit(ra) - BP.A.logit(ro)))
                Ep.append((pa - po) - (ra - ro))
    m = lambda v: sum(v) / len(v) if v else None  # noqa: E731
    return {"excess_nats": m(E), "excess_prob": m(Ep), "settled_nats": m(G0), "settled_prob": m(Gp0)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--keys", default=",".join(KEYS))
    a = ap.parse_args(argv)
    t0 = time.time()
    g = Gate(a.root, a.probes, a.workers)
    keys = a.keys.split(",")
    sp, sf, N = BT.STEPS["pre"], BT.STEPS["ft"], BT.N_PRE

    # phase 1: smoke pretraining and the pretraining rate
    sm = g.root / "smoke"
    jobs = {"smoke/pre": g.args(sm / "pre", "LR1", "hist", SMOKE_SEED, "sym|ref", SMOKE_STEPS, 1e-3, SMOKE_N, save=True)}
    pre = {(k, lr): g.root / "lr_pre" / k.replace("|", "_") / f"lr{lr:g}" for k in keys for lr in LRS}
    for (k, lr), d in pre.items():
        jobs[f"lr_pre/{k}/{lr:g}"] = g.args(d, "LR1", "hist", HP_SEED, k, sp, lr, N, save=True)
    g.pool(jobs)
    lr_pre, pre_vals = {}, {}
    for k in keys:
        lr_pre[k], pre_vals[k] = g.pick({lr: pre[(k, lr)] for lr in LRS})

    # phase 2: smoke training runs, training rates (from the chosen pretraining run and from scratch), fresh-seed pretraining
    jobs = {}
    for arm in SMOKE_ARMS:
        jobs[f"smoke/{arm}"] = g.args(sm / arm, "LR1", arm, SMOKE_SEED, "sym|ref", SMOKE_STEPS, 1e-3, SMOKE_N,
                                      init=sm / "pre" / "model_final.pt")
    jobs["smoke/scr"] = g.args(sm / "scr", "LR1", "P", SMOKE_SEED, "sym|ref", SMOKE_STEPS, 1e-3, SMOKE_N)
    ft = {(k, lr): g.root / "lr_ft" / k.replace("|", "_") / f"lr{lr:g}" for k in keys for lr in LRS}
    sc = {(k, lr): g.root / "lr_scr" / k.replace("|", "_") / f"lr{lr:g}" for k in keys for lr in LRS}
    fresh = {k: g.root / "fresh" / k.replace("|", "_") for k in keys}
    for k in keys:
        if lr_pre[k] is None:
            continue
        src = pre[(k, lr_pre[k])] / "model_final.pt"
        for lr in LRS:
            jobs[f"lr_ft/{k}/{lr:g}"] = g.args(ft[(k, lr)], "LR9", "S", HP_SEED, k, sf, lr, 20000, init=src)
            jobs[f"lr_scr/{k}/{lr:g}"] = g.args(sc[(k, lr)], "LR9", "S", HP_SEED, k, sf, lr, 20000)
        jobs[f"fresh/{k}"] = g.args(fresh[k], "LR1", "hist", FRESH_SEED, k, sp, lr_pre[k], N, save=True)
    g.pool(jobs)
    lr_ft = {k: g.pick({lr: ft[(k, lr)] for lr in LRS}) for k in keys}
    lr_scr = {k: g.pick({lr: sc[(k, lr)] for lr in LRS}) for k in keys}

    # phase 3: the fresh pretrained model trained on S (descriptive)
    jobs = {}
    for k in keys:
        if lr_pre[k] is not None and lr_ft[k][0] is not None and (fresh[k] / "DONE").exists():
            jobs[f"fresh_S/{k}"] = g.args(g.root / "fresh_S" / k.replace("|", "_"), "LR9", "S", FRESH_SEED, k, sf,
                                          lr_ft[k][0], 20000, init=fresh[k] / "model_final.pt")
    g.pool(jobs)

    n_exp = 3 * len(R.load_probes(a.probes, "LR1"))
    smoke = {nm: smoke_check(sm / nm, n_exp) for nm in ("pre",) + SMOKE_ARMS + ("scr",)}
    p1 = {p["probe_id"]: p for p in R.load_probes(a.probes, "LR1", ("int",))}
    p9 = {p["probe_id"]: p for p in R.load_probes(a.probes, "LR9", ("int",))}
    configs = {}
    for k in keys:
        c = {"lr_pre": lr_pre[k], "lr_ft": lr_ft[k][0], "lr_scr": lr_scr[k][0],
             "val_losses": {"pre": pre_vals[k], "ft": lr_ft[k][1], "scr": lr_scr[k][1]}, "pass": False}
        if (fresh[k] / "DONE").exists():
            by = BP.variant_rows(R.read_gz(fresh[k] / "scores_final.jsonl.gz"), "none", "explore")
            c["competence"] = BP.competence(by, p1)
            c["goal_free_readout"] = goal_free_readout(fresh[k], p1)
            c["pass"] = bool(c["competence"]["pass"]) and None not in (lr_pre[k], lr_ft[k][0], lr_scr[k][0])
            c["pretrain_sec"] = json.load(open(fresh[k] / "val.json"))["train_sec"]
        fs = g.root / "fresh_S" / k.replace("|", "_")
        if (fs / "DONE").exists():
            by = BP.variant_rows(R.read_gz(fs / "scores_final.jsonl.gz"), "none", "explore")
            c["competence_after_S"] = BP.competence(by, p9)
            c["train_sec"] = json.load(open(fs / "val.json"))["train_sec"]
        configs[k] = c
    smoke_pass = all(v["ok"] for v in smoke.values())
    primary = configs.get(PRIMARY_KEY, {})
    out = {"pass": bool(smoke_pass and primary.get("pass")), "primary_key": PRIMARY_KEY, "smoke_pass": smoke_pass,
           "smoke": smoke, "configs": configs, "run_errors": g.errors, "probes_sha": g.sha, "steps": dict(BT.STEPS),
           "n_pre": N, "seeds": {"hp": HP_SEED, "fresh": FRESH_SEED, "smoke": SMOKE_SEED}, "lrs": list(LRS),
           "git_commit": g.head,
           "wall_sec": round(time.time() - t0), "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(a.out).with_suffix(".tmp")                     # written whole or not at all
    json.dump(out, open(tmp, "w"), indent=1)
    tmp.rename(a.out)
    print(json.dumps({"pass": out["pass"], "smoke_pass": smoke_pass, "errors": list(g.errors),
                      "configs": {k: {x: v.get(x) for x in ("pass", "lr_pre", "lr_ft", "lr_scr")}
                                  for k, v in configs.items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
