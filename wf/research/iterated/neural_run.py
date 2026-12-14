"""W9 v2: run the neural feedback loop from a plan file, resumable per round (notes/research/W9v2_design.md, s. 7-8).

    python -m wf.research.iterated.neural_run --root ROOT --plan PLAN.jsonl --backend tiny|lora [--base SNAPSHOT]
        [--device cuda] [--stop-at UNIX] [--commit SHA] [--smoke] [--max-rounds-this-call K] [--only NAME]

PLAN lines (JSON): {"name": str, "cfg": {house_dynamics.Config fields}, "backend_args": {...}}. Every line of one plan
uses the same backend. The run of a line lives in ROOT/runs/NAME/:
    manifest.json                the plan line, backend description, fixed-set hashes; a rerun with another plan line
                                 for the same NAME refuses to continue
    round_KK/                    written as round_KK.tmp/ and renamed when complete (atomic):
        episodes.pkl.gz          the round's collected episodes (needed again when data are retained)
        model.pt | adapter/      the round's world model
        metrics.json             per-round metrics (house_dynamics names) and timing
        DONE                     last file written
    INCOMPETENT.json             the run stopped: W9's competence gate (spec section 4.3) failed in round 0 or in a
                                 frozen control; a later failure is recorded per round and the run continues
    NOT_RUN.json                 the job's stop time came before the next round could finish
A rerun skips every complete round, reloads the last model and continues. A partial round_KK.tmp is discarded.

--smoke (contrast-blind timing smoke): the same code path, but metrics.json keeps only timing, sizes and pass/fail
checks (no error, excess or regret value is written or printed), and ROOT/gates/smoke_<backend>.json records the
checks: finite losses and probabilities, batched against single scoring, and resume (a round reloaded, not redone).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import platform
import shutil
import sys
import time
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

from wf.research.iterated import house_dynamics as H
from wf.research.iterated import neural as NN
from wf.research.iterated.collectors import RealCollector
from wf.research.iterated.planners import PlannerPolicy, PlantedPredictor

CFG_FIELDS = {f.name for f in fields(H.Config)}
SMOKE_KEEP = ("round", "collect_sec", "train_sec", "eval_sec", "round_sec", "n_scored_collect", "n_scored_eval",
              "score_sec", "steps", "n_train_episodes", "finite", "competence_pass_computed")


def write_json(obj, path: Path) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, path)


def read_plan(path: str) -> list[dict]:
    out = []
    for line in open(path):
        if line.strip() and not line.lstrip().startswith("#"):
            d = json.loads(line)
            bad = set(d["cfg"]) - CFG_FIELDS
            if bad:
                raise ValueError(f"unknown config fields {bad} in {d['name']}")
            out.append(d)
    names = [d["name"] for d in out]
    if len(set(names)) != len(names):
        raise ValueError("duplicate run names in the plan")
    return out


def fixed_sets(root: Path, gen: str) -> H.Fixed:
    """Built once per generator and cached (pickle) under ROOT, so every run and job uses identical sets."""
    p = root / f"fixed_{gen}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    fx = H.Fixed(gen)
    tmp = Path(f"{p}.{os.getpid()}.tmp")
    tmp.write_bytes(pickle.dumps(fx))
    os.replace(tmp, p)
    return fx


def reference_episodes(gen: str, n: int = 500) -> list:
    """Fixed held-out episodes of the reference collector (soft planner on the exact predictor, exploration 0.2): the
    per-round held-out loss is measured on them."""
    pol = PlannerPolicy(PlantedPredictor(gen, 0.0), "soft", eps=0.2)
    return RealCollector(gen, n).collect(pol, np.random.default_rng([20261214, 77]))


def make_backend(kind: str, a, backend_args: dict):
    if kind == "tiny":
        return NN.TinyBackend(device=a.device, **backend_args)
    if kind == "lora":
        if not a.base:
            raise SystemExit("--base is required for the lora backend")
        return NN.LoraBackend(a.base, device=a.device, **backend_args)
    raise ValueError(kind)


def save_model(backend, model, d: Path) -> None:
    if backend.kind == "tiny":
        backend.save(model, d / "model.pt")
    else:
        backend.save(model, d / "adapter")


def load_model(backend, d: Path, seed: int, name: str):
    if backend.kind == "tiny":
        return backend.load(d / "model.pt", seed)
    return backend.load(d / "adapter", seed, name=name)


def run_line(line: dict, backend, root: Path, a, state: dict) -> str:
    """Returns 'done', 'incompetent', 'stopped' or 'error'."""
    cfg = H.Config(**{**line["cfg"], "learner": "neural"})
    rdir = root / "runs" / line["name"]
    rdir.mkdir(parents=True, exist_ok=True)
    fx = fixed_sets(root, cfg.gen)
    man = {"plan_line": line, "backend": backend.describe(), "fixed": fx.describe(), "smoke": bool(a.smoke)}
    mp = rdir / "manifest.json"
    if mp.exists():
        old = json.loads(mp.read_text())
        if {k: old.get(k) for k in man} != man:
            raise RuntimeError(f"{rdir}: the manifest differs from this plan line; refusing to mix runs")
    else:
        write_json({**man, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": a.commit}, mp)
    if (rdir / "INCOMPETENT.json").exists():
        return "incompetent"
    ref_eps = state.setdefault(("ref", cfg.gen), reference_episodes(cfg.gen))
    start = PlantedPredictor(cfg.gen, cfg.start)
    prev = start
    data: list = []
    rounds_this_call = 0
    for k in range(cfg.rounds):
        d = rdir / f"round_{k:02d}"
        if (d / "DONE").exists():
            if cfg.rho > 0:
                data.append(pickle.loads(gzip.decompress((d / "episodes.pkl.gz").read_bytes())))
            print(f"{line['name']} round {k}: done earlier, reloaded", flush=True)
            state["reloaded"] = state.get("reloaded", 0) + 1
            prev = None                                   # the model is loaded only if a later round needs it
            continue
        if a.max_rounds_this_call and rounds_this_call >= a.max_rounds_this_call:
            return "stopped"
        est = max(state.get("round_sec_max", 0.0), a.min_round_est) * 1.25
        if a.stop_at and time.time() + est > a.stop_at:
            write_json({"reason": "stop time", "round": k, "estimate_sec": est, "commit": a.commit},
                       rdir / "NOT_RUN.json")
            print(f"{line['name']} round {k}: not started (stop time)", flush=True)
            return "stopped"
        if prev is None:                                  # resume: the previous round's model
            m = load_model(backend, rdir / f"round_{k - 1:02d}", cfg.seed * 1000 + k - 1, f"{line['name']}_r{k - 1}")
            prev = NN.NeuralPredictor(backend.scorer(m))
        tmp = rdir / f"round_{k:02d}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        t0 = time.time()
        pol = PlannerPolicy(start if cfg.freeze else prev, cfg.planner, cfg.eps, cfg.priv_mix, cfg.priv_kind,
                            temperature=cfg.temperature, tau=cfg.tau)
        n0 = getattr(prev, "n_scored", 0)
        eps = NN.collect_lockstep(cfg.gen, pol, prev if isinstance(prev, NN.NeuralPredictor) else _NoFetch(prev),
                                  cfg.N, cfg.seed, k)
        t_collect = time.time() - t0
        n_collect = getattr(prev, "n_scored", 0) - n0
        train_set = eps if cfg.rho == 0 else [e for r in data for e in r] + eps
        if cfg.rho not in (0.0, 1.0):
            raise ValueError("the neural loop supports retention 0 (fresh) or 1 (all data kept)")
        model, tinfo = backend.train(train_set, cfg.seed * 1000 + k,
                                     **({"name": f"{line['name']}_r{k}"} if backend.kind == "lora" else {}))
        pred = NN.NeuralPredictor(backend.scorer(model))
        met = NN.evaluate(pred, eps, fx, cfg)
        met["loss_reference"] = backend.loss(model, ref_eps)
        rec = {"round": k, **met, "collect_sec": round(t_collect, 2), "n_scored_collect": n_collect,
               "train_sec": tinfo["train_sec"], "steps": tinfo["steps"], "final_loss": tinfo["final_loss"],
               "loss_curve": tinfo["loss_curve"], "n_train_episodes": len(train_set),
               "n_scored_eval": pred.n_scored, "score_sec": round(pred.score_sec, 2),
               "finite": bool(np.isfinite([met["error_seen"], met["error_all"], met["loss_reference"]]).all()),
               "competence_pass_computed": "competence_pass" in met,
               "commit": a.commit, "slurm_job": os.environ.get("SLURM_JOB_ID")}
        rec["round_sec"] = round(time.time() - t0, 2)
        with open(tmp / "episodes.pkl.gz", "wb") as f:
            f.write(gzip.compress(pickle.dumps(eps, protocol=4)))
        save_model(backend, model, tmp)
        write_json({k_: rec[k_] for k_ in SMOKE_KEEP} if a.smoke else rec, tmp / "metrics.json")
        (tmp / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
        os.replace(tmp, d)
        state["round_sec_max"] = max(state.get("round_sec_max", 0.0), rec["round_sec"])
        state.setdefault("timing", []).append({k_: rec[k_] for k_ in SMOKE_KEEP} | {"name": line["name"],
                                                                                   "N": cfg.N})
        rounds_this_call += 1
        if a.smoke:
            print(f"{line['name']} round {k}: {rec['round_sec']} s (collect {rec['collect_sec']}, train "
                  f"{rec['train_sec']}, eval {rec['eval_sec']})", flush=True)
        else:
            print(f"{line['name']} round {k}: {rec['round_sec']} s, competence {met['competence_pass']}", flush=True)
        # W9's competence gate stops a run only for its first fit (round 0) or a frozen control; a later failure is an
        # outcome of the loop (review finding 10): recorded per round, the run goes on
        if not a.smoke and not met["competence_pass"] and a.stop_on_incompetent and (k == 0 or cfg.freeze):
            write_json({"round": k, "probe_kl_interventional": met["probe_kl_interventional"],
                        "probe_kl_history_blind": met["probe_kl_history_blind"],
                        "probe_auc_unsettled_vs_settled": met["probe_auc_unsettled_vs_settled"], "commit": a.commit},
                       rdir / "INCOMPETENT.json")
            return "incompetent"
        if cfg.rho > 0:
            data.append(eps)
        prev = pred
    return "done"


class _NoFetch:
    """A CPU predictor seen through the NeuralPredictor interface (prefetch does nothing)."""

    def __init__(self, base):
        self.base, self.n_scored = base, 0

    def prefetch(self, keys):
        return None

    def p_success(self, task, history, query):
        return self.base.p_success(task, history, query)


def scoring_check(backend, root: Path, gen: str) -> dict:
    """Batched against one-at-a-time scoring of 24 fixed keys with an untrained (tiny) or base-plus-fresh-adapter
    (lora) model: the batch composition must not change a score by more than the tolerance."""
    fx = fixed_sets(root, gen)
    keys = [(c["task"], c["hist"], c["query"]) for c in fx.panel[:24]]
    if backend.kind == "tiny":
        model, tol = backend.new_model(0), 1e-4
    else:
        model, tol = backend._adapter("check", 0), 0.05
    fn = backend.scorer(model)
    batch = fn(keys)
    single = [fn([k])[0] for k in keys]
    dev = float(np.max(np.abs(np.array(batch) - np.array(single))))
    return {"max_abs_diff_nats": dev, "tolerance": tol, "pass": bool(dev <= tol and np.all(np.isfinite(batch)))}


def finalize_smoke(root: Path, backend: str) -> dict:
    """The smoke gate from the two smoke calls: call 1 runs one round of every smoke line and stops; call 2 must
    reload those rounds (resume) and finish every line. Pass needs: scoring check, finite values and no errors in both
    calls, at least one reloaded round in call 2, every line 'done' after call 2."""
    g = root / "gates"
    c1 = json.loads((g / f"smoke_{backend}_call1.json").read_text())
    c2 = json.loads((g / f"smoke_{backend}_call2.json").read_text())
    checks = {"scoring": c1["checks"]["scoring"]["pass"], "finite": c1["checks"]["finite"] and c2["checks"]["finite"],
              "no_errors": c1["checks"]["no_errors"] and c2["checks"]["no_errors"],
              "resume_reloaded": c2["reloaded_rounds"] >= 1,
              "all_done": bool(c2["status"]) and all(v == "done" for v in c2["status"].values())}
    timing = c1["timing"] + c2["timing"]
    gate = {"pass": all(checks.values()), "checks": checks, "backend": backend, "timing": timing,
            "backend_load_sec": [c1["backend_load_sec"], c2["backend_load_sec"]], "gpu": c2["gpu"],
            "commit": c2["commit"], "jobs": [c1.get("job"), c2.get("job")]}
    write_json(gate, g / f"smoke_{backend}.json")
    return gate


def analyse(root: Path, dest: Path) -> dict:
    """Regime analysis of the finished neural runs (analysis.analyse_runs). A run enters only if every planned round
    is complete and no round failed the competence gate (W9 specification, section 4.3); the others are listed."""
    from wf.research.iterated import analysis as AN
    from wf.research.iterated import evaluate as EV
    runs, excluded = [], {}
    for rdir in sorted((root / "runs").iterdir()):
        if not (rdir / "manifest.json").exists():
            continue
        man = json.loads((rdir / "manifest.json").read_text())
        if man.get("smoke"):
            continue
        cfg = H.Config(**{**man["plan_line"]["cfg"], "learner": "neural"})
        if (rdir / "INCOMPETENT.json").exists():
            excluded[rdir.name] = "incompetent"
            continue
        rounds = []
        for k in range(cfg.rounds):
            d = rdir / f"round_{k:02d}"
            if not (d / "DONE").exists():
                break
            rounds.append(json.loads((d / "metrics.json").read_text()))
        if len(rounds) < cfg.rounds:
            excluded[rdir.name] = f"{len(rounds)} of {cfg.rounds} rounds"
            continue
        fx = fixed_sets(root, cfg.gen)
        st = PlantedPredictor(cfg.gen, cfg.start)
        es, ea = H.errors(st, fx.seen), H.errors(st, fx.panel)
        pm = EV.probe_metrics(st.p_success, fx.probes, "probe_")
        initial = {"error_seen": es[0], "error_all": ea[0], "probe_excess_unsettled": pm["probe_excess_unsettled"]}
        runs.append({"config": asdict(cfg),
                     "initial": initial, "rounds": rounds, "block": "neural:" + man["backend"]["kind"],
                     "name": rdir.name})
    rep = AN.analyse_runs(runs, dest, {"W9v2_neural_excluded.json": json.dumps(excluded, indent=1)},
                          prefix="W9v2_neural")
    rep["excluded"] = excluded
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--plan", default="")
    ap.add_argument("--backend", default="", choices=["", "tiny", "lora"])
    ap.add_argument("--base", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stop-at", type=float, default=0.0, help="unix time after which no round starts")
    ap.add_argument("--min-round-est", type=float, default=60.0, help="seconds assumed for a round before any finished")
    ap.add_argument("--commit", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-rounds-this-call", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--smoke-call", type=int, default=1)
    ap.add_argument("--stop-on-incompetent", type=int, default=1)
    ap.add_argument("--finalize-smoke", action="store_true")
    ap.add_argument("--analyse", default="", help="write the regime analysis of finished runs to this directory")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.analyse:
        rep = analyse(root, Path(a.analyse))
        print(json.dumps({"families": len(rep["families"]), "excluded": rep["excluded"]}), flush=True)
        return
    if a.finalize_smoke:
        if not a.backend:
            raise SystemExit("--backend is required")
        print(json.dumps(finalize_smoke(root, a.backend)["checks"]), flush=True)
        return
    if not a.plan or not a.backend:
        raise SystemExit("--plan and --backend are required to run")
    (root / "runs").mkdir(parents=True, exist_ok=True)
    plan = read_plan(a.plan)
    if a.only:
        plan = [d for d in plan if d["name"] == a.only]
    args0 = plan[0].get("backend_args", {})
    if any(d.get("backend_args", {}) != args0 for d in plan):
        raise SystemExit("every line of a plan must use the same backend arguments")
    import torch
    job = {"argv": sys.argv, "host": platform.node(), "start": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "commit": a.commit, "torch": torch.__version__, "python": sys.version.split()[0],
           "slurm_job": os.environ.get("SLURM_JOB_ID"), "cuda": torch.cuda.is_available(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    t0 = time.time()
    backend = make_backend(a.backend, a, args0)
    job["backend_load_sec"] = round(time.time() - t0, 1)
    state: dict = {}
    status = {}
    checks = {}
    if a.smoke:
        checks["scoring"] = scoring_check(backend, root, plan[0]["cfg"].get("gen", "LR1"))
    for line in plan:
        try:
            status[line["name"]] = run_line(line, backend, root, a, state)
        except Exception as e:  # noqa: BLE001  (one run's failure must not cost the others)
            import traceback
            write_json({"error": repr(e), "trace": traceback.format_exc(), "commit": a.commit},
                       root / "runs" / line["name"] / "ERROR.json")
            status[line["name"]] = "error"
            print(f"ERROR {line['name']}: {e!r}", flush=True)
        if status[line["name"]] == "stopped" and not a.max_rounds_this_call:
            break
    job["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    job["status"] = status
    job["timing"] = state.get("timing", [])
    job["reloaded_rounds"] = state.get("reloaded", 0)
    (root / "jobs").mkdir(exist_ok=True)
    write_json(job, root / "jobs" / f"job_{os.environ.get('SLURM_JOB_ID', 'local')}_{int(t0)}_{os.getpid()}.json")
    if a.smoke:
        timing = state.get("timing", [])
        checks["finite"] = all(t["finite"] for t in timing)
        checks["no_errors"] = all(v != "error" for v in status.values())
        (root / "gates").mkdir(exist_ok=True)
        write_json({"backend": a.backend, "commit": a.commit, "checks": checks, "timing": timing,
                    "backend_load_sec": job["backend_load_sec"], "reloaded_rounds": state.get("reloaded", 0),
                    "status": status, "gpu": job["gpu"], "job": job["slurm_job"]},
                   root / "gates" / f"smoke_{a.backend}_call{a.smoke_call}.json")
    print(json.dumps({"status": status}), flush=True)


if __name__ == "__main__":
    main()
