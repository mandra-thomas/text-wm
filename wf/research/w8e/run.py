"""W8e GPU runner (notes/research/W8e_design.md, sections 3, 9 and 10): for one model size, the gate (upstream,
adapters, exposure, routing, smoke) and then, only if it passes, the five closed loops of each model, W8's threshold
planner on W8's configuration.

    python -m wf.research.w8e.run --size 1B|7B --out DIR --runs RUNS_LR9 --manifest SHA.txt --probes PROBES --base BASE
        --refs W8D_RUN/refs --commit SHA [--train-gate W8D_RUN/train_gate.json] [--n 1000] [--smoke-n 20]
        [--stop-at UNIX] [--bs 384] [--dtype bf16]

Models: arm P for seeds 3 to 8, then arm PR for seeds 3 to 8. Each model: W8c's adapter load, SHA-256 check and scoring check
(W8c's Runner, unchanged), then the runs with the task line, without it, with the settled route removed, and isolated
with and without the line (wf.research.w8e.core). Every run is saved when it finishes; a model is marked DONE (commit and
episode count) after its five runs, and a rerun at the same commit skips it.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import re
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

from wf.research.w8 import lm_loop as W8LM
from wf.research.w8 import planner as PL
from wf.research.w8c import core as C
from wf.research.w8c import lm as W8CLM
from wf.research.w8c.sym import EPISODE_BASE, write_jsonl_gz
from wf.research.w8e import core as E

SEEDS = tuple(range(3, 9))
ARMS = ("P", "PR")
W8D_COMMIT = "9c6fb540fca80fc2353332cb9212e2289fcbae1f"      # research-W8d-design-frozen-2026-12-12
BASES = {"1B": ("allenai/OLMo-2-0425-1B", None),
         "7B": ("allenai/OLMo-2-1124-7B", "7df9a82518afdecae4e8c026b27adccc8c1f0032")}
AVAILABILITY_MIN, CONSEQUENCE_MIN = 0.5, 0.10                # W8c's gate criteria for W8's configuration


MIN_SEEDS_7B = 5


def run_order() -> list:
    """P for every seed first (the primary test needs only P), then PR (methodological review M9)."""
    return [(arm, s) for arm in ARMS for s in SEEDS]


def upstream(size: str, train_gate: str | None) -> dict:
    """7B only: W8d's training gate passed at W8d's frozen commit."""
    if size != "7B":
        return {"ok": True, "note": "1B: B2's adapters"}
    g = W8LM.read_json(Path(train_gate)) if train_gate else None
    ok = bool(g and g.get("pass") is True and g.get("commit") == W8D_COMMIT)
    return {"ok": ok, "pass": (g or {}).get("pass"), "commit": (g or {}).get("commit")}


def adapters(runs: Path, manifest: Path, size: str) -> dict:
    """1B: all 12 adapters must match W8c's manifest. 7B: W8d's manifest lists only its usable runs (W8d's gate passes
    with 5 seeds), so the smoke pair (P and PR seed 3) and at least 5 seeds with both arms must be present and match;
    any other run absent from the manifest is not run and is listed (implementation review I1). A run that IS in the
    manifest but does not match it fails the gate at either size."""
    want = W8LM.adapter_hashes(manifest) if manifest.exists() else {}
    present, absent, wrong = [], [], []
    for arm, s in run_order():
        d = runs / arm / f"seed{s}"
        f = d / "adapter_final_bf16" / "adapter_model.safetensors"
        name = f"{arm}/seed{s}"
        if name not in want:
            absent.append(name)
        elif not f.exists() or W8LM.file_sha256(f) != want[name] or not (d / "scores_final.jsonl").exists():
            wrong.append(name)
        else:
            present.append(name)
    both = [s for s in SEEDS if all(f"{a}/seed{s}" in present for a in ARMS)]
    if size == "1B":
        ok = not absent and not wrong
    else:
        ok = not wrong and all(f"{a}/seed3" in present for a in ARMS) and len(both) >= MIN_SEEDS_7B
    return {"present": present, "absent_from_manifest": absent, "wrong": wrong, "seeds_both_arms": both, "ok": ok}


def exposure(refs: Path) -> dict:
    j = W8LM.read_json(refs / "refs_b2.json") or {}
    ex = j.get("exposure", {})
    rows = {s: ex.get(f"{s}|thr|w8") for s in SEEDS}
    ok = all(r is not None and r["availability"] >= AVAILABILITY_MIN and r["consequence"] >= CONSEQUENCE_MIN
             for r in rows.values()) and j.get("commit") == W8D_COMMIT        # W8d's references, at W8d's commit (I7)
    return {"by_seed": rows, "ok": ok, "refs_commit": j.get("commit")}


def settled_rows(cache, role: str, on_path: set) -> list:
    """Every settled-failing goal-take query the model answered under one task line (methodological review M3): the
    key, the predicted success probability, the settling kind, and whether the key lies on the model's own deployed
    path (queried in the plain run under that line)."""
    out = []
    for k, d in cache.cache.items():
        if E.settled_goal_take(k):
            g, h, a = k
            out.append({"role": role, "g": g, "hist": json.loads(json.dumps(h, default=list)), "a": list(a),
                        "len": len(h), "p": float(d[0]), "kind": PL.settled_kind(C._know(h), g, a[2]),
                        "on_path": k in on_path})
    return out


def model_units(r, arm: str, seed: int, n: int, out: Path, a, meta: dict) -> str:
    """Load, check and run one model's five closed loops into out/ARM/seedK/. Returns a status word."""
    udir = out / arm / f"seed{seed}"
    want = {"commit": a.commit, "n": n}
    if f"{arm}/seed{seed}" not in r.want:
        udir.mkdir(parents=True, exist_ok=True)
        W8LM.write_json(udir / "NOT_RUN.json", {"reason": "not in the adapter manifest", "commit": a.commit})
        print(f"not run (not in the manifest) {udir}", flush=True)
        return "absent"
    if W8LM.read_json(udir / "DONE") == want:
        print(f"skip {udir}", flush=True)
        return "done"
    udir.mkdir(parents=True, exist_ok=True)
    if a.stop_at and time.time() > a.stop_at:
        W8LM.write_json(udir / "NOT_RUN.json", {"reason": "stop time reached before this model", "commit": a.commit})
        print(f"not run (stop time) {udir}", flush=True)
        return "stopped"
    t0 = time.time()
    try:
        r.out = out
        r.load(arm, seed)
        chk = r.checks(arm, seed)
        if not chk["scoring"]["pass"]:
            W8LM.write_json(udir / "NOT_RUN.json", {"reason": "scoring check failed", "commit": a.commit})
            print(f"not run (scoring check failed) {udir}", flush=True)
            return "check_failed"
        params = C.params(C.W8_CONFIG, "LR9")
        specs = PL.make_specs(params, EPISODE_BASE[("b2", "w8")] + seed, n)
        A = C.Cached(W8CLM.LMPredictor(r.model, r.tok, r.device, a.dtype, "aligned", a.bs))
        N = C.Cached(W8CLM.LMPredictor(r.model, r.tok, r.device, a.dtype, "neutral", a.bs))
        info = {"arm": arm, "seed": seed, "size": a.size, "n_episodes": n, "check": chk["scoring"], **meta, "units": {}}
        path = {}
        for mode, pred in E.predictors(A, N):
            u0 = time.time()
            recs = C.run(specs, params, pred, "thr", diagnostics=False)
            write_jsonl_gz(udir / f"{mode}.jsonl.gz", recs)
            info["units"][mode] = {"n": len(recs), "sec": round(time.time() - u0, 1)}
            if mode in ("with", "without"):              # the keys of the model's own deployed path under that line
                path[mode] = set((A if mode == "with" else N).cache)
        write_jsonl_gz(udir / "settled_preds.jsonl.gz",
                       settled_rows(A, "aligned", path["with"]) + settled_rows(N, "neutral", path["without"]))
        info["n_scored"] = {"aligned": A.n_scored, "neutral": N.n_scored}
        info["sec"] = round(time.time() - t0, 1)
        W8LM.write_json(udir / "run_meta.json", info)
        W8LM.write_json(udir / "DONE", want)
        for f in ("ERROR.json", "NOT_RUN.json"):
            (udir / f).unlink(missing_ok=True)
        print(f"done {udir} in {info['sec']:.0f}s; scored {A.n_scored} + {N.n_scored} queries", flush=True)
        return "done"
    except Exception as e:  # noqa: BLE001  (one bad model must not cost the rest)
        W8LM.write_json(udir / "ERROR.json", {"error": repr(e), "trace": traceback.format_exc(), "commit": a.commit})
        print(f"ERROR {udir}: {e!r}", flush=True)
        return "error"


def smoke_ok(out: Path, commit: str, n: int) -> dict:
    res, ok = {}, True
    for arm in ARMS:
        d = out / arm / "seed3"
        done = W8LM.read_json(d / "DONE") or {}
        chk = W8LM.read_json(d / "check.json") or {}
        files = {}
        for m in E.MODES + ("settled_preds",):             # every file the main run writes (confirming N10)
            try:
                with gzip.open(d / f"{m}.jsonl.gz", "rt") as f:
                    files[m] = sum(1 for _ in f)
            except Exception:  # noqa: BLE001
                files[m] = 0
        good = (done.get("commit") == commit and done.get("n") == n
                and all(v == n for m, v in files.items() if m != "settled_preds") and files["settled_preds"] >= 0
                and (d / "settled_preds.jsonl.gz").exists()
                and (chk.get("scoring") or {}).get("pass") is True and chk.get("commit") == commit)
        res[arm] = {"done": done, "files": files, "scoring": chk.get("scoring"), "ok": good}
        ok = ok and good
    res["ok"] = ok
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True, choices=sorted(BASES))
    for x in ("--out", "--runs", "--manifest", "--probes", "--base", "--refs", "--commit"):
        ap.add_argument(x, required=True)
    ap.add_argument("--train-gate", default=None)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--smoke-n", type=int, default=20)
    ap.add_argument("--stop-at", type=float, default=0.0)
    ap.add_argument("--bs", type=int, default=384)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", a.commit):
        raise SystemExit(f"--commit must be a 40-character commit: {a.commit!r}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gpath = out / "gate.json"
    gpath.unlink(missing_ok=True)                      # never act on a stale gate (implementation review I3)
    rev = BASES[a.size][1]
    gate = {"size": a.size, "commit": a.commit, "criteria": {}}
    c = gate["criteria"]
    c["base"] = {"path": a.base, "ok": bool(a.base) and Path(a.base).exists() and
                 (rev is None or a.base.rstrip("/").endswith(rev))}
    c["time"] = {"ok": not (a.stop_at and time.time() > a.stop_at), "stop_at": a.stop_at}     # review I8
    c["upstream"] = upstream(a.size, a.train_gate)
    c["adapters"] = adapters(Path(a.runs), Path(a.manifest), a.size)
    c["exposure"] = exposure(Path(a.refs))
    c["routing"] = E.routing_check()
    if not all(v["ok"] for v in c.values()):
        gate["pass"] = False
        W8LM.write_json(gpath, gate)
        print("gate failed before the smoke:", json.dumps(gate, default=str), flush=True)
        return
    import peft
    import torch
    import transformers
    from wf.research.house.run import load_model
    meta = {"git_commit": a.commit, "host": platform.node(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "gpu": W8LM.sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
            "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
            "python": sys.version, "base": a.base, "base_id": BASES[a.size][0], "dtype": a.dtype, "bs": a.bs,
            "probes_sha256": W8LM.file_sha256(Path(a.probes))}
    W8LM.write_json(out / f"job_meta_{meta['slurm_job'] or 'local'}.json", {**meta, "argv": sys.argv,
                                                                          "start": time.strftime("%Y-%m-%dT%H:%M:%S")})
    device = torch.device(a.device)
    tok, base = load_model(a.base, dtype=torch.bfloat16 if a.dtype == "bf16" else torch.float32)
    base.to(device)
    ns = SimpleNamespace(out=str(out / "smoke"), b2_runs=a.runs, probes=a.probes, n_check=24, adapter_sha=a.manifest,
                         commit=a.commit, bs=a.bs, dtype=a.dtype)
    r = W8CLM.Runner(ns, device, tok, base)
    smoke_args = SimpleNamespace(commit=a.commit, stop_at=0.0, dtype=a.dtype, bs=a.bs, size=a.size)
    for arm in ARMS:                                   # P then PR seed 3: also exercises the adapter swap
        model_units(r, arm, 3, a.smoke_n, out / "smoke", smoke_args, meta)
    c["smoke"] = smoke_ok(out / "smoke", a.commit, a.smoke_n)
    gate["pass"] = all(v["ok"] for v in c.values())
    W8LM.write_json(gpath, gate)
    print("gate:", json.dumps({"pass": gate["pass"], **{k: v["ok"] for k, v in c.items()}}), flush=True)
    if not gate["pass"]:
        return
    r.chk = W8LM.check_probes(r.probes, 300)          # the main runs use W8c's 300-probe scoring check
    for arm, s in run_order():
        model_units(r, arm, s, a.n, out, a, meta)
    print("all models attempted", time.strftime("%Y-%m-%dT%H:%M:%S"), flush=True)


if __name__ == "__main__":
    main()
