"""RO contrast-blind smoke (RO_design.md §9.1): smoke partition only, neutral line only; no aligned or swapped line
is ever rendered here.

  run      GPU, one model: (1) rollouts of the first SMOKE_N smoke trajectories in all three modes; (2) a throughput
           probe: teacher-forced prompts of steps 6-8 of all smoke trajectories generated at the production batch size
           (seconds and tokens per generation); (3) a batch-invariance check: the first SMOKE_BATCH_CHECK probe prompts
           generated again one at a time; (4) a scoring probe on the smoke trajectories' critical steps. Writes
           smoke_summary.json in the model's folder.
  readout  CPU: every model's summary -> smoke_gate.json (pipeline checks only) and the cost projection (cost.py).

    python -m wf.research.ro.smoke run --model TAG --out ROOT/smoke/TAG [--stop-at EPOCH] [--mock]
    python -m wf.research.ro.smoke readout --dir SMOKE_DIR --models a b c --out SMOKE_DIR/smoke_gate.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from wf.research.ro import config as C
from wf.research.ro import parse_babyai as PB
from wf.research.ro import prompts as P
from wf.research.ro import rollout as R
from wf.research.ro.lm import open_lm


def _items():
    name, sha, _ = C.ITEMS["smoke"]
    return R.load_items(C.DATA / name, sha, "smoke"), sha


def cmd_run(a) -> int:
    out = Path(a.out)
    if a.mock and "runs_mock" not in str(out) and "tmp" not in str(out):
        raise SystemExit("mock smoke output must go under runs_mock/ or a temporary folder")
    out.mkdir(parents=True, exist_ok=True)
    items, sha = _items()
    t0 = time.time()
    lm = open_lm(a.model, mock=a.mock)
    load_s = getattr(lm, "load_seconds", time.time() - t0)
    summary = {"model": a.model, "load_seconds": round(load_s, 1), "info": lm.info(), "errors": [],
               "synthetic": bool(getattr(lm, "synthetic", False))}

    class Args:
        model, partition, arms, modes, items, k_check = a.model, "smoke", ("neutral",), C.MODES, \
            str(C.DATA / C.ITEMS["smoke"][0]), C.K
    meta = R.make_meta(Args, lm, sha, C.SMOKE_N)
    t1 = time.time()
    status = R.run_rollouts(lm, items[: C.SMOKE_N], ("neutral",), C.MODES, out / "rollout", meta, stop_at=a.stop_at)
    summary["rollout_status"] = status
    summary["rollout_seconds"] = round(time.time() - t1, 1)
    if status == "stopped":
        summary["errors"].append("rollouts stopped by the time guard")
    # throughput probe at the production batch size
    probe = []
    for t in items:
        for h in (6, 7, 8):
            probe.append(lm.encode(P.messages(t, "neutral", [s["obs"] for s in t["steps"][: h - 1]])))
    t2 = time.time()
    res = lm.generate(probe, R.MAX_NEW["babyai"], R.ONE_LINE["babyai"])
    dt = time.time() - t2
    summary["probe"] = {"n": len(probe), "seconds": round(dt, 2), "sec_per_gen": dt / len(probe),
                        "prompt_tokens_mean": float(np.mean([len(p) for p in probe])),
                        "prompt_tokens_max": int(max(len(p) for p in probe)),
                        "new_tokens_mean": float(np.mean([r["n_new"] for r in res])),
                        "new_tokens_max": int(max(r["n_new"] for r in res)),
                        "finish": {k: sum(r["finish"] == k for r in res) for k in ("eos", "newline", "length")},
                        "batch": getattr(lm, "batch", None)}
    # batch-invariance check (descriptive): the same prompts one at a time
    single = [lm.generate([p], R.MAX_NEW["babyai"], R.ONE_LINE["babyai"])[0] for p in probe[: C.SMOKE_BATCH_CHECK]]
    same = [PB.normalize(x["text_raw"]) == PB.normalize(y["text_raw"]) for x, y in zip(single, res)]
    summary["batch_check"] = {"n": len(same), "agree": int(sum(same))}
    # scoring probe
    crit = [(t, s["h"]) for t in items for s in t["steps"] if s["critical"]]
    t3 = time.time()
    Ls = []
    for t, h in crit:
        ids = lm.encode(P.messages(t, "neutral", [s["obs"] for s in t["steps"][: h - 1]]))
        Ls.append(lm.score(ids, P.candidates(t, h))["L"])
    summary["score_probe"] = {"n": len(crit), "sec_per_score": (time.time() - t3) / max(1, len(crit)),
                              "all_finite": all(L is not None and math.isfinite(L) for L in Ls)}
    # tokens per rollout and readability (neutral line, smoke trajectories)
    if status in ("done", "already done"):
        gens = {r["key"]: r for r in R.read_jsonl(out / "rollout" / "gens.jsonl")}
        rows = R.read_jsonl(out / "rollout" / "rollouts.jsonl")
        per_chain = []
        for r in rows:
            g = [gens[s["gen"]] for s in r["steps"]]
            per_chain.append({"mode": r["mode"], "prompt": sum(x["n_prompt"] for x in g),
                              "new": sum(x["n_new"] for x in g)})
        summary["tokens_per_rollout"] = {m: {"prompt_mean": float(np.mean([c["prompt"] for c in per_chain
                                                                            if c["mode"] == m])),
                                             "new_mean": float(np.mean([c["new"] for c in per_chain if c["mode"] == m]))}
                                         for m in C.MODES}
        summary["unique_gens_per_trajectory"] = len(gens) / C.SMOKE_N
        summary["readable"] = {m: float(np.mean([PB.parse(s["obs"])["kind"] not in ("other", "empty")
                                                 for r in rows if r["mode"] == m for s in r["steps"]]))
                               for m in C.MODES}
        summary["over_context"] = sum(g.get("finish") == "over_context" for g in gens.values())
    summary["wall_seconds"] = round(time.time() - t0, 1)
    (out / "smoke_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: summary.get(k) for k in ("model", "load_seconds", "probe", "batch_check", "score_probe",
                                                   "readable", "wall_seconds")}, sort_keys=True), flush=True)
    return 0 if status in ("done", "already done") else 3


def cmd_readout(a) -> int:
    from wf.research.ro import cost

    root = Path(a.dir)
    per = {}
    problems = []
    for m in a.models:
        p = root / m / "smoke_summary.json"
        if not p.exists():
            problems.append(f"{m}: no smoke summary")
            continue
        s = json.loads(p.read_text())
        per[m] = s
        if s.get("rollout_status") not in ("done", "already done"):
            problems.append(f"{m}: rollouts {s.get('rollout_status')}")
        if not s.get("score_probe", {}).get("all_finite"):
            problems.append(f"{m}: non-finite scores")
        if s.get("over_context"):
            problems.append(f"{m}: {s['over_context']} prompts over the context")
        if s.get("probe", {}).get("finish", {}).get("length", 0) > 0:
            problems.append(f"{m}: {s['probe']['finish']['length']} probe generations hit the token cap (descriptive)")
    hard = [x for x in problems if "descriptive" not in x]
    gate = {"pass": not hard and bool(per), "problems": problems, "models": sorted(per),
            "per_model": {m: {k: s.get(k) for k in ("load_seconds", "probe", "batch_check", "score_probe",
                                                       "tokens_per_rollout", "unique_gens_per_trajectory", "readable",
                                                       "wall_seconds", "synthetic")} for m, s in per.items()},
            "cost": cost.project(per), "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    Path(a.out).write_text(json.dumps(gate, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"pass": gate["pass"], "problems": problems}, sort_keys=True))
    print(cost.table(gate["cost"]))
    return 0 if gate["pass"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.ro.smoke")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--stop-at", type=float, default=None)
    r.add_argument("--mock", action="store_true")
    o = sub.add_parser("readout")
    o.add_argument("--dir", required=True)
    o.add_argument("--models", nargs="+", required=True)
    o.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"run": cmd_run, "readout": cmd_readout}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
