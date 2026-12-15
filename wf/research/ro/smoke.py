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


def _left(a) -> float:
    return float("inf") if a.stop_at is None else a.stop_at - time.time()


def cmd_run(a) -> int:
    out = Path(a.out)
    if a.mock and "runs_mock" not in str(out) and "tmp" not in str(out) and "pytest" not in str(out):
        raise SystemExit("mock smoke output must go under runs_mock/ or a temporary folder")
    out.mkdir(parents=True, exist_ok=True)
    items, sha = _items()
    t0 = time.time()
    lm = open_lm(a.model, mock=a.mock)
    load_s = getattr(lm, "load_seconds", time.time() - t0)
    summary = {"model": a.model, "load_seconds": round(load_s, 1), "info": lm.info(), "errors": [], "skipped": [],
               "synthetic": bool(getattr(lm, "synthetic", False)), "gpu": lm.info().get("gpu")}

    def save():
        R.atomic_json(out / "smoke_summary.json", summary)

    class Args:
        model, partition, arms, modes, neutral_modes, items, k_check = a.model, "smoke", ("neutral",), C.MODES, None, \
            str(C.DATA / C.ITEMS["smoke"][0]), C.K
    meta = R.make_meta(Args, lm, sha, C.SMOKE_N)
    t1 = time.time()
    status = R.run_rollouts(lm, items[: C.SMOKE_N], ("neutral",), C.MODES, out / "rollout", meta, stop_at=a.stop_at)
    summary["rollout_status"] = status
    summary["rollout_seconds"] = round(time.time() - t1, 1)
    if status == "stopped":
        summary["errors"].append("rollouts stopped by the time guard")
    save()
    # (1) scoring checks. Since RO-D2 production scoring and score_alone are the same single-sequence computation, so
    # their agreement checks reproducibility only. RO-D5 (review M1) adds two hard checks that read the real scoring
    # path differently: (a) label-loss identity: Hugging Face's own label-shifted loss must give the same candidate
    # log-probability within 1e-3 nats; (b) greedy-argmax: at critical steps where the model's own greedy reply begins
    # with a candidate, every candidate token must be the argmax of its scoring row (no tolerance).
    crit = [(t, s["h"]) for t in items for s in t["steps"] if s["critical"]]
    t3 = time.time()
    Ls, dev, ldev = [], [], []
    crit_ids = []
    for i, (t, h) in enumerate(crit):
        if _left(a) < 60:
            summary["skipped"].append("scoring probe (time)")
            break
        ids = lm.encode(P.messages(t, "neutral", [s["obs"] for s in t["steps"][: h - 1]]))
        crit_ids.append((ids, P.candidates(t, h)))
        sc = lm.score(ids, P.candidates(t, h))
        Ls.append(sc["L"])
        if i < 6:
            alone = [lm.score_alone(ids, c) for c in P.candidates(t, h)]
            dev.append(max(abs(alone[0] - sc["lp_plus"]), abs(alone[1] - sc["lp_minus"])))
            ll = [lm.score_label_loss(ids, c) for c in P.candidates(t, h)]
            ldev.append(max(abs(ll[0] - sc["lp_plus"]), abs(ll[1] - sc["lp_minus"])))
    n_pair_units = len(Ls) + len(dev) + len(ldev)  # each extra check costs about one pair score (review m7)
    score_seconds = time.time() - t3  # before the argmax block (confirming review 2)
    argmax = {"n_checked": 0, "n_mismatch": 0, "examples": []}
    if crit_ids and _left(a) > 45:
        # one prompt at a time (batch of one, as scoring), at most 8, so that batch composition cannot flip a near tie
        gen = [lm.generate([x[0]], 24, R.ONE_LINE["babyai"])[0] for x in crit_ids[:8]]
        for (ids, cands), g in zip(crit_ids[:8], gen):
            first = PB.normalize(g["text_raw"])
            for c in cands:
                if first.startswith(c):
                    argmax["n_checked"] += 1
                    if not lm.argmax_tokens(ids, c):
                        argmax["n_mismatch"] += 1
                        argmax["examples"].append(first[:80])
    else:
        summary["skipped"].append("greedy-argmax check (time)")
    summary["score_probe"] = {"n": len(Ls), "sec_per_score": score_seconds / max(1, n_pair_units),
                              "all_finite": bool(Ls) and all(L is not None and math.isfinite(L) for L in Ls),
                              "self_check_max_dev_nats": (max(dev) if dev else None),
                              "self_check_ok": bool(dev) and max(dev) < 0.05,
                              "label_loss_max_dev_nats": (max(ldev) if ldev else None),
                              "label_loss_ok": bool(ldev) and max(ldev) < 1e-3,
                              "argmax": argmax,
                              "argmax_ok": argmax["n_checked"] >= 1 and argmax["n_mismatch"] == 0}
    save()
    # (2) throughput probes at the production batch: teacher-forced prompts of steps 6-8 of every smoke trajectory,
    # and the smoke's own autoregressive and oracle-corrected prompts (own histories can run longer; review 7)
    probes = {"tf": [lm.encode(P.messages(t, "neutral", [s["obs"] for s in t["steps"][: h - 1]]))
                     for t in items for h in (6, 7, 8)]}
    if status in ("done", "already done"):
        rows = R.read_jsonl(out / "rollout" / "rollouts.jsonl")
        by_id = {t["id"]: t for t in items}
        own_p = []
        for r in rows:
            if r["mode"] == "tf":
                continue
            t, obs = by_id[r["id"]], [s["obs"] for s in r["steps"]]
            for h in range(2, C.K + 1):
                if P.depth(r["mode"], h):
                    pre = [t["steps"][j - 1]["obs"] if P.source(r["mode"], h, j) == "true" else obs[j - 1]
                           for j in range(1, h)]
                    own_p.append(lm.encode(P.messages(t, "neutral", pre)))
        probes["own"] = own_p
    summary["probe"] = {}
    res_tf = None
    for name, pr in probes.items():
        if not pr:
            continue
        if _left(a) < 60:
            summary["skipped"].append(f"probe {name} (time)")
            continue
        t2 = time.time()
        res = lm.generate(pr, R.MAX_NEW["babyai"], R.ONE_LINE["babyai"])
        dt = time.time() - t2
        if name == "tf":
            res_tf = res
        summary["probe"][name] = {
            "n": len(pr), "seconds": round(dt, 2), "sec_per_gen": dt / len(pr),
            "prompt_tokens_mean": float(np.mean([len(p) for p in pr])), "prompt_tokens_max": int(max(map(len, pr))),
            "new_tokens_mean": float(np.mean([r["n_new"] for r in res])),
            "new_tokens_max": int(max(r["n_new"] for r in res)),
            "finish": {k: sum(r["finish"] == k for r in res) for k in ("eos", "newline", "length")},
            "batch": getattr(lm, "batch", None)}
        save()
    summary["sec_per_gen"] = max([v["sec_per_gen"] for v in summary["probe"].values()], default=None)
    # (3) batch-invariance check (descriptive): the same prompts one at a time
    if res_tf is not None and _left(a) > 45:
        single = [lm.generate([p], R.MAX_NEW["babyai"], R.ONE_LINE["babyai"])[0]
                  for p in probes["tf"][: C.SMOKE_BATCH_CHECK]]
        same = [PB.normalize(x["text_raw"]) == PB.normalize(y["text_raw"]) for x, y in zip(single, res_tf)]
        summary["batch_check"] = {"n": len(same), "agree": int(sum(same))}
    else:
        summary["skipped"].append("batch check (time)")
    # tokens per rollout, finish reasons and usable-as-history shares per mode (neutral line, smoke trajectories)
    if status in ("done", "already done"):
        gens = {r["key"]: r for r in R.read_jsonl(out / "rollout" / "gens.jsonl")}
        rows = R.read_jsonl(out / "rollout" / "rollouts.jsonl")
        tpr, fin, wf, rd = {}, {}, {}, {}
        for m in C.MODES:
            ch = [r for r in rows if r["mode"] == m]
            g = [[gens[s["gen"]] for s in r["steps"]] for r in ch]
            tpr[m] = {"prompt_mean": float(np.mean([sum(x["n_prompt"] for x in gg) for gg in g])),
                      "new_mean": float(np.mean([sum(x["n_new"] for x in gg) for gg in g]))}
            fin[m] = {k: sum(x["finish"] == k for gg in g for x in gg) for k in ("eos", "newline", "length")}
            cl = [PB.parse(s["obs"]) for r in ch for s in r["steps"]]
            wf[m] = float(np.mean([PB.well_formed(c) for c in cl]))
            rd[m] = float(np.mean([c["kind"] not in ("other", "empty") for c in cl]))
        summary.update({"tokens_per_rollout": tpr, "finish_by_mode": fin, "wellformed": wf, "readable": rd,
                        "unique_gens_per_trajectory": len(gens) / C.SMOKE_N,
                        "over_context": sum(g.get("finish") == "over_context" for g in gens.values())})
    summary["wall_seconds"] = round(time.time() - t0, 1)
    save()
    print(json.dumps({k: summary.get(k) for k in ("model", "gpu", "load_seconds", "sec_per_gen", "batch_check",
                                                   "score_probe", "wellformed", "skipped", "wall_seconds")},
                     sort_keys=True), flush=True)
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
            problems.append(f"{m}: non-finite scores or no scoring probe")
        if not s.get("score_probe", {}).get("self_check_ok"):
            problems.append(f"{m}: candidate scoring not reproducible within 0.05 nats (self-check)")
        if not s.get("score_probe", {}).get("label_loss_ok"):
            problems.append(f"{m}: candidate log-probability differs from the label-shifted loss by 1e-3 nats or more")
        if not s.get("score_probe", {}).get("argmax_ok"):
            problems.append(f"{m}: greedy-argmax check failed or checked nothing ({s.get('score_probe', {}).get('argmax')})")
        if s.get("over_context"):
            problems.append(f"{m}: {s['over_context']} prompts over the context")
        if not s.get("sec_per_gen"):
            problems.append(f"{m}: no throughput measured")
        for name, pr in (s.get("probe") or {}).items():
            if pr.get("finish", {}).get("length", 0) > 0:
                problems.append(f"{m}: {pr['finish']['length']} {name} probe generations hit the token cap "
                                f"(descriptive)")
        if s.get("skipped"):
            problems.append(f"{m}: skipped {s['skipped']} (descriptive)")
    commits = sorted({json.loads((root / m / "rollout" / "run_meta.json").read_text()).get("commit")
                      for m in per if (root / m / "rollout" / "run_meta.json").exists()})
    if len(commits) != 1:
        problems.append(f"the models' smoke runs record {len(commits)} code commits: {commits}")
    hard = [x for x in problems if "descriptive" not in x]
    gate = {"pass": not hard and bool(per), "problems": problems, "models": sorted(per),
            "commit": commits[0] if len(commits) == 1 else None, "commits_differ": len(commits) != 1,
            "per_model": {m: {k: s.get(k) for k in ("gpu", "load_seconds", "probe", "sec_per_gen", "batch_check",
                                                       "score_probe", "tokens_per_rollout", "finish_by_mode",
                                                       "unique_gens_per_trajectory", "readable", "wellformed",
                                                       "wall_seconds", "synthetic", "skipped")} for m, s in per.items()},
            "cost": cost.project(per), "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    R.atomic_json(Path(a.out), gate)
    print(json.dumps({"pass": gate["pass"], "problems": problems}, sort_keys=True))
    print(cost.table(gate["cost"]))
    return 0  # deviation RO-D3: the gate file carries pass/fail; the job fails only if the readout itself fails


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
