"""OB job drivers: the CPU gate, the contrast-blind smoke and its gate, and the main seed loop with its time budget and
platform gate (notes/research/OB_design.md, section 9). Each training run is a separate process
(`python -m wf.research.ob.run`), so a crash frees the GPU; a run is complete when its DONE marker exists, so every
driver resumes by skipping complete runs.

    python -m wf.research.ob.driver cpu-gate  --root R --hashes notes/research/OB_items.sha256 --seeds 1701 ... --arms S,P,A,R,M25
    python -m wf.research.ob.driver smoke     --root R --base SNAP --end-epoch E
    python -m wf.research.ob.driver main      --root R --base SNAP --end-epoch E --arms S,P,A,R --label core
    python -m wf.research.ob.driver main      --root R --base SNAP --end-epoch E --arms M25 --label mix
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from wf.research.ob import config as C

SMOKE_SEEDS = C.SMOKE_SEEDS      # contrast-blind smoke: arm S only, practice items, neutral line only


def write_json_atomic(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def paths(root: Path, seed: int) -> dict:
    return {"ep": root / "data" / f"seed{seed}" / "episodes.jsonl.gz",
            "val": root / "data" / f"seed{seed}" / "val.jsonl.gz"}


# ------------------------------------------------------------------------------------------------ CPU gate
def cpu_gate(root: Path, hashes_file: Path, seeds: list[int], arms: list[str]) -> dict:
    """Item files equal the committed hashes; every planned seed's episodes exist; the matching check passes on every
    planned seed (wf.research.ob.matching). Written once to gates/cpu_gate.json."""
    from wf.research.ob import episodes as EP
    from wf.research.ob import matching as M
    want = dict(reversed(l.split()) for l in hashes_file.read_text().splitlines() if l.strip())
    res = {"items": {}, "matching": {}, "fails": []}
    for name, h in want.items():
        p = root / "items" / name
        got = sha(p) if p.exists() else None
        ok = got == h
        if not ok and p.exists():          # the committed fingerprint (review finding 17)
            from wf.research.ob import evalitems as EV
            ref = hashes_file.parent / name.replace(".jsonl", "_fingerprint.json")
            probes = [json.loads(l) for l in open(p)]
            ok = ref.exists() and json.loads(json.dumps(EV.fingerprint(probes))) == json.load(open(ref))
            res.setdefault("fingerprint_used", []).append({"file": name, "sha": got, "fingerprint_equal": ok})
        res["items"][name] = ok
        if not ok:
            res["fails"].append(f"item file {name}: {got} != {h} and its fingerprint differs")
    for s in seeds:
        pp = paths(root, s)
        if not (pp["ep"].exists() and pp["val"].exists()):
            res["fails"].append(f"seed {s}: episodes missing"); continue
        r = M.report_seed(str(pp["ep"]), tuple(arms))
        v = M.verdict(r)
        res["matching"][s] = {"pass": v["pass"], "failures": v["failures"], "success_rate": r["success_rate"],
                              "goal_take_rate": r["goal_take_rate"],
                              "coupling": {a: r["manipulation"][a]["observed"]["lor"] for a in arms},
                              "coupling_exact": {a: r["manipulation"][a]["exact_expected"] for a in arms}}
        ev = root / "items" / "ob_eval.jsonl"
        if ev.exists():
            r["support"] = M.support_report(EP.read(str(pp["ep"])), [json.loads(l) for l in open(ev)])
            res["matching"][s]["support"] = r["support"]
        write_json_atomic(r, root / "gates" / f"matching_seed{s}.json")
        if not v["pass"]:
            res["fails"] += [f"seed {s}: {f}" for f in v["failures"]]
    res["pass"] = not res["fails"]
    return res


# ------------------------------------------------------------------------------------------------ runs
FETCH_RECORD = None      # set by main(): the job's fetch_record.json, recorded in every run's run_meta


def run_cmd(root: Path, base: str, arm: str, seed: int, out: Path, eval_roles: str, keep: bool,
            base_only: bool = False) -> list[str]:
    pp = paths(root, seed)
    cmd = [sys.executable, "-m", "wf.research.ob.run", "--out", str(out), "--base", base, "--arm", arm,
           "--seed", str(seed), "--episodes", str(pp["ep"]), "--val-episodes", str(pp["val"]),
           "--practice", str(root / "items" / "ob_practice.jsonl"), "--eval-roles", eval_roles]
    if FETCH_RECORD:
        cmd += ["--fetch-record", FETCH_RECORD]
    if base_only:
        cmd += ["--base-only"]
    if eval_roles != "none":
        cmd += ["--eval", str(root / "items" / "ob_eval.jsonl")]
    if not keep:
        cmd += ["--no-keep-adapter"]
    return cmd


def one_run(cmd: list[str], out: Path, log) -> tuple[bool, float, bool]:
    """Run once; one in-place retry (infrastructure: a crash, never a gate). Returns (ok, seconds, was_full)."""
    if (out / "DONE").exists():
        return True, 0.0, False
    full = not (out / "adapter_final").exists()
    t0 = time.time()
    for attempt in (1, 2):
        rc = subprocess.call(cmd, stdin=subprocess.DEVNULL)
        if rc == 0 and (out / "DONE").exists():
            return True, time.time() - t0, full and attempt == 1
        log(f"run {out} exit {rc} (attempt {attempt})")
    return False, time.time() - t0, False


def competence_of(run_dir: Path, tag: str = "final") -> dict:
    from wf.research.ob import analysis as A
    practice = [json.loads(l) for l in open(run_dir.parents[2] / "items" / "ob_practice.jsonl")] \
        if (run_dir.parents[2] / "items").exists() else None
    sc = A.read_scores(run_dir / f"scores_{tag}_practice.jsonl")
    return A.competence(practice, sc)


def smoke_gate(root: Path, dirs: list[Path]) -> dict:
    """Technical checks on every smoke run, and competence (neutral line, practice items) in at least one of them."""
    res, fails = {"runs": {}}, []
    for d in dirs:
        r = {"done": (d / "DONE").exists()}
        if r["done"]:
            tm = json.load(open(d / "train_meta.json")); rm = json.load(open(d / "run_meta.json"))
            sc = [json.loads(l) for l in open(d / "scores_final_practice.jsonl")]
            r.update({"n_truncated": tm["n_truncated"], "straddle_tokens_train": tm["straddle_tokens"],
                      "max_tokens": tm["max_tokens"], "straddle_scores": int(sum(x["straddle"] for x in sc)),
                      "roles": sorted({x["role"] for x in sc}), "sec_per_step": rm.get("sec_per_step"),
                      "peak_mem_gb": rm.get("peak_mem_gb"), "run_sec": rm.get("run_sec"),
                      "competence": competence_of(d)})
            if r["n_truncated"] or r["straddle_tokens_train"] or r["straddle_scores"]:
                fails.append(f"{d.name}: truncation or straddling")
            if r["roles"] != ["neutral"]:
                fails.append(f"{d.name}: a non-neutral row exists (not contrast-blind)")
        else:
            fails.append(f"{d.name}: not finished")
        res["runs"][d.name] = r
    n_comp = sum(1 for r in res["runs"].values() if r.get("competence", {}).get("competent"))
    res["competent_runs"] = n_comp
    if n_comp < 1:
        fails.append("no smoke run is competent (recipe D3 on this format)")
    res["fails"], res["pass"] = fails, not fails
    times = [r["run_sec"] for r in res["runs"].values() if r.get("run_sec")]
    res["est_run_sec"] = max(times) if times else None
    # a main run also scores the evaluation items (three lines at the end; U and N0 at two checkpoints): add that
    # scoring time, extrapolated per prompt from the smoke's final practice scoring (neutral line only)
    try:
        practice = [json.loads(l) for l in open(root / "items" / "ob_practice.jsonl")]
        evalp = [json.loads(l) for l in open(root / "items" / "ob_eval.jsonl")]
        per_prompt = max(json.load(open(d / "run_meta.json"))["final_score_sec"] / len(practice)
                         for d in dirs if (d / "run_meta.json").exists())
        extra = 3 * len(evalp) + 2 * 3 * sum(p["set"] in C.CKPT_SETS for p in evalp)
        res["est_run_sec_main"] = res["est_run_sec"] + per_prompt * extra if res["est_run_sec"] else None
    except (OSError, ValueError, KeyError):
        res["est_run_sec_main"] = None
    return res


def platform_gate(runs: Path, seeds: list[int]) -> dict:
    """After the first two seeds: at least 3 of the 4 runs of the uncoupled arms S and R are competent."""
    comp = {}
    for s in seeds:
        for a in ("S", "R"):
            d = runs / a / f"seed{s}"
            comp[f"{a}/{s}"] = competence_of(d)["competent"] if (d / "DONE").exists() else None
    if any(v is None for v in comp.values()):
        return {"complete": False, "runs": comp, "pass": False}
    n = sum(comp.values())
    return {"complete": True, "runs": comp, "n_competent": n, "pass": n >= 3}


def log_to(path: Path):
    def log(msg: str):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(path, "a") as f:
            f.write(line + "\n")
    return log


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("cpu-gate", "smoke", "main"))
    ap.add_argument("--root", required=True)
    ap.add_argument("--base", default="")
    ap.add_argument("--end-epoch", type=int, default=0)
    ap.add_argument("--hashes", default="notes/research/OB_items.sha256")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(C.MAIN_SEEDS))
    ap.add_argument("--arms", default=",".join(C.MINIMAL_ARMS))
    ap.add_argument("--max-seeds", type=int, default=8)
    ap.add_argument("--est-run-sec", type=int, default=C.EST_RUN_SEC)
    ap.add_argument("--label", default="core", choices=("core", "mix"))
    ap.add_argument("--min-seeds", type=int, default=C.MIN_SEEDS)
    ap.add_argument("--fetch-record", default=None)
    a = ap.parse_args(argv)
    global FETCH_RECORD
    FETCH_RECORD = a.fetch_record
    root = Path(a.root)
    (root / "gates").mkdir(parents=True, exist_ok=True)
    arms = a.arms.split(",")
    if a.what == "cpu-gate":
        g = cpu_gate(root, Path(a.hashes), a.seeds[: a.max_seeds], arms)
        write_json_atomic(g, root / "gates" / "cpu_gate.json")
        print(json.dumps({"pass": g["pass"], "fails": g["fails"][:20]}))
        return 0 if g["pass"] else 4
    log = log_to(root / "logs" / f"{a.what}_driver.log")
    (root / "logs").mkdir(exist_ok=True)
    cg = root / "gates" / "cpu_gate.json"
    if not (cg.exists() and json.load(open(cg))["pass"]):
        log("the CPU gate has not passed: no training"); return 3
    if a.what == "smoke":
        dirs = []
        for s in SMOKE_SEEDS:
            out = root / "runs_smoke" / "S" / f"seed{s}"
            if s != SMOKE_SEEDS[0] and time.time() + 1.3 * smoke_est(dirs) > a.end_epoch:
                log(f"smoke seed {s} skipped: not enough time left"); break
            one_run(run_cmd(root, a.base, "S", s, out, "none", keep=False), out, log)
            dirs.append(out)
        g = smoke_gate(root, dirs)
        write_json_atomic(g, root / "gates" / "smoke_gate.json")
        log(f"smoke gate: {json.dumps({k: g[k] for k in ('pass', 'fails', 'competent_runs', 'est_run_sec')})}")
        return 0 if g["pass"] else 4
    # main (one job per label: "core" runs the arms of the minimal design, the base model and the platform gate;
    # "mix" runs the exploratory mixture arm on the same seeds)
    sg = root / "gates" / "smoke_gate.json"
    if not (sg.exists() and json.load(open(sg))["pass"]):
        log("the smoke gate has not passed: no main training"); return 3
    est = float(json.load(open(sg)).get("est_run_sec_main") or a.est_run_sec)
    runs = root / "runs"
    runs.mkdir(exist_ok=True)
    assigned_f = runs / f"ASSIGNED.{a.label}"
    assigned_f.touch()
    end_f = runs / f"MAIN_END.{a.label}"
    reason, fails, measured = "complete", 0, False
    gp = runs / "gate_platform.json"

    def platform_failed() -> bool:
        return gp.exists() and not json.load(open(gp))["pass"]

    def finish(why: str) -> int:
        write_json_atomic({"reason": why, "fails": fails, "end": time.strftime("%Y-%m-%dT%H:%M:%S"),
                           "assigned": assigned_f.read_text().split(), "label": a.label}, end_f)
        log(f"main loop ({a.label}) ended: {why}")
        return 0
    if platform_failed():
        return finish("platform gate failed earlier")
    seeds = a.seeds[: a.max_seeds]
    already = [int(x) for x in assigned_f.read_text().split()]
    need = max(0, a.min_seeds - len(already))
    if need and a.end_epoch - time.time() < need * len(arms) * est * 1.15 + 120 + (600 if a.label == "core" else 0):
        return finish(f"not started: the time left cannot fit the minimum of {a.min_seeds} seeds (review finding 1)")
    if a.label == "core" and not (runs / "BASE" / "DONE").exists():
        ok, _, _ = one_run(run_cmd(root, a.base, "S", seeds[0], runs / "BASE", "all", keep=False, base_only=True),
                           runs / "BASE", log)
        log(f"base model scored: {ok}")
    for s in seeds:
        if platform_failed():
            reason = "platform gate failed (core job)"; break
        assigned = [int(x) for x in assigned_f.read_text().split()]
        if s not in assigned:
            left = a.end_epoch - time.time()
            if left < len(arms) * est * 1.15 + 120:
                log(f"time budget: {left:.0f}s left, seed {s} needs about {len(arms) * est:.0f}s: stopping")
                reason = "time budget"; break
            with open(assigned_f, "a") as f:
                f.write(f"{s}\n")
        log(f"== seed {s}")
        for arm in arms:
            out = runs / arm / f"seed{s}"
            ok, sec, full = one_run(run_cmd(root, a.base, arm, s, out, "all", keep=True), out, log)
            if ok and full:
                est = sec if not measured else max(est, sec)
                measured = True
            if not ok:
                fails += 1
                log(f"FAILED {arm} seed {s}")
        if fails >= 3:
            reason = "three failed runs"; break
        assigned = [int(x) for x in assigned_f.read_text().split()]
        if a.label == "core" and len(assigned) >= 2 and not gp.exists() and s == assigned[1]:
            g = platform_gate(runs, assigned[:2])
            if g["complete"]:
                write_json_atomic(g, gp)
            if not g["pass"]:
                reason = "platform gate" if g["complete"] else "platform gate incomplete"
                log(f"{reason}: {json.dumps(g)}"); break
    return finish(reason)


def smoke_est(dirs: list[Path]) -> float:
    for d in dirs:
        rm = d / "run_meta.json"
        if rm.exists():
            return float(json.load(open(rm)).get("run_sec") or C.EST_RUN_SEC)
    return float(C.EST_RUN_SEC)


if __name__ == "__main__":
    raise SystemExit(main())
