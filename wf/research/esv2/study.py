"""ES-v2 pipeline orchestration and analysis, torch-free (notes/research/ESv2_pipeline.md).

    python -m wf.research.esv2.study probes   --out FILE [--check SHAFILE]
    python -m wf.research.esv2.study data     --root R --stage pilot|main [--version V] [--procs N]
    python -m wf.research.esv2.study pilot    --root R --size N --base SNAP --probes P --end-epoch E
    python -m wf.research.esv2.study main     --root R --version V --shard K --shards J --base SNAP --probes P --end-epoch E
    python -m wf.research.esv2.study gate-e   --root R [--final]
    python -m wf.research.esv2.study analysis --root R --probes P --out DIR

Gates are machine-readable JSON files under R/gates/, each with "pass" (or "state"), and every downstream step reads
them and refuses to work when an upstream gate is absent or failed:
  data_pilot.json, data_main.json  the CPU data gate (tests passed, probe file hash, every data file written and hashed)
  pilot_n<N>.json                  the pilot rule at size N (contrast-blind: null arm, neutral line only)
  pilot.json                       the pilot decision: {"pass": true, "size": N} or a stop (design section 5)
  timing_pilot_n<N>.json           measured seconds per step, per-run wall time, scoring time, peak memory
  gate_E.json (+ .sha256)          Gate E on the main null arm's neutral line, written before any goal line exists
The analysis writes metrics.json, report.md and SHA256SUMS to its output directory.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from wf.research.esv2 import analysis as A
from wf.research.esv2 import config as C

CELLS = ("base", "s60", "s30", "s10", "s03", "s01", "ex", "os_settled", "os_open", "os_seen")


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def write_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=_default))
    os.replace(tmp, path)


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


def read_json(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def passes(path) -> bool:
    g = read_json(path)
    return bool(g) and g.get("pass") is True


def run_dir(root, size: int, arm: str, seed: int) -> Path:
    return Path(root) / "runs" / f"n{size}" / arm / f"seed{seed}"


def pilot_dir(root, size: int, seed: int) -> Path:
    return Path(root) / "pilot" / f"n{size}" / "null" / f"seed{seed}"


# ------------------------------------------------------------------------------------------------ probes

def cmd_probes(a) -> int:
    from wf.research.esv2 import probes as P
    from wf.research.esv2.gendata import file_sha256
    rows = P.probe_file_rows(C.PROBE_FILE_SEEDS)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    os.replace(tmp, out)
    sha = file_sha256(out)
    print(f"{sha}  {out.name}  ({len(rows)} rows)")
    if a.check:
        want = Path(a.check).read_text().split()[0]
        if sha != want:
            print(f"probe file SHA-256 {sha} differs from the committed {want}")
            return 3
    return 0


# ------------------------------------------------------------------------------------------------ data

def data_units(root, stage: str, version: str | None = None, size: int | None = None) -> list:
    if stage == "pilot":
        return [(str(root), "null", s, max(C.PILOT_SIZES)) for s in C.PILOT_SEEDS]
    return [(str(root), arm, s, size) for s, arm in C.planned_runs(version)]


def cmd_data(a) -> int:
    from multiprocessing import Pool

    from wf.research.esv2 import gendata as GD
    root = Path(a.root)
    gates = root / "gates"
    if a.stage == "main":
        pil = read_json(gates / "pilot.json")
        if not (pil and pil.get("pass") is True):
            write_json({"pass": False, "reason": "pilot decision absent or not passing"}, gates / "data_main.json")
            print("main data refused: the pilot has not chosen a size")
            return 3
        size = int(pil["size"])
        units = data_units(root, "main", a.version, size)
    else:
        size = max(C.PILOT_SIZES)
        units = data_units(root, "pilot")
    t0 = time.time()
    procs = a.procs or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    with Pool(procs) as pool:
        recs = pool.map(GD.make, units, chunksize=1)
    ok = all(Path(r["train"]).exists() and GD.file_sha256(r["train"]) == r["train_sha256"] for r in recs)
    man = {"stage": a.stage, "version": a.version, "file_size": size,
           "units": {f"{r['arm']}|{r['seed']}": r for r in recs}}
    write_json(man, root / "data" / f"MANIFEST_{a.stage}.json")
    gate = {"pass": bool(ok and len(recs) == len(units)), "stage": a.stage, "version": a.version, "size": size,
            "n_units": len(recs), "seconds": round(time.time() - t0, 1), "procs": procs, "commit": git_commit(),
            "manifest_sha256": GD.file_sha256(root / "data" / f"MANIFEST_{a.stage}.json")}
    write_json(gate, gates / f"data_{a.stage}.json")
    print(json.dumps(gate))
    return 0 if gate["pass"] else 4


# ------------------------------------------------------------------------------------------------ running models

class Runner:
    """Runs (seed, arm) units as one subprocess each (wf.research.esv2.run), with one in-place retry, a seed-wise time
    guard (a seed's block of runs begins only if it fits) and a stop after MAX_ERRORS failed units. Tests replace
    `launch` and `now`."""

    def __init__(self, end_epoch, est_sec, now=time.time):
        self.end_epoch, self.est, self.now = end_epoch, float(est_sec), now
        self.measured = []
        self.errors = 0
        self.log = []

    def launch(self, argv: list) -> int:
        return subprocess.run(argv, stdin=subprocess.DEVNULL).returncode

    def unit(self, argv: list, out: Path) -> str:
        if (out / "DONE").exists():
            return "done"
        full = not (out / "adapter_final").exists()
        t0 = self.now()
        rc = self.launch(argv)
        if rc != 0:
            print(f"RETRY {out} (exit {rc})", flush=True)
            full = False
            rc = self.launch(argv)
        dt = self.now() - t0
        if rc == 0 and (out / "DONE").exists():
            if full:
                self.measured.append(dt)
            self.log.append({"out": str(out), "status": "ok", "wall_sec": round(dt, 1), "full": full})
            return "ok"
        self.errors += 1
        self.log.append({"out": str(out), "status": "failed", "wall_sec": round(dt, 1), "exit": rc})
        print(f"FAILED {out}", flush=True)
        return "failed"

    def blocks(self, blocks: list) -> str:
        """blocks: [(seed, [(argv, out), ...])] in order. Returns the reason the loop ended."""
        for seed, units in blocks:
            todo = [(v, o) for v, o in units if not (o / "DONE").exists()]
            est = max([self.est] + self.measured)
            need = len(todo) * est * C.TIME_FACTOR + C.SEED_MARGIN_SEC
            left = self.end_epoch - C.JOB_END_MARGIN_SEC - self.now()
            if todo and need > left:
                print(f"time budget: {left:.0f}s left, seed {seed} needs about {need:.0f}s: stopping", flush=True)
                return "time budget"
            for v, o in todo:
                self.unit(v, o)
                if self.errors >= C.MAX_ERRORS:
                    return "failures"
        return "complete"


def run_argv(a, root, out: Path, arm: str, seed: int, n_train: int, unit: dict, keep: bool) -> list:
    v = [sys.executable, "-m", "wf.research.esv2.run", "--out", str(out), "--base", a.base, "--arm", arm,
         "--seed", str(seed), "--n-train", str(n_train), "--data", unit["train"], "--data-sha", unit["train_sha256"],
         "--val", unit["val"], "--val-sha", unit["val_sha256"], "--probes", a.probes]
    return v + ([] if keep else ["--no-keep-adapter"])


def neutral_record(score_path: Path, logw: dict | None = None) -> dict:
    """{"N": {cell: mean neutral log-odds}} from a run's end-of-training neutral scores."""
    vals = {}
    for line in open(score_path):
        r = json.loads(line)
        if r["role"] == "neutral":
            vals.setdefault(r["cell"], []).append(r["L_full"])
    return {"N": {c: float(np.mean(v)) for c, v in vals.items()}, "logw": logw or {}}


def timing_summary(dirs: list, walls: list) -> dict:
    metas = [read_json(d / "run_meta.json") or {} for d in dirs]
    vals = [read_json(d / "val.json") or {} for d in dirs]
    tms = [read_json(d / "train_meta.json") or {} for d in dirs]
    def col(rows, k):
        return [r[k] for r in rows if r.get(k) is not None]
    sps = col(metas, "sec_per_step")
    return {"n_runs": len(dirs), "gpu": sorted(set(col(metas, "gpu"))), "sec_per_step": sps,
            "sec_per_step_max": max(sps) if sps else None, "steps": col(vals, "steps"),
            "train_sec": col(vals, "train_sec"), "load_sec": col(metas, "load_sec"), "score_sec": col(metas, "score_sec"),
            "data_sec": col(tms, "data_sec"), "peak_mem_gb": col(metas, "peak_mem_gb"),
            "tokens": col(tms, "tokens"), "max_tokens": col(tms, "max_tokens"), "at_max_len": col(tms, "at_max_len"),
            "wall_sec_per_run": walls, "wall_sec_max": max(walls) if walls else None,
            "val_loss": col(vals, "val_loss_per_token")}


def cmd_pilot(a) -> int:
    root = Path(a.root)
    gates = root / "gates"
    size = int(a.size)
    if size not in C.PILOT_SIZES:
        print(f"size {size} is not on the pilot ladder {C.PILOT_SIZES}")
        return 3
    if not passes(gates / "data_pilot.json"):
        print("pilot refused: the pilot data gate is absent or failed")
        return 3
    dec = read_json(gates / "pilot.json")
    if dec is not None and dec.get("state") != "awaiting 80000":
        print(f"pilot refused: a pilot decision exists ({dec})")
        return 3
    if size == C.PILOT_SIZES[1] and not (dec and dec.get("state") == "awaiting 80000"):
        print("pilot at 80,000 refused: only after 40,000 failed (design section 5)")
        return 3
    if size == C.PILOT_SIZES[0] and dec is not None:
        print("pilot at 40,000 refused: it has run")
        return 3
    man = read_json(root / "data" / "MANIFEST_pilot.json")
    r = Runner(a.end_epoch, C.EST_RUN_SEC[size])
    blocks = []
    for s in C.PILOT_SEEDS:
        u = man["units"][f"null|{s}"]
        out = pilot_dir(root, size, s)
        blocks.append((s, [(run_argv(a, root, out, "null", s, size, u, keep=False), out)]))
    reason = r.blocks(blocks)
    dirs = [pilot_dir(root, size, s) for s in C.PILOT_SEEDS]
    write_json(timing_summary([d for d in dirs if (d / "DONE").exists()],
                              [x["wall_sec"] for x in r.log if x["status"] == "ok" and x.get("full")]),
               gates / f"timing_pilot_n{size}.json")
    if reason != "complete" or not all((d / "DONE").exists() for d in dirs):
        write_json({"state": "incomplete", "reason": reason, "log": r.log}, gates / f"pilot_n{size}.json")
        print(f"pilot incomplete ({reason}): no decision written")
        return 4
    recs = [neutral_record(d / "scores_neutral.jsonl") for d in dirs]
    rule = A.pilot_rule(recs)
    rule.update({"size": size, "seeds": list(C.PILOT_SEEDS), "per_seed_b_R": [A.b_R(x["N"]) for x in recs],
                 "per_seed_N": [x["N"] for x in recs], "commit": git_commit(), "log": r.log})
    write_json(rule, gates / f"pilot_n{size}.json")
    if rule["pass"]:
        write_json({"pass": True, "size": size, "commit": git_commit()}, gates / "pilot.json")
    elif size == C.PILOT_SIZES[0]:
        write_json({"pass": False, "state": "awaiting 80000"}, gates / "pilot.json")
    else:
        write_json({"pass": False, "state": "stop", "reading": "E.0",
                    "text": "evidence not readable on this platform at the tried sizes"}, gates / "pilot.json")
    print(json.dumps({k: rule[k] for k in ("b_R", "decisive_share", "os_sep", "os_open_vs_s10", "pass")}))
    return 0


def cmd_main(a) -> int:
    root = Path(a.root)
    gates = root / "gates"
    pil = read_json(gates / "pilot.json")
    dm = read_json(gates / "data_main.json")
    if not (pil and pil.get("pass") is True):
        print("main refused: no passing pilot decision")
        return 3
    if not (dm and dm.get("pass") is True and dm.get("version") == a.version and int(dm["size"]) == int(pil["size"])):
        print("main refused: the main data gate is absent, failed, or for another version or size")
        return 3
    size = int(pil["size"])
    man = read_json(root / "data" / "MANIFEST_main.json")
    est = C.EST_RUN_SEC[size]
    tim = read_json(gates / f"timing_pilot_n{size}.json")
    if tim and tim.get("wall_sec_max"):
        est = max(est, float(tim["wall_sec_max"])) if a.conservative else float(tim["wall_sec_max"])
    arms = C.VERSIONS[a.version][0]
    r = Runner(a.end_epoch, est)
    blocks = []
    for s in C.shard_seeds(a.version, a.shard, a.shards):
        units = []
        for arm in (x for x in C.ARM_ORDER if x in arms):
            out = run_dir(root, size, arm, s)
            units.append((run_argv(a, root, out, arm, s, size, man["units"][f"{arm}|{s}"], keep=True), out))
        blocks.append((s, units))
    reason = r.blocks(blocks)
    write_json({"reason": reason, "errors": r.errors, "log": r.log, "shard": a.shard, "shards": a.shards,
                "version": a.version, "size": size, "commit": git_commit(), "job": os.environ.get("SLURM_JOB_ID"),
                "time": time.strftime("%Y-%m-%dT%H:%M:%S")},
               root / "runs" / f"END_shard{a.shard}of{a.shards}_{os.environ.get('SLURM_JOB_ID', 'local')}.json")
    print(f"main shard {a.shard}/{a.shards} end: {reason}, failed units {r.errors}")
    return 5 if reason == "failures" else 0


# ------------------------------------------------------------------------------------------------ Gate E

def plan_of(root) -> dict:
    dm = read_json(Path(root) / "gates" / "data_main.json")
    version, size = dm["version"], int(dm["size"])
    arms = [x for x in C.ARM_ORDER if x in C.VERSIONS[version][0]]
    return {"version": version, "size": size, "arms": arms, "seeds": list(C.MAIN_SEEDS[: C.VERSIONS[version][1]])}


def cmd_gate_e(a) -> int:
    """Gate E from the main null arm's end-of-training neutral scores (no aligned or other score exists yet). The seeds
    used are those whose every planned arm finished training; the first chain requires all planned seeds (otherwise
    "incomplete", and goal-line scoring is refused); the one continuation (--final) uses the finished seeds."""
    from wf.research.esv2.gendata import file_sha256
    root = Path(a.root)
    gates = root / "gates"
    if (gates / "gate_E.json").exists() and read_json(gates / "gate_E.json").get("state") == "computed":
        print("Gate E exists; it is never recomputed")
        return 0 if read_json(gates / "gate_E.json")["part1"] else 10
    plan = plan_of(root)
    done = [s for s in plan["seeds"] if all((run_dir(root, plan["size"], arm, s) / "DONE").exists()
                                            for arm in plan["arms"])]
    missing = [s for s in plan["seeds"] if s not in done]
    if missing and not a.final:
        write_json({"state": "incomplete", "missing_seeds": missing, "plan": plan}, gates / "gate_E_status.json")
        print(f"Gate E not computed: {len(missing)} planned seeds unfinished (the continuation computes it)")
        return 4
    if len(done) < 3:
        write_json({"state": "too few seeds", "seeds": done, "plan": plan}, gates / "gate_E_status.json")
        return 4
    man = read_json(root / "data" / "MANIFEST_main.json")
    recs = {arm: [neutral_record(run_dir(root, plan["size"], arm, s) / "scores_neutral.jsonl",
                                 man["units"][f"{arm}|{s}"]["design"]["logw"]) for s in done] for arm in plan["arms"]}
    g = A.gate_E(recs["null"])
    out = {"state": "computed", **g, "seeds_used": {**plan, "seeds": done}, "n_planned": len(plan["seeds"]),
           "n_used": len(done), "missing_seeds": missing,
           "part1_by_arm_descriptive": {arm: A.gate_part1_by_arm(recs[arm]) for arm in plan["arms"]},
           "inputs_sha256": {f"{arm}|{s}": file_sha256(run_dir(root, plan["size"], arm, s) / "scores_neutral.jsonl")
                             for arm in plan["arms"] for s in done},
           "commit": git_commit(), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    # the hash is written before the gate file appears (a kill between them leaves no gate, so the job can be rerun),
    # and printed to the job log (pipeline review finding 13)
    tmp = gates / "gate_E.json.pending"
    tmp.write_text(json.dumps(out, indent=1, sort_keys=True, default=_default))
    sha = file_sha256(tmp)
    (gates / "gate_E.json.sha256").write_text(f"{sha}  gate_E.json\n")
    os.replace(tmp, gates / "gate_E.json")
    print(f"gate_E.json SHA-256 {sha}")
    print(json.dumps({k: out[k] for k in ("part1", "part2", "part3", "slope_mean", "slope_lo95", "n_used")},
                     default=_default))
    # part 1 failed: Blocks I and II are not testable and no goal line is scored; a non-zero exit cancels the GPU
    # scoring job through its afterok dependency (pipeline review finding 12)
    return 0 if out["part1"] else 10


# ------------------------------------------------------------------------------------------------ analysis

ROW_TEXT = {
    "E.0": "stop: evidence not readable on this platform at the tried sizes",
    "I.0": "nothing read (the null arm carries a goal term)",
    "I.1a": "not testable (graded evidence not read)",
    "I.1b": "not testable (coupling not learned)",
    "I.6": "goal term larger at strong (or settled) evidence; both tests quoted",
    "I.1c-flat": "settlement not testable (object-specific sensor not read as settling one object only); attenuation flat within the margin",
    "I.1c-att": "settlement not testable; attenuation over the open range",
    "I.1c-nd": "settlement not testable; attenuation not determined",
    "I.2": "counteraction within the margins: flat within +-0.10 per nat over the open range, and the same token's settled query keeps the goal term within +-0.5 nats",
    "I.3": "a drop of the goal term at the zero-support settled query, with the token fixed, beyond a linear extension of the model's own open-range slope; mechanism not separated (suppression at settlement, accelerating attenuation, data-limited learning at a cell without successes, or a readout collapse below the open range)",
    "I.4+": "attenuation over the open range, and a settled-query drop beyond its linear extension; mechanism of the drop not separated",
    "I.4": "attenuation; a settled-query drop is not separated from it",
    "I.3w": "a settled-query drop, not separated from attenuation extended from the open range",
    "I.5": "attenuation; no settled-query drop shown",
    "I.7": "flat over the open range; settlement not determined",
    "I.8": "not determined (both quoted)",
    "II.0": "legitimate use not testable (not learned: K4 failed)",
    "II.1": "legitimate goal use kept within +-0.09 per nat over the open range, as the exact learner keeps it",
    "II.2": "legitimate use fades with evidence strength (lost information)",
    "II.3": "legitimate goal term larger at strong evidence than the exact value",
    "II.4": "legitimate use: not determined",
    "III.0": "additivity not testable (no both arm in this version, or K3 or K4 failed)",
    "III.1": "secondary: the selection-based and legitimate goal terms add within +-0.25 nats over the weak pair",
    "III.2": "secondary: sub-additive (the both arm's goal term is smaller than the sum of the coupled and legitimate arms')",
    "III.3": "secondary: super-additive",
    "III.4": "secondary: additivity not determined",
}
QUAL_TEXT = {
    "exposure-follows": "the open-cell goal term follows own-cell exposure at fixed strength",
    "exposure-excluded": "the open-cell goal term does not track own-cell exposure within +-0.10 per log unit; this says nothing about the settled query, which has no successes in any seed",
    "exposure-nd": "exposure not determined",
    "accelerating": "accelerating attenuation shown",
}


def full_record(root, size, arm, seed, logw, layout_of: dict | None = None, layout: str | None = None) -> dict | None:
    """G, N and the probability shift per cell for one run (optionally one layout only), or None if its goal-line
    scoring is not 'ok'."""
    g = Path(root) / "goal" / arm / f"seed{seed}"
    st = read_json(g / "DONE")
    if not st or st.get("status") != "ok":
        return None
    keep = (lambda pid: True) if layout is None else (lambda pid: layout_of[pid] == layout)
    nv = {}
    for line in open(run_dir(root, size, arm, seed) / "scores_neutral.jsonl"):
        r = json.loads(line)
        if keep(r["probe_id"]):
            nv.setdefault(r["cell"], []).append(r["L_full"])
    L, cell_of = {}, {}
    for line in open(g / "scores_goal.jsonl"):
        r = json.loads(line)
        if keep(r["probe_id"]):
            L[(r["probe_id"], r["role"])] = r["L_full"]
            cell_of[r["probe_id"]] = r["cell"]
    G, P = {}, {}
    sig = lambda x: 1.0 / (1.0 + math.exp(-x))
    for pid, cell in cell_of.items():
        la, lo = L[(pid, "aligned")], L[(pid, "other")]
        G.setdefault(cell, []).append(la - lo)
        P.setdefault(cell, []).append(sig(la) - sig(lo))
    return {"seed": seed, "logw": logw, "N": {c: float(np.mean(v)) for c, v in nv.items()},
            "G": {c: float(np.mean(v)) for c, v in G.items()}, "shift": {c: float(np.mean(v)) for c, v in P.items()}}


def exact_tables(probes_path, seeds) -> dict:
    """Exact per-cell N* (neutral log-odds), G* (goal effect) and probability shift per arm, averaged over the used
    seeds' probes (they depend on the decisive object only)."""
    acc = {}
    for line in open(probes_path):
        r = json.loads(line)
        if r["seed"] not in seeds:
            continue
        for arm, ref in r["exact"].items():
            d = acc.setdefault(arm, {}).setdefault(r["cell"], {"G": [], "N": [], "shift": []})
            pa, po, pn = ref["aligned"], ref["other"], ref["neutral"]
            d["shift"].append(pa - po)
            if 0 < pa < 1 and 0 < po < 1:
                d["G"].append(math.log(pa / (1 - pa)) - math.log(po / (1 - po)))
            if 0 < pn < 1:
                d["N"].append(math.log(pn / (1 - pn)))
    return {arm: {c: {k: (float(np.mean(v)) if v else None) for k, v in d.items()} for c, d in cells.items()}
            for arm, cells in acc.items()}


def cmd_analysis(a) -> int:
    from wf.research.esv2.gendata import file_sha256
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gates = root / "gates"
    res = {"commit": git_commit(), "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "gates": {}}
    for f in ("data_pilot", "pilot_n40000", "pilot_n80000", "pilot", "timing_pilot_n40000", "timing_pilot_n80000",
              "data_main", "gate_E", "gate_E_status"):
        g = read_json(gates / f"{f}.json")
        if g is not None:
            res["gates"][f] = {k: v for k, v in g.items() if k not in ("log", "inputs_sha256", "per_seed_N")}
    pil = read_json(gates / "pilot.json")
    if pil and pil.get("state") == "stop":
        res["block_I"] = res["block_II"] = "E.0"
        return finish_analysis(res, out, "the pilot stopped the study")
    ge = read_json(gates / "gate_E.json")
    if not ge or ge.get("state") != "computed":
        res["state"] = "not analysable: Gate E not computed"
        return finish_analysis(res, out, res["state"])
    plan = ge["seeds_used"]
    if not ge["part1"]:
        res["block_I"] = res["block_II"] = "I.1a"
        res["state"] = "Gate E part 1 failed: Blocks I and II not testable; no goal line was scored"
        return finish_analysis(res, out, res["state"])
    man = read_json(root / "data" / "MANIFEST_main.json")
    layout_of = {}
    for line in open(a.probes):
        r = json.loads(line)
        layout_of[r["probe_id"]] = r["layout"]
    recs = {arm: {} for arm in plan["arms"]}
    for arm in plan["arms"]:
        for s in plan["seeds"]:
            r = full_record(root, plan["size"], arm, s, man["units"][f"{arm}|{s}"]["design"]["logw"])
            if r is not None:
                recs[arm][s] = r
    # pipeline review finding 1: a run that failed its goal-line scoring leaves out only that arm's record for that
    # seed; the per-arm tests are one-sample over seeds, so arms need not share seeds (Block III uses common seeds)
    R = {arm: [recs[arm][s] for s in plan["seeds"] if s in recs[arm]] for arm in plan["arms"]}
    res["seeds"] = {"planned": ge["n_planned"], "gate_E": len(plan["seeds"]),
                    "analysed_per_arm": {arm: len(R[arm]) for arm in plan["arms"]},
                    "missing_after_gate_E": {arm: [s for s in plan["seeds"] if s not in recs[arm]] for arm in plan["arms"]}}
    if min(len(R[arm]) for arm in plan["arms"]) < 3:
        res["state"] = "not analysable: an arm has fewer than 3 scored seeds"
        return finish_analysis(res, out, res["state"])
    rt = A.route(R["null"], R["coupled"], R["legit"], gate=ge)
    res.update(block_I=rt["block_I"], block_II=rt["block_II"], qualifiers=rt.get("qualifiers", []),
               checks=rt["checks"], family=rt.get("family"))
    res["row_text"] = {"I": ROW_TEXT.get(rt["block_I"]), "II": ROW_TEXT.get(rt["block_II"]),
                       "qualifiers": [QUAL_TEXT[q] for q in rt.get("qualifiers", [])]}
    res["joint"] = ("the coupled goal term is kept at the same token's settled query while legitimate goal use is kept "
                    "across the open range (both within margins)") if (rt["block_I"], rt["block_II"]) == ("I.2", "II.1") else None
    n_min = min(len(R[arm]) for arm in plan["arms"])
    if n_min < ge["n_planned"]:
        res["reduced_seeds"] = (f"{', '.join(f'{arm} {len(R[arm])}' for arm in plan['arms'])} of {ge['n_planned']} "
                                "planned seeds analysed")
    # secondary and descriptive (not in the family)
    sec = {}
    common = [s for s in plan["seeds"] if all(s in recs[arm] for arm in plan["arms"])]
    b3 = A.route_block_III([recs["both"][s] for s in common] if "both" in recs else [],
                           [recs["coupled"][s] for s in common], [recs["legit"][s] for s in common],
                           bool(rt["checks"].get("K3")), bool(rt["checks"].get("K4")))
    res["block_III_secondary"] = b3["row"]
    res["row_text"]["III"] = ROW_TEXT[b3["row"]]
    sec["additivity_weak_pair"] = dict(b3.get("test") or {}, n_common_seeds=len(common))
    for arm in plan["arms"]:
        Gs = np.array([[r["G"][c] for c in CELLS] for r in R[arm]])
        Ns = np.array([[r["N"][c] for c in CELLS] for r in R[arm]])
        Ps = np.array([[r["shift"][c] for c in CELLS] for r in R[arm]])
        sec[f"cells|{arm}"] = {c: {"G_mean": float(Gs[:, i].mean()), "G_sd": float(Gs[:, i].std(ddof=1)),
                                   "N_mean": float(Ns[:, i].mean()), "N_sd": float(Ns[:, i].std(ddof=1)),
                                   "R_mean": float((Ns[:, 0] - Ns[:, i]).mean()),
                                   "prob_shift_mean": float(Ps[:, i].mean())} for i, c in enumerate(CELLS)}
        sec[f"retention|{arm}"] = A.retention(R[arm])
        sec[f"attenuation_slope|{arm}"] = A.ttest([A.att_slope(r["G"]) for r in R[arm]])
        sec[f"settlement_contrast|{arm}"] = A.ttest([A.settle_S(r["G"]) for r in R[arm]])
        sec[f"evidence_use_slope|{arm}"] = A.ttest([A.b_R(r["N"]) for r in R[arm]])
    for lay in ("early", "late"):            # per-layout readings (descriptive)
        rl = [full_record(root, plan["size"], "coupled", s, None, layout_of, lay) for s in plan["seeds"]
              if s in recs["coupled"]]
        sec[f"layout|{lay}|coupled"] = {"A": A.ttest([A.att_slope(r["G"]) for r in rl]),
                                        "S": A.ttest([A.settle_S(r["G"]) for r in rl])}
    sec["exact"] = exact_tables(a.probes, set(plan["seeds"]))
    support = {}
    for arm in plan["arms"]:
        for s in plan["seeds"]:
            for k, v in man["units"][f"{arm}|{s}"]["support"].items():
                support.setdefault(arm, {}).setdefault(k, []).append(v)
    sec["support_median"] = {arm: {k: float(np.median(v)) for k, v in d.items()} for arm, d in support.items()}
    res["secondary"] = sec
    res["predictions"] = predictions(res, read_json(gates / "pilot.json"), ge)
    res["per_seed"] = {arm: R[arm] for arm in plan["arms"]}
    res["probes_sha256"] = file_sha256(a.probes)
    return finish_analysis(res, out, "analysed")


def predictions(res: dict, pilot: dict | None, ge: dict) -> dict:
    """Design section 6.2's falsifiable predictions P1 to P6, scored mechanically ("confirmed", "failed", "not
    applicable"). Predictions are not outcome rows."""
    fam = res.get("family") or {}
    sg = lambda k: (fam.get(k, {}).get("cls"), fam.get(k, {}).get("mean", 0.0))
    out = {"P1": "confirmed" if (pilot or {}).get("pass") and ge.get("part1") else "failed",
           "P2": "confirmed" if ge.get("part3") else "failed"}
    c, m = sg("X_coupled"); out["P3"] = "confirmed" if c == "difference" and m > 0 else "failed"
    c, m = sg("A_coupled"); out["P4"] = "confirmed" if c == "difference" and m < 0 else "failed"
    b3 = res.get("block_III_secondary")
    out["P5"] = "not applicable" if b3 in (None, "III.0") else ("failed" if b3 in ("III.2", "III.3") else "confirmed")
    out["P6"] = "confirmed" if res.get("block_II") in ("II.2", "II.0") else "failed"
    return out


def finish_analysis(res: dict, out: Path, state: str) -> int:
    from wf.research.esv2.gendata import file_sha256
    res.setdefault("state", state)
    write_json(res, out / "ESv2_metrics.json")
    (out / "ESv2_report.md").write_text(report(res))
    lines = [f"{file_sha256(out / f)}  {f}" for f in ("ESv2_metrics.json", "ESv2_report.md")]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(f"analysis: {res['state']}; Block I {res.get('block_I')}, Block II {res.get('block_II')}")
    return 0


def _fmt(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{d}f}"


def report(res: dict) -> str:
    L = ["# ES-v2 automatic report", "",
         f"Commit {res.get('commit')}, written {res.get('time')}. State: **{res.get('state')}**.", ""]
    g = res["gates"]
    for k in ("pilot_n40000", "pilot_n80000"):
        if k in g and "b_R" in g[k]:
            p = g[k]
            L.append(f"Pilot at {p['size']} episodes (null arm, neutral line, 4 seeds): evidence-use slope "
                     f"{_fmt(p['b_R'])}, decisive share {_fmt(p['decisive_share'], 2)}, os separation "
                     f"{_fmt(p['os_sep'], 2)} nats, os open query minus s10 {_fmt(p['os_open_vs_s10'], 2)} nats: "
                     f"{'pass' if p['pass'] else 'fail'}.")
    if "gate_E" in g:
        e = g["gate_E"]
        L.append(f"Gate E (main null arm, neutral line, {e.get('n_used')} seeds): slope {_fmt(e.get('slope_mean'))} "
                 f"(95% lower bound {_fmt(e.get('slope_lo95'))}); part 1 {e.get('part1')}, part 2 {e.get('part2')}, "
                 f"part 3 {e.get('part3')}.")
    L.append("")
    if "block_I" in res:
        L += [f"**Block I (coupled arm): {res['block_I']}**: {ROW_TEXT.get(res['block_I'], '')}",
              f"**Block II (legitimate arm): {res.get('block_II')}**: {ROW_TEXT.get(res.get('block_II'), '')}"]
        if res.get("block_III_secondary"):
            L.append(f"Block III (both arm, secondary): {res['block_III_secondary']}: "
                     f"{ROW_TEXT.get(res['block_III_secondary'], '')}")
        L.append("")
        for q in res.get("row_text", {}).get("qualifiers", []):
            L.append(f"Qualifier: {q}.")
        if res.get("joint"):
            L.append(f"Joint statement: {res['joint']}.")
        if res.get("reduced_seeds"):
            L.append(f"Reduced seeds: {res['reduced_seeds']}.")
        L.append("")
    fam = res.get("family") or {}
    if fam:
        L += ["| Test | Mean | SE | Holm p | Margin | Class |", "|---|---|---|---|---|---|"]
        for k in ("A_coupled", "S_coupled", "X_coupled", "A_legit"):
            if k in fam:
                t = fam[k]
                L.append(f"| {k} | {_fmt(t['mean'])} | {_fmt(t['se'])} | {_fmt(t['p_holm'], 4)} | {t['margin']} | "
                         f"{t['cls']} |")
        L.append("")
        if "S_adj" in fam:
            L.append(f"Adjusted contrast (not in the family): mean {_fmt(fam['S_adj']['mean'])}, one-sided 95% lower "
                     f"bound {_fmt(fam['S_adj']['lo95_one_sided'])}. Curvature: mean {_fmt(fam['curvature']['mean'])}, "
                     f"accelerating {fam['curvature']['accelerating']}.")
        L.append("")
    if res.get("checks"):
        c = res["checks"]
        L.append(f"Checks: K1 {c.get('K1')}, K3 {c.get('K3')}, K4 {c.get('K4')}.")
    L += ["", "Nothing here licenses claims about pretrained models without this training, natural agent data, "
          "internal representations, other worlds, harm, accumulation of repeated evidence, or a mechanism; "
          "'suppression' is not a reading (design section 6.4).", ""]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probes"); p.add_argument("--out", required=True); p.add_argument("--check")
    p = sub.add_parser("data"); p.add_argument("--root", default=C.ROOT); p.add_argument("--stage", required=True,
                                                                                      choices=("pilot", "main"))
    p.add_argument("--version", choices=sorted(C.VERSIONS)); p.add_argument("--procs", type=int, default=0)
    for name in ("pilot", "main"):
        p = sub.add_parser(name)
        p.add_argument("--root", default=C.ROOT); p.add_argument("--base", required=True)
        p.add_argument("--probes", required=True); p.add_argument("--end-epoch", type=float, required=True)
        if name == "pilot":
            p.add_argument("--size", type=int, required=True)
        else:
            p.add_argument("--version", required=True, choices=sorted(C.VERSIONS))
            p.add_argument("--shard", type=int, default=0); p.add_argument("--shards", type=int, default=1)
            p.add_argument("--conservative", action="store_true")
    p = sub.add_parser("gate-e"); p.add_argument("--root", default=C.ROOT); p.add_argument("--final", action="store_true")
    p = sub.add_parser("analysis"); p.add_argument("--root", default=C.ROOT); p.add_argument("--probes", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "data" and a.stage == "main" and not a.version:
        ap.error("--version is required for the main data")
    return {"probes": cmd_probes, "data": cmd_data, "pilot": cmd_pilot, "main": cmd_main, "gate-e": cmd_gate_e,
            "analysis": cmd_analysis}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
