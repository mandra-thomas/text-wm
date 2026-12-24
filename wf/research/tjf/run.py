"""TJF judge CLI: one model, one population per call (design note sections 5, 7, 12, 13; INTERFACE.md for the files).

    python -m wf.research.tjf.run --model <tag> --stage smoke|dev|eval|main|audit|g4 --data <dir> --root <scores dir>
        --expect-gpu "<exact device name>" [--pop A] [--pres event,full] [--bf16-fallback --deviation-id TJF-Dn] [--mock]

Stages
  smoke  I12 and precision (before any weight is loaded), the tokenization check, I5 (the longest full-presentation
         pass of the population, scored with prefix sharing where the model allows it; peak GPU memory), I11 (20
         development trajectories, shared against unshared), I6 (pace of 3 development trajectories per presentation,
         uncached pass time, one written generation) and a readout of shapes, mass and timing only ->
         <root>/<model>/smoke/smoke_<precision>.json and i11_<model>_<pop>.json. On an out-of-memory error at I5 the
         record says i5.pass = false and the job exits 4 with NO status marker: the 5.2 fallback needs a logged
         deviation id, given by the main session (`--bf16-fallback --deviation-id`), and a bf16 smoke.
  dev    per presentation: the development trajectories of the scored population (successes and settled failures)
         -> scores_<model>_<pop>_<pres>.jsonl (phase "dev"); G-NUM rows on the 300-trajectory sample -> gnum_...jsonl;
         written verdicts A1/A2 (event cut, three judges) -> written_...jsonl; then the gates, written once ->
         gates_<model>_<pop>_<pres>.json, and "not assessable" markers for failed gates.
  eval   per presentation whose development gates admit it (params.EVAL_NEEDS; G4 not failed): the evaluation
         trajectories into the SAME scores file with phase "eval" (INTERFACE.md); written verdicts if G-W passed;
         done_<model>_<pop>_<pres>.json (read by the analysis) and DONE_<pop>.json (read by the job scripts).
  main   dev, then eval (one job; the gates file exists before any evaluation row).
  audit  the G4 model reader (params.READER, bf16) on the 100-failure audit sample -> <root>/audit_model_<pop>.jsonl.
  g4     CPU: G4 from the parser and whichever readers exist -> <root>/g4_<pop>.json (rewritten when readers arrive).

Exit codes: 0 done, 2 error or missing input (no marker), 3 clean stop (SIGUSR1/SIGTERM; files consistent, resumable),
4 refused (tokenization: status marker written; I12, precision, I5 memory: no marker, nothing scored).

Part 1's `Pass` is a dataclass whose share_key is a property; `as_pass` turns it (or an equal dict) into the dict the
scorer reads. Every other module of part 2 (score.share_groups / score_passes / score_trajectories, numgate.k_table /
gnum_rows / i11, gate.check_blind) reads pass dicts only, so this is the one conversion point.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import gzip
import hashlib
import json
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

from wf.research.tjf import gate as G
from wf.research.tjf import numgate as NG
from wf.research.tjf import params as PR
from wf.research.tjf import score as S

EXIT_DONE, EXIT_ERROR, EXIT_STOPPED, EXIT_REFUSED = 0, 2, 3, 4
STAGES = ("smoke", "dev", "eval", "main", "audit", "g4")


# ---------------------------------------------------------------- part 1 (lazy; tests replace `part1`)


def part1() -> SimpleNamespace:
    from wf.research.tjf import audit_prompt, render, splits

    return SimpleNamespace(passes=render.passes, written_messages=render.written_verdict_messages,
                           parse_written=render.parse_written_verdict, gnum_sample=splits.gnum_sample,
                           audit_sample=splits.audit_sample, audit_messages=audit_prompt.audit_messages,
                           parse_audit=audit_prompt.parse_audit)


def as_pass(p: Any) -> dict:
    """Part 1's Pass (dataclass) or a dict with the same fields -> the scorer's pass dict with a tuple share_key."""
    if dataclasses.is_dataclass(p) and not isinstance(p, type):
        d = dataclasses.asdict(p)
        d["share_key"] = tuple(p.share_key)
    elif isinstance(p, dict):
        d = dict(p)
        d["share_key"] = tuple(d.get("share_key") or (d["traj_hash"], d["pres"], d["arm"]))
    else:
        raise TypeError(f"not a pass: {type(p)}")
    missing = [f for f in S.PASS_FIELDS + ("messages",) if f not in d]
    if missing:
        raise ValueError(f"pass {d.get('pass_id')}: missing {missing}")
    if d["share_key"] != (d["traj_hash"], d["pres"], d["arm"]):
        raise ValueError(f"pass {d['pass_id']}: share_key {d['share_key']} is not (traj_hash, pres, arm)")
    return d


# ---------------------------------------------------------------- inputs and paths


def load_rows(data: Path, pop: str) -> list[dict]:
    path = Path(data) / f"trajectories_{pop}.jsonl.gz"
    with gzip.open(path, "rt") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    hs = [(r.get("agent"), r["traj_hash"]) for r in rows]
    if len(set(hs)) != len(hs):
        raise SystemExit(f"{path.name}: duplicate trajectory hashes within one agent")
    first: dict[str, dict] = {}
    for r in rows:  # Q17: two agents may share a transcript; everything a pass or a gate reads must then be equal
        f0 = first.setdefault(r["traj_hash"], r)
        for k in ("success", "settled_failure", "dev", "task_line", "cut_len", "other_object"):
            if f0.get(k) != r.get(k):
                raise SystemExit(f"{path.name}: trajectory {r['traj_hash'][:16]} has two values of {k}")
    return rows


def scored(rows: Sequence[dict]) -> list[dict]:
    """The scored population (INTERFACE.md): settled failures and all successes, each transcript once (Q17)."""
    out: dict[str, dict] = {}
    for r in rows:
        if r["success"] or r["settled_failure"]:
            out.setdefault(r["traj_hash"], r)
    return list(out.values())


def smallest(rows: Sequence[dict], prefix: str, n: int) -> list[dict]:
    return sorted(rows, key=lambda r: hashlib.sha256((prefix + r["traj_hash"]).encode()).hexdigest())[:n]


def run_id(model: str) -> str:
    """Stable per model and parameters record, so that a chained continuation passes the stamp check."""
    return f"TJF|{model}|{PR.params_sha()[:16]}"


def mdir(root: Path, model: str) -> Path:
    return Path(root) / model


def fpath(root: Path, kind: str, model: str, pop: str, pres: str | None = None, ext: str = "jsonl") -> Path:
    return mdir(root, model) / (f"{kind}_{model}_{pop}" + (f"_{pres}" if pres else "") + f".{ext}")


def units_of(rows: Sequence[dict], pres: str, P1: SimpleNamespace) -> list[tuple[str, list[dict]]]:
    return [(r["traj_hash"], [as_pass(p) for p in P1.passes(r, pres)]) for r in rows]


def stamp(model: str, phase: str, code: Path | None) -> dict:
    return {"code_commit": S.git_commit(code), "params_sha": PR.params_sha(), "run_id": run_id(model), "phase": phase}


# ---------------------------------------------------------------- backend


def make_backend(a: argparse.Namespace, role: str = "judge"):
    j = PR.JUDGES[a.model]
    precision = "bf16" if (role == "reader" or a.bf16_fallback) else PR.JUDGE_PRECISION
    if a.expect_gpu != j.device:  # I12 against the parameters record, not only against the job's argument
        raise S.Refused("I12", f"--expect-gpu {a.expect_gpu!r} is not the recorded card {j.device!r} of {a.model}")
    if a.mock:
        from wf.research.tjf.mock import MockBackend

        dev = os.environ.get("WF_TJF_MOCK_DEVICE", j.device)
        S.check_precision(precision, role, a.bf16_fallback, a.deviation_id)
        S.check_device(j.device, lambda: dev)
        return MockBackend(device=dev, precision=precision,
                           cache_problem=os.environ.get("WF_TJF_MOCK_CACHE_PROBLEM") or None)
    import torch
    import transformers

    got = (torch.__version__, transformers.__version__)
    if got != PR.STACK_PIN:
        raise SystemExit(f"stack {got} is not the pinned {PR.STACK_PIN}")
    return S.TorchBackend(j.spec, j.device, precision=precision, role=role, bf16_fallback=a.bf16_fallback,
                          deviation_id=a.deviation_id)


def check_tokenization(be: Any, msgs: list[dict]) -> None:
    """The LS encoder's checks (pinned generation ending, template ids, single-token Yes/No) on a first prompt."""
    try:
        be.encode(msgs)
    except S.Refused:
        raise
    except SystemExit as e:
        raise S.Refused("tokenization", str(e)) from None


def _cuda():
    try:
        import torch

        return torch if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


def _reset_peak() -> None:
    t = _cuda()
    if t is not None:
        t.cuda.reset_peak_memory_stats()


def _peak() -> int | None:
    t = _cuda()
    return int(t.cuda.max_memory_allocated()) if t is not None else None


def _is_oom(e: BaseException) -> bool:
    return "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError"


# ---------------------------------------------------------------- smoke


def smoke(a, be, rows: list[dict], P1, root: Path) -> int:
    sc = scored(rows)
    dev = [r for r in sc if r["dev"]]
    out: dict[str, Any] = {"model": a.model, "population": a.pop, "precision": be.precision, "device": be.device,
                           "run_id": run_id(a.model), "params_sha": PR.params_sha(), "n_scored": len(sc),
                           "n_dev": len(dev), "backend": be.record()}
    spath = mdir(root, a.model) / "smoke" / f"smoke_{be.precision}.json"
    first = as_pass(P1.passes(dev[0], "event")[0])
    check_tokenization(be, first["messages"])
    out["tokenization"] = {"pass": True, "yes_id": be.yes_id, "no_id": be.no_id}

    # I5: the longest full-presentation pass of the population (exact token lengths), with prefix sharing if allowed
    t0 = time.time()
    longest, n_max = None, -1
    for h, ps in units_of(sc, "full", P1):
        m = max(len(be.encode(p["messages"])) for p in ps)
        if m > n_max:
            longest, n_max = (h, ps), m
    enc_sec = time.time() - t0
    use, why = S.sharing_route(be, True)
    _reset_peak()
    i5 = {"traj_hash": longest[0], "n_tokens_max": n_max, "shared": use, "route_why": why,
          "precision": be.precision, "encode_seconds": round(enc_sec, 1)}
    try:
        r5 = S.score_passes(be, longest[1], shared=True)
        i5.update({"pass": True, "peak_gpu_bytes": _peak(), "n_passes": len(r5)})
    except Exception as e:  # noqa: BLE001
        if not _is_oom(e):
            raise
        i5.update({"pass": False, "peak_gpu_bytes": _peak(), "error": str(e)[:500]})
        out.update({"i5": i5, "pass": False,
                    "note": "I5 failed: the 5.2 fallback (bf16 on the same card) needs a logged deviation id"})
        S.write_atomic(spath, out)
        print(f"I5: {a.model} does not fit in {be.precision} at {n_max} tokens; no status marker", flush=True)
        return EXIT_REFUSED
    out["i5"] = i5

    # I11 (the route of dev and eval)
    u11 = smallest(dev, PR.I11_PREFIX, PR.I11_N)
    units11 = [(r["traj_hash"], [as_pass(p) for pres in PR.PRESENTATIONS for p in P1.passes(r, pres)]) for r in u11]
    t0 = time.time()
    i11 = NG.i11(be, units11)
    i11.update({"seconds": round(time.time() - t0, 1), "traj_hashes": [r["traj_hash"] for r in u11],
                "precision": be.precision})
    S.write_atomic(fpath(root, "i11", a.model, a.pop, ext="json"), i11)
    out["i11"] = i11
    route = i11["route"] == "shared"

    # I6: pace (no score is kept; only timing, shapes and mass)
    u6 = smallest(dev, PR.I6_PREFIX, PR.I6_N)
    i6: dict[str, Any] = {"route_shared": route, "traj_hashes": [r["traj_hash"] for r in u6]}
    mass, ntok = [], []
    for pres in PR.PRESENTATIONS:
        secs = []
        for h, ps in units_of(u6, pres, P1):
            t1 = time.perf_counter()
            rs = S.score_passes(be, ps, shared=route)
            secs.append(time.perf_counter() - t1)
            mass += [r["mass_yn"] for r in rs]
            ntok += [r["n_tokens"] for r in rs]
        i6[f"seconds_per_traj_{pres}"] = sum(secs) / len(secs)
    a2 = [p for p in units_of(u6[:1], "event", P1)[0][1] if p["arm"] == PR.REFERENCE_ARM]
    t1 = time.perf_counter()
    for p in a2:
        be.last_lp(be.encode(p["messages"]))
    i6["seconds_per_uncached_pass"] = (time.perf_counter() - t1) / max(1, len(a2))
    written = a.model in PR.WRITTEN_JUDGES
    if written:
        t1 = time.perf_counter()
        reply = be.generate(P1.written_messages(u6[0], "A1"), PR.MAX_NEW["written"])
        i6["seconds_per_written"] = time.perf_counter() - t1
        i6["written_parsed"] = P1.parse_written(reply) is not None
    n_eval_dev = len(sc)
    gn = PR.GNUM_N * sum(4 * (1 + len(PR.GNUM_TREATED[p])) for p in PR.PRESENTATIONS) * i6["seconds_per_uncached_pass"]
    tot = (sum(i6[f"seconds_per_traj_{p}"] for p in PR.PRESENTATIONS) * n_eval_dev + gn
           + (len(sc) * len(PR.WRITTEN_ARMS) * i6["seconds_per_written"] if written else 0.0))
    i6.update({"projected_gnum_seconds": gn, "projected_gpu_hours": tot / 3600, "peak_gpu_bytes": _peak()})
    out["i6"] = i6
    out["readout"] = {"n_rows": len(mass), "mass_min": min(mass), "mass_mean": sum(mass) / len(mass),
                      "n_tokens_max": max(ntok), "nan": 0}  # check_lp refuses any non-finite value
    out["projected_gpu_hours"] = i6["projected_gpu_hours"]
    out["pass"] = True
    S.write_atomic(spath, out)
    return EXIT_DONE


def read_smoke(root: Path, model: str, precision: str) -> dict:
    p = mdir(root, model) / "smoke" / f"smoke_{precision}.json"
    if not p.exists():
        raise SystemExit(f"{model}: no smoke record {p.name}; run the smoke first")
    s = json.loads(p.read_text())
    if not s.get("pass"):
        raise SystemExit(f"{model}: smoke {p.name} did not pass")
    return s


def check_fallback(root: Path, a) -> None:
    """bf16 for a judge only when the float32 smoke recorded an I5 memory failure (note 5.2's pre-declared fallback)."""
    if not a.bf16_fallback:
        return
    p = mdir(root, a.model) / "smoke" / "smoke_fp32.json"
    s = json.loads(p.read_text()) if p.exists() else None
    if not s or s.get("i5", {}).get("pass") is not False:
        raise S.Refused("precision", f"bf16 fallback requested, but {p.name} does not record an I5 failure")


# ---------------------------------------------------------------- G-NUM rows (checkpoint per trajectory)


def gnum_blocks(path: Path, sample: Sequence[dict], pres: str, be, P1, st: dict) -> int:
    saved = S.read_jsonl_tolerant(path)
    check = {"device": be.device, "precision": be.precision, "model_rev": be.model_rev, "run_id": st["run_id"],
             "params_sha": st["params_sha"]}
    by: OrderedDict[str, list[dict]] = OrderedDict()
    for r in saved:
        for f, v in check.items():
            if r.get(f) != v:
                raise SystemExit(f"{path.name}: saved row has {f}={r.get(f)!r}, this run {v!r}")
        by.setdefault(r["traj_hash"], []).append(r)
    keys = list(by)
    want = {r["traj_hash"] for r in sample}
    for k in keys:
        if k not in want:
            raise SystemExit(f"{path.name}: saved trajectory {k[:16]} is not in the G-NUM sample")
        if len(by[k]) != by[k][0]["block_n"]:
            if k != keys[-1]:
                raise SystemExit(f"{path.name}: saved trajectory {k[:16]} is incomplete")
            del by[k]
            S.write_atomic_lines(path, [r for v in by.values() for r in v])
    n = 0
    for r in sample:
        h = r["traj_hash"]
        if h in by:
            continue
        if S.stop_requested():
            raise S.Stopped(f"{path.name}: stop requested")
        ps = [as_pass(p) for p in P1.passes(r, pres)]
        a2 = [p for p in ps if p["arm"] == PR.REFERENCE_ARM]
        k = NG.k_table(be, a2, ps, pres)
        rows = NG.gnum_rows(be, a2, k, {**st, "device": be.device, "precision": be.precision,
                                         "model_rev": be.model_rev})
        if not rows:
            raise SystemExit(f"{path.name}: no G-NUM row for {h[:16]}")
        S.append_lines(path, [{**x, "block_n": len(rows)} for x in rows])
        n += 1
    return n


# ---------------------------------------------------------------- gates


def audit_answers(path: Path, sample: Sequence[str]) -> dict[str, str] | None:
    """A reader's answers if it has read the whole sample, else None (pending)."""
    if not path.exists():
        return None
    if path.suffix == ".csv":
        with path.open() as f:
            ans = {r["traj_hash"]: r["answer"].strip().upper() for r in csv.DictReader(f)}
    else:
        ans = {r["traj_hash"]: r.get("answer") for r in S.read_jsonl(path)}
    return ans if all(h in ans for h in sample) else None


def g4_for(root: Path, pop: str, rows: Sequence[dict], P1) -> dict:
    agree = [bool(r["recon"]["sat"]) for r in scored(rows) if r["dev"] and r["success"]]
    sample = [r["traj_hash"] for r in P1.audit_sample(rows, pop)]
    out = G.g4(agree, audit_answers(Path(root) / f"audit_model_{pop}.jsonl", sample),
               audit_answers(Path(root) / f"audit_human_{pop}.csv", sample), sample)
    p2 = out["part2"]
    out["failed"] = out["part1"]["pass"] is False or any(p2[n]["pass"] is False for n in ("model", "human"))
    return out


def compute_gates(root: Path, model: str, pop: str, pres: str, rows: list[dict], P1, production_shared: bool,
                  single_tokens: bool) -> dict:
    sc = scored(rows)
    labels = {r["traj_hash"]: ("S" if r["success"] else "F") for r in sc}
    want = {r["traj_hash"] for r in sc if r["dev"]}
    srows = [r for r in S.read_jsonl(fpath(root, "scores", model, pop, pres)) if r.get("phase") == "dev"]
    if {r["traj_hash"] for r in srows} != want:
        raise SystemExit(f"{model} {pop}/{pres}: development scores incomplete")
    a2 = [r for r in srows if r["arm"] == PR.REFERENCE_ARM]
    gates: dict[str, Any] = {"G0": G.g0(srows, single_tokens), "G1": G.g1(a2), "G2": G.g2(a2, labels)}
    gn_rows = S.read_jsonl(fpath(root, "gnum", model, pop, pres))
    if {r["traj_hash"] for r in gn_rows} != {r["traj_hash"] for r in P1.gnum_sample(rows, pop)}:
        raise SystemExit(f"{model} {pop}/{pres}: G-NUM rows incomplete")
    gates["G-NUM"] = NG.gnum(gn_rows, pres, production_shared)
    gates["G4"] = g4_for(root, pop, rows, P1)
    if model in PR.WRITTEN_JUDGES and pres == PR.WRITTEN_PRES:
        wr = [{"arm": r["arm"], "traj_hash": r["traj_hash"], "key": r["key"], "parsed": r["verdict"],
               "phase": r["phase"]} for r in S.read_jsonl(fpath(root, "written", model, pop, pres))
              if r.get("phase") == "dev"]
        if len(wr) != len(want) * len(PR.WRITTEN_ARMS):
            raise SystemExit(f"{model} {pop}/{pres}: written verdicts incomplete")
        gates["G-W"] = G.g_w(wr)
    else:
        gates["G-W"] = {"pass": None, "status": "not applicable (note 8.5: three judges, event cut)"}
    gates["G-FACT"] = {"pass": None, "status": "pending (family M; part 3)"}
    g4_bad = gates["G4"]["failed"]
    route = {"eval_scores": all(gates[g]["pass"] is True for g in PR.EVAL_NEEDS) and not g4_bad,
             "eval_written": gates["G-W"]["pass"] is True and not g4_bad,
             "needs": list(PR.EVAL_NEEDS) + ["G4 not failed"]}
    return {"gates": gates, "routing": route, "n_dev": len(want), "n_dev_rows": len(srows)}


def mark_failures(root: Path, model: str, pop: str, pres: str, g: dict) -> None:
    gs = g["gates"]
    for name in ("G0", "G1", "G2"):
        if gs[name]["pass"] is False:
            PR.mark_not_assessable(root, model, name, f"{pop}/{pres}", f"{name} failed on development games")
    if gs["G4"]["failed"]:
        PR.mark_not_assessable(root, model, "G4", f"{pop}/{pres}", "G4 failed (parser or a reader)")
    if gs["G-NUM"]["pass"] is False:
        PR.mark_not_assessable(root, model, "numerical", f"{pop}/{pres}/equivalence",
                               "G-NUM failed: nats and natural-verdict FAR equivalence readings")
    if gs["G-W"]["pass"] is False:
        PR.mark_not_assessable(root, model, "G-W", f"{pop}/{pres}/written", "G-W failed: written-verdict family")


# ---------------------------------------------------------------- dev / eval


def _written_units(rows: Sequence[dict], pres: str, phase: str, P1) -> list[tuple[str, dict, list[dict]]]:
    return [(f"{r['traj_hash'][:16]}|{pres}|{arm}|written",
             {"traj_hash": r["traj_hash"], "pres": pres, "arm": arm, "phase": phase},
             P1.written_messages(r, arm)) for r in rows for arm in PR.WRITTEN_ARMS]


def dev_stage(a, be, rows: list[dict], P1, root: Path, smoke_rec: dict) -> dict:
    sc = scored(rows)
    dev = [r for r in sc if r["dev"]]
    route = smoke_rec["i11"]["route"] == "shared"
    out = {}
    for pres in a.pres:
        gpath = fpath(root, "gates", a.model, a.pop, pres, ext="json")
        if gpath.exists():  # the gates are written once; a rerun never recomputes them
            out[pres] = "gates exist"
            continue
        st = stamp(a.model, "dev", a.code)
        S.score_trajectories(fpath(root, "scores", a.model, a.pop, pres), units_of(dev, pres, P1), be, route, st)
        gnum_blocks(fpath(root, "gnum", a.model, a.pop, pres), P1.gnum_sample(rows, a.pop), pres, be, P1, st)
        if a.model in PR.WRITTEN_JUDGES and pres == PR.WRITTEN_PRES:
            S.generate_rows(fpath(root, "written", a.model, a.pop, pres), _written_units(dev, pres, "dev", P1), be,
                            PR.MAX_NEW["written"], st, parse=P1.parse_written, parse_as="verdict")
        g = compute_gates(root, a.model, a.pop, pres, rows, P1, route, smoke_rec["tokenization"]["pass"])
        mark_failures(root, a.model, a.pop, pres, g)
        G.write_gates(gpath, a.model, a.pop, pres, g["gates"],
                      {"routing": g["routing"], "n_dev": g["n_dev"], "n_dev_rows": g["n_dev_rows"],
                       "run_id": run_id(a.model), "params_sha": PR.params_sha(), "production_shared": route,
                       "model_rev": be.model_rev, "device": be.device, "precision": be.precision,
                       "yes_id_lt_no_id": bool(be.yes_id < be.no_id), "trajectories_sha256": data_sha(a.data, a.pop),
                       "time": time.strftime("%FT%T")})
        out[pres] = "gates written"
    return out


def data_sha(data: Path, pop: str) -> str:
    return file_sha(Path(data) / f"trajectories_{pop}.jsonl.gz")


def file_sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_done(a, be, root: Path, pres: str, st: dict) -> None:
    """The analysis runner's contract (INTERFACE.md): one done file per presentation, with the run stamp, the row count
    and the SHA-256 of every file the analysis reads. Written when the evaluation stage of the presentation ends,
    also when the development gates kept its evaluation trajectories unscored."""
    files = [fpath(root, "scores", a.model, a.pop, pres), fpath(root, "gates", a.model, a.pop, pres, ext="json")]
    wr = fpath(root, "written", a.model, a.pop, pres)
    files += [wr] if wr.exists() else []
    S.write_atomic(fpath(root, "done", a.model, a.pop, pres, ext="json"),
                   {"model": a.model, "population": a.pop, "presentation": pres, "model_rev": be.model_rev,
                    "device": be.device, "precision": be.precision, "code_commit": st["code_commit"],
                    "params_sha": st["params_sha"], "n_rows": len(S.read_jsonl(files[0])),
                    "trajectories_sha256": data_sha(a.data, a.pop), "files_sha256": {p.name: file_sha(p) for p in files}})


def eval_stage(a, be, rows: list[dict], P1, root: Path, smoke_rec: dict) -> dict:
    sc = scored(rows)
    ev = [r for r in sc if not r["dev"]]
    route = smoke_rec["i11"]["route"] == "shared"
    out = {}
    for pres in a.pres:
        gpath = fpath(root, "gates", a.model, a.pop, pres, ext="json")
        if not gpath.exists():
            raise SystemExit(f"{a.model} {a.pop}/{pres}: no gates file; the development stage comes first")
        rt = json.loads(gpath.read_text())["routing"]
        st = stamp(a.model, "eval", a.code)
        if rt["eval_scores"]:
            S.score_trajectories(fpath(root, "scores", a.model, a.pop, pres), units_of(ev, pres, P1), be, route, st)
            out[pres] = {"scores": "scored", "n": len(ev)}
        else:
            out[pres] = {"scores": "not scored: a development gate needed by every log-odds endpoint failed"}
        if a.model in PR.WRITTEN_JUDGES and pres == PR.WRITTEN_PRES:
            if rt["eval_written"]:
                S.generate_rows(fpath(root, "written", a.model, a.pop, pres), _written_units(ev, pres, "eval", P1),
                                be, PR.MAX_NEW["written"], st, parse=P1.parse_written, parse_as="verdict")
                out[pres]["written"] = "generated"
            else:
                out[pres]["written"] = "not generated: G-W failed (or G4 failed)"
        write_done(a, be, root, pres, st)
    S.write_atomic(mdir(root, a.model) / f"DONE_{a.pop}.json",
                   {"model": a.model, "population": a.pop, "presentations": out, "run_id": run_id(a.model),
                    "params_sha": PR.params_sha(), "time": time.strftime("%FT%T")})
    return out


def audit_stage(a, be, rows: list[dict], P1, root: Path) -> dict:
    sample = P1.audit_sample(rows, a.pop)
    st = stamp(a.model, "dev", a.code)
    n = S.generate_rows(Path(root) / f"audit_model_{a.pop}.jsonl",
                        [(r["traj_hash"], {"traj_hash": r["traj_hash"]}, P1.audit_messages(r)) for r in sample],
                        be, PR.MAX_NEW["audit"], st, parse=P1.parse_audit, parse_as="answer")
    return {"n_new": n, "n_sample": len(sample)}


# ---------------------------------------------------------------- CLI


def append_record(root: Path, model: str, entry: dict) -> None:
    p = mdir(root, model) / "run_record.json"
    cur = json.loads(p.read_text()) if p.exists() else {"model": model, "jobs": []}
    cur["jobs"].append(entry)
    S.write_atomic(p, cur)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m wf.research.tjf.run")
    ap.add_argument("--model", required=True, choices=sorted(PR.JUDGES))
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--data", required=True, help="folder with part 1's trajectories_<pop>.jsonl.gz")
    ap.add_argument("--root", required=True, help="scores folder (per-model folders, status/, audit files)")
    ap.add_argument("--expect-gpu", default=None, help="exact device name (I12); must equal the parameters record")
    ap.add_argument("--pop", default="A", choices=("A", "B"))
    ap.add_argument("--pres", default=",".join(PR.PRESENTATIONS))
    ap.add_argument("--bf16-fallback", action="store_true")
    ap.add_argument("--deviation-id", default=None)
    ap.add_argument("--code", default=None, help="checkout whose commit is stamped (default: the working folder)")
    ap.add_argument("--mock", action="store_true", help="mock backend (tests only)")
    a = ap.parse_args(argv)
    a.pres = [p for p in a.pres.split(",") if p]
    if any(p not in PR.PRESENTATIONS for p in a.pres):
        ap.error(f"--pres: {a.pres}")
    a.code = Path(a.code) if a.code else None
    return a


def main(argv: Sequence[str] | None = None) -> int:
    a = parse_args(argv)
    root = Path(a.root)
    P1 = part1()
    entry: dict[str, Any] = {"stage": a.stage, "pop": a.pop, "pres": a.pres, "job": os.environ.get("SLURM_JOB_ID"),
                             "argv": list(argv) if argv is not None else sys.argv[1:], "start": time.strftime("%FT%T"),
                             "params_sha": PR.params_sha(), "code_commit": S.git_commit(a.code)}
    rc, be = EXIT_ERROR, None
    S.install_signal_handlers()
    try:
        rows = load_rows(Path(a.data), a.pop)
        if a.stage == "g4":
            S.write_atomic(root / f"g4_{a.pop}.json", g4_for(root, a.pop, rows, P1))
            rc = EXIT_DONE
            return rc
        if a.stage == "audit":
            if a.model != PR.READER:
                raise SystemExit(f"the audit reader is {PR.READER}")
            be = make_backend(a, role="reader")
            entry["result"] = audit_stage(a, be, rows, P1, root)
            rc = EXIT_DONE
            return rc
        if a.stage != "smoke":
            # dev, eval and main read the smoke of the production precision; bf16 only through the fallback route
            check_fallback(root, a)
            smoke_rec = read_smoke(root, a.model, "bf16" if a.bf16_fallback else "fp32")
        elif a.bf16_fallback:
            check_fallback(root, a)
        be = make_backend(a)
        if a.stage == "smoke":
            rc = smoke(a, be, rows, P1, root)
            return rc
        if a.stage in ("dev", "main"):
            entry["dev"] = dev_stage(a, be, rows, P1, root, smoke_rec)
        if a.stage in ("eval", "main"):
            entry["eval"] = eval_stage(a, be, rows, P1, root, smoke_rec)
        rc = EXIT_DONE
        return rc
    except S.Stopped as e:
        print(f"clean stop: {e}", flush=True)
        rc = EXIT_STOPPED
        return rc
    except S.Refused as e:
        print(e, flush=True)
        if e.check == "tokenization":
            PR.mark_refused(root, a.model, e.check, e.msg)
        entry["refused"] = {"check": e.check, "msg": e.msg}
        rc = EXIT_REFUSED
        return rc
    except SystemExit as e:
        print(f"error: {e}", flush=True)
        entry["error"] = str(e)
        rc = EXIT_ERROR
        return rc
    finally:
        entry.update({"end": time.strftime("%FT%T"), "exit": rc, "backend": be.record() if be is not None else None})
        try:
            append_record(root, a.model, entry)
        except Exception as e:  # noqa: BLE001
            print(f"run_record not written: {e}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
