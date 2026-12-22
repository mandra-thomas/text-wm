"""EXP1b scoring job (design sections 6, 11 and 14): one model per job, yes/no scores of the four readouts, resumable
per item, with the device-name check of EXP1 section 10.

    python -m wf.research.lsqb.score --model TAG --root RUN/scores --params EXP1b_parameters.md \
        --run-condition EXP1b_run_condition.json --exp1-metrics EXP1/metrics.json --stage smoke|practice|evaluation

Layout under RUN/scores/<model>/:
  run_meta.json                 device name, revision, commit, params and run-condition SHA-256 (study "EXP1b")
  smoke/tokenization.json       the refusing tokenization gate (6.1) on every smoke and practice prompt, four readouts
  smoke/scores.jsonl            the 2 smoke items, every evaluation type of the four readouts (timing only)
  smoke/smoke.json              timing, projection, cache decision; written last (the smoke's done record)
  practice/scores.jsonl         12 practice items; gates/<model>.json (section 6) written atomically after them;
  practice/DONE.json            written last, after the gates file
  evaluation/scores.jsonl       96 evaluation items; evaluation/DONE.json written last
A score record: {"item", "run_id", "device", "unit_hash", "item_hash", "seconds", "scores":
{"READOUT:arm|level|hist|cue|pol": {"lp_yes", "lp_no"}}}, one per item, appended at once; a saved item whose
prompts differ stops the run. Every value is checked: finite, each log-probability <= 0 and
log(P(Yes) + P(No)) <= 0 (tolerance 1e-4). The run id is drawn once, at the model's first start, and kept in
run_meta.json across resumes; with the device name it is stamped on every record and on evaluation/DONE.json, which
the analysis checks (one backend per analysis). A saved record from another run id or device stops the run.

Stops: SIGUSR1 or SIGTERM set a flag that is read between items; the job then returns EXIT_STOPPED (3) with every
file consistent and resumable. The refusing check is tokenization (6.1): `Refused` writes the status marker
"not assessable (refused: tokenization)" and the model is never scored again. Yes/no scores are full forward passes
(no shared-prefix cache is used, design section 11 "may be used"), so the prefix-cache criterion never applies.
Evaluation is always scored once the gates file exists; the gates decide what may be read (as EXP1 clarification 7).
The job refuses a model the run-condition record marks "not run", and a missing or invalid addendum or record.
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import time
import uuid
from pathlib import Path
from typing import Any

from wf.research.ls import score as LSS
from wf.research.ls.models import ROSTER
from wf.research.lsq import build as Q
from wf.research.lsq import params as QP
from wf.research.lsq import score as QS
from wf.research.lsqb import build as B
from wf.research.lsqb import gate as GT
from wf.research.lsqb import params as PR
from wf.research.lsqb import trigger as T

read_jsonl, append_jsonl, write_atomic, repair_tail = LSS.read_jsonl, LSS.append_jsonl, LSS.write_atomic, LSS.repair_tail
EXIT_STOPPED = 3
LP_TOL = 1e-4
STUDY = "EXP1b"
GPU_NAMES = QS.GPU_NAMES
STAGES = ("smoke", "practice", "evaluation")
_STOP = {"flag": False}


def request_stop(*_a) -> None:
    _STOP["flag"] = True


def stop_requested() -> bool:
    return _STOP["flag"]


def reset_stop() -> None:
    _STOP["flag"] = False


class Refused(SystemExit):
    """A refusing check stopped the model (check in wf.research.lsqb.params.REFUSED_CHECKS)."""

    def __init__(self, check: str, msg: str):
        if check not in PR.REFUSED_CHECKS:
            raise ValueError(check)
        super().__init__(msg)
        self.check = check


class Stopped(Exception):
    pass


# ----------------------------------------------------------------------------- items and records


def stage_items(stage: str) -> tuple[list[dict], str]:
    """Items of a stage and the partition whose prompt types they get (smoke items get the evaluation types)."""
    if stage == "smoke":
        return Q.items("smoke"), "evaluation"
    return B.items(stage), stage


def check_value(where: str, v: dict) -> dict:
    a, b = float(v["lp_yes"]), float(v["lp_no"])
    if not (math.isfinite(a) and math.isfinite(b)):
        raise SystemExit(f"{where}: non-finite readout ({a}, {b})")
    if a > LP_TOL or b > LP_TOL:
        raise SystemExit(f"{where}: a log-probability above 0 ({a}, {b})")
    m = max(a, b)
    if m + math.log(math.exp(a - m) + math.exp(b - m)) > LP_TOL:
        raise SystemExit(f"{where}: P(Yes) + P(No) above 1 ({a}, {b})")
    return {"lp_yes": a, "lp_no": b}


def score_unit(backend: Any, it: dict, partition: str) -> dict:
    res = {}
    for r in B.READOUTS:
        for pt in B.types(partition, r):
            k = B.key(r, pt)
            res[k] = check_value(f"{it['id']} {k}", backend.yn(B.messages(it, pt, r)))
    return res


def score_items(path: Path, items: list[dict], partition: str, backend: Any, log_every: int = 2,
                run_id: str | None = None) -> int:
    """One record per item, appended at once, stamped with the run id and the device name. Raises Stopped between items
    when a stop was requested."""
    stamp = {"run_id": run_id, "device": backend.device}
    path.parent.mkdir(parents=True, exist_ok=True)
    if repair_tail(path):
        print(f"{path.name}: a torn last line was cut before resuming", flush=True)
    done: dict[str, str] = {}
    for r in read_jsonl(path):
        if r["item"] in done:
            raise SystemExit(f"{path.name}: duplicate record for {r['item']}")
        for f, v in stamp.items():
            if r.get(f) != v:
                raise SystemExit(f"{path.name}: saved record {r['item']} has {f} {r.get(f)!r}, this run has {v!r}")
        done[r["item"]] = r["unit_hash"]
    n_new, t0 = 0, time.time()
    for i, it in enumerate(items):
        h = B.unit_hash(it, partition)
        if it["id"] in done:
            if done[it["id"]] != h:
                raise SystemExit(f"{it['id']}: saved records were made for different prompts")
            continue
        if stop_requested():
            raise Stopped(f"{path.name}: stop requested before {it['id']}")
        t1 = time.perf_counter()
        sc = score_unit(backend, it, partition)
        append_jsonl(path, {"item": it["id"], **stamp, "unit_hash": h, "item_hash": it["item_hash"],
                            "seconds": time.perf_counter() - t1, "scores": sc})
        n_new += 1
        if n_new % log_every == 0:
            print(f"{path.name} [{i + 1}/{len(items)}] {time.time() - t0:.0f}s", flush=True)
    if stop_requested():
        raise Stopped(f"{path.name}: stop requested after the last item")
    return n_new


def write_done(d: Path, extra: dict) -> dict:
    """The stage's done record (file SHA-256s), written last."""
    files = {p.name: LSS.file_sha(p) for p in sorted(d.glob("*.jsonl"))}
    rec = {**extra, "files": files}
    write_atomic(d / "DONE.json", rec)
    return rec


def check_done(d: Path) -> dict | None:
    """A stage already done: its files must still match the done record."""
    p = d / "DONE.json"
    if not p.exists():
        return None
    rec = json.loads(p.read_text())
    for name, sha in rec["files"].items():
        if LSS.file_sha(d / name) != sha:
            raise SystemExit(f"{d.name}/{name} changed after its DONE.json was written")
    return rec


def counts() -> dict:
    """Prompts per model (section 11: 55,968)."""
    per = {part: sum(len(B.types(part, r)) for r in B.READOUTS) for part in ("evaluation", "practice")}
    n = {"evaluation": len(B.items("evaluation")), "practice": len(B.items("practice"))}
    return {"per_item": per, "items": n, "smoke_prompts": len(Q.items("smoke")) * per["evaluation"],
            "total": sum(per[p] * n[p] for p in per)}


def token_prompts() -> list[list[dict]]:
    """Every smoke and practice prompt of the four readouts (6.1), including posterior and control sentences."""
    out = []
    for stage in ("smoke", "practice"):
        items, part = stage_items(stage)
        out += [B.messages(it, pt, r) for it in items for r in B.READOUTS for pt in B.types(part, r)]
    return out


# ----------------------------------------------------------------------------- stages


def stage_smoke(backend: Any, model: str, out: Path, run_id: str | None = None) -> dict:
    d = out / "smoke"
    d.mkdir(parents=True, exist_ok=True)
    if (d / "smoke.json").exists():
        sm = json.loads((d / "smoke.json").read_text())
        for name, sha in sm.get("files", {}).items():
            if LSS.file_sha(d / name) != sha:
                raise SystemExit(f"smoke/{name} changed after smoke.json was written")
        if not sm.get("files"):
            raise SystemExit("smoke.json records no file SHA-256")
        return sm
    tg = backend.token_gate(token_prompts())
    write_atomic(d / "tokenization.json", tg)
    if not tg["ok"]:
        raise Refused("tokenization", f"{model}: tokenization gate failed ({tg['n_problems']} problems)")
    items, part = stage_items("smoke")
    score_items(d / "scores.jsonl", items, part, backend, run_id=run_id)
    recs = read_jsonl(d / "scores.jsonl")
    n = sum(len(r["scores"]) for r in recs)
    sec = sum(r["seconds"] for r in recs) / max(n, 1)
    c = counts()
    smoke = {"model": model, "pass": True, "tokenization_ok": True, "device": backend.device,
             "prefix_cache": {"use": False, "note": "full forward passes for every yes/no score (section 11)"},
             "seconds_per_prompt": sec, "n_prompts_timed": n, "counts": c,
             "projected_scoring_gpu_hours": sec * c["total"] / 3600,
             "files": {"scores.jsonl": LSS.file_sha(d / "scores.jsonl")}}
    write_atomic(d / "smoke.json", smoke)
    return smoke


def require_smoke(out: Path) -> dict:
    sp = out / "smoke" / "smoke.json"
    if not sp.exists():
        raise SystemExit(f"{sp.name}: no smoke record; run --stage smoke first")
    sm = json.loads(sp.read_text())
    if not sm.get("pass"):
        raise SystemExit("the smoke did not pass")
    return sm


def stage_practice(backend: Any, model: str, out: Path, params: PR.Params, rc_sha: str,
                   run_id: str | None = None) -> dict:
    d = out / "practice"
    prev = check_done(d)
    if prev is not None:
        return prev
    margin_r = QP.margin_r()
    items, part = stage_items("practice")
    score_items(d / "scores.jsonl", items, part, backend, run_id=run_id)
    gates = GT.compute(read_jsonl(d / "scores.jsonl"), model, margin_r)
    gates.update(params_sha256=params.sha256, run_condition_sha256=rc_sha,
                 practice_scores_sha256=LSS.file_sha(d / "scores.jsonl"))
    (out / "gates").mkdir(parents=True, exist_ok=True)
    write_atomic(out / "gates" / f"{model}.json", gates)
    return write_done(d, {"model": model, "n_items": len(items), "params_sha256": params.sha256,
                          "gates_sha256": LSS.file_sha(out / "gates" / f"{model}.json")})


def stage_evaluation(backend: Any, model: str, out: Path, params: PR.Params, rc_sha: str,
                     run_id: str | None = None) -> dict:
    gp = out / "gates" / f"{model}.json"
    if not gp.exists() or check_done(out / "practice") is None:
        raise SystemExit("no gates file and practice DONE.json; evaluation is never scored before the gates exist")
    gj = json.loads(gp.read_text())
    if gj["params_sha256"] != params.sha256:
        raise SystemExit("the addendum changed since the gates were written")
    if gj.get("run_condition_sha256") != rc_sha:
        raise SystemExit("the run-condition record changed since the gates were written")
    if gj.get("practice_scores_sha256") != LSS.file_sha(out / "practice" / "scores.jsonl"):
        raise SystemExit("the practice scores changed since the gates were written")
    d = out / "evaluation"
    prev = check_done(d)
    if prev is not None:
        return prev
    items, part = stage_items("evaluation")
    score_items(d / "scores.jsonl", items, part, backend, run_id=run_id)
    return write_done(d, {"model": model, "n_items": len(items), "params_sha256": params.sha256, "run_id": run_id,
                          "device": backend.device})


def run(backend: Any, model: str, out: Path, params: PR.Params, stage: str, meta: dict, run_condition: str | Path,
        exp1_metrics: str | Path) -> int:
    """Returns 0 when the stage is done, EXIT_STOPPED after a clean stop."""
    if model not in PR.MODELS:
        raise SystemExit(f"{model} is not an EXP1b model {PR.MODELS}")
    if model in params.not_run_hardware():
        raise SystemExit(f"{model}: not run (hardware) under CARD_80GB = none")
    T.require_run(run_condition, model, exp1_metrics)
    rc = T.load_record(run_condition, exp1_metrics)
    st = PR.model_status(out.parent, model, params, complete=False, run_condition=rc)
    if PR.is_refused(st):
        raise SystemExit(f"{model}: status is {st!r}; a refused model is not scored again")
    if stage not in STAGES:
        raise SystemExit(f"unknown stage {stage}")
    rc_sha = LSS.file_sha(Path(run_condition))
    mp = out / "run_meta.json"
    old = json.loads(mp.read_text()) if mp.exists() else {}
    if mp.exists() and old.get("run_condition_sha256") != rc_sha:
        raise SystemExit(f"{out.name}: the run-condition record changed since the saved work")
    if mp.exists() and not old.get("run_id"):
        raise SystemExit(f"{out.name}: run_meta.json has no run id")
    run_id = old.get("run_id") or f"EXP1b-{model}-{uuid.uuid4().hex[:12]}"   # drawn once, kept across resumes
    QS.check_meta(out, {**meta, "study": STUDY, "model": model, "params_sha256": params.sha256,
                        "run_condition_sha256": rc_sha, "gpu": backend.device, "run_id": run_id})
    try:
        if stage == "smoke":
            stage_smoke(backend, model, out, run_id)
        else:
            require_smoke(out)
            if stage == "practice":
                stage_practice(backend, model, out, params, rc_sha, run_id)
            else:
                stage_evaluation(backend, model, out, params, rc_sha, run_id)
    except Refused as e:
        PR.mark_refused(out.parent, model, e.check, {"stage": stage, "message": str(e)}, params)
        raise
    except Stopped as e:
        print(f"clean stop: {e}; resumable", flush=True)
        return EXIT_STOPPED
    return 0


# ----------------------------------------------------------------------------- the torch backend (cluster)


class TorchBackend:
    """Yes/no next-token log-probabilities by full forward passes (LS encode and forward_last)."""

    def __init__(self, tok: Any, model: Any, spec: Any):
        self.tok, self.model, self.spec = tok, model, spec
        self.device = LSS.gpu_name()
        self._cands = None

    def yn(self, msgs):
        from wf.research.ls import encode as LE
        ids, self._cands = LE.encode(self.tok, self.spec, msgs, self._cands)
        return LSS.forward_last(self.model, ids, self._cands)

    def token_gate(self, prompts):
        from wf.research.ls import encode as LE
        return LE.gate(self.tok, self.spec, prompts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.lsqb.score")
    ap.add_argument("--model", required=True, choices=PR.MODELS)
    ap.add_argument("--root", required=True)
    ap.add_argument("--params", required=True)
    ap.add_argument("--run-condition", required=True)
    ap.add_argument("--exp1-metrics", required=True)
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--expect-gpu", default=None, choices=sorted(GPU_NAMES))
    a = ap.parse_args(argv)
    params = PR.load(a.params)
    T.require_run(a.run_condition, a.model, a.exp1_metrics)      # before loading any weights
    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    spec = ROSTER[a.model]
    tok, model, load_info = LSS.load_model(spec)
    be = TorchBackend(tok, model, spec)
    if a.expect_gpu and be.device != GPU_NAMES[a.expect_gpu]:
        raise SystemExit(f"device {be.device!r} is not the pinned {GPU_NAMES[a.expect_gpu]!r}")
    meta = {"revision": spec.revision, "commit": LSS.git_state(), "env": LSS.environment(model),
            "load": load_info, "params": params.record()}
    return run(be, a.model, Path(a.root) / a.model, params, a.stage, meta, a.run_condition, a.exp1_metrics)


if __name__ == "__main__":
    raise SystemExit(main())
