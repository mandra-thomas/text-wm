"""CSA scoring job (design note sections 6, 7 and 9): one model per job, resumable per family.

    python -m wf.research.csa.score --model TAG --root RUN/scores --params CSA_parameters.md \
        --expect-gpu L40S|H100 --stage smoke|main

Readouts. Code arms (GN, NN, R1, ST, DT): the log-probabilities of the success and the failure code as the first
assistant token under the model's chat template (LS/BG roster rendering, `wf.research.ls.models`; Qwen thinking off,
the prompt ends with the empty think block; Gemma 4 with its empty thought channel), one forward pass per prompt, and
the mass exp(lp_succ) + exp(lp_fail) on those two tokens. NL arms (GNnl, STnl): the log-probabilities of the success
and the failure reply text (`gen.replies`) as the assistant's continuation (tokens up to the template's end of turn,
the end-of-turn token excluded and recorded separately), one full pass per reply. l = lp_succ - lp_fail.

Stages and files under RUN/scores/<model>/:
  smoke/run_meta.json        the smoke's device, revision, commit, params SHA-256, run id (the smoke runs before the
                             freeze, so it has its own meta and run id)
  smoke/tokenization.json    GT (refusing): single-token codes X, Y, P, Q, prompt checks, NL reply tails, rendered tail
  smoke/fam/<fid>.json       the two smoke families (SMOKE_FIDS, all dev arms and their G3 generations); timing only
  smoke/smoke.json           timing and projection; written last
  run_meta.json              the main job's meta and run id (kept across resumes)
  dev/tokenization.json      GT again in the main job; its code ids must equal the smoke's
  dev/fam/<fid>.json         one file per dev family, written atomically: score records and G3 records
  dev/scores.jsonl, dev/g3.jsonl, dev/DONE.json (last)
  gates.json                 `wf.research.csa.gate.compute` on the dev files, written atomically before any
                             confirmatory prompt is scored
  conf/fam/<fid>.json, conf/scores.jsonl, conf/DONE.json (last; run id and device)
A family file holds the family's unit hash (`gen.unit_hash`), run id, device and records; a saved family whose unit
hash, run id or device differs from this run stops the job. A score record is the generator record without `system`
and `user`, plus lp_succ, lp_fail, l, mass, model, device, run_id, prompt_hash (INTERFACE.md). Values are checked:
finite, each log-probability <= 0 and log(P(succ) + P(fail)) <= 0 (tolerance 1e-4).

G3 (clarification of design section 7, fixed before any score): one greedy generation per cell of the dev arms NN,
ST and DT, at order 0 and code mapping 0 (36 + 4 + 4 = 44 per family, 2,816 at 64 families: the design's "about
2,800", i.e. the draft's one generation per dev cell carried to 64 families). Valid: the first generated token decodes,
stripped of whitespace, to one of the family's two codes. At most G3_MAX_NEW tokens are generated (audit text only).

Stops: SIGUSR1 or SIGTERM set a flag read between families; the job then returns EXIT_STOPPED (3) with every file
consistent and resumable. The refusing check is tokenization (GT): `Refused` writes "not assessable (refused:
tokenization)" and the model is never scored again. Confirmatory prompts are scored once the gates file exists,
whatever the gates say; the analysis reads the gates.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import signal
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from wf.research.csa import gate as GT
from wf.research.csa import gen as G
from wf.research.csa import params as PR
from wf.research.ls import score as LSS

read_jsonl, write_atomic, file_sha = LSS.read_jsonl, LSS.write_atomic, LSS.file_sha
EXIT_STOPPED = 3
LP_TOL = 1e-4
STUDY = "CSA"
STAGES = ("smoke", "main")
SMOKE_FIDS = ("dev-000", "dev-001")
G3_ARMS = ("NN", "ST", "DT")
G3_ORDER, G3_MAPPING = 0, 0
G3_MAX_NEW = 8
G3_SPEC = f"G3:{','.join(G3_ARMS)}:order{G3_ORDER}:mapping{G3_MAPPING}:max{G3_MAX_NEW}"
GPU_NAMES = {"L40S": "NVIDIA L40S", "H100": "NVIDIA H100 80GB HBM3"}
GPU_OF = {"gemma4-31b-it": "H100", "qwen3-8b": "L40S", "qwen3.5-9b": "L40S"}
META_KEYS = ("study", "model", "revision", "params_sha256", "gpu", "commit", "env")
DROP = ("system", "user")
_STOP = {"flag": False}


def request_stop(*_a) -> None:
    _STOP["flag"] = True


def stop_requested() -> bool:
    return _STOP["flag"]


def reset_stop() -> None:
    _STOP["flag"] = False


class Refused(SystemExit):
    def __init__(self, check: str, msg: str):
        if check not in PR.REFUSED_CHECKS:
            raise ValueError(check)
        super().__init__(msg)
        self.check = check


class Stopped(Exception):
    pass


# ----------------------------------------------------------------------------- records


def g3_selection(recs: list[dict]) -> list[dict]:
    return [r for r in recs if r["arm"] in G3_ARMS and r["order"] == G3_ORDER and r["mapping"] == G3_MAPPING]


def gt_records() -> list[dict]:
    """GT prompts: every record of the smoke families, the first code record of every family and the first NL record
    of every family with an NL arm (the code letters and replies vary across families, not within)."""
    out = []
    for f in G.families():
        recs = G.family_records(f.fid)
        if f.fid in SMOKE_FIDS:
            out += recs
            continue
        out.append(next(r for r in recs if r["arm"] in G.CODE_ARMS))
        nl = [r for r in recs if r["arm"] in G.NL_ARMS]
        if nl:
            out.append(nl[0])
    return out


def check_pair(where: str, a: Any, b: Any) -> tuple[float, float]:
    a, b = float(a), float(b)
    if not (math.isfinite(a) and math.isfinite(b)):
        raise SystemExit(f"{where}: non-finite readout ({a}, {b})")
    if a > LP_TOL or b > LP_TOL:
        raise SystemExit(f"{where}: a log-probability above 0 ({a}, {b})")
    m = max(a, b)
    if m + math.log(math.exp(a - m) + math.exp(b - m)) > LP_TOL:
        raise SystemExit(f"{where}: P(succ) + P(fail) above 1 ({a}, {b})")
    return a, b


def score_record(rec: dict, res: dict, stamp: dict) -> dict:
    a, b = check_pair(f"{rec['fid']} {rec['uid']}", res["lp_succ"], res["lp_fail"])
    out = {k: v for k, v in rec.items() if k not in DROP}
    out.update(lp_succ=a, lp_fail=b, l=a - b, mass=math.exp(a) + math.exp(b), prompt_hash=G.prompt_hash(rec),
               **stamp)
    for k in ("top", "lp_top", "n_tok", "lp_succ_eot", "lp_fail_eot"):
        if k in res:
            out[k] = res[k]
    return out


def score_family(backend: Any, fid: str, stamp: dict, with_g3: bool) -> dict:
    fam = G.family(fid)
    recs = G.family_records(fid)
    replies = G.replies(fam)
    out, secs = [], {"code": [0.0, 0], "nl": [0.0, 0], "g3": [0.0, 0]}
    for rec in recs:
        msgs = G.messages(rec)
        t = time.perf_counter()
        if rec["arm"] in G.CODE_ARMS:
            res, kind = backend.code_lp(msgs, rec["succ_code"], rec["fail_code"]), "code"
        elif rec["arm"] in G.NL_ARMS:
            res, kind = backend.nl_lp(msgs, replies), "nl"
        else:
            raise SystemExit(f"{fid}: unknown arm {rec['arm']}")
        secs[kind][0] += time.perf_counter() - t
        secs[kind][1] += 1
        out.append(score_record(rec, res, stamp))
    g3 = []
    if with_g3:
        for rec in g3_selection(recs):
            t = time.perf_counter()
            r = backend.greedy(G.messages(rec), rec["succ_code"], rec["fail_code"])
            secs["g3"][0] += time.perf_counter() - t
            secs["g3"][1] += 1
            first = str(r["first_text"]).strip()
            g3.append({k: rec.get(k) for k in ("fid", "partition", "arm", "cell", "uid", "order", "mapping",
                                               "succ_code", "fail_code")}
                      | {"first_id": r["first_id"], "first_text": r["first_text"], "text": r["text"],
                         "n_new": r["n_new"], "valid": first in (rec["succ_code"], rec["fail_code"]),
                         "which": "succ" if first == rec["succ_code"] else "fail" if first == rec["fail_code"] else None,
                         "prompt_hash": G.prompt_hash(rec), **stamp})
    return {"fid": fid, "unit_hash": G.unit_hash(fid), "g3_spec": G3_SPEC if with_g3 else None, **stamp,
            "seconds": secs, "records": out, "g3": g3}


def score_stage(backend: Any, d: Path, fids, stamp: dict, with_g3: bool, log_every: int = 8) -> int:
    """One file per family, written atomically; saved families are checked and skipped. Raises Stopped between
    families when a stop was requested."""
    (d / "fam").mkdir(parents=True, exist_ok=True)
    n_new, t0 = 0, time.time()
    for i, fid in enumerate(fids):
        p = d / "fam" / f"{fid}.json"
        if p.exists():
            u = json.loads(p.read_text())
            if u.get("unit_hash") != G.unit_hash(fid):
                raise SystemExit(f"{fid}: saved records were made for different prompts")
            for k, v in stamp.items():
                if u.get(k) != v:
                    raise SystemExit(f"{fid}: saved family has {k} {u.get(k)!r}, this run has {v!r}")
            if u.get("g3_spec") != (G3_SPEC if with_g3 else None):
                raise SystemExit(f"{fid}: saved family has G3 spec {u.get('g3_spec')!r}")
            continue
        if stop_requested():
            raise Stopped(f"{d.name}: stop requested before {fid}")
        write_atomic(p, score_family(backend, fid, stamp, with_g3))
        n_new += 1
        if n_new % log_every == 0:
            print(f"{d.name} [{i + 1}/{len(fids)}] {time.time() - t0:.0f}s", flush=True)
    if stop_requested():
        raise Stopped(f"{d.name}: stop requested after the last family")
    return n_new


def _write_lines(path: Path, recs: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        for r in recs:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    tmp.replace(path)


def finalize(d: Path, fids, extra: dict) -> dict:
    """scores.jsonl (and g3.jsonl) from the family files in family order; DONE.json last."""
    units = [json.loads((d / "fam" / f"{fid}.json").read_text()) for fid in fids]
    _write_lines(d / "scores.jsonl", [r for u in units for r in u["records"]])
    files = ["scores.jsonl"]
    if any(u["g3"] for u in units):
        _write_lines(d / "g3.jsonl", [r for u in units for r in u["g3"]])
        files.append("g3.jsonl")
    rec = {**extra, "n_families": len(units), "n_records": sum(len(u["records"]) for u in units),
           "n_g3": sum(len(u["g3"]) for u in units), "unit_hashes": {u["fid"]: u["unit_hash"] for u in units},
           "files": {n: file_sha(d / n) for n in files}}
    write_atomic(d / "DONE.json", rec)
    return rec


def check_done(d: Path) -> dict | None:
    p = d / "DONE.json"
    if not p.exists():
        return None
    rec = json.loads(p.read_text())
    for name, sha in rec["files"].items():
        if file_sha(d / name) != sha:
            raise SystemExit(f"{d.name}/{name} changed after its DONE.json was written")
    for fid, h in rec["unit_hashes"].items():
        if G.unit_hash(fid) != h:
            raise SystemExit(f"{d.name}: {fid} was scored for different prompts")
    return rec


def counts() -> dict:
    """Prompts per model: code prompts, NL prompts (two continuations each) and G3 generations (design section 9)."""
    c = {"code": 0, "nl": 0, "g3": 0}
    for f in G.families():
        recs = G.family_records(f.fid)
        c["code"] += sum(r["arm"] in G.CODE_ARMS for r in recs)
        c["nl"] += sum(r["arm"] in G.NL_ARMS for r in recs)
        if f.partition == "dev":
            c["g3"] += len(g3_selection(recs))
    return c


def _gt(backend: Any, d: Path, model: str, smoke_gt: dict | None = None) -> dict:
    gt = backend.token_gate(gt_records())
    if smoke_gt is not None and gt.get("ok") and gt.get("codes") != smoke_gt.get("codes"):
        raise SystemExit(f"{model}: code token ids differ from the smoke's ({gt.get('codes')} vs {smoke_gt.get('codes')})")
    p = d / "tokenization.json"
    if p.exists() and json.loads(p.read_text()) != json.loads(json.dumps(gt, sort_keys=True)):
        raise SystemExit(f"{model}: the tokenization record differs from the saved one")
    d.mkdir(parents=True, exist_ok=True)
    write_atomic(p, gt)
    if not gt["ok"]:
        raise Refused("tokenization", f"{model}: tokenization gate failed ({gt['n_problems']} problems)")
    return gt


# ----------------------------------------------------------------------------- stages


def stage_smoke(backend: Any, model: str, out: Path, stamp: dict) -> dict:
    d = out / "smoke"
    sp = d / "smoke.json"
    if sp.exists():
        sm = json.loads(sp.read_text())
        for name, sha in sm["files"].items():
            if file_sha(d / name) != sha:
                raise SystemExit(f"smoke/{name} changed after smoke.json was written")
        return sm
    _gt(backend, d, model)
    score_stage(backend, d, SMOKE_FIDS, stamp, with_g3=True)
    tot = {"code": [0.0, 0], "nl": [0.0, 0], "g3": [0.0, 0]}
    for fid in SMOKE_FIDS:
        u = json.loads((d / "fam" / f"{fid}.json").read_text())
        for k, (s, n) in u["seconds"].items():
            tot[k][0] += s
            tot[k][1] += n
    per = {k: (s / n if n else None) for k, (s, n) in tot.items()}
    c = counts()
    proj = sum(per[k] * c[k] for k in c if per[k] is not None) / 3600
    files = {"tokenization.json": file_sha(d / "tokenization.json"),
             **{f"fam/{fid}.json": file_sha(d / "fam" / f"{fid}.json") for fid in SMOKE_FIDS}}
    sm = {"model": model, "pass": True, "tokenization_ok": True, "device": backend.device, **stamp,
          "seconds_per": per, "n_timed": {k: n for k, (_, n) in tot.items()}, "counts": c,
          "projected_scoring_gpu_hours": proj, "files": files}
    write_atomic(sp, sm)
    return sm


def require_smoke(out: Path) -> dict:
    sp = out / "smoke" / "smoke.json"
    if not sp.exists():
        raise SystemExit("no smoke record; run --stage smoke first")
    sm = json.loads(sp.read_text())
    if not sm.get("pass"):
        raise SystemExit("the smoke did not pass")
    return sm


def stage_main(backend: Any, model: str, out: Path, params: PR.Params, stamp: dict) -> dict:
    require_smoke(out)
    smoke_gt = json.loads((out / "smoke" / "tokenization.json").read_text())
    _gt(backend, out / "dev", model, smoke_gt)
    dev_fids = [f.fid for f in G.families("dev")]
    conf_fids = [f.fid for f in G.families("conf")]
    dd = out / "dev"
    done = check_done(dd)
    if done is None:
        score_stage(backend, dd, dev_fids, stamp, with_g3=True)
        done = finalize(dd, dev_fids, {"model": model, "stage": "dev", "params_sha256": params.sha256, **stamp})
    gp = out / "gates.json"
    shas = {"dev_scores_sha256": done["files"]["scores.jsonl"], "dev_g3_sha256": done["files"]["g3.jsonl"]}
    if not gp.exists():
        gates = GT.compute(read_jsonl(dd / "scores.jsonl"), read_jsonl(dd / "g3.jsonl"),
                           json.loads((dd / "tokenization.json").read_text()))
        gates.update(params_sha256=params.sha256, **stamp, **shas)
        write_atomic(gp, gates)
    gj = json.loads(gp.read_text())
    if any(gj.get(k) != v for k, v in shas.items()) or gj.get("params_sha256") != params.sha256:
        raise SystemExit("the dev scores or the addendum changed since the gates were written")
    cd = out / "conf"
    prev = check_done(cd)
    if prev is not None:
        return prev
    score_stage(backend, cd, conf_fids, stamp, with_g3=False)
    return finalize(cd, conf_fids, {"model": model, "stage": "conf", "params_sha256": params.sha256,
                                    "gates_sha256": file_sha(gp), **stamp})


# Resume across a commit change (review round 1, finding 6; main-session decision 23 Dec: a deviation tag must not
# block a resume). The saved work may be resumed at another commit only when the new HEAD is at a CSA deviation tag,
# the checkout is clean, the saved commit is an ancestor of HEAD, and nothing that can change a score differs between
# the two commits: every file under wf/ except the analysis modules and documentation (SCORE_PATHS). A deviation that
# changes scoring code therefore starts a new run folder (old dev and gates files are not reused). Every accepted change
# is kept in run_meta.json's commit_history.
DEVIATION_TAG = re.compile(r"^research-CSA-competing-sources-deviation-")
SCORE_PATHS = ("wf", ":(exclude)wf/research/csa/analysis.py", ":(exclude)wf/research/csa/run_analysis.py",
               ":(exclude)*.md")


def _git(*a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *a], capture_output=True, text=True)


def commit_change_ok(old: Any, new: Any) -> tuple[bool, str]:
    """(allowed, reason) for resuming saved work made at commit record `old` (LSS.git_state) at `new`."""
    if not isinstance(old, dict) or not isinstance(new, dict) or not old.get("commit") or not new.get("commit"):
        return False, "commit record missing"
    tags = _git("tag", "--points-at", "HEAD").stdout.split()
    if not any(DEVIATION_TAG.match(t) for t in tags):
        return False, "HEAD is not at a CSA deviation tag"
    if _git("rev-parse", "HEAD").stdout.strip() != new["commit"]:
        return False, "the commit record is not HEAD"
    if not new.get("clean"):
        return False, "dirty checkout"
    if _git("merge-base", "--is-ancestor", old["commit"], new["commit"]).returncode != 0:
        return False, "the saved commit is not an ancestor of HEAD"
    d = _git("diff", "--name-only", old["commit"], new["commit"], "--", *SCORE_PATHS)
    if d.returncode != 0:
        return False, f"git diff failed: {d.stderr.strip()}"
    if d.stdout.strip():
        return False, f"scoring code differs: {d.stdout.split()}"
    return True, "deviation tag, scoring code unchanged"


def check_meta(d: Path, meta: dict) -> None:
    d.mkdir(parents=True, exist_ok=True)
    mp = d / "run_meta.json"
    hist = None
    if mp.exists():
        old = json.loads(mp.read_text())
        hist = old.get("commit_history", [old.get("commit")])
        for k in META_KEYS + ("run_id",):
            if old.get(k) == meta.get(k):
                continue
            if k == "commit":
                ok, why = commit_change_ok(old.get(k), meta.get(k))
                if ok:
                    print(f"{d.name}: resuming at commit {meta[k]['commit'][:12]} ({why})", flush=True)
                    hist = hist + [meta.get(k)]
                    continue
                raise SystemExit(f"{d.name}: commit changed since the saved work and the resume is refused: {why} "
                                 f"(a deviation that changes scoring code starts a new run folder)")
            raise SystemExit(f"{d.name}: {k} changed since the saved work ({old.get(k)!r} -> {meta.get(k)!r})")
    write_atomic(mp, {**meta, "commit_history": hist, "resumed_at": time.time()} if mp.exists() else meta)


def run(backend: Any, model: str, out: Path, params: PR.Params, stage: str, meta: dict) -> int:
    """Returns 0 when the stage is done, EXIT_STOPPED after a clean stop."""
    if model not in PR.MODELS:
        raise SystemExit(f"{model} is not a CSA model {PR.MODELS}")
    if model in params.not_run_hardware():
        raise SystemExit(f"{model}: not run (hardware) under CARD_80GB = none")
    st = PR.model_status(out.parent, model, params, complete=False)
    if PR.is_refused(st):
        raise SystemExit(f"{model}: status is {st!r}; a refused model is not scored again")
    if stage not in STAGES:
        raise SystemExit(f"unknown stage {stage}")
    md = out / "smoke" if stage == "smoke" else out
    mp = md / "run_meta.json"
    old = json.loads(mp.read_text()) if mp.exists() else {}
    if mp.exists() and not old.get("run_id"):
        raise SystemExit(f"{md.name}: run_meta.json has no run id")
    run_id = old.get("run_id") or f"CSA-{stage}-{model}-{uuid.uuid4().hex[:12]}"   # drawn once, kept across resumes
    check_meta(md, {**meta, "study": STUDY, "model": model, "params_sha256": params.sha256, "gpu": backend.device,
                    "run_id": run_id})
    stamp = {"model": model, "run_id": run_id, "device": backend.device}
    try:
        if stage == "smoke":
            stage_smoke(backend, model, out, stamp)
        else:
            stage_main(backend, model, out, params, stamp)
    except Refused as e:
        PR.mark_refused(out.parent, model, e.check, {"stage": stage, "message": str(e)}, params)
        raise
    except Stopped as e:
        print(f"clean stop: {e}; resumable", flush=True)
        return EXIT_STOPPED
    return 0


# ----------------------------------------------------------------------------- the torch backend (cluster)


class TorchBackend:
    """Code-token and continuation log-probabilities by full forward passes; greedy generations for G3."""

    def __init__(self, tok: Any, model: Any, spec: Any):
        self.tok, self.model, self.spec = tok, model, spec
        self.device = LSS.gpu_name()
        self.code_ids: dict[str, int] | None = None
        self.eot_code: int | None = None
        self.eot_nl: int | None = None

    def _prompt(self, msgs):
        from wf.research.lsq import encode as E
        return E.encode_prompt(self.tok, self.spec, msgs)

    def token_gate(self, recs: list[dict]) -> dict:
        from wf.research.ls import encode as LE
        from wf.research.lsq import encode as E
        problems: list[str] = []
        codes: dict[str, set] = {}
        eot_c, eot_n, tails = set(), set(), {}
        tail_text = {}
        n_tok = []
        for rec in recs:
            msgs = G.messages(rec)
            try:
                ids = E.encode_prompt(self.tok, self.spec, msgs)
                n_tok.append(len(ids))
                kind = "code" if rec["arm"] in G.CODE_ARMS else "nl"
                tail_text.setdefault(kind, LE.render(self.tok, self.spec, msgs)[1][-200:])
                if kind == "code":
                    for c in (rec["succ_code"], rec["fail_code"]):
                        codes.setdefault(c, set()).add(LE.reply_token(self.tok, self.spec, msgs, c))
                        eot_c.add(E.reply_tokens(self.tok, self.spec, msgs, c)[1])
                else:
                    for s in G.replies(G.family(rec["fid"])):
                        t, e = E.reply_tokens(self.tok, self.spec, msgs, s)
                        tails.setdefault(s, set()).add(tuple(t))
                        eot_n.add(e)
            except SystemExit as e:
                problems.append(f"{rec['uid']}: {e}")
        for c, ids in sorted(codes.items()):
            if len(ids) != 1:
                problems.append(f"code {c}: token ids differ across prompts {sorted(ids)}")
        one = {c: next(iter(v)) for c, v in codes.items() if len(v) == 1}
        if len(set(one.values())) != len(one):
            problems.append(f"two codes share a token: {one}")
        for name, s in (("code", eot_c), ("nl", eot_n)):
            if len(s) != 1 or None in s:
                problems.append(f"{name} end-of-turn token missing or not unique: {sorted(map(str, s))}")
        for s, ts in tails.items():
            if len(ts) != 1:
                problems.append(f"reply {s!r}: tails differ across prompts")
        ok = not problems and bool(n_tok)
        if ok:
            self.code_ids, self.eot_code, self.eot_nl = one, next(iter(eot_c)), next(iter(eot_n))
        return {"ok": ok, "n_prompts": len(recs), "problems": problems[:20], "n_problems": len(problems),
                "codes": one, "code_text": {c: self.tok.decode([i]) for c, i in one.items()},
                "nl_eot": next(iter(eot_n)) if len(eot_n) == 1 else None,
                "rendered_tail": tail_text, "gen_ending": self.spec.gen_ending,
                "prompt_tokens_max": max(n_tok) if n_tok else None}

    def code_lp(self, msgs, succ, fail) -> dict:
        r = LSS.forward_last(self.model, self._prompt(msgs), (self.code_ids[succ], self.code_ids[fail]))
        return {"lp_succ": r["lp_yes"], "lp_fail": r["lp_no"], "top": r["top"], "lp_top": r["lp_top"],
                "n_tok": r["n_tok"]}

    def _score_full(self, ids: list[int], tail: list[int], eot: int) -> tuple[float, float]:
        import torch
        dev = next(self.model.parameters()).device
        seq = ids + tail + [eot]
        with torch.no_grad():
            lg = self.model(input_ids=torch.tensor([seq], device=dev), use_cache=False).logits[0].float()
        lp = torch.log_softmax(lg[len(ids) - 1: len(seq) - 1], dim=-1)
        tok_lp = [float(lp[i, x]) for i, x in enumerate(tail + [eot])]
        return float(sum(tok_lp[:-1])), tok_lp[-1]

    def nl_lp(self, msgs, replies) -> dict:
        from wf.research.lsq import encode as E
        ids = self._prompt(msgs)
        out = {}
        for role, s in zip(("succ", "fail"), replies):
            tail, eot = E.reply_tokens(self.tok, self.spec, msgs, s)
            if eot != self.eot_nl:
                raise SystemExit(f"{self.spec.tag}: end-of-turn token {eot} differs from the gate's {self.eot_nl}")
            out[f"lp_{role}"], out[f"lp_{role}_eot"] = self._score_full(ids, tail, eot)
        return out

    def greedy(self, msgs, succ, fail) -> dict:
        from wf.research.lsq import encode as E
        from wf.research.lsq import gen as GEN
        seq = GEN.generate(self.model, self._prompt(msgs), n=1, sample=False, stop=E.stop_ids(self.tok, self.eot_code),
                           max_new=G3_MAX_NEW)[0]
        return {"first_id": int(seq[0]), "first_text": self.tok.decode(seq[:1]),
                "text": self.tok.decode(seq, skip_special_tokens=True), "n_new": len(seq)}


def main(argv=None) -> int:
    from wf.research.ls.models import ROSTER
    ap = argparse.ArgumentParser(prog="wf.research.csa.score")
    ap.add_argument("--model", required=True, choices=PR.MODELS)
    ap.add_argument("--root", required=True)
    ap.add_argument("--params", required=True)
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--expect-gpu", required=True, choices=sorted(GPU_NAMES))
    a = ap.parse_args(argv)
    params = PR.load(a.params)
    if a.expect_gpu != GPU_OF[a.model]:
        raise SystemExit(f"{a.model} is scored on {GPU_OF[a.model]} only, not {a.expect_gpu}")
    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    spec = ROSTER[a.model]
    tok, model, load_info = LSS.load_model(spec)
    be = TorchBackend(tok, model, spec)
    if be.device != GPU_NAMES[a.expect_gpu]:
        raise SystemExit(f"device {be.device!r} is not the pinned {GPU_NAMES[a.expect_gpu]!r}")
    meta = {"revision": spec.revision, "commit": LSS.git_state(), "env": LSS.environment(model),
            "load": load_info, "params": params.record()}
    return run(be, a.model, Path(a.root) / a.model, params, a.stage, meta)


if __name__ == "__main__":
    raise SystemExit(main())
