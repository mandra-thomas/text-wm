"""MX scoring (MX_design.md, sections 5 and 8).

    python -m wf.research.mx.score practice --model TAG --root RUNS --stop-epoch S    (both formats as needed, then the gate)
    python -m wf.research.mx.score eval     --model TAG --root RUNS --worlds N --stop-epoch S
    python -m wf.research.mx.score readout  --root RUNS --worlds N --models a:b       (contrast-blind)

One unpadded sequence per forward pass, bf16 weights, and the answer logits in float32: the final hidden state (the input
of the output head) is cast to float32 and multiplied by a float32 copy of the head. The bf16 log-odds is kept beside it.
Reused unchanged from LS (wf/research/ls, reviewed): the roster, the chat rendering and tokenization gate, the loader, the
append/atomic-write helpers and the node-local weights route.
Output RUNS/<stage>/<model>/[<format>/]scores.jsonl: one record per item, appended with fsync; DONE.json is written
atomically when every item is present. Exit code 3: stopped cleanly before the time limit (rerun to resume).
The practice gate (RUNS/gates/<model>.json) carries the SHA-256 of the measuring code (world, prompts, gate, encoder, roster)
and of the practice items; `eval` refuses a gate made with other measuring code, so a practice run stays valid for a later tag
exactly when nothing that defines the measurement changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics as st
import sys
import time
from pathlib import Path
from typing import Any, Callable

from wf.research.ls import encode as E
from wf.research.ls.models import ROSTER as LS_ROSTER
from wf.research.ls.score import (append_jsonl, environment, git_state, gpu_name, load_model, read_jsonl, repair_tail,
                                  write_atomic)
from wf.research.mx import gate as G
from wf.research.mx import prompts as P
from wf.research.mx import world as W

MODELS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct", "qwen3.5-9b", "qwen3.8-27b")
CONTEXT = {"olmo2-7b-instruct": 4096}
REPO = Path(__file__).resolve().parents[3]
MEASURE_FILES = ("wf/research/mx/world.py", "wf/research/mx/prompts.py", "wf/research/mx/gate.py",
                 "wf/research/ls/encode.py", "wf/research/ls/models.py")
N_NUMERICS = 24


class Stop(Exception):
    pass


def measure_sha() -> str:
    h = hashlib.sha256()
    for f in MEASURE_FILES:
        h.update(f.encode() + (REPO / f).read_bytes())
    return h.hexdigest()


def file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------- the model ----------------

class Scorer:
    """lp(first answer), lp(second answer) at the next position; float32 head."""

    def __init__(self, spec):
        import torch

        self.spec = spec
        t0 = time.time()
        self.tok, self.model, self.load_info = load_model(spec)
        self.load_s = time.time() - t0
        cfg = getattr(self.model.config, "text_config", self.model.config)
        if getattr(cfg, "final_logit_softcapping", None):
            raise SystemExit(f"{spec.tag}: final logit soft-capping is not implemented in the float32 head")
        self.head = self.model.get_output_embeddings()
        self.W = self.head.weight.detach().float()
        self.bias = None if getattr(self.head, "bias", None) is None else self.head.bias.detach().float()
        self.scale = getattr(cfg, "logits_scaling", None)
        if self.scale not in (None, 1, 1.0):
            raise SystemExit(f"{spec.tag}: scaled logits are not implemented in the float32 head")
        self.torch = torch
        self.cands: dict[str, int] = {}

    def tokens(self, sample: list[list[dict]]) -> dict:
        """LS's tokenization gate (reply token as the template writes it), here for Yes, No, A and B, on every prompt of
        the sample; the ids must not depend on the prompt."""
        seen: dict[str, set[int]] = {w: set() for w in ("Yes", "No", "A", "B")}
        n_tok = []
        for m in sample:
            for w in seen:
                seen[w].add(E.reply_token(self.tok, self.spec, m, w))
            n_tok.append(len(E.encode(self.tok, self.spec, m, (0, 1))[0]))
        bad = {w: sorted(s) for w, s in seen.items() if len(s) != 1}
        if bad or len({min(s) for s in seen.values()}) != 4:
            raise SystemExit(f"{self.spec.tag}: answer tokens differ across prompts or coincide: {seen}")
        self.cands = {w: min(s) for w, s in seen.items()}
        return {"candidates": self.cands, "n_prompts": len(sample), "prompt_tokens_max": max(n_tok)}

    def forward(self, ids: list[int], copies: int = 1):
        """(float32-head logits, bf16 logits) of row 0 at the last position."""
        torch, kept = self.torch, {}
        h = self.head.register_forward_pre_hook(lambda _m, a: kept.__setitem__("h", a[0][0, -1].detach()))
        try:
            with torch.no_grad():
                x = torch.tensor([ids] * copies, device=next(self.model.parameters()).device)
                out = self.model(input_ids=x, logits_to_keep=1, use_cache=False).logits[0, -1]
                z = self.W @ kept["h"].to(self.W.device).float()
                if self.bias is not None:
                    z = z + self.bias
        finally:
            h.remove()
        return z, out.float()

    def __call__(self, msgs: list[dict], ans: tuple[str, str], copies: int = 1) -> dict:
        a, b = self.cands[ans[0]], self.cands[ans[1]]
        ids, _ = E.encode(self.tok, self.spec, msgs, (a, b))
        if len(ids) + 1 > CONTEXT.get(self.spec.tag, 32768):
            raise SystemExit(f"{self.spec.tag}: prompt of {len(ids)} tokens exceeds the context")
        z, z16 = self.forward(ids, copies)
        lp = self.torch.log_softmax(z, -1)
        return {"a": round(lp[a].item(), 5), "b": round(lp[b].item(), 5), "L16": round((z16[a] - z16[b]).item(), 5),
                "n": len(ids)}

    def numerics(self, sample: list[tuple[list[dict], tuple[str, str]]]) -> dict:
        """Remaining numerical noise, on neutral prompts: the same prompt twice (must be identical); as two identical rows
        in one batch (another bf16 rounding path of the body); float32 head against the bf16 head."""
        rep, bat, hd = [], [], []
        for m, ans in sample:
            x, y, z = self(m, ans), self(m, ans), self(m, ans, copies=2)
            l = lambda v: v["a"] - v["b"]
            rep.append(abs(l(x) - l(y)))
            bat.append(abs(l(x) - l(z)))
            hd.append(abs(l(x) - x["L16"]))
        s = lambda v: {"max": max(v), "median": st.median(v)}
        return {"n": len(sample), "repeat": s(rep), "batch2_vs_single": s(bat), "fp32_vs_bf16_head": s(hd)}


# ---------------- scoring loop (model-free) ----------------

def run_items(items: list[dict], stage: str, fmt: str, out: Path, fn: Callable[[list[dict], tuple[str, str]], dict],
              meta: dict, stop: float | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    sha = W.items_sha(items)
    key = {"stage": stage, "format": fmt, "model": meta["model"], "measure_sha": meta["measure_sha"], "items_sha": sha,
           "n_items": len(items), "gpu": meta.get("gpu"), "commit": meta.get("commit")}
    done_p, sp, mp = out / "DONE.json", out / "scores.jsonl", out / "run_meta.json"
    if done_p.exists():
        d = json.loads(done_p.read_text())
        if d["measure_sha"] != key["measure_sha"] or d["items_sha"] != sha:
            raise SystemExit(f"{out}: complete, but for other items or measuring code: refused")
        return d
    if mp.exists():
        old = json.loads(mp.read_text())
        for k in ("stage", "format", "model", "measure_sha", "items_sha"):
            if old[k] != key[k]:
                raise SystemExit(f"{out}: resumed with a different {k}")
        key["jobs"] = old.get("jobs", [])
    key["jobs"] = key.get("jobs", []) + [{"job": os.environ.get("SLURM_JOB_ID"), "gpu": meta.get("gpu"),
                                          "commit": meta.get("commit")}]
    write_atomic(mp, {**meta, **key})
    repair_tail(sp)
    have = {r["id"]: r["hash"] for r in read_jsonl(sp)}
    t0, n = time.time(), 0
    try:
        for i, t in enumerate(items):
            if t["id"] in have:
                if have[t["id"]] != t["hash"]:
                    raise SystemExit(f"{t['id']}: saved scores belong to another item")
                continue
            if stop and time.time() > stop:
                raise Stop
            res = {}
            for u in P.units(t, stage):
                v = fn(P.messages(t, u[1], u[0], u[2], fmt), P.answers(u[0]))
                if not (math.isfinite(v["a"]) and math.isfinite(v["b"])):
                    raise SystemExit(f"{t['id']} {u}: non-finite score")
                res[P.unit_key(u)] = v
                n += 1
            append_jsonl(sp, {"id": t["id"], "hash": t["hash"], "s": res})
            if i % 50 == 0:
                print(f"[{meta['model']} {stage} {fmt}] item {i + 1}/{len(items)}, {n} units, {time.time() - t0:.0f}s",
                      flush=True)
    finally:
        if n:
            append_jsonl(out / "timing.jsonl", {"n_units": n, "score_s": round(time.time() - t0, 2),
                                                "load_s": meta.get("load_s"), "gpu": meta.get("gpu")})
    rows = {r["id"]: r for r in read_jsonl(sp)}
    for t in items:
        if set(rows[t["id"]]["s"]) != {P.unit_key(u) for u in P.units(t, stage)}:
            raise SystemExit(f"{t['id']}: incomplete unit set; DONE not written")
    d = {**key, "n_units": sum(len(r["s"]) for r in rows.values()), "scores_sha256": file_sha(sp)}
    write_atomic(done_p, d)
    return d


def load_scores(d: Path) -> dict[str, dict]:
    done = json.loads((d / "DONE.json").read_text())
    if file_sha(d / "scores.jsonl") != done["scores_sha256"]:
        raise SystemExit(f"{d}: scores changed after DONE.json")
    return {r["id"]: r["s"] for r in read_jsonl(d / "scores.jsonl")}


def practice(root: Path, model: str, fn, meta: dict, stop: float | None = None, n_worlds: int = G.N_PRACTICE) -> dict:
    """Score the rules format; the examples format only if a rung fails; write the gate atomically."""
    gp = root / "gates" / f"{model}.json"
    items = W.items("practice", n_worlds, P.PRACTICE_CONDS)
    fmts = {}
    for f in P.FORMATS:
        d = root / "practice" / model / f
        run_items(items, "practice", f, d, fn, meta, stop)
        fmts[f] = G.format_gate(items, load_scores(d))
        if f == "rules" and len(fmts[f]["rungs"]) == len(W.RUNGS):
            break
    g = {"model": model, "measure_sha": meta["measure_sha"], "practice_items_sha": W.items_sha(items),
         "commit": meta.get("commit"), **G.choose(fmts)}
    gp.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(gp, g)
    return g


def require_gate(root: Path, model: str, sha: str) -> dict:
    gp = root / "gates" / f"{model}.json"
    if not gp.exists():
        raise SystemExit(f"{model}: no practice gate: nothing scored")
    g = json.loads(gp.read_text())
    if g["measure_sha"] != sha or g["model"] != model:
        raise SystemExit(f"{model}: the practice gate was made with other measuring code: run practice again")
    return g


# ---------------- contrast-blind readout ----------------

def readout(root: Path, worlds: int, models: list[str]) -> dict:
    per_world = sum(len(P.units(t, "eval")) for t in W.items("eval", 8, P.EVAL_CONDS)) / 8
    out: dict[str, Any] = {"contrast_blind": True, "eval_worlds": worlds, "eval_units_per_world": per_world, "models": {}}
    for m in models:
        r: dict[str, Any] = {"gate": None, "formats": {}}
        for f in P.FORMATS:
            d = root / "practice" / m / f
            tim = read_jsonl(d / "timing.jsonl")
            if tim:
                r["formats"][f] = {"done": (d / "DONE.json").exists(), "gpu": tim[-1]["gpu"], "load_s": tim[-1]["load_s"],
                                   "s_per_unit": sum(x["score_s"] for x in tim) / sum(x["n_units"] for x in tim)}
        num = root / "practice" / m / "numerics.json"
        r["numerics"] = json.loads(num.read_text()) if num.exists() else None
        gp = root / "gates" / f"{m}.json"
        if gp.exists():
            g = json.loads(gp.read_text())
            r["gate"] = {k: g[k] for k in ("evaluate", "format", "rungs", "belief_rungs")}
            if g["evaluate"]:
                r["eval_gpu_h"] = round(worlds * per_world * r["formats"][g["format"]]["s_per_unit"] / 3600, 2)
        out["models"][m] = r
    out["total_eval_gpu_h"] = round(sum(r.get("eval_gpu_h", 0) for r in out["models"].values()), 2)
    out["complete"] = all(r["gate"] is not None for r in out["models"].values())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.mx.score")
    ap.add_argument("stage", choices=("practice", "eval", "readout"))
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--models", default=":".join(MODELS))
    ap.add_argument("--root", required=True)
    ap.add_argument("--worlds", type=int, default=0)
    ap.add_argument("--stop-epoch", type=float, default=None)
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.stage == "readout":
        r = readout(root, a.worlds, a.models.split(":"))
        write_atomic(root / "gates" / "readout.json", r)
        print(json.dumps(r, indent=1))
        return 0
    if a.model is None or (a.stage == "eval" and (a.worlds < 8 or a.worlds % 8)):
        raise SystemExit("--model is required; eval needs --worlds, a multiple of 8 (the design cells)")
    g0 = git_state()
    if not g0["clean"]:
        raise SystemExit("the working tree has uncommitted changes: refused")
    if os.environ.get("WF_MOCK_SCORE"):
        raise SystemExit("WF_MOCK_SCORE is set: refused")
    sha = measure_sha()
    if a.stage == "practice" and (root / "gates" / f"{a.model}.json").exists():
        require_gate(root, a.model, sha)
        print(f"[{a.model}] practice gate present for this measuring code; nothing to do", flush=True)
        return 0
    fmt = None
    if a.stage == "eval":
        g = require_gate(root, a.model, sha)
        if not g["evaluate"]:
            print(f"[{a.model}] practice gate not passed: not assessable (competence); nothing scored", flush=True)
            return 0
        fmt = g["format"]
    import torch

    spec = LS_ROSTER[a.model]
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if gb < spec.gpu_min_gb * 0.93:
        raise SystemExit(f"{a.model} needs a {spec.gpu_min_gb} GB card; this one has {gb:.0f}")
    sc = Scorer(spec)
    meta = {"study": "MX", "model": a.model, "revision": spec.revision, "spec": spec.record(), "measure_sha": sha,
            "commit": g0["commit"], "tag": g0["tag"], "gpu": gpu_name(), "env": environment(sc.model),
            "load": sc.load_info, "load_s": round(sc.load_s, 1)}
    its = W.items("practice", 2, P.PRACTICE_CONDS)
    d = root / a.stage / a.model
    d.mkdir(parents=True, exist_ok=True)
    tk = sc.tokens([P.messages(t, u[1], u[0], u[2], f) for f in P.FORMATS for t in its for u in P.units(t, "practice")])
    write_atomic(d / "tokenization.json", tk)
    if a.stage == "practice":
        smp = [(P.messages(t, u[1], u[0], u[2], "rules"), P.answers(u[0])) for t in its for u in P.units(t, "practice")]
        num = sc.numerics(smp[:N_NUMERICS])
        write_atomic(d / "numerics.json", num)
        if num["repeat"]["max"] > 0:
            raise SystemExit(f"{a.model}: the same prompt scored twice differs ({num['repeat']}): refused")
    try:
        if a.stage == "practice":
            g = practice(root, a.model, sc, meta, a.stop_epoch)
            print(json.dumps({k: g[k] for k in ("evaluate", "format", "rungs", "belief_rungs")}), flush=True)
        else:
            run_items(W.items("eval", a.worlds, P.EVAL_CONDS), "eval", fmt, d, sc, meta, a.stop_epoch)
            print(f"[{a.model}] evaluation complete", flush=True)
    except Stop:
        print(f"[{a.model}] stopped before the time limit; rerun to resume", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
