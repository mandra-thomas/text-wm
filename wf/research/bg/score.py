"""BG scoring (design note, sections 5 and 9).

    python -m wf.research.bg.score --model TAG --partition smoke|calibration|practice|evaluation --root DIR
                                   [--stop-epoch T] [--fp32-check]

One model load can serve several partitions (`--partition calibration,practice`). Reused unchanged from LS
(`wf/research/ls/`): the roster and revisions, template rendering and tokenization checks (`encode.py`), strict model
loading, resumable per-item JSONL, atomic markers, manifest-checked node-local weights.

New here, the numerics: every prompt is one unpadded sequence (batch 1) through the bf16 body; the last hidden state
entering the output head is cast to float32 and multiplied by the head's weights in float32, so the answer logits are
not rounded to bf16's 0.125 to 0.25 nat steps. A model whose config caps the final logits (Gemma) gets the same cap in
float32. `head_check` compares this with the model's own bf16 logits on goal-free prompts before any partition is
scored and stops the run if they disagree by more than rounding can explain.

Exit status 3 means a clean stop before the time limit: the saved items are kept and a rerun continues.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

from wf.research.bg import build as B
from wf.research.ls import encode as E
from wf.research.ls.models import ROSTER, Spec
from wf.research.ls.score import (append_jsonl, environment, file_sha, git_state, gpu_name, load_model, read_jsonl,
                                  repair_tail, write_atomic)

FROZEN = Path(__file__).with_name("frozen.json")
PARTITIONS = ("smoke", "calibration", "practice", "evaluation")
HEAD_TOL_MAX, HEAD_TOL_MEDIAN = 1.0, 0.3     # nats on log P(Yes) - log P(No); bf16 steps are 0.125 to 0.5 at 16 to 127


class Head:
    """Answer log-probabilities from the last hidden state, in float32."""

    def __init__(self, model: Any):
        import torch

        self.torch, self.model = torch, model
        head = model.get_output_embeddings()
        self.weight = head.weight.detach().to(torch.float32)
        self.bias = head.bias.detach().to(torch.float32) if getattr(head, "bias", None) is not None else None
        cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
        self.cap = getattr(cfg, "final_logit_softcapping", None)
        self.hidden = None
        head.register_forward_pre_hook(lambda _m, args: setattr(self, "hidden", args[0]))

    def __call__(self, ids: list[int]) -> tuple[Any, Any]:
        """(float32-head log-probabilities, the model's own logits in float32) at the last position."""
        t = self.torch
        self.hidden = None
        with t.no_grad():
            x = t.tensor([ids], device=next(self.model.parameters()).device)
            native = self.model(input_ids=x, logits_to_keep=1).logits[0, -1].float()
            z = self.hidden[0, -1].to(t.float32) @ self.weight.T
            if self.bias is not None:
                z = z + self.bias
            if self.cap:
                z = self.cap * t.tanh(z / self.cap)
            return t.log_softmax(z, dim=-1), native


def readout(lp: Any, cands: tuple[int, int], n_tok: int) -> dict:
    top = int(lp.argmax().item())
    return {"lp_yes": round(lp[cands[0]].item(), 6), "lp_no": round(lp[cands[1]].item(), 6), "top": top,
            "lp_top": round(lp[top].item(), 6), "n_tok": n_tok}


def goal_free(it: dict, limit: int = 0) -> list[tuple[B.PType, list[dict]]]:
    out = [(pt, m) for pt, m in B.unit_prompts(it) if pt.chan != "goal"]
    step = max(1, len(out) // limit) if limit else 1
    return out[::step]


def head_check(tok: Any, spec: Spec, head: Head, cands: tuple[int, int], it: dict) -> dict:
    d, rep = [], []
    for _, m in goal_free(it, 36):
        ids, _ = E.encode(tok, spec, m, cands)
        lp, nat = head(ids)
        a = (lp[cands[0]] - lp[cands[1]]).item()
        d.append(abs(a - (nat[cands[0]] - nat[cands[1]]).item()))
        lp2, _ = head(ids)
        rep.append(abs(a - (lp2[cands[0]] - lp2[cands[1]]).item()))
    return {"n": len(d), "max": max(d), "median": statistics.median(d), "repeat_max": max(rep), "softcap": head.cap,
            "ok": max(d) <= HEAD_TOL_MAX and statistics.median(d) <= HEAD_TOL_MEDIAN and max(rep) == 0.0}


def content(scores: dict, cell: str) -> float:
    y, n = scores[f"{cell}|y"], scores[f"{cell}|n"]
    return ((y["lp_yes"] - y["lp_no"]) - (n["lp_yes"] - n["lp_no"])) / 2


def fp32_check(tok: Any, spec: Spec, model: Any, cands: tuple[int, int], it: dict, saved: dict) -> dict:
    """Arithmetic noise of the bf16 body: the same weights run in float32 on goal-free prompts (the model is converted
    in place and must not be used for scoring afterwards). Differences of the polarity-averaged log-odds, in nats."""
    import torch

    model.to(torch.float32)
    head = Head(model)
    cells = sorted({pt.cell for pt, _ in goal_free(it)})[::6]
    res = {}
    for pt, m in goal_free(it):
        if pt.cell in cells:
            ids, _ = E.encode(tok, spec, m, cands)
            res[pt.key] = readout(head(ids)[0], cands, len(ids))
    d = [abs(content(res, c) - content(saved, c)) for c in cells]
    return {"n_cells": len(d), "max_abs": max(d), "rms": math.sqrt(sum(x * x for x in d) / len(d))}


def score_units(items: list[dict], out: Path, scorer: Callable[[list[dict]], dict], stop_epoch: float = math.inf,
                gpu: str = "") -> tuple[int, bool]:
    """Score every item not yet saved; returns (items added, finished). A saved item whose prompts differ stops the
    run. All prompts of an item are scored in one process on one GPU, so no contrast mixes devices."""
    sp = out / "scores.jsonl"
    repair_tail(sp)
    done = {r["item"]: r["unit_hash"] for r in read_jsonl(sp)}
    n_new, slowest = 0, 0.0
    for it in items:
        h = B.unit_hash(it)
        if it["id"] in done:
            if done[it["id"]] != h:
                raise SystemExit(f"{it['id']}: saved scores were made for different prompts")
            continue
        if time.time() + 1.5 * slowest > stop_epoch:
            return n_new, False
        t0 = time.time()
        res = {}
        for pt, msgs in B.unit_prompts(it):
            v = scorer(msgs)
            if not (math.isfinite(v["lp_yes"]) and math.isfinite(v["lp_no"])):
                raise SystemExit(f"{it['id']} {pt.key}: non-finite readout")
            res[pt.key] = v
        slowest = max(slowest, time.time() - t0)
        append_jsonl(sp, {"item": it["id"], "unit_hash": h, "seconds": round(time.time() - t0, 3), "gpu": gpu,
                          "scores": res})
        n_new += 1
    return n_new, True


def mark_done(out: Path, items: list[dict], meta: dict) -> dict:
    recs = {r["item"]: r for r in read_jsonl(out / "scores.jsonl")}
    bad = [t["id"] for t in items if t["id"] not in recs or recs[t["id"]]["unit_hash"] != B.unit_hash(t)
           or set(recs[t["id"]]["scores"]) != {pt.key for pt, _ in B.unit_prompts(t)}]
    if bad or len(recs) != len(items):
        raise SystemExit(f"{out}: {len(bad)} items missing or incomplete; DONE not written")
    done = {"n_items": len(items), "scores_sha256": file_sha(out / "scores.jsonl"),
            "prompt_sha256": B._hash([B.unit_hash(t) for t in items]), **{k: meta[k] for k in ("commit", "model", "revision")}}
    write_atomic(out / "DONE.json", done)
    return done


def prompt_sha(partition: str) -> str:
    return json.loads(FROZEN.read_text())["items"][partition]["prompt_sha256"]


def is_done(root: Path, partition: str, model: str) -> bool:
    """A completion marker counts only for the prompts it was made with; a marker for other prompts stops the run."""
    p = root / partition / model / "DONE.json"
    if not p.exists():
        return False
    if json.loads(p.read_text()).get("prompt_sha256") != prompt_sha(partition):
        raise SystemExit(f"{p}: scored with different prompts; use a fresh runs folder")
    return True


def load_partition(root: Path, partition: str) -> list[dict]:
    fz = json.loads(FROZEN.read_text())["items"][partition]
    return B.load_items(root / "items" / fz["file"], fz["sha256"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.bg.score")
    ap.add_argument("--model", required=True, choices=sorted(ROSTER))
    ap.add_argument("--partition", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--stop-epoch", type=float, default=math.inf)
    ap.add_argument("--fp32-check", action="store_true", help="smoke only: bound the bf16 body's arithmetic noise")
    a = ap.parse_args(argv)
    spec, root, parts = ROSTER[a.model], Path(a.root), a.partition.split(",")
    if not set(parts) <= set(PARTITIONS):
        raise SystemExit(f"unknown partition in {parts}")
    todo = [p for p in parts if not is_done(root, p, a.model)]
    if not todo:
        print(f"{a.model}: {parts} already done", flush=True)
        return 0
    g = git_state()
    if not g["clean"]:
        raise SystemExit("the working tree has uncommitted changes: refused")
    if os.environ.get("WF_MOCK_SCORE"):
        raise SystemExit("mock scores are never written for BG")
    t_load = time.time()
    tok, model, load_info = load_model(spec)
    load_s = round(time.time() - t_load, 1)
    head, gpu = Head(model), gpu_name()
    for p in todo:
        items = load_partition(root, p)
        out = root / p / a.model
        out.mkdir(parents=True, exist_ok=True)
        tg = E.gate(tok, spec, [m for _, m in B.unit_prompts(items[0])])
        write_atomic(out / "tokenization_gate.json", tg)
        if not tg["ok"]:
            raise SystemExit(f"tokenization gate failed: {tg['problems'][:3]}")
        cands = tuple(tg["candidates"])
        hc = head_check(tok, spec, head, cands, items[0])
        write_atomic(out / "head_check.json", hc)
        if not hc["ok"]:
            raise SystemExit(f"the float32 head disagrees with the model's own logits: {hc}")
        meta = {"study": "BG", "partition": p, "model": spec.tag, "revision": spec.revision, "spec": spec.record(),
                "commit": g["commit"], "tag": g["tag"], "gpu": gpu, "env": environment(model), "load": load_info,
                "head": "float32", "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
        mp = out / "run_meta.json"
        if mp.exists():
            old = json.loads(mp.read_text())
            for k in ("commit", "model", "revision"):     # a resumed run may land on another GPU (recorded per item)
                if old[k] != meta[k]:
                    raise SystemExit(f"{out}: {k} changed since the saved work")
        write_atomic(mp, meta)

        def scorer(msgs: list[dict], cands=cands) -> dict:
            ids, _ = E.encode(tok, spec, msgs, cands)
            return readout(head(ids)[0], cands, len(ids))
        t0 = time.time()
        n_new, finished = score_units(items, out, scorer, a.stop_epoch, gpu)
        append_jsonl(out / "timing.jsonl", {"load_s": load_s, "score_s": round(time.time() - t0, 1), "gpu": gpu,
                                            "n_prompts": n_new * len(B.prompt_types("evaluation" if p == "smoke" else p))})
        if not finished:
            print(f"{a.model} {p}: clean stop before the time limit after {n_new} new items", flush=True)
            return 3
        mark_done(out, items, meta)
        print(f"{a.model} {p}: {len(items)} items complete", flush=True)
        if a.fp32_check and p == "smoke":
            saved = {r["item"]: r["scores"] for r in read_jsonl(out / "scores.jsonl")}[items[0]["id"]]
            write_atomic(out / "fp32_check.json", fp32_check(tok, spec, model, cands, items[0], saved))
            return 0     # the model is now float32: never score with it
    return 0


if __name__ == "__main__":
    sys.exit(main())
