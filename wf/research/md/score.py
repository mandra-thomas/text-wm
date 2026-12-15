"""MD scoring (design note, sections 4 and 9).

    python -m wf.research.md.score --model TAG --partition smoke|calibration|practice|evaluation --root DIR [--stop-epoch T]
    python -m wf.research.md.score --model TAG --noise --root DIR      # bound on the bf16 body's arithmetic noise

Reused unchanged: BG's float32 answer head and its check against the model's own logits (`wf/research/bg/score.py`); LS's
loader, tokenization checks, resumable appends and atomic markers. Every scored prompt is one unpadded sequence. Generated
texts come first, per item, in fixed batches (`generate.py`, MIT's); the two presentations that need them are skipped for
a model whose practice texts failed their gate.

Exit status 3 is a clean stop before the time limit; saved items are kept and a rerun continues.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

from wf.research.bg.score import HEAD_TOL_MAX, HEAD_TOL_MEDIAN, Head, readout
from wf.research.ls import encode as E
from wf.research.ls.models import ROSTER
from wf.research.ls.score import (append_jsonl, environment, file_sha, git_state, gpu_name, load_model, read_jsonl,
                                  repair_tail, write_atomic)
from wf.research.md import build as B

FROZEN = Path(__file__).with_name("frozen.json")
PARTITIONS = tuple(B.N_ITEMS)


def scored_units(part: str, skip: tuple[str, ...]) -> list[B.Unit]:
    return [u for u in B.units(part) if u.pres not in skip]


def skipped(root: Path, model: str, partition: str) -> tuple[str, ...]:
    """The presentations left out of the evaluation, read from the gate file written before it."""
    if partition != "evaluation":
        return ()
    g = json.loads((root / "gates" / f"{model}.json").read_text())
    if not g["evaluate"]:
        raise SystemExit(f"{model}: the practice gate did not release the evaluation")
    return () if g["texts"]["pass"] else B.GENERATING


def score_item(it: dict, scorer: Callable, writer: Callable, skip: tuple[str, ...]) -> dict:
    """One item's record: the model's texts, then every prompt. `scorer(messages)`, `writer(list of messages)`."""
    part, chan = B.part_of(it), B.chan_of(B.part_of(it))
    t0 = time.time()
    cells = () if set(B.GENERATING) <= set(skip) else B.gen_cells(part)
    texts = dict(zip([c.key for c in cells], writer([B.gen_messages(it, c, chan) for c in cells]))) if cells else {}
    t1 = time.time()
    res = {}
    for u in scored_units(part, skip):
        gen = None
        if u.pres in B.GENERATING:
            gen = texts[B.Cell("", u.pt.r, u.pt.q, u.pt.cue, u.pt.hist).key]["text"]
        v = scorer(B.messages(it, u, gen))
        if not (math.isfinite(v["lp_yes"]) and math.isfinite(v["lp_no"])):
            raise SystemExit(f"{it['id']} {u.key}: non-finite readout")
        res[u.key] = v
    return {"item": it["id"], "unit_hash": B.unit_hash(it), "seconds_texts": round(t1 - t0, 3),
            "seconds_scores": round(time.time() - t1, 3), "texts": texts, "scores": res}


def score_units(items: list[dict], out: Path, scorer: Callable, writer: Callable, skip: tuple[str, ...] = (),
                stop_epoch: float = math.inf, gpu: str = "") -> tuple[int, bool]:
    """Every item not yet saved; (items added, finished). A saved item with other prompts stops the run."""
    sp = out / "scores.jsonl"
    repair_tail(sp)
    done = {r["item"]: r["unit_hash"] for r in read_jsonl(sp)}
    n_new, slowest = 0, 0.0
    for it in items:
        if it["id"] in done:
            if done[it["id"]] != B.unit_hash(it):
                raise SystemExit(f"{it['id']}: saved scores were made for different prompts")
            continue
        if time.time() + 1.5 * slowest > stop_epoch:
            return n_new, False
        t0 = time.time()
        append_jsonl(sp, {**score_item(it, scorer, writer, skip), "gpu": gpu})
        slowest = max(slowest, time.time() - t0)
        n_new += 1
    return n_new, True


def prompt_sha(partition: str) -> str:
    return json.loads(FROZEN.read_text())["items"][partition]["prompt_sha256"]


def mark_done(out: Path, partition: str, items: list[dict], skip: tuple[str, ...], meta: dict) -> None:
    recs = {r["item"]: r for r in read_jsonl(out / "scores.jsonl")}
    want = {u.key for u in scored_units(B.part_of(items[0]), skip)}
    bad = [t["id"] for t in items if t["id"] not in recs or recs[t["id"]]["unit_hash"] != B.unit_hash(t)
           or set(recs[t["id"]]["scores"]) != want]
    if bad or len(recs) != len(items):
        raise SystemExit(f"{out}: {len(bad)} items missing or incomplete; DONE not written")
    write_atomic(out / "DONE.json", {"n_items": len(items), "scores_sha256": file_sha(out / "scores.jsonl"), "skipped": list(skip),
                                     "prompt_sha256": B.G._hash([B.unit_hash(t) for t in items]),
                                     **{k: meta[k] for k in ("commit", "model", "revision", "gpu")}})


def is_done(root: Path, partition: str, model: str) -> bool:
    """A marker counts only for the prompts it was made with."""
    p = root / partition / model / "DONE.json"
    if not p.exists():
        return False
    if json.loads(p.read_text())["prompt_sha256"] != prompt_sha(partition):
        raise SystemExit(f"{p}: scored with different prompts; use a fresh runs folder")
    return True


def load_done(root: Path, partition: str, model: str) -> list[dict]:
    d = root / partition / model
    if not is_done(root, partition, model):
        raise SystemExit(f"{d}: not complete (no DONE.json)")
    if json.loads((d / "DONE.json").read_text())["scores_sha256"] != file_sha(d / "scores.jsonl"):
        raise SystemExit(f"{d}: scores changed after DONE.json")
    return read_jsonl(d / "scores.jsonl")


def load_partition(root: Path, partition: str) -> list[dict]:
    fz = json.loads(FROZEN.read_text())["items"][partition]
    return B.G.load_items(root / "items" / fz["file"], fz["sha256"])


def goal_free(it: dict) -> list[list[dict]]:
    """Prompts in which no task names an object."""
    return [B.messages(it, u) for u in B.units(B.part_of(it)) if u.pres in ("", "task_deleted") or u.pt.chan == "poster"]


def head_check(enc: Callable, head: Head, cands: tuple[int, int], it: dict) -> dict:
    """BG's check and tolerances on MD's prompts without a goal."""
    import statistics

    ms = goal_free(it)
    d, rep = [], []
    for m in ms[:: max(1, len(ms) // 28)]:
        ids = enc(m)
        lp, nat = head(ids)
        a = (lp[cands[0]] - lp[cands[1]]).item()
        d.append(abs(a - (nat[cands[0]] - nat[cands[1]]).item()))
        lp2, _ = head(ids)
        rep.append(abs(a - (lp2[cands[0]] - lp2[cands[1]]).item()))
    return {"n": len(d), "max": max(d), "median": statistics.median(d), "repeat_max": max(rep), "softcap": head.cap,
            "ok": max(d) <= HEAD_TOL_MAX and statistics.median(d) <= HEAD_TOL_MEDIAN and max(rep) == 0.0}


def noise(tok: Any, spec: Any, model: Any, root: Path) -> dict:
    """The same weights in float32 on prompts without a goal, against the saved bf16 scores: content log-odds, nats."""
    import torch

    it = load_partition(root, "smoke")[0]
    saved = {r["item"]: r["scores"] for r in load_done(root, "smoke", spec.tag)}[it["id"]]
    model.to(torch.float32)
    head, res, cands = Head(model), {}, None
    us = [u for u in B.units("evaluation") if u.pres == "task_deleted"]
    for u in us:
        ids, cands = E.encode(tok, spec, B.messages(it, u), cands)
        res[u.key] = readout(head(ids)[0], cands, len(ids))
    e = lambda s, k: s[k]["lp_yes"] - s[k]["lp_no"]  # noqa: E731
    d = [abs((e(res, k) - e(res, k[:-1] + "n")) - (e(saved, k) - e(saved, k[:-1] + "n"))) / 2 for k in res if k.endswith("|y")]
    return {"n_cells": len(d), "max_abs": max(d), "rms": math.sqrt(sum(x * x for x in d) / len(d))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.md.score")
    ap.add_argument("--model", required=True, choices=sorted(ROSTER))
    ap.add_argument("--partition", default="")
    ap.add_argument("--root", required=True)
    ap.add_argument("--stop-epoch", type=float, default=math.inf)
    ap.add_argument("--noise", action="store_true")
    a = ap.parse_args(argv)
    spec, root, parts = ROSTER[a.model], Path(a.root), [p for p in a.partition.split(",") if p]
    if not set(parts) <= set(PARTITIONS):
        raise SystemExit(f"unknown partition in {parts}")
    todo = [p for p in parts if not is_done(root, p, a.model)]
    if not todo and not a.noise:
        print(f"{a.model}: {parts} already done", flush=True)
        return 0
    if not git_state()["clean"]:
        raise SystemExit("the working tree has uncommitted changes: refused")
    if os.environ.get("WF_MOCK_SCORE"):
        raise SystemExit("mock scores are never written for MD")
    g, gpu = git_state(), gpu_name()
    for p in PARTITIONS:                     # one model stays on one card type, practice and evaluation included
        mp = root / p / a.model / "run_meta.json"
        if mp.exists() and json.loads(mp.read_text())["gpu"] != gpu:
            raise SystemExit(f"{a.model}: earlier scores were made on {json.loads(mp.read_text())['gpu']}, this card is {gpu}")
    t_load = time.time()
    tok, model, load_info = load_model(spec)
    load_s = round(time.time() - t_load, 1)
    if a.noise:
        write_atomic(root / "smoke" / a.model / "noise.json", noise(tok, spec, model, root))
        return 0
    from wf.research.md import generate as N

    head = Head(model)
    for p in todo:
        items, skip = load_partition(root, p), skipped(root, a.model, p)
        out = root / p / a.model
        out.mkdir(parents=True, exist_ok=True)
        it0 = items[0]
        tg = E.gate(tok, spec, [B.messages(it0, u, B.PLACEHOLDER) for u in B.units(B.part_of(it0))]
                    + [B.gen_messages(it0, c, B.chan_of(B.part_of(it0))) for c in B.gen_cells(B.part_of(it0))])
        write_atomic(out / "tokenization_gate.json", tg)
        if not tg["ok"]:
            raise SystemExit(f"tokenization gate failed: {tg['problems'][:3]}")
        cands = tuple(tg["candidates"])

        def enc(m: list[dict], cands=cands) -> list[int]:
            return E.encode(tok, spec, m, cands)[0]
        hc = head_check(enc, head, cands, it0)
        write_atomic(out / "head_check.json", hc)
        if not hc["ok"]:
            raise SystemExit(f"the float32 head disagrees with the model's own logits: {hc}")
        meta = {"study": "MD", "partition": p, "model": spec.tag, "revision": spec.revision, "spec": spec.record(),
                "commit": g["commit"], "tag": g["tag"], "gpu": gpu, "env": environment(model), "load": load_info,
                "head": "float32", "skipped": list(skip), "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
        mp = out / "run_meta.json"
        if mp.exists():
            old = json.loads(mp.read_text())
            for k in ("commit", "model", "revision", "skipped"):
                if old[k] != meta[k]:
                    raise SystemExit(f"{out}: {k} changed since the saved work")
        write_atomic(mp, meta)

        def scorer(m: list[dict], cands=cands) -> dict:
            ids = enc(m)
            return readout(head(ids)[0], cands, len(ids))

        def writer(ms: list[list[dict]]) -> list[dict]:
            return N.generate(tok, model, [enc(m) for m in ms], B.MAX_NEW, N.GEN_BATCH[a.model])
        t0 = time.time()
        n_new, finished = score_units(items, out, scorer, writer, skip, a.stop_epoch, gpu)
        append_jsonl(out / "timing.jsonl", {"load_s": load_s, "wall_s": round(time.time() - t0, 1), "gpu": gpu, "items": n_new})
        if not finished:
            print(f"{a.model} {p}: clean stop before the time limit after {n_new} new items", flush=True)
            return 3
        mark_done(out, p, items, skip, meta)
        print(f"{a.model} {p}: {len(items)} items complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
