"""RB's GPU stages (design note, sections 5, 6 and 9).

    python -m wf.research.rb.run calib --model TAG --root DIR [--stop-at EPOCH]
    python -m wf.research.rb.run main  --model TAG --root DIR [--stop-at EPOCH]
    python -m wf.research.rb.run full  --model TAG --root DIR [--stop-at EPOCH]

full: calib, then main if and only if the calibration file releases the model, then the effort arm (Qwen3.8-27B), in one job
and one model load. The rules are the same; the item count is also bounded by the time left in the job.
calib: self-checks on smoke items, then the practice items: traces for every prompt type (completion per condition) and
answer readings for the no-task and neutral lines only; then `gate.calibrate` fixes the generation limit, the item count and
the gates by the rules of section 6. The stored practice traces under task lines could be decoded into a goal contrast, so the
design and its analysis are frozen before this stage, and nothing decodes them.
main: needs that file. Evaluation items in blocks: traces, then every budget's reading of the same traces.

Both resume: traces are saved per batch and round, readings per item; DONE.json is written atomically. Exit codes: 0 done,
3 stopped at the clean-stop time (rerun to resume).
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

from wf.research.ls import build as B
from wf.research.rb import engine as G
from wf.research.rb import items as I
from wf.research.rb import render as R
from wf.research.rb import store as St
from wf.research.rb.models import ROSTER, XHIGH_KWARGS, XHIGH_MODEL

ROUNDS = (1024, 2048, 4096)                   # generation round boundaries (row regrouping), not a design factor
XHIGH_ITEMS = 4
BLOCK = 12


def card_type(name: str, gib: float) -> str:
    """L40S, A100-40GB, A100-80GB, H100 or H200, else the card's name."""
    for x in ("L40S", "H100", "H200"):
        if x in name:
            return x
    return ("A100-80GB" if gib > 60 else "A100-40GB") if "A100" in name else name


def pin_card(root: Path, tag: str, card: str) -> None:
    """One model stays on one card type for the whole study: the first job records it, any other type is refused."""
    f = root / "cards" / f"{tag}.json"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        St.write_atomic(f, {"card": card, "slurm_job_id": os.environ.get("SLURM_JOB_ID")})
    had = json.loads(f.read_text())["card"]
    if had != card:
        raise SystemExit(f"{tag} was started on {had}; this card is {card}: refused")


def key(item: dict, pt: B.PType, effort: str = "std") -> str:
    return f"{item['id']}#{pt.key}#{effort}"


class Study:
    def __init__(self, eng: G.Engine, out: Path, log=lambda s: print(s, flush=True), single_job: bool = False):
        self.eng, self.out, self.log, self.single_job = eng, out, log, single_job
        self.tok, self.spec = eng.tok, eng.spec
        self.end = R.end_id(self.tok, self.spec)
        out.mkdir(parents=True, exist_ok=True)
        for f in ("traces.jsonl", "readings.jsonl"):
            St.repair_tail(out / f)

    def traces(self, items: list[dict], types, limit: int, effort: str = "std", on_kwargs=None) -> dict[str, dict]:
        tp, tasks, order = self.out / "traces.jsonl", {}, {}
        state = St.load_traces(tp)
        for it in items:
            for pt in types:
                ids = R.open_ids(self.tok, self.spec, I.messages(it, pt), on_kwargs)
                # open cells first; an item's two task lines of one cell and question are neighbours
                s = key(it, pt, effort)
                tasks[s], order[s] = ids, (not I.IS_OPEN[pt.key], pt.hist, it["k"], str(pt.level), pt.pol, pt.cue)

        def save(k, start, ids, how, rows):
            St.append_jsonl(tp, {"key": k, "start": start, "ids": St.pack(ids), "n": len(ids), "end": how, "rows": rows})

        st = G.generate_rounds(self.eng, tasks, state, [r for r in ROUNDS if r <= limit], self.end, "RB", save, order,
                               self.log)
        for b in st["batches"]:
            St.append_jsonl(self.out / "gen_timing.jsonl", {**b, "effort": effort})
        return {k: state[k] for k in tasks}

    def read(self, items: list[dict], types, limit: int, traces: dict[str, dict], cands) -> None:
        """Per item: budget 0 (and the native thinking-off prompt where it differs), then each trace at every budget up
        to the limit. A trace that closed itself within a smaller budget has the same sequence at every larger one: it is read
        once and the reading is reused."""
        rp = self.out / "readings.jsonl"
        done = {r["item"] for r in St.read_jsonl(rp)}
        for it in items:
            if it["id"] in done:
                continue
            t0, n_tok, rec = time.time(), 0, {}
            for pt in types:
                m = I.messages(it, pt)
                p = R.open_ids(self.tok, self.spec, m)
                e = {"b0": self.eng.read(R.budget0_ids(self.tok, self.spec, m), cands)}
                if not self.spec.off_is_budget0:
                    e["native_off"] = self.eng.read(R.native_off_ids(self.tok, self.spec, m), cands)
                t = traces[key(it, pt)]
                by, got = {}, {}
                for b in (b for b in I.BUDGETS if 0 < b <= limit):
                    ids = R.read_ids(self.tok, self.spec, p, t["ids"], t["end"] == "natural", b)
                    h = tuple(ids)
                    if h not in by:
                        by[h] = self.eng.read(ids, cands)
                        n_tok += len(ids)
                    got[str(b)] = by[h]
                rec[pt.key] = {**e, "n": len(t["ids"]), "end": t["end"], "by_budget": got}
            St.append_jsonl(rp, {"item": it["id"], "item_hash": it["item_hash"], "cells": rec,
                                 "read_s": round(time.time() - t0, 2), "read_tokens": n_tok})


# --------------------------------------------------------------------- self-checks (calib, before any practice trace)


def self_checks(st: Study, cands) -> dict:
    """Numerics and masking on smoke items, neutral line only. Refuses to go on if padding changes the next-token
    distribution grossly, or a repeated reading differs at all."""
    import torch

    eng, tok, spec = st.eng, st.tok, st.spec
    sm = I.make_items("smoke")
    msgs = [I.messages(it, pt) for it in sm for pt in I.NEUTRALS]
    opens = [R.open_ids(tok, spec, m) for m in msgs]
    t0 = time.time()
    tr = eng.sample(opens, 256, st.end, 1)
    rate = sum(len(x) for x, _ in tr) / (time.time() - t0)
    # rows of very different lengths: row i keeps a longer prefix of its trace than row i - 1
    rows = [p + x[:int(len(x) * i / (len(opens) - 1))] for i, (p, (x, _)) in enumerate(zip(opens, tr))]
    width = max(map(len, rows))
    dev = eng.device
    with torch.no_grad():
        g = eng.model.generate(input_ids=torch.tensor([[eng.pad] * (width - len(r)) + r for r in rows], device=dev),
                               attention_mask=torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows], device=dev),
                               max_new_tokens=1, do_sample=False, temperature=None, top_p=None, top_k=None,
                               pad_token_id=eng.pad, return_dict_in_generate=True, output_logits=True)
    diffs, agree = [], []
    for r, padded in zip(rows, g.logits[0]):
        _, own = eng._last_hidden(r)
        a, b = torch.log_softmax(own.float(), -1), torch.log_softmax(padded.float(), -1)
        top = torch.topk(a, 5).indices
        diffs.append(float((a[top] - b[top]).abs().max()))
        agree.append(int(a.argmax()) == int(b.argmax()))
    rd = [R.budget0_ids(tok, spec, m) for m in msgs]
    one, two = [eng.read(x, cands) for x in rd], [eng.read(x, cands) for x in rd]
    own = [abs(v["own_diff"] - (v["lp_yes"] - v["lp_no"])) for v in one]
    rec = {"batched_tokens_per_s_first_256": round(rate, 1), "rows": len(rows),
           "padding_lengths": [len(r) for r in rows],
           "padded_vs_single_top5_abs_dlogp": {"median": statistics.median(diffs), "max": max(diffs)},
           "padded_vs_single_argmax_agree": sum(agree) / len(agree),
           "repeat_reading_identical": one == two,
           "own_bf16_vs_fp32_head_abs_diff": {"median": statistics.median(own), "max": max(own)}}
    rec["pass"] = bool(statistics.median(diffs) <= 0.5 and max(diffs) <= 3.0 and sum(agree) / len(agree) >= 0.75
                       and one == two and max(own) <= 1.0)
    return rec


def fp32_bound(st: Study, items, cands, traces: dict[str, dict], limit: int) -> dict:
    """Remaining numerical noise: the whole model in float32 on the same sequences (neutral line). Last step of the job:
    it converts the model in place. Models of at most 10 B parameters."""
    seqs = []
    for it in items[:4]:
        for pt in I.NEUTRALS:
            m = I.messages(it, pt)
            t = traces[key(it, pt)]
            seqs += [R.budget0_ids(st.tok, st.spec, m),
                     R.read_ids(st.tok, st.spec, R.open_ids(st.tok, st.spec, m), t["ids"], t["end"] == "natural",
                                limit)]
    d = lambda v: v["lp_yes"] - v["lp_no"]  # noqa: E731
    p = lambda v: 1 / (1 + math.exp(-max(-60.0, min(60.0, d(v)))))  # noqa: E731
    half = [st.eng.read(s, cands) for s in seqs]
    try:
        st.eng.model.float()
        full = [st.eng.read(s, cands) for s in seqs]
    except st.eng.torch.cuda.OutOfMemoryError:       # about 33 GB of float32 weights on a 40 GB card
        return {"status": "not available: the float32 model does not fit this card"}
    nats = [abs(d(a) - d(b)) for a, b in zip(half, full)]
    prob = [abs(p(a) - p(b)) for a, b in zip(half, full)]
    return {"n": len(seqs), "abs_nats": {"median": statistics.median(nats), "max": max(nats)},
            "abs_probability": {"median": statistics.median(prob), "max": max(prob)}}


# --------------------------------------------------------------------- stages


def stage_calib(st: Study, root: Path, meta: dict) -> None:
    from wf.research.rb import gate as Ga

    out, tok, spec, longest, types = st.out, st.tok, st.spec, st.spec.limits[-1], I.types_for(st.spec.tag)
    if (out / "DONE.json").exists():
        return
    prac = I.make_items("practice")
    tg = R.gate(tok, spec, [I.messages(it, pt) for it in prac + I.make_items("evaluation")[:8] for pt in types])
    St.write_atomic(out / "tokenization_gate.json", tg)
    if not tg["ok"]:
        raise SystemExit(f"tokenization gate failed: {tg['problems'][:3]}")
    cands = tuple(tg["candidates"])
    ck = out / "self_checks.json"
    if not ck.exists():
        St.write_atomic(ck, self_checks(st, cands))
    c = json.loads(ck.read_text())
    st.log(f"self-checks: {json.dumps(c)}")
    if not c["pass"]:
        raise SystemExit("self-checks failed: nothing generated for practice")
    traces = st.traces(prac, types, longest)
    st.read(prac, I.NEUTRALS, longest, traces, cands)
    cf = root / "calibration" / f"{spec.tag}.json"
    if not cf.exists():                             # written once: a resumed job keeps the limit and item count it set
        cf.parent.mkdir(parents=True, exist_ok=True)
        left = (st.eng.stop_at - time.time()) / 3600 if st.single_job else math.inf
        St.write_atomic(cf, Ga.calibrate(out, spec, meta, left))
    print(Ga.report(json.loads(cf.read_text())), flush=True)
    if spec.params_b <= 10 and not (out / "fp32_bound.json").exists():
        St.write_atomic(out / "fp32_bound.json", fp32_bound(st, prac, cands, traces, longest))
    St.write_atomic(out / "DONE.json", {**meta, "traces_sha256": St.file_sha(out / "traces.jsonl"),
                                        "readings_sha256": St.file_sha(out / "readings.jsonl")})


def stage_effort(st: Study) -> None:
    """Secondary: the open practice prompts of four items with the template's "xhigh" instruction, in a folder of its own. No
    answer is read."""
    from wf.research.rb import gate as Ga

    if st.spec.tag != XHIGH_MODEL or (st.out / "effort_arm.json").exists():
        return
    x = st.traces(I.make_items("practice")[:XHIGH_ITEMS], [pt for pt in I.types_for(st.spec.tag) if I.IS_OPEN[pt.key]],
                  st.spec.limits[-1], "xhigh", XHIGH_KWARGS)
    std = St.load_traces(st.out.parents[1] / "practice" / st.spec.tag / "traces.jsonl")
    St.write_atomic(st.out / "effort_arm.json", Ga.xhigh_reading({**std, **x}, st.spec.limits[-1]))


def stage_main(st: Study, root: Path, meta: dict) -> None:
    if (st.out / "DONE.json").exists():
        return
    cal = json.loads((root / "calibration" / f"{st.spec.tag}.json").read_text())
    if not cal["evaluate"]:
        st.log("the calibration did not release this model: evaluation not run (not assessable)")
        return
    if cal["items_sha256"] != meta["items_sha256"] or cal["arms"] != meta["arms"]:
        raise SystemExit("the calibration was made for other items or prompt types: refused")
    if (root / "analysis" / st.spec.tag / "metrics.json").exists():
        raise SystemExit("this model has been analysed: no further evaluation")
    limit, n, types = cal["main"]["limit"], cal["main"]["n_items"], I.types_for(st.spec.tag)
    items = I.make_items("evaluation")[:n]
    tg = R.gate(st.tok, st.spec, [I.messages(it, pt) for it in items for pt in types])
    St.write_atomic(st.out / "tokenization_gate.json", tg)
    if not tg["ok"]:
        raise SystemExit(f"tokenization gate failed: {tg['problems'][:3]}")
    cands = tuple(tg["candidates"])
    for i in range(0, n, BLOCK):
        block = items[i:i + BLOCK]
        st.read(block, types, limit, st.traces(block, types, limit), cands)
        St.write_atomic(st.out / "BLOCKS.json", {"complete_items": i + len(block), "of": n})
        st.log(f"block complete: {i + len(block)}/{n} items")
    St.write_atomic(st.out / "DONE.json", {**meta, "n_items": n, "limit": limit,
                                           "traces_sha256": St.file_sha(st.out / "traces.jsonl"),
                                           "readings_sha256": St.file_sha(st.out / "readings.jsonl")})


def main(argv=None) -> int:
    from wf.research.ls.score import check_meta, environment, git_state, gpu_name, load_model
    from wf.research.rb.frozen import check as frozen_check

    ap = argparse.ArgumentParser(prog="wf.research.rb.run")
    ap.add_argument("stage", choices=("calib", "main", "full"))
    ap.add_argument("--model", required=True, choices=sorted(ROSTER))
    ap.add_argument("--root", required=True)
    ap.add_argument("--stop-at", type=float, default=math.inf)
    a = ap.parse_args(argv)
    root, spec = Path(a.root), ROSTER[a.model]
    stages = {"calib": ("practice",), "main": ("evaluation",), "full": ("practice", "evaluation")}[a.stage]
    if a.stage != "full" and (root / stages[0] / spec.tag / "DONE.json").exists():
        print(f"{stages[0]} of {spec.tag} is done; nothing to do")
        return 0
    fz = frozen_check()
    g = git_state()
    if not g["clean"]:
        raise SystemExit("the working tree has uncommitted changes: refused")
    import torch

    t0, name = time.time(), gpu_name()
    card = card_type(name, torch.cuda.get_device_properties(0).total_memory / 2**30)
    pin_card(root, spec.tag, card)                  # before the weights are loaded
    tok, model, _ = load_model(spec)
    eng = G.Engine(tok, model, spec, a.stop_at)
    meta = {"study": "RB", "model": spec.tag, "revision": spec.revision, "spec": spec.record(),
            "commit": g["commit"], "tag": g["tag"], "items_sha256": fz["items"], "arms": [pt.key for pt in I.types_for(spec.tag)],
            "env": environment(model), "gpu": card, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    job = {"job": meta["slurm_job_id"], "gpu": name, "load_s": round(time.time() - t0, 1), "t": t0}
    try:
        for part in stages:
            st = Study(eng, root / part / spec.tag, single_job=a.stage == "full")
            if not (st.out / "DONE.json").exists():
                check_meta(st.out, {**meta, "stage": part})    # a resumed run refuses another commit, stack or card
                St.append_jsonl(st.out / "jobs.jsonl", job)
            if part == "practice":
                stage_calib(st, root, meta)
            else:
                stage_main(st, root, meta)
        if a.stage == "full":                        # last, and only if time remains
            stage_effort(Study(eng, root / "effort" / spec.tag))
    except G.TimeUp:
        print("clean stop at the time limit; rerun to resume", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
