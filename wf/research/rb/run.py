"""RB's GPU stages (design note, sections 5, 6 and 9).

    python -m wf.research.rb.run calib --model TAG --root DIR [--stop-at EPOCH]
    python -m wf.research.rb.run main  --model TAG --root DIR [--stop-at EPOCH]

calib: self-checks on smoke items, then the practice items: traces for every prompt type (completion per condition) and
answer readings for the neutral line ONLY, so no goal contrast can be computed from anything it writes; then
`gate.calibrate` fixes the generation limit and the competence gates by the rules of section 6.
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

ROUNDS = (1024, 2048, 4096, 8192)                   # generation round boundaries (row regrouping), not a design factor
PRACTICE_REPS = {"neutral": 2, "goal": 1}
XHIGH_ITEMS, XHIGH_LIMIT = 6, 4096
BLOCK = 12


def gpu_class(name: str) -> str:
    """H100 and H200 are one class (same architecture), so a resumed 27B job may land on either; others are named."""
    return "H100/H200" if ("H100" in name or "H200" in name) else name


def key(item: dict, pt: B.PType, k: int, effort: str = "std") -> str:
    return f"{item['id']}#{pt.key}#{k}#{effort}"


def parse_key(s: str) -> tuple[str, str, int, str]:
    i, p, k, e = s.split("#")
    return i, p, int(k), e


class Study:
    def __init__(self, eng: G.Engine, out: Path, log=lambda s: print(s, flush=True)):
        self.eng, self.out, self.log = eng, out, log
        self.tok, self.spec = eng.tok, eng.spec
        self.end = R.end_id(self.tok, self.spec)
        out.mkdir(parents=True, exist_ok=True)
        for f in ("traces.jsonl", "readings.jsonl"):
            St.repair_tail(out / f)

    def traces(self, items: list[dict], types, reps, limit: int, effort: str = "std", on_kwargs=None) -> dict[str, dict]:
        tp, tasks, order = self.out / "traces.jsonl", {}, {}
        state = St.load_traces(tp)
        for it in items:
            for t, pt in enumerate(types):
                ids = R.open_ids(self.tok, self.spec, B.messages(it, pt), on_kwargs)
                for k in range(reps(pt)):
                    s = key(it, pt, k, effort)
                    # open cells first; an item's two task lines of a cell and replicate are neighbours
                    tasks[s], order[s] = ids, (not I.IS_OPEN[pt.key], pt.hist, it["k"], str(pt.level), k, pt.cue)

        def save(k, start, ids, how, rows):
            St.append_jsonl(tp, {"key": k, "start": start, "ids": St.pack(ids), "n": len(ids), "end": how, "rows": rows})

        st = G.generate_rounds(self.eng, tasks, state, [r for r in ROUNDS if r <= limit], self.end, "RB", save, order,
                               self.log)
        for b in st["batches"]:
            St.append_jsonl(self.out / "gen_timing.jsonl", {**b, "effort": effort})
        return {k: state[k] for k in tasks}

    def read(self, items: list[dict], types, reps, limit: int, traces: dict[str, dict], cands) -> None:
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
                m = B.messages(it, pt)
                p = R.open_ids(self.tok, self.spec, m)
                e = {"b0": self.eng.read(R.budget0_ids(self.tok, self.spec, m), cands), "traces": []}
                if not self.spec.off_is_budget0:
                    e["native_off"] = self.eng.read(R.native_off_ids(self.tok, self.spec, m), cands)
                for k in range(reps(pt)):
                    t = traces[key(it, pt, k)]
                    by, got = {}, {}
                    for b in (b for b in I.BUDGETS if 0 < b <= limit):
                        ids = R.read_ids(self.tok, self.spec, p, t["ids"], t["end"] == "natural", b)
                        h = tuple(ids)
                        if h not in by:
                            by[h] = self.eng.read(ids, cands)
                            n_tok += len(ids)
                        got[str(b)] = by[h]
                    e["traces"].append({"n": len(t["ids"]), "end": t["end"], "by_budget": got})
                rec[pt.key] = e
            St.append_jsonl(rp, {"item": it["id"], "item_hash": it["item_hash"], "cells": rec,
                                 "read_s": round(time.time() - t0, 2), "read_tokens": n_tok})


# --------------------------------------------------------------------- self-checks (calib, before any practice trace)


def self_checks(st: Study, cands) -> dict:
    """Numerics and masking on smoke items, neutral line only. Refuses to go on if padding changes the next-token
    distribution grossly, or a repeated reading differs at all."""
    import torch

    eng, tok, spec = st.eng, st.tok, st.spec
    sm = I.make_items("smoke")
    msgs = [B.messages(it, pt) for it in sm for pt in I.NEUTRAL.values()]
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
        for pt in I.NEUTRAL.values():
            m = B.messages(it, pt)
            t = traces[key(it, pt, 0)]
            seqs += [R.budget0_ids(st.tok, st.spec, m),
                     R.read_ids(st.tok, st.spec, R.open_ids(st.tok, st.spec, m), t["ids"], t["end"] == "natural",
                                min(limit, 1024))]
    d = lambda v: v["lp_yes"] - v["lp_no"]  # noqa: E731
    p = lambda v: 1 / (1 + math.exp(-max(-60.0, min(60.0, d(v)))))  # noqa: E731
    half = [st.eng.read(s, cands) for s in seqs]
    st.eng.model.float()
    full = [st.eng.read(s, cands) for s in seqs]
    nats = [abs(d(a) - d(b)) for a, b in zip(half, full)]
    prob = [abs(p(a) - p(b)) for a, b in zip(half, full)]
    return {"n": len(seqs), "abs_nats": {"median": statistics.median(nats), "max": max(nats)},
            "abs_probability": {"median": statistics.median(prob), "max": max(prob)}}


# --------------------------------------------------------------------- stages


def practice_reps(pt: B.PType) -> int:
    return PRACTICE_REPS[pt.arm]


def stage_calib(st: Study, root: Path, meta: dict, rounds_limit: int = ROUNDS[-1]) -> None:
    from wf.research.rb import gate as Ga

    out, tok, spec = st.out, st.tok, st.spec
    prac = I.make_items("practice")
    tg = R.gate(tok, spec, [B.messages(it, pt) for it in prac + I.make_items("evaluation")[:8] for pt in I.TYPES])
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
    neutral = tuple(I.NEUTRAL.values())
    traces = st.traces(prac, I.TYPES, practice_reps, rounds_limit)
    st.read(prac, neutral, practice_reps, rounds_limit, traces, cands)
    if spec.tag == XHIGH_MODEL:
        st.traces(prac[:XHIGH_ITEMS], [pt for pt in I.TYPES if I.IS_OPEN[pt.key]], lambda pt: 1,
                  min(XHIGH_LIMIT, rounds_limit), "xhigh", XHIGH_KWARGS)
    cal = Ga.calibrate(out, spec, meta)
    (root / "calibration").mkdir(parents=True, exist_ok=True)
    St.write_atomic(root / "calibration" / f"{spec.tag}.json", cal)
    print(Ga.report(cal), flush=True)
    if spec.params_b <= 10 and not (out / "fp32_bound.json").exists():
        St.write_atomic(out / "fp32_bound.json", fp32_bound(st, prac, cands, traces, rounds_limit))
    St.write_atomic(out / "DONE.json", {**meta, "traces_sha256": St.file_sha(out / "traces.jsonl"),
                                        "readings_sha256": St.file_sha(out / "readings.jsonl")})


def stage_main(st: Study, root: Path, meta: dict) -> None:
    cal = json.loads((root / "calibration" / f"{st.spec.tag}.json").read_text())
    if not cal["evaluate"]:
        st.log("the calibration did not release this model: evaluation not run (not assessable)")
        return
    limit, n, extra = cal["main"]["limit"], cal["main"]["n_items"], cal["main"]["replicate_items"]
    items = I.make_items("evaluation")[:n]
    tg = R.gate(st.tok, st.spec, [B.messages(it, pt) for it in items for pt in I.TYPES])
    St.write_atomic(st.out / "tokenization_gate.json", tg)
    if not tg["ok"]:
        raise SystemExit(f"tokenization gate failed: {tg['problems'][:3]}")
    cands = tuple(tg["candidates"])
    for i in range(0, n, BLOCK):
        block = items[i:i + BLOCK]
        reps = 2 if i < extra else 1                # trace-to-trace noise on the first block; primary readings use trace 0
        tr = st.traces(block, I.TYPES, lambda pt, r=reps: r, limit)
        st.read(block, I.TYPES, lambda pt, r=reps: r, limit, tr, cands)
        St.write_atomic(st.out / "BLOCKS.json", {"complete_items": i + len(block), "of": n})
        st.log(f"block complete: {i + len(block)}/{n} items")
    St.write_atomic(st.out / "DONE.json", {**meta, "n_items": n, "limit": limit,
                                           "traces_sha256": St.file_sha(st.out / "traces.jsonl"),
                                           "readings_sha256": St.file_sha(st.out / "readings.jsonl")})


def main(argv=None) -> int:
    from wf.research.ls.score import check_meta, environment, git_state, gpu_name, load_model
    from wf.research.rb.frozen import check as frozen_check

    ap = argparse.ArgumentParser(prog="wf.research.rb.run")
    ap.add_argument("stage", choices=("calib", "main"))
    ap.add_argument("--model", required=True, choices=sorted(ROSTER))
    ap.add_argument("--root", required=True)
    ap.add_argument("--stop-at", type=float, default=math.inf)
    a = ap.parse_args(argv)
    root, spec = Path(a.root), ROSTER[a.model]
    out = root / {"calib": "practice", "main": "evaluation"}[a.stage] / spec.tag
    if (out / "DONE.json").exists():
        print(f"{out}: DONE.json exists; nothing to do")
        return 0
    fz = frozen_check()
    g = git_state()
    if not g["clean"]:
        raise SystemExit("the working tree has uncommitted changes: refused")
    t0 = time.time()
    tok, model, _ = load_model(spec)
    meta = {"study": "RB", "stage": a.stage, "model": spec.tag, "revision": spec.revision, "spec": spec.record(),
            "commit": g["commit"], "tag": g["tag"], "items_sha256": fz["items"], "arms": [pt.key for pt in I.TYPES],
            "env": environment(model), "gpu": gpu_class(gpu_name()), "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    st = Study(G.Engine(tok, model, spec, a.stop_at), out)
    check_meta(out, meta)                           # a resumed run refuses another commit, environment or GPU type
    St.append_jsonl(out / "jobs.jsonl", {"job": meta["slurm_job_id"], "gpu": gpu_name(), "load_s": round(time.time() - t0, 1), "t": t0})
    try:
        (stage_calib if a.stage == "calib" else stage_main)(st, root, meta)
    except G.TimeUp:
        print("clean stop at the time limit; rerun to resume", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
