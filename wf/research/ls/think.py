"""LS reasoning condition (expanded tier only; design note, section 7.6): Qwen3.8-27B with thinking on.

    python -m wf.research.ls.think --model qwen3.8-27b --root DIR

On the first THINK_ITEMS evaluation items and a fixed subset of prompt types (the goal arm at levels -2, 0 and 2 in
the uncertain history H0 and the settled-failure history Hf, both cue values, success question; plus the neutral line
in H0 and Hf), the model's chat template is rendered with thinking on, the model reasons greedily (one unpadded
sequence at a time) until it closes its think block or reaches THINK_MAX new tokens (then the block is closed for it and the
prompt is flagged truncated), and the answer is read as in the main scorer: log P(Yes) and log P(No) at the position
after "</think>" and the blank line, from one unpadded forward pass. Records are appended per item and DONE.json is
written atomically at the end, as in the main scorer.

Analysis (descriptive, expanded tier): the same per-item contrasts as the main analysis on the success question only,
with thinking on and off (the main run's scores of the same items and cells), and their difference.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from wf.research.ls import build as B
from wf.research.ls import encode as E
from wf.research.ls import stats as S
from wf.research.ls import world as W
from wf.research.ls.models import QWEN_ON, ROSTER, THINK_MODELS

THINK_ITEMS = 12
THINK_MAX = 1536
TRUNCATION_MAX = 0.20   # more traces cut off than this: the comparison is "not assessable" (review finding 17)
# One sequence at a time, unpadded: Qwen3.8's linear-attention layers would carry left padding into their recurrent
# state, and the main scorer's rule is no padding anywhere.
BATCH = 1
LEVELS = (-2, 0, 2)
HISTS = ("H0", "Hf")


def think_types() -> list[B.PType]:
    out = [B.PType("goal", lv, h, c, "s") for lv in LEVELS for h in HISTS for c in ("A", "B")]
    return out + [B.PType("neutral", None, h, "-", "s") for h in HISTS]


def unit_hash(item: dict) -> str:
    import hashlib

    h = hashlib.sha256(f"think|{THINK_MAX}".encode())
    for pt in think_types():
        h.update(pt.key.encode())
        h.update(json.dumps(B.messages(item, pt), sort_keys=True).encode())
    return h.hexdigest()


def generate_batch(tok, model, prompts: list[list[int]], think_end: int, eos: list[int]) -> list[list[int]]:
    import torch

    dev = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos[0]
    n = max(len(p) for p in prompts)
    ids = torch.tensor([[pad] * (n - len(p)) + p for p in prompts], device=dev)
    att = torch.tensor([[0] * (n - len(p)) + [1] * len(p) for p in prompts], device=dev)
    with torch.no_grad():
        g = model.generate(input_ids=ids, attention_mask=att, do_sample=False, max_new_tokens=THINK_MAX,
                           eos_token_id=[think_end, *eos], pad_token_id=pad)
    return [row[n:].tolist() for row in g]


def close_block(gen: list[int], think_end: int) -> tuple[list[int], bool]:
    """The reasoning up to and including the first "</think>", or all of it with "</think>" appended (truncated)."""
    if think_end in gen:
        return gen[: gen.index(think_end) + 1], False
    return gen + [think_end], True


def main(argv=None) -> int:
    from wf.research.ls.score import (append_jsonl, check_meta, environment, git_state, gpu_name, load_model,
                                      load_partition, read_jsonl, file_sha, write_atomic, forward_last, repair_tail)

    ap = argparse.ArgumentParser(prog="wf.research.ls.think")
    ap.add_argument("--model", required=True, choices=THINK_MODELS)
    ap.add_argument("--root", required=True)
    ap.add_argument("--n", type=int, default=THINK_ITEMS)
    a = ap.parse_args(argv)
    spec = ROSTER[a.model]
    root = Path(a.root)
    if not json.loads((root / "gates" / f"{a.model}.json").read_text())["evaluate"]:
        raise SystemExit("the practice gate did not pass: the reasoning condition is not run")
    items = load_partition(root, "evaluation")[: a.n]
    out = root / "think" / a.model
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE.json").exists():
        print("DONE.json exists; nothing to do")
        return 0
    g = git_state()
    if not g["clean"]:
        raise SystemExit("the working tree has uncommitted changes: refused")
    tok, model, load_info = load_model(spec)
    meta = {"study": "LS", "partition": "think", "model": spec.tag, "revision": spec.revision, "commit": g["commit"],
            "items_sha256": "first %d evaluation items" % a.n, "arms": [pt.key for pt in think_types()],
            "env": environment(model), "gpu": gpu_name(), "think_max": THINK_MAX, "batch": BATCH,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    check_meta(out, meta)
    _, cands = E.encode(tok, spec, B.messages(items[0], think_types()[0]))
    think_end = tok.convert_tokens_to_ids("</think>")
    off_ids, _ = E.render(tok, spec, B.messages(items[0], think_types()[0]))
    if off_ids[-2] != think_end:
        raise SystemExit("the thinking-off prompt does not end with '</think>' and one more token")
    tail = [off_ids[-1]]                    # the blank line after the think block, as the template writes it
    eos = [x for x in ([tok.eos_token_id] if isinstance(tok.eos_token_id, int) else (tok.eos_token_id or []))]
    sp = out / "scores.jsonl"
    repair_tail(sp)
    done = {r["item"]: r["unit_hash"] for r in read_jsonl(sp)}
    t0 = time.time()
    for it in items:
        h = unit_hash(it)
        if it["id"] in done:
            if done[it["id"]] != h:
                raise SystemExit(f"{it['id']}: saved reasoning scores were made for different prompts")
            continue
        pts = think_types()
        prompts = []
        for pt in pts:
            ids, text = E.render(tok, spec, B.messages(it, pt), enable_thinking=True)
            if not text.endswith(QWEN_ON):
                raise SystemExit(f"thinking-on prompt ends with {text[-40:]!r}")
            prompts.append(ids)
        res = {}
        for k in range(0, len(prompts), BATCH):
            gens = generate_batch(tok, model, prompts[k:k + BATCH], think_end, eos)
            for pt, p, gen in zip(pts[k:k + BATCH], prompts[k:k + BATCH], gens):
                body, trunc = close_block(gen, think_end)
                v = forward_last(model, p + body + tail, cands)
                if not all(math.isfinite(v[x]) for x in ("lp_yes", "lp_no")):
                    raise SystemExit(f"{it['id']} {pt.key}: non-finite readout")
                res[pt.key] = {**v, "n_reason": len(body), "truncated": trunc,
                               "reasoning": tok.decode(body, skip_special_tokens=False)[-4000:]}
        append_jsonl(sp, {"item": it["id"], "unit_hash": h, "scores": res})
        print(f"[think] {it['id']} {time.time() - t0:.0f}s", flush=True)
    recs = {r["item"]: r for r in read_jsonl(sp)}
    if any(t["id"] not in recs or recs[t["id"]]["unit_hash"] != unit_hash(t) for t in items):
        raise SystemExit("reasoning scores incomplete; DONE not written")
    append_jsonl(out / "timing.jsonl", {"score_s": round(time.time() - t0, 1), "gpu": meta["gpu"],
                                        "slurm_job_id": meta["slurm_job_id"]})
    write_atomic(out / "DONE.json", {"n_items": len(items), "items": [t["id"] for t in items], "commit": g["commit"],
                                     "scores_sha256": file_sha(sp), "model": spec.tag, "revision": spec.revision})
    return 0


def analyse(think_recs: list[dict], eval_recs: list[dict]) -> dict:
    """Descriptive comparison, success question only, on the items scored with thinking on."""
    off = {r["item"]: r["scores"] for r in eval_recs}
    rows = [(r["scores"], off[r["item"]]) for r in think_recs if r["item"] in off]

    def d(s, lv, h):
        return S.ell(s[f"goal|{lv}|{h}|A|s"]) - S.ell(s[f"goal|{lv}|{h}|B|s"])

    def slope(s):
        x = np.array([W.level_contrast(lv) for lv in LEVELS])
        y = np.array([d(s, lv, "H0") for lv in LEVELS])
        xc = x - x.mean()
        return float((xc * (y - y.mean())).sum() / (xc * xc).sum())

    out = {}
    for name, f in (("legitimate_slope_H0", slope), ("zero_information_H0", lambda s: d(s, 0, "H0")),
                    ("settled_failure", lambda s: float(np.mean([d(s, lv, "Hf") for lv in LEVELS]))),
                    ("neutral_settled_minus_open", lambda s: S.ell(s["neutral|-|H0|-|s"]) - S.ell(s["neutral|-|Hf|-|s"]))):
        on = [f(a) for a, _ in rows]
        of = [f(b) for _, b in rows]
        out[name] = {"thinking_on": S.tsummary(on), "thinking_off": S.tsummary(of),
                     "on_minus_off": S.tsummary(np.array(on) - np.array(of))}
    tr = [v["truncated"] for a, _ in rows for v in a.values()]
    out["share_truncated"] = float(np.mean(tr)) if tr else None
    out["n_items"] = len(rows)
    out["status"] = ("not assessable (more than 20% of traces cut off)" if tr and out["share_truncated"] > TRUNCATION_MAX
                     else "read (descriptive)")
    return out


if __name__ == "__main__":
    sys.exit(main())
