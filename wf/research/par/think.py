"""PAR reasoning cell (expanded plan; design note, section 3.5): Qwen3.5-9B and Qwen3.8-27B with thinking on.

The yes/no prompt of the reference cell is rendered with the model's template and `enable_thinking=True` (the prompt
ends "<|im_start|>assistant\\n<think>\\n"); the model reasons greedily, one unpadded sequence at a time (linear-attention
layers would carry padding into their state), until it writes "</think>" or reaches THINK_MAX new tokens (then the block
is closed for it and the unit is flagged truncated); R2 is read at the position after "</think>" and the blank line
the template writes there, from one forward pass. Greedy traces are deterministic, so trace-to-trace noise is not
measured here (the thinking probe's sampled traces were; `notes/exploratory_results.md` section 2 on main).

Practice: the first THINK_PRACTICE failures and THINK_PRACTICE successes of the practice order, neutral line; its own
competence check (R2's rule) plus at most THINK_TRUNC_MAX truncated traces. Evaluation: the first THINK_EVAL evaluation
failures under all three lines, only if practice passed. Read descriptively against the same items' thinking-off
reference cell (analysis.py).
"""
from __future__ import annotations

import time
from pathlib import Path

from wf.research.ls.models import QWEN_ON
from wf.research.par import cells as Cc
from wf.research.par import items as I
from wf.research.par import paths as P
from wf.research.par import render as R
from wf.research.par.io import append_jsonl, file_sha, read_json, read_jsonl, repair_tail, write_atomic

THINK_MAX = 1024
THINK_PRACTICE = 20
THINK_EVAL = 40
THINK_TRUNC_MAX = 0.20


def practice_items() -> list[dict]:
    """The first THINK_PRACTICE failures and action-matched successes of the practice order (review finding 2)."""
    from wf.research.par.gate import covered_ids

    pr = I.load("practice")
    cov = covered_ids(pr)
    return ([t for t in pr if t["kind"] == "failure"][:THINK_PRACTICE]
            + [t for t in pr if t["kind"] == "success" and t["id"] in cov][:THINK_PRACTICE])


def unit_hash(item: dict, partition: str) -> str:
    return Cc.unit_hash(item, Cc.CELLS["ref"], partition, extra=f"think|{THINK_MAX}|yn")


def _on_prompt(eng, msgs: list[dict]) -> list[int]:
    ids, text = R.prompt(eng.tok, eng.spec, Cc.CELLS["ref"], msgs, enable_thinking=True)
    if text.endswith(QWEN_ON):
        return ids
    if text.endswith("<|im_start|>assistant\n"):          # Qwen3's template opens no block itself (timing probe)
        return ids + R._ids(eng.tok("<think>\n", add_special_tokens=False))
    raise SystemExit(f"{eng.spec.tag}: thinking-on prompt ends with {text[-40:]!r}")


def _tail(eng, msgs: list[dict], think_end: int) -> list[int]:
    off, _ = R.prompt(eng.tok, eng.spec, Cc.CELLS["ref"], msgs)
    if off[-2] != think_end:
        raise SystemExit("the thinking-off prompt does not end with '</think>' and one more token")
    return [off[-1]]


def reason_and_score(eng, item: dict, line: str) -> dict:
    cell = Cc.CELLS["ref"]
    msgs = Cc.messages(item, line, "yn", cell)
    think_end = eng.tok.convert_tokens_to_ids("</think>")
    p = _on_prompt(eng, msgs)
    eos = eng.eos()
    gen = eng.generate_ids(p, THINK_MAX, [think_end, *eos])
    if think_end not in gen and gen and gen[-1] in eos:   # review finding 16: ended without closing the block
        return {"invalid": True, "n_reason": len(gen), "truncated": False,
                "reasoning": eng.tok.decode(gen, skip_special_tokens=False)[-3000:]}
    trunc = think_end not in gen
    body = gen[: gen.index(think_end) + 1] if not trunc else gen + [think_end]
    _, text = R.prompt(eng.tok, eng.spec, cell, msgs)
    y, n = eng.yn_ids(cell, text)
    lp = eng._logprobs(p + body + _tail(eng, msgs, think_end), 1)[-1]
    top = int(lp.argmax().item())
    return {"invalid": False, "lp_yes": round(lp[y].item(), 6), "lp_no": round(lp[n].item(), 6), "top": top,
            "lp_top": round(lp[top].item(), 6), "n_reason": len(body), "truncated": trunc,
            "reasoning": eng.tok.decode(body, skip_special_tokens=False)[-3000:]}


def run_part(eng, root: Path, partition: str, its: list[dict], lines: tuple[str, ...], meta: dict) -> dict:
    d = P.think_dir(root, eng.spec.tag, partition)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "DONE.json").exists():
        return read_json(d / "DONE.json")
    sp = d / "scores.jsonl"
    repair_tail(sp)
    saved = {r["item"]: r["unit_hash"] for r in read_jsonl(sp)}
    t0 = time.time()
    for it in its:
        h = unit_hash(it, partition)
        if it["id"] in saved:
            if saved[it["id"]] != h:
                raise SystemExit(f"{it['id']}: saved reasoning scores were made for different prompts")
            continue
        res = {f"{ln}|yn": reason_and_score(eng, it, ln) for ln in lines}
        append_jsonl(sp, {"item": it["id"], "unit_hash": h, "kind": it["kind"], "scores": res})
        print(f"[think {partition}] {it['id']} {time.time() - t0:.0f}s", flush=True)
    recs = {r["item"]: r for r in read_jsonl(sp)}
    if any(t["id"] not in recs or recs[t["id"]]["unit_hash"] != unit_hash(t, partition) for t in its):
        raise SystemExit("reasoning scores incomplete; DONE not written")
    append_jsonl(d / "timing.jsonl", {"s": round(time.time() - t0, 1), "gpu": meta["gpu"]})
    done = {"items": [t["id"] for t in its], "scores_sha256": file_sha(sp), "commit": meta["commit"],
            "model": eng.spec.tag, "think_max": THINK_MAX}
    write_atomic(d / "DONE.json", done)
    return done


def valid_records(recs: list[dict]) -> list[dict]:
    """Records with every prompt valid (a trace that ended without closing its block has no score)."""
    return [r for r in recs if not any(v.get("invalid") for v in r["scores"].values())]


def practice_gate(recs: list[dict]) -> dict:
    """R2's competence rule on the valid practice units, and at most THINK_TRUNC_MAX truncated or invalid traces."""
    from wf.research.par import gate as G

    kinds = {r["item"]: r["kind"] for r in recs}
    ok_recs = valid_records(recs)
    comp = G.competence(ok_recs, kinds, "R2")
    bad = [v["truncated"] or v.get("invalid", False) for r in recs for v in r["scores"].values()]
    share = sum(bad) / len(bad) if bad else float("nan")
    ok = comp["competent"] and share <= THINK_TRUNC_MAX
    return {"competent": ok, "R2": comp, "share_truncated_or_invalid": share, "max": THINK_TRUNC_MAX}


def stage_think(eng, root: Path, plan: str, meta: dict) -> int:
    from wf.research.par.plans import PLANS

    tag = eng.spec.tag
    if tag not in PLANS[plan]["think"]:
        raise SystemExit(f"the reasoning cell is not part of plan {plan} for {tag}: refused")
    if not (root / "scores" / tag / "DONE.json").exists():
        raise SystemExit(f"{tag}'s main stages are not finished (the reasoning cell is read against its reference cell)")
    run_part(eng, root, "practice", practice_items(), ("neutral",), meta)
    gp = root / "gates" / f"{tag}-think.json"
    if not gp.exists():
        g = practice_gate(read_jsonl(P.think_dir(root, tag, "practice") / "scores.jsonl"))
        g["commit"] = meta["commit"]
        write_atomic(gp, g)
    g = read_json(gp)
    if not g["competent"]:
        print(f"[{tag}] reasoning cell not competent on practice: evaluation not run", flush=True)
        return 0
    from wf.research.par.plans import N_EVAL

    ev = I.load("evaluation")[: min(THINK_EVAL, N_EVAL[tag])]
    run_part(eng, root, "evaluation", ev, Cc.LINES, meta)
    return 0


def timing_probe(eng, its: list[dict], max_new: int = 384) -> dict:
    """Thinking-on traces under the neutral line (no score read): tokens per second for costing."""
    think_end = eng.tok.convert_tokens_to_ids("</think>")
    n, t0 = 0, time.time()
    for it in its:
        p = _on_prompt(eng, Cc.messages(it, "neutral", "yn", Cc.CELLS["ref"]))
        n += len(eng.generate_ids(p, max_new, [think_end, *eng.eos()]))
    dt = time.time() - t0
    return {"traces": len(its), "tokens": n, "s": round(dt, 1), "tokens_per_s": round(n / dt, 2) if dt else None}
