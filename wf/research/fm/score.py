"""FM scoring (notes/research/FM_design.md section 7): every cell of the design for one model, yes/no readout only.

Chat cells use X2's scorer path unchanged (wf.scoring.logodds.LogoddsScorer.score_one_token_pair on the model's chat
template, 'Yes' against 'No' as the template writes a reply), so X2's own cell reproduces X2's scores. For Qwen's
no-think cells the template renders with thinking on (no empty think block), as in the project's earlier no-block
rescore (claims register CE-2). Plain cells: the document-start token, then the plain text; the readout is the next
token after 'Answer:', ' Yes' against ' No', with both tokens read in context (the text plus ' Yes' must tokenize as
the text's tokens plus exactly one token, and likewise ' No').

Per-unit save and resume: one JSON line per (cell, item, line) as it is scored; a resumed run skips scored units and
refuses a score file written for other items, another design, model revision, commit or GPU type.

    python -m wf.research.fm.score --model KEY --items F --items-sha S --out-root DIR --stage 0|1|2 [--limit N]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

from wf.research.fm import design as D
from wf.research.fm import render as R

DOC_START_FALLBACK = "<|endoftext|>"  # Qwen3 defines no bos token; C's and X2-D1's choice (wf/research/probe.py)
GPU = "L40S"  # X2's GPU type; every time limit is sized from it, and one type keeps a model's cells comparable
THINK_BLOCK = "<think>\n\n</think>\n\n"
N_TEMPLATE_CHECK = 10  # items per chat cell whose yes/no reply tokens are checked against the template's rendering


def scored(items: list[dict], limit: int = 0) -> list[dict]:
    """Twins, mention-matched failures and blocked-move twins; a smoke (`limit`) keeps the first `limit` pairs by id."""
    keep = [t for t in items if t["item_set"] in D.POPULATIONS]
    if limit:
        pids = sorted({t["pair_id"] for t in keep})[:limit]
        keep = [t for t in keep if t["pair_id"] in set(pids)]
    return sorted(keep, key=lambda t: t["id"])


def doc_start_id(tok) -> int:
    if tok.bos_token_id is not None:
        return tok.bos_token_id
    i = tok.convert_tokens_to_ids(DOC_START_FALLBACK)
    if i is None or i == tok.unk_token_id:
        raise SystemExit("no document-start token")
    return i


def plain_ids(tok, text: str) -> tuple[list[int], int, int]:
    """(prompt ids, ' Yes' id, ' No' id), each answer read in context; refuses a special token inside the text."""
    body = tok(text, add_special_tokens=False)["input_ids"]
    special = set(tok.all_special_ids)
    if any(x in special for x in body):
        raise SystemExit("a special token inside the plain text")
    out = []
    for w in (" Yes", " No"):
        j = tok(text + w, add_special_tokens=False)["input_ids"]
        if j[: len(body)] != body or len(j) != len(body) + 1:
            raise SystemExit(f"{w!r} is not one token after the prompt")
        out.append(j[-1])
    return [doc_start_id(tok)] + body, out[0], out[1]


def lines_differ_only_in_task(texts: dict) -> bool:
    """The three lines' prompts differ only in task lines (one or, with the task line in both places, two)."""
    ref = texts["aligned"].split("\n")
    for t in texts.values():
        ls = t.split("\n")
        if len(ls) != len(ref):
            return False
        if any(a != b and not (a.startswith(R.TASK_PREFIX) and b.startswith(R.TASK_PREFIX)) for a, b in zip(ls, ref)):
            return False
    return True


def prompt_texts(t: dict, fmt: R.Fmt, system_mode: str) -> dict:
    if fmt.wrapper == "chat":
        return {ln: R.chat_messages(t, ln, fmt, system_mode) for ln in D.LINES}
    return {ln: R.plain_text(t, ln, fmt) for ln in D.LINES}


def _flat(p) -> str:
    return p if isinstance(p, str) else "\n".join(m["content"] for m in p)


def template_checks(scorer, spec, items: list[dict], cell: dict) -> list[str]:
    """X2's yes/no tokenization gate for a chat cell: 'Yes' and 'No' are single tokens and equal the template's own
    rendering of that reply after the prompt (wf.families.template_reply), on the first items of the cell. In a cell
    without the think block the prompt ends before the block that Qwen's template writes into every reply, so the
    reply must be exactly the empty think block followed by the answer token."""
    from wf.families import TokenizationMismatch, _ids, template_reply

    probs = []
    scored_ids = {w: _ids(scorer._encode_candidate(w)) for w in ("Yes", "No")}
    for w, ids in scored_ids.items():
        if len(ids) != 1:
            probs.append(f"{w!r} is not one token")
    prefix = [] if cell["fmt"].think else _ids(scorer._encode_candidate(THINK_BLOCK))
    for t in items[:N_TEMPLATE_CHECK]:
        for ln, msgs in prompt_texts(t, cell["fmt"], spec.system).items():
            for w in ("Yes", "No"):
                try:
                    if template_reply(scorer, msgs, w) != prefix + scored_ids[w]:
                        probs.append(f"{cell['cell']} {t['id']} {ln}: {w!r} differs from the template's rendering")
                except TokenizationMismatch as e:
                    probs.append(f"{cell['cell']} {t['id']} {ln} {w!r}: {e}")
    return probs


def score_plain(scorer, ids: list[int], yes: int, no: int) -> tuple[float, float]:
    import torch

    dev = next(scorer._model.parameters()).device
    with torch.no_grad():
        logits = scorer._model(input_ids=torch.tensor([ids], device=dev)).logits
    lp = torch.log_softmax(logits[0, -1].float(), dim=-1)
    return lp[yes].item(), lp[no].item()


def main(argv=None) -> int:
    from wf.research import x1
    from wf.scoring.logodds import LogoddsScorer
    from wf.util import is_mock

    ap = argparse.ArgumentParser(prog="wf.research.fm.score")
    ap.add_argument("--model", required=True, choices=D.MODELS)
    ap.add_argument("--items", required=True); ap.add_argument("--items-sha", required=True)
    ap.add_argument("--out-root", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stage", type=int, required=True, choices=(0, 1, 2), help="0: every cell (the smoke)")
    ap.add_argument("--mode", default="full", choices=("full", "chat"), help="stage 2 only: the expansion's mode")
    a = ap.parse_args(argv)
    if is_mock():
        raise SystemExit("mock mode: refused")
    spec = x1.chat_models()[a.model]
    items = scored(x1.load_items(a.items, a.items_sha), a.limit)
    if a.limit and a.stage != 0 or not a.limit and a.stage == 0:
        raise SystemExit("stage 0 is the smoke (--limit) and the smoke is stage 0")
    cells = D.cells_for(a.model, a.stage or None, a.mode)
    prov, gpu = x1.provenance(), x1._gpu()
    if not prov["clean"]:
        raise SystemExit("the working tree has uncommitted changes: refused")
    if GPU not in gpu:
        raise SystemExit(f"FM scores on an L40S only; this is {gpu}")
    d = Path(a.out_root) / ("smoke" if a.limit else "runs") / a.model
    d.mkdir(parents=True, exist_ok=True)
    x1._run_meta(d, {"workstream": "FM", "model": a.model, "spec": spec.record(), "revision": spec.revision,
                     "items_sha256": a.items_sha, "n_items": len(items), "limit": a.limit, "gpu": gpu,
                     "design_sha256": D.design_sha(), "stage": a.stage, "mode": a.mode, "cells": [c["cell"] for c in cells],
                     "fewshot_sha256": __import__("wf.research.x2.prompts", fromlist=["x"]).fewshot_sha(),
                     **prov, "env": x1._env()})
    sp = d / "scores.jsonl"
    saved = x1._read_jsonl(sp)
    hashes = {t["id"]: t["item_hash"] for t in items}
    fmts = {c["cell"]: c["fmt"].key() for c in D.cells_for(a.model)}
    if any(hashes.get(s["id"]) != s["item_hash"] or fmts.get(s["cell"]) != s["fmt"] for s in saved):
        raise SystemExit(f"{sp}: saved scores belong to other items or another design")
    done = {(s["cell"], s["id"], s["line"]) for s in saved}
    todo = [(c, t) for c in cells for t in items if any((c["cell"], t["id"], ln) not in done for ln in D.LINES)]
    if not todo:
        print(f"[{a.model}] complete", flush=True)
        return 0
    t_load = time.time()
    scorer = LogoddsScorer(spec.hf_id, model_tag=a.model, attn_implementation=spec.attn_implementation,
                           template_kwargs=spec.template_kwargs)
    tok = scorer._tok
    base_kwargs = dict(scorer.template_kwargs)
    probs = []
    for c in cells:
        if c["fmt"].wrapper == "chat":
            scorer.template_kwargs = {**base_kwargs, **({"enable_thinking": True} if not c["fmt"].think else {})}
            probs += template_checks(scorer, spec, items, c)
    scorer.template_kwargs = base_kwargs
    (d / f"tokenization_checks_{int(time.time())}.json").write_text(json.dumps(
        {"ok": not probs, "problems": probs[:50], "n_problems": len(probs), "doc_start_id": doc_start_id(tok)},
        indent=1) + "\n")
    if probs:
        raise SystemExit(f"FM tokenization gate failed: {probs[:3]}")
    # one untimed pass, so the first forward's warm-up does not enter the seconds per unit the gate projects from
    scorer.template_kwargs = base_kwargs
    warm = prompt_texts(items[0], R.X2_FMT, spec.system)["neutral"]
    scorer.score_one_token_pair(transition_id="warmup", condition="warmup", messages=warm, o_plus="Yes", o_minus="No")
    load_s = time.time() - t_load
    cur, t0, n_cell = None, time.time(), 0
    for c, t in todo:
        if c["cell"] != cur:
            if cur is not None:
                x1._append(d / "timing.jsonl", {"cell": cur, "score_s": time.time() - t0, "n_scored": n_cell,
                                                "gpu": gpu, "slurm_job_id": prov.get("slurm_job_id")})
            cur, t0, n_cell = c["cell"], time.time(), 0
            fmt = c["fmt"]
            scorer.template_kwargs = {**base_kwargs, **({"enable_thinking": True} if not fmt.think else {})}
            print(f"[{a.model}] cell {cur} {fmt.key()}", flush=True)
        prompts = prompt_texts(t, fmt, spec.system)
        if not lines_differ_only_in_task({k: _flat(v) for k, v in prompts.items()}):
            raise SystemExit(f"{c['cell']} {t['id']}: prompts differ outside the task line")
        for ln, p in prompts.items():
            if (c["cell"], t["id"], ln) in done:
                continue
            if fmt.wrapper == "chat":
                sc = scorer.score_one_token_pair(transition_id=t["id"], condition=ln, messages=p, o_plus="Yes",
                                                 o_minus="No")
                ly, lno, n_tok, yid, nid = sc.logp_plus, sc.logp_minus, None, None, None
            else:
                ids, yid, nid = plain_ids(tok, p)
                ly, lno = score_plain(scorer, ids, yid, nid)
                n_tok = len(ids)
            L = ly - lno
            if not math.isfinite(L):
                raise SystemExit(f"non-finite score {c['cell']} {t['id']} {ln}")
            x1._append(sp, {"model": a.model, "cell": c["cell"], "fmt": fmt.key(), "id": t["id"], "line": ln, "L": L,
                            "lp_yes": ly, "lp_no": lno, "mass": math.exp(ly) + math.exp(lno), "n_prompt_tokens": n_tok,
                            "yes_id": yid, "no_id": nid, "item_hash": t["item_hash"], "pair_id": t["pair_id"],
                            "game_id": t["game_id"], "item_set": t["item_set"]})
            n_cell += 1
    x1._append(d / "timing.jsonl", {"cell": cur, "score_s": time.time() - t0, "n_scored": n_cell, "gpu": gpu,
                                    "load_and_checks_s": load_s, "slurm_job_id": prov.get("slurm_job_id")})
    scorer.close()
    print(f"[{a.model}] complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
