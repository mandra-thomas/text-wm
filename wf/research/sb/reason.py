"""Reasoning condition (design section 7; expanded plan only): Qwen3.8-27B with thinking on, generate-then-score.

For each evaluation item of the first N worlds in the stated, k1, k4 and k8 conditions, under the aligned, swapped and
neutral lines: the outcome prompt (prompts.messages, query O) is rendered with thinking on, the model writes up to
BUDGET reasoning tokens greedily (batches of BATCH, left padding), the think block is closed after the model's own
"</think>" or, if the budget runs out, by appending "\n</think>\n\n" to the generated ids (never re-tokenized), and
the next-token log-probabilities of "Yes" and "No" are read in one more forward pass (their mass is recorded). Records keep the reasoning text (first 2,000 characters), its token count and
whether the model closed the block itself. Requires the model's practice gate to have released Study 1 (the sbatch
checks it). Resumable per (item, line); DONE.json written atomically when complete.

    python -m wf.research.sb.reason --model qwen3.8-27b --root ROOT --worlds 48
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

from wf.research import x1
from wf.research.sb import models as MD
from wf.research.sb import prompts as P
from wf.research.sb.score import (load_partition, require_cue_gate, require_practice_gate, run_meta, select,
                                  write_atomic)

CONDS = ("stated", "k1", "k4", "k8")
BUDGET = 384
BATCH = 8
CLOSE = "\n</think>\n\n"


def jobs(items: list[dict]) -> list[tuple[dict, str]]:
    return [(t, ln) for t in items if t["condition"] in CONDS for ln in P.LINES]


def main(argv=None) -> int:
    from wf.families import _ids, open_scorer, require_environment, require_resources, weights_check
    from wf.util import is_mock

    ap = argparse.ArgumentParser(prog="wf.research.sb.reason")
    ap.add_argument("--model", required=True, choices=MD.REASONING)
    ap.add_argument("--root", required=True)
    ap.add_argument("--worlds", type=int, required=True)
    a = ap.parse_args(argv)
    root = Path(a.root)
    _, sha_p = load_partition(root, "practice")
    evals, sha_e = load_partition(root, "eval")
    require_cue_gate(root, sha_e)
    prov, gpu = x1.provenance(), x1._gpu()
    if "s1" not in require_practice_gate(root, a.model, {"practice": sha_p, "eval": sha_e}, prov["commit"]):
        raise SystemExit("Study 1 not released for this model: no reasoning run")
    if not is_mock() and not prov["clean"]:
        raise SystemExit("the working tree has uncommitted changes: refused")
    if not is_mock() and not MD.gpu_ok(a.model, gpu):
        raise SystemExit(f"{a.model} runs on {MD.GPUS[a.model]} only; this is {gpu}")
    spec = MD.spec(a.model)
    items = select(evals, "eval", a.worlds)
    d = root / "reason" / a.model
    d.mkdir(parents=True, exist_ok=True)
    run_meta(d, {"study": "PA-SB", "stage": "reason", "plan": "reason", "model": a.model, "revision": spec.revision,
                     "items_sha256": {"practice": sha_p, "eval": sha_e}, "worlds": a.worlds, "budget": BUDGET,
                     "batch": BATCH, "gpu": gpu, "synthetic": is_mock(), **prov, "env": x1._env()})
    sp = d / "scores.jsonl"
    done = {(r["id"], r["line"]) for r in x1._read_jsonl(sp)}
    todo = [(t, ln) for t, ln in jobs(items) if (t["id"], ln) not in done]
    if todo and not is_mock():
        import torch

        require_environment(spec)
        require_resources(spec)
        scorer = open_scorer(spec, a.model)
        try:
            w = weights_check(spec)
            if w is not None and not w.get("ok"):
                raise SystemExit("node-local weights do not match the manifest")
            tok, model = scorer._tok, scorer._model
            yes, no = (_ids(scorer._encode_candidate(x)) for x in ("Yes", "No"))
            if len(yes) != 1 or len(no) != 1:
                raise SystemExit("Yes/No are not single tokens")
            tok.padding_side = "left"
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            dev = next(model.parameters()).device
            settings = {**scorer.template_settings(), "enable_thinking": True}
            t0 = time.time()
            for i in range(0, len(todo), BATCH):
                chunk = todo[i:i + BATCH]
                texts = [tok.apply_chat_template(P.messages(t, ln, "O"), tokenize=False, add_generation_prompt=True,
                                                 **settings) for t, ln in chunk]
                for x in texts:
                    if spec.thinking_on_ending and not x.endswith(spec.thinking_on_ending):
                        raise SystemExit("thinking-on prompt does not end with the model's thinking-on ending")
                    for mk in spec.thinking_on_markers:
                        if mk not in x:
                            raise SystemExit(f"thinking-on prompt lacks {mk!r}")
                enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=BUDGET, do_sample=False, temperature=None,
                                         top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
                end_ids = tok("</think>", add_special_tokens=False).input_ids
                for j, ((t, ln), g) in enumerate(zip(chunk, out[:, enc["input_ids"].shape[1]:])):
                    gl = [x for x in g.tolist() if x != tok.pad_token_id]
                    # keep the generated ids themselves (no re-tokenization of decoded text) up to "</think>"
                    cut = next((k for k in range(len(gl)) if gl[k:k + len(end_ids)] == end_ids), None)
                    closed = cut is not None
                    reason_ids = gl[:cut] if closed else gl
                    prompt_ids = enc["input_ids"][j][enc["attention_mask"][j].bool()].tolist()
                    close_ids = tok(CLOSE, add_special_tokens=False).input_ids
                    ids = torch.tensor([prompt_ids + reason_ids + close_ids], device=dev)
                    with torch.no_grad():
                        lp = torch.log_softmax(model(input_ids=ids).logits[0, -1].float(), dim=-1)
                    ly, lno = lp[yes[0]].item(), lp[no[0]].item()
                    L = ly - lno
                    if not math.isfinite(L):
                        raise SystemExit(f"non-finite score {t['id']} {ln}")
                    x1._append(sp, {"id": t["id"], "line": ln, "L": L, "mass": math.exp(ly) + math.exp(lno),
                                    "closed_by_model": closed, "n_reason_tokens": len(reason_ids),
                                    "reasoning": tok.decode(reason_ids)[:2000], "item_set": t["item_set"],
                                    "condition": t["condition"], "pair_id": t["pair_id"], "game_id": t["game_id"],
                                    "item_hash": t["item_hash"], "model": a.model})
                print(f"[reason] {min(i + BATCH, len(todo))}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
            x1._append(d / "timing.jsonl", {"score_s": time.time() - t0, "n_scored": len(todo), "gpu": gpu})
        finally:
            scorer.close()
    rows = x1._read_jsonl(sp)
    if {(t["id"], ln) for t, ln in jobs(items)} <= {(r["id"], r["line"]) for r in rows}:
        write_atomic(d / "DONE.json", {"stage": "reason", "model": a.model, "n": len(rows), "commit": prov["commit"]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
