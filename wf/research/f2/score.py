"""F2 scoring: X2's chat scorer loop (wf/research/x2/score.py) with X2's TextWorld prompts, system line and few-shot
examples unchanged (wf/research/x2/prompts.py, x2_fewshot.json), on the F2 items. Same six arms as X1 and X2 (aligned,
swapped, neutral as two-candidate scores; the same three as anchored yes/no), same tokenization gate, same resume rules
and run records, L40S only. Differences from X2's scorer: the items file and output paths; the cue gate must pass
first (for these items, at this commit); a full run also needs the smoke gate.

    python -m wf.research.f2.score --model TAG --items F --items-sha SHA --cue-gate G --out-root DIR [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from wf.research import x1

GPUS = ("L40S",)


def scored_for(items: list[dict], limit: int = 0) -> list[dict]:
    """Every item of both conditions; a smoke (`limit` > 0) takes the first `limit` worlds (by seed) and all four of
    their items (success and failure, cue-free and revealed)."""
    if not limit:
        return sorted(items, key=lambda t: t["id"])
    keep = sorted({t["world_seed"] for t in items})[:limit]
    return sorted((t for t in items if t["world_seed"] in keep), key=lambda t: t["id"])


def check_gate(name: str, path: str | None, sha: str, model: str | None = None) -> None:
    """Refuse unless the gate file exists, passes, and is for these items at this commit (and covers the model)."""
    g = json.loads(Path(path).read_text()) if path and Path(path).exists() else {}
    if g.get("pass") is not True or g.get("items_sha256") != sha or g.get("commit") != x1.provenance()["commit"] \
            or (model is not None and model not in g.get("chat_models", [])):
        raise SystemExit(f"{name} gate {path} absent, not passing, or for other items, commit or models: refused")


def main(argv=None) -> int:
    from wf.research.x2 import prompts
    from wf.research.x2.score import tokenization_checks, x2_messages
    from wf.scoring.logodds import LogoddsScorer
    from wf.util import is_mock

    ap = argparse.ArgumentParser(prog="wf.research.f2.score")
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--cue-gate", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--smoke-gate", default=None, help="required for a full run (no --limit)")
    ap.add_argument("--limit", type=int, default=None, help="smoke: this many worlds (at least 1)")
    a = ap.parse_args(argv)
    if a.limit is not None and a.limit < 1:
        raise SystemExit("--limit must be at least 1")
    check_gate("cue", a.cue_gate, a.items_sha)
    if a.limit is None:
        check_gate("smoke", a.smoke_gate, a.items_sha, a.model)
    a.limit = a.limit or 0
    spec = x1.chat_models()[a.model]
    items = scored_for(x1.load_items(a.items, a.items_sha), a.limit)
    prov, gpu = x1.provenance(), x1._gpu()
    if not is_mock():
        if not prov["clean"]:
            raise SystemExit("the working tree has uncommitted changes: refused")
        if not any(g in gpu for g in GPUS):
            raise SystemExit(f"F2 scores on an L40S only; this is {gpu}")
    d = Path(a.out_root) / ("smoke" if a.limit else "runs") / "chat" / a.model
    d.mkdir(parents=True, exist_ok=True)
    x1._run_meta(d, {"workstream": "F2", "format": "F1 chat", "model": a.model, "spec": spec.record(),
                     "revision": spec.revision, "items_sha256": a.items_sha, "n_items": len(items), "limit": a.limit,
                     "fewshot_sha256": prompts.fewshot_sha(), "gpu": gpu, "synthetic": is_mock(), **prov,
                     "env": x1._env()})
    sp = d / "scores.jsonl"
    saved = x1._read_jsonl(sp)
    hashes = {t["id"]: t["item_hash"] for t in items}
    if any(hashes.get(s["transition_id"]) != s["item_hash"] for s in saved):
        raise SystemExit(f"{sp}: saved scores belong to other items")
    done = {(s["transition_id"], s["condition"]) for s in saved}
    todo = [(t, arm) for t in items for arm in x1.ARMS if (t["id"], arm) not in done]
    if todo:
        t_load = time.time()
        scorer = LogoddsScorer(spec.hf_id, model_tag=a.model, attn_implementation=spec.attn_implementation,
                               template_kwargs=spec.template_kwargs)
        if not scorer.mock:
            rec = tokenization_checks(scorer, spec, items)
            (d / "tokenization_checks.json").write_text(json.dumps(rec, indent=1) + "\n")
            if not rec["ok"]:
                raise SystemExit(f"F2 tokenization gate failed: {rec['problems'][:3]}")
        t0 = time.time()
        load_s = t0 - t_load
        for k, (t, arm) in enumerate(todo, 1):
            msgs = x2_messages(spec, t, arm)
            if arm in x1.YN_ARMS:
                sc = scorer.score_one_token_pair(transition_id=t["id"], condition=arm, messages=msgs,
                                                 o_plus="Yes", o_minus="No")
            else:
                sc = scorer.score_pair(transition_id=t["id"], condition=arm, messages=msgs,
                                       o_plus=t["candidates"]["o_plus"], o_minus=t["candidates"]["o_minus"])
            x1._append(sp, {**sc.to_dict(), "game_id": t["game_id"], "item_set": t["item_set"],
                            "f2_condition": t["condition"], "pair_id": t["pair_id"], "item_hash": t["item_hash"],
                            "env": t["env"]})
            if k % 200 == 0:
                print(f"[{a.model}] {k}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
        scorer.close()
        x1._append(d / "timing.jsonl", {"load_and_checks_s": load_s, "score_s": time.time() - t0,
                                        "n_scored": len(todo), "gpu": gpu, "slurm_job_id": prov.get("slurm_job_id")})
    print(f"[{a.model}] complete: {len(items) * len(x1.ARMS)} scores", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
