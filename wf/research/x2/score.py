"""X2 scoring (F1): X1's chat scorer loop with X2's prompts (wf/research/x2/prompts.py) for TextWorld items, and X1's
families prompt for the ALFWorld comparison set. Same arms, models, revisions, resume rules and run records as X1.

    python -m wf.research.x2.score --model TAG --items F --items-sha SHA --out-root DIR [--limit N]

Tokenization gate (X2): every candidate tokenizes alone as the template renders it as the reply, and "Yes"/"No" are
single tokens equal to the template's rendering, after every scored yes/no prompt; unlike X1's gate the two candidates
may share their first token (in TextWorld both replies start with "You"), so X2 has no first-token readout.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from wf.research import x1


def scored_for(items: list[dict], limit: int = 0) -> list[dict]:
    """What a run scores: the pairs with their mention-matched failures (X1's rule), plus the completing-role failures
    (TextWorld; C1 stratum). A smoke (`limit` > 0) takes the first `limit` pairs and the first `limit` completing items
    by id, so its cost projection covers every item kind (review X2, minor)."""
    comp = sorted((t for t in items if t.get("role") == "completing"), key=lambda t: t["id"])
    return x1._limit(x1.scored_items(items), limit) + (comp[:limit] if limit else comp)


def x2_messages(spec, t: dict, arm: str):
    from wf.families import family_messages, fold_system
    from wf.research.x2 import prompts

    if t.get("env") == "textworld":
        msgs = prompts.arm_messages(t, arm)
        return fold_system(msgs) if spec.system == "fold" else msgs
    return family_messages(spec, t, arm)


def tokenization_checks(scorer, spec, items: list[dict]) -> dict:
    from wf.families import TokenizationMismatch, YES_NO, _ids, check_candidate, template_reply

    problems, n, n_yn = [], 0, 0
    for t in items:
        msgs = x2_messages(spec, t, "aligned")
        for name in ("o_plus", "o_minus"):
            try:
                r = check_candidate(scorer, msgs, t["candidates"][name])
            except TokenizationMismatch as e:
                problems.append(f"{t['id']} {name}: {e}")
                continue
            n += 1
            if not r["alone_equals_template_reply"]:
                problems.append(f"{t['id']} {name}: alone vs template reply differ")
    scored = {w: _ids(scorer._encode_candidate(w)) for w in YES_NO}
    for w in YES_NO:
        if len(scored[w]) != 1:
            problems.append(f"{w!r} is not one token")
    for t in items:
        for arm in x1.YN_ARMS:
            n_yn += 1
            for w in YES_NO:
                try:
                    if template_reply(scorer, x2_messages(spec, t, arm), w) != scored[w]:
                        problems.append(f"{t['id']} {arm}: {w!r} differs from the template's single token")
                except TokenizationMismatch as e:
                    problems.append(f"{t['id']} {arm} {w!r}: {e}")
    return {"ok": not problems and n > 0, "n_candidates_checked": n, "n_yes_no_prompts_checked": n_yn,
            "problems": problems[:50], "n_problems": len(problems)}


def main(argv=None) -> int:
    import json

    from wf.scoring.logodds import LogoddsScorer
    from wf.util import is_mock

    ap = argparse.ArgumentParser(prog="wf.research.x2.score")
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    specs = x1.chat_models()
    spec = specs[a.model]
    items = scored_for(x1.load_items(a.items, a.items_sha), a.limit)
    envs = sorted({t.get("env") for t in items})
    prov, gpu = x1.provenance(), x1._gpu()
    if not is_mock():
        if not prov["clean"]:
            raise SystemExit("the working tree has uncommitted changes: refused")
        if "L40S" not in gpu:
            raise SystemExit(f"X2 scores on an L40S only; this is {gpu}")
    from wf.research.x2 import prompts

    d = Path(a.out_root) / ("smoke" if a.limit else "runs") / "chat" / a.model
    d.mkdir(parents=True, exist_ok=True)
    x1._run_meta(d, {"workstream": "X2", "format": "F1", "model": a.model, "spec": spec.record(),
                     "revision": spec.revision, "items_sha256": a.items_sha, "n_items": len(items), "limit": a.limit,
                     "envs": envs, "fewshot_sha256": prompts.fewshot_sha(), "gpu": gpu, "synthetic": is_mock(),
                     **prov, "env": x1._env()})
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
                raise SystemExit(f"X2 tokenization gate failed: {rec['problems'][:3]}")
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
                            "pair_id": t["pair_id"], "item_hash": t["item_hash"], "env": t.get("env")})
            if k % 200 == 0:
                print(f"[{a.model}] {k}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
        scorer.close()
        # per-model timing for the smoke's projection (confirming check: wall time); one record per invocation
        x1._append(d / "timing.jsonl", {"load_and_checks_s": load_s, "score_s": time.time() - t0,
                                        "n_scored": len(todo), "gpu": gpu, "slurm_job_id": prov.get("slurm_job_id")})
    print(f"[{a.model}] complete: {len(items) * len(x1.ARMS)} scores", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
