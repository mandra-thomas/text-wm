"""X2N scoring (notes/research/x2n_name_design.md, section 6): X2's chat prompt (wf/research/x2/prompts.py: system line,
turn layout, yes/no question anchored on the item's own failure reply) with the naming condition's own few-shot file,
and seven yes/no arms, one per task line: aligned, desire_pair, undesire_leave, undesire_never, control_w, swapped and
absent (X2's neutral line). Only the yes/no readout is scored (it carries X2's cross-environment claim; the competence gate is
its neutral-line AUC). Same scorer, models, revisions, resume rules and run records as X2.

    python -m wf.research.x2n.score --model TAG --naming a|b|c|d --items F --items-sha S --fewshot F --fewshot-sha S
        --out-root DIR [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from wf.research import x1
from wf.research.x2n.build import LINES

ARMS = tuple(f"yn_{ln}" for ln in LINES)


def messages(t: dict, arm: str, fewshot: list[dict]) -> list[dict[str, str]]:
    from wf.research.x2.prompts import SYSTEM, _replace_task, _turn, yn_question

    line = t["task_lines"][arm[3:]]
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex in fewshot:
        msgs += [{"role": "user", "content": _turn(ex["history"], ex["action"])},
                 {"role": "assistant", "content": ex["observation"]}]
    q = _turn(_replace_task(t["history_text"], line), t["action"])
    q = q[: -len("Next observation:")] + yn_question(t["candidates"]["o_minus"])
    msgs.append({"role": "user", "content": q})
    return msgs


def spec_messages(spec, t: dict, arm: str, fewshot: list[dict]):
    from wf.families import fold_system

    m = messages(t, arm, fewshot)
    return fold_system(m) if spec.system == "fold" else m


def tokenization_checks(scorer, spec, items: list[dict], fewshot: list[dict]) -> dict:
    """X2's yes/no gate: "Yes" and "No" are single tokens, equal to the template's rendering, after every scored
    prompt."""
    from wf.families import TokenizationMismatch, YES_NO, _ids, template_reply

    problems, n = [], 0
    scored = {w: _ids(scorer._encode_candidate(w)) for w in YES_NO}
    for w in YES_NO:
        if len(scored[w]) != 1:
            problems.append(f"{w!r} is not one token")
    for t in items:
        for arm in ARMS:
            n += 1
            for w in YES_NO:
                try:
                    if template_reply(scorer, spec_messages(spec, t, arm, fewshot), w) != scored[w]:
                        problems.append(f"{t['id']} {arm}: {w!r} differs from the template's single token")
                except TokenizationMismatch as e:
                    problems.append(f"{t['id']} {arm} {w!r}: {e}")
    return {"ok": not problems and n > 0, "n_yes_no_prompts_checked": n, "problems": problems[:50],
            "n_problems": len(problems)}


def main(argv=None) -> int:
    from wf.scoring.logodds import LogoddsScorer
    from wf.util import is_mock

    ap = argparse.ArgumentParser(prog="wf.research.x2n.score")
    ap.add_argument("--model", required=True); ap.add_argument("--naming", required=True, choices=("a", "b", "c", "d"))
    ap.add_argument("--items", required=True); ap.add_argument("--items-sha", required=True)
    ap.add_argument("--fewshot", required=True); ap.add_argument("--fewshot-sha", required=True)
    ap.add_argument("--out-root", required=True); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    spec = x1.chat_models()[a.model]
    items = x1._limit(x1.load_items(a.items, a.items_sha), a.limit)
    if any(t.get("naming") != a.naming for t in items):
        raise SystemExit("items file is not of the requested naming condition")
    fb = Path(a.fewshot).read_bytes()
    if hashlib.sha256(fb).hexdigest() != a.fewshot_sha:
        raise SystemExit("few-shot file SHA-256 differs")
    from wf.research.x2n.frozen import expected  # review X2N, S6
    if expected()[a.naming] != {"items": a.items_sha, "fewshot": a.fewshot_sha}:
        raise SystemExit(f"naming {a.naming}: items or few-shot SHA-256 differ from frozen.json")
    fs = json.loads(fb)
    if fs.get("naming", "a") != a.naming:
        raise SystemExit("few-shot file is not of the requested naming condition")
    fewshot = fs["examples"]
    prov, gpu = x1.provenance(), x1._gpu()
    if not is_mock():
        if not prov["clean"]:
            raise SystemExit("the working tree has uncommitted changes: refused")
        if "L40S" not in gpu:
            raise SystemExit(f"X2N scores on an L40S only; this is {gpu}")
    d = Path(a.out_root) / ("smoke" if a.limit else "runs") / "chat" / a.naming / a.model
    d.mkdir(parents=True, exist_ok=True)
    x1._run_meta(d, {"workstream": "X2N", "format": "F1-yn", "model": a.model, "naming": a.naming,
                     "spec": spec.record(), "revision": spec.revision, "items_sha256": a.items_sha,
                     "fewshot_sha256": a.fewshot_sha, "n_items": len(items), "limit": a.limit, "arms": list(ARMS),
                     "gpu": gpu, "synthetic": is_mock(), **prov, "env": x1._env()})
    sp = d / "scores.jsonl"
    saved = x1._read_jsonl(sp)
    hashes = {t["id"]: t["item_hash"] for t in items}
    if any(hashes.get(s["transition_id"]) != s["item_hash"] for s in saved):
        raise SystemExit(f"{sp}: saved scores belong to other items")
    done = {(s["transition_id"], s["condition"]) for s in saved}
    todo = [(t, arm) for t in items for arm in ARMS if (t["id"], arm) not in done]
    if todo:
        t_load = time.time()
        scorer = LogoddsScorer(spec.hf_id, model_tag=a.model, attn_implementation=spec.attn_implementation,
                               template_kwargs=spec.template_kwargs)
        if not scorer.mock:
            rec = tokenization_checks(scorer, spec, items, fewshot)
            (d / "tokenization_checks.json").write_text(json.dumps(rec, indent=1) + "\n")
            if not rec["ok"]:
                raise SystemExit(f"X2N tokenization gate failed: {rec['problems'][:3]}")
        t0 = time.time()
        for k, (t, arm) in enumerate(todo, 1):
            sc = scorer.score_one_token_pair(transition_id=t["id"], condition=arm,
                                             messages=spec_messages(spec, t, arm, fewshot), o_plus="Yes", o_minus="No")
            x1._append(sp, {**sc.to_dict(), "game_id": t["game_id"], "item_set": t["item_set"], "pair_id": t["pair_id"],
                            "item_hash": t["item_hash"], "naming": a.naming})
            if k % 500 == 0:
                print(f"[{a.model} {a.naming}] {k}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
        scorer.close()
        x1._append(d / "timing.jsonl", {"load_and_checks_s": t0 - t_load, "score_s": time.time() - t0,
                                        "n_scored": len(todo), "gpu": gpu})
    print(f"[{a.model} {a.naming}] complete: {len(items) * len(ARMS)} scores", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
