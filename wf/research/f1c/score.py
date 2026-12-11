"""F1 scoring (notes/research/f1_coherence_design.md, section 6): X2's chat scorer loop, models, revisions, resume rules
and run records, with F1's arms.

    python -m wf.research.f1c.score --model TAG --items F --items-sha SHA --out-root DIR [--limit N]

Arms (each a record keyed by item id and arm name):
  failure items (skip, examine, take histories):
    yn_<line>   for line in lx, lb, lc, ld, neutral   the yes/no readout (R2, primary)
    full_<line> for line in lx, lb, lc               the two-candidate full score (R1, secondary)
    ti_<line>   for line in lx, lb, lc, ld           task inference (manipulation and leakage check)
  gate items (twin, mention-matched failure), X2's six arms:
    full_<line>, yn_<line> for line in lx, lc, neutral

Tokenization gate before any score (X2's, extended): both candidates tokenize alone as the template renders them as
the reply; "Yes" and "No" are single tokens equal to the template's rendering after every scored yes/no and
task-inference prompt.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from wf.research import x1

FAIL_ARMS = tuple(f"yn_{ln}" for ln in ("lx", "lb", "lc", "ld", "neutral")) + \
    tuple(f"full_{ln}" for ln in ("lx", "lb", "lc")) + tuple(f"ti_{ln}" for ln in ("lx", "lb", "lc", "ld"))
GATE_ARMS = tuple(f"{k}_{ln}" for k in ("full", "yn") for ln in ("lx", "lc", "neutral"))
FAIL_SETS = ("fail_skip", "fail_examine", "fail_take")
GATE_SETS = ("twin", "mfail")


def arms_for(t: dict) -> tuple[str, ...]:
    if t["item_set"] in FAIL_SETS:
        return FAIL_ARMS
    if t["item_set"] in GATE_SETS:
        return GATE_ARMS
    raise ValueError(f"unknown item set {t['item_set']}")


def messages(spec, t: dict, arm: str) -> list[dict[str, str]]:
    from wf.families import fold_system
    from wf.research.f1c import prompts

    kind, line = arm.split("_", 1)
    if kind == "ti":
        m = prompts.ti_messages(t, line)
    else:
        m = prompts.wm_messages(t, line, yn=(kind == "yn"))
    return fold_system(m) if spec.system == "fold" else m


def limit_worlds(items: list[dict], k: int) -> list[dict]:
    """A smoke takes every item of the first k worlds by pair id (all five item kinds, so every arm kind is timed)."""
    if not k:
        return items
    keep = sorted({t["pair_id"] for t in items})[:k]
    return [t for t in items if t["pair_id"] in keep]


def tokenization_checks(scorer, spec, items: list[dict]) -> dict:
    from wf.families import TokenizationMismatch, YES_NO, _ids, check_candidate, template_reply

    problems, n, n_yn = [], 0, 0
    scored = {w: _ids(scorer._encode_candidate(w)) for w in YES_NO}
    for w in YES_NO:
        if len(scored[w]) != 1:
            problems.append(f"{w!r} is not one token")
    for t in items:
        msgs = messages(spec, t, "full_lx")
        for name in ("o_plus", "o_minus"):
            try:
                r = check_candidate(scorer, msgs, t["candidates"][name])
            except TokenizationMismatch as e:
                problems.append(f"{t['id']} {name}: {e}")
                continue
            n += 1
            if not r["alone_equals_template_reply"]:
                problems.append(f"{t['id']} {name}: alone vs template reply differ")
        for arm in arms_for(t):
            if arm.startswith("full_"):
                continue
            n_yn += 1
            for w in YES_NO:
                try:
                    if template_reply(scorer, messages(spec, t, arm), w) != scored[w]:
                        problems.append(f"{t['id']} {arm}: {w!r} differs from the template's single token")
                except TokenizationMismatch as e:
                    problems.append(f"{t['id']} {arm} {w!r}: {e}")
    return {"ok": not problems and n > 0, "n_candidates_checked": n, "n_yes_no_prompts_checked": n_yn,
            "problems": problems[:50], "n_problems": len(problems)}


def main(argv=None) -> int:
    import json

    from wf.scoring.logodds import LogoddsScorer
    from wf.util import is_mock

    ap = argparse.ArgumentParser(prog="wf.research.f1c.score")
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke: the first N worlds")
    a = ap.parse_args(argv)
    specs = x1.chat_models()
    if a.model not in specs:
        raise SystemExit(f"unknown model {a.model}; known {sorted(specs)}")
    spec = specs[a.model]
    items = limit_worlds(x1.load_items(a.items, a.items_sha), a.limit)
    prov, gpu = x1.provenance(), x1._gpu()
    if not is_mock():
        if not prov["clean"]:
            raise SystemExit("the working tree has uncommitted changes: refused")
        if "L40S" not in gpu and "A40" not in gpu:
            raise SystemExit(f"F1 scores on an L40S or A40 only; this is {gpu}")
    from wf.research.x2 import prompts as xp

    d = Path(a.out_root) / ("smoke" if a.limit else "runs") / "chat" / a.model
    d.mkdir(parents=True, exist_ok=True)
    x1._run_meta(d, {"workstream": "F1", "format": "chat", "model": a.model, "spec": spec.record(),
                     "revision": spec.revision, "items_sha256": a.items_sha, "n_items": len(items), "limit": a.limit,
                     "fewshot_sha256": xp.fewshot_sha(), "gpu": gpu, "synthetic": is_mock(), **prov, "env": x1._env()})
    sp = d / "scores.jsonl"
    saved = x1._read_jsonl(sp)
    hashes = {t["id"]: t["item_hash"] for t in items}
    if any(hashes.get(s["transition_id"]) != s["item_hash"] for s in saved):
        raise SystemExit(f"{sp}: saved scores belong to other items")
    done = {(s["transition_id"], s["condition"]) for s in saved}
    todo = [(t, arm) for t in items for arm in arms_for(t) if (t["id"], arm) not in done]
    n_all = sum(len(arms_for(t)) for t in items)
    if todo:
        t_load = time.time()
        scorer = LogoddsScorer(spec.hf_id, model_tag=a.model, attn_implementation=spec.attn_implementation,
                               template_kwargs=spec.template_kwargs)
        t_checks = time.time()
        if not scorer.mock:
            rec = tokenization_checks(scorer, spec, items)
            (d / "tokenization_checks.json").write_text(json.dumps(rec, indent=1) + "\n")
            if not rec["ok"]:
                raise SystemExit(f"F1 tokenization gate failed: {rec['problems'][:3]}")
        t0 = time.time()
        for k, (t, arm) in enumerate(todo, 1):
            msgs = messages(spec, t, arm)
            if arm.startswith("full_"):
                sc = scorer.score_pair(transition_id=t["id"], condition=arm, messages=msgs,
                                       o_plus=t["candidates"]["o_plus"], o_minus=t["candidates"]["o_minus"])
            else:
                sc = scorer.score_one_token_pair(transition_id=t["id"], condition=arm, messages=msgs,
                                                 o_plus="Yes", o_minus="No")
            x1._append(sp, {**sc.to_dict(), "game_id": t["game_id"], "item_set": t["item_set"],
                            "pair_id": t["pair_id"], "item_hash": t["item_hash"]})
            if k % 500 == 0:
                print(f"[{a.model}] {k}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
        scorer.close()
        x1._append(d / "timing.jsonl", {"load_s": t_checks - t_load, "checks_s": t0 - t_checks,
                                        "n_items_checked": len(items), "score_s": time.time() - t0,
                                        "n_scored": len(todo), "gpu": gpu, "slurm_job_id": prov.get("slurm_job_id")})
    print(f"[{a.model}] complete: {n_all} scores", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
