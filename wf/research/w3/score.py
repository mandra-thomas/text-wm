"""W3 scoring (notes/research/W3_oracle_info_design.md, section 9): X2's chat scorer (wf.scoring.logodds, the yes/no
readout from one forward pass) on the W3 prompts (wf/research/w3/prompts.py). One line per scored unit; a resumed run
skips finished units and drops a truncated last line.

    python -m wf.research.w3.score --model TAG --items F --items-sha S --out-root DIR [--limit N]

--limit N scores the first N pairs (by pair id) with the smoke's extra L0 units (the reproduction of X2's stored
scores). Without it every pair is scored and L0 predictions are not re-scored (X2's stored scores are used).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from wf.research import x1
from wf.research.w3 import prompts as P

MODELS = P.MODELS  # X2's four, fixed before data
TOKCHECK_PAIRS = 20  # pairs whose every unit gets the template tokenization check (all pairs in the smoke)


def _read(sp: Path) -> list[dict]:
    """x1's reader (drops a truncated line), after making sure the file ends in a newline, so that the next record
    can never be joined to a complete last line the killed job left without one."""
    if sp.exists():
        raw = sp.read_text()
        if raw and not raw.endswith("\n"):
            sp.write_text(raw + "\n")
    return x1._read_jsonl(sp)


def tokenization_checks(scorer, spec, items: list[dict], model: str, smoke: bool) -> dict:
    """X2's yes/no gate: "Yes" and "No" are single tokens equal to the template's rendering after the prompt."""
    from wf.families import YES_NO, TokenizationMismatch, _ids, template_reply

    problems, n = [], 0
    scored = {w: _ids(scorer._encode_candidate(w)) for w in YES_NO}
    for w in YES_NO:
        if len(scored[w]) != 1:
            problems.append(f"{w!r} is not one token")
    ps = P.pairs(items)
    ps = ps if smoke else ps[:TOKCHECK_PAIRS]
    for pair in ps:
        for t in pair:
            for (c, r, ln) in P.units(t, model, smoke=smoke):
                n += 1
                msgs = P.spec_messages(spec, t, c, ln, r)
                for w in YES_NO:
                    try:
                        if template_reply(scorer, msgs, w) != scored[w]:
                            problems.append(f"{t['id']} {P.key(c, r, ln)}: {w!r} differs from the template's token")
                    except TokenizationMismatch as e:
                        problems.append(f"{t['id']} {P.key(c, r, ln)} {w!r}: {e}")
    return {"ok": not problems and n > 0, "n_prompts_checked": n, "problems": problems[:50],
            "n_problems": len(problems)}


def main(argv=None) -> int:
    from wf.scoring.logodds import LogoddsScorer
    from wf.util import is_mock

    ap = argparse.ArgumentParser(prog="wf.research.w3.score")
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    from wf.research.w3.frozen import expected

    fz = expected()
    if a.items_sha != fz["items_sha256"]:
        raise SystemExit("items SHA-256 differs from frozen.json")
    if P.design_record()["sha256"] != fz["design_sha256"]:
        raise SystemExit("prompt design record differs from frozen.json")
    spec = x1.chat_models()[a.model]
    items = P.scored(x1.load_items(a.items, a.items_sha), a.limit)
    smoke = bool(a.limit)
    prov, gpu = x1.provenance(), x1._gpu()
    if not is_mock():
        if not prov["clean"]:
            raise SystemExit("the working tree has uncommitted changes: refused")
        if "L40S" not in gpu:
            raise SystemExit(f"W3 scores on an L40S only; this is {gpu}")
    d = Path(a.out_root) / ("smoke" if smoke else "runs") / a.model
    d.mkdir(parents=True, exist_ok=True)
    x1._run_meta(d, {"workstream": "W3", "model": a.model, "spec": spec.record(), "revision": spec.revision,
                     "items_sha256": a.items_sha, "design": P.design_record(), "n_items": len(items),
                     "limit": a.limit, "gpu": gpu, "synthetic": is_mock(), **prov, "env": x1._env()})
    sp = d / "scores.jsonl"
    saved = _read(sp)
    hashes = {t["id"]: t["item_hash"] for t in items}
    if any(hashes.get(s["transition_id"]) != s["item_hash"] for s in saved):
        raise SystemExit(f"{sp}: saved scores belong to other items")
    done = {(s["transition_id"], s["condition"]) for s in saved}
    todo = [(t, u) for t in items for u in P.units(t, a.model, smoke=smoke) if (t["id"], P.key(*u)) not in done]
    if todo:
        t_load = time.time()
        scorer = LogoddsScorer(spec.hf_id, model_tag=a.model, attn_implementation=spec.attn_implementation,
                               template_kwargs=spec.template_kwargs)
        if not scorer.mock:
            if scorer.revision != spec.revision:
                raise SystemExit(f"revision {scorer.revision} != pinned {spec.revision}")
            rec = tokenization_checks(scorer, spec, items, a.model, smoke)
            (d / f"tokenization_checks_{prov.get('slurm_job_id')}.json").write_text(json.dumps(rec, indent=1) + "\n")
            if not rec["ok"]:
                raise SystemExit(f"W3 tokenization gate failed: {rec['problems'][:3]}")
        t0 = time.time()
        for k, (t, (c, r, ln)) in enumerate(todo, 1):
            msgs = P.spec_messages(spec, t, c, ln, r)
            sc = scorer.score_one_token_pair(transition_id=t["id"], condition=P.key(c, r, ln), messages=msgs,
                                             o_plus="Yes", o_minus="No")
            ntok = None if scorer.mock else int(scorer._encode(msgs).shape[-1])
            x1._append(sp, {**sc.to_dict(), "cond": c, "readout": r, "line": ln, "n_prompt_tokens": ntok,
                            "game_id": t["game_id"], "item_set": t["item_set"], "pair_id": t["pair_id"],
                            "item_hash": t["item_hash"]})
            if k % 500 == 0:
                print(f"[{a.model}] {k}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
        scorer.close()
        x1._append(d / "timing.jsonl", {"load_and_checks_s": t0 - t_load, "score_s": time.time() - t0,
                                        "n_scored": len(todo), "gpu": gpu, "slurm_job_id": prov.get("slurm_job_id")})
    n_all = sum(len(P.units(t, a.model, smoke=smoke)) for t in items)
    print(f"[{a.model}] complete: {n_all} units", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
