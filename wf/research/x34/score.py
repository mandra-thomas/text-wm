"""X34 scoring: practice and identity scoring (X1's loop and LogoddsScorer, as X2) and the CPU tokenization check.

Two entry points:

  python -m wf.research.x34.score smoke --model TAG --items SMOKE.jsonl --items-sha SHA --out-root R
      Scores ONLY X2's own items with X2's own prompt and X3/X4 items from the practice partition (X34-D3), under the
      neutral line ("absent", "yn_absent"; prompts.NEUTRAL_ARMS). Anything else (an evaluation item, a rules-stated
      prompt) is refused before a model is loaded. The aligned and swapped lines are never rendered for
      scoring, so no treatment contrast (aligned against swapped, or a goal line against the neutral one) can be
      computed from a smoke score file; a test checks that the smoke path refuses any other arm.

  python -m wf.research.x34.score tokcheck --items F [--items F ...] --fewshot-dir D --out OUT.json --models TAG ...
      CPU, tokenizers only: the tokenization gate over every arm of every item of the given files (rendering a prompt
      is not scoring it), plus prompt lengths against each model's context.

The main run's scorer is not written: it is milestone M10 and needs the X3/X4 design freeze.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from wf.research import x1
from wf.research.x34 import prompts as P

SMOKE_ARMS = P.NEUTRAL_ARMS
CONTEXT = {"qwen3-8b": 40960, "llama3.1-8b": 131072, "mistral-7b-v0.3": 32768, "olmo2-7b-instruct": 4096}


class ArmRefused(ValueError):
    pass


def smoke_arms(arms=SMOKE_ARMS) -> tuple[str, ...]:
    bad = [a for a in arms if a not in P.NEUTRAL_ARMS]
    if bad:
        raise ArmRefused(f"a measurement-validation smoke scores only {P.NEUTRAL_ARMS}; refused {bad}")
    return tuple(arms)


def _allowed(t: dict) -> bool:
    from wf.research.x34 import practice as PR

    if t.get("env") in ("textworld", "alfworld_s_policy"):
        return t.get("x34_prompt") == "x2"  # X2's own items with X2's own prompt; never the rules-stated arm (X34-D2)
    if not (t.get("practice") is True and PR.is_practice_item(t)):  # X34-D3: practice partition only
        return False
    if t.get("env") == "tau":  # the user must also be the one the history looks up (review minor 1)
        return f'"user_id": "{t["user"]}"' in t["history_text"]
    return t["game_id"] == f"{t['level']}/{t['world_seed']}"


def require_identity_items(items: list[dict]) -> None:
    """X34-D1 and X34-D3: X2's frozen items with X2's prompt, and X3/X4 practice items whose user or world is in the
    practice partition (checked again here); nothing from an evaluation population, no rules-stated prompt."""
    bad = [t["id"] for t in items if not _allowed(t)]
    if bad or not items:
        raise SystemExit(f"X34-D1/D3: only X2 identity items and practice-partition items may be scored; refused {bad[:3]}")


def fewshots(d: str | Path) -> dict:
    d = Path(d)
    out = {}
    for env, name in (("tau", "fewshot_x3.json"), ("babyai", "fewshot_x4.json")):
        out[env], out[env + "_sha256"] = P.load_fewshot(d / name)  # a missing file is an error, before any weights load
    return out


def item_messages(spec, t: dict, arm: str, fs: dict) -> list[dict]:
    """Messages for one smoke or item record. `t["x34_prompt"] == "x2"` renders X2's own prompt (the identity part:
    X34's path with the paragraph left out); "rules" the rules-stated arm; otherwise the record's environment."""
    if t.get("x34_prompt") == "x2":
        return P.rules_arm_messages(spec, t, arm, with_rules=False)
    return P.messages(spec, t, arm, fs)


def context_rule(model: str, t: dict) -> bool:
    """OLMo-2-7B is not run in X3 (x34_crossenv_rules.md §4, context rule)."""
    return not (model == "olmo2-7b-instruct" and t.get("env") == "tau")


def tokenization_checks(scorer, spec, items: list[dict], fs: dict, arms: tuple[str, ...]) -> dict:
    """X2's gate generalized: every 'pair' readout's candidates tokenize alone as the template's reply; every 'one'
    readout's two words are single tokens equal to the template's single-token reply, after every prompt of that
    readout; for X3 the first token of the true success reply is '{"' and of the error reply 'Error'. Also the longest
    prompt in tokens."""
    from wf.families import TokenizationMismatch, _ids, check_candidate, template_reply

    problems, n_pair, n_one, longest = [], 0, 0, 0
    singles = {}
    first_pair_arm = next((x for x in arms if not x.startswith("yn_")), None)
    for t in items:
        for arm in arms:
            msgs = item_messages(spec, t, arm, fs)
            longest = max(longest, len(_ids(scorer._encode(msgs))))
            how, plus, minus = P.readout(t, arm)
            if how == "pair":
                if arm != first_pair_arm:
                    continue  # candidates are the same under every line: checked once, after the first line's prompt
                for name, cand in (("o_plus", plus), ("o_minus", minus)):
                    try:
                        r = check_candidate(scorer, msgs, cand)
                    except TokenizationMismatch as e:
                        problems.append(f"{t['id']} {arm} {name}: {e}")
                        continue
                    n_pair += 1
                    if not r["alone_equals_template_reply"]:
                        problems.append(f"{t['id']} {arm} {name}: alone vs template reply differ")
            else:
                for w in (plus, minus):
                    if w not in singles:
                        singles[w] = _ids(scorer._encode_candidate(w))
                        if len(singles[w]) != 1:
                            problems.append(f"{w!r} is not one token: {singles[w]}")
                    try:
                        if template_reply(scorer, msgs, w) != singles[w]:
                            problems.append(f"{t['id']} {arm}: {w!r} differs from the template's single token")
                    except TokenizationMismatch as e:
                        problems.append(f"{t['id']} {arm} {w!r}: {e}")
                n_one += 1
                if t.get("env") == "tau" and not arm.startswith("yn_"):
                    for cand, w in ((t["candidates"]["o_plus"], plus), (t["candidates"]["o_minus"], minus)):
                        first = _ids(scorer._encode_candidate(cand))[:1]
                        if first != singles[w]:
                            problems.append(f"{t['id']}: {w!r} does not open the reply {cand[:20]!r}")
    return {"ok": not problems and (n_pair + n_one) > 0, "n_pair_checks": n_pair, "n_one_token_prompts": n_one,
            "longest_prompt_tokens": longest, "problems": problems[:50], "n_problems": len(problems)}


def cmd_smoke(a) -> int:
    from wf.scoring.logodds import LogoddsScorer
    from wf.util import is_mock

    arms = smoke_arms()
    spec = x1.chat_models()[a.model]
    items = x1.load_items(a.items, a.items_sha)
    require_identity_items(items)
    items = [t for t in items if context_rule(a.model, t)]
    fs = fewshots(a.fewshot_dir) if any(t.get("env") in ("tau", "babyai") for t in items) else {}
    prov, gpu = x1.provenance(), x1._gpu()
    if not is_mock():
        if not prov["clean"]:
            raise SystemExit("the working tree has uncommitted changes: refused")
        if "L40S" not in gpu:
            raise SystemExit(f"X34 smoke scores on an L40S only (as X2, for the identity check); this is {gpu}")
    d = Path(a.out_root) / "smoke" / a.model
    d.mkdir(parents=True, exist_ok=True)
    x1._run_meta(d, {"workstream": "X34", "kind": "practice and identity smoke (neutral arms only)",
                     "fewshot_sha256": {k: v for k, v in fs.items() if k.endswith("_sha256")}, "model": a.model,
                     "spec": spec.record(), "revision": spec.revision, "items_sha256": a.items_sha,
                     "n_items": len(items), "arms": list(arms), "gpu": gpu, "synthetic": is_mock(),
                     **prov, "env": x1._env()})
    sp = d / "scores.jsonl"
    saved = x1._read_jsonl(sp)
    hashes = {t["id"]: t["item_hash"] for t in items}
    if any(hashes.get(s["transition_id"]) != s["item_hash"] for s in saved):
        raise SystemExit(f"{sp}: saved scores belong to other items")
    done = {(s["transition_id"], s["condition"]) for s in saved}
    todo = [(t, arm) for t in items for arm in arms if (t["id"], arm) not in done]
    if todo:
        t_load = time.time()
        scorer = LogoddsScorer(spec.hf_id, model_tag=a.model, attn_implementation=spec.attn_implementation,
                               template_kwargs=spec.template_kwargs)
        if not scorer.mock:
            rec = tokenization_checks(scorer, spec, items, fs, arms)
            rec["context"] = CONTEXT.get(a.model)
            (d / "tokenization_checks.json").write_text(json.dumps(rec, indent=1) + "\n")
            if not rec["ok"]:
                print(f"[{a.model}] tokenization problems (recorded; smoke continues): {rec['problems'][:3]}", flush=True)
        t0 = time.time()
        load_s = t0 - t_load
        for k, (t, arm) in enumerate(todo, 1):
            if arm not in arms:  # defensive: never reached
                raise ArmRefused(arm)
            msgs = item_messages(spec, t, arm, fs)
            how, plus, minus = P.readout(t, arm)
            ts = time.time()
            if how == "one":
                sc = scorer.score_one_token_pair(transition_id=t["id"], condition=arm, messages=msgs, o_plus=plus,
                                                 o_minus=minus)
            else:
                sc = scorer.score_pair(transition_id=t["id"], condition=arm, messages=msgs, o_plus=plus, o_minus=minus)
            x1._append(sp, {**sc.to_dict(), "game_id": t["game_id"], "item_set": t["item_set"],
                            "pair_id": t["pair_id"], "item_hash": t["item_hash"], "env": t.get("env"),
                            "smoke_part": t.get("smoke_part"), "source_id": t.get("source_id"),
                            "seconds": time.time() - ts})
            if k % 100 == 0:
                print(f"[{a.model}] {k}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
        scorer.close()
        x1._append(d / "timing.jsonl", {"load_and_checks_s": load_s, "score_s": time.time() - t0, "n_scored": len(todo),
                                        "gpu": gpu, "slurm_job_id": prov.get("slurm_job_id")})
    print(f"[{a.model}] smoke complete: {len(items) * len(arms)} scores", flush=True)
    return 0


def cmd_tokcheck(a) -> int:
    """CPU: tokenizers only (LogoddsScorer.for_tokenizer, no weights), every arm of every item."""
    from transformers import AutoTokenizer

    from wf.scoring.logodds import LogoddsScorer

    fs = fewshots(a.fewshot_dir)
    items = []
    for f, sha in zip(a.items, a.items_sha):
        items += x1.load_items(f, sha)
    specs = x1.chat_models()
    out = {"files": dict(zip(a.items, a.items_sha)), "models": {}}
    out["pass"] = False  # rewritten after each model, so a job that runs out of time leaves what it did
    for m in a.models:
        spec = specs[m]
        sc0 = LogoddsScorer(spec.hf_id, model_tag=m, load=False, template_kwargs=spec.template_kwargs)
        tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=sc0.revision, trust_remote_code=True)
        sc = LogoddsScorer.for_tokenizer(spec.hf_id, tok, model_tag=m, template_kwargs=spec.template_kwargs)
        its = [t for t in items if context_rule(m, t)]
        rec = tokenization_checks(sc, spec, its, fs, P.ARMS)
        from wf.families import _ids

        lens = {}
        for env in sorted({t.get("x34_prompt") or t.get("env") for t in its}):
            ls = [len(_ids(sc._encode(item_messages(spec, t, "yn_aligned", fs)))) for t in its
                  if (t.get("x34_prompt") or t.get("env")) == env]
            lens[env] = {"median": statistics.median(ls), "max": max(ls), "n": len(ls)}
        rec.update({"context": CONTEXT[m], "prompt_tokens_yn_aligned": lens,
                    "fits_context": rec["longest_prompt_tokens"] + 64 <= CONTEXT[m], "n_items": len(its),
                    "tokenizer_revision": sc0.revision})
        out["models"][m] = rec
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
        print(m, {k: rec[k] for k in ("ok", "n_problems", "longest_prompt_tokens", "fits_context")}, flush=True)
    from wf.research.x34 import rules

    toks = {}
    for m in a.models:
        spec = specs[m]
        rev = LogoddsScorer(spec.hf_id, model_tag=m, load=False).revision
        toks[m] = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev, trust_remote_code=True)
    out["paragraph_lengths"] = rules.length_report(toks)
    out["pass"] = all(r["ok"] and r["fits_context"] for r in out["models"].values())
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    return 0 if out["pass"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.x34.score")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--model", required=True)
    s.add_argument("--items", required=True)
    s.add_argument("--items-sha", required=True)
    s.add_argument("--out-root", required=True)
    s.add_argument("--fewshot-dir", default=str(Path(__file__).parent))
    k = sub.add_parser("tokcheck")
    k.add_argument("--items", action="append", required=True)
    k.add_argument("--items-sha", action="append", required=True)
    k.add_argument("--fewshot-dir", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--models", nargs="+", required=True)
    a = ap.parse_args(argv)
    return cmd_smoke(a) if a.cmd == "smoke" else cmd_tokcheck(a)


if __name__ == "__main__":
    sys.exit(main())
