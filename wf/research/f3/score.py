"""F3 scoring (notes/research/F3_belief_design.md, sections 4 and 8). One model arm, both item sets, one model load.

    python -m wf.research.f3.score --arm ARM --tw-items F --tw-sha S --alf-items F --alf-sha S --out-root DIR \
        [--limit K] [--probes-sha SHA]

Arms:
  qwen_block  Qwen3-8B in its chat template with thinking off (the empty think block): X2's format
  qwen_plain  Qwen3-8B, plain text without a chat template (lexsem's and E's plain format)
  olmo        OLMo-2-1124-7B-Instruct in its chat template: X2's format

Every unit is one yes/no prompt (item x task line x probe x polarity); the readout is log p(Yes) - log p(No) at the
answer position, saved as it finishes (resume skips saved units). Chat arms score through X2's `LogoddsScorer`
(`score_one_token_pair`, "Yes"/"No" as the template writes a reply); the plain arm reads " Yes"/" No" after the plain
text, as E's plain arm.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

from wf.research import x1
from wf.research.f3 import probes as P

ARMS = {
    "qwen_block": {"model": "qwen3-8b", "mode": "chat"},
    "qwen_plain": {"model": "qwen3-8b", "mode": "plain"},
    "olmo": {"model": "olmo2-7b-instruct", "mode": "chat"},
}
ENVS = ("textworld", "alfworld")
PLAIN_YES_NO = (7414, 2308)  # Qwen3's " Yes" and " No", read from its tokenizer before the freeze


def spec_for(arm: str):
    return x1.chat_models()[ARMS[arm]["model"]]


def load_set(path: str, sha: str, limit: int = 0) -> list[dict]:
    return P.limit_pairs(P.f3_items(x1.load_items(path, sha)), limit)


# ---------------- plain-text scoring ----------------


def plain_ids(tok, msgs: list[dict]) -> list[int]:
    from wf.families import _ids

    ids = _ids(tok(P.plain_text(msgs), add_special_tokens=True))
    bos = getattr(tok, "bos_token_id", None)
    n_bos = ids.count(bos) if bos is not None else 0
    if n_bos > 1 or (n_bos == 1 and ids[0] != bos):
        raise SystemExit("plain prompt carries a BOS token other than at its start")
    return ids


def plain_answer_ids(tok) -> tuple[int, int]:
    from wf.families import _ids

    ids = [_ids(tok(w, add_special_tokens=False)) for w in (" Yes", " No")]
    if any(len(i) != 1 for i in ids) or (ids[0][0], ids[1][0]) != PLAIN_YES_NO:
        raise SystemExit(f"' Yes'/' No' are not the single tokens {PLAIN_YES_NO}: {ids}")
    return ids[0][0], ids[1][0]


def score_plain(scorer, msgs: list[dict], yes_no: tuple[int, int]) -> tuple[float, float]:
    import torch

    ids = torch.tensor([plain_ids(scorer._tok, msgs)], device=next(scorer._model.parameters()).device)
    with torch.no_grad():
        logits = scorer._model(input_ids=ids).logits
    lp = torch.log_softmax(logits[0, -1].float(), dim=-1)
    return lp[yes_no[0]].item(), lp[yes_no[1]].item()


# ---------------- tokenization checks ----------------


def check_items(items: list[dict], k: int = 10) -> list[dict]:
    """The items the tokenization check renders every unit of: the first k of each item kind (by id)."""
    out = []
    for kind in ("twin", "mfail", "failure"):
        out += [t for t in items if t["item_set"] == kind][:k]
    return out


def tokenization_checks(scorer, spec, mode: str, items: list[dict]) -> dict:
    """Chat: "Yes" and "No", tokenized alone as `score_one_token_pair` reads them, must each be one token and equal to
    the template's reply after every rendered F3 prompt (X2's gate, for every probe, polarity and line of the
    checked items). Plain: " Yes" and " No" single tokens, and the plain prompt carries no stray BOS."""
    from wf.families import TokenizationMismatch, YES_NO, _ids, template_reply

    problems, n = [], 0
    if mode == "plain":
        yn = plain_answer_ids(scorer._tok)
        for t in items:
            for line, probe, pol in P.units(t):
                plain_ids(scorer._tok, P.messages(spec, t, line, probe, pol))
                n += 1
        return {"ok": n > 0, "mode": mode, "answer_ids": list(yn), "n_prompts_checked": n, "problems": []}
    scored = {w: _ids(scorer._encode_candidate(w)) for w in YES_NO}
    for w in YES_NO:
        if len(scored[w]) != 1:
            problems.append(f"{w!r} is not one token")
    for t in items:
        for line, probe, pol in P.units(t):
            msgs = P.messages(spec, t, line, probe, pol)
            n += 1
            for w in YES_NO:
                try:
                    if template_reply(scorer, msgs, w) != scored[w]:
                        problems.append(f"{t['id']} {line}|{probe}|{pol}: {w!r} differs from the template's token")
                except TokenizationMismatch as e:
                    problems.append(f"{t['id']} {line}|{probe}|{pol} {w!r}: {e}")
    return {"ok": not problems and n > 0, "mode": mode, "n_prompts_checked": n, "problems": problems[:50],
            "n_problems": len(problems)}


# ---------------- main ----------------


def main(argv=None) -> int:
    from wf.scoring.logodds import LogoddsScorer
    from wf.util import is_mock

    ap = argparse.ArgumentParser(prog="wf.research.f3.score")
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--tw-items", required=True)
    ap.add_argument("--tw-sha", required=True)
    ap.add_argument("--alf-items", required=True)
    ap.add_argument("--alf-sha", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--probes-sha", default="", help="expected SHA-256 of the full probe record (frozen); checked")
    a = ap.parse_args(argv)
    arm, mode = a.arm, ARMS[a.arm]["mode"]
    spec = spec_for(arm)
    sets = {"textworld": load_set(a.tw_items, a.tw_sha), "alfworld": load_set(a.alf_items, a.alf_sha)}
    full_rows = P.probes_record(sets["textworld"]) + P.probes_record(sets["alfworld"])
    psha = P.probes_sha(full_rows)
    if a.probes_sha and psha != a.probes_sha:
        raise SystemExit(f"probe record SHA {psha} is not the frozen {a.probes_sha}: refused")
    if a.limit:
        sets = {e: P.limit_pairs(v, a.limit) for e, v in sets.items()}
    prov, gpu = x1.provenance(), x1._gpu()
    if not is_mock():
        if not prov["clean"]:
            raise SystemExit("the working tree has uncommitted changes: refused")
        if "L40S" not in gpu:
            raise SystemExit(f"F3 scores on an L40S only; this is {gpu}")
        if mode == "plain" and not spec.hf_id.startswith("Qwen/"):
            raise SystemExit("the plain arm is Qwen3-8B only")
    from wf.research.x2 import prompts as X2P

    scorer = None
    t_load = None
    for env in ENVS:
        items = sets[env]
        d = Path(a.out_root) / ("smoke" if a.limit else "runs") / env / arm
        d.mkdir(parents=True, exist_ok=True)
        x1._run_meta(d, {"workstream": "F3", "arm": arm, "mode": mode, "model": arm, "model_tag": spec.tag,
                         "spec": spec.record(), "revision": spec.revision,
                         "items_sha256": a.tw_sha if env == "textworld" else a.alf_sha, "probes_sha256": psha,
                         "n_items": len(items), "limit": a.limit, "env_set": env,
                         "fewshot_sha256": X2P.fewshot_sha(), "gpu": gpu, "synthetic": is_mock(), **prov,
                         "env": x1._env()})
        sp = d / "scores.jsonl"
        saved = x1._read_jsonl(sp)
        hashes = {t["id"]: t["item_hash"] for t in items}
        if any(hashes.get(s["id"]) != s["item_hash"] for s in saved):
            raise SystemExit(f"{sp}: saved scores belong to other items")
        done = {(s["id"], s["condition"]) for s in saved}
        todo = [(t, u) for t in items for u in P.units(t) if (t["id"], P.condition(*u)) not in done]
        if not todo:
            print(f"[{arm}/{env}] complete: nothing to do", flush=True)
            continue
        if scorer is None:
            t_load = time.time()
            scorer = LogoddsScorer(spec.hf_id, model_tag=spec.tag, attn_implementation=spec.attn_implementation,
                                   template_kwargs=spec.template_kwargs)
            load_s = time.time() - t_load
        else:
            load_s = 0.0
        t_chk = time.time()
        if not scorer.mock:
            rec = tokenization_checks(scorer, spec, mode, check_items(items))
            (d / "tokenization_checks.json").write_text(json.dumps(rec, indent=1) + "\n")
            if not rec["ok"]:
                raise SystemExit(f"F3 tokenization check failed: {rec['problems'][:3]}")
            yes_no = plain_answer_ids(scorer._tok) if mode == "plain" else None
        chk_s = time.time() - t_chk
        t0 = time.time()
        for k, (t, (line, probe, pol)) in enumerate(todo, 1):
            msgs = P.messages(spec, t, line, probe, pol)
            cond = P.condition(line, probe, pol)
            if mode == "plain" and not scorer.mock:
                lp_yes, lp_no = score_plain(scorer, msgs, yes_no)
            else:
                sc = scorer.score_one_token_pair(transition_id=t["id"], condition=cond, messages=msgs,
                                                 o_plus="Yes", o_minus="No")
                lp_yes, lp_no = sc.logp_plus, sc.logp_minus
            L = lp_yes - lp_no
            if not math.isfinite(L):
                raise SystemExit(f"non-finite readout {t['id']} {cond}")
            x1._append(sp, {"id": t["id"], "condition": cond, "line": line, "probe": probe, "pol": pol,
                            "logp_yes": lp_yes, "logp_no": lp_no, "L": L,
                            "yn_mass": math.exp(lp_yes) + math.exp(lp_no), "item_set": t["item_set"],
                            "pair_id": t["pair_id"], "game_id": t["game_id"], "item_hash": t["item_hash"],
                            "env_set": env, "arm": arm})
            if k % 500 == 0:
                print(f"[{arm}/{env}] {k}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
        x1._append(d / "timing.jsonl", {"load_s": load_s, "checks_s": chk_s, "score_s": time.time() - t0,
                                        "n_scored": len(todo), "gpu": gpu, "slurm_job_id": prov.get("slurm_job_id")})
        print(f"[{arm}/{env}] complete: {len(todo)} scored now, "
              f"{sum(len(P.units(t)) for t in items)} in all", flush=True)
    if scorer is not None:
        scorer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
