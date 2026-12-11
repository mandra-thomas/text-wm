"""Scoring for the synthetic transition-system study (notes/research/synthetic_tsys_design.md, sections 5 and 8).

X2's chat scorer loop (wf/research/x2/score.py: X1's LogoddsScorer, models, pinned revisions, resume rules) with this
study's prompts (wf/research/syn/prompts.py) and its scoring plan per item (`prompts.arms`):
  R2  the anchored yes/no question, read as log P(Yes) - log P(No) after the prompt (one forward pass);
  R1  the two-candidate readout, log P(success reply) - log P("Nothing happens.") (two forward passes).
A condition is named "<readout>|<task line>|<example set>", for example "R2|aligned|goal".

    python -m wf.research.syn.score --model TAG --version competence|main|minimal --items F --items-sha S --out-root DIR
        [--limit N]

Per-unit save and resume: every score is appended to scores.jsonl as it is computed; a restarted job skips every
(item, condition) already saved, and refuses a file whose saved scores belong to other items. A resumed run must have
the same commit, model, revision and items; L40S only, recorded per job and per score.

Tokenization gate (X2's): every R1 candidate, tokenized alone, equals the template's rendering of it as the reply, and
"Yes"/"No" are single tokens equal to the template's rendering after every scored yes/no prompt. Scoring does not start
if any check fails.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import sys
import time
from pathlib import Path

from wf.research.syn import prompts as P

GPU_TYPES = ("L40S",)      # one GPU type, as X1, X2 and X2N (implementation review S1)
FROZEN = Path(__file__).with_name("frozen.json")


def cond_name(line: str, readout: str, examples: str) -> str:
    return f"{readout}|{line}|{examples}"


def parse_cond(c: str) -> tuple[str, str, str]:
    readout, line, examples = c.split("|")
    return line, readout, examples


def item_hash(t: dict) -> str:
    """As world.build_item computes it."""
    return hashlib.sha256(json.dumps(
        {k: t[k] for k in ("history_text", "action", "task_lines", "candidates", "rules_key", "prompt")},
        sort_keys=True).encode()).hexdigest()


def load_items(path: str, sha: str) -> list[dict]:
    p = Path(path)
    if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
        raise SystemExit(f"{p}: sha256 is not {sha}")
    items = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    for t in items:
        if t["item_hash"] != item_hash(t):
            raise SystemExit(f"{t['id']}: stored item hash does not match its content")
    if len({t["id"] for t in items}) != len(items):
        raise SystemExit(f"{p}: item ids are not unique")
    return items


def frozen_sha(version: str) -> str:
    return json.loads(FROZEN.read_text())["items_sha256"][version]


def limit_items(items: list[dict], k: int) -> list[dict]:
    """A smoke: the items of the first k pair keys in sorted order (every block appears only if early keys reach it;
    the mock tests use it, the real chain does not)."""
    if not k:
        return items
    keep = sorted({t["pair"] for t in items})[:k]
    return [t for t in items if t["pair"] in keep]


def plan(items: list[dict], version: str) -> list[tuple[dict, str]]:
    return [(t, cond_name(*arm)) for t in items for arm in P.arms(t, version)]


def spec_messages(spec, t: dict, cond: str) -> list[dict[str, str]]:
    from wf.families import fold_system

    line, readout, examples = parse_cond(cond)
    m = P.messages(t, line, yn=readout == "R2", fewshot_variant=examples)
    return fold_system(m) if spec.system == "fold" else m


def tokenization_checks(scorer, spec, todo: list[tuple[dict, str]]) -> dict:
    from wf.families import TokenizationMismatch, YES_NO, _ids, check_candidate, template_reply

    problems, n_c, n_yn = [], 0, 0
    scored = {w: _ids(scorer._encode_candidate(w)) for w in YES_NO}
    for w in YES_NO:
        if len(scored[w]) != 1:
            problems.append(f"{w!r} is not one token")
    seen_r1 = set()
    for t, cond in todo:
        msgs = spec_messages(spec, t, cond)
        if cond.startswith("R1|"):
            if t["id"] in seen_r1:
                continue
            seen_r1.add(t["id"])
            for name in ("o_plus", "o_minus"):
                try:
                    r = check_candidate(scorer, msgs, t["candidates"][name])
                except TokenizationMismatch as e:
                    problems.append(f"{t['id']} {name}: {e}")
                    continue
                n_c += 1
                if not r["alone_equals_template_reply"]:
                    problems.append(f"{t['id']} {name}: alone vs template reply differ")
        else:
            n_yn += 1
            for w in YES_NO:
                try:
                    if template_reply(scorer, msgs, w) != scored[w]:
                        problems.append(f"{t['id']} {cond}: {w!r} differs from the template's single token")
                except TokenizationMismatch as e:
                    problems.append(f"{t['id']} {cond} {w!r}: {e}")
    return {"ok": not problems and (n_c + n_yn) > 0, "n_candidates_checked": n_c, "n_yes_no_prompts_checked": n_yn,
            "problems": problems[:50], "n_problems": len(problems)}


def run_meta(d: Path, meta: dict) -> dict:
    """Resume rule: commit, model, revision, version and items must match; GPU types and job ids are accumulated."""
    mp = d / "run_meta.json"
    if mp.exists():
        old = json.loads(mp.read_text())
        for k in ("commit", "model", "revision", "items_sha256", "version", "limit"):
            if old.get(k) != meta.get(k):
                raise SystemExit(f"{d}: resumed with a different {k} ({old.get(k)} != {meta.get(k)})")
        meta["jobs"] = old.get("jobs", []) + [meta["slurm_job_id"]]
        meta["gpus"] = old.get("gpus", []) + [meta["gpu"]]
    else:
        meta["jobs"], meta["gpus"] = [meta["slurm_job_id"]], [meta["gpu"]]
    write_atomic(mp, json.dumps(meta, indent=1) + "\n")
    return meta


def write_atomic(p: Path, text: str) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(p)


def read_saved(p: Path) -> list[dict]:
    """Every complete saved score. A cut last line is dropped, and the file is rewritten (atomically) unless it already
    holds only complete lines and ends in a newline, so the next append starts on its own line."""
    if not p.exists():
        return []
    text = p.read_text()
    good = []
    for x in text.splitlines():
        try:
            json.loads(x)
            good.append(x)
        except json.JSONDecodeError:
            pass
    clean = "".join(g + "\n" for g in good)
    if clean != text:
        write_atomic(p, clean)
    return [json.loads(x) for x in good]


def main(argv=None) -> int:
    from wf.research import x1
    from wf.scoring.logodds import LogoddsScorer
    from wf.util import is_mock

    ap = argparse.ArgumentParser(prog="wf.research.syn.score")
    ap.add_argument("--model", required=True)
    ap.add_argument("--version", required=True, choices=("competence", "main", "minimal"))
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    spec = x1.chat_models()[a.model]
    if not is_mock() and frozen_sha(a.version) != a.items_sha:
        raise SystemExit(f"{a.version}: items SHA-256 differs from frozen.json")
    items = limit_items(load_items(a.items, a.items_sha), a.limit)
    prov, gpu = x1.provenance(), x1._gpu()
    if not is_mock():
        if not prov["clean"]:
            raise SystemExit("the working tree has uncommitted changes: refused")
        if not any(g in gpu for g in GPU_TYPES):
            raise SystemExit(f"SYN scores on an L40S only; this is {gpu}")
    d = Path(a.out_root) / ("smoke" if a.limit else a.version) / a.model
    d.mkdir(parents=True, exist_ok=True)
    lock = (d / ".lock").open("w")          # two jobs must never append to the same score file
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"{d}: another job is scoring this model")
    run_meta(d, {"study": "SYN", "model": a.model, "spec": spec.record(), "revision": spec.revision,
                 "version": a.version, "items_sha256": a.items_sha, "n_items": len(items), "limit": a.limit,
                 "fewshot_variants": ["goal", "neutral"], "gpu": gpu, "synthetic": is_mock(), **prov,
                 "env": x1._env()})
    sp = d / "scores.jsonl"
    saved = read_saved(sp)
    hashes = {t["id"]: t["item_hash"] for t in items}
    if any(hashes.get(s["transition_id"]) != s["item_hash"] for s in saved):
        raise SystemExit(f"{sp}: saved scores belong to other items")
    done = {(s["transition_id"], s["condition"]) for s in saved}
    full = plan(items, a.version)
    todo = [(t, c) for t, c in full if (t["id"], c) not in done]
    if todo:
        t_load = time.time()
        scorer = LogoddsScorer(spec.hf_id, model_tag=a.model, attn_implementation=spec.attn_implementation,
                               template_kwargs=spec.template_kwargs)
        t_checks = time.time()
        if not scorer.mock:
            rec = tokenization_checks(scorer, spec, todo)
            write_atomic(d / "tokenization_checks.json", json.dumps(rec, indent=1) + "\n")
            if not rec["ok"]:
                raise SystemExit(f"SYN tokenization gate failed: {rec['problems'][:3]}")
        t0 = time.time()
        n_pass = 0
        for k, (t, cond) in enumerate(todo, 1):
            msgs = spec_messages(spec, t, cond)
            if cond.startswith("R2|"):
                sc = scorer.score_one_token_pair(transition_id=t["id"], condition=cond, messages=msgs,
                                                 o_plus="Yes", o_minus="No")
                n_pass += 1
            else:
                sc = scorer.score_pair(transition_id=t["id"], condition=cond, messages=msgs,
                                       o_plus=t["candidates"]["o_plus"], o_minus=t["candidates"]["o_minus"])
                n_pass += 2
            x1._append(sp, {**sc.to_dict(), "item_hash": t["item_hash"], "block": t["block"],
                            "slurm_job_id": prov.get("slurm_job_id"), "gpu": gpu})
            if k % 500 == 0:
                print(f"[{a.model} {a.version}] {k}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
        scorer.close()
        x1._append(d / "timing.jsonl", {"load_s": t_checks - t_load, "checks_s": t0 - t_checks, "score_s": time.time() - t0,
                                        "n_scored": len(todo), "n_passes": n_pass, "gpu": gpu,
                                        "slurm_job_id": prov.get("slurm_job_id")})
    print(f"[{a.model} {a.version}] complete: {len(full)} scores", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
