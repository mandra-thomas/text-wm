"""Scoring for the state-and-belief study: one model per process; smoke, practice and evaluation stages.

    python -m wf.research.sb.score --model TAG --root ROOT --stage smoke --limit 3
    python -m wf.research.sb.score --model TAG --root ROOT --stage practice      (then writes gates/practice_<TAG>.json)
    python -m wf.research.sb.score --model TAG --root ROOT --stage eval [--plan minimal|preferred]

ROOT holds items/ (items_practice.jsonl, items_eval.jsonl, their .sha256, build reports) and gates/cue_gate.json.

Order and gates (design section 8):
  * every stage refuses unless the cue gate passed for the evaluation items (same SHA-256) and both build reports exist;
  * smoke: the first `limit` practice worlds, neutral line only, contrast-blind; writes timing for the cost projection;
  * practice: every practice item, neutral line only; when complete, the practice gate (gate.py) is computed and written
    atomically to gates/practice_<TAG>.json, before any evaluation unit can be scored;
  * eval: refuses unless gates/practice_<TAG>.json exists, passes (for Study 1 and/or Study 2), and is for these items and
    this commit; scores only the units of the studies the gate released.
Scores are appended one record per (item, unit) and resumed by key; a stage's DONE.json is written atomically (tmp +
rename) only when every expected unit is present and finite. Before any score: single-token answers equal to the
template's reply (generation suffix included), prompt length within the model's context, and for wave B models the
environment, resources, node-local weights record, thinking-off ending and forbidden text.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

from wf.research import x1
from wf.research.sb import models as MD
from wf.research.sb import prompts as P

STAGES = ("smoke", "practice", "eval")
CONTEXT_MARGIN = 16


def load_partition(root: Path, part: str) -> tuple[list[dict], str]:
    sha = (root / "items" / f"items_{part}.sha256").read_text().strip()
    return x1.load_items(str(root / "items" / f"items_{part}.jsonl"), sha), sha


def read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001 - absent or partial: treated as no gate
        return {}


def write_atomic(p: Path, obj: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float) + "\n")
    tmp.replace(p)


def require_cue_gate(root: Path, eval_sha: str) -> None:
    g = read_json(root / "gates" / "cue_gate.json")
    if g.get("pass") is not True or g.get("items_sha256") != eval_sha:
        raise SystemExit("cue gate absent, failed, or for other items: refused")


def require_practice_gate(root: Path, model: str, shas: dict, commit: str) -> tuple[str, ...]:
    from wf.util import is_mock

    g = read_json(root / "gates" / f"practice_{model}.json")
    if g.get("items_sha256") != shas or g.get("commit") != commit or g.get("model") != model \
            or (g.get("synthetic") is not False and not is_mock()):
        raise SystemExit(f"practice gate for {model} absent or for other items or commit: no evaluation unit scored")
    studies = tuple(s for s in ("s1", "s2") if g.get(f"pass_{s}") is True)
    if not studies:
        raise SystemExit(f"practice gate for {model} released no study: no evaluation unit scored")
    return studies


def run_meta(d: Path, meta: dict) -> None:
    """X1's run record, except that the GPU is recorded per job and not compared: a timed-out job may be resumed on
    another allowed card (review item 10). Commit, model, revision, items and stage must match."""
    mp = d / "run_meta.json"
    if mp.exists():
        old = json.loads(mp.read_text())
        for k in ("commit", "model", "revision", "items_sha256", "stage", "plan"):
            if old.get(k) != meta.get(k):
                raise SystemExit(f"{d}: resumed with a different {k} ({old.get(k)} != {meta.get(k)})")
        meta["jobs"] = old.get("jobs", []) + [{"job": meta["slurm_job_id"], "gpu": meta["gpu"]}]
    else:
        meta["jobs"] = [{"job": meta["slurm_job_id"], "gpu": meta["gpu"]}]
    write_atomic(mp, meta)


def select(items: list[dict], stage: str, limit: int) -> list[dict]:
    """smoke: the first `limit` practice worlds; eval: the first `limit` evaluation worlds (0 = all); practice: all."""
    if stage == "practice" or (stage == "eval" and not limit):
        return sorted(items, key=lambda t: t["id"])
    keep = sorted({t["world_seed"] for t in items})[:limit]
    return sorted((t for t in items if t["world_seed"] in keep), key=lambda t: t["id"])


def todo_units(items: list[dict], stage: str, plan: str, studies: tuple[str, ...]) -> list[tuple[dict, tuple]]:
    st = "practice" if stage in ("smoke", "practice") else "eval"
    return [(t, u) for t in items for u in P.units(t, st, plan, studies)]


# ---------------- checks before any score ----------------

def check_tokens(scorer, spec, sample: list[tuple[dict, tuple]]) -> dict:
    """Each answer word is one token, equal to the chat template's own rendering of that word as the reply after the
    prompt (wave B: after the declared generation suffix)."""
    from wf.families import TokenizationMismatch, _ids, template_reply

    problems, n = [], 0
    alone = {w: _ids(scorer._encode_candidate(w)) for w in ("Yes", "No", "A", "B")}
    for w, ids in alone.items():
        if len(ids) != 1:
            problems.append(f"{w!r} is not one token: {ids}")
    for t, u in sample:
        q, line, order = u
        msgs = P.messages(t, line, q, order, fold=spec.system == "fold")
        for w in P.answers(q):
            n += 1
            try:
                if template_reply(scorer, msgs, w, spec.generation_suffix) != alone[w]:
                    problems.append(f"{t['id']} {P.unit_key(u)}: {w!r} differs from the template's reply token")
            except TokenizationMismatch as e:
                problems.append(f"{t['id']} {P.unit_key(u)} {w!r}: {e}")
    return {"ok": not problems and n > 0, "n_checked": n, "problems": problems[:30], "n_problems": len(problems)}


def check_prompts(scorer, spec, tag: str, todo: list[tuple[dict, tuple]]) -> dict:
    """Longest prompt against the context; wave B: thinking-off ending on every checked prompt, no forbidden text,
    thinking on renders differently."""
    from wf.families import _ids

    problems = []
    # the longest prompts: k8, stated and inference items, every query kind
    by_len = sorted(todo, key=lambda tu: -len(tu[0]["history_text"]) - len(tu[0].get("statement") or ""))
    sample = by_len[:40] + todo[:20]
    longest = 0
    ending = _ids(scorer._tok(spec.thinking_off_ending, add_special_tokens=False)) if spec.thinking_off_ending else []
    for t, u in sample:
        msgs = P.messages(t, u[1], u[0], u[2], fold=spec.system == "fold")
        ids = _ids(scorer._encode(msgs))
        longest = max(longest, len(ids))
        if ending and ids[-len(ending):] != ending:
            problems.append(f"{t['id']} {P.unit_key(u)}: does not end with the thinking-off ending")
        text = scorer._tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                               **scorer.template_settings())
        for bad in spec.forbidden_in_prompt:
            if bad in text:
                problems.append(f"{t['id']}: prompt contains {bad!r}")
    if longest + CONTEXT_MARGIN > MD.CONTEXT[tag]:
        problems.append(f"longest prompt {longest} tokens exceeds the context {MD.CONTEXT[tag]}")
    if spec.thinking_switch and sample:
        t, u = sample[0]
        msgs = P.messages(t, u[1], u[0], u[2])
        on = scorer._tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                             **{**scorer.template_settings(), "enable_thinking": True})
        off = scorer._tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                              **scorer.template_settings())
        if on == off:
            problems.append("thinking on renders like thinking off")
    return {"ok": not problems, "longest_prompt_tokens": longest, "context": MD.CONTEXT[tag],
            "n_checked": len(sample), "problems": problems[:30]}


def attention_record(scorer, sample: list[tuple[dict, tuple]], spec) -> dict:
    """Descriptive (wave B's D-B1 validated Gemma 4's attention in float32 on this stack): yes/no log-odds under SDPA and
    eager attention on a few prompts, in bf16. Recorded, not gating."""
    from wf.families import _attn_loaded, _set_text_attn

    model = scorer._model
    try:
        loaded = _attn_loaded(model)
        out = []
        for t, u in sample[:6]:
            msgs = P.messages(t, u[1], u[0], u[2])
            a, b = P.answers(u[0])
            scorer._cache.clear()
            s = scorer.score_one_token_pair(t["id"], "attn", msgs, a, b).L
            _set_text_attn(model, "eager")
            e = scorer.score_one_token_pair(t["id"], "attn", msgs, a, b).L
            _set_text_attn(model, "sdpa")
            out.append(e - s)
        return {"loaded": loaded, "restored": _attn_loaded(model), "eager_minus_sdpa": out,
                "max_abs": max(abs(x) for x in out) if out else None}
    except Exception as e:  # noqa: BLE001 - descriptive only
        return {"error": str(e)[:300]}


# ---------------- main ----------------

def main(argv=None) -> int:
    from wf.families import open_scorer, require_environment, require_resources, weights_check
    from wf.util import is_mock

    ap = argparse.ArgumentParser(prog="wf.research.sb.score")
    ap.add_argument("--model", required=True, choices=MD.ROSTER)
    ap.add_argument("--root", required=True)
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--plan", default="full", choices=("full", "core"), help="question set (prompts.QUESTION_SETS)")
    ap.add_argument("--limit", type=int, default=0, help="smoke: number of practice worlds")
    ap.add_argument("--eval-worlds", type=int, default=0, help="eval: the first N evaluation worlds (by seed); 0 = all")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.stage == "smoke" and a.limit < 1:
        raise SystemExit("smoke needs --limit >= 1")
    practice, sha_p = load_partition(root, "practice")
    evals, sha_e = load_partition(root, "eval")
    shas = {"practice": sha_p, "eval": sha_e}
    for part in ("practice", "eval"):
        if not (root / "items" / f"build_report_{part}.json").exists():
            raise SystemExit(f"build report for {part} absent: refused")
    require_cue_gate(root, sha_e)
    prov, gpu = x1.provenance(), x1._gpu()
    mock = is_mock()
    if not mock:
        if not prov["clean"]:
            raise SystemExit("the working tree has uncommitted changes: refused")
        if not MD.gpu_ok(a.model, gpu):
            raise SystemExit(f"{a.model} scores on {MD.GPUS[a.model]} only; this is {gpu}")
    studies: tuple[str, ...] = ("s1", "s2")
    if a.stage == "eval":
        studies = require_practice_gate(root, a.model, shas, prov["commit"])
    items = select(evals if a.stage == "eval" else practice, a.stage,
                   a.eval_worlds if a.stage == "eval" else a.limit)
    spec = MD.spec(a.model)
    d = root / a.stage / a.model
    d.mkdir(parents=True, exist_ok=True)
    run_meta(d, {"study": "PA-SB", "stage": a.stage, "model": a.model, "spec": spec.record(),
                     "revision": spec.revision, "items_sha256": shas, "plan": a.plan, "studies": list(studies),
                     "limit": a.limit, "eval_worlds": a.eval_worlds, "fewshot_sha256": P.fewshot_sha(), "gpu": gpu, "synthetic": mock, **prov,
                     "env": x1._env()})
    sp = d / "scores.jsonl"
    saved = x1._read_jsonl(sp)
    hashes = {t["id"]: t["item_hash"] for t in items}
    if any(hashes.get(s["id"]) != s["item_hash"] for s in saved):
        raise SystemExit(f"{sp}: saved scores belong to other items")
    all_units = todo_units(items, a.stage, a.plan, studies)
    done = {(s["id"], s["unit"]) for s in saved}
    todo = [(t, u) for t, u in all_units if (t["id"], P.unit_key(u)) not in done]
    if todo:
        t_load = time.time()
        checks: dict = {"environment": None}
        if spec.wave == "B" and not mock:
            checks["environment"] = require_environment(spec)
            checks["resources"] = require_resources(spec)
        scorer = open_scorer(spec, a.model)
        try:
            if not scorer.mock:
                if spec.wave == "B":
                    w = weights_check(spec)
                    checks["weights"] = w if w is None else {k: w.get(k) for k in ("ok", "hf_id", "revision", "n_files")}
                    if w is not None and not w.get("ok"):
                        raise SystemExit(f"{a.model}: node-local weights do not match the manifest")
                kinds = {}
                for t, u in all_units:
                    kinds.setdefault((t["condition"], u[0], u[1]), (t, u))
                checks["tokens"] = check_tokens(scorer, spec, list(kinds.values()))
                checks["prompts"] = check_prompts(scorer, spec, a.model, all_units)
                checks["loading"] = getattr(scorer, "load_info", None)
                if spec.attn_agreement_check:
                    checks["attention_bf16_descriptive"] = attention_record(scorer, list(kinds.values()), spec)
                write_atomic(d / "checks.json", checks)
                if not (checks["tokens"]["ok"] and checks["prompts"]["ok"]):
                    raise SystemExit(f"{a.model}: pre-scoring checks failed; see {d / 'checks.json'}. Nothing scored.")
            t0 = time.time()
            load_s = t0 - t_load
            fold = spec.system == "fold"
            for k, (t, u) in enumerate(todo, 1):
                q, line, order = u
                first, second = P.answers(q)
                r = scorer.score_one_token_pair(t["id"], P.unit_key(u), P.messages(t, line, q, order, fold=fold),
                                                first, second)
                if not math.isfinite(r.L):
                    raise SystemExit(f"non-finite score {t['id']} {u}")
                x1._append(sp, {"id": t["id"], "unit": P.unit_key(u), "query": q, "line": line, "order": order,
                                "lp_first": r.logp_plus, "lp_second": r.logp_minus, "L": r.L,
                                "mass": math.exp(r.logp_plus) + math.exp(r.logp_minus), "item_set": t["item_set"],
                                "condition": t["condition"], "pair_id": t["pair_id"], "game_id": t["game_id"],
                                "item_hash": t["item_hash"], "model": a.model})
                if k % 500 == 0:
                    print(f"[{a.model} {a.stage}] {k}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
            x1._append(d / "timing.jsonl", {"load_and_checks_s": load_s, "score_s": time.time() - t0,
                                            "n_scored": len(todo), "gpu": gpu, "slurm_job_id": prov.get("slurm_job_id")})
        finally:
            scorer.close()
    rows = x1._read_jsonl(sp)
    have = {(r["id"], r["unit"]) for r in rows if math.isfinite(r["L"])}
    want = {(t["id"], P.unit_key(u)) for t, u in all_units}
    if not want <= have:
        raise SystemExit(f"{len(want - have)} units missing after scoring: no DONE marker")
    write_atomic(d / "DONE.json", {"stage": a.stage, "model": a.model, "n_units": len(want), "items_sha256": shas,
                                   "eval_worlds": a.eval_worlds, "n_worlds": len({t["world_seed"] for t in items}),
                                   "commit": prov["commit"], "plan": a.plan, "studies": list(studies)})
    print(f"[{a.model} {a.stage}] complete: {len(want)} units", flush=True)
    if a.stage == "practice":
        from wf.research.sb import gate as G

        g = G.practice_gate(practice, rows)
        g.update({"model": a.model, "items_sha256": shas, "commit": prov["commit"], "synthetic": mock})
        write_atomic(root / "gates" / f"practice_{a.model}.json", g)
        print(json.dumps({k: g[k] for k in ("pass_s1", "pass_s2", "problems")}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
