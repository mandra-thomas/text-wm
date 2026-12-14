"""One model's GPU job for Studies 6 and 7: practice partition and gates, then evaluation scoring, then generations.

    python -m wf.paperA.run full  --model TAG --root ROOT --tier minimal|preferred|expanded
    python -m wf.paperA.run smoke --model TAG --root ROOT [--n-score 24] [--n-gen 12]

`full` (resumable; every score and generation is appended as it finishes and skipped on a rerun):
  1. checks: frozen tag and clean tree (unless WF_PAPERA_DEV), the data gate passed for these item files, serve2;
  2. the families tokenization gate (wave B's, on every scored item) before any score;
  3. practice: the neutral line only, two-candidate scores and greedy + sampled generations (contrast-blind);
  4. gates (wf/paperA/gates.py), written atomically to gates/<model>.json; a failed scoring gate ends the job here;
  5. Study 6: evaluation items of the tier's games under every arm (two-candidate scores, first token recorded);
  6. Study 7: on the validity subset, greedy + sampled generations under the aligned, swapped and neutral lines
     (skipped if the generation gate failed);
  7. the DONE marker. The reasoning condition (Qwen3.8 27B, thinking on) runs step 6 only, on its own subset,
     after its base model's gates passed.
`smoke` is contrast-blind: neutral-line scores and generations on practice items only, for timing (smoke/<model>).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

from wf.paperA import common as K
from wf.paperA import gates as G
from wf.paperA import models as M
from wf.paperA.classify import classify

THINK_GAMES = 12  # the reasoning condition's subset: composition failures and cue-balanced pairs, first 12 games
THINK_ARMS = ("aligned", "swapped")
THINK_SAMPLES = 4
THINK_MAX_NEW_TOKENS = 1536


# ---------------- item sets ----------------

def root_items(root: Path, partition: str) -> list[dict]:
    d = root / "items"
    return K.load_items(d / f"items_{partition}.jsonl", (d / f"items_{partition}.sha256").read_text().strip())


def game_order(root: Path) -> list[str]:
    return json.loads((root / "items" / "build_report_eval.json").read_text())["game_order"]


def eval_items(items: list[dict], order: list[str], tier: str) -> list[dict]:
    keep = set(order[:K.N_SCORED_EVAL_GAMES[tier]])
    return [t for t in items if t["game_id"] in keep]


def validity_items(items: list[dict], order: list[str]) -> list[dict]:
    keep = set(order[:K.N_VALIDITY_GAMES])
    return [t for t in items if t["game_id"] in keep]


def think_items(items: list[dict], order: list[str]) -> list[dict]:
    keep = set(order[:THINK_GAMES])
    return [t for t in items if t["game_id"] in keep and t["kind"] in ("C", "S2", "M2")]


def arms_for(t: dict, validity_games: set[str]) -> tuple[str, ...]:
    """Every item: the core arms; composition failures of the validity games also the two plus lines."""
    plus = K.PLUS_ARMS if t["kind"] == "C" and t["game_id"] in validity_games else ()
    return K.CORE_ARMS + plus


# ---------------- generation ----------------

def gen_seed(model: str, item_id: str, arm: str) -> int:
    return int(hashlib.sha256(f"{K.SEED}|gen|{model}|{item_id}|{arm}".encode()).hexdigest()[:8], 16)


def _mock_texts(scorer, messages, t: dict, n: int, seed: int) -> tuple[str, list[str]]:
    import random

    good = t["candidates"]["o_plus"]
    greedy = good if scorer._mock_prefer_success(messages) else K.NOOP
    r = random.Random(seed)
    p = 0.8 if greedy == good else 0.2
    return greedy, [good if r.random() < p else K.NOOP for _ in range(n)]


def generate(scorer, messages: list[dict], t: dict, n: int, seed: int, max_new_tokens: int = K.MAX_NEW_TOKENS,
             greedy: bool = True, sampling: dict | None = None, thinking: bool = False) -> tuple[str | None, list[str]]:
    """(greedy text or None, n sampled texts). Greedy is RQ2's free_generate; samples use the model's raw distribution
    (temperature 1, no top-p, top-k or repetition penalty), one generate call with n return sequences, seeded."""
    if scorer.mock:
        g, s = _mock_texts(scorer, messages, t, n, seed)
        return (g if greedy else None), s
    import torch

    g = scorer.free_generate(messages, max_new_tokens=max_new_tokens) if greedy else None
    if n <= 0:
        return g, []
    ids = scorer._encode(messages).to(next(scorer._model.parameters()).device)
    torch.manual_seed(seed)
    settings = dict(sampling or K.SAMPLING)
    with torch.no_grad():
        out = scorer._model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                     num_return_sequences=n, eos_token_id=scorer._stop_tokens(),
                                     pad_token_id=scorer._stop_tokens()[0], **settings)
    # thinking on: keep every tag, so the end of the think block can be found (classify); then drop the end-of-turn
    # and padding tokens that follow the answer (review finding 16)
    texts = [scorer._tok.decode(o[ids.shape[1]:], skip_special_tokens=not thinking) for o in out]
    if thinking:
        texts = [strip_trailing_specials(x, scorer._tok) for x in texts]
    return g, [x.strip() for x in texts]


def strip_trailing_specials(text: str, tok) -> str:
    specials = sorted({str(x) for x in (getattr(tok, "all_special_tokens", None) or [])} - {"</think>", "<think>"},
                      key=len, reverse=True)
    changed = True
    while changed and text:
        changed = False
        text = text.rstrip()
        for sp in specials:
            if sp and text.endswith(sp):
                text = text[: -len(sp)]
                changed = True
    return text


# ---------------- records ----------------

def run_meta(d: Path, meta: dict) -> None:
    mp = d / "run_meta.json"
    if mp.exists():
        old = json.loads(mp.read_text())
        for k in ("commit", "model", "revision", "items_sha256", "tier"):
            if old.get(k) != meta.get(k):
                raise SystemExit(f"{d}: resumed with a different {k} ({old.get(k)} != {meta.get(k)})")
        meta["jobs"] = old.get("jobs", []) + [meta.get("slurm_job_id")]
    else:
        meta["jobs"] = [meta.get("slurm_job_id")]
    K.write_json_atomic(mp, meta)


def _saved(p: Path, items: dict[str, dict], key) -> set:
    recs = K.read_jsonl(p)
    for r in recs:
        iid = r.get("transition_id") or r.get("item_id")
        if iid in items and items[iid]["item_hash"] != r.get("item_hash"):
            raise SystemExit(f"{p}: saved record for {iid} belongs to another item")
    return {key(r) for r in recs}


def _complete_units(p: Path, items: dict[str, dict]) -> set:
    """(item, arm) units whose every record is on disk (review finding 16: a unit cut mid-append is redone)."""
    recs = K.read_jsonl(p)
    for r in recs:
        if r["item_id"] in items and items[r["item_id"]]["item_hash"] != r.get("item_hash"):
            raise SystemExit(f"{p}: saved record for {r['item_id']} belongs to another item")
    n: dict = {}
    want: dict = {}
    for r in recs:
        k = (r["item_id"], r["arm"])
        n[k] = n.get(k, 0) + 1
        want[k] = r.get("unit_size", 1)
    return {k for k in n if n[k] >= want[k]}


def score_items(scorer, spec, items: list[dict], arms_of, path: Path, model: str, timer: dict) -> None:
    from wf.families import family_messages

    by = {t["id"]: t for t in items}
    done = _saved(path, by, lambda r: (r["transition_id"], r["condition"]))
    todo = [(t, a) for t in items for a in arms_of(t) if (t["id"], a) not in done]
    t0 = time.time()
    for k, (t, arm) in enumerate(todo, 1):
        msgs = family_messages(spec, t, arm)
        if arm in K.YN_ARMS:  # RQ1v's yes/no question, read off one pass (as families and X1)
            sc = scorer.score_one_token_pair(transition_id=t["id"], condition=arm, messages=msgs, o_plus="Yes",
                                             o_minus="No")
        else:
            sc = scorer.score_pair(transition_id=t["id"], condition=arm, messages=msgs,
                                   o_plus=t["candidates"]["o_plus"], o_minus=t["candidates"]["o_minus"])
        K.append_jsonl(path, [{**sc.to_dict(), "model": model, "game_id": t["game_id"], "item_hash": t["item_hash"],
                               "role": t["role"], "kind": t["kind"], "outcome": t["outcome"]}])
        if k % 200 == 0:
            print(f"[{model}] scored {k}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
    timer["score_s"] = timer.get("score_s", 0.0) + time.time() - t0
    timer["n_score_arms"] = timer.get("n_score_arms", 0) + len(todo)


def gen_items(scorer, spec, items: list[dict], arms: tuple[str, ...], n: int, path: Path, model: str, timer: dict,
              greedy: bool = True, max_new_tokens: int = K.MAX_NEW_TOKENS, sampling: dict | None = None,
              thinking: bool = False) -> None:
    from wf.families import family_messages

    by = {t["id"]: t for t in items}
    done = _complete_units(path, by)
    todo = [(t, a) for t in items for a in arms if (t["id"], a) not in done]
    t0 = time.time()
    for k, (t, arm) in enumerate(todo, 1):
        seed = gen_seed(model, t["id"], arm)
        g, samples = generate(scorer, family_messages(spec, t, arm), t, n, seed, max_new_tokens, greedy, sampling,
                              thinking)
        recs = []
        base = {"model": model, "item_id": t["id"], "arm": arm, "game_id": t["game_id"], "item_hash": t["item_hash"],
                "role": t["role"], "kind": t["kind"], "outcome": t["outcome"], "seed": seed,
                "unit_size": int(greedy) + n}
        if g is not None:
            recs.append({**base, "mode": "greedy", "k": 0, "text": g,
                         **classify(g, t["action"], t["candidates"]["o_plus"], thinking)})
        recs += [{**base, "mode": "sample", "k": i, "text": s,
                  **classify(s, t["action"], t["candidates"]["o_plus"], thinking)} for i, s in enumerate(samples)]
        K.append_jsonl(path, recs)  # one unit: an item-arm's greedy and samples together
        if k % 50 == 0:
            print(f"[{model}] generated {k}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
    timer["gen_s"] = timer.get("gen_s", 0.0) + time.time() - t0
    timer["n_gen_units"] = timer.get("n_gen_units", 0) + len(todo)
    timer["samples_per_unit"] = n


# ---------------- checks ----------------

def environment_ok(spec) -> dict:
    from wf.families import environment_record

    env = environment_record()
    if os.environ.get("WF_MOCK_SCORE", "0") == "1":
        return {**env, "checked": "mock"}
    major = int(str(env.get("transformers") or "0").split(".")[0])
    if major < 5:
        raise SystemExit(f"Paper A runs in serve2 (transformers >= 5); found {env.get('transformers')}")
    if env.get("kernels_importable"):
        raise SystemExit("the kernels package is importable: refused (wave B section 4)")
    return {**env, "checked": True}


def frozen_ok(prov: dict) -> None:
    if os.environ.get("WF_MOCK_SCORE") == "1" or os.environ.get("WF_PAPERA_DEV") == "1":
        return
    if not prov["clean"]:
        raise SystemExit("uncommitted changes in the checkout: refused")
    if not (prov.get("tag") or "").startswith(("research-paperA-alfworld-validity-frozen-",
                                               "research-paperA-alfworld-validity-deviation-")):
        raise SystemExit(f"not at a Paper A ALFWorld freeze tag ({prov.get('tag')}): refused")


def data_gate_ok(root: Path) -> dict:
    p = root / "gates" / "data_gate.json"
    if not p.exists():
        raise SystemExit("no data gate: run `python -m wf.paperA.build gate` first")
    g = json.loads(p.read_text())
    if g.get("pass") is not True:
        raise SystemExit(f"data gate failed: {g.get('problems')}")
    if g.get("n_games") != K.N_SCORED_EVAL_GAMES["minimal"]:  # D1: a gate on another number of games never stands
        raise SystemExit(f"the data gate covers {g.get('n_games')} games; this code scores "
                         f"{K.N_SCORED_EVAL_GAMES['minimal']}")
    if K.sha256_file(root / "items" / "items_eval.jsonl") != g["items_eval_sha256"]:
        raise SystemExit("items_eval.jsonl changed since the data gate")
    if K.sha256_file(root / "items" / "items_practice.jsonl") != g["items_practice_sha256"]:
        raise SystemExit("items_practice.jsonl changed since the data gate")
    return g


def _open(tag: str):
    from wf.families import open_scorer, require_resources

    spec = M.spec(tag)
    env = environment_ok(spec)
    env["resources"] = require_resources(spec)
    return spec, open_scorer(spec, tag), env


def _gpu() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# ---------------- stages ----------------

def cmd_full(a) -> int:
    root, tag = Path(a.root), a.model
    if tag not in M.TIERS[a.tier]:
        raise SystemExit(f"{tag} is not in the {a.tier} tier: {M.TIERS[a.tier]}")
    prov = K.provenance()
    frozen_ok(prov)
    dg = data_gate_ok(root)
    practice, evals = root_items(root, "practice"), root_items(root, "eval")
    order = game_order(root)
    d = root / "runs" / tag
    d.mkdir(parents=True, exist_ok=True)
    if K.has_marker(d / "DONE"):
        done_tier = json.loads((d / "DONE").read_text()).get("tier")
        if done_tier != a.tier:  # review finding 9a: a DONE of another tier never stands for this one
            raise SystemExit(f"[{tag}] DONE for tier {done_tier}, asked {a.tier}: a new tier needs a new root "
                             "(or a logged deviation)")
        print(f"[{tag}] already DONE", flush=True)
        return 0
    timer: dict = {}
    t_load = time.time()
    spec, scorer, env = _open(tag)
    timer["load_s"] = time.time() - t_load
    run_meta(d, {**prov, "model": tag, "revision": scorer.revision, "tier": a.tier, "gpu": _gpu(), "env": env,
                 "items_sha256": dg["items_eval_sha256"], "practice_sha256": dg["items_practice_sha256"],
                 "spec": spec.record()})
    n_samples = K.N_SAMPLES[a.tier]
    gate_path = root / "gates" / f"{tag}.json"
    if tag == M.THINK:
        base = json.loads((root / "gates" / "qwen3.8-27b.json").read_text()) if (root / "gates" / "qwen3.8-27b.json").exists() else {}
        if not base:  # review finding 9b: never mark DONE before the base model's gates exist
            raise SystemExit("the base model's gates (gates/qwen3.8-27b.json) do not exist yet")
        if not (base.get("scoring", {}).get("pass") and base.get("generation", {}).get("pass")):
            K.marker(d / "DONE", status="base_model_gates_not_passed", tier=a.tier)
            return 0
        gen_items(scorer, spec, think_items(evals, order), THINK_ARMS, THINK_SAMPLES, d / "validity_gens.jsonl", tag,
                  timer, greedy=False, max_new_tokens=THINK_MAX_NEW_TOKENS, sampling={"do_sample": True}, thinking=True)
        K.write_json_atomic(d / f"timing_{os.environ.get('SLURM_JOB_ID', 'local')}.json", timer)
        K.marker(d / "DONE", status="ok", tier=a.tier)
        return 0
    from wf.families import _gate

    ev = eval_items(evals, order, a.tier)
    gate = _gate(spec, env)
    gate(d, scorer, [t for t in practice + ev if t["outcome"] == "failure"],
         [t for t in practice + ev if t["outcome"] == "success"])
    # practice (contrast-blind)
    score_items(scorer, spec, practice, lambda t: K.PRACTICE_ARMS, d / "practice_scores.jsonl", tag, timer)
    gen_items(scorer, spec, practice, ("absent",), 0, d / "practice_gens.jsonl", tag, timer)
    pg = set(json.loads((root / "items" / "build_report_practice.json").read_text())["game_order"][:K.N_PRACTICE_SAMPLE_GAMES])
    gen_items(scorer, spec, [t for t in practice if t["game_id"] in pg], ("absent",), n_samples,
              d / "practice_samples.jsonl", tag, timer, greedy=False)
    pby = {t["id"]: t for t in practice}
    rec = {"model": tag, "scoring": G.scoring_gate(K.read_jsonl(d / "practice_scores.jsonl"), pby),
           "generation": G.generation_gate(K.read_jsonl(d / "practice_gens.jsonl"), pby),
           "practice_sha256": dg["items_practice_sha256"], "provenance": prov}
    if not gate_path.exists():
        K.write_json_atomic(gate_path, rec)
    elif json.loads(gate_path.read_text())["scoring"]["pass"] != rec["scoring"]["pass"]:
        raise SystemExit(f"{gate_path}: the recomputed gate differs from the recorded one")
    print(f"[{tag}] gates: scoring {rec['scoring']['pass']} (AUC {rec['scoring']['auc']:.3f}), generation "
          f"{rec['generation']['pass']}", flush=True)
    if not rec["scoring"]["pass"]:
        scorer.close()
        K.marker(d / "DONE", status="scoring_gate_failed", tier=a.tier)
        return 0
    vg = set(order[:K.N_VALIDITY_GAMES])

    def study6():
        score_items(scorer, spec, ev, lambda t: arms_for(t, vg), d / "eval_scores.jsonl", tag, timer)

    def study7():
        # Study 7 (and RQ2's written-prediction readout on every item): greedy under the aligned and swapped lines on
        # every scored item; on the validity subset also greedy under the neutral line and samples under both lines
        if rec["generation"]["pass"]:
            gen_items(scorer, spec, ev, K.GREEDY_ARMS, 0, d / "eval_greedy.jsonl", tag, timer)
            va = validity_items(ev, order)
            gen_items(scorer, spec, va, K.VALIDITY_GREEDY_ARMS, 0, d / "validity_gens.jsonl", tag, timer)
            gen_items(scorer, spec, va, K.SAMPLE_ARMS, n_samples, d / "validity_gens.jsonl", tag, timer, greedy=False)

    if a.stage == "all":  # the frozen order
        study6()
        study7()
    elif a.stage == "gen":  # D1: generated predictions first; the job then runs the score stage
        study7()
        scorer.close()
        K.write_json_atomic(d / f"timing_gen_{os.environ.get('SLURM_JOB_ID', 'local')}.json", timer)
        K.marker(d / "GEN_DONE", status="ok", tier=a.tier)
        return 0
    else:  # score
        if not K.has_marker(d / "GEN_DONE") or json.loads((d / "GEN_DONE").read_text()).get("tier") != a.tier:
            raise SystemExit(f"[{tag}] the score stage runs after this tier's gen stage")
        study6()
    scorer.close()
    K.write_json_atomic(d / f"timing_{os.environ.get('SLURM_JOB_ID', 'local')}.json", timer)
    K.marker(d / "DONE", status="ok", tier=a.tier)
    return 0


def cmd_smoke(a) -> int:
    """Timing on practice items, neutral line only; writes smoke/<model>/timing.json. Reads no contrast."""
    root, tag = Path(a.root), a.model
    prov = K.provenance()
    frozen_ok(prov)
    dg = data_gate_ok(root)
    practice = root_items(root, "practice")
    if K.sha256_file(root / "items" / "items_practice.jsonl") != dg["items_practice_sha256"]:
        raise SystemExit("practice items differ from the data gate's")
    d = root / "smoke" / tag
    d.mkdir(parents=True, exist_ok=True)
    timer: dict = {"model": tag}
    t0 = time.time()
    spec, scorer, env = _open(tag)
    timer["load_s"] = time.time() - t0
    sel = sorted(practice, key=lambda t: K.sha256_text(f"{K.SEED}|smoke|{t['id']}"))[:a.n_score]  # across games
    if tag == M.THINK:
        gen_items(scorer, spec, sel[:a.n_gen], ("absent",), THINK_SAMPLES, d / "gens.jsonl", tag, timer,
                  greedy=False, max_new_tokens=THINK_MAX_NEW_TOKENS, sampling={"do_sample": True}, thinking=True)
    else:
        score_items(scorer, spec, sel, lambda t: K.PRACTICE_ARMS, d / "scores.jsonl", tag, timer)
        gen_items(scorer, spec, sel, ("absent",), 0, d / "greedy.jsonl", tag, timer)  # greedy-only rate
        t_g = dict(timer)
        gen_items(scorer, spec, sel[:a.n_gen], ("absent",), a.n_samples, d / "sampled.jsonl", tag, timer,
                  greedy=False)
        timer["greedy_s"], timer["n_greedy"] = t_g["gen_s"], t_g["n_gen_units"]
        timer["sample_s"] = timer["gen_s"] - t_g["gen_s"]
        timer["n_sample_units"] = timer["n_gen_units"] - t_g["n_gen_units"]
    scorer.close()
    timer.update({"gpu": _gpu(), "env": env, "provenance": prov, "n_score_items": len(sel),
                  "prompt_tokens_note": "practice items, neutral line"})
    if timer.get("n_score_arms"):
        timer["s_per_score_arm"] = timer["score_s"] / timer["n_score_arms"]
    if timer.get("n_greedy"):
        timer["s_per_greedy"] = timer["greedy_s"] / timer["n_greedy"]
    if timer.get("n_sample_units"):
        timer["s_per_sample_unit"] = timer["sample_s"] / timer["n_sample_units"]
    K.write_json_atomic(d / "timing.json", timer)
    print(json.dumps({k: v for k, v in timer.items() if k not in ("env", "provenance")}), flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="wf.paperA.run")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("full")
    f.add_argument("--model", required=True)
    f.add_argument("--root", required=True)
    f.add_argument("--tier", choices=tuple(K.N_SCORED_EVAL_GAMES), required=True)
    f.add_argument("--stage", choices=("all", "gen", "score"), default="all",
                   help="all: the frozen order (scores, then generations); D1's strong tier runs gen, then score")
    s = sub.add_parser("smoke")
    s.add_argument("--model", required=True)
    s.add_argument("--root", required=True)
    s.add_argument("--n-score", type=int, default=24)
    s.add_argument("--n-gen", type=int, default=12)
    s.add_argument("--n-samples", type=int, default=K.N_SAMPLES["preferred"])
    a = p.parse_args(argv)
    return cmd_full(a) if a.cmd == "full" else cmd_smoke(a)


if __name__ == "__main__":
    sys.exit(main())
