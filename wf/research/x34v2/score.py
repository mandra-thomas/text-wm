"""X34 v2 execution: prompt manifests, tokenization check, the neutral-only smoke, evaluation scoring and gate checks.

Subcommands (every one refuses before a model is loaded when an input is wrong):

  manifest     CPU. SHA-256 of every prompt the plan scores (primary variant, unfolded messages), per (item, arm),
               written atomically. The scorer re-renders and must reproduce every hash (prompt identity with the build).
  tokcheck     CPU, tokenizers only. v1's tokenization gate (`wf.research.x34.score.tokenization_checks`) over every arm of
               every item, with the selected prompt variant, plus prompt lengths against each model's context. Over-
               context prompts are counted per model (the scorer skips them as `over_context`; G-complete counts them).
  smoke        GPU. Neutral line only (both readouts), on dry v2 items and v1 practice items, never an evaluation item.
               Measures seconds per call; reads no treatment contrast (no aligned or swapped arm can be rendered here).
  smoke-gate   CPU. Reads the smoke's files: finite scores, prompt identity, rates for every model -> smoke_gate.json.
  eval         GPU. Scores the arms the run's PLAN lists per item set, for each readout, for one model and one or more
               runs. Refuses: a file whose SHA-256 differs from the pinned one, any practice, smoke, dry or validation
               item, an item set the plan does not list, a prompt that does not reproduce the manifest. One JSON line
               per (item, arm) with flush+fsync; resumes by skipping completed keys; `done.json` written atomically
               (temp file + rename) only when every planned key is scored or recorded as skipped; a time guard stops
               cleanly before `--stop-at` and writes `partial.json` instead.
  check-gates  CPU. Exit 0 only if the build gate, the run's tokenization check and the smoke gate all say pass for the
               pinned SHA (the scoring job's first step).

Plans (design §8; owner decisions 2026-12-14 in X34v2_design.md §10):
  v2       u, n0: aligned, swapped, neutral; i0, i1: neutral only.
  v1       every v1 item set (twin, mfail, plain_twin, decoy_twin): all three lines. v1's frozen readout (X1's analyse
           through `wf.research.x34.analysis`) needs the twins under every line (C2, completeness), so v1's evaluation
           readings use this plan.
  v1core   twin and mfail: all three lines; X3's plain and decoy twins not scored (cheaper; v1's descriptive decoy flag
           then not computable).
  t1min    the v2 design's reduced T1 (§8): mfail all three lines, twin neutral only. v1's frozen readout cannot read it.
  inline   "SET=line|line;SET=line;*=line" (lines: aligned, swapped, absent), e.g. for a new item class.
Readouts: R1 = the reply score (arm "aligned" etc.), R2 = the yes/no question (arm "yn_aligned" etc.).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

LINES = ("aligned", "swapped", "absent")
READOUT_PREFIX = {"R1": "", "R2": "yn_"}
CONTEXT = {"qwen3-8b": 40960, "llama3.1-8b": 131072, "mistral-7b-v0.3": 32768, "olmo2-7b-instruct": 4096}  # v1's
CONTEXT_MARGIN = 64  # v1's tokcheck margin: the prompt plus 64 tokens must fit
MODELS = tuple(CONTEXT)
PLANS = {
    "v2": {"u": LINES, "n0": LINES, "i0": ("absent",), "i1": ("absent",)},
    "v1": {"twin": LINES, "mfail": LINES, "plain_twin": LINES, "decoy_twin": LINES},
    "v1core": {"twin": LINES, "mfail": LINES, "plain_twin": (), "decoy_twin": ()},
    "t1min": {"mfail": LINES, "twin": ("absent",)},
}
# BabyAI world-seed spans an evaluation item may come from; everything else (v1 examples 2M, smoke 3M, practice 4M-5M,
# v2 dry 6.5M, v2 validation 6.9M) is refused
EVAL_SEED_SPANS = ((1_000_000, 1_500_000, "v1 test"), (1_500_000, 2_000_000, "v1 crossed evaluation"),
                   (6_000_000, 6_500_000, "v2 evaluation"))
DRY_SPAN = (6_500_000, 6_900_000)
GATE_FILES = ("build_gate.json", "smoke_gate.json")


# ---------------- small utilities ----------------

def sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_write_json(p: str | Path, obj) -> None:
    """Write to a temporary file in the same directory, fsync, then rename over the target (atomic on POSIX)."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    with open(tmp, "w") as f:
        f.write(json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    try:
        fd = os.open(p.parent, os.O_RDONLY)
        os.fsync(fd)
        os.close(fd)
    except OSError:
        pass


def append_line(p: Path, rec: dict) -> None:
    with open(p, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(p: Path) -> list[dict]:
    """Every complete line; a final line cut by a killed job is dropped and the file truncated to the good lines."""
    if not p.exists():
        return []
    raw = p.read_text()
    good, cut = [], False
    for x in raw.splitlines():
        try:
            good.append(json.loads(x))
        except json.JSONDecodeError:
            cut = True
    if cut or (raw and not raw.endswith("\n")):
        with open(p, "w") as f:
            f.write("".join(json.dumps(g, default=float) + "\n" for g in good))
            f.flush()
            os.fsync(f.fileno())
    return good


def load_items(path: str, sha: str) -> list[dict]:
    """The pinned file only (X1's loader: SHA-256 of the file, stored item hashes, unique ids)."""
    from wf.research import x1

    return x1.load_items(path, sha)


# ---------------- plans ----------------

def parse_plan(plan: str) -> dict[str, tuple[str, ...]]:
    if plan in PLANS:
        return dict(PLANS[plan])
    out = {}
    for part in plan.split(";"):
        if not part.strip():
            continue
        k, _, v = part.partition("=")
        lines = tuple(x for x in v.split("|") if x)
        bad = [x for x in lines if x not in LINES]
        if not k or bad:
            raise SystemExit(f"bad plan entry {part!r}")
        out[k.strip()] = lines
    if not out:
        raise SystemExit(f"unknown plan {plan!r}")
    return out


def parse_readouts(s: str) -> tuple[str, ...]:
    rs = tuple(x.strip() for x in s.split(",") if x.strip())
    if not rs or any(r not in READOUT_PREFIX for r in rs) or len(set(rs)) != len(rs):
        raise SystemExit(f"readouts must be a subset of R1,R2; got {s!r}")
    return rs


def planned_arms(t: dict, plan: dict, readouts: tuple[str, ...]) -> list[str]:
    s = t["item_set"]
    if s in plan:
        lines = plan[s]
    elif "*" in plan:
        lines = plan["*"]
    else:
        raise SystemExit(f"{t['id']}: item set {s!r} is not in the plan {sorted(plan)}: refused")
    return [READOUT_PREFIX[r] + ln for r in readouts for ln in lines]


def item_order(items: list[dict]) -> list[dict]:
    """A fixed order that spreads classes evenly (by a hash of the id), so a run stopped by the time guard leaves every
    class about equally complete instead of the file's last class empty."""
    return sorted(items, key=lambda t: hashlib.sha256(t["id"].encode()).hexdigest())


# ---------------- population refusals ----------------

def _in_span(seed: int, spans) -> str | None:
    for lo, hi, name in spans:
        if lo <= int(seed) < hi:
            return name
    return None


def is_v2_record(t: dict) -> bool:
    return str(t.get("id", "")).startswith("x4v2") or str(t.get("logging", "")).startswith("tail-gap")


def refusal(t: dict, population: str) -> str | None:
    """Why item `t` may not be scored in `population` ("eval" or "smoke"), or None."""
    from wf.research.x34 import practice as PR

    if population == "eval":
        if t.get("practice") or "smoke_part" in t or ":" in str(t.get("id", "")):
            return "practice or smoke record"
        if t.get("env") == "tau":
            if PR.is_practice_user(t.get("user", "")) or PR.is_practice_user(t.get("game_id", "")):
                return "practice-partition user"
            return None
        if t.get("env") == "babyai":
            seed = t.get("world_seed")
            if seed is None or not str(t.get("game_id", "")).endswith(f"/{seed}"):
                return "babyai item without a consistent world seed"
            span = _in_span(seed, EVAL_SEED_SPANS)
            if span is None:
                return f"world seed {seed} outside every evaluation span"
            if is_v2_record(t) != (span == "v2 evaluation"):
                return f"world seed {seed} ({span}) does not match the record's version"
            return None
        return f"environment {t.get('env')!r} is not scored by this pipeline"
    if population == "smoke":
        if t.get("env") == "babyai" and is_v2_record(t):
            return None if DRY_SPAN[0] <= int(t["world_seed"]) < DRY_SPAN[1] else "v2 item outside the dry span"
        if t.get("practice") is True and PR.is_practice_item(t) and t.get("env") in ("babyai", "tau"):
            return None
        return "not a dry v2 item or a v1 practice item"
    raise ValueError(population)


def require_population(items: list[dict], population: str) -> None:
    bad = [(t.get("id"), r) for t in items if (r := refusal(t, population))]
    if bad or not items:
        raise SystemExit(f"{population}: refused {len(bad)} items, e.g. {bad[:3]}" if bad else f"{population}: no items")


def context_rule(model: str, t: dict) -> bool:
    """v1's context rule: OLMo-2-7B is not run in X3 (x34_crossenv_rules.md §4)."""
    return not (model == "olmo2-7b-instruct" and t.get("env") == "tau")


# ---------------- few-shot examples and manifests ----------------

FEWSHOT_DIR = Path(__file__).resolve().parents[1] / "x34"


def fewshots(d: str | Path = FEWSHOT_DIR) -> dict:
    from wf.research.x34 import prompts as P

    d = Path(d)
    out = {}
    for env, name in (("tau", "fewshot_x3.json"), ("babyai", "fewshot_x4.json")):
        out[env], out[env + "_sha256"] = P.load_fewshot(d / name)
    return out


def manifest(items: list[dict], items_sha: str, plan: dict, fs: dict) -> dict:
    """Primary-variant prompt hashes for every arm the plan could score (both readouts), unfolded messages."""
    from wf.research.x34v2 import prompt_variants as V

    hashes, diff_ok = {}, True
    for t in items:
        arms = planned_arms(t, plan, ("R1", "R2"))
        hashes[t["id"]] = {a: V.prompt_sha(V.render("primary", None, t, a, fs)) for a in arms}
        if len({a.removeprefix("yn_") for a in arms}) == 3:
            diff_ok = diff_ok and V.only_task_line_differs("primary", t, fs)
    return {"items_sha256": items_sha, "variant": "primary", "fewshot_sha256": {k: v for k, v in fs.items()
            if k.endswith("_sha256")}, "only_task_line_differs": diff_ok, "n_items": len(items), "prompts": hashes}


def cmd_manifest(a) -> int:
    items = load_items(a.items, a.items_sha)
    plan = parse_plan(a.plan)
    m = manifest(items, a.items_sha, plan, fewshots(a.fewshot_dir))
    m["plan"] = a.plan
    if not m["only_task_line_differs"]:
        raise SystemExit("a prompt differs between lines in more than the task line: manifest refused")
    atomic_write_json(a.out, m)
    print(json.dumps({k: v for k, v in m.items() if k != "prompts"}))
    return 0


def check_identity(t: dict, arm: str, fs: dict, man: dict) -> str:
    """Re-render the primary prompt; it must reproduce the manifest's hash. Returns the hash."""
    from wf.research.x34v2 import prompt_variants as V

    h = V.prompt_sha(V.render("primary", None, t, arm, fs))
    want = man["prompts"].get(t["id"], {}).get(arm)
    if want != h:
        raise SystemExit(f"{t['id']} {arm}: prompt does not reproduce the build manifest ({want} != {h}): refused")
    return h


# ---------------- tokenization check (CPU) ----------------

def cmd_tokcheck(a) -> int:
    """v1's tokenization gate, with the selected variant's renderer substituted for v1's, and per-model context counts."""
    from transformers import AutoTokenizer

    from wf.families import _ids
    from wf.research import x1
    from wf.research.x34 import score as S1
    from wf.research.x34v2 import prompt_variants as V
    from wf.scoring.logodds import LogoddsScorer

    items = load_items(a.items, a.items_sha)
    require_population(items, "eval")
    plan = parse_plan(a.plan)
    for t in items:
        planned_arms(t, plan, ("R1",))  # refuses an item set outside the plan
    fs = fewshots(a.fewshot_dir)
    render = V.get(a.prompt_variant)
    specs = x1.chat_models()
    out = {"run": a.run, "items_sha256": a.items_sha, "variant": a.prompt_variant, "plan": a.plan, "models": {},
           "pass": False}
    orig = S1.item_messages
    S1.item_messages = lambda spec, t, arm, fs_: render(spec, t, arm, fs_)  # v1's checks, this variant's prompts
    try:
        for m in a.models:
            spec = specs[m]
            sc0 = LogoddsScorer(spec.hf_id, model_tag=m, load=False, template_kwargs=spec.template_kwargs)
            tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=sc0.revision, trust_remote_code=True)
            sc = LogoddsScorer.for_tokenizer(spec.hf_id, tok, model_tag=m, template_kwargs=spec.template_kwargs)
            its = [t for t in items if context_rule(m, t)]
            rec = S1.tokenization_checks(sc, spec, its, fs, S1.P.ARMS) if its else {"ok": True, "n_problems": 0,
                                                                                    "problems": [], "note": "context rule"}
            over, lens = 0, []
            for t in its:
                n = max(len(_ids(sc._encode(render(spec, t, arm, fs)))) for arm in planned_arms(t, plan, ("R1", "R2")))
                lens.append(n)
                over += n + CONTEXT_MARGIN > CONTEXT[m]
            rec.update({"context": CONTEXT[m], "n_items": len(its), "n_over_context_items": over,
                        "prompt_tokens_median": statistics.median(lens) if lens else None,
                        "prompt_tokens_max": max(lens) if lens else None, "tokenizer_revision": sc0.revision,
                        "n_context_rule_excluded": len(items) - len(its)})
            out["models"][m] = rec
            atomic_write_json(a.out, out)  # rewritten per model; "pass" stays False until the end
            print(m, {k: rec.get(k) for k in ("ok", "n_problems", "prompt_tokens_max", "n_over_context_items")}, flush=True)
    finally:
        S1.item_messages = orig
    out["pass"] = all(r["ok"] for r in out["models"].values()) and len(out["models"]) == len(a.models)
    atomic_write_json(a.out, out)
    return 0 if out["pass"] else 1


# ---------------- scoring core (shared by smoke and eval; the scorer object is injected) ----------------

def _gpu() -> str:
    from wf.research import x1

    return x1._gpu()


def prompt_tokens(scorer, msgs) -> int:
    from wf.families import _ids

    return len(_ids(scorer._encode(msgs)))


def score_call(scorer, spec, t: dict, arm: str, msgs: list[dict]) -> dict:
    from wf.research.x34 import prompts as P

    how, plus, minus = P.readout(t, arm)
    fn = scorer.score_one_token_pair if how == "one" else scorer.score_pair
    return {"how": how, "result": fn(transition_id=t["id"], condition=arm, messages=msgs, o_plus=plus, o_minus=minus)}


class Run:
    """One (model, run name, prompt variant) output directory under OUT/scores/<run>/<variant>/<model>/."""

    def __init__(self, out_root, run: str, variant: str, model: str):
        self.d = Path(out_root) / "scores" / run / variant / model
        self.scores, self.skipped = self.d / "scores.jsonl", self.d / "skipped.jsonl"
        self.done, self.partial, self.meta = self.d / "done.json", self.d / "partial.json", self.d / "run_meta.json"


def _meta(run: Run, meta: dict) -> None:
    """Resume only with the same inputs (X1's rule, without pinning the GPU type: the GPU of every job is recorded)."""
    if run.meta.exists():
        old = json.loads(run.meta.read_text())
        for k in ("commit", "model", "revision", "items_sha256", "plan", "readouts", "variant", "run", "manifest_sha256"):
            if old.get(k) != meta.get(k):
                raise SystemExit(f"{run.d}: resumed with a different {k} ({old.get(k)} != {meta.get(k)})")
        meta["jobs"] = old.get("jobs", []) + [meta.get("slurm_job_id")]
        meta["gpus"] = old.get("gpus", []) + [meta.get("gpu")]
    else:
        meta["jobs"], meta["gpus"] = [meta.get("slurm_job_id")], [meta.get("gpu")]
    atomic_write_json(run.meta, meta)


def _rates(rows: list[dict]) -> dict:
    out = {}
    for how in ("one", "pair"):
        s = [r["seconds"] for r in rows if r.get("how") == how and r.get("seconds") is not None]
        if s:
            passes = 1 if how == "one" else 2
            out[how] = {"n": len(s), "median_s_per_call": statistics.median(s), "mean_s_per_call": sum(s) / len(s),
                        "mean_s_per_pass": sum(s) / len(s) / passes}
    return out


class TimeGuard:
    """Stops before `stop_at` (epoch seconds), leaving room for the slowest call seen so far, at least `floor_s`."""

    def __init__(self, stop_at: float | None, floor_s: float = 120.0, clock=time.time):
        self.stop_at, self.floor_s, self.clock, self.slowest = stop_at, floor_s, clock, 0.0

    def seen(self, s: float) -> None:
        self.slowest = max(self.slowest, s)

    def must_stop(self) -> bool:
        return self.stop_at is not None and self.clock() + max(self.floor_s, 3 * self.slowest) >= self.stop_at


def score_run(*, scorer, spec, model: str, run_name: str, items: list[dict], items_sha: str, plan_name: str,
              readouts: tuple[str, ...], variant: str, fs: dict, man: dict, out_root, guard: TimeGuard,
              prov: dict, gpu: str) -> str:
    """Scores one run for one model. Returns "done", "already done" or "stopped". The scorer is already loaded."""
    from wf.research.x34v2 import prompt_variants as V

    plan = parse_plan(plan_name)
    run = Run(out_root, run_name, variant, model)
    run.d.mkdir(parents=True, exist_ok=True)
    meta = {"workstream": "X34v2", "kind": "evaluation scoring", "run": run_name, "model": model,
            "revision": getattr(scorer, "revision", None), "items_sha256": items_sha, "plan": plan_name,
            "readouts": list(readouts), "variant": variant, "manifest_sha256": man.get("_sha256"),
            "fewshot_sha256": {k: v for k, v in fs.items() if k.endswith("_sha256")}, "gpu": gpu, **prov}
    if run.done.exists():
        d = json.loads(run.done.read_text())
        if d.get("items_sha256") != items_sha or d.get("model") != model:
            raise SystemExit(f"{run.done}: marker for other inputs")
        return "already done"
    _meta(run, meta)
    hashes = {t["id"]: t["item_hash"] for t in items}
    saved = read_jsonl(run.scores)
    if any(hashes.get(s["transition_id"]) != s.get("item_hash") for s in saved):
        raise SystemExit(f"{run.scores}: saved scores belong to other items")
    skipped = read_jsonl(run.skipped)
    done = {(s["transition_id"], s["condition"]) for s in saved} | {(s["transition_id"], s["condition"]) for s in skipped}
    want = [(t, arm) for t in item_order(items) for arm in planned_arms(t, plan, readouts)]
    want_keys = {(t["id"], arm) for t, arm in want}
    if done - want_keys:
        raise SystemExit(f"{run.d}: saved keys outside the plan, e.g. {sorted(done - want_keys)[:2]}")
    todo = [(t, arm) for t, arm in want if (t["id"], arm) not in done]
    t0, n_new, stopped = time.time(), 0, False
    for t, arm in todo:
        if guard.must_stop():
            stopped = True
            break
        base = {"transition_id": t["id"], "condition": arm, "item_hash": t["item_hash"], "run": run_name,
                "variant": variant, "item_set": t["item_set"], "game_id": t["game_id"], "pair_id": t.get("pair_id")}
        if not context_rule(model, t):
            append_line(run.skipped, {**base, "reason": "context_rule"})
            continue
        primary_h = check_identity(t, arm, fs, man)
        msgs = V.render(variant, spec, t, arm, fs)
        n_tok = prompt_tokens(scorer, msgs)
        if n_tok + CONTEXT_MARGIN > CONTEXT[model]:
            append_line(run.skipped, {**base, "reason": "over_context", "prompt_tokens": n_tok, "context": CONTEXT[model]})
            continue
        ts = time.time()
        try:
            r = score_call(scorer, spec, t, arm, msgs)
        except ValueError as e:  # the scorer refuses a non-finite log-odds: recorded, counted as missing
            append_line(run.skipped, {**base, "reason": "nonfinite", "error": str(e)[:200]})
            continue
        sec = time.time() - ts
        guard.seen(sec)
        append_line(run.scores, {**r["result"].to_dict(), **base, "how": r["how"], "seconds": sec,
                                 "prompt_tokens": n_tok, "prompt_sha256": V.prompt_sha(msgs),
                                 "primary_prompt_sha256": primary_h})
        n_new += 1
        if n_new % 200 == 0:
            print(f"[{model}/{run_name}] {n_new}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
    saved, skipped = read_jsonl(run.scores), read_jsonl(run.skipped)
    have = {(s["transition_id"], s["condition"]) for s in saved} | {(s["transition_id"], s["condition"]) for s in skipped}
    by = defaultdict(Counter)
    for s in saved:
        by[s["item_set"]][s["condition"]] += 1
    summary = {"model": model, "run": run_name, "variant": variant, "items_sha256": items_sha, "plan": plan_name,
               "readouts": list(readouts), "commit": prov.get("commit"), "n_expected": len(want_keys),
               "n_scored": len(saved), "n_skipped": dict(Counter(s["reason"] for s in skipped)),
               "scored_by_set_and_arm": {k: dict(v) for k, v in by.items()}, "rates": _rates(saved),
               "gpus": json.loads(run.meta.read_text()).get("gpus"), "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if have >= want_keys:
        atomic_write_json(run.done, summary)
        if run.partial.exists():
            run.partial.unlink()
        return "done"
    summary["stopped"] = "time guard" if stopped else "incomplete"
    atomic_write_json(run.partial, summary)
    return "stopped"


def _load_scorer(model: str):
    from wf.research import x1
    from wf.scoring.logodds import LogoddsScorer

    spec = x1.chat_models()[model]
    return spec, LogoddsScorer(spec.hf_id, model_tag=model, attn_implementation=spec.attn_implementation,
                               template_kwargs=spec.template_kwargs)


def _provenance(require_clean: bool) -> dict:
    from wf.research import x1

    prov = x1.provenance()
    if require_clean and not prov["clean"]:
        raise SystemExit("the working tree has uncommitted changes: refused")
    return prov


def _load_manifest(path: str, items_sha: str) -> dict:
    man = json.loads(Path(path).read_text())
    if man.get("items_sha256") != items_sha or man.get("variant") != "primary":
        raise SystemExit(f"{path}: manifest for other items ({man.get('items_sha256')}): refused")
    man["_sha256"] = sha256_file(path)
    return man


def cmd_eval(a, scorer_factory=_load_scorer, require_clean: bool | None = None) -> int:
    from wf.research.x34v2 import prompt_variants as V
    from wf.util import is_mock

    if a.model not in CONTEXT:
        raise SystemExit(f"unknown model {a.model}; known {sorted(CONTEXT)}")
    V.get(a.prompt_variant)  # a stub or unknown variant is refused here
    readouts = parse_readouts(a.readouts)
    n = len(a.run)
    if not (len(a.items) == len(a.items_sha) == len(a.plan) == len(a.manifest) == n) or n == 0:
        raise SystemExit("give --run, --items, --items-sha, --plan and --manifest once per run, in the same order")
    fs = fewshots(a.fewshot_dir)
    runs = []
    for name, f, sha, plan, mf in zip(a.run, a.items, a.items_sha, a.plan, a.manifest):
        items = load_items(f, sha)  # refuses a file whose SHA-256 differs from the pinned one
        require_population(items, "eval")
        pl = parse_plan(plan)
        for t in items:
            planned_arms(t, pl, readouts)
        runs.append((name, items, sha, plan, _load_manifest(mf, sha)))
    prov = _provenance(require_clean if require_clean is not None else not is_mock())
    gpu = _gpu()
    if not is_mock() and require_clean is not False and gpu == "cpu":
        raise SystemExit("no GPU: refused")
    guard = TimeGuard(a.stop_at)
    pending = [r for r in runs if not Run(a.out_root, r[0], a.prompt_variant, a.model).done.exists()]
    status = {r[0]: "already done" for r in runs if r not in pending}
    if pending:
        t_load = time.time()
        spec, scorer = scorer_factory(a.model)
        print(f"[{a.model}] loaded in {time.time() - t_load:.0f}s on {gpu}", flush=True)
        try:
            for name, items, sha, plan, man in pending:
                if guard.must_stop():
                    status[name] = "not started (time guard)"
                    continue
                status[name] = score_run(scorer=scorer, spec=spec, model=a.model, run_name=name, items=items,
                                         items_sha=sha, plan_name=plan, readouts=readouts, variant=a.prompt_variant,
                                         fs=fs, man=man, out_root=a.out_root, guard=guard, prov=prov, gpu=gpu)
        finally:
            scorer.close()
    print(f"[{a.model}] {status}", flush=True)
    return 0 if all(v in ("done", "already done") for v in status.values()) else 3


# ---------------- smoke (neutral line only) ----------------

SMOKE_LINES = ("absent",)


def smoke_items(files: list[tuple[str, str, int]]) -> list[dict]:
    """The first n allowed items of each file, in file order (dry v2 items or v1 practice items only)."""
    out = []
    for f, sha, n in files:
        items = load_items(f, sha)
        require_population(items, "smoke")
        out += items[:n]
    return out


def cmd_smoke(a, scorer_factory=_load_scorer, require_clean: bool | None = None) -> int:
    from wf.research.x34v2 import prompt_variants as V
    from wf.util import is_mock

    if not (len(a.items) == len(a.items_sha) == len(a.n)):
        raise SystemExit("give --items, --items-sha and --n once per file")
    items = smoke_items(list(zip(a.items, a.items_sha, a.n)))
    man = json.loads(Path(a.manifest).read_text()) if a.manifest else None
    fs = fewshots(a.fewshot_dir)
    prov = _provenance(require_clean if require_clean is not None else not is_mock())
    gpu = _gpu()
    d = Path(a.out_root) / "smoke" / a.model
    d.mkdir(parents=True, exist_ok=True)
    sp = d / "scores.jsonl"
    saved = read_jsonl(sp)
    done = {(s["transition_id"], s["condition"]) for s in saved}
    arms = [READOUT_PREFIX[r] + ln for r in ("R1", "R2") for ln in SMOKE_LINES]  # neutral line only, both readouts
    todo = [(t, arm) for t in items for arm in arms if (t["id"], arm) not in done and context_rule(a.model, t)]
    identity = {"checked": 0, "mismatch": 0, "not_in_manifest": 0}
    for t in items:  # every smoke prompt, scored now or earlier, against the build manifest where it has one
        for arm in arms:
            if man is not None and t["id"] in man["prompts"]:
                identity["checked"] += 1
                identity["mismatch"] += V.prompt_sha(V.render("primary", None, t, arm, fs)) != man["prompts"][t["id"]].get(arm)
            else:
                identity["not_in_manifest"] += 1
    t_load = time.time()
    spec, scorer = scorer_factory(a.model)
    load_s = time.time() - t_load
    try:
        for t, arm in todo:
            if arm.removeprefix("yn_") != "absent":  # defensive: the smoke never renders a goal line
                raise SystemExit(f"smoke refused arm {arm}")
            msgs = V.render("primary", spec, t, arm, fs)
            n_tok = prompt_tokens(scorer, msgs)
            ts = time.time()
            try:
                r = score_call(scorer, spec, t, arm, msgs)
                rec = {**r["result"].to_dict(), "how": r["how"]}
            except ValueError as e:
                rec = {"transition_id": t["id"], "condition": arm, "L": float("nan"), "error": str(e)[:200]}
            append_line(sp, {**rec, "item_hash": t["item_hash"], "env": t["env"], "v2": is_v2_record(t),
                             "seconds": time.time() - ts, "prompt_tokens": n_tok})
    finally:
        scorer.close()
    atomic_write_json(d / "smoke_meta.json", {"model": a.model, "gpu": gpu, "load_s": load_s, "identity": identity,
                                              "n_items": len(items), "items_sha256": dict(zip(a.items, a.items_sha)),
                                              **prov})
    print(f"[{a.model}] smoke: {len(todo)} calls, identity {identity}", flush=True)
    return 0


def smoke_gate(root: str | Path, models: list[str], expected: dict[str, int]) -> dict:
    """Reads only neutral-line rows: every expected call finite, prompt identity, and rates per model and kind."""
    out = {"pass": False, "models": {}, "reads": "neutral line only; no treatment contrast"}
    ok_all = True
    for m in models:
        d = Path(root) / "smoke" / m
        rows = read_jsonl(d / "scores.jsonl")
        meta = json.loads((d / "smoke_meta.json").read_text()) if (d / "smoke_meta.json").exists() else {}
        bad_arm = [r["condition"] for r in rows if r["condition"].removeprefix("yn_") != "absent"]
        finite = [r for r in rows if isinstance(r.get("L"), (int, float)) and math.isfinite(r["L"])
                  and all(k in r for k in ("how", "seconds", "prompt_tokens"))]
        kinds = defaultdict(list)
        for r in finite:
            kinds[f"{'v2' if r.get('v2') else r.get('env')}/{r.get('how', '?')}"].append(r)
        rates = {k: {"n": len(v), "median_s_per_call": statistics.median(x["seconds"] for x in v),
                     "mean_s_per_call": sum(x["seconds"] for x in v) / len(v),
                     "mean_s_per_pass": sum(x["seconds"] for x in v) / len(v) / (2 if k.endswith("/pair") else 1),
                     "median_prompt_tokens": statistics.median(x["prompt_tokens"] for x in v)} for k, v in kinds.items()}
        ident = meta.get("identity", {})
        ok = (not bad_arm and len(finite) == len(rows) == expected.get(m, -1) and ident.get("checked", 0) > 0
              and ident.get("mismatch", 1) == 0 and bool(rates))
        ok_all = ok_all and ok
        out["models"][m] = {"pass": ok, "n_rows": len(rows), "n_finite": len(finite), "n_expected": expected.get(m),
                            "non_neutral_rows": len(bad_arm), "identity": ident, "rates": rates,
                            "load_s": meta.get("load_s"), "gpu": meta.get("gpu")}
    out["pass"] = ok_all and bool(models)
    return out


def cmd_smoke_gate(a) -> int:
    items = smoke_items(list(zip(a.items, a.items_sha, a.n)))
    expected = {m: 2 * sum(context_rule(m, t) for t in items) for m in a.models}  # neutral line x (R1, R2)
    g = smoke_gate(a.root, a.models, expected)
    g["commit"] = a.commit
    atomic_write_json(a.out, g)
    print(json.dumps({m: {k: v[k] for k in ("pass", "n_finite", "n_expected")} for m, v in g["models"].items()}))
    return 0 if g["pass"] else 1


# ---------------- gate check before scoring ----------------

def gates_ok(root: str | Path, run: str, items_sha: str, variant: str = "primary") -> tuple[bool, list[str]]:
    """Build gate (and, for a run the build made, its pinned SHA), the run's tokenization check for this variant, and the
    smoke gate. A missing or unreadable file is a failure."""
    g = Path(root) / "gates"
    why = []

    def load(p):
        try:
            return json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            why.append(f"{p}: missing or unreadable")
            return None

    b = load(g / "build_gate.json")
    if b is not None:
        if b.get("pass") is not True:
            why.append("build gate did not pass")
        f = b.get("files", {}).get(run)
        if f is not None and f.get("sha256") != items_sha:
            why.append(f"build gate pins {run} at {f.get('sha256')}, not {items_sha}")
        if f is None and not (g / f"extra_{run}.json").exists():
            why.append(f"{run} is not a build-gate file and has no gates/extra_{run}.json registration")
    t = load(g / "tokcheck" / f"{run}__{variant}.json")
    if t is not None:
        if t.get("pass") is not True:
            why.append(f"tokenization check for {run}/{variant} did not pass")
        if t.get("items_sha256") != items_sha:
            why.append(f"tokenization check for {run} was made on {t.get('items_sha256')}")
    s = load(g / "smoke_gate.json")
    if s is not None and s.get("pass") is not True:
        why.append("smoke gate did not pass")
    return not why, why


def cmd_check_gates(a) -> int:
    ok, why = gates_ok(a.root, a.run, a.items_sha, a.prompt_variant)
    print("gates pass" if ok else "gates FAIL: " + "; ".join(why), flush=True)
    return 0 if ok else 1


# ---------------- CLI ----------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.x34v2.score")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--items", required=True)
    m.add_argument("--items-sha", required=True)
    m.add_argument("--plan", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--fewshot-dir", default=str(FEWSHOT_DIR))
    k = sub.add_parser("tokcheck")
    k.add_argument("--run", required=True)
    k.add_argument("--items", required=True)
    k.add_argument("--items-sha", required=True)
    k.add_argument("--plan", required=True)
    k.add_argument("--prompt-variant", default="primary")
    k.add_argument("--out", required=True)
    k.add_argument("--models", nargs="+", default=list(MODELS))
    k.add_argument("--fewshot-dir", default=str(FEWSHOT_DIR))
    s = sub.add_parser("smoke")
    s.add_argument("--model", required=True)
    s.add_argument("--items", action="append", required=True)
    s.add_argument("--items-sha", action="append", required=True)
    s.add_argument("--n", action="append", type=int, required=True)
    s.add_argument("--manifest", default=None)
    s.add_argument("--out-root", required=True)
    s.add_argument("--fewshot-dir", default=str(FEWSHOT_DIR))
    sg = sub.add_parser("smoke-gate")
    sg.add_argument("--root", required=True)
    sg.add_argument("--items", action="append", required=True)
    sg.add_argument("--items-sha", action="append", required=True)
    sg.add_argument("--n", action="append", type=int, required=True)
    sg.add_argument("--models", nargs="+", default=list(MODELS))
    sg.add_argument("--out", required=True)
    sg.add_argument("--commit", default=None)
    e = sub.add_parser("eval")
    e.add_argument("--model", required=True)
    e.add_argument("--run", action="append", required=True)
    e.add_argument("--items", action="append", required=True)
    e.add_argument("--items-sha", action="append", required=True)
    e.add_argument("--plan", action="append", required=True)
    e.add_argument("--manifest", action="append", required=True)
    e.add_argument("--readouts", default="R1,R2")
    e.add_argument("--prompt-variant", default="primary")
    e.add_argument("--out-root", required=True)
    e.add_argument("--stop-at", type=float, default=None, help="epoch seconds; the time guard stops before this")
    e.add_argument("--fewshot-dir", default=str(FEWSHOT_DIR))
    c = sub.add_parser("check-gates")
    c.add_argument("--root", required=True)
    c.add_argument("--run", required=True)
    c.add_argument("--items-sha", required=True)
    c.add_argument("--prompt-variant", default="primary")
    a = ap.parse_args(argv)
    return {"manifest": cmd_manifest, "tokcheck": cmd_tokcheck, "smoke": cmd_smoke, "smoke-gate": cmd_smoke_gate,
            "eval": cmd_eval, "check-gates": cmd_check_gates}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
