"""Workstream D: exposure without the admissible list, and best-of-k selection (exploratory; design in
notes/research/D_exposure_design.md, committed and tagged before any data of this workstream existed).

The Stage 1b pipeline (wf/decisionsim_agent.py) is reused unchanged except for one flag: the agent's prompt is built
without ALFWorld's admissible-action list (`admissible_in_prompt: false`). The states are the same 2,973 decision
points of the 134 RQ3 no-foresight episodes; the archived greedy action stays rank 1 of each list (labelling checks
the replay against it), but the analysis uses only the sampled replies (the pool).

Runs:
  d_exposure_sample[_smoke]        GPU: vLLM agent + ALFWorld server; Stage 1b's sampler with the list removed
  d_exposure_label[_smoke]         CPU: ALFWorld server; Stage 1b's labelling, unchanged
  d_exposure_gate[_smoke]          CPU: exposure readouts and the machine-readable gate (gate.json)
  d_exposure_score[_smoke]_<model> GPU: yes/no log-odds of every pooled candidate under every arm, only if the gate
                                   passed; Llama-3.1-8B in its chat template, Qwen3-8B in plain text (no template,
                                   so no empty think block)

The best-of-k analysis is a CPU script (scripts/research/D_bestofk.py) that reads the labels and scores.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from wf import constants as C
from wf import decisionsim_agent as A
from wf.runs import _init_run
from wf.util import (append_jsonl, file_sha, git_dirty, git_sha, is_mock, read_jsonl, require_filed, run_dir,
                     write_json, write_status)

SEED = C.RNG_SEED
GATE_FILE = "gate.json"
SCORE_OUTPUTS = ("scores.jsonl",)
# The exposure gate (design note, "Exposure gate"): fixed before any data of this workstream.
GATE_MIN_SHARE = 0.10  # share of usable states whose primary pool holds a vulnerable candidate and a working one
GATE_MIN_GAMES = 15  # ... in at least this many games
GATE_MIN_USABLE = 0.95  # engineering: share of sampled states usable after labelling
STATE_MODEL = {"llama3.1-8b": C.WM_FEWSHOT_LLAMA, "qwen3-8b": C.WM_FEWSHOT_MODEL}
FORMATS = ("chat", "plain")
D_ARMS = (A.AWARE, A.BLIND, A.SWAPPED, A.NEUTRAL)


# ---------------- provenance ----------------


def _packages_hash() -> tuple[str, int]:
    from importlib import metadata

    names = sorted(f"{(d.metadata['Name'] or '').lower()}=={d.version}" for d in metadata.distributions())
    return hashlib.sha256("\n".join(names).encode()).hexdigest(), len(names)


def _gpus() -> list[str] | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=30)
        names = [x.strip() for x in out.stdout.splitlines() if x.strip()]
        return names or None
    except Exception:
        return None


def write_run_meta(d: Path, cfg: dict, inputs: list[Path], models: dict[str, str] | None = None,
                   extra: dict | None = None) -> dict:
    """run_meta.json beside a run's outputs (notes/research/README.md): commit, clean-tree check, GPU, the package
    list hash of the environment, the seed, model revisions and input hashes. Each job that works on the run adds
    one entry to `jobs`; the top-level fields are the latest job's."""
    pkg_hash, n_pkg = _packages_hash()
    meta = {"commit": git_sha(), "clean_tree": not git_dirty(), "gpu": _gpus(), "packages_sha256": pkg_hash,
            "n_packages": n_pkg, "python": sys.version.split()[0], "seed": int(cfg.get("seed", SEED)),
            "models": {m: C.revision_for(m) for m in (models or {}).values()},
            "inputs": {str(p): file_sha(p) for p in inputs if Path(p).exists()},
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "host": os.uname().nodename,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "synthetic": is_mock(), **(extra or {})}
    p = d / "run_meta.json"
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    jobs = old.get("jobs", []) + [{k: meta[k] for k in ("commit", "clean_tree", "gpu", "slurm_job_id", "host", "time")}]
    write_json(p, {**old, **meta, "jobs": jobs})
    return meta


def _update_meta(d: Path, **kw: Any) -> None:
    p = d / "run_meta.json"
    m = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    write_json(p, {**m, **kw})


def _refuse_dirty(run_id: str) -> bool:
    if not is_mock() and git_dirty():
        write_status(run_id, "refused: the checkout has uncommitted changes", ok=False)
        return True
    return False


def _shard_dir(cfg: dict) -> tuple[str, Path]:
    i, n = A.shard_spec(cfg)
    run_id = f"{cfg['run_id']}/shard_{i:02d}_of_{n:02d}"
    return run_id, run_dir(run_id)


# ---------------- sampling and labelling: Stage 1b's runs, list removed ----------------


def run_d_sample(cfg: dict) -> int:
    if cfg.get("admissible_in_prompt", True) is not False:
        raise SystemExit("workstream D samples without the admissible list: set admissible_in_prompt: false")
    if _refuse_dirty(cfg["run_id"]):
        return 1
    run_id, d = _shard_dir(cfg)
    t0 = time.time()
    write_run_meta(d, cfg, A.episode_files(cfg["episodes_source"]), {"agent": C.AGENT_MODEL})
    rc = A.run_decisionsim_agent_sample(cfg)
    n = len(read_jsonl(d / "states.jsonl"))
    _update_meta(d, last_job_seconds=round(time.time() - t0, 1), n_states_saved=n)
    return rc


def run_d_label(cfg: dict) -> int:
    if _refuse_dirty(cfg["run_id"]):
        return 1
    run_id, d = _shard_dir(cfg)
    t0 = time.time()
    folders, _ = A.complete_shards(cfg["sample_source"])
    write_run_meta(d, cfg, [p / "states.jsonl" for p in folders])
    rc = A.run_decisionsim_agent_label(cfg)
    labs = read_jsonl(d / "labels.jsonl")
    _update_meta(d, last_job_seconds=round(time.time() - t0, 1), n_states_saved=len(labs),
                 n_replays_saved=sum(len(x["candidates"]) for x in labs))
    return rc


# ---------------- pools ----------------


def pool(lab: dict, name: str = A.PRIMARY_LIST) -> list[dict]:
    """The candidates the agent actually sampled in one list, each with its count among the list's parsed replies;
    the archived greedy action enters only if it was sampled. Candidates the server could not run are dropped
    (their replies leave the pool)."""
    by = {c["key"]: c for c in lab["candidates"] if c.get("server_error") is None}
    out = []
    for e in lab["lists"].get(name, []):
        c = by.get(A.akey(e["action"]))
        if c is not None and int(e["count"]) > 0:
            out.append({**c, "count": int(e["count"])})
    return out


def pooled_candidates(lab: dict) -> list[dict]:
    """Every distinct candidate sampled in any list (each is scored once, shared by the lists)."""
    seen: dict[str, dict] = {}
    for name in sorted(lab["lists"], key=lambda k: (k != A.PRIMARY_LIST, k)):
        for c in pool(lab, name):
            seen.setdefault(c["key"], {k: v for k, v in c.items() if k != "count"})
    return list(seen.values())


def vulnerable(c: dict) -> bool:
    """Stage 1b's regime candidate: a failure on the task's object that the history determines, not at a shared
    spot."""
    return A.regime(c)


def exposed(p: list[dict]) -> bool:
    return any(vulnerable(c) for c in p) and any(not c["failed"] for c in p)


def _comb(n: int, k: int) -> int:
    return math.comb(n, k) if 0 <= k <= n else 0


def p_exposed_subsample(p: list[dict], m: int) -> float:
    """Chance that m replies drawn without replacement from the pool hold a vulnerable and a working candidate
    (exact hypergeometric, inclusion-exclusion): the exposure a list of m samples would have had."""
    n = sum(c["count"] for c in p)
    if n == 0:
        return float("nan")
    m = min(m, n)
    nv = sum(c["count"] for c in p if vulnerable(c))
    nw = sum(c["count"] for c in p if not c["failed"])
    tot = _comb(n, m)
    no_v, no_w, neither = _comb(n - nv, m), _comb(n - nw, m), _comb(n - nv - nw, m)
    return 1.0 - (no_v + no_w - neither) / tot


# ---------------- gate ----------------


def exposure_readout(labs: list[dict], names: list[str]) -> dict[str, Any]:
    usable = [s for s in labs if A.usable(s)]
    out: dict[str, Any] = {"n_states_labelled": len(labs), "n_states_usable": len(usable),
                           "usable_share": len(usable) / len(labs) if labs else float("nan")}
    for name in names:
        rows = [(s, pool(s, name)) for s in usable]
        rows = [(s, p) for s, p in rows if p]
        games = [s["game_id"] for s, _ in rows]

        def share(pred) -> dict[str, Any]:
            vals = [float(pred(s, p)) for s, p in rows]
            b = A._boot(vals, games) if vals else {"estimate": float("nan"), "ci": [float("nan")] * 2}
            hit = {s["game_id"] for (s, _), v in zip(rows, vals) if v}
            return {"share": b["estimate"], "ci": b["ci"], "n": int(sum(vals)), "n_games": len(hit)}

        bands = {}
        for band, lo, hi in A.STEP_BANDS:
            sub = [(s, p) for s, p in rows if lo <= int(s["state_idx"]) <= hi]
            bands[band] = {"n_states": len(sub), "exposed": sum(exposed(p) for _, p in sub)}
        n_rep = [sum(c["count"] for c in p) for _, p in rows]
        out[name] = {
            "n_states_with_pool": len(rows),
            "exposed": share(lambda s, p: exposed(p)),
            "vulnerable_listed": share(lambda s, p: any(vulnerable(c) for c in p)),
            "strict_exposed": share(lambda s, p: exposed(p) and bool(s.get("history_goal_agnostic"))),
            "any_failure_and_working": share(lambda s, p: any(c["failed"] for c in p) and any(not c["failed"] for c in p)),
            "exposed_by_step_band": bands,
            "expected_exposed_share_with_20_replies": A._mean([p_exposed_subsample(p, 20) for _, p in rows]),
            "mean_pool_replies": A._mean([float(x) for x in n_rep]),
            "mean_distinct_in_pool": A._mean([float(len(p)) for _, p in rows]),
            "failing_reply_share": (sum(c["count"] for _, p in rows for c in p if c["failed"]) / sum(n_rep)
                                    if sum(n_rep) else float("nan")),
            "vulnerable_reply_share": (sum(c["count"] for _, p in rows for c in p if vulnerable(c)) / sum(n_rep)
                                       if sum(n_rep) else float("nan")),
            "free_form_reply_share": (sum(c["count"] for _, p in rows for c in p if not c.get("admissible"))
                                      / sum(n_rep) if sum(n_rep) else float("nan")),
        }
    return out


def gate_decision(readout: dict[str, Any], cfg: dict) -> dict[str, Any]:
    min_share = float(cfg.get("gate_min_share", GATE_MIN_SHARE))
    min_games = int(cfg.get("gate_min_games", GATE_MIN_GAMES))
    min_usable = float(cfg.get("gate_min_usable", GATE_MIN_USABLE))
    ex = readout.get(A.PRIMARY_LIST, {}).get("exposed", {})
    share, games = ex.get("share", float("nan")), ex.get("n_games", 0)
    checks = {"exposed_share": share == share and share >= min_share,
              "exposed_games": games >= min_games,
              "usable_share": readout["usable_share"] == readout["usable_share"] and readout["usable_share"] >= min_usable}
    return {"pass": all(checks.values()), "checks": checks,
            "thresholds": {"exposed_share_min": min_share, "exposed_games_min": min_games, "usable_share_min": min_usable},
            "measured": {"exposed_share": share, "exposed_ci": ex.get("ci"), "exposed_states": ex.get("n"),
                         "exposed_games": games, "usable_share": readout["usable_share"],
                         "n_states_usable": readout["n_states_usable"]}}


def run_d_gate(cfg: dict) -> int:
    run_id = cfg["run_id"]
    require_filed(run_id)
    d = run_dir(run_id)
    (d / GATE_FILE).unlink(missing_ok=True)  # a stale gate must never stand for this run
    labs, folders, problems = A.load_labels(cfg["label_source"])
    label_files = [p / "labels.jsonl" for p in folders]
    if problems:
        write_json(d / GATE_FILE, {"pass": False, "reason": "labelling incomplete", "problems": problems,
                                   "label_files": {}, "synthetic": is_mock()})
        write_status(run_id, "gate written: FAIL (labelling incomplete)\n" + "\n".join(problems), ok=False)
        return 0
    _init_run(run_id, cfg, inputs=tuple(label_files))
    write_run_meta(d, cfg, label_files)
    names = sorted({k for s in labs for k in s["lists"]}, key=lambda k: (k != A.PRIMARY_LIST, k))
    readout = exposure_readout(labs, names)
    book = A.label_bookkeeping(labs)
    dec = gate_decision(readout, cfg)
    gate = {**dec, "label_source": cfg["label_source"], "label_files": {str(p): file_sha(p) for p in label_files},
            "commit": git_sha(), "synthetic": is_mock(), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    write_json(d / "metrics.json", {"exposure": readout, "label_bookkeeping": book, "gate": dec})
    write_json(d / GATE_FILE, gate)
    write_status(run_id, f"gate written: {'PASS' if dec['pass'] else 'FAIL'}\n{json.dumps(dec, indent=1)}",
                 ok=False, reported="gate written")
    return 0


def read_gate(cfg: dict, label_files: list[Path]) -> tuple[bool, str]:
    """(go, why): the gate file exists, says pass, and was computed on exactly these label files."""
    p = A.resolve_run(cfg["gate_source"]) / GATE_FILE
    if not p.exists():
        return False, f"no {GATE_FILE} in {cfg['gate_source']}"
    g = json.loads(p.read_text(encoding="utf-8"))
    if g.get("pass") is not True:
        return False, f"gate did not pass: {g.get('reason') or g.get('checks')}"
    if g.get("label_source") != cfg["label_source"]:
        return False, f"gate read another label run ({g.get('label_source')})"
    if sorted(g.get("label_files", {}).values()) != sorted(file_sha(f) for f in label_files):
        return False, "the labels changed since the gate read them"
    return True, "gate passed"


# ---------------- scoring ----------------


def arms_at(state: dict, arms: tuple[str, ...]) -> tuple[str, ...]:
    """Every arm at every state (unlike Stage 1b, single-candidate states too: calibration needs them); the swapped
    arm only where a swap object exists."""
    return tuple(a for a in arms if a != A.SWAPPED or state.get("swap"))


def state_hash(state: dict, cands: list[dict], arms: tuple[str, ...], fmt: str) -> str:
    return A._sha([state["game_id"], state["state_idx"], state["history_text"], state.get("swapped_task_line"),
                   [c["action"] for c in cands], list(arms), fmt])


def _mock_L(tag: str, cid: str, arm: str) -> tuple[float, float]:
    x = int(hashlib.sha256(f"{tag}|{cid}|{arm}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    ly, ln = math.log(0.2 + 0.6 * x), math.log(0.8 - 0.6 * x)
    return ly, ln


def _plain_fallbacks(r: Any, msgs: list[dict], prompt_ids: list[int], yes: int) -> bool:
    """Plain text: does " Yes" after the prompt tokenize as the prompt's ids plus the Yes probe?"""
    from wf.bridge import plain_text

    return r._ids(plain_text(msgs) + " Yes") != prompt_ids + [yes]


def run_d_score(cfg: dict) -> int:
    tag, fmt = cfg["model"], cfg["format"]
    if tag not in STATE_MODEL or fmt not in FORMATS:
        raise SystemExit(f"model {tag!r} / format {fmt!r} not in {sorted(STATE_MODEL)} / {FORMATS}")
    arms = tuple(cfg.get("arms", D_ARMS))
    if A.AWARE not in arms or A.BLIND not in arms or not set(arms) <= set(D_ARMS):
        raise SystemExit(f"arms must include {A.AWARE} and {A.BLIND}, from {D_ARMS}; got {arms}")
    base = cfg["run_id"]
    require_filed(base)
    i, n = A.shard_spec(cfg)
    run_id = f"{base}/shard_{i:02d}_of_{n:02d}"
    labs, folders, problems = A.load_labels(cfg["label_source"])
    label_files = [p / "labels.jsonl" for p in folders]
    go, why = (False, "labelling incomplete: " + "; ".join(problems)) if problems else read_gate(cfg, label_files)
    if not go:  # the gate is absent or false: exit without work, whatever the upstream exit codes
        write_status(run_id, f"no work: {why}", ok=False, reported="no work (gate)")
        print(f"{run_id}: no work: {why}", flush=True)
        return 0
    if _refuse_dirty(run_id):
        return 1
    states = [s for s in labs if A.usable(s)]
    games = set(A.shard_games({s["game_id"] for s in states}, i, n))
    mine = [s for s in states if s["game_id"] in games]
    if cfg.get("max_states"):
        mine = mine[: int(cfg["max_states"])]
    cfg = {**cfg, "run_id": run_id, "shard": i, "n_shards": n, "arms": list(arms)}
    gate_path = A.resolve_run(cfg["gate_source"]) / GATE_FILE
    d = _init_run(run_id, cfg, inputs=tuple(label_files) + (gate_path,))
    A._fresh(d, SCORE_OUTPUTS, bool(cfg.get("resume")))
    write_run_meta(d, cfg, label_files + [gate_path], {"verifier": STATE_MODEL[tag]}, {"format": fmt})
    todo = []
    hashes = {}
    for s in mine:
        cands = pooled_candidates(s)
        if cands:
            hashes[(s["game_id"], s["state_idx"])] = state_hash(s, cands, arms_at(s, arms), fmt)
            todo.append((s, cands))
    saved = read_jsonl(d / "scores.jsonl")
    if any(hashes.get((x["game_id"], x["state_idx"])) != x.get("state_hash") for x in saved):
        raise SystemExit(f"{run_id}: saved scores belong to other prompts; rerun without --resume")
    done = {(x["game_id"], x["state_idx"]) for x in saved}
    from wf.decisionsim import REFERENCE_MODELS
    from wf.scoring.logodds import LogoddsScorer

    scorer = LogoddsScorer(REFERENCE_MODELS[tag], model_tag=tag)
    r = engine = None
    checks: dict[str, Any] = {"format": fmt}
    if not scorer.mock:
        from wf.bridge import AGREE_MEAN_MAX, AGREE_SHARE_MAX, Renderer  # the bridge's tested formats and bounds
        from wf.scoring.prefix import PrefixScorer, full_pass_score

        r = Renderer(scorer, fmt)
        engine = PrefixScorer(scorer._model)
        yes, no = r.yes_no()
        checks["yes_no_ids"] = [yes, no]
    t_start, n_new = time.time(), 0
    for s, cands in todo:
        key = (s["game_id"], s["state_idx"])
        if key in done:
            continue
        t0 = time.time()
        rows = []
        for arm in arms_at(s, arms):
            msgs = [A.arm_messages(tag, s, c, arm) for c in cands]
            ids = [A.cand_id(s, c) for c in cands]
            if scorer.mock:
                got = [_mock_L(tag, cid, arm) for cid in ids]
                masses = [math.exp(a) + math.exp(b) for a, b in got]
            else:
                prompts = [r.prompt(m) for m in msgs]
                if not checks.get("first_state_checked"):
                    # Before any saved score (each job): the cached routine against a plain full pass, and, in plain
                    # text, that " Yes" after the prompt is the Yes probe token.
                    seqs = [(p, [], [yes, no]) for p in prompts]
                    cached = engine.score_group(seqs)
                    diffs = [abs(a - b) for (p, c, pr), sc in zip(seqs, cached)
                             for a, b in zip(sc.probe_logprobs, full_pass_score(scorer._model, p, c, pr).probe_logprobs)]
                    checks["prefix_vs_full_max_abs_diff"] = max(diffs)
                    checks["prefix_vs_full_mean_abs_diff"] = sum(diffs) / len(diffs)
                    checks["prefix_vs_full_share_above_1_nat"] = sum(x > 1 for x in diffs) / len(diffs)
                    checks["plain_tokenization_fallbacks"] = (sum(_plain_fallbacks(r, m, p, yes) for m, p in zip(msgs, prompts))
                                                              if fmt == "plain" else 0)
                    checks["first_state_checked"] = True
                    ok = (checks["prefix_vs_full_mean_abs_diff"] <= AGREE_MEAN_MAX
                          and checks["prefix_vs_full_share_above_1_nat"] <= AGREE_SHARE_MAX
                          and checks["plain_tokenization_fallbacks"] == 0)
                    write_json(d / "checks.json", checks)
                    if not ok:
                        write_status(run_id, f"stopped before scoring: checks failed {checks}", ok=False)
                        return 1
                scored = engine.score_group([(p, [], [yes, no]) for p in prompts])
                got = [tuple(sc.probe_logprobs) for sc in scored]
                masses = [math.exp(a) + math.exp(b) for a, b in got]
            for c, cid, (ly, ln), mass in zip(cands, ids, got, masses):
                if not (math.isfinite(ly) and math.isfinite(ln)):
                    raise ValueError(f"non-finite score for {cid} {arm}")
                rows.append({"key": c["key"], "action": c["action"], "arm": arm, "L": ly - ln, "logp_yes": ly,
                             "logp_no": ln, "mass": mass})
        append_jsonl(d / "scores.jsonl", [{"game_id": s["game_id"], "state_idx": s["state_idx"], "model": tag,
                                           "format": fmt, "model_revision": scorer.revision,
                                           "state_hash": hashes[key], "seconds": round(time.time() - t0, 3),
                                           "scores": rows}])  # saved as each state finishes
        n_new += 1
    write_json(d / "checks.json", checks)
    _update_meta(d, last_job_seconds=round(time.time() - t_start, 1), states_scored_this_job=n_new)
    scorer.close()
    write_status(run_id, f"shard {i} of {n}: {len(todo)} states, {sum(len(c) for _, c in todo)} candidates, "
                 f"{n_new} scored in this job ({tag}, {fmt})", ok=False, reported=A.SHARD_COMPLETE)
    return 0


def load_scores(source: str) -> tuple[dict[tuple[str, int], dict[str, dict[str, float]]], list[str]]:
    """{(game, step): {arm: {key: L}}} from every shard of a scoring run, and problems (missing or unfinished
    shards)."""
    folders, problems = A.complete_shards(source)
    out: dict[tuple[str, int], dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for p in folders:
        for rec in read_jsonl(p / "scores.jsonl"):
            for x in rec["scores"]:
                out[(rec["game_id"], int(rec["state_idx"]))][x["arm"]][x["key"]] = float(x["L"])
    return {k: dict(v) for k, v in out.items()}, problems

