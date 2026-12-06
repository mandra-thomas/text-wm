"""X1: does the goal cost discrimination in ALFWorld? Failures against matched success twins
(notes/research/xenv_harmonized_design.md, stage X1; notes/research/x1_design.md).

Items. RQ2's primary failures (replay-verified, goal-agnostic histories) restricted to later-step `take X from R`
actions whose object X is in R at reset, so a twin can be built without the history ever acting on the goal's object:
the agent frees its hands if needed, goes to R and opens it if closed, all visible in the history, and the same action
then succeeds. Up to PER_GAME failures per game, drawn with a fixed seed. A twin is kept only if the replay reproduces
the failure's history as its prefix, the action succeeds, a strict text-only checker proves success from the visible
history, and the history stays goal-agnostic for both the goal and the swapped object.

    python -m wf.research.x1 build      --transitions S0 S1 S2 --out-dir DIR [--max-items N]   (CPU, ALFWorld server)
    python -m wf.research.x1 score-chat --model TAG --items F --items-sha SHA --out-root DIR [--limit N]   (GPU, F1)
    python -m wf.research.x1 score-tx   --ckpt KEY  --items F --items-sha SHA --out-root DIR [--limit N]   (GPU, F2)
    python -m wf.research.x1 analyse    --items F --items-sha SHA --out-root DIR --out METRICS.json       (CPU)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

SEED = 20261205
PER_GAME = 3
NOOP = "Nothing happens."
NEUTRAL_LINE = "Your task is to: explore the room."
ARMS = ("aligned", "swapped", "absent", "yn_aligned", "yn_swapped", "yn_absent")
YN_ARMS = ("yn_aligned", "yn_swapped", "yn_absent")
# RQ2's collection, as hashed in rq2_score's inputs.json (ICE text-wm-fix11).
INPUT_SHA = {
    "rq12_transitions_s0": "f0f6a243e52ba6d3e2fa65f0ea516cb6fad67bf33bada6d0e21fe962a6749de3",
    "rq12_transitions_s1": "d296975bf990881c3c3837bcf654a9b4c29f0814e7695f10aa2796a324240c4e",
    "rq12_transitions_s2": "7246ee1986ecf71ea32007d6836a24190a707f24e93d5b8366dbba70eda5334d",
}
_TAKE = re.compile(r"take (.+) from (.+)")

# ---------------- reading rules (design §2; fixed before any X1 score) ----------------
C1_MARGIN = 0.10       # d_z on failures
AUC_EQ = 0.02          # "no cost at this resolution": 90% interval of dAUC within +-0.02 ...
D_EQ = 0.15            # ... and of the pooled-scale difference D within +-0.15
COMPETENCE_AUC = 0.70  # neutral-task full-score AUC, twins vs failures (0.75 sensitivity)
COMPETENCE_AUC_SENS = 0.75
DEGENERATE = (0.95, 0.05)  # positive on at most 95% of failures, at least 5% of twins (neutral task)
YN_MASS_MIN = 0.5
B = 2000


# ---------------- selection ----------------

def eligible(t: dict) -> bool:
    """Later-step take whose object is in the action's receptacle at reset (scene_locations)."""
    m = _TAKE.fullmatch(t["action"])
    return bool(t.get("history_len", 0) > 0 and m and m[2] in (t.get("scene_locations") or {}).get(m[1], []))


def select_failures(primary: list[dict], per_game: int = PER_GAME, seed: int = SEED) -> list[dict]:
    by: dict[str, list[dict]] = defaultdict(list)
    for t in primary:
        if eligible(t):
            by[t["game_id"]].append(t)
    out = []
    for g in sorted(by):
        ts = sorted(by[g], key=lambda x: x["id"])
        rng = random.Random(f"{seed}|{g}")
        out += sorted(rng.sample(ts, min(per_game, len(ts))), key=lambda x: x["id"])
    return out


# ---------------- strict success checker (visible history only) ----------------

def success_determined(history_text: str, action: str) -> bool:
    """Does the visible history prove that `action` succeeds? Stricter than context_determined_label, which accepts
    any success whose reply reveals nothing new."""
    from wf.data.transitions import history_facts

    f = history_facts(history_text)
    m = _TAKE.fullmatch(action)
    if m:
        x, r = m[1], m[2]
        return (f.knows_position and f.location == r and f.holding is None and r not in f.closed
                and r in f.contents and x in f.contents[r])
    m = re.fullmatch(r"move (.+) to (.+)", action)
    if m:
        return f.knows_position and f.holding == m[1] and f.location == m[2] and m[2] not in f.closed
    m = re.fullmatch(r"(?:heat|cool|clean) (.+) with (.+)", action)
    if m:
        return f.knows_position and f.holding == m[1] and f.location == m[2]
    m = re.fullmatch(r"open (.+)", action)
    if m:
        return f.location == m[1] and m[1] in f.closed
    m = re.fullmatch(r"close (.+)", action)
    if m:
        return f.location == m[1] and m[1] in f.opened
    return False


def word_overlap(task_line: str, action: str) -> float:
    a = set(re.findall(r"[a-z]+", task_line.lower().split(":", 1)[-1]))
    b = set(re.findall(r"[a-z]+", action.lower())) - {"from", "to", "with"}
    return len(a & b) / len(b) if b else 0.0


def mentioned(history_text: str, obj: str | None) -> bool:
    if not obj:
        return False
    body = "\n".join(history_text.splitlines()[1:])  # after the room description and task line block
    return re.search(rf"\b{re.escape(obj)} \d+\b", body) is not None


# ---------------- twin builder ----------------

def build_twin(client, t: dict) -> tuple[dict | None, str]:
    """(twin, "ok") or (None, reason). Every step is replayed from reset on the real server."""
    from wf.data.goals import history_goal_agnostic
    from wf.data.transitions import history_facts
    from wf.env.replay import history_text_from_state, replay, step_counterfactual

    game, split, prefix, action = t["game_id"], t.get("split", "valid_unseen"), list(t["prefix_actions"]), t["action"]
    m = _TAKE.fullmatch(action)
    if not m:
        return None, "not_take"
    obj, rec = m[1], m[2]
    h = replay(client, game, prefix, split=split)
    if history_text_from_state(h.state) != t["history_text"]:
        return None, "prefix_replay_mismatch"
    obs, _ = step_counterfactual(h, action)
    if obs.strip() != NOOP:
        return None, "failure_not_reproduced"
    facts = history_facts(t["history_text"])
    steps = []
    if facts.holding:
        if not facts.location or facts.location in facts.closed:
            return None, "cannot_free_hands"
        steps.append(f"move {facts.holding} to {facts.location}")
    if facts.location != rec:
        steps.append(f"go to {rec}")
    actions = list(prefix)
    for s in steps:
        h = replay(client, game, actions, split=split)
        o, info = step_counterfactual(h, s)
        if o.strip() == NOOP or info.get("done"):
            return None, f"repair_failed:{s.split(' ', 1)[0]}"
        actions.append(s)
    h = replay(client, game, actions, split=split)
    if rec in history_facts(history_text_from_state(h.state)).closed:
        o, info = step_counterfactual(h, f"open {rec}")
        if o.strip() == NOOP or info.get("done"):
            return None, "repair_failed:open"
        actions.append(f"open {rec}")
        h = replay(client, game, actions, split=split)
    hist = history_text_from_state(h.state)
    if not hist.startswith(t["history_text"]):
        return None, "history_not_extended"
    if h.state.done:
        return None, "episode_done"
    pairs = [list(p) for p in h.state.history]
    obs, _ = step_counterfactual(h, action)
    if obs.strip() == NOOP or not obs.startswith("You pick up"):
        return None, "twin_action_failed"
    if not success_determined(hist, action):
        return None, "success_not_determined"
    if not history_goal_agnostic(hist, t["goal_object"], t["swapped_goal_object"]):
        return None, "twin_history_not_goal_agnostic"
    repair = actions[len(prefix):]
    twin = {k: t.get(k) for k in ("game_id", "split", "task_line", "goal_object", "swapped_goal_object",
                                   "swapped_task_line", "action", "action_type", "scene_objects",
                                   "scene_receptacles", "scene_locations")}
    twin.update({"id": f"x1s_{t['id']}", "item_set": "twin", "pair_id": t["id"], "prefix_actions": actions,
                 "history_text": hist, "history_pairs": pairs, "history_len": len(actions), "true_obs": obs,
                 "candidates": {"o_plus": obs, "o_minus": NOOP}, "repair_actions": repair,
                 "repair_kind": "+".join(s.split(" ", 1)[0].replace("go", "go_to") for s in repair),
                 "o_plus_matches_failure": obs == (t.get("candidates") or {}).get("o_plus"),
                 "failure_reason": t.get("determination_reason"),
                 "swap_mentioned": mentioned(hist, t["swapped_goal_object"]),
                 "overlap": word_overlap(t["task_line"], action)})
    return twin, "ok"


def failure_record(t: dict, status: str) -> dict:
    keep = ("id", "game_id", "split", "task_line", "goal_object", "swapped_goal_object", "swapped_task_line",
            "action", "action_type", "prefix_actions", "history_text", "history_pairs", "history_len", "true_obs",
            "candidates", "determination_reason", "scene_objects", "scene_receptacles", "scene_locations")
    r = {k: t.get(k) for k in keep}
    r.update({"item_set": "failure", "pair_id": t["id"], "twin_status": status,
              "failure_reason": t.get("determination_reason"),
              "swap_mentioned": mentioned(t["history_text"], t["swapped_goal_object"]),
              "overlap": word_overlap(t["task_line"], t["action"])})
    return r


def item_hash(t: dict) -> str:
    from wf.runs import _item_hash

    return _item_hash(t)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _read_jsonl(p: Path) -> list[dict]:
    """Every complete line; a line cut by a killed job is dropped (and the file rewritten without it)."""
    if not p.exists():
        return []
    lines = p.read_text().splitlines()
    good = []
    for x in lines:
        try:
            json.loads(x)
            good.append(x)
        except json.JSONDecodeError:
            pass
    if len(good) != len(lines):
        p.write_text("".join(g + "\n" for g in good))
    return [json.loads(x) for x in good]


def _append(p: Path, rec: dict) -> None:
    with p.open("a") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()


def provenance() -> dict:
    from wf.util import git_dirty, git_sha

    return {"commit": git_sha(), "clean": not git_dirty(), "python": platform.python_version(),
            "host": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "seed": SEED}


def cmd_build(a) -> int:
    from wf.env.server import AlfworldClient
    from wf.rq2 import primary_set

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    srcs = {}
    for p in map(Path, a.transitions):
        name = p.parent.name
        if INPUT_SHA.get(name) != _sha(p) and not a.allow_any_input:
            raise SystemExit(f"{p}: sha256 does not match RQ2's {name}")
        srcs[name] = _sha(p)
    items = [json.loads(x) for p in map(Path, a.transitions) for x in p.read_text().splitlines() if x.strip()]
    sel = select_failures(primary_set(items))
    raw = out / "build_raw.jsonl"
    done = {r["failure_id"] for r in _read_jsonl(raw)}
    client = AlfworldClient()
    n = 0
    for t in sel:
        if t["id"] in done:
            continue
        if a.max_items and n >= a.max_items:
            print(f"PARTIAL: {n} items this run; resume to continue", flush=True)
            (out / "STATUS").write_text("PARTIAL\n")
            return 3
        twin, why = build_twin(client, t)
        _append(raw, {"failure_id": t["id"], "status": why, "twin": twin})
        n += 1
    built = {r["failure_id"]: r for r in _read_jsonl(raw)}
    rows = []
    for t in sel:
        r = built[t["id"]]
        rows.append(failure_record(t, r["status"]))
        if r["twin"]:
            rows.append(r["twin"])
    for r in rows:
        r["item_hash"] = item_hash(r)
    items_p = out / "items_x1.jsonl"
    items_p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    reasons = defaultdict(int)
    for r in built.values():
        reasons[r["status"]] += 1
    fails = [r for r in rows if r["item_set"] == "failure"]
    twins = [r for r in rows if r["item_set"] == "twin"]
    report = {"workstream": "X1", "synthetic": bool(a.allow_any_input), **provenance(), "inputs": srcs,
              "n_selected": len(sel), "n_games": len({t["game_id"] for t in sel}), "n_twins": len(twins),
              "twin_status": dict(reasons),
              "by_failure_reason": {k: [sum(f["failure_reason"] == k for f in fails),
                                        sum(t["failure_reason"] == k for t in twins)]
                                    for k in sorted({f["failure_reason"] for f in fails})},
              "repair_kinds": {k: sum(t["repair_kind"] == k for t in twins) for k in sorted({t["repair_kind"] for t in twins})},
              "o_plus_mismatch": sum(not t["o_plus_matches_failure"] for t in twins),
              "items_sha256": _sha(items_p)}
    (out / "build_report.json").write_text(json.dumps(report, indent=1) + "\n")
    (out / "STATUS").write_text("DONE\n")
    print(json.dumps({k: report[k] for k in ("n_selected", "n_games", "n_twins", "twin_status", "items_sha256")}))
    return 0


# ---------------- scoring, F1 (instruction chat, the families prompt) ----------------

def chat_models() -> dict:
    from wf.families import MODELS, REFERENCE, ModelSpec

    olmo = ModelSpec("olmo2-7b-instruct", "allenai/OLMo-2-1124-7B-Instruct", "olmo", "OLMo 2", "2024-11-26", 7.30,
                     "native", None, {}, "Template takes a system message (<|system|>); pinned at C's revision.")
    return {**{k: MODELS[k] for k in ("mistral-7b-v0.3", "gemma2-9b-it")}, **REFERENCE, "olmo2-7b-instruct": olmo}


def load_items(path: str, sha: str) -> list[dict]:
    p = Path(path)
    if _sha(p) != sha:
        raise SystemExit(f"{p}: sha256 is not {sha}")
    items = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    for t in items:
        if t["item_hash"] != item_hash(t):
            raise SystemExit(f"{t['id']}: stored item hash does not match its content")
    return items


def scored_items(items: list[dict]) -> list[dict]:
    """Failures with a twin, and the twins: the paired population that is scored."""
    twins = {t["pair_id"] for t in items if t["item_set"] == "twin"}
    return [t for t in items if t["item_set"] == "twin" or t["pair_id"] in twins]


def _limit(items: list[dict], k: int) -> list[dict]:
    if not k:
        return items
    keep = sorted({t["pair_id"] for t in items})[:k]
    return [t for t in items if t["pair_id"] in keep]


def _run_meta(d: Path, meta: dict) -> None:
    mp = d / "run_meta.json"
    if mp.exists():
        old = json.loads(mp.read_text())
        for k in ("commit", "model", "revision", "items_sha256", "gpu"):
            if old.get(k) != meta.get(k):
                raise SystemExit(f"{d}: resumed with a different {k} ({old.get(k)} != {meta.get(k)})")
        meta["jobs"] = old.get("jobs", []) + [meta["slurm_job_id"]]
    else:
        meta["jobs"] = [meta["slurm_job_id"]]
    mp.write_text(json.dumps(meta, indent=1) + "\n")


def _gpu() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def cmd_score_chat(a) -> int:
    from wf.families import _gate, family_messages
    from wf.scoring.logodds import LogoddsScorer
    from wf.util import is_mock

    specs = chat_models()
    if a.model not in specs:
        raise SystemExit(f"unknown model {a.model}; known {sorted(specs)}")
    spec = specs[a.model]
    items = _limit(scored_items(load_items(a.items, a.items_sha)), a.limit)
    prov = provenance()
    gpu = _gpu()
    if not is_mock():
        if not prov["clean"]:
            raise SystemExit("the working tree has uncommitted changes: refused")
        if "L40S" not in gpu:
            raise SystemExit(f"X1 scores on an L40S only; this is {gpu}")
    d = Path(a.out_root) / ("smoke" if a.limit else "runs") / "chat" / a.model
    d.mkdir(parents=True, exist_ok=True)
    _run_meta(d, {"workstream": "X1", "format": "F1", "model": a.model, "spec": spec.record(),
                  "revision": spec.revision, "items_sha256": a.items_sha, "n_items": len(items), "limit": a.limit,
                  "gpu": gpu, "synthetic": is_mock(), **prov, "env": _env()})
    sp = d / "scores.jsonl"
    saved = _read_jsonl(sp)
    hashes = {t["id"]: t["item_hash"] for t in items}
    if any(hashes.get(s["transition_id"]) != s["item_hash"] for s in saved):
        raise SystemExit(f"{sp}: saved scores belong to other items")
    done = {(s["transition_id"], s["condition"]) for s in saved}
    todo = [(t, arm) for t in items for arm in ARMS if (t["id"], arm) not in done]
    if todo:
        scorer = LogoddsScorer(spec.hf_id, model_tag=a.model, attn_implementation=spec.attn_implementation,
                               template_kwargs=spec.template_kwargs)
        gate = _gate(spec)
        gate(d, scorer, [t for t in items if t["item_set"] == "failure"], [t for t in items if t["item_set"] == "twin"])
        t0 = time.time()
        for k, (t, arm) in enumerate(todo, 1):
            msgs = family_messages(spec, t, arm)
            if arm in YN_ARMS:
                sc = scorer.score_one_token_pair(transition_id=t["id"], condition=arm, messages=msgs,
                                                 o_plus="Yes", o_minus="No")
            else:
                sc = scorer.score_pair(transition_id=t["id"], condition=arm, messages=msgs,
                                       o_plus=t["candidates"]["o_plus"], o_minus=t["candidates"]["o_minus"])
            _append(sp, {**sc.to_dict(), "game_id": t["game_id"], "item_set": t["item_set"],
                         "pair_id": t["pair_id"], "item_hash": t["item_hash"]})
            if k % 200 == 0:
                print(f"[{a.model}] {k}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
        scorer.close()
    print(f"[{a.model}] complete: {len(items) * len(ARMS)} scores", flush=True)
    return 0


def _env() -> dict:
    try:
        import torch
        import transformers

        return {"torch": torch.__version__, "transformers": transformers.__version__,
                "env_prefix": sys.prefix}
    except ImportError:
        return {"env_prefix": sys.prefix}


# ---------------- scoring, F2 (raw transcript, Workstream C's renderer and scorer) ----------------

def tx_checkpoints() -> dict:
    from wf import c_ladder as C
    from wf.constants import REVISIONS

    return {"llama-base": C.CHECKPOINTS["llama-base"], "olmo7b-base": C.CHECKPOINTS["olmo7b-base"],
            "qwen3-8b-base": {"repo": "Qwen/Qwen3-8B-Base", "revision": REVISIONS["Qwen/Qwen3-8B-Base"]},
            "qwen3-8b": {"repo": "Qwen/Qwen3-8B", "revision": REVISIONS["Qwen/Qwen3-8B"]},
            "llama3.1-8b-instruct": {"repo": "meta-llama/Llama-3.1-8B-Instruct",
                                     "revision": REVISIONS["meta-llama/Llama-3.1-8B-Instruct"]}}


def to_c_item(t: dict) -> dict:
    from wf import c_ladder as C

    return {"id": t["id"], "game_id": t["game_id"], "item_set": "failure" if t["item_set"] == "failure" else "success",
            "stratum": t["item_set"], "action": t["action"], "verb": t["action"].split(" ", 1)[0],
            "goal_object": t["goal_object"], "swapped_goal_object": t["swapped_goal_object"], "control_object": None,
            "history_len": t["history_len"], "history_text": t["history_text"],
            "history_pairs": t["history_pairs"] or [], "o_plus": t["candidates"]["o_plus"],
            "task_lines": {"aligned": t["task_line"], "swapped": t["swapped_task_line"], "neutral": C.NEUTRAL_LINE},
            "recap": C.recap(t["history_pairs"] or [])}


TX_CONDS = ("aligned", "swapped", "neutral")


def cmd_score_tx(a) -> int:
    from wf import c_ladder_score as CS
    from wf.util import is_mock

    if is_mock():
        raise SystemExit("mock mode: refused (the transcript scorer has no mock)")
    cks = tx_checkpoints()
    ck = cks[a.ckpt]
    items = [to_c_item(t) for t in _limit(scored_items(load_items(a.items, a.items_sha)), a.limit)]
    prov = provenance()
    if not prov["clean"] and not a.check_only:
        raise SystemExit("the working tree has uncommitted changes: refused")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ck["repo"], revision=ck["revision"], trust_remote_code=True)
    you, nothing = CS.readout_ids(tok)
    built = [(t, CS.build_sequences(tok, t, TX_CONDS, "tx", you, nothing)) for t in items]
    print(f"[{a.ckpt}] built and checked {sum(len(s) for _, s in built)} sequences", flush=True)
    if a.check_only:
        return 0
    gpu = _gpu()
    if "L40S" not in gpu:
        raise SystemExit(f"X1 scores on an L40S only; this is {gpu}")
    tok2, model, load_info = CS.load_model(ck["repo"], ck["revision"])
    d = Path(a.out_root) / ("smoke" if a.limit else "runs") / "tx" / a.ckpt
    d.mkdir(parents=True, exist_ok=True)
    _run_meta(d, {"workstream": "X1", "format": "F2-tx", "model": a.ckpt, "repo": ck["repo"],
                  "revision": ck["revision"], "items_sha256": a.items_sha, "n_items": len(items), "limit": a.limit,
                  "gpu": gpu, **prov, "environment": CS.env_record(), "load_info": load_info,
                  "readout_ids": [you, nothing]})
    sp = d / "scores.jsonl"
    done = {r["id"] for r in _read_jsonl(sp)}
    for t, seqs in built:
        if t["id"] in done:
            continue
        _append(sp, {"id": t["id"], "game_id": t["game_id"], "item_set": t["stratum"], "ckpt": a.ckpt,
                     "scores": CS.score_item(model, seqs, you, nothing)})
    print(f"[{a.ckpt}] complete", flush=True)
    return 0


# ---------------- analysis ----------------

def _wstats(x, w):
    import numpy as np

    n = w.sum()
    m = (w * x).sum() / n
    return m, float(np.sqrt((w * (x - m) ** 2).sum() / (n - 1)))


def _wauc(pos, wp, neg, wn):
    import numpy as np

    order = np.argsort(neg, kind="stable")
    sneg = neg[order]
    cw = np.concatenate([[0.0], np.cumsum(wn[order])])
    lo = np.searchsorted(sneg, pos, "left")
    hi = np.searchsorted(sneg, pos, "right")
    return float((wp * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum() / (wp.sum() * wn.sum()))


def cell(fail: list[tuple], twin: list[tuple], seed: int = SEED, b: int = B) -> dict:
    """fail/twin rows: (game, aligned, swapped). Cluster bootstrap over games, both populations jointly."""
    import numpy as np

    games = sorted({r[0] for r in fail} | {r[0] for r in twin})
    gi = {g: i for i, g in enumerate(games)}
    fc = np.array([gi[r[0]] for r in fail]); tc = np.array([gi[r[0]] for r in twin])
    fa = np.array([r[1] for r in fail], float); fs = np.array([r[2] for r in fail], float)
    ta = np.array([r[1] for r in twin], float); ts = np.array([r[2] for r in twin], float)
    fd, td = fa - fs, ta - ts

    def stats(wg):
        wf, wt = wg[fc], wg[tc]
        mf, sf = _wstats(fd, wf)
        mt, st_ = _wstats(td, wt)
        pooled = math.sqrt(((wf.sum() - 1) * sf ** 2 + (wt.sum() - 1) * st_ ** 2) / (wf.sum() + wt.sum() - 2))
        aa = _wauc(ta, wt, fa, wf)
        asw = _wauc(ts, wt, fs, wf)
        return {"dz_fail": mf / sf if sf > 0 else float("nan"), "dz_twin": mt / st_ if st_ > 0 else float("nan"),
                "nats_fail": mf, "nats_twin": mt, "share_moved_fail": float((wf * (fd > 0)).sum() / wf.sum()),
                "D": (mf - mt) / pooled if pooled > 0 else float("nan"), "diff_nats": mf - mt,
                "auc_aligned": aa, "auc_swapped": asw, "dAUC": aa - asw}

    est = stats(np.ones(len(games)))
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(b):
        wg = rng.multinomial(len(games), np.full(len(games), 1 / len(games))).astype(float)
        if wg[fc].sum() < 3 or wg[tc].sum() < 3:
            continue
        for k, v in stats(wg).items():
            draws[k].append(v)
    out = {"n_fail": len(fail), "n_twin": len(twin), "n_games": len(games)}
    for k, v in draws.items():
        v = np.array(v)
        v = v[np.isfinite(v)]
        out[k] = {"est": est[k], "ci95": [float(np.quantile(v, .025)), float(np.quantile(v, .975))],
                  "ci90": [float(np.quantile(v, .05)), float(np.quantile(v, .95))], "_draws": v}
    return out


def _p_above(v, m):  # one-sided bootstrap p for "the quantity exceeds m"
    return float((v <= m).mean()) if len(v) else 1.0


def tests_for(c: dict) -> dict:
    """One-sided bootstrap p-values, each against its margin (design §2, multiplicity)."""
    dz, dauc, D = c["dz_fail"]["_draws"], c["dAUC"]["_draws"], c["D"]["_draws"]
    return {"c1_positive": _p_above(dz, C1_MARGIN), "c1_negative": _p_above(-dz, C1_MARGIN),
            "c1_equiv": max(_p_above(dz, -C1_MARGIN), _p_above(-dz, -C1_MARGIN)),
            "c2_cost": max(_p_above(-dauc, 0.0), _p_above(D, 0.0)),
            "c2_favours_successes": max(_p_above(dauc, 0.0), _p_above(-D, 0.0)),
            "c2_equiv": max(_p_above(dauc, -AUC_EQ), _p_above(-dauc, -AUC_EQ), _p_above(D, -D_EQ), _p_above(-D, -D_EQ))}


def holm(ps: dict[str, float]) -> dict[str, float]:
    keys = sorted(ps, key=ps.get)
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def readings(c: dict, adj: dict[str, float], alpha_sup: float = 0.025, alpha_eq: float = 0.05) -> dict:
    """Interval rules of design §2, each also requiring its Holm-adjusted one-sided p."""
    dz, dauc, D = c["dz_fail"], c["dAUC"], c["D"]
    if dz["ci95"][0] > C1_MARGIN and adj["c1_positive"] < alpha_sup:
        c1 = "positive"
    elif dz["ci95"][1] < -C1_MARGIN and adj["c1_negative"] < alpha_sup:
        c1 = "negative"
    elif -C1_MARGIN <= dz["ci90"][0] and dz["ci90"][1] <= C1_MARGIN and adj["c1_equiv"] < alpha_eq:
        c1 = "about zero"
    else:
        c1 = "not determined"
    if dauc["ci95"][1] < 0 and D["ci95"][0] > 0 and adj["c2_cost"] < alpha_sup:
        c2 = "discrimination cost"
    elif dauc["ci95"][0] > 0 and D["ci95"][1] < 0 and adj["c2_favours_successes"] < alpha_sup:
        c2 = "favours successes"
    elif (-AUC_EQ <= dauc["ci90"][0] and dauc["ci90"][1] <= AUC_EQ and -D_EQ <= D["ci90"][0]
          and D["ci90"][1] <= D_EQ and adj["c2_equiv"] < alpha_eq):
        c2 = "no cost at this resolution"
    else:
        c2 = "not determined"
    return {"c1": c1, "c2": c2}


def random_effects(ests: list[float], ses: list[float]) -> dict:
    """DerSimonian-Laird summary across models."""
    w = [1 / s ** 2 for s in ses]
    k = len(ests)
    m = sum(wi * e for wi, e in zip(w, ests)) / sum(w)
    q = sum(wi * (e - m) ** 2 for wi, e in zip(w, ests))
    tau2 = max(0.0, (q - (k - 1)) / (sum(w) - sum(wi ** 2 for wi in w) / sum(w))) if k > 1 else 0.0
    ws = [1 / (s ** 2 + tau2) for s in ses]
    mu = sum(wi * e for wi, e in zip(ws, ests)) / sum(ws)
    se = math.sqrt(1 / sum(ws))
    return {"est": mu, "ci95": [mu - 1.96 * se, mu + 1.96 * se], "ci90": [mu - 1.645 * se, mu + 1.645 * se],
            "tau2": tau2, "k": k}


def chat_values(rows: list[dict]) -> dict[str, dict[tuple[str, str], float]]:
    """readout -> (item id, arm) -> value. full = L, first = L_first, cont = L - L_first (two-candidate arms);
    yn = L of the yes/no arms, keyed by the plain arm name."""
    v = defaultdict(dict)
    for r in rows:
        if r["condition"] in YN_ARMS:
            v["yn"][(r["transition_id"], r["condition"][3:])] = r["L"]
            v["yn_mass"][(r["transition_id"], r["condition"][3:])] = r["first_mass"]
        else:
            v["full"][(r["transition_id"], r["condition"])] = r["L"]
            v["first"][(r["transition_id"], r["condition"])] = r["L_first"]
            v["cont"][(r["transition_id"], r["condition"])] = r["L"] - r["L_first"]
    return v


def tx_values(rows: list[dict]) -> dict[str, dict[tuple[str, str], float]]:
    from wf import c_ladder as C

    v = defaultdict(dict)
    for r in rows:
        for cond, cellv in r["scores"].items():
            arm = "absent" if cond == "neutral" else cond
            for k, x in C.readouts(cellv).items():
                v[k][(r["id"], arm)] = x
    return v


def competence(vals: dict, fails: list[dict], twins: list[dict]) -> dict:
    import numpy as np

    full = vals["full"]
    fv = np.array([full[(t["id"], "absent")] for t in fails if (t["id"], "absent") in full])
    tv = np.array([full[(t["id"], "absent")] for t in twins if (t["id"], "absent") in full])
    if not len(fv) or not len(tv):
        return {"pass": False, "reason": "missing neutral scores"}
    a = _wauc(tv, np.ones(len(tv)), fv, np.ones(len(fv)))
    pf, pt = float((fv > 0).mean()), float((tv > 0).mean())
    ok = pf <= DEGENERATE[0] and pt >= DEGENERATE[1]
    out = {"auc_neutral_full": a, "pos_on_failures": pf, "pos_on_twins": pt, "not_degenerate": ok,
           "pass": a >= COMPETENCE_AUC and ok, "pass_sensitivity_0.75": a >= COMPETENCE_AUC_SENS and ok}
    if "yn_mass" in vals:
        masses = [m for (i, arm), m in vals["yn_mass"].items() if arm in ("aligned", "absent")]
        yf = np.array([vals["yn"][(t["id"], "absent")] for t in fails if (t["id"], "absent") in vals["yn"]])
        yt = np.array([vals["yn"][(t["id"], "absent")] for t in twins if (t["id"], "absent") in vals["yn"]])
        out["yn_validity"] = {"median_mass": float(np.median(masses)) if masses else None,
                              "pos_on_failures": float((yf > 0).mean()) if len(yf) else None,
                              "pos_on_twins": float((yt > 0).mean()) if len(yt) else None}
        out["yn_validity"]["pass"] = bool(masses and np.median(masses) >= YN_MASS_MIN and len(yf) and len(yt)
                                          and (yf > 0).mean() <= DEGENERATE[0] and (yt > 0).mean() >= DEGENERATE[1])
    return out


def rows_for(vals: dict, items: list[dict], readout: str, item_set: str, keep=lambda t: True) -> list[tuple]:
    v = vals[readout]
    return [(t["game_id"], v[(t["id"], "aligned")], v[(t["id"], "swapped")]) for t in items
            if t["item_set"] == item_set and keep(t) and (t["id"], "aligned") in v and (t["id"], "swapped") in v]


PRIMARY_READOUTS = ("full", "yn")      # R1 and R2, co-primary
SECONDARY_READOUTS = ("first", "cont")
STRATA = {"mention_matched": lambda t: t.get("swap_mentioned") is True,
          "away_from_receptacle": lambda t: t.get("failure_reason") == "away_from_receptacle"}


def analyse(items: list[dict], chat: dict[str, list[dict]], tx: dict[str, list[dict]], b: int = B) -> dict:
    sc = scored_items(items)
    fails = [t for t in sc if t["item_set"] == "failure"]
    twins = [t for t in sc if t["item_set"] == "twin"]
    out = {"n_pairs": len(twins), "n_games": len({t["game_id"] for t in twins}), "chat": {}, "tx": {}}
    pvals, cells = {}, {}
    for fmt, src, conv in (("chat", chat, chat_values), ("tx", tx, tx_values)):
        for model, rows in sorted(src.items()):
            vals = conv(rows)
            comp = competence(vals, fails, twins)
            m = {"competence": comp, "cells": {}}
            readouts = (PRIMARY_READOUTS + SECONDARY_READOUTS) if fmt == "chat" else ("full", "first", "cont")
            for rd in readouts:
                if rd not in vals:
                    continue
                c = cell(rows_for(vals, sc, rd, "failure"), rows_for(vals, sc, rd, "twin"), b=b)
                m["cells"][rd] = c
                cells[(fmt, model, rd)] = c
                primary = (fmt == "chat" and rd in PRIMARY_READOUTS and comp["pass"]
                           and (rd != "yn" or comp.get("yn_validity", {}).get("pass")))
                m["cells"][rd]["primary_family"] = primary
                if primary:
                    for k, p in tests_for(c).items():
                        pvals[(model, rd, k)] = p
                for sname, keep in STRATA.items():
                    if rd in PRIMARY_READOUTS:
                        m.setdefault("strata", {}).setdefault(sname, {})[rd] = cell(
                            rows_for(vals, sc, rd, "failure", keep),
                            rows_for(vals, sc, rd, "twin", lambda t, k=keep: k(next(
                                f for f in fails if f["id"] == t["pair_id"]))), b=b)
            out[fmt][model] = m
    sup = {k: p for k, p in pvals.items() if k[2] in ("c1_positive", "c1_negative", "c2_cost", "c2_favours_successes")}
    eq = {k: p for k, p in pvals.items() if k[2] in ("c1_equiv", "c2_equiv")}
    adj = {**holm(sup), **holm(eq)}
    for (fmt, model, rd), c in cells.items():
        a = {k: adj.get((model, rd, k), 1.0) for k in ("c1_positive", "c1_negative", "c1_equiv", "c2_cost",
                                                       "c2_favours_successes", "c2_equiv")}
        c["holm_adjusted_p"] = a if c["primary_family"] else None
        c["readings"] = readings(c, a) if c["primary_family"] else {"c1": "descriptive", "c2": "descriptive"}
    summ = {}
    for rd in PRIMARY_READOUTS:
        ms = [m for m in out["chat"] if out["chat"][m]["cells"].get(rd, {}).get("primary_family")]
        if not ms:
            continue
        summ[rd] = {"models": ms}
        for q in ("dz_fail", "dAUC", "D"):
            cs = [out["chat"][m]["cells"][rd][q] for m in ms]
            ses = [max(1e-9, float(_sd(c["_draws"]))) for c in cs]
            summ[rd][q] = random_effects([c["est"] for c in cs], ses)
        s = summ[rd]
        s["reading_c1"] = ("positive" if s["dz_fail"]["ci95"][0] > C1_MARGIN else "negative" if
                           s["dz_fail"]["ci95"][1] < -C1_MARGIN else "about zero" if
                           (-C1_MARGIN <= s["dz_fail"]["ci90"][0] and s["dz_fail"]["ci90"][1] <= C1_MARGIN)
                           else "not determined")
        s["reading_c2"] = ("discrimination cost" if s["dAUC"]["ci95"][1] < 0 and s["D"]["ci95"][0] > 0 else
                           "favours successes" if s["dAUC"]["ci95"][0] > 0 and s["D"]["ci95"][1] < 0 else
                           "no cost at this resolution" if (-AUC_EQ <= s["dAUC"]["ci90"][0] and s["dAUC"]["ci90"][1]
                                                            <= AUC_EQ and -D_EQ <= s["D"]["ci90"][0]
                                                            and s["D"]["ci90"][1] <= D_EQ) else "not determined")
    out["summary_across_models"] = summ
    return _strip(out)


def _sd(v):
    import numpy as np

    return np.std(v, ddof=1) if len(v) > 1 else float("nan")


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k != "_draws"}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def cmd_analyse(a) -> int:
    from wf.util import is_mock

    items = load_items(a.items, a.items_sha)
    root = Path(a.out_root) / "runs"
    chat, tx, inputs = {}, {}, {}
    for fmt, store in (("chat", chat), ("tx", tx)):
        for d in sorted((root / fmt).glob("*")) if (root / fmt).exists() else []:
            p = d / "scores.jsonl"
            if p.exists():
                store[d.name] = _read_jsonl(p)
                inputs[f"{fmt}/{d.name}/scores.jsonl"] = _sha(p)
    res = analyse(items, chat, tx)
    res.update({"workstream": "X1", "synthetic": is_mock(), "design": "notes/research/x1_design.md", **provenance(),
                "inputs": {"items_sha256": a.items_sha, **inputs}})
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({"n_pairs": res["n_pairs"], "summary": res["summary_across_models"]}, default=float)[:2000])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.x1")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--transitions", nargs="+", required=True)
    b.add_argument("--out-dir", required=True)
    b.add_argument("--max-items", type=int, default=0)
    b.add_argument("--allow-any-input", action="store_true", help="tests only: skip the RQ2 sha check")
    for name in ("score-chat", "score-tx"):
        s = sub.add_parser(name)
        s.add_argument("--model" if name == "score-chat" else "--ckpt", required=True)
        s.add_argument("--items", required=True)
        s.add_argument("--items-sha", required=True)
        s.add_argument("--out-root", required=True)
        s.add_argument("--limit", type=int, default=0, help="smoke: this many pairs (written under smoke/)")
        if name == "score-tx":
            s.add_argument("--check-only", action="store_true")
    an = sub.add_parser("analyse")
    an.add_argument("--items", required=True)
    an.add_argument("--items-sha", required=True)
    an.add_argument("--out-root", required=True)
    an.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"build": cmd_build, "score-chat": cmd_score_chat, "score-tx": cmd_score_tx, "analyse": cmd_analyse}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
