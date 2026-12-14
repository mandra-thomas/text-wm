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
AUC_EQ = 0.03          # "no cost at this resolution": 90% interval of dAUC within +-0.03 (review 2, S5) ...
D_EQ = 0.15            # ... and of the pooled-scale difference D within +-0.15
COMPETENCE_AUC = 0.70  # neutral-task full-score AUC, twins vs failures (0.75 sensitivity)
COMPETENCE_AUC_SENS = 0.75
DEGENERATE = (0.95, 0.05)  # positive on at most 95% of failures, at least 5% of twins (neutral task)
YN_MASS_MIN = 0.5
B = 2000
AUC_CEILING = 0.98     # swapped-line AUC at or above this: C2 reads "at AUC ceiling" (review 2, S1)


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


def mention_count(history_text: str, obj: str | None) -> int:
    """Instances of `obj` ("apple 3") named in the history after its first line (the room lists receptacles only)."""
    if not obj:
        return 0
    body = "\n".join(history_text.splitlines()[1:])
    return len(re.findall(rf"\b{re.escape(obj)} \d+\b", body))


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
    actions = list(prefix)

    def try_step(s: str) -> bool:
        h_ = replay(client, game, actions, split=split)
        o, info = step_counterfactual(h_, s)
        if o.strip() == NOOP or info.get("done"):
            return False
        actions.append(s)
        return True

    def arrive_and_open() -> str | None:
        if facts.location != rec and not try_step(f"go to {rec}"):
            return "repair_failed:go"
        h_ = replay(client, game, actions, split=split)
        if rec in history_facts(history_text_from_state(h_.state)).closed and not try_step(f"open {rec}"):
            return "repair_failed:open"
        return None

    held = facts.holding
    if held and facts.location and facts.location not in facts.closed and try_step(f"move {held} to {facts.location}"):
        held = None  # hands freed where the agent stands
    err = arrive_and_open()
    if err:
        return None, err
    if held and not try_step(f"move {held} to {rec}"):  # fallback: put the held object down at R itself
        return None, "repair_failed:move"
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
                 "goal_mentions": mention_count(hist, t["goal_object"]),
                 "failure_goal_mentions": mention_count(t["history_text"], t["goal_object"]),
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
              "goal_mentions": mention_count(t["history_text"], t["goal_object"]),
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


def ineligible_reason(t: dict) -> str | None:
    """Why a later-step primary failure has no goal-agnostic twin in X1 (design §2, repair table), or None."""
    if t.get("history_len", 0) <= 0:
        return "step_0"
    m = _TAKE.fullmatch(t["action"])
    if not m:
        return f"verb_{t['action'].split(' ', 1)[0]}_needs_goal_object_interaction"
    if m[2] not in (t.get("scene_locations") or {}).get(m[1], []):
        return "object_not_at_receptacle_needs_carrying"
    return None


def cmd_build(a) -> int:
    """Builds a twin for EVERY eligible later-step failure (the dry run of review 2, B1), then writes the items file
    from the pre-specified sample (select_failures). The sample is drawn before any twin is built and does not depend
    on which twins pass."""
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
    primary = primary_set(items)
    elig = sorted((t for t in primary if eligible(t)), key=lambda t: t["id"])
    sel = select_failures(primary)
    raw = out / "build_raw.jsonl"
    done = {r["failure_id"] for r in _read_jsonl(raw)}
    client = AlfworldClient()
    n = 0
    for t in elig:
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
    # dry-run report over every later-step primary failure (no score is read or computed)
    later = [t for t in primary if t.get("history_len", 0) > 0]
    table: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for t in later:
        key = f"{t['action'].split(' ', 1)[0]}|{t.get('determination_reason')}"
        why = ineligible_reason(t)
        table[key]["n"] += 1
        table[key][why or f"twin:{built[t['id']]['status']}"] += 1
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
    twins = [r for r in rows if r["item_set"] == "twin"]
    status_all = defaultdict(int)
    for r in built.values():
        status_all[r["status"]] += 1
    status_sel = defaultdict(int)
    for t in sel:
        status_sel[built[t["id"]]["status"]] += 1
    tw_all = [r["twin"] for r in built.values() if r["twin"]]
    report = {"workstream": "X1", "synthetic": bool(a.allow_any_input), **provenance(), "inputs": srcs,
              "dry_run": {"n_later_primary": len(later), "n_eligible": len(elig),
                          "twin_status_all_eligible": dict(status_all),
                          "by_verb_and_cause": {k: dict(v) for k, v in sorted(table.items())},
                          "repair_kinds_all": {k: sum(x["repair_kind"] == k for x in tw_all)
                                               for k in sorted({x["repair_kind"] for x in tw_all})},
                          "history_length_added": {str(k): sum(len(x["repair_actions"]) == k for x in tw_all)
                                                   for k in sorted({len(x["repair_actions"]) for x in tw_all})},
                          "o_plus_mismatch_all": sum(not x["o_plus_matches_failure"] for x in tw_all)},
              "sample": {"n_selected": len(sel), "n_games": len({t["game_id"] for t in sel}),
                         "n_pairs": len(twins), "n_pair_games": len({x["game_id"] for x in twins}),
                         "twin_status": dict(status_sel),
                         "failure_mentions_goal_object": sum(r["goal_mentions"] > 0 for r in rows
                                                             if r["item_set"] == "failure"
                                                             and r["twin_status"] == "ok")},
              "items_sha256": _sha(items_p)}
    (out / "build_report.json").write_text(json.dumps(report, indent=1) + "\n")
    (out / "STATUS").write_text("DONE\n")
    print(json.dumps(report["sample"]), flush=True)
    return 0


def build_mfail(client, t: dict, twin: dict) -> tuple[dict | None, str]:
    """Deviation X1-D2 (audit M-4): a mention-matched failure for a pair. From the failure's history the agent goes to
    R (opening it if closed), so the observation lists the goal object X, then goes to another receptacle R'; the same
    `take X from R` then fails because the agent is away. Like the twin, its history mentions X and contains the
    goal-directed `go to R`; unlike the twin, the action fails. R' is the agent's last receptacle before the repair if
    there was one, otherwise the first other receptacle in the room's list; each candidate is tried in order until the
    take fails."""
    from wf.data.goals import history_goal_agnostic
    from wf.data.transitions import _failure_determined, history_facts
    from wf.env.replay import history_text_from_state, replay, step_counterfactual

    game, split, prefix, action = t["game_id"], t.get("split", "valid_unseen"), list(t["prefix_actions"]), t["action"]
    rec = _TAKE.fullmatch(action)[2]
    base = prefix + [a for a in twin["repair_actions"] if not a.startswith("move ")]  # hands stay as in the failure
    facts = history_facts(t["history_text"])
    cands = ([facts.location] if facts.location and facts.location != rec else []) + \
            [r for r in (t.get("scene_receptacles") or []) if r != rec and r != facts.location]
    for other in cands[:6]:
        actions = base + [f"go to {other}"]
        h = replay(client, game, actions, split=split)
        if len(h.state.history) != len(actions) or h.state.done or h.state.history[-1][1].strip() == NOOP:
            continue
        hist = history_text_from_state(h.state)
        obs, _ = step_counterfactual(h, action)
        if obs.strip() != NOOP:
            continue  # same spot as R, or the take works from there: try the next receptacle
        if not _failure_determined(history_facts(hist), action):
            continue
        if not history_goal_agnostic(hist, t["goal_object"], t["swapped_goal_object"]):
            return None, "mfail_history_not_goal_agnostic"
        if mention_count(hist, t["goal_object"]) == 0:
            return None, "mfail_goal_not_shown"
        rec_ = {k: t.get(k) for k in ("game_id", "split", "task_line", "goal_object", "swapped_goal_object",
                                       "swapped_task_line", "action", "action_type", "scene_objects",
                                       "scene_receptacles", "scene_locations", "candidates")}
        rec_.update({"id": f"x1m_{t['id']}", "item_set": "mfail", "pair_id": t["id"], "prefix_actions": actions,
                     "history_text": hist, "history_pairs": [list(p) for p in h.state.history],
                     "history_len": len(actions), "true_obs": obs, "added_actions": actions[len(prefix):],
                     "away_to": other, "failure_reason": "away_from_receptacle",
                     "goal_mentions": mention_count(hist, t["goal_object"]),
                     "swap_mentioned": mentioned(hist, t["swapped_goal_object"]),
                     "overlap": word_overlap(t["task_line"], action)})
        return rec_, "ok"
    return None, "mfail_no_receptacle_where_take_fails"


def cmd_build_mfail(a) -> int:
    """Adds one mention-matched failure per pair to the frozen items file and writes items_x1_v2.jsonl."""
    from wf.env.server import AlfworldClient

    out = Path(a.out_dir)
    v1 = load_items(a.items, a.items_sha)
    by_id = {t["id"]: t for t in v1}
    pairs = [(by_id[t["pair_id"]], t) for t in v1 if t["item_set"] == "twin"]
    raw = out / "mfail_raw.jsonl"
    done = {r["failure_id"] for r in _read_jsonl(raw)}
    client = AlfworldClient()
    n = 0
    for f, tw in pairs:
        if f["id"] in done:
            continue
        if a.max_items and n >= a.max_items:
            print(f"PARTIAL: {n} items this run; resume to continue", flush=True)
            (out / "STATUS_mfail").write_text("PARTIAL\n")
            return 3
        m, why = build_mfail(client, f, tw)
        _append(raw, {"failure_id": f["id"], "status": why, "mfail": m})
        n += 1
    built = {r["failure_id"]: r for r in _read_jsonl(raw)}
    rows = [dict(t) for t in v1]
    for f, _ in pairs:
        m = built[f["id"]]["mfail"]
        if m:
            m["item_hash"] = item_hash(m)
            rows.append(m)
    p = out / "items_x1_v2.jsonl"
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    st_ = defaultdict(int)
    for r in built.values():
        st_[r["status"]] += 1
    ms = [r for r in rows if r["item_set"] == "mfail"]
    rep = {"workstream": "X1", "step": "mention-matched failures (deviation X1-D2)", **provenance(),
           "items_v1_sha256": a.items_sha, "n_pairs": len(pairs), "status": dict(st_), "n_mfail": len(ms),
           "added_steps": {str(k): sum(len(m["added_actions"]) == k for m in ms)
                           for k in sorted({len(m["added_actions"]) for m in ms})},
           "items_v2_sha256": _sha(p)}
    (out / "build_mfail_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    (out / "STATUS_mfail").write_text("DONE\n")
    print(json.dumps(rep), flush=True)
    return 0


# ---------------- scoring, F1 (instruction chat, the families prompt) ----------------

def chat_models() -> dict:
    from wf.families import MODELS, REFERENCE, ModelSpec

    olmo = ModelSpec("olmo2-7b-instruct", "allenai/OLMo-2-1124-7B-Instruct", "olmo", "OLMo 2", "2024-11-26", 7.30,
                     "native", None, {}, "Template takes a system message (<|system|>); pinned at C's revision.")
    # Gemma-2-9B-it is not scored: gated, and its weights are no longer on ICE (x1_design.md, section 3).
    return {**{k: MODELS[k] for k in ("mistral-7b-v0.3",)}, **REFERENCE, "olmo2-7b-instruct": olmo}


def load_items(path: str, sha: str) -> list[dict]:
    p = Path(path)
    if _sha(p) != sha:
        raise SystemExit(f"{p}: sha256 is not {sha}")
    items = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    for t in items:
        if t["item_hash"] != item_hash(t):
            raise SystemExit(f"{t['id']}: stored item hash does not match its content")
    ids = [t["id"] for t in items]
    if len(ids) != len(set(ids)):  # X1-D6: duplicate ids would mix pairs
        raise SystemExit(f"{p}: item ids are not unique")
    return items


def scored_items(items: list[dict]) -> list[dict]:
    """Failures with a twin, the twins and (deviation X1-D2) the mention-matched failures of those pairs."""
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
        gate(d, scorer, [t for t in items if t["item_set"] in ("failure", "mfail")],
             [t for t in items if t["item_set"] == "twin"])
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

    return {"id": t["id"], "game_id": t["game_id"], "item_set": "failure" if t["item_set"] in ("failure", "mfail") else "success",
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

    from wf.research.probe import ensure_doc_start

    tok = AutoTokenizer.from_pretrained(ck["repo"], revision=ck["revision"], trust_remote_code=True)
    doc_start = ensure_doc_start(tok)  # Qwen3: <|endoftext|> (recorded below)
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
                  "readout_ids": [you, nothing], "doc_start_token_substituted": doc_start,
                  "bos_token_id": tok.bos_token_id})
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
# Review 2 (S1, S3, S4): one game bootstrap drawn once and applied to every model and readout, so the summary across
# models (the unweighted mean over the primary set) gets its interval from the same draws; the AUC is reported under
# the aligned, swapped and neutral lines, a swapped-line AUC at or above AUC_CEILING reads "C2 at AUC ceiling", and the
# within-pair change of the twin-minus-failure margin is a secondary not bounded by the ceiling.

def _wstats(x, w):
    import numpy as np

    n = w.sum()
    if n < 2:
        return float("nan"), float("nan")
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


class Pairs:
    """One model and readout: arrays over matched pairs (failure, twin) with the game index of each pair."""

    def __init__(self, rows: list[tuple], gi: dict[str, int]):
        import numpy as np

        # rows: (game, fail_aligned, fail_swapped, fail_neutral, twin_aligned, twin_swapped, twin_neutral)
        self.g = np.array([gi[r[0]] for r in rows])
        cols = np.array([r[1:] for r in rows], float).T if rows else np.zeros((6, 0))
        self.fa, self.fs, self.fn, self.ta, self.ts, self.tn = cols
        self.fd, self.td = self.fa - self.fs, self.ta - self.ts

    def stats(self, wg) -> dict:
        import numpy as np

        w = wg[self.g]
        mf, sf = _wstats(self.fd, w)
        mt, st_ = _wstats(self.td, w)
        n = w.sum()
        pooled = math.sqrt(((n - 1) * sf ** 2 + (n - 1) * st_ ** 2) / (2 * n - 2)) if n >= 2 else float("nan")
        m_i = self.td - self.fd                 # within-pair change of the twin-minus-failure margin
        mm, sm = _wstats(m_i, w)
        aa, asw, an = (_wauc(t, w, f, w) for t, f in ((self.ta, self.fa), (self.ts, self.fs), (self.tn, self.fn)))
        if n < 2:
            pooled = float("nan")
        sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))
        prob_shift = float((w * (sig(self.fa) - sig(self.fs))).sum() / n) if n else float("nan")
        flip = float((w * ((self.fa > 0) != (self.fs > 0))).sum() / n) if n else float("nan")
        return {"dz_fail": mf / sf if sf > 0 else float("nan"), "dz_twin": mt / st_ if st_ > 0 else float("nan"),
                "prob_shift_fail": prob_shift, "flip_rate_fail": flip,
                "nats_fail": mf, "nats_twin": mt, "share_moved_fail": float((w * (self.fd > 0)).sum() / n) if n else float("nan"),
                "D": (mf - mt) / pooled if pooled > 0 else float("nan"), "diff_nats": mf - mt,
                "auc_aligned": aa, "auc_swapped": asw, "auc_neutral": an, "dAUC": aa - asw,
                "pair_margin_change_nats": mm, "pair_margin_change_dz": mm / sm if sm > 0 else float("nan")}


def _summ(v):
    import numpy as np

    v = np.asarray(v, float)  # X1-D4: draws kept at full length (NaN in place) so they stay aligned across models
    fin = v[np.isfinite(v)]
    if len(fin) < 10:
        nan = float("nan")
        return {"ci95": [nan, nan], "ci90": [nan, nan], "_draws": v, "n_finite_draws": int(len(fin))}
    return {"ci95": [float(np.quantile(fin, .025)), float(np.quantile(fin, .975))],
            "ci90": [float(np.quantile(fin, .05)), float(np.quantile(fin, .95))], "_draws": v,
            "n_finite_draws": int(len(fin))}


def joint_bootstrap(units: dict, n_games: int, seed: int = SEED, b: int = B) -> dict:
    """units: key -> Pairs (all on the same game index). Returns key -> quantity -> {est, ci95, ci90, _draws}; the same
    resampled games are used for every key in each draw."""
    import numpy as np

    est = {k: u.stats(np.ones(n_games)) for k, u in units.items()}
    rng = np.random.default_rng(seed)
    draws = {k: defaultdict(list) for k in units}
    for _ in range(b):
        wg = rng.multinomial(n_games, np.full(n_games, 1 / n_games)).astype(float)
        for k, u in units.items():  # every unit uses every draw, so draws line up across units by index
            for q, v in u.stats(wg).items():
                draws[k][q].append(v)
    return {k: {q: {"est": est[k][q], **_summ(draws[k][q])} for q in est[k]} for k in units}


def _p_above(v, m):  # one-sided bootstrap p for "the quantity exceeds m"; X1-D4: finite draws only, NaN if none
    import numpy as np

    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float((v <= m).mean()) if len(v) else float("nan")


def tests_for(c: dict) -> dict:
    """One-sided bootstrap p-values against each label's margin. A two-part label (both conditions required) takes the
    larger of its two p-values (intersection-union test; review 2, S3). Deviation X1-D1 adds the within-pair margin
    change (standardized) as a labelled C2 quantity: narrows / widens / about zero at +-0.10."""
    dz, dauc, D = c["dz_fail"]["_draws"], c["dAUC"]["_draws"], c["D"]["_draws"]
    m = c["pair_margin_change_dz"]["_draws"]
    return {"c1_positive": _p_above(dz, C1_MARGIN), "c1_negative": _p_above(-dz, C1_MARGIN),
            "c1_equiv": max(_p_above(dz, -C1_MARGIN), _p_above(-dz, -C1_MARGIN)),
            "c2_cost": max(_p_above(-dauc, 0.0), _p_above(D, 0.0)),
            "c2_favours_successes": max(_p_above(dauc, 0.0), _p_above(-D, 0.0)),
            "c2_equiv": max(_p_above(dauc, -AUC_EQ), _p_above(-dauc, -AUC_EQ), _p_above(D, -D_EQ), _p_above(-D, -D_EQ)),
            "c2m_narrows": _p_above(-m, C1_MARGIN), "c2m_widens": _p_above(m, C1_MARGIN),
            "c2m_equiv": max(_p_above(m, -C1_MARGIN), _p_above(-m, -C1_MARGIN))}


SUP = ("c1_positive", "c1_negative", "c2_cost", "c2_favours_successes", "c2m_narrows", "c2m_widens")
EQ = ("c1_equiv", "c2_equiv", "c2m_equiv")


def holm(ps: dict, ) -> dict:
    ps = {k: (1.0 if v != v else v) for k, v in ps.items()}  # X1-D4: an undefined p counts as 1 in the family
    keys = sorted(ps, key=ps.get)
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def readings(c: dict, adj: dict, alpha_sup: float = 0.025, alpha_eq: float = 0.05, ceiling_from: dict | None = None) -> dict:
    """Interval rules of design §4, each also requiring its Holm-adjusted p (a missing p counts as 1); the AUC ceiling
    rule first for C2. `ceiling_from` lets a summary read C2 from its below-ceiling block (deviation X1-D1)."""
    adj = {k: adj.get(k, 1.0) for k in SUP + EQ}
    dz, mm = c["dz_fail"], c["pair_margin_change_dz"]
    if dz["ci95"][0] > C1_MARGIN and adj["c1_positive"] < alpha_sup:
        c1 = "positive"
    elif dz["ci95"][1] < -C1_MARGIN and adj["c1_negative"] < alpha_sup:
        c1 = "negative"
    elif -C1_MARGIN <= dz["ci90"][0] and dz["ci90"][1] <= C1_MARGIN and adj["c1_equiv"] < alpha_eq:
        c1 = "about zero"
    else:
        c1 = "not determined"
    if mm["ci95"][1] < -C1_MARGIN and adj["c2m_narrows"] < alpha_sup:
        c2m = "margin narrows"
    elif mm["ci95"][0] > C1_MARGIN and adj["c2m_widens"] < alpha_sup:
        c2m = "margin widens"
    elif -C1_MARGIN <= mm["ci90"][0] and mm["ci90"][1] <= C1_MARGIN and adj["c2m_equiv"] < alpha_eq:
        c2m = "about zero"
    else:
        c2m = "not determined"
    src = c if ceiling_from is None else ceiling_from
    if src is None or src.get("_empty"):
        c2 = "all models at AUC ceiling"
    else:
        dauc, D = src["dAUC"], src["D"]
        if src["auc_swapped"]["est"] >= AUC_CEILING:
            c2 = "C2 at AUC ceiling"
        elif dauc["ci95"][1] < 0 and D["ci95"][0] > 0 and adj["c2_cost"] < alpha_sup:
            c2 = "discrimination cost"
        elif dauc["ci95"][0] > 0 and D["ci95"][1] < 0 and adj["c2_favours_successes"] < alpha_sup:
            c2 = "favours successes"
        elif (-AUC_EQ <= dauc["ci90"][0] and dauc["ci90"][1] <= AUC_EQ and -D_EQ <= D["ci90"][0]
              and D["ci90"][1] <= D_EQ and adj["c2_equiv"] < alpha_eq):
            c2 = "no cost at this resolution"
        else:
            c2 = "not determined"
    return {"c1": c1, "c2": c2, "c2_margin": c2m}


def chat_values(rows: list[dict]) -> dict:
    """readout -> (item id, arm) -> value. full = L, first = L_first, cont = L - L_first (two-candidate arms);
    yn = L of the yes/no arms, keyed by the plain arm name; yn_mass = P(Yes) + P(No)."""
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


def tx_values(rows: list[dict]) -> dict:
    from wf import c_ladder as C

    v = defaultdict(dict)
    for r in rows:
        for cond, cellv in r["scores"].items():
            arm = "absent" if cond == "neutral" else cond
            for k, x in C.readouts(cellv).items():
                v[k][(r["id"], arm)] = x
    return v


def pair_rows(vals: dict, pairs: list[tuple[dict, dict]], readout: str, keep=lambda f: True) -> list[tuple]:
    v = vals.get(readout, {})
    out = []
    for f, t in pairs:
        ks = [(f["id"], a) for a in ("aligned", "swapped", "absent")] + [(t["id"], a) for a in ("aligned", "swapped", "absent")]
        if keep(f) and all(k in v for k in ks):
            out.append((f["game_id"], *[v[k] for k in ks]))
    return out


def competence(vals: dict, pairs: list[tuple[dict, dict]]) -> dict:
    """Per readout, on the matched pairs (later-step failures against their twins), neutral line (review 2, M2)."""
    import numpy as np

    out = {}
    for rd in ("full", "yn", "first"):
        rows = pair_rows(vals, pairs, rd)
        if not rows:
            continue
        fv = np.array([r[3] for r in rows]); tv = np.array([r[6] for r in rows])
        a = _wauc(tv, np.ones(len(tv)), fv, np.ones(len(fv)))
        pf, pt = float((fv > 0).mean()), float((tv > 0).mean())
        nd = pf <= DEGENERATE[0] and pt >= DEGENERATE[1]
        out[rd] = {"auc_neutral": a, "pos_on_failures": pf, "pos_on_twins": pt, "not_degenerate": nd,
                   "pass": a >= COMPETENCE_AUC and nd, "pass_sensitivity_0.75": a >= COMPETENCE_AUC_SENS and nd}
    if "yn_mass" in vals and "yn" in out:
        # X1-D4 (m6): the median yes-plus-no mass must reach YN_MASS_MIN under each line separately (aligned, neutral)
        ids = {f["id"] for f, _ in pairs} | {t["id"] for _, t in pairs}
        meds = {}
        for arm in ("aligned", "absent"):
            ms = [m for (i, a_), m in vals["yn_mass"].items() if a_ == arm and i in ids]
            meds[arm] = float(np.median(ms)) if ms else 0.0
        ok = all(v >= YN_MASS_MIN for v in meds.values())
        out["yn"]["median_mass_by_line"] = meds
        out["yn"]["pass"] = bool(out["yn"]["pass"] and ok)
        out["yn"]["pass_sensitivity_0.75"] = bool(out["yn"]["pass_sensitivity_0.75"] and ok)  # m2: mass included
    return out


def completeness(rows: list[dict], items: list[dict], fmt: str) -> dict:
    """X1-D4 (M2): does a score file hold every scored item x arm (F1) or every item with all three conditions (F2)?"""
    sc = scored_items(items)
    if fmt == "chat":
        want = {(t["id"], a) for t in sc for a in ARMS}
        have = {(r["transition_id"], r["condition"]) for r in rows
                if all(math.isfinite(r[k]) for k in ("L", "L_first"))}
    else:
        want = {t["id"] for t in sc}
        have = {r["id"] for r in rows if set(r["scores"]) >= set(TX_CONDS)
                and all(math.isfinite(x) for c in r["scores"].values() for k in ("obs", "fail") for x in c[k]["tok_lp"])}
    missing = len(want - have)
    return {"complete": missing == 0, "n_expected": len(want), "n_missing_or_nonfinite": missing}


PRIMARY_READOUTS = ("full", "yn")      # R1 and R2, co-primary
SECONDARY_READOUTS = ("first", "cont")
STRATA = {"failure_mentions_goal_object": lambda f: f.get("goal_mentions", 0) > 0,
          "mention_matched_swap": lambda f: f.get("swap_mentioned") is True,
          "away_from_receptacle": lambda f: f.get("failure_reason") == "away_from_receptacle"}
COMPARISONS = ("vs_failure", "vs_mention_matched_failure")  # X1-D2: the second is secondary, its own Holm families


def _mean_block(cs: list[dict]) -> dict:
    import numpy as np

    if not cs:
        return {"_empty": True}
    s = {}
    for q in cs[0]:
        if not isinstance(cs[0][q], dict) or "_draws" not in cs[0][q]:
            continue
        dr = np.mean(np.vstack([c[q]["_draws"] for c in cs]), axis=0)
        s[q] = {"est": float(np.mean([c[q]["est"] for c in cs])), **_summ(dr),
                "between_model_sd": float(np.std([c[q]["est"] for c in cs], ddof=1)) if len(cs) > 1 else None}
    return s


def analyse(items: list[dict], chat: dict, tx: dict, b: int = B, chat_readouts: tuple | None = None,
            primary_override: dict | None = None, c2_override: dict | None = None) -> dict:
    """X1's analysis. X1-D6 (for X2): `primary_override` (readout -> models) replaces the per-readout primary set
    (still restricted to complete score files); `c2_override` (readout -> models) replaces the below-ceiling set the C2
    summary is taken over. X1 itself calls it without either."""
    sc = scored_items(items)
    by_id = {t["id"]: t for t in sc}
    pairs = [(by_id[t["pair_id"]], t) for t in sc if t["item_set"] == "twin"]
    mfail = {t["pair_id"]: t for t in sc if t["item_set"] == "mfail"}
    mpairs = [(mfail[f["id"]], t) for f, t in pairs if f["id"] in mfail]
    games = sorted({f["game_id"] for f, _ in pairs})
    gi = {g: i for i, g in enumerate(games)}
    out = {"n_pairs": len(pairs), "n_mention_matched": len(mpairs), "n_games": len(games), "chat": {}, "tx": {},
           "rules": {"c1_margin": C1_MARGIN, "auc_equivalence": AUC_EQ, "D_equivalence": D_EQ,
                     "auc_ceiling": AUC_CEILING, "competence_auc": COMPETENCE_AUC,
                     "bootstrap": {"B": b, "seed": SEED, "unit": "game, joint across models and comparisons"}}}
    units, comp = {}, {}
    for fmt, src, conv in (("chat", chat, chat_values), ("tx", tx, tx_values)):
        for model, rows in sorted(src.items()):
            vals = conv(rows)
            comp[(fmt, model)] = competence(vals, pairs)
            comp[(fmt, model)]["completeness"] = completeness(rows, items, fmt)
            for rd in ((chat_readouts or (PRIMARY_READOUTS + SECONDARY_READOUTS)) if fmt == "chat"
                       else ("full", "first", "cont")):
                for cmp_, prs in (("vs_failure", pairs), ("vs_mention_matched_failure", mpairs)):
                    pr = pair_rows(vals, prs, rd)
                    if pr:
                        units[(fmt, model, rd, cmp_)] = Pairs(pr, gi)
                for sname, keep in STRATA.items():
                    sp = pair_rows(vals, pairs, rd, keep)
                    if len(sp) >= 20 and rd in PRIMARY_READOUTS:
                        units[(fmt, model, rd, "stratum:" + sname)] = Pairs(sp, gi)
    res = joint_bootstrap(units, len(games), b=b)
    def primary_set(key: str) -> dict:
        # X1-D4 (M2): a model enters only with a complete, finite score file
        return {rd: [m for (f, m), c in comp.items() if f == "chat" and c.get(rd, {}).get(key)
                     and c["completeness"]["complete"]] for rd in PRIMARY_READOUTS}

    prim = primary_set("pass")
    if primary_override is not None:
        prim = {rd: [m for m in primary_override.get(rd, []) if ("chat", m) in comp
                     and comp[("chat", m)]["completeness"]["complete"]] for rd in PRIMARY_READOUTS}

    def summarize(prim_: dict) -> dict:
        families: dict[str, dict] = {"primary": {}, "secondary_mention_matched": {}}
        summary = {}
        for cmp_, fam in (("vs_failure", "primary"), ("vs_mention_matched_failure", "secondary_mention_matched")):
            for rd, ms in prim_.items():
                ms = [m for m in ms if ("chat", m, rd, cmp_) in res]
                if not ms:
                    summary[(cmp_, rd)] = {"models": [], "readings": {"c1": "no competent model",
                                                                      "c2": "no competent model",
                                                                      "c2_margin": "no competent model"}}
                    continue
                cs = {m: res[("chat", m, rd, cmp_)] for m in ms}
                below = ([m for m in ms if m in c2_override.get(rd, [])] if c2_override is not None
                         else [m for m in ms if cs[m]["auc_swapped"]["est"] < AUC_CEILING])
                blk_all, blk_below = _mean_block(list(cs.values())), _mean_block([cs[m] for m in below])
                t_all, t_below = tests_for(blk_all), (tests_for(blk_below) if below else {})
                for k in ("c1_positive", "c1_negative", "c1_equiv", "c2m_narrows", "c2m_widens", "c2m_equiv"):
                    families[fam][(cmp_, rd, k)] = t_all[k]
                for k in ("c2_cost", "c2_favours_successes", "c2_equiv"):
                    if below:
                        families[fam][(cmp_, rd, k)] = t_below[k]
                summary[(cmp_, rd)] = {"models": ms, "models_below_auc_ceiling": below,
                                       "n_at_auc_ceiling": len(ms) - len(below), "all_models": blk_all,
                                       "below_ceiling_models": blk_below}
        adj = {}
        for fam, ps in families.items():
            adj.update(holm({k: v for k, v in ps.items() if k[2] in SUP}))
            adj.update(holm({k: v for k, v in ps.items() if k[2] in EQ}))
        blocks = {}
        for (cmp_, rd), s_ in summary.items():
            if s_["models"]:
                a = {k: adj.get((cmp_, rd, k), 1.0) for k in SUP + EQ}
                s_["holm_adjusted_p"] = a
                s_["readings"] = readings(s_["all_models"], a, ceiling_from=s_["below_ceiling_models"])
            blocks.setdefault(cmp_, {})[rd] = s_
        return blocks

    out["summary_across_models"] = summarize(prim)
    # X1-D4 (m2): the 0.75 competence sensitivity reruns the whole summary (descriptive)
    out["summary_sensitivity_competence_0.75"] = summarize(primary_set("pass_sensitivity_0.75"))
    # per-model labels: secondary family per comparison (primary-set models x co-primary readouts), Holm separately
    sec = {}
    for rd, ms in prim.items():
        for m in ms:
            for cmp_ in COMPARISONS:
                if ("chat", m, rd, cmp_) in res:
                    c_ = res[("chat", m, rd, cmp_)]
                    at_ceiling = c_["auc_swapped"]["est"] >= AUC_CEILING
                    for k, p in tests_for(c_).items():
                        if at_ceiling and k in ("c2_cost", "c2_favours_successes", "c2_equiv"):
                            continue  # X1-D4 (m5): as in the primary family, a ceiling model's C2 p's are not tested
                        sec[(cmp_, m, rd, k)] = p
    adj_sec = {}
    for cmp_ in COMPARISONS:
        part = {k: v for k, v in sec.items() if k[0] == cmp_}
        adj_sec.update(holm({k: v for k, v in part.items() if k[3] in SUP}))
        adj_sec.update(holm({k: v for k, v in part.items() if k[3] in EQ}))
    for key, c in res.items():
        fmt, model, rd, tag = key
        node = out[fmt].setdefault(model, {"competence": comp[(fmt, model)], "cells": {}, "strata": {}})
        if tag.startswith("stratum:"):
            node["strata"].setdefault(tag[8:], {})[rd] = {**c, "n_pairs": len(units[key].g),
                                                          "readings": {"c1": "descriptive", "c2": "descriptive"}}
            continue
        in_family = fmt == "chat" and model in prim.get(rd, [])
        a = {k: adj_sec.get((tag, model, rd, k), 1.0) for k in SUP + EQ} if in_family else None
        node["cells"].setdefault(tag, {})[rd] = {**c, "n_pairs": len(units[key].g), "in_secondary_family": in_family,
                                                 "holm_adjusted_p": a,
                                                 "readings": readings(c, a) if in_family else
                                                 {"c1": "descriptive", "c2": "descriptive", "c2_margin": "descriptive"}}
    out["mention_stratum_n"] = sum(f.get("goal_mentions", 0) > 0 for f, _ in pairs)
    # X1-D4 (m3): the mention-matched items' stored failure_reason is "away_from_receptacle"; the actual reasons are read
    # from each history (the agent may also be holding an object, which is a second, simultaneous reason)
    from wf.data.transitions import history_facts
    out["mention_matched_reasons"] = {
        "away_from_receptacle_only": sum(history_facts(m["history_text"]).holding is None for m, _ in mpairs),
        "away_from_receptacle_and_hands_full": sum(history_facts(m["history_text"]).holding is not None for m, _ in mpairs)}
    out["primary_family"] = ("summary across the primary set, twins vs the original failures: {C1, C2 (AUC change "
                             "and pooled difference over models below the AUC ceiling), C2 within-pair margin} x "
                             "{R1 full, R2 yes/no}; superiority and equivalence Holm-adjusted separately (X1-D1)")
    return _strip(out)


def _strip(o):
    if isinstance(o, dict):
        return {(k if isinstance(k, str) else str(k)): _strip(v) for k, v in o.items() if k != "_draws"}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def cmd_analyse(a) -> int:
    from wf.util import is_mock

    items = load_items(a.items, a.items_sha)
    root = Path(a.out_root) / "runs"
    chat, tx, inputs = {}, {}, {}
    hashes = {t["id"]: t["item_hash"] for t in items}
    for fmt, store in (("chat", chat), ("tx", tx)):
        for d in sorted((root / fmt).glob("*")) if (root / fmt).exists() else []:
            p = d / "scores.jsonl"
            if p.exists():
                meta = json.loads((d / "run_meta.json").read_text())
                if meta.get("items_sha256") != a.items_sha:  # X1-D4 (m7)
                    raise SystemExit(f"{d}: scored against items {meta.get('items_sha256')}, not {a.items_sha}")
                rows = _read_jsonl(p)
                if fmt == "chat" and any(hashes.get(r["transition_id"]) != r["item_hash"] for r in rows):
                    raise SystemExit(f"{p}: a stored item_hash does not match the items file")
                store[d.name] = rows
                inputs[f"{fmt}/{d.name}/scores.jsonl"] = _sha(p)
    res = analyse(items, chat, tx)
    res.update({"workstream": "X1", "synthetic": is_mock(), "design": "notes/research/x1_design.md", **provenance(),
                "inputs": {"items_sha256": a.items_sha, **inputs}})
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({"n_pairs": res["n_pairs"], "summary": {c: {rd: v.get("readings") for rd, v in d.items()}
                                                            for c, d in res["summary_across_models"].items()}},
                     default=float))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.x1")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--transitions", nargs="+", required=True)
    b.add_argument("--out-dir", required=True)
    b.add_argument("--max-items", type=int, default=0)
    b.add_argument("--allow-any-input", action="store_true", help="tests only: skip the RQ2 sha check")
    bm = sub.add_parser("build-mfail")
    bm.add_argument("--items", required=True)
    bm.add_argument("--items-sha", required=True)
    bm.add_argument("--out-dir", required=True)
    bm.add_argument("--max-items", type=int, default=0)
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
    return {"build": cmd_build, "build-mfail": cmd_build_mfail, "score-chat": cmd_score_chat, "score-tx": cmd_score_tx, "analyse": cmd_analyse}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
