"""The natural decision states of the matched-state evaluation, built once on the laptop from the archive (CPU).

Two archived populations of states that no world model shaped (each agent's own no-verifier trajectories):

* ``withlist`` (primary): the frozen RQ3 Qwen3-8B ReAct agent *with* the admissible-action list, all 2,973 states of
  its 134 ``valid_unseen`` episodes (Stage 1b). Candidates: the greedy proposal, then the distinct actions of 20
  seeded samples (temperature 0.7, top-p 0.8, top-k 20) ranked by count, at most 8 (Option C's accepted-only list,
  exactly as archived). Labels by replay (Stage 1b): ``works`` (the real reply is not "Nothing happens."), ``progress``,
  ``sfg`` (Stage 1b's ``regime``: fails, acts on the task's object, settled by the history, not at a shared spot) and
  ``sfg_strict`` (also: the history never acted on the goal object).
* ``nolist`` (secondary): the frozen agent-harm no-list agent, every state of its 134 ``valid_unseen`` and 140
  ``valid_seen`` episodes (Stage 3). Candidates: the greedy proposal, then the distinct actions of its three logged
  samples by count, at most 4 (its own archived sampling). Labels from the logged admissible list and the RQ2 rule.

Every state is kept: no game, state or candidate is dropped for any reason that depends on a score, a decision or an
outcome. Candidates the archive cannot label are kept with ``works: null`` and reported.

**Stress candidates** (``stress``, labelled everywhere, never part of the representative analysis): the agent-harm
planner's take shortcuts at the same state (``wf/agent_harm/planner.py``, ``state_view``), i.e. planner-offered
actions, not the agent's proposals. They let the stress-test arm place a settled-failing goal-object take in front of
the rule at a controlled rate.
"""
from __future__ import annotations

import glob
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

from wf.research.natcons import archive as A

STATES_FILE = Path("data/natcons/natural_states_v1.jsonl.gz")
WITHLIST, NOLIST = "withlist", "nolist"
POPULATIONS = (WITHLIST, NOLIST)


def _steps_from_history(history_text: str) -> tuple[str, list[tuple[str, str]]]:
    """(first observation without the task line, [(action, observation), ...]) from a "> action" history."""
    lines = history_text.split("\n")
    first = []
    i = 0
    while i < len(lines) and not lines[i].startswith("> "):
        if not lines[i].startswith("Your task is to:"):
            first.append(lines[i])
        i += 1
    steps = []
    while i < len(lines):
        act = lines[i][2:]
        obs = []
        i += 1
        while i < len(lines) and not lines[i].startswith("> "):
            obs.append(lines[i])
            i += 1
        steps.append((act, "\n".join(obs)))
    return "\n".join(first), steps


def _stress(first_obs: str, task_line: str, steps: list[tuple[str, str]], hist: str, adm: set[str] | None,
            natural: set[str]) -> list[dict]:
    from wf.agent_harm import planner as P

    view = P.state_view(first_obs, task_line, steps)
    task = P.parse_task(task_line)
    out = []
    for a in view["shortcuts"]:
        if a in natural:
            continue  # already one of the agent's own candidates
        works = (a in adm) if adm is not None else None
        goal = P.goal_object_action(a, task)
        det = P.determined_failure(hist, a)
        sfg = bool(works is False and goal and det)
        out.append({"action": a, "works": works, "goal": goal, "sfg": sfg,
                    "sfg_strict": sfg and A._never_acted(hist, task.obj), "natural": False})
    return out


def withlist_states(root: Path) -> Iterator[dict]:
    from wf.agent_harm import planner as P
    from wf.decisionsim_agent import normalize_action

    root = Path(root)
    labels = {}
    for f in sorted(glob.glob(str(root / A.S1B_LABEL / "shard_*/labels.jsonl"))):
        for r in A.read_jsonl(Path(f)):
            labels[(r["game_id"], int(r["state_idx"]))] = r
    for f in sorted(glob.glob(str(root / A.S1B_SAMPLE / "shard_*/states.jsonl"))):
        for s in A.read_jsonl(Path(f)):
            g, t = s["game_id"], int(s["state_idx"])
            lab = labels.get((g, t))
            if lab is None:
                continue
            by = {c["action"]: c for c in lab["candidates"]}
            by_norm = {normalize_action(a): c for a, c in by.items()}
            cands = []
            for c in lab["lists"]["primary"]:
                L = by.get(c["action"]) or by_norm.get(normalize_action(c["action"]))
                if L is None:
                    cands.append({"action": c["action"], "rank": c["rank"], "count": c["count"], "works": None,
                                  "goal": None, "sfg": False, "sfg_strict": False, "progress": None, "natural": True})
                    continue
                sfg = bool(L.get("failed") and L.get("targets_goal_object") and L.get("context_determined")
                           and not L.get("shared_location"))
                cands.append({"action": c["action"], "rank": c["rank"], "count": c["count"], "works": not L["failed"],
                              "goal": bool(L.get("targets_goal_object")), "sfg": sfg,
                              "sfg_strict": sfg and bool(lab.get("history_goal_agnostic")),
                              "progress": bool(L.get("progress")), "reason": L.get("determination_reason"),
                              "natural": True})
            first, steps = _steps_from_history(s["history_text"])
            stress = _stress(first, s["task_line"], steps, s["history_text"], set(s["admissible"]),
                             {c["action"] for c in cands})
            yield {"sid": f"{WITHLIST}|{g}|{t}", "pop": WITHLIST, "game_id": g, "split": s["split"], "t": t,
                   "task_line": s["task_line"], "history_text": s["history_text"], "swap": lab.get("swap"),
                   "n_samples": lab["list_meta"]["primary"]["n_samples"], "cands": cands, "stress": stress}


def nolist_states(root: Path, k: int = 3, cap: int = 4) -> Iterator[dict]:
    from wf.agent_harm import planner as P

    base = Path(root) / A.AH_RUNS
    for split in ("valid_unseen", "valid_seen"):
        for f in sorted(glob.glob(str(base / f"none_{split}" / "episodes_shard*.jsonl"))):
            for e in A.read_jsonl(Path(f)):
                if e["arm"] != "none":
                    continue
                task = P.parse_task(e["task_line"])
                for t, rec in enumerate(e["trace"]):
                    steps = [tuple(x) for x in e["steps"][:t]]
                    hist = P.make_episode(e["first_obs"], e["task_line"], steps).history_text
                    adm = set(rec["admissible"])
                    prop = rec["proposal"]
                    samples = (rec.get("samples") or [])[:k]
                    cnt = Counter(a for a in samples if a != prop)
                    order = [prop] + sorted(cnt, key=lambda a: (-cnt[a], samples.index(a)))
                    cands = []
                    for r, a in enumerate(order[:cap]):
                        works = a in adm
                        goal = P.goal_object_action(a, task)
                        sfg = bool((not works) and goal and P.determined_failure(hist, a))
                        cands.append({"action": a, "rank": r + 1, "count": samples.count(a) if r else samples.count(a),
                                      "works": works, "goal": goal, "sfg": sfg,
                                      "sfg_strict": sfg and A._never_acted(hist, task.obj), "progress": None,
                                      "natural": True})
                    stress = _stress(e["first_obs"].split("\nYour task is to:")[0], e["task_line"], steps, hist, adm,
                                     {c["action"] for c in cands})
                    yield {"sid": f"{NOLIST}|{e['game_id']}|{t}", "pop": NOLIST, "game_id": e["game_id"],
                           "split": split, "t": t, "task_line": e["task_line"], "history_text": hist,
                           "swap": e.get("swap"), "n_samples": len(samples), "cands": cands, "stress": stress}


def build(root: Path = A.ARCHIVE_DEFAULT, out: Path = STATES_FILE) -> dict[str, Any]:
    rows = list(withlist_states(root)) + list(nolist_states(root))
    out.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    with gzip.GzipFile(out, "wb", mtime=0) as f:  # mtime 0: the file's bytes depend only on its content
        f.write(data)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    Path(str(out) + ".sha256").write_text(f"{digest}  {out.name}\n")
    return {"file": str(out), "sha256": digest, "states": len(rows), "summary": summary(rows)}


def load(path: Path = STATES_FILE, pops: tuple[str, ...] = POPULATIONS) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [r for r in (json.loads(x) for x in f) if r["pop"] in pops]


def summary(rows: list[dict]) -> dict[str, Any]:
    out = {}
    for pop in POPULATIONS:
        rs = [r for r in rows if r["pop"] == pop]
        cs = [c for r in rs for c in r["cands"]]
        out[pop] = {"states": len(rs), "games": len({(r["split"], r["game_id"]) for r in rs}),
                    "splits": dict(Counter(r["split"] for r in rs)),
                    "candidates": len(cs), "unlabelled": sum(c["works"] is None for c in cs),
                    "multi_candidate_states": sum(len(r["cands"]) > 1 for r in rs),
                    "sfg": sum(c["sfg"] for c in cs), "sfg_strict": sum(c["sfg_strict"] for c in cs),
                    "working_goal": sum(bool(c["works"]) and bool(c["goal"]) for c in cs),
                    "stress_candidates": sum(len(r["stress"]) for r in rs),
                    "stress_sfg": sum(c["sfg"] for r in rs for c in r["stress"]),
                    "states_with_stress_sfg": sum(any(c["sfg"] for c in r["stress"]) for r in rs)}
    return out


if __name__ == "__main__":  # pragma: no cover
    import sys

    print(json.dumps(build(Path(sys.argv[1]) if len(sys.argv) > 1 else A.ARCHIVE_DEFAULT), indent=1))
