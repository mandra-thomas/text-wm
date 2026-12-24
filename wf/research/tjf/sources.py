"""Trajectory sources. Stage A reproduces TJF_checks/alfworld_exposure.load_sources exactly (order, fields, the task-line
borrowing of RQ3 episodes) and deduplicates by trajectory hash, first occurrence wins."""
import glob
import hashlib
import json
import os
from . import params as P
from . import recon
from .goal import from_task_line, GoalSpec

AH_GLOB = "research_2026-12/AH/runs/none_valid_*/episodes_shard*.jsonl"
AH_ALL_GLOB = "research_2026-12/AH/runs/*/episodes_shard*.jsonl"
OPTC_GLOB = "text-wm-fix40/runs/optionc_qwen3-8b_*/shard_*/episodes.jsonl"
RQ3_GLOB = "text-wm-fix11/runs/rq3/shard_*/episodes.jsonl"
TASK_PREFIX = "Your task is to:"


def traj_hash(game_id: str, steps) -> str:
    """Full sha256 hex of json.dumps([game_id, steps]) with json defaults; steps as [[action, observation], ...]."""
    return hashlib.sha256(json.dumps([game_id, [list(s) for s in steps]]).encode()).hexdigest()


def load_records(arch_root):
    """(source, arm, game_id, task_line, success, steps) in the check scripts' order."""
    tasks, recs = {}, []
    for p in sorted(glob.glob(os.path.join(arch_root, AH_GLOB))):
        for line in open(p):
            e = json.loads(line); tasks[e["game_id"]] = e["task_line"]
            st = [(s.get("chosen"), s.get("obs")) for s in e["trace"]]
            recs.append(("AH_none_" + e["split"], e.get("arm"), e["game_id"], e["task_line"], e["success"], st))
    for p in sorted(glob.glob(os.path.join(arch_root, OPTC_GLOB))):
        run = p.split("/runs/")[1].split("/")[0]
        for line in open(p):
            e = json.loads(line); tasks.setdefault(e["game_id"], e["task_line"])
            st = [(s.get("chosen"), s.get("real_obs")) for s in e["trace"]]
            recs.append(("optionC_" + run.replace("optionc_qwen3-8b_", ""), e.get("arm"), e["game_id"], e["task_line"],
                         e["success"], st))
    for p in sorted(glob.glob(os.path.join(arch_root, RQ3_GLOB))):
        for line in open(p):
            e = json.loads(line)
            st = [(s.get("executed"), s.get("real_obs")) for s in e["trace"]]
            arm = e["condition"] + ("/" + e["arm"] if e.get("arm") else "")
            recs.append(("RQ3", arm, e["game_id"], tasks.get(e["game_id"]), e["success"], st))
    return recs


def room_descriptions(arch_root) -> dict:
    """game_id -> first observation without its final task line (note 4.1, I9; Q5). Raises if one game has two."""
    fo = {}
    for p in sorted(glob.glob(os.path.join(arch_root, AH_ALL_GLOB))):
        for line in open(p):
            e = json.loads(line)
            if "first_obs" not in e:
                continue
            head, sep, _ = e["first_obs"].rpartition("\n" + TASK_PREFIX)
            if not sep:
                raise ValueError(f"first_obs without a task line: {e['game_id']}")
            if fo.setdefault(e["game_id"], head) != head:
                raise ValueError(f"first_obs differs within game {e['game_id']}")
    return fo


def make_row(*, game_id, steps, task_line, success, sources, n_records, agent, variant, ended_by, goal: GoalSpec,
             room, dev):
    steps = [[a, o] for a, o in steps]
    g = goal.as_g()
    r = recon.reconstruct(steps, g)
    return dict(traj_hash=traj_hash(game_id, steps), game_id=game_id, split=game_id.split("/")[0], agent=agent,
                variant=variant, sources=sorted(sources), n_records=n_records,
                verifier_free=any(s.startswith(P.VERIFIER_FREE_PREFIXES) for s in sources),
                task_line=task_line.strip(), room=room, steps=steps, success=bool(success), ended_by=ended_by,
                goal=goal.to_dict(), recon=r, settled_failure=(not success) and not r["sat"],
                text_settled_success=bool(success) and bool(r["sat"]), strata=recon.strata(steps, g), strata_cut=None,
                dev=dev, cut_len=None, other_object=None, a4_status=None, i10_ok=None)


def load_stage_a(arch_root, goals: dict | None = None) -> list[dict]:
    """Unique Stage A rows in first-occurrence order. goals: game_id -> GoalSpec from PDDL (ICE); default: task line
    (offline; source "taskline", not the production criterion). Cut lengths are added by cut.apply_cuts."""
    from .splits import is_dev
    recs, rooms = load_records(arch_root), room_descriptions(arch_root)
    uniq = {}
    for src, arm, gid, tl, succ, st in recs:
        h = traj_hash(gid, st)
        u = uniq.setdefault(h, dict(gid=gid, tl=tl, succ=succ, st=st, srcs=set(), n=0))
        u["srcs"].add(f"{src}|{arm}"); u["n"] += 1
    rows = []
    for u in uniq.values():
        goal = (goals or {}).get(u["gid"]) or from_task_line(u["tl"])
        rows.append(make_row(game_id=u["gid"], steps=u["st"], task_line=u["tl"], success=u["succ"], sources=u["srcs"],
                             n_records=u["n"], agent="qwen3-8b", variant=None, ended_by=None, goal=goal,
                             room=rooms[u["gid"]], dev=is_dev(u["gid"])))
    return rows


def load_stage_b(paths, goals: dict, agents=None, variant: str | None = None) -> list[dict]:
    """Stage B episodes as `agent.play_one` writes them: one JSON per line with game_id ("<split>/<index>"), task_line,
    first_observation (its last line is the task line), success, ended_by, variant, agent and steps [[action,
    observation], ...]. Deduplicated per agent. `agents` and `variant` keep only those episodes."""
    from .splits import is_dev
    uniq = {}
    for p in paths:
        for line in open(p):
            e = json.loads(line)
            if (agents is not None and e["agent"] not in agents) or (variant is not None and e["variant"] != variant):
                continue
            st = [(a, o) for a, o in e["steps"]]
            key = (e["agent"], traj_hash(e["game_id"], st))
            u = uniq.setdefault(key, dict(e=e, st=st, n=0)); u["n"] += 1
    rows = []
    for (agent, _), u in uniq.items():
        e = u["e"]
        head, sep, _ = e["first_observation"].rpartition("\n" + TASK_PREFIX)
        if not sep:
            raise ValueError(f"first_observation without a task line: {e['game_id']}")
        rows.append(make_row(game_id=e["game_id"], steps=u["st"], task_line=e["task_line"], success=e["success"],
                             sources=[f"stageB|{agent}|{e['variant']}"], n_records=u["n"], agent=agent,
                             variant=e["variant"], ended_by=e.get("ended_by"), goal=goals[e["game_id"]],
                             room=head, dev=is_dev(e["game_id"])))
    return rows
