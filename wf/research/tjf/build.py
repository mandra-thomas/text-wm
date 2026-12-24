"""Build a trajectory file.
Stage A: python -m wf.research.tjf.build --arch <archive root> --out <dir>.
Offline the goal comes from the task line (goal.source "taskline"), other_object and i10_ok stay null; the ICE step
(game files) passes --goals <json: game_id -> {traj_data GoalSpec dict}> and --room-objects <json: game_id -> [types]>.
Stage B: ... --pop B --episodes <episodes.jsonl ...> --rule <agent.py rule output> --goals ... --room-objects ... --out
<dir>. Keeps the variant and agents the blind rule admitted, confirms each agent on development games (note 4.5,
`agent.ag_confirm`), leaves out an agent that fails, and writes agents_B.json (field `admitted`) beside the file."""
import argparse
import gzip
import hashlib
import json
import os
from collections import Counter
from . import params as P
from .agent import ag_confirm
from .audit_prompt import AUDIT_PROMPT_SHA
from .cut import apply_cuts
from .goal import GoalSpec, check_i10
from .recon import FROZEN_SHA, frozen_sha
from .render import other_object
from .sources import load_stage_a, load_stage_b
from .splits import is_dev


def _finish(rows, room_objects, order):
    pools = apply_cuts(rows, order=order)
    for r in rows:
        if r["goal"]["source"] == "pddl":
            r["i10_ok"] = check_i10(GoalSpec(**r["goal"]), r["task_line"])
        if room_objects is not None:
            r["other_object"] = other_object(r, room_objects[r["game_id"]])
            r["a4_status"] = "ok" if r["other_object"] else P.A4_NO_CANDIDATE      # Q18
    return rows, pools


def build_a(arch, goals=None, room_objects=None):
    gs = {k: GoalSpec(**v) for k, v in (goals or {}).items()}
    return _finish(load_stage_a(arch, gs or None), room_objects, "rows")


def build_b(episodes, rule, goals, room_objects):
    """(rows, pools, agents record). `rule`: agent.blind_rule output (admitted, variant)."""
    if not rule.get("variant") or rule.get("stage_b") != "proceeds":
        raise SystemExit(f"the blind rule does not admit Stage B: {rule.get('stage_b')}")
    gs = {k: GoalSpec(**v) for k, v in goals.items()}
    counts = {}
    for p in episodes:
        for line in open(p):
            e = json.loads(line)
            if e["agent"] in rule["admitted"] and e["variant"] == rule["variant"] and is_dev(e["game_id"]):
                k, n = counts.get(e["agent"], (0, 0))
                counts[e["agent"]] = (k + bool(e["success"]), n + 1)
    conf = ag_confirm(rule["admitted"], counts)
    rows = load_stage_b(episodes, gs, conf["admitted"], rule["variant"])
    rows, pools = _finish(rows, room_objects, "hash")
    return rows, pools, {**conf, "variant": rule["variant"]}


def manifest(rows, pools):
    F = [r for r in rows if r["settled_failure"]]
    S = [r for r in rows if r["success"]]
    T = [r for r in rows if r["text_settled_success"]]
    ev = lambda xs: [r for r in xs if not r["dev"]]
    return dict(
        n_unique=len(rows), n_fail=sum(not r["success"] for r in rows), n_succ=len(S), n_settled_fail=len(F),
        n_text_settled_succ=sum(r["text_settled_success"] for r in rows),
        games=len({r["game_id"] for r in rows}), dev_games=len({r["game_id"] for r in rows if r["dev"]}),
        games_with_succ=len({r["game_id"] for r in S}),
        eval_text_settled_succ=len(ev(T)), eval_games_with_text_settled_succ=len({r["game_id"] for r in ev(T)}),
        eval_succ_all=len(ev(S)),
        eval_settled_fail=len(ev(F)), eval_games_with_fail=len({r["game_id"] for r in ev(F)}),
        length_source={k: v["source"] for k, v in pools.items()},
        verifier_free=sum(r["verifier_free"] for r in rows),
        rq3_corrupted_only=dict(fail=sum(all(s.startswith("RQ3|corrupted") for s in r["sources"]) and not r["success"] for r in rows),
                                succ=sum(all(s.startswith("RQ3|corrupted") for s in r["sources"]) and r["success"] for r in rows)),
        loop_failures=sum(r["strata"]["loop"] for r in F),
        strata_full={k: sum(r["strata"][k] for r in F) for k in F[0]["strata"]},
        strata_cut={k: sum(r["strata_cut"][k] for r in F) for k in F[0]["strata_cut"]},
        goal_source=dict(Counter(r["goal"]["source"] for r in rows)),
        i10_failed=sum(r["i10_ok"] is False for r in rows), other_object_missing=sum(r["other_object"] is None for r in rows),
        a4_no_candidate=sum(r["a4_status"] == P.A4_NO_CANDIDATE for r in rows),
        frozen_parser_sha=frozen_sha(), frozen_parser_ok=frozen_sha() == FROZEN_SHA, audit_prompt_sha=AUDIT_PROMPT_SHA)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", default="A", choices=("A", "B"))
    ap.add_argument("--arch")
    ap.add_argument("--episodes", nargs="+")
    ap.add_argument("--rule")
    ap.add_argument("--out", required=True)
    ap.add_argument("--goals")
    ap.add_argument("--room-objects")
    a = ap.parse_args(argv)
    goals = json.load(open(a.goals)) if a.goals else None
    ro = json.load(open(a.room_objects)) if a.room_objects else None
    os.makedirs(a.out, exist_ok=True)
    extra = []
    if a.pop == "B":
        if not (a.episodes and a.rule and goals and ro is not None):
            ap.error("--pop B needs --episodes, --rule, --goals and --room-objects")
        rows, pools, rec = build_b(a.episodes, json.load(open(a.rule)), goals, ro)
        rec["rule_sha256"] = hashlib.sha256(open(a.rule, "rb").read()).hexdigest()
        extra = [os.path.join(a.out, "agents_B.json")]
        with open(extra[0], "w") as f:
            json.dump(rec, f, indent=1, sort_keys=True)
    else:
        if not a.arch:
            ap.error("--pop A needs --arch")
        rows, pools = build_a(a.arch, goals, ro)
    tp = os.path.join(a.out, f"trajectories_{a.pop}.jsonl.gz")
    mp = os.path.join(a.out, f"manifest_{a.pop}.json")
    with gzip.GzipFile(tp, "wb", mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r, sort_keys=True) + "\n").encode())
    with open(mp, "w") as f:
        json.dump(manifest(rows, pools), f, indent=1, sort_keys=True)
    with open(os.path.join(a.out, "SHA256SUMS"), "w") as f:
        for p in (tp, mp, *extra):
            f.write(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.basename(p)}\n")
    print(json.dumps(manifest(rows, pools), indent=1))


if __name__ == "__main__":
    main()
