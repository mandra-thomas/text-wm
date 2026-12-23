"""Build the Stage A trajectory file: python -m wf.research.tjf.build --arch <archive root> --out <dir>.
Offline the goal comes from the task line (goal.source "taskline"), other_object and i10_ok stay null; the ICE step
(game files) passes --goals <json: game_id -> {traj_data GoalSpec dict}> and --room-objects <json: game_id -> [types]>."""
import argparse
import gzip
import hashlib
import json
import os
from collections import Counter
from . import params as P  # noqa: F401
from .audit_prompt import AUDIT_PROMPT_SHA
from .cut import apply_cuts
from .goal import GoalSpec, check_i10
from .recon import FROZEN_SHA, frozen_sha
from .render import other_object
from .sources import load_stage_a


def build_a(arch, goals=None, room_objects=None):
    gs = {k: GoalSpec(**v) for k, v in (goals or {}).items()}
    rows = load_stage_a(arch, gs or None)
    pools = apply_cuts(rows, order="rows")
    for r in rows:
        if r["goal"]["source"] == "pddl":
            r["i10_ok"] = check_i10(GoalSpec(**r["goal"]), r["task_line"])
        if room_objects is not None:
            r["other_object"] = other_object(r, room_objects[r["game_id"]])
    return rows, pools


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
        frozen_parser_sha=frozen_sha(), frozen_parser_ok=frozen_sha() == FROZEN_SHA, audit_prompt_sha=AUDIT_PROMPT_SHA)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--goals")
    ap.add_argument("--room-objects")
    a = ap.parse_args(argv)
    goals = json.load(open(a.goals)) if a.goals else None
    ro = json.load(open(a.room_objects)) if a.room_objects else None
    rows, pools = build_a(a.arch, goals, ro)
    os.makedirs(a.out, exist_ok=True)
    tp, mp = os.path.join(a.out, "trajectories_A.jsonl.gz"), os.path.join(a.out, "manifest_A.json")
    with gzip.GzipFile(tp, "wb", mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r, sort_keys=True) + "\n").encode())
    json.dump(manifest(rows, pools), open(mp, "w"), indent=1, sort_keys=True)
    with open(os.path.join(a.out, "SHA256SUMS"), "w") as f:
        for p in (tp, mp):
            f.write(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.basename(p)}\n")
    print(json.dumps(manifest(rows, pools), indent=1))


if __name__ == "__main__":
    main()
