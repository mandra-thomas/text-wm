"""Study T: the delayed success twin (TextWorld), a cue-balanced success for the competence estimand
(notes/research/T_stages_design.md, section 4.2).

X2's success twin ends with the observation that shows the goal object X in its receptacle H, and X2's mention-matched
failure is the twin plus one move away. So "does the last observation name X" separates twins from mention-matched
failures perfectly (AUC 1.0 on X2's TextWorld and ALFWorld files), and the history-length difference (one step) also
separates them partly. The delayed twin is the twin plus one `inventory` step: the agent stays where it is, X is named
exactly one step back (as in the mention-matched failure), and the history has the same number of steps as the
mention-matched failure. The take still succeeds.

Every delayed twin is checked here, from the frozen X2 twin, with TextWorld 1.8.0:
  - the twin's prefix replays to exactly the twin's stored history text (seeded compile, X2 N1);
  - after `inventory` the engine's reply to the same action equals the twin's stored success reply;
  - X2's text checker `success_determined` proves the success from the new history;
  - the history acts on neither the goal object nor the swapped object (X2's goal-agnostic rule);
  - the last observation names neither X nor H (the cue is balanced against the mention-matched failure);
  - X2's second checker (the engine's admissible commands) admits the action and agrees with the rendered exits and
    receptacles;
  - goal and swap mention counts are recorded; the swapped object's mention status must equal the twin's.
A twin whose delayed version fails any check is dropped and counted (its pair stays in X2's primary population).

    python -m wf.research.T.delayed --x2-items F --x2-sha S --cache DIR --out OUT.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

DELAY_ACTION = "inventory"


def _names(word: str, text: str) -> bool:
    return re.search(r"\b" + re.escape(word) + r"\b", text) is not None


def build_one(world, twin: dict) -> tuple[dict | None, str]:
    from wf.research.x2 import check2
    from wf.research.x2 import facts as F
    from wf.research.x2.items import _record

    spec = world.spec
    hist0, _, _ = world.replay(list(twin["prefix_actions"]))
    if hist0 != twin["history_text"]:
        return None, "twin_replay_mismatch"
    actions = list(twin["prefix_actions"]) + [DELAY_ACTION]
    hist, pairs, _ = world.replay(actions)
    if not hist.startswith(twin["history_text"]):
        return None, "history_not_extended"
    obs, _, _ = world.counterfactual(actions, twin["action"])
    if obs != twin["true_obs"]:
        return None, "delayed_action_reply_differs"
    if not F.success_determined(hist, twin["action"]):
        return None, "success_not_determined"
    if F.interacted(hist) & {spec.goal, twin["swapped_goal_object"]}:
        return None, "history_not_goal_agnostic"
    last = pairs[-1][1]
    home = twin["action"].split(" from ", 1)[1]
    if _names(spec.goal, last) or _names(home, last):
        return None, "last_observation_names_object_or_receptacle"
    base = {"swapped_goal_object": twin["swapped_goal_object"], "action": twin["action"], "role": twin["role"],
            "population": twin["population"], "failure_reason": twin["failure_reason"],
            "o_plus": twin["candidates"]["o_plus"]}
    keep = {k: twin[k] for k in ("overlap", "receptacle_kind", "repair_kind") if k in twin}
    r = _record(spec, base, id=twin["id"].replace("x2s_", "x2d_", 1), item_set="dtwin", pair_id=twin["pair_id"],
                history_text=hist, history_pairs=pairs, prefix_actions=actions, true_obs=obs,
                delay_action=DELAY_ACTION, twin_id=twin["id"], **keep)
    if r["swap_mentioned"] != twin["swap_mentioned"]:
        return None, "swap_mention_status_differs"
    probe = dict(r, item_set="twin")  # check2 treats a success as "twin": the action must be admissible
    bad = check2.check(world, probe)
    if bad:
        return None, "second_checker_rejects:" + ";".join(bad)
    return r, "ok"


def main(argv=None) -> int:
    import collections
    import hashlib
    import platform

    import textworld

    from wf.research import x1
    from wf.research.x2.world import World, make_world

    ap = argparse.ArgumentParser(prog="wf.research.T.delayed")
    ap.add_argument("--x2-items", required=True); ap.add_argument("--x2-sha", required=True)
    ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit-worlds", type=int, default=0)
    a = ap.parse_args(argv)
    items = x1.load_items(a.x2_items, a.x2_sha)
    twins = sorted((t for t in items if t["item_set"] == "twin"), key=lambda t: (t["world_seed"], t["id"]))
    seeds = sorted({t["world_seed"] for t in twins})
    if a.limit_worlds:
        seeds = seeds[: a.limit_worlds]
    out, status = [], collections.Counter()
    for s in seeds:
        tws = [t for t in twins if t["world_seed"] == s]
        world = World(make_world(s, tws[0]["split"]), Path(a.cache))
        for t in tws:
            r, why = build_one(world, t)
            status[why] += 1
            if r is not None:
                r["item_hash"] = x1.item_hash(r)
                out.append(r)
    ids = [r["id"] for r in out]
    if len(ids) != len(set(ids)):
        raise SystemExit("delayed twin ids are not unique")
    p = Path(a.out)
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in out))
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    rep = {"study": "T", "what": "delayed success twins (TextWorld)", **x1.provenance(), "x2_items_sha256": a.x2_sha,
           "textworld_version": textworld.__version__, "platform": platform.platform(),
           "n_twins": len(twins) if not a.limit_worlds else sum(t["world_seed"] in seeds for t in twins),
           "n_built": len(out), "status": dict(status), "n_worlds": len({r["world_seed"] for r in out}),
           "delay_replies": dict(collections.Counter(r["history_pairs"][-1][1] for r in out)),
           "swap_mentioned": sum(r["swap_mentioned"] for r in out), "sha256": sha}
    Path(str(p) + ".report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
