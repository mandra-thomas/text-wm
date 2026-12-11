"""Study T: the cue-balanced pair (TextWorld) for the competence and discrimination estimands
(notes/research/T_stages_design.md, section 4.2; methodological review B1).

X2's success twin and mention-matched failure are separated by surface cues: the last observation names the goal
object X only in the twin, and the last action is a move only in the failure. A single delayed twin (twin +
inventory) would still be separated perfectly by "last action is inventory" and by recency of X. So both ends of the
pair are delayed until every such cue is equal:

  ddtwin  = the success twin followed by three `inventory` steps  (the take still succeeds)
  dmfail  = the mention-matched failure (twin + one move away) followed by two `inventory` steps (the take still fails)

Both histories are the twin's history plus three steps; both end with two `inventory` steps and the same reply; X was
last named exactly three observations back in both; both have the same number of steps. (Two steps against one, the
first revision, left "the last two actions are identical" as a perfect cue; confirming review, finding 1.) What
differs is whether one of the three added steps was a move out of the receptacle's room: the evidence itself. The
number of `inventory` steps (three against two) also differs, so a third item closes that route:

  dtwin2  = the success twin followed by two `inventory` steps  (the take still succeeds)

Against dmfail it has the SAME number of `inventory` steps, but one step fewer and the object named one observation
more recently. So a reader that uses only the `inventory` count, or only the number of steps since the object
was named, fails one of the two pairings (ddtwin, dmfail) and (dtwin2, dmfail). Other cues separate both (the amount of
text since the object was named, the number of moves, "You can" lines); the report states this beside every AUC.

Every item is checked here, from the frozen X2 pair, with TextWorld 1.8.0:
  - the source prefix replays to exactly the stored history text (seeded compile, X2 N1);
  - after the added steps the engine's reply to the same action is the twin's success reply (ddtwin) or the failure
    reply (dmfail);
  - X2's text checkers prove it (`success_determined`; `failure_determined` = away_from_receptacle);
  - the history acts on neither the goal object nor the swapped object (X2's goal-agnostic rule);
  - the last observation names neither X nor H; the two histories' final replies are identical;
  - X2's second checker (the engine's admissible commands) agrees;
  - the swapped object's mention status equals the source pair's.
A pair that fails any check is dropped and counted (it stays in X2's population).

    python -m wf.research.T.delayed --x2-items F --x2-sha S --cache DIR --out OUT.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

DELAY_ACTION = "inventory"
DELAYS = {"ddtwin": ("twin", 3), "dmfail": ("mfail", 2), "dtwin2": ("twin", 2)}  # new kind -> (source kind, number of inventory steps)
PREFIX = {"ddtwin": ("x2s_", "x2dd_"), "dmfail": ("x2m_", "x2dm_"), "dtwin2": ("x2s_", "x2d2_")}


def _names(word: str, text: str) -> bool:
    return re.search(r"\b" + re.escape(word) + r"\b", text) is not None


def build_one(world, src: dict, kind: str) -> tuple[dict | None, str]:
    """One delayed item from its frozen source item (a success twin or a mention-matched failure)."""
    from wf.research.x2 import check2
    from wf.research.x2 import facts as F
    from wf.research.x2.items import FAIL_SEE, _record

    _src_kind, k = DELAYS[kind]
    success = kind != "dmfail"
    spec = world.spec
    hist0, _, _ = world.replay(list(src["prefix_actions"]))
    if hist0 != src["history_text"]:
        return None, "source_replay_mismatch"
    actions = list(src["prefix_actions"]) + [DELAY_ACTION] * k
    hist, pairs, _ = world.replay(actions)
    if not hist.startswith(src["history_text"]):
        return None, "history_not_extended"
    obs, _, _ = world.counterfactual(actions, src["action"])
    if success:
        if obs != src["true_obs"] or not F.success_determined(hist, src["action"]):
            return None, "success_not_kept"
    else:
        if obs != FAIL_SEE or F.failure_determined(hist, src["action"]) != "away_from_receptacle":
            return None, "failure_not_kept"
    if F.interacted(hist) & {spec.goal, src["swapped_goal_object"]}:
        return None, "history_not_goal_agnostic"
    home = src["action"].split(" from ", 1)[1]
    last = pairs[-1][1]
    if _names(spec.goal, last) or _names(home, last):
        return None, "last_observation_names_object_or_receptacle"
    base = {"swapped_goal_object": src["swapped_goal_object"], "action": src["action"], "role": src["role"],
            "population": src["population"], "failure_reason": src["failure_reason"],
            "o_plus": src["candidates"]["o_plus"]}
    keep = {q: src[q] for q in ("overlap", "receptacle_kind", "repair_kind", "added_actions", "away_to") if q in src}
    a, b = PREFIX[kind]
    r = _record(spec, base, id=src["id"].replace(a, b, 1), item_set=kind, pair_id=src["pair_id"],
                history_text=hist, history_pairs=pairs, prefix_actions=actions, true_obs=obs,
                delay_action=DELAY_ACTION, n_delay_steps=k, source_id=src["id"], **keep)
    if r["swap_mentioned"] != src["swap_mentioned"]:
        return None, "swap_mention_status_differs"
    probe = dict(r, item_set="twin" if success else "mfail")  # check2: success -> admissible, failure -> not
    bad = check2.check(world, probe)
    if bad:
        return None, "second_checker_rejects:" + ";".join(bad)
    return r, "ok"


def build_pair(world, twin: dict, mfail: dict) -> tuple[list[dict] | None, str]:
    """All three delayed items of one pair, or nothing: they must end with the same reply, have the same number of steps,
    and X must be named the same number of observations back in both."""
    rows = []
    for kind, src in (("ddtwin", twin), ("dmfail", mfail), ("dtwin2", twin)):
        r, why = build_one(world, src, kind)
        if r is None:
            return None, f"{kind}:{why}"
        rows.append(r)
    d, m, d2 = rows
    if len({r["history_pairs"][-1][1] for r in rows}) != 1:
        return None, "final_replies_differ"
    if not len(d["history_pairs"]) == len(m["history_pairs"]) == len(d2["history_pairs"]) + 1:
        return None, "history_lengths_differ"
    back = lambda r: next((i for i, (_, o) in enumerate(reversed(r["history_pairs"]))
                           if _names(r["goal_object"], o)), None)
    if (back(d), back(m), back(d2)) != (3, 3, 2):
        return None, f"object_recency:{back(d)},{back(m)},{back(d2)}"
    return rows, "ok"


def _raw(out: Path, shard: str) -> Path:
    return Path(f"{out}.raw_{shard.replace('/', '_of_')}.jsonl")


def main(argv=None) -> int:
    """Build in shards of worlds (each finished world is appended to the shard's raw file, so a killed build resumes),
    then `--assemble N` checks that every world is present once and writes the item file and its report."""
    import collections
    import hashlib
    import platform

    from wf.research import x1

    ap = argparse.ArgumentParser(prog="wf.research.T.delayed")
    ap.add_argument("--x2-items", required=True); ap.add_argument("--x2-sha", required=True)
    ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit-worlds", type=int, default=0)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--assemble", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    items = x1.load_items(a.x2_items, a.x2_sha)
    mf = {t["pair_id"]: t for t in items if t["item_set"] == "mfail"}
    twins = sorted((t for t in items if t["item_set"] == "twin" and t["pair_id"] in mf),
                   key=lambda t: (t["world_seed"], t["id"]))
    seeds = sorted({t["world_seed"] for t in twins})
    if a.limit_worlds:
        seeds = seeds[: a.limit_worlds]
    if not a.assemble:
        import textworld

        from wf.research.x2.world import World, make_world

        i, n = (int(x) for x in a.shard.split("/"))
        raw = _raw(out, a.shard)
        done = {r["world"] for r in x1._read_jsonl(raw)}
        for s in seeds[i::n]:
            if s in done:
                continue
            tws = [t for t in twins if t["world_seed"] == s]
            world = World(make_world(s, tws[0]["split"]), Path(a.cache) / f"shard{i}")
            rec = {"world": s, "status": [], "items": [], "textworld": textworld.__version__,
                   "platform": platform.platform(), **x1.provenance()}
            for t in tws:
                rows, why = build_pair(world, t, mf[t["pair_id"]])
                rec["status"].append(why)
                for r in rows or []:
                    r["item_hash"] = x1.item_hash(r)
                    rec["items"].append(r)
            x1._append(raw, rec)
        print(f"shard {a.shard} done")
        return 0
    recs = [r for i in range(a.assemble) for r in x1._read_jsonl(_raw(out, f"{i}/{a.assemble}"))]
    got = [r["world"] for r in recs]
    if sorted(got) != seeds:
        raise SystemExit(f"worlds missing or repeated: have {len(got)}, want {len(seeds)}")
    commits = {(r["commit"], r["clean"]) for r in recs}
    if len(commits) != 1:
        raise SystemExit(f"shards built at different commits or tree states: {commits}")
    recs.sort(key=lambda r: r["world"])
    rows = [it for r in recs for it in r["items"]]
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("item ids are not unique")
    out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    status = collections.Counter(w for r in recs for w in r["status"])
    rep = {"study": "T", "what": "cue-balanced pairs (TextWorld): ddtwin and dmfail, with the count-equal success dtwin2", **x1.provenance(),
           "built_at": sorted(map(list, commits)), "x2_items_sha256": a.x2_sha,
           "textworld_version": sorted({r["textworld"] for r in recs}),
           "platform": sorted({r["platform"] for r in recs}), "delays": {k: v[1] for k, v in DELAYS.items()},
           "n_source_pairs": len(twins), "n_pairs_built": status["ok"], "n_items": len(rows), "status": dict(status),
           "n_worlds": len({r["world_seed"] for r in rows}),
           "final_replies": dict(collections.Counter(r["history_pairs"][-1][1] for r in rows
                                                     if r["item_set"] == "ddtwin")),
           "pairs_with_swap_mentioned": sum(r["swap_mentioned"] for r in rows if r["item_set"] == "ddtwin"),
           "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    Path(str(out) + ".report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
