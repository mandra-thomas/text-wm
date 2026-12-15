"""Validate the reply-free transition (wf.research.hcx.transition) against every archived executed action (CPU).

    python scripts/research/hcx_validate_transition.py --archive ../text-wm-runs-archive --out notes/research/hcx_analysis

Three sets, none with a model score:
* A: every labelled Stage 1b candidate (each was executed in the engine by replay from its state);
* B: every action executed inside the Stage 1b histories themselves;
* C: every executed action of Option C's closed-loop episodes on the same 134 games (all arms and seeds), whose replies
  were never used to build the oracle or its shared-spot table: a held-out check.
For each working action the state computed from the action alone is compared with the state read off the engine's reply
(location, hand, opened receptacles, lamp, every object's place and transformation), and so are the cost-to-go and the
regret; won is compared with cost-to-go 0. Set A also reports whether admissible and working coincide. Discrepancies are
counted and listed, never patched.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.hc import alf_oracle as O  # noqa: E402
from wf.research.hcx import transition as T  # noqa: E402
from wf.research.natcons import archive as NA  # noqa: E402


class Tally:
    def __init__(self):
        self.c = Counter()
        self.by_verb = defaultdict(Counter)
        self.examples = []

    def add(self, G, st, action, reply, won, verb, where):
        v = "go to" if action.startswith("go to") else action.split()[0]
        if reply.strip() == O.NOTHING:
            self.c["failing (state unchanged by definition)"] += 1
            return
        self.c["working"] += 1
        try:
            new = T.step(G, st, action, verb)
        except T.UnknownAction:
            self.c["outside the grammar"] += 1
            self.by_verb[v]["outside"] += 1
            return
        ref = O.state_after(G, st, action, reply, verb)
        same = T.signature(new) == T.signature(ref)
        ca, cb = O.cost_to_go(G, new), O.cost_to_go(G, ref)
        self.c["state agrees" if same else "state differs"] += 1
        self.c["cost-to-go agrees" if ca == cb else "cost-to-go differs"] += 1
        if won is not None:
            self.c["won agrees with cost 0" if bool(won) == (ca == 0) else "won disagrees with cost 0"] += 1
        self.by_verb[v]["agree" if same and ca == cb else "differ"] += 1
        if not (same and ca == cb) and len(self.examples) < 25:
            self.examples.append({"where": where, "action": action, "reply": reply[:160], "cost_new": ca, "cost_ref": cb})

    def report(self):
        return {"counts": dict(self.c), "by_verb": {k: dict(v) for k, v in self.by_verb.items()},
                "differences_listed": self.examples}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    games = O.read_games(str(a.archive / "ice_scratch_mirror/bridge_cpu/a1prime_games.jsonl"))
    recs = defaultdict(list)
    for r in O.iter_label_records(sorted(glob.glob(str(a.archive / NA.S1B_LABEL / "shard_*/labels.jsonl")))):
        recs[r["game_id"]].append(r)
    m = O.match_games(games, recs)["games"]
    adm = {}
    for f in sorted(glob.glob(str(a.archive / NA.S1B_SAMPLE / "shard_*/states.jsonl"))):
        for s in NA.read_jsonl(Path(f)):
            adm[(s["game_id"], int(s["state_idx"]))] = set(s["admissible"])
    A, Bt, C = Tally(), Tally(), Tally()
    adm_works = Counter()
    grammar = Counter()
    for gid, rs in recs.items():
        G = m[gid]
        verb = G.kind if G.kind in O.TRANSFORM_APPLIANCE else None
        for r in rs:
            t = int(r["state_idx"])
            st = O.replay_history(G, r["history_text"], verb)
            for c in r["candidates"]:
                A.add(G, st, c["action"], c["true_obs"] or O.NOTHING, c["won"], verb, f"{gid}#{t}")
                adm_works[f"admissible={c['action'] in adm[(gid, t)]}|works={not c['failed']}"] += 1
            for x in adm[(gid, t)]:
                try:
                    T.step(G, st, x, verb)
                    grammar["in grammar"] += 1
                except T.UnknownAction:
                    grammar["outside"] += 1
        # B: the longest history, replayed action by action
        hist = max((r["history_text"] for r in rs), key=len)
        st, act, buf = O.new_state(G), None, []

        def flush(st):
            if act is None:
                return st
            Bt.add(G, st, act, "\n".join(buf), None, verb, f"{gid} history")
            return O.state_after(G, st, act, "\n".join(buf), verb)

        for line in hist.splitlines():
            if line.startswith("> "):
                st = flush(st)
                act, buf = line[2:].strip(), []
            elif act is not None:
                buf.append(line)
        flush(st)
    eps = 0
    for f in sorted(glob.glob(str(a.archive / NA.OPTIONC / "shard_*/episodes.jsonl"))):
        for e in NA.read_jsonl(Path(f)):
            G = m.get(e["game_id"])
            if G is None:
                continue
            eps += 1
            verb = G.kind if G.kind in O.TRANSFORM_APPLIANCE else None
            st = O.new_state(G)
            for s in e["trace"]:
                C.add(G, st, s["chosen"], s["real_obs"], s["won"], verb, f"{e['game_id']} {e['arm']} t{s['t']}")
                st = O.state_after(G, st, s["chosen"], s["real_obs"], verb)
    out = {"set_A_stage1b_candidates": A.report(), "admissible_against_works": dict(adm_works),
           "admissible_actions_in_grammar": dict(grammar), "set_B_history_actions": Bt.report(),
           "set_C_option_c_held_out": {"episodes": eps, **C.report()}}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "hcx_transition_validation.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1)[:9000])


if __name__ == "__main__":
    main()
