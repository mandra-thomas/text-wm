"""Study T leakage check (design section 7): A2's adapters must not have trained on the games T scores them on.

Reads every scored A2 run's run_meta.json inputs (the training shards it read) and checks that every input shard is a
train-split shard and that no training game id is a game of X2's ALFWorld comparison set. Game ids are numbered per
split ("train/N", "valid_unseen/N"), so the id check alone could not find a shared scene (methodological review 16):
the opening room description (the text before the task line) of every item is also compared with every training
episode's, and any identical room text is reported with its count and the number of items it touches. An identical
receptacle list is not by itself a shared scene (ALFRED's splits are by scene; small bathrooms can list the same
receptacles), so it is reported, not failed. Exits 1 on a non-train shard or an id overlap.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from wf.research import x1
from wf.research.T import config as K


def main() -> int:
    alf = x1.load_items(f"{K.X2_ROOT}/items/items_x2_alfworld.jsonl", K.X2_ALF_SHA)
    games = {t["game_id"] for t in alf}
    room = lambda text: text.split("\nYour task is to:")[0].strip()
    rooms = {room(t["history_text"]) for t in alf}
    out, bad = {}, []
    for r in K.A2_RUNS_SCORED:
        meta = json.loads((Path(K.A2_RUNS) / r / "run_meta.json").read_text())
        shards = [p for p in meta.get("inputs", {}) if "/traj/" in p]
        if not shards:
            bad.append(f"{r}: no training shards recorded"); continue
        non_train = [p for p in shards if "/traj/train/" not in p]
        seen, shared_rooms, hit = set(), 0, set()
        for p in shards:
            if "/traj/train/" in p:
                for line in open(p):
                    e = json.loads(line)
                    seen.add(e["game_id"])
                    if room(e["first_obs"]) in rooms:
                        shared_rooms += 1
                        hit.add(room(e["first_obs"]))
        overlap = sorted(seen & games)
        out[r] = {"n_shards": len(shards), "non_train_shards": non_train, "n_training_games": len(seen),
                  "overlap_with_T_alfworld_games": overlap,
                  "training_episodes_with_an_item_room_text": shared_rooms,
                  "items_in_those_rooms": sum(room(t["history_text"]) in hit for t in alf), "n_items": len(alf)}
        if non_train or overlap:
            bad.append(r)
    print(json.dumps({"x2_alfworld_games": len(games), "runs": out, "problems": bad}, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
