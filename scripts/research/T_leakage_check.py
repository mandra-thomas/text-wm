"""Study T leakage check (design section 7): A2's adapters must not have trained on the games T scores them on.

Reads every scored A2 run's run_meta.json inputs (the training shards it read), collects the game ids of those shards,
and checks that none is a game of X2's ALFWorld comparison set (valid_unseen), and that every input shard is a
train-split shard. Prints a JSON record; exits 1 on any overlap.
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
    out, bad = {}, []
    for r in K.A2_RUNS_SCORED:
        meta = json.loads((Path(K.A2_RUNS) / r / "run_meta.json").read_text())
        shards = [p for p in meta.get("inputs", {}) if "/traj/" in p]
        if not shards:
            bad.append(f"{r}: no training shards recorded"); continue
        non_train = [p for p in shards if "/traj/train/" not in p]
        seen = set()
        for p in shards:
            if "/traj/train/" in p:
                for line in open(p):
                    seen.add(json.loads(line)["game_id"])
        overlap = sorted(seen & games)
        out[r] = {"n_shards": len(shards), "non_train_shards": non_train, "n_training_games": len(seen),
                  "overlap_with_T_alfworld_games": overlap}
        if non_train or overlap:
            bad.append(r)
    print(json.dumps({"x2_alfworld_games": len(games), "runs": out, "problems": bad}, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
