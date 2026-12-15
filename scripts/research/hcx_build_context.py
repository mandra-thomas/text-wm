"""data/hc/hcx_context_v1.json (CPU; no score is read): the room of each game, and, per state with a swap object, whether
the history already names an instance of it (review findings 9 and 10).

    python scripts/research/hcx_build_context.py --archive ../text-wm-runs-archive
"""
import argparse
import glob
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.hc import alf_oracle as O  # noqa: E402
from wf.research.hcx import scores as SC  # noqa: E402
from wf.research.hcx import table as TB  # noqa: E402
from wf.research.natcons import archive as NA  # noqa: E402
from wf.research.natcons import states as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--archive", type=Path, required=True)
a = ap.parse_args()
records = O.read_games(str(a.archive / TB.GAMES))
recs = defaultdict(list)
for r in O.iter_label_records(sorted(glob.glob(str(a.archive / NA.S1B_LABEL / "shard_*/labels.jsonl")))):
    recs[r["game_id"]].append(r)
scene = {f"{g['task_dir']}/{g['trial']}": str(g["scene"]) for g in records}
rooms = {g: scene[G.key] for g, G in sorted(O.match_games(records, recs)["games"].items())}
seen = {}
for r in S.load(ROOT / SC.SWAP_STATES, (S.WITHLIST,)):
    if r["swap"]:
        body = "\n".join(r["history_text"].splitlines()[2:])
        seen[r["sid"]] = re.search(rf"\b{re.escape(r['swap'])} \d+\b", body) is not None
(ROOT / SC.CONTEXT).write_text(json.dumps({"room_of_game": rooms, "swap_object_seen": seen}, indent=0, sort_keys=True) + "\n")
search = {r["sid"]: r["search"] for r in TB.read(ROOT / TB.TABLE)}
print(Counter(rooms.values()), Counter((("goal unseen" if search[s] else "goal seen"), ("swap seen" if v else "swap unseen")) for s, v in seen.items()))
