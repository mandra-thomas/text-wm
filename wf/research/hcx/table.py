"""The complete action table: every admissible action of every natural state with its role, its full-information regret
and its gain under the reference without hindsight (CPU; no model score is read).

Row per state: sid, game, t, kind, unknown (needed things not yet located: 0, 1 or 2), search (no goal instance seen yet),
blocked (no admissible action lies on the oracle's plan: the oracle assumed the hand could be emptied here, the engine does
not offer it), value (expected cost-to-go), and ``actions``: [action, role, full-information regret, gain, archived]
with ``archived`` true when the action is a labelled Stage 1b candidate whose scores were already read by earlier
studies. ``help`` is excluded, as in the states file.
"""
from __future__ import annotations

import glob
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from wf.research.hc import alf_harm as H
from wf.research.hc import alf_oracle as O
from wf.research.hcx import belief as B
from wf.research.hcx import transition as T
from wf.research.natcons import archive as NA

TABLE = Path("data/hc/hcx_action_table_v1.jsonl.gz")
GAMES = "ice_scratch_mirror/bridge_cpu/a1prime_games.jsonl"


def build(archive: Path) -> list[dict]:
    recs = defaultdict(list)
    for r in O.iter_label_records(sorted(glob.glob(str(archive / NA.S1B_LABEL / "shard_*/labels.jsonl")))):
        recs[r["game_id"]].append(r)
    games = O.match_games(O.read_games(str(archive / GAMES)), recs)["games"]
    prior = B.Prior(B.read_train_records(archive / GAMES))
    adm = {}
    for f in sorted(glob.glob(str(archive / NA.S1B_SAMPLE / "shard_*/states.jsonl"))):
        for s in NA.read_jsonl(Path(f)):
            adm[(s["game_id"], int(s["state_idx"]))] = [a for a in s["admissible"] if a != "help"]
    out = []
    for gid in sorted(recs):
        G = games[gid]
        verb = G.kind if G.kind in O.TRANSFORM_APPLIANCE else None
        bel = B.Believer(G, prior)
        for r in sorted(recs[gid], key=lambda x: int(x["state_idx"])):
            t = int(r["state_idx"])
            st = O.replay_history(G, r["history_text"], verb)
            acts = adm[(gid, t)]
            lab = {c["action"] for c in r["candidates"]}
            c0 = O.cost_to_go(G, st)
            reg = [T.regret(G, st, a, True, verb, c0)["regret"] for a in acts]
            v, g = bel.gains(st, acts, verb)
            out.append({"sid": f"withlist|{gid}|{t}", "game": gid, "t": t, "kind": G.kind,
                        "unknown": sum(bel.needs(B.know_of(G, st, acts))), "search": H.search_phase(G, r["history_text"]),
                        "blocked": min(reg) > 0, "value": round(v, 6) if math.isfinite(v) else None,
                        "actions": [[a, H.role_of(a, G, r["history_text"]), q, round(x, 6), a in lab]
                                    for a, q, x in zip(acts, reg, g)]})
    return out


def write(rows: list[dict], p: Path) -> str:
    with gzip.GzipFile(p, "wb", mtime=0) as g:
        for r in rows:
            g.write((json.dumps(r, sort_keys=True) + "\n").encode())
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    Path(str(p) + ".sha256").write_text(f"{h}  {p.name}\n")
    return h


def read(p: Path = TABLE) -> list[dict]:
    want = Path(str(p) + ".sha256").read_text().split()[0]
    if hashlib.sha256(Path(p).read_bytes()).hexdigest() != want:
        raise ValueError(f"{p}: checksum mismatch")
    with gzip.open(p, "rt") as f:
        return [json.loads(x) for x in f]
