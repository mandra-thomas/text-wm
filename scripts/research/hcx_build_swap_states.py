"""States file of the HCX second job: the swapped-task prompt, and the archived actions that lack an aware score (CPU).

    python scripts/research/hcx_build_swap_states.py --archive ../text-wm-runs-archive

Two kinds of rows, in natcons' states format, so that wf.research.natcons.score runs unchanged:
* states with a Stage 1b swap object (its seeded per-state rule, read from natcons' natural states file): every action of
  data/hc/admissible_states_v1.jsonl.gz, with ``swap`` set and ``goal`` True. The scorer reads ``goal`` only as "score the
  swapped prompt here"; roles come from the action table, never from this flag;
* **fill** actions (review of 2026-12-15, finding 1): where the agent had a single candidate, Stage 1b scored it blind
  but never aware, so the main run's "complete" sets lack it. It is added (``reason`` = FILL), also at states without a
  swap object, and gets its aware and blind scores here, and its swapped score where there is a swap object.
The archive is used only to see which scores exist; no score value is read. Games are put in a seeded order, so that a
run stopped early is a seeded sample of whole games.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.hcx import scores as SC  # noqa: E402
from wf.research.hcx import table as TB  # noqa: E402
from wf.research.natcons import states as S  # noqa: E402

SRC = ROOT / "data/hc/admissible_states_v1.jsonl.gz"
OUT = ROOT / "data/hc/admissible_states_swap_v1.jsonl.gz"


def fill_actions(archive: Path) -> dict[str, list[str]]:
    """sid -> labelled admissible actions without an archived aware-and-blind pair; must be the same for both models."""
    table = [(r["sid"], x[0]) for r in TB.read(ROOT / TB.TABLE) for x in r["actions"] if x[4]]
    found = []
    for m in SC.MODELS:
        have = SC.archived_map(archive, m)
        found.append([k for k in table if not {"aware", "blind"} <= have.get(k, {}).keys()])
    if any(f != found[0] for f in found):
        raise ValueError("the models lack different archived scores")
    out: dict[str, list[str]] = {}
    for sid, action in found[0]:
        out.setdefault(sid, []).append(action)
    return out


def rows(fill: dict[str, list[str]]) -> list[dict]:
    swap = {r["sid"]: r["swap"] for r in S.load(ROOT / S.STATES_FILE, (S.WITHLIST,))}
    out = []
    for r in S.load(SRC, (S.WITHLIST,)):
        sid = r["sid"]
        extra = [{"action": a, "goal": True, "natural": False, "works": None, "sfg": False, "sfg_strict": False,
                  "progress": None, "reason": SC.FILL} for a in fill.get(sid, [])]
        if swap[sid]:
            out.append({**r, "swap": swap[sid], "cands": [{**c, "goal": True} for c in r["cands"]],
                        "stress": extra + [{**c, "goal": True} for c in r["stress"]]})
        elif extra:
            out.append({**r, "swap": None, "cands": [], "stress": extra})
    return sorted(out, key=lambda r: (hashlib.sha256(f"20261215|swap|{r['game_id']}".encode()).hexdigest(), r["t"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    R = rows(fill_actions(ap.parse_args().archive))
    with gzip.GzipFile(OUT, "wb", mtime=0) as g:
        for r in R:
            g.write((json.dumps(r, sort_keys=True) + "\n").encode())
    h = hashlib.sha256(OUT.read_bytes()).hexdigest()
    Path(str(OUT) + ".sha256").write_text(f"{h}  {OUT.name}\n")
    from wf.research.natcons.score import in_repro, jobs_for

    keys = {(r["sid"], c["action"], p) for r in R for c, p in jobs_for(r, "stress+repro")}
    fl = {(r["sid"], c["action"]) for r in R for c in r["stress"] if c["reason"] == SC.FILL}
    n = {"swapped_scores": sum(k[2] == "swapped" for k in keys), "fill_actions": len(fl),
         "fill_aware_and_blind_scores": sum(k[:2] in fl and k[2] != "swapped" and not in_repro(k[0]) for k in keys)}
    n["new_scores_total"] = n["swapped_scores"] + n["fill_aware_and_blind_scores"]
    print(json.dumps({"states": len(R), "with_swap_object": sum(bool(r["swap"]) for r in R),
                      "games": len({r["game_id"] for r in R}), **n, "sha256": h}))


if __name__ == "__main__":
    main()
