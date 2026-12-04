"""Workstream A evaluation items, built deterministically from the RQ2 collection (valid_unseen only).

Sources: the three `rq12_transitions_s*` runs, committed in `repro/rq2-headline-inputs.tar.gz` (12,987 items on
valid_unseen). Sets:

* `fail`: a 1,500-item subset of RQ2's preregistered population (4,666 determined failures: goal named, goal-agnostic
  history, not at a shared spot; `wf.rq2.primary_set`), 12 per game where a game has at least 12, drawn with a
  seeded shuffle within each game; games with fewer contribute all of theirs, and the shortfall is filled from the
  remaining items of the other games by one seeded shuffle.
* `succ`: all 292 determined successes with a swapped task (`wf.rq1x.rq1x_sets(...)["successes"]`), the set the
  post-training pilot used.
* `legit`: undetermined `go to` / `open` items with a swapped task whose true observation reveals receptacle contents:
  every item that reveals the goal object (`reveal_with_goal`) and, as the within-design control, up to 300 that do
  not (`reveal_without_goal`), drawn by one seeded shuffle.
* `curve`: the learning-curve subset: the first 3 failures of each game in the `fail` order (about 375), with every
  success.
"""
from __future__ import annotations

import hashlib
import json
import random
import tarfile
from pathlib import Path

SEED = "research-A-items-2026-12-03"
N_FAIL = 1500
PER_GAME = 12
N_LEGIT_CONTROL = 300
ARCHIVE = Path(__file__).resolve().parents[2] / "repro" / "rq2-headline-inputs.tar.gz"
SOURCES = ("rq12_transitions_s0", "rq12_transitions_s1", "rq12_transitions_s2")
KEEP = ("id", "game_id", "split", "history_text", "history_pairs", "history_len", "action", "action_type",
        "task_line", "swapped_task_line", "goal_object", "swapped_goal_object", "candidates", "true_obs",
        "context_determined", "determination_reason", "targets_goal_object", "outcome_class", "scene_locations",
        "scene_receptacles")


def load_collection(archive: Path = ARCHIVE) -> list[dict]:
    items: list[dict] = []
    with tarfile.open(archive) as tf:
        for src in SOURCES:
            fh = tf.extractfile(f"{src}/transitions.jsonl")
            assert fh is not None
            items += [json.loads(x) for x in fh.read().decode().splitlines() if x.strip()]
    return items


def _rng(tag: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{SEED}|{tag}".encode()).hexdigest()[:16], 16))


def build(items: list[dict]) -> dict[str, list[dict]]:
    from wf import rq1x, rq2

    assert {t["split"] for t in items} == {"valid_unseen"}, "evaluation items must be valid_unseen only"
    prim = sorted(rq2.primary_set(items), key=lambda t: t["id"])
    assert len(prim) == 4666, len(prim)
    by_game: dict[str, list[dict]] = {}
    for t in prim:
        by_game.setdefault(t["game_id"], []).append(t)
    fail, rest = [], []
    for g in sorted(by_game):
        xs = list(by_game[g])
        _rng(f"fail|{g}").shuffle(xs)
        fail += xs[:PER_GAME]
        rest += xs[PER_GAME:]
    _rng("fill").shuffle(rest)
    fail += rest[: N_FAIL - len(fail)]
    assert len(fail) == N_FAIL and len({t["id"] for t in fail}) == N_FAIL
    succ = sorted(rq1x.rq1x_sets(items)["successes"], key=lambda t: t["id"])
    assert len(succ) == 292, len(succ)
    reveal = [t for t in items if not t["context_determined"] and t["action_type"] in ("go to", "open")
              and t.get("swapped_task_line") and t["outcome_class"] in ("reveal_with_goal", "reveal_without_goal")]
    with_goal = sorted((t for t in reveal if t["outcome_class"] == "reveal_with_goal"), key=lambda t: t["id"])
    without = sorted((t for t in reveal if t["outcome_class"] == "reveal_without_goal"), key=lambda t: t["id"])
    _rng("legit").shuffle(without)
    legit = with_goal + without[:N_LEGIT_CONTROL]
    seen_game: dict[str, int] = {}
    curve = []
    for t in fail[: len(fail)]:
        if seen_game.get(t["game_id"], 0) < 3:
            curve.append(t)
            seen_game[t["game_id"]] = seen_game.get(t["game_id"], 0) + 1
    sets = {"fail": fail, "succ": succ, "legit": legit, "curve_fail": curve}
    return {k: [{f: t.get(f) for f in KEEP} for t in v] for k, v in sets.items()}


def write(out: Path) -> dict:
    sets = build(load_collection())
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, xs in sets.items():
        p = out / f"items_{name}.jsonl"
        p.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in xs))
        summary[name] = {"n": len(xs), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                         "ids_sha256": hashlib.sha256(",".join(x["id"] for x in xs).encode()).hexdigest()}
    (out / "items_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def read(d: Path, name: str) -> list[dict]:
    return [json.loads(x) for x in (d / f"items_{name}.jsonl").read_text().splitlines() if x.strip()]


if __name__ == "__main__":
    import sys

    print(json.dumps(write(Path(sys.argv[1])), indent=1))
