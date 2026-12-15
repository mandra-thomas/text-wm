"""PAR's frozen items: a game-disjoint practice set and an evaluation set drawn from RQ2's public items.

    python -m wf.research.par.items --build RQ2_RUNS_DIR   (once, CPU: writes data/*.jsonl and frozen_items.json)
    python -m wf.research.par.items --check                (every job: SHA-256 of the committed files)

Source: `repro/rq2-headline-inputs.tar.gz` (release repro-rq2-2026-11-25, SHA-256 in `repro/SHA256SUMS`), unpacked.
The population is RQ2's: the 4,666 preregistered failures (`rq1x.rq1x_sets(...)["primary"]`, the set every RQ2,
size-series and wave A/B number was computed on) and the 292 determined successes used by the competence gates of
the size series and waves A and B. Nothing is chosen by score: the split and the samples are seeded draws.

- Games (125) are shuffled with a fixed seed; practice games are taken in that order until they hold at least
  PRACTICE_SUCCESS_MIN successes and PRACTICE_FAILURE_N failures. Practice and evaluation games never overlap.
- Practice: PRACTICE_FAILURE_N failures (seeded sample of the practice games' failures) and every success of the practice
  games, in a seeded order. Scored under the neutral line only (the competence check); no contrast is ever read on them.
- Evaluation: EVAL_MAX failures, a seeded sample of the evaluation games' failures, in a seeded order; a plan scores the
  first n of them (so smaller plans are random subsets of larger ones). A uniform sample keeps RQ2's composition by
  step, action type and determination reason in expectation; the composition is reported against RQ2's.

Each committed record keeps only the fields the prompts and the analysis read (no hidden state).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
FROZEN = Path(__file__).resolve().parent / "frozen_items.json"
SEED = "PAR|2026-12-15|items"
PRACTICE_FAILURE_N = 100
PRACTICE_SUCCESS_MIN = 60
EVAL_MAX = 300
KEEP = ("id", "game_id", "action", "action_type", "candidates", "task_line", "swapped_task_line", "goal_object",
        "swapped_goal_object", "history_text", "history_len", "determination_reason")
ARCHIVE_SHA256 = "repro/SHA256SUMS"


def _rng(*parts: object) -> random.Random:
    return random.Random("|".join([SEED, *map(str, parts)]))


def strip(t: dict, kind: str, order: int) -> dict:
    rec = {k: t.get(k) for k in KEEP}
    rec["kind"] = kind
    rec["order"] = order
    rec["item_hash"] = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()
    return rec


def select(primary: list[dict], successes: list[dict]) -> dict[str, list[dict]]:
    """The seeded split and samples (pure; tested)."""
    games = sorted({t["game_id"] for t in primary} | {t["game_id"] for t in successes})
    _rng("games").shuffle(games)
    fail_by = Counter(t["game_id"] for t in primary)
    succ_by = Counter(t["game_id"] for t in successes)
    practice_games: list[str] = []
    nf = ns = 0
    for g in games:
        if nf >= PRACTICE_FAILURE_N and ns >= PRACTICE_SUCCESS_MIN:
            break
        practice_games.append(g)
        nf += fail_by[g]
        ns += succ_by[g]
    pg = set(practice_games)
    pf = sorted((t for t in primary if t["game_id"] in pg), key=lambda t: t["id"])
    pf = _rng("practice_failures").sample(pf, PRACTICE_FAILURE_N)
    ps = sorted((t for t in successes if t["game_id"] in pg), key=lambda t: t["id"])
    practice = [(t, "failure") for t in pf] + [(t, "success") for t in ps]
    _rng("practice_order").shuffle(practice)
    ef = sorted((t for t in primary if t["game_id"] not in pg), key=lambda t: t["id"])
    ev = _rng("eval_failures").sample(ef, min(EVAL_MAX, len(ef)))   # sample() order is itself random
    return {"practice": [strip(t, k, i) for i, (t, k) in enumerate(practice)],
            "evaluation": [strip(t, "failure", i) for i, t in enumerate(ev)],
            "practice_games": sorted(pg)}


def composition(items: list[dict]) -> dict:
    n = len(items) or 1
    step = Counter("0" if t["history_len"] == 0 else "1-3" if t["history_len"] <= 3 else "4+" for t in items)
    return {"n": len(items), "step": {k: round(v / n, 3) for k, v in sorted(step.items())},
            "action_type": {k: round(v / n, 3) for k, v in sorted(Counter(t["action_type"] for t in items).items())},
            "determination_reason": {k: round(v / n, 3) for k, v in
                                     sorted(Counter(t["determination_reason"] for t in items).items())}}


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_jsonl(p: Path, recs: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs))


def build(runs_dir: Path) -> dict:
    import os

    os.environ["RUNS_DIR"] = str(runs_dir)
    from wf import rq1x
    from wf.rq2 import SOURCES, load_items

    sets = rq1x.rq1x_sets(load_items(SOURCES))
    primary, successes = sets["primary"], sets["successes"]
    if (len(primary), len(successes)) != (4666, 292):
        raise SystemExit(f"expected RQ2's 4,666 failures and 292 successes, found {len(primary)} and {len(successes)}")
    out = select(primary, successes)
    for part in ("practice", "evaluation"):
        write_jsonl(DATA / f"{part}.jsonl", out[part])
    frozen = {"source": "repro/rq2-headline-inputs.tar.gz (release repro-rq2-2026-11-25), rq1x primary + successes",
              "seed": SEED, "practice_failure_n": PRACTICE_FAILURE_N, "practice_success_min": PRACTICE_SUCCESS_MIN,
              "eval_max": EVAL_MAX, "practice_games": out["practice_games"],
              "files": {p: {"file": f"data/{p}.jsonl", "sha256": sha_file(DATA / f"{p}.jsonl"), "n": len(out[p])}
                        for p in ("practice", "evaluation")},
              "composition": {"rq2_primary": composition(primary),
                              "evaluation": composition(out["evaluation"]),
                              "practice_failures": composition([t for t in out["practice"] if t["kind"] == "failure"])},
              "practice_kinds": dict(Counter(t["kind"] for t in out["practice"]))}
    FROZEN.write_text(json.dumps(frozen, indent=1, sort_keys=True) + "\n")
    return frozen


def check() -> dict:
    fz = json.loads(FROZEN.read_text())
    for p, f in fz["files"].items():
        got = sha_file(FROZEN.parent / f["file"])
        if got != f["sha256"]:
            raise SystemExit(f"PAR items {p}: SHA-256 {got} is not the frozen {f['sha256']}")
    return fz


def load(partition: str) -> list[dict]:
    fz = check()
    path = FROZEN.parent / fz["files"][partition]["file"]
    recs = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return sorted(recs, key=lambda t: t["order"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.par.items")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--build", metavar="RQ2_RUNS_DIR")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.build:
        fz = build(Path(a.build))
        print(json.dumps({k: fz[k] for k in ("files", "practice_kinds")}, indent=1))
    else:
        check()
        print("PAR items: SHA-256 match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
