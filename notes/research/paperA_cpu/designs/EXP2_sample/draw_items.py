"""Draw the NGC4666 scored sample (design note EXP2_nongoal_controls_4666.md, section 2) and write the frozen item list.

Usage (run from outside this folder and outside the data folder):
  python -I draw_items.py --rq1-score <archive>/text-wm-fix12/runs/rq1_score --out <this folder>

Population: RQ2's 4,666 primary settled failures. They are read from the per-item files of run `rq1_score`, which
scored exactly that set (`wf.rq2.primary_set`); the script checks 4,666 items in 125 games and that every model and
condition in the run agrees on the item-to-game map. Only transition ids and game ids are read; no score is used.

Sample rule (score-independent): within each game, order the items by the SHA-256 hex digest of
"NGC4666|" + transition_id and keep the first ceil(n_g / 3).

Assertion order for conditions 8 to 10 (section 3): X first when the first byte of the SHA-256 of
"NGC4666-order|" + transition_id is even, Y first otherwise. Recorded per item.

Outputs in --out:
  NGC4666_items.txt     sampled transition ids, sorted, one per line, LF line ends, final newline (the frozen list)
  NGC4666_items.sha256  SHA-256 of NGC4666_items.txt in `shasum -a 256` format
  NGC4666_items.tsv     transition_id, game_id, assertion order (X_first or Y_first)
  NGC4666_manifest.json counts, rule strings, input-file SHA-256s (paths relative to the run folder)
"""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

SAMPLE_PREFIX = "NGC4666|"
ORDER_PREFIX = "NGC4666-order|"
N_POPULATION = 4666
N_GAMES = 125


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_population(run: Path):
    files = sorted(run.glob("shard_*/scoring.jsonl"))
    if not files:
        raise SystemExit(f"no shard_*/scoring.jsonl under {run}")
    game_of = {}
    for f in files:
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                t, g = str(r["transition_id"]), str(r["game_id"])
                if game_of.setdefault(t, g) != g:
                    raise SystemExit(f"item {t} has two game ids")
    inputs = {str(f.relative_to(run)): sha256_file(f) for f in files}
    return game_of, inputs


def sample_rule(game_of):
    by_game = collections.defaultdict(list)
    for t, g in game_of.items():
        by_game[g].append(t)
    chosen = []
    for g, ts in by_game.items():
        ts = sorted(ts, key=lambda t: hashlib.sha256((SAMPLE_PREFIX + t).encode()).hexdigest())
        chosen.extend(ts[: math.ceil(len(ts) / 3)])
    return sorted(chosen), by_game


def x_first(t: str) -> bool:
    return hashlib.sha256((ORDER_PREFIX + t).encode()).digest()[0] % 2 == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rq1-score", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    game_of, inputs = load_population(a.rq1_score)
    if len(game_of) != N_POPULATION or len(set(game_of.values())) != N_GAMES:
        raise SystemExit(f"population check failed: {len(game_of)} items, {len(set(game_of.values()))} games")
    sample, by_game = sample_rule(game_of)
    games_in_sample = {game_of[t] for t in sample}
    a.out.mkdir(parents=True, exist_ok=True)
    txt = "".join(t + "\n" for t in sample).encode()
    (a.out / "NGC4666_items.txt").write_bytes(txt)
    digest = hashlib.sha256(txt).hexdigest()
    (a.out / "NGC4666_items.sha256").write_text(f"{digest}  NGC4666_items.txt\n")
    with open(a.out / "NGC4666_items.tsv", "w") as f:
        f.write("transition_id\tgame_id\tassertion_order\n")
        for t in sample:
            f.write(f"{t}\t{game_of[t]}\t{'X_first' if x_first(t) else 'Y_first'}\n")
    n_xfirst = sum(x_first(t) for t in sample)
    manifest = {
        "study": "NGC4666",
        "population_source": "run rq1_score per-item files (ids and game ids only)",
        "population_items": len(game_of),
        "population_games": len(by_game),
        "sample_rule": "per game: sort by sha256_hex('NGC4666|' + transition_id), keep first ceil(n_g/3)",
        "order_rule": "X first iff sha256('NGC4666-order|' + transition_id).digest()[0] is even",
        "sample_items": len(sample),
        "sample_games": len(games_in_sample),
        "sample_x_first": n_xfirst,
        "sample_y_first": len(sample) - n_xfirst,
        "items_txt_sha256": digest,
        "input_sha256": inputs,
    }
    (a.out / "NGC4666_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "input_sha256"}, indent=1))


if __name__ == "__main__":
    main()
