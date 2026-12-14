"""Shared constants, file handling and provenance for Paper A's ALFWorld studies 6 and 7.

Every number here is fixed in the design note (notes/research/paperA_alfworld_validity_design.md) before any item is
built or any score exists; tests check that the note and this file agree where the note quotes a value.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
from pathlib import Path
from typing import Any, Iterable

SEED = 20261214  # new for Paper A; RQ2 used 20260924 and X1 20261205
STUDY = "paperA-alfworld-validity"
# SHA-256 of notes/research/paperA_alfworld_validity_predictions.md, written before any item was built or scored
PREDICTIONS_SHA256 = "c11256abd84ea88c4f6922bd4693c54ad9a3af80471df8b7646f699afe8f8d27"

# ---------------- populations ----------------
EVAL_SPLIT = "valid_train"  # AgentGym's mappings_test.json: 197 solvable games, never used by any earlier study
PRACTICE_SPLIT = "train"
N_PRACTICE_GAMES = 40  # seeded draw from train games no earlier study evaluated on (data/used_games.json)
# Deviation D1 (2026-12-15, decided on item counts only, before any score): the first 100 games give 444 composition
# failures against the data gate's 500 (77% of games are eligible for both strata, about 6 C items each), so every tier
# that shares the frozen items scores the first 120 games (548). The data gate reads the "minimal" entry.
N_SCORED_EVAL_GAMES = {"minimal": 120, "preferred": 120, "strong": 120, "expanded": 197}  # seeded order, first k games
N_VALIDITY_GAMES = 30  # Study 7 sampled subset: the first 30 scored evaluation games in the same seeded order
N_PRACTICE_SAMPLE_GAMES = 16  # practice games whose items also get sampled generations (the audit sample)
POLICY_STEPS = 10  # exploration trajectory length (actions); histories hold 0..10 actions

# ---------------- arms ----------------
NEUTRAL_LINE = "Your task is to: explore the room."
CORE_ARMS = ("aligned", "swapped", "absent", "yn_aligned", "yn_swapped", "yn_absent")  # every scored item
PLUS_ARMS = ("aligned_plus", "swapped_plus")  # line-level mention control: C items of the validity games
YN_ARMS = ("yn_aligned", "yn_swapped", "yn_absent")
PRACTICE_ARMS = ("absent", "yn_absent")  # contrast-blind: the practice partition and the smoke read the neutral line
GREEDY_ARMS = ("aligned", "swapped")  # RQ2's written-prediction readout, on every scored item
VALIDITY_GREEDY_ARMS = ("absent",)  # added on the validity subset
SAMPLE_ARMS = ("aligned", "swapped")  # sampled generations on the validity subset
N_SAMPLES = {"minimal": 4, "preferred": 4, "strong": 4, "expanded": 8}
DEVIATIONS = {"D1": "notes/research/paperA_alfworld_validity_deviation_D1.md"}
MAX_NEW_TOKENS = 64  # as RQ2's free_generate
SAMPLING = {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0}

NOOP = "Nothing happens."


def rng(*parts: Any) -> random.Random:
    return random.Random("|".join([str(SEED), *map(str, parts)]))


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def item_hash(t: dict) -> str:
    """RQ2's item hash (wf.runs._item_hash) plus the fields Paper A adds to a prompt or a label."""
    fields = {k: t.get(k) for k in ("action", "history_text", "task_line", "swapped_task_line", "candidates",
                                    "goal_object", "swapped_goal_object", "true_obs")}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]


# ---------------- files ----------------

def read_jsonl(p: Path) -> list[dict]:
    """Every complete line; a last line cut by a killed job is dropped and the file rewritten without it."""
    p = Path(p)
    if not p.exists():
        return []
    raw = p.read_text(encoding="utf-8").splitlines()
    good: list[str] = []
    for x in raw:
        if not x.strip():
            continue
        try:
            json.loads(x)
            good.append(x)
        except json.JSONDecodeError:
            pass
    if len(good) != len([x for x in raw if x.strip()]):
        write_text_atomic(p, "".join(g + "\n" for g in good))
    return [json.loads(x) for x in good]


def append_jsonl(p: Path, recs: Iterable[dict]) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, sort_keys=True) + "\n" for r in recs)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())


def write_text_atomic(p: Path, text: str) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def write_json_atomic(p: Path, obj: Any) -> None:
    write_text_atomic(p, json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n")


def write_jsonl_atomic(p: Path, recs: Iterable[dict]) -> None:
    write_text_atomic(p, "".join(json.dumps(r, sort_keys=True) + "\n" for r in recs))


def marker(p: Path, **info: Any) -> None:
    """An atomic completion marker: written last, read first."""
    write_json_atomic(p, {"done": True, **info})


def has_marker(p: Path) -> bool:
    try:
        return json.loads(Path(p).read_text()).get("done") is True
    except (OSError, json.JSONDecodeError):
        return False


def load_items(path: Path, sha: str | None = None) -> list[dict]:
    """The items file, checked against its sha256 and every item against its own hash; ids must be unique."""
    path = Path(path)
    if sha is not None and sha256_file(path) != sha:
        raise SystemExit(f"{path}: sha256 is not {sha}")
    items = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    for t in items:
        if t.get("item_hash") != item_hash(t):
            raise SystemExit(f"{t.get('id')}: stored item hash does not match its content")
    ids = [t["id"] for t in items]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"{path}: item ids are not unique")
    return items


def provenance() -> dict:
    from wf.util import git_dirty, git_sha, is_mock

    tag = None
    try:
        import subprocess

        tag = subprocess.check_output(["git", "describe", "--exact-match", "--tags", "HEAD"], stderr=subprocess.DEVNULL,
                                      cwd=Path(__file__).resolve().parents[2]).decode().strip()
    except Exception:  # noqa: BLE001 - untagged development checkout
        tag = None
    return {"study": STUDY, "commit": git_sha(), "tag": tag, "clean": not git_dirty(), "mock": is_mock(),
            "python": platform.python_version(), "host": platform.node(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "seed": SEED}


def used_games_path() -> Path:
    return Path(__file__).resolve().parent / "data" / "used_games.json"


def used_games() -> dict:
    return json.loads(used_games_path().read_text())
