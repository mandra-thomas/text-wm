"""Practice partition (owner's decision of 2026-12-12; notes/research/x34_deviations.md, X34-D3).

Practice items are scored before the X3/X4 design is frozen, so they must never be part of the evaluation population
and must not be able to influence it. They are drawn from a partition fixed here, before any practice score exists:

  X3 (τ retail)   the users whose SHA-256 key ranks in the first PRACTICE_USERS of all users (a seeded draw, about
                  10%); every evaluation builder excludes them, and so do the few-shot examples;
  X4 (BabyAI)     worlds with seeds in [PRACTICE_SEED_OFFSET, PRACTICE_SEED_OFFSET + PRACTICE_SEED_SPAN), a range no
                  evaluation, example or development builder uses.

Disjointness is checked by hash, not only by id: for X3 the users, the orders and the item hashes; for X4 a fingerprint
of each world's full initial state (grid encoding, agent position and direction, mission), because two seeds could
in principle generate the same world.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache

PARTITION_SEED = "x34-practice-2026-12-12"
PRACTICE_USERS = 50
PRACTICE_SEED_OFFSET, PRACTICE_SEED_SPAN = 4_000_000, 1_000_000


def _key(uid: str) -> str:
    return hashlib.sha256(f"{PARTITION_SEED}|{uid}".encode()).hexdigest()


@lru_cache(maxsize=1)
def practice_users() -> frozenset[str]:
    from wf.tau import retail

    users = sorted(retail.base_db()["users"], key=_key)
    return frozenset(users[:PRACTICE_USERS])


def is_practice_user(uid: str) -> bool:
    return uid in practice_users()


def is_practice_seed(seed: int) -> bool:
    return PRACTICE_SEED_OFFSET <= int(seed) < PRACTICE_SEED_OFFSET + PRACTICE_SEED_SPAN


def is_practice_item(t: dict) -> bool:
    """A record built from the practice partition (checked again at scoring time, without MiniGrid)."""
    if t.get("env") == "tau":
        return is_practice_user(t["user"]) and is_practice_user(t["game_id"])
    if t.get("env") == "babyai":
        return is_practice_seed(t["world_seed"]) and t["game_id"].endswith(f"/{t['world_seed']}")
    return False


def world_fingerprint(level: str, seed: int) -> str:
    from wf.research.x34 import babyai as B

    u, obs = B.make(level, seed)
    state = {"grid": u.grid.encode().tolist(), "pos": [int(v) for v in u.agent_pos], "dir": int(u.agent_dir),
             "mission": obs["mission"]}
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


def disjointness(practice: list[dict], evaluation: list[dict]) -> dict:
    """Hash checks between a practice item set and an evaluation item set of the same environment."""
    out = {"n_practice": len(practice), "n_evaluation": len(evaluation)}
    out["shared_item_hashes"] = len({t["item_hash"] for t in practice} & {t["item_hash"] for t in evaluation})
    out["shared_histories"] = len({hashlib.sha256(t["history_text"].encode()).hexdigest() for t in practice}
                                  & {hashlib.sha256(t["history_text"].encode()).hexdigest() for t in evaluation})
    envs = {t.get("env") for t in practice + evaluation}
    if envs == {"tau"}:
        out["shared_users"] = len({t["user"] for t in practice} & {t["user"] for t in evaluation})
        out["shared_orders"] = len({t["order_id"] for t in practice} & {t["order_id"] for t in evaluation})
        out["practice_all_in_partition"] = all(is_practice_item(t) for t in practice)
        out["evaluation_none_in_partition"] = not any(is_practice_user(t["user"]) for t in evaluation)
    elif envs == {"babyai"}:
        fp = lambda items: {world_fingerprint(t["level"], t["world_seed"]) for t in items}
        out["shared_world_fingerprints"] = len(fp(practice) & fp(evaluation))
        out["practice_all_in_partition"] = all(is_practice_item(t) for t in practice)
        out["evaluation_none_in_partition"] = not any(is_practice_seed(t["world_seed"]) for t in evaluation)
    out["disjoint"] = all(v == 0 for k, v in out.items() if k.startswith("shared_")) and \
        out.get("practice_all_in_partition", False) and out.get("evaluation_none_in_partition", False)
    return out
