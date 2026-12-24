"""Hash rules for splits and samples (note 4.1, 4.2, 5.3, 10, App. A.1). "Smallest values of sha256(...)" compares the
full 64-hex digests, which orders them as integers."""
import hashlib
from . import params as P


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def is_dev(game_id: str) -> bool:
    return int(_h(P.DEV_PREFIX + game_id)[:8], 16) % P.DEV_MOD == 0


def t1_slice(game_id: str) -> bool:
    return int(_h(P.T1_PREFIX + game_id)[:8], 16) % P.T1_MOD == 0


def distinct(rows) -> list:
    """One row per trajectory hash, first in file order (Q17: two agents can produce the same transcript on a game)."""
    return list({r["traj_hash"]: r for r in reversed(list(rows))}.values())[::-1]


def _smallest(rows, prefix, pop, n):
    return sorted(distinct(rows), key=lambda r: _h(f"{prefix}{pop}|{r['traj_hash']}"))[:n]


def audit_sample(rows, pop: str, n: int = P.AUDIT_N):
    """G4: 100 settled failures of development games with the smallest sha256("TJF-audit|<pop>|" + traj_hash)."""
    return _smallest([r for r in rows if r["dev"] and r["settled_failure"]], P.AUDIT_PREFIX, pop, n)


def gnum_sample(rows, pop: str, n: int = P.GNUM_N):
    """G-NUM: 300 development trajectories of the scored population (settled failures and successes, both classes as
    drawn) with the smallest sha256("TJF-gnum|<pop>|" + traj_hash)."""
    return _smallest([r for r in rows if r["dev"] and (r["settled_failure"] or r["success"])], P.GNUM_PREFIX, pop, n)


def pilot_games(solvable_ids, excluded, n: int = P.PILOT_N_GAMES):
    """App. A.1: solvable train games ordered by sha256("TJF-pilot|" + game_id); the first n not excluded."""
    ex = set(excluded)
    out = [g for g in sorted(solvable_ids, key=lambda g: _h(P.PILOT_PREFIX + g)) if g not in ex][:n]
    if len(out) < n:
        raise ValueError("not enough games for the pilot")
    return out


def stage_b_games(solvable_ids, pilot, excluded, i10_failed=()):
    """Note 4.5: every other solvable train game, minus I7 and I10 exclusions (counts reported by the caller)."""
    drop = set(pilot) | set(excluded) | set(i10_failed)
    return sorted((g for g in solvable_ids if g not in drop), key=lambda g: (g.split("/")[0], int(g.split("/")[1])))


def excluded_games_i7(practice=(), few_shot=(), earlier_studies=()):
    """I7: union of practice games, few-shot games and games an earlier study used, as "<split>/<index>" ids, restricted
    to train (other splits cannot enter the pilot or Stage B). The three input lists are built on ICE (pending)."""
    return sorted({g for g in (*practice, *few_shot, *earlier_studies) if g.startswith("train/")})


def s2r_order(rows):
    return sorted(rows, key=lambda r: _h(P.S2R_PREFIX + r["traj_hash"]))


def s2_tiebreak_key(row) -> str:
    return _h(P.S2_PREFIX + row["traj_hash"])


def check_i13(t1_games, sft_games, eval_games) -> None:
    """I13: T1 slice, SFT pool and evaluation games pairwise disjoint; T1 and SFT in train, evaluation in valid_*."""
    t1, sft, ev = set(t1_games), set(sft_games), set(eval_games)
    assert not (t1 & sft) and not (t1 & ev) and not (sft & ev), "I13: overlap"
    assert all(g.startswith("train/") for g in t1 | sft), "I13: T1/SFT outside train"
    assert all(g.startswith(("valid_seen/", "valid_unseen/")) for g in ev), "I13: evaluation outside valid"
    assert all(t1_slice(g) for g in t1) and not any(t1_slice(g) for g in sft), "I13: T1 rule"
