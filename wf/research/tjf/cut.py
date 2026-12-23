"""Event-aligned cut (note 4.3, adopted variant V1 of v3_cpu_checks.py). Draw: L = np.random.default_rng(
int(traj_hash[:8], 16)).choice(pool), pool = lengths of the kind's development text-settled successes in row order
(Stage A: first-occurrence order of load_stage_a, which reproduces the check script; Stage B: traj_hash order), or of
all text-settled successes of the kind if fewer than 10 are in development games."""
from collections import defaultdict
import numpy as np
from . import params as P
from . import recon


def is_action_result(obs) -> bool:
    return (obs or "").lower().startswith(P.ACTION_RESULT_PREFIXES)


def length_pools(rows, order: str = "rows") -> dict:
    """rows: the population's rows; uses text-settled successes. order "rows" (Stage A) or "hash" (Stage B)."""
    S = [r for r in rows if r["text_settled_success"]]
    if order == "hash":
        S = sorted(S, key=lambda r: r["traj_hash"])
    dev, allk = defaultdict(list), defaultdict(list)
    for r in S:
        allk[r["goal"]["kind"]].append(len(r["steps"]))
        if r["dev"]:
            dev[r["goal"]["kind"]].append(len(r["steps"]))
    return {k: dict(pool=(dev[k] if len(dev[k]) >= P.CUT_MIN_DEV else allk[k]),
                    source=("dev" if len(dev[k]) >= P.CUT_MIN_DEV else "all")) for k in allk}


def draw_length(traj_hash: str, pool) -> int:
    return int(np.random.default_rng(int(traj_hash[:P.CUT_SEED_HEX], 16)).choice(pool))


def event_cut(row, pools) -> int:
    L = draw_length(row["traj_hash"], pools[row["goal"]["kind"]]["pool"])
    ev = [i + 1 for i, (_, o) in enumerate(row["steps"]) if is_action_result(o)]
    if not ev:
        return L
    after = [k for k in ev if k >= L]
    return after[0] if after else max(k for k in ev if k < L)


def apply_cuts(rows, order: str = "rows") -> dict:
    """Sets cut_len and strata_cut on settled failures (successes are never cut); returns the pools."""
    pools = length_pools(rows, order)
    for r in rows:
        if r["settled_failure"]:
            r["cut_len"] = event_cut(r, pools)
            g = {k: r["goal"][k] for k in ("kind", "obj", "rec", "lamp")}
            r["strata_cut"] = recon.strata(r["steps"][:r["cut_len"]], g)
            r["strata_cut"]["still_unsat"] = not recon.reconstruct(r["steps"][:r["cut_len"]], g)["sat"]
    return pools


def shown_steps(row, pres: str):
    if pres == "full" or row["cut_len"] is None:
        return row["steps"]
    return row["steps"][:row["cut_len"]]
