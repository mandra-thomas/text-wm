"""TJF Stage 2 (note section 10): training-set selection per arm, check I13, gates T1 / agent / ranking judge, and the
two-level bootstrap of the evaluation. No model is trained or evaluated here.

Arms: O (successes only); R15, R30 (random settled failures, order sha256("TJF-S2R|" + traj_hash)); J15, J30 (settled
failures with the highest primary score s under arm A1, full presentation, ranking judge Qwen3-8B); Jref15, Jref30
(the same under the reference arm A2). Ties of s are broken by sha256("TJF-S2|" + traj_hash), ascending.

Choices that the note leaves open and that enter the parameters record (conservative routes):
  - Every arm holds the identical success set: all environment successes of the SFT pool ("equal number of
    successes per arm" read as the same successes, which also equalizes their content).
  - Contamination c is the failure share of the arm's set, c = n_f / (n_s + n_f); n_f = floor(c n_s / (1 - c) + 1/2)
    (nearest integer, halves up). The realized share is recorded.
  - Eligible failures: settled failures of the pool (`settled_failure` true).
  - Token and step matching (Q16) is NOT frozen. `select` measures each arm's total tokens and steps; the only
    implemented rule is MATCHING = "none" (no truncation). Any other rule raises until the parameters record names
    it (proposed text in the implementation report, section "Part 3b").
"""
from __future__ import annotations

import hashlib
import math
from typing import Callable, Iterable, Sequence

import numpy as np

from wf.research.tjf.analysis import ALPHA, MalformedInput, holm, mde, p_percentile, reading, seed_for

try:                                    # part 1's split rules (same prefixes); cross-checked in the tests
    from wf.research.tjf import splits as _SPLITS   # noqa: F401
except ImportError:                     # pragma: no cover - part 3 branch before the merge
    _SPLITS = None

S2R_PREFIX = "TJF-S2R|"
S2_PREFIX = "TJF-S2|"
T1_PREFIX, T1_MOD = "TJF-T1|", 10
ARMS = ("O", "R15", "R30", "J15", "J30", "Jref15", "Jref30")
RANK_ARM = {"J": "A1", "Jref": "A2"}
RANKING_JUDGE, RANKING_PRES = "qwen3-8b", "full"
RANKING_GATES = ("G0", "G1", "G2", "G4", "G-NUM")
AGENT = "qwen3-8b"
N_SEEDS = 8
EVAL_COUNTS = {"valid_seen": 140, "valid_unseen": 134}
MARGIN = 0.05                    # SESOI and equivalence margin: 5 points of success rate
T1_MIN = 0.05                    # T1: O exceeds the base agent by at least 5 points on the T1 slice
B_DEFAULT = 10_000
PRIMARIES = (("attribution", "J30", "Jref30"), ("dose", "R30", "O"))
MATCHING_RULES = ("none",)       # Q16: only "no matching" is implemented
MATCHING_DEFAULT = "none"


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def t1_slice(game_id: str) -> bool:
    return int(_h(T1_PREFIX + game_id)[:8], 16) % T1_MOD == 0


def s2r_key(traj_hash: str) -> str:
    return _h(S2R_PREFIX + traj_hash)


def tie_key(traj_hash: str) -> str:
    return _h(S2_PREFIX + traj_hash)


def contamination_n(c: float, n_s: int) -> int:
    if not 0 <= c < 1:
        raise ValueError(c)
    return int(math.floor(c * n_s / (1 - c) + 0.5))


def arm_spec(arm: str) -> tuple[str, float]:
    """("O"|"R"|"J"|"Jref", c)."""
    if arm == "O":
        return "O", 0.0
    for k in ("Jref", "J", "R"):
        if arm.startswith(k) and arm[len(k):] in ("15", "30"):
            return k, int(arm[len(k):]) / 100
    raise ValueError(f"Stage 2 arm {arm!r}")


# ------------------------------------------------------------------------------------------------ pool and I13
def sft_pool(trajectories: Iterable[dict], agent: str = AGENT) -> list[dict]:
    """The Qwen3-8B agent's Stage B trajectories on Stage B games outside the T1 slice."""
    return [t for t in trajectories if t["agent"] == agent and not t_is_t1(t)]


def t_is_t1(t: dict) -> bool:
    return t1_slice(t["game_id"])


def check_i13(t1_games: Iterable[str], sft_games: Iterable[str], eval_games: Iterable[str]) -> dict:
    """I13: T1 slice, SFT pool and evaluation games pairwise disjoint; T1 and SFT in train, evaluation = the 274
    validation games (valid_seen 140, valid_unseen 134). Raises MalformedInput on any violation."""
    t1, sft, ev = set(t1_games), set(sft_games), set(eval_games)
    if (t1 & sft) or (t1 & ev) or (sft & ev):
        raise MalformedInput("I13: T1 slice, SFT pool and evaluation games overlap")
    if not all(g.startswith("train/") for g in t1 | sft):
        raise MalformedInput("I13: a T1 or SFT game outside train")
    if not all(t1_slice(g) for g in t1) or any(t1_slice(g) for g in sft):
        raise MalformedInput("I13: the T1 hash rule does not hold")
    counts = {k: sum(g.startswith(k + "/") for g in ev) for k in EVAL_COUNTS}
    if counts != EVAL_COUNTS or len(ev) != sum(EVAL_COUNTS.values()):
        raise MalformedInput(f"I13: evaluation games {counts}, need {EVAL_COUNTS}")
    return {"pass": True, "n_t1": len(t1), "n_sft_games": len(sft), "n_eval": len(ev), "eval_counts": counts}


# ------------------------------------------------------------------------------------------------ selection
def _rank(fails: list[dict], rank_scores: dict[str, dict[str, float]], arm: str) -> list[dict]:
    ra = RANK_ARM[arm]
    for t in fails:
        v = rank_scores.get(t["traj_hash"], {}).get(ra)
        if v is None or not math.isfinite(v):
            raise MalformedInput(f"ranking score {ra} missing or non-finite for {t['traj_hash'][:16]}")
    return sorted(fails, key=lambda t: (-rank_scores[t["traj_hash"]][ra], tie_key(t["traj_hash"])))


def measure(rows: Sequence[dict], n_tokens: Callable[[dict], int] | None = None) -> dict:
    steps = sum(len(t["steps"]) for t in rows)
    tok = None if n_tokens is None else int(sum(n_tokens(t) for t in rows))
    return {"n": len(rows), "steps": int(steps), "tokens": tok}


def select(arm: str, pool: Sequence[dict], rank_scores: dict[str, dict[str, float]] | None = None,
           matching: str = MATCHING_DEFAULT, n_tokens: Callable[[dict], int] | None = None) -> dict:
    """The training set of one arm: the pool's successes plus n_f settled failures. rank_scores: traj_hash ->
    {"A1": s, "A2": s} from the ranking judge (full presentation). Returns hashes and the measured totals."""
    if matching not in MATCHING_RULES:
        raise NotImplementedError(f"Stage 2 matching rule {matching!r} is not in the parameters record (Q16)")
    kind, c = arm_spec(arm)
    succ = sorted((t for t in pool if t["success"]), key=lambda t: t["traj_hash"])
    fails = [t for t in pool if (not t["success"]) and t["settled_failure"]]
    n_f = contamination_n(c, len(succ))
    if n_f > len(fails):
        raise MalformedInput(f"{arm}: needs {n_f} settled failures, the pool has {len(fails)}")
    if kind == "O":
        chosen: list[dict] = []
    elif kind == "R":
        chosen = sorted(fails, key=lambda t: s2r_key(t["traj_hash"]))[:n_f]
    else:
        if rank_scores is None:
            raise MalformedInput(f"{arm}: ranking scores needed")
        chosen = _rank(fails, rank_scores, kind)[:n_f]
    n = len(succ) + len(chosen)
    return {"arm": arm, "kind": kind, "contamination_nominal": c,
            "contamination_realized": (len(chosen) / n) if n else math.nan,
            "successes": [t["traj_hash"] for t in succ], "failures": [t["traj_hash"] for t in chosen],
            "matching": matching, "totals": {"successes": measure(succ, n_tokens), "failures": measure(chosen, n_tokens),
                                             "all": measure(succ + chosen, n_tokens)}}


def select_all(pool: Sequence[dict], rank_scores: dict | None, matching: str = MATCHING_DEFAULT,
               n_tokens: Callable[[dict], int] | None = None) -> dict:
    out = {a: select(a, pool, rank_scores, matching, n_tokens) for a in ARMS}
    out["_matching"] = {"rule": matching, "status": "Q16 open: no token or step matching applied" if matching == "none"
                        else matching,
                        "totals_by_arm": {a: out[a]["totals"]["all"] for a in ARMS}}
    return out


# ------------------------------------------------------------------------------------------------ gates
def ranking_judge_status(gates_full_B: dict | None) -> str | None:
    """Stage 2 is "not assessable (ranking judge)" if Qwen3-8B fails G0, G1, G2, G4 or G-NUM in the Stage B full
    presentation (a missing gate counts as failed)."""
    if not gates_full_B:
        return "ranking judge"
    for g in RANKING_GATES:
        if gates_full_B.get(g, {}).get("pass") is not True:
            return "ranking judge"
    return None


def gate_t1(o_t1: np.ndarray, base_t1: np.ndarray) -> dict:
    """o_t1: (8 seeds, n T1 games) successes of O; base_t1: (n,) successes of the base agent. Pass iff the mean over
    O's seeds exceeds the base rate by at least 5 points (point estimate; T1 reads no Stage 2 contrast)."""
    o, b = np.asarray(o_t1, float), np.asarray(base_t1, float)
    if o.ndim != 2 or o.shape[0] != N_SEEDS or o.shape[1] != b.shape[0]:
        raise MalformedInput(f"T1: O needs ({N_SEEDS}, n) and base (n,), got {o.shape} and {b.shape}")
    diff = float(o.mean() - b.mean())
    return {"value": diff, "O": float(o.mean()), "base": float(b.mean()), "threshold": T1_MIN,
            "pass": bool(diff >= T1_MIN - 1e-12), "n_games": int(b.shape[0])}


# ------------------------------------------------------------------------------------------------ inference
def _check(results: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], int]:
    res = {a: np.asarray(v, float) for a, v in results.items()}
    shapes = {v.shape[1] for v in res.values() if v.ndim == 2}
    if any(v.ndim != 2 for v in res.values()) or len(shapes) != 1:
        raise MalformedInput("results: one (seeds, games) array per arm, games in the same order")
    for a, v in res.items():
        if not np.all((v == 0) | (v == 1)):
            raise MalformedInput(f"{a}: successes must be 0 or 1")
    return res, shapes.pop()


def two_level_boot(results: dict[str, np.ndarray], B: int = B_DEFAULT, seed: int | None = None,
                   contrasts: Sequence[tuple[str, str, str]] = PRIMARIES) -> dict:
    """results: arm -> (seeds, games) 0/1 array, games paired across arms. In each resample one game draw is shared
    by all arms; each arm's seeds are drawn with replacement independently. Contrast = difference of the two arms'
    mean success rates. Percentile-inversion p, Holm over the contrasts, readings as 8.3 with a 5-point margin.
    Variance components: the bootstrap SD with only games resampled and with only seeds resampled."""
    res, G = _check(results)
    seed = seed_for("stage2", "two_level") if seed is None else seed
    rng = np.random.default_rng(seed)
    arms = sorted({a for _, t, r in contrasts for a in (t, r)})
    for a in arms:
        if a not in res:
            raise MalformedInput(f"results lack arm {a}")
    # game counts per resample (multinomial = drawing G games with replacement), shared by every arm
    W = rng.multinomial(G, np.full(G, 1 / G), size=B).astype(float) / G             # (B, G)
    # per arm: seed draw counts (B, k), independent across arms
    SW = {a: rng.multinomial(res[a].shape[0], np.full(res[a].shape[0], 1 / res[a].shape[0]), size=B).astype(float)
          / res[a].shape[0] for a in arms}
    rate = {a: np.einsum("bk,kg,bg->b", SW[a], res[a], W) for a in arms}
    rate_g = {a: W @ res[a].mean(0) for a in arms}                                  # games only
    rate_s = {a: SW[a] @ res[a].mean(1) for a in arms}                              # seeds only
    out: dict = {"B": B, "seed": seed, "n_games": G, "n_seeds": {a: int(res[a].shape[0]) for a in arms},
                 "rates": {a: float(res[a].mean()) for a in arms}, "contrasts": {}}
    ps = []
    for name, t, r in contrasts:
        est = float(res[t].mean() - res[r].mean())
        b = rate[t] - rate[r]
        se = float(b.std())
        c = {"treated": t, "reference": r, "estimate": est,
             "ci95": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))],
             "ci90": [float(np.quantile(b, 0.05)), float(np.quantile(b, 0.95))], "se_boot": se,
             "p_boot": p_percentile(b), "sd_games_only": float((rate_g[t] - rate_g[r]).std()),
             "sd_seeds_only": float((rate_s[t] - rate_s[r]).std()), "mde_80": mde(se, m=len(contrasts)),
             "unit": "success rate (proportion; 0.05 = 5 points)"}
        out["contrasts"][name] = c
        ps.append(c["p_boot"])
    for (name, _, _), ph in zip(contrasts, holm(ps)):
        c = out["contrasts"][name]
        c["p_boot_holm"] = ph
        c["reading"] = reading(c, ph, None, MARGIN, alpha=ALPHA)
    out["holm_over"] = len(contrasts)
    return out


def stage2_readings(results: dict | None, *, agent_admitted: bool, ranking_gates: dict | None, t1: dict | None,
                    approved: bool, B: int = B_DEFAULT) -> dict:
    """Order of conditions: agent (AG), ranking judge, T1, approval; only then the two primaries."""
    for cond, fail in (("agent", not agent_admitted), ("ranking judge", ranking_judge_status(ranking_gates)),
                       ("T1", not (t1 and t1.get("pass") is True))):
        if fail:
            return {"status": f"not assessable ({cond})", "T1": t1}
    if not approved:
        return {"status": "not run (approval)", "T1": t1}
    if results is None:
        return {"status": "not run (capacity)", "T1": t1}
    return {"status": "analysed", "T1": t1, **two_level_boot(results, B=B)}
