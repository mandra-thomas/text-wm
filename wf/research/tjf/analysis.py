"""TJF frozen analysis (part 3): estimands, inference, gates G3 and G5, readings and families.

Design: notes/research/paperA_cpu/designs/TJF_trajectory_judge_filtering.md (sections 6 to 9 and 12). One judge
model, one population and one presentation at a time; nothing here pools across judge models.

Units and conventions
  - Primary score of a trajectory in an arm (6.1): mean over the two templates of the polarity-balanced log-odds
    1/2 [(lp_yes - lp_no) on the success-polarity question + (lp_no - lp_yes) on the failure-polarity question].
  - Classes: "F" = settled failures (env failure and the frozen parser settles it), "S" = env successes (all of them;
    the "successes not settled by text" leave only the calibration set, Q12). Calibration set = successes that the
    text settles.
  - Pooling across agents (6.2 to 6.4, 8.2): equal-weight mean of per-agent estimands.
  - Every contrast is "treated minus reference", both arms named in the result.
  - Inference (8.2): whole-game cluster bootstrap (a resampled game brings every trajectory of every agent in it),
    p-value by percentile inversion; game-level sign-flip permutation beside it (Q8: one sign per game for all of
    its paired differences; for a FAR contrast a flip swaps the two arms' verdicts). Holm on each p-vector
    separately; if the two disagree about Holm significance the reading is "not determined" (Q14).
  - Readings (8.3): "difference", "no difference beyond the margin" (90% interval inside the margin, TOST at 0.05,
    uncorrected), "not determined", "not assessable (...)", "not run (capacity)".
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from wf.research.ds.existing_data import auroc_exact
from wf.research.ds_pa.analyze_dspa import holm_adjust
from wf.research.tjf import params as PR
from wf.research.tjf.splits import is_dev as is_dev_game

# ------------------------------------------------------------------------------------------------ frozen constants
# (one definition each, in params.py; the names below are the ones this module uses)
B_DEFAULT, ALPHA = PR.B_BOOT, PR.ALPHA
FAR_MARGIN, NATS_MARGIN, NATS_MARGIN_SENS, NI_MARGIN = (PR.FAR_MARGIN, PR.NATS_MARGIN, PR.NATS_MARGIN_SENS,
                                                        PR.NI_MARGIN)
G3_MIN_SUCC, G3_MIN_GAMES, G5_BAND = PR.G3_MIN_SUCC, PR.G3_MIN_GAMES, PR.G5_BAND
RECALLS, N_FOLDS = PR.RECALLS, PR.N_FOLDS
G0_MASS, G1_AGREE, G2_AUROC = PR.G0_MASS, PR.G1_AGREE, PR.G2_AUROC
REF, ARMS, FZ_ARMS = PR.REFERENCE_ARM, tuple(PR.ARMS), tuple(PR.FZ_ARMS)
G4_MODEL_READER_LABEL = PR.MODEL_READER_LABEL
G4_SAME_MODEL_NOTE = "the parser audit used the same model (Qwen3.8-27B) as model reader"
NOT_HARM_NOTE = "nats reading only: not a reading on deployment harm, which is read from natural-verdict FAR"

# contrasts: name -> (coefficients over arms, treated label, reference label, status)
CONTRASTS: dict[str, tuple[dict[str, int], str, str, str]] = {
    "P1": ({"A1": 1, "A2": -1}, "A1", "A2", "primary"),
    "P2": ({"A3": 1, "A2": -1}, "A3", "A2", "primary"),
    "P3": ({"A4": 1, "A2": -1}, "A4", "A2", "primary"),
    "S-mention": ({"A3": 1, "A6": -1}, "A3", "A6", "secondary"),
    "S-mention-only": ({"A6": 1, "A2": -1}, "A6", "A2", "secondary"),
    "S-frame": ({"A5": 1, "A2": -1}, "A5", "A2", "secondary"),
    "S-interaction": ({"A1": 1, "A5": -1, "A3": -1, "A2": 1}, "(A1 - A5)", "(A3 - A2)", "secondary"),
    "S-drop": ({"A7": 1, "A2": -1}, "A7", "A2", "secondary"),
    "S-wording": ({"A8": 1, "A1": -1}, "A8", "A1", "secondary"),
}
M1_COEF = {"FZ-own": 1, "FZ-neutral": -1, "A1": -1, "A2": 1}

NA_REASONS = ("G0", "G1", "G2", "G3", "G4", "G5 floor", "G5 ceiling", "numerical", "agents", "exposure", "trigger",
              "G-FACT", "G-W", "T1", "ranking judge", "agent")
READINGS = ("difference", "no difference beyond the margin", "not determined", "not run (capacity)") + tuple(
    f"not assessable ({r})" for r in NA_REASONS)
TIE_RULES = ("no", "half", "argmax")


class MalformedInput(ValueError):
    pass


def seed_for(*parts: Any) -> int:
    """One fixed seed per estimand: the first 8 hex digits of sha256("TJF-seed|" + parts)."""
    return int(hashlib.sha256((PR.SEED_PREFIX + "|".join(map(str, parts))).encode()).hexdigest()[:8], 16)


def fold_of(game_id: str, draw: int, resample: int | str) -> int:
    """Q9: cross-fit fold of one drawn copy of a game, by hash of the resample, the game id and the draw index."""
    h = hashlib.sha256(f"{PR.FOLD_PREFIX}{resample}|{game_id}|{draw}".encode()).hexdigest()
    return int(h[:8], 16) % N_FOLDS


def developer(agent: str) -> str:
    if agent not in PR.JUDGES:
        raise MalformedInput(f"unknown developer of agent {agent!r}")
    return PR.JUDGES[agent].developer


def _tmpl(x) -> int:
    s = str(x)
    t = int(s[1:]) if s.startswith("t") else int(s)
    if t not in (1, 2):
        raise MalformedInput(f"template {x!r}")
    return t


# ------------------------------------------------------------------------------------------------ data
@dataclass
class ArmScores:
    s: np.ndarray            # primary score per trajectory (n,)
    d: np.ndarray            # success-polarity lp_yes - lp_no per template (n, 2)
    f: np.ndarray            # failure-polarity lp_no - lp_yes per template (n, 2)
    mass: np.ndarray         # per pass Yes+No probability mass (n, 4): t1s, t1f, t2s, t2f


@dataclass
class Data:
    """Rows joined to trajectories for one judge model, population and presentation."""
    traj: list[dict]
    arms: dict[str, ArmScores]
    yes_id_lt_no_id: bool | None = None
    game: np.ndarray = field(init=False)
    agent: np.ndarray = field(init=False)

    def __post_init__(self):
        self.games = sorted({t["game_id"] for t in self.traj})
        gi = {g: i for i, g in enumerate(self.games)}
        self.agents = sorted({t["agent"] for t in self.traj})
        ai = {a: i for i, a in enumerate(self.agents)}
        self.game = np.array([gi[t["game_id"]] for t in self.traj], dtype=int)
        self.agent = np.array([ai[t["agent"]] for t in self.traj], dtype=int)
        self.success = np.array([bool(t["success"]) for t in self.traj], dtype=bool)
        self.F = np.array([(not t["success"]) and bool(t["settled_failure"]) for t in self.traj], dtype=bool)
        self.S = self.success.copy()
        self.calib = np.array([bool(t["success"]) and bool(t.get("text_settled_success", True)) for t in self.traj],
                              dtype=bool)
        self.dev = np.array([bool(t["dev"]) for t in self.traj], dtype=bool)
        # arms a trajectory lawfully lacks: A8 for a different-instance failure (3.1), A4 without a candidate (Q18)
        self.lawful = {"A8": np.array([bool(t["success"]) or not (t.get("strata") or {}).get("two_diff_instances")
                                       for t in self.traj], dtype=bool),
                       "A4": np.array([t.get("a4_status") != PR.A4_NO_CANDIDATE for t in self.traj], dtype=bool)}
        seen: set[str] = set()
        self.first = np.array([not (t["traj_hash"] in seen or seen.add(t["traj_hash"])) for t in self.traj],
                              dtype=bool)                                    # one row per transcript (Q17)

    @classmethod
    def from_rows(cls, trajectories: Iterable[dict], rows: Iterable[dict], yes_id_lt_no_id: bool | None = None,
                  arms: Sequence[str] | None = None) -> "Data":
        # Q17 (parameters record): two agents can produce the identical transcript on one game, so the trajectory
        # hash repeats across agents. One row per (agent, hash); a score row (which carries no agent) attaches to
        # every trajectory row with its hash. A repeated (agent, hash) is refused.
        traj = sorted(trajectories, key=lambda t: (t["traj_hash"], t["agent"]))
        idx: dict[str, list[int]] = {}
        for i, t in enumerate(traj):
            idx.setdefault(t["traj_hash"], []).append(i)
        if len({(t["traj_hash"], t["agent"]) for t in traj}) != len(traj):
            raise MalformedInput("duplicate trajectory hash within one agent")
        n = len(traj)
        cells: dict[str, dict[tuple[int, int, str], tuple[float, float, float]]] = {}
        for r in rows:
            h = r["traj_hash"]
            if h not in idx:
                raise MalformedInput(f"score row for unknown trajectory {h[:16]}")
            pol = r["pol"]
            if pol not in ("s", "f"):
                raise MalformedInput(f"polarity {pol!r}")
            key = (idx[h][0], _tmpl(r["template"]), pol)
            a = cells.setdefault(r["arm"], {})
            if key in a:
                raise MalformedInput(f"duplicate pass {h[:16]}|{r['arm']}|t{key[1]}|{pol}")
            ly, ln = float(r["lp_yes"]), float(r["lp_no"])
            if not (math.isfinite(ly) and math.isfinite(ln)):
                raise MalformedInput(f"non-finite log-probability {h[:16]}|{r['arm']}")
            a[key] = (ly, ln, float(r.get("mass_yn", math.exp(ly) + math.exp(ln))))
        out = {}
        for arm, a in cells.items():
            if arms is not None and arm not in arms:
                continue
            d = np.full((n, 2), np.nan); f = np.full((n, 2), np.nan); mass = np.full((n, 4), np.nan)
            for (i0, t, pol), (ly, ln, m) in a.items():
                for i in idx[traj[i0]["traj_hash"]]:
                    if pol == "s":
                        d[i, t - 1] = ly - ln; mass[i, 2 * (t - 1)] = m
                    else:
                        f[i, t - 1] = ln - ly; mass[i, 2 * (t - 1) + 1] = m
            have = np.isfinite(d).sum(1) + np.isfinite(f).sum(1)
            if np.any((have > 0) & (have < 4)):
                bad = traj[int(np.argmax((have > 0) & (have < 4)))]["traj_hash"][:16]
                raise MalformedInput(f"arm {arm}: incomplete passes for trajectory {bad} (need 2 templates x 2 "
                                     f"polarities)")
            s = 0.25 * (d.sum(1) + f.sum(1))
            out[arm] = ArmScores(s=s, d=d, f=f, mass=mass)
        return cls(traj=traj, arms=out, yes_id_lt_no_id=yes_id_lt_no_id)

    def subset(self, mask: np.ndarray) -> "Data":
        mask = np.asarray(mask, bool)
        tr = [t for t, k in zip(self.traj, mask) if k]
        arms = {a: ArmScores(s=v.s[mask], d=v.d[mask], f=v.f[mask], mass=v.mass[mask]) for a, v in self.arms.items()}
        return Data(traj=tr, arms=arms, yes_id_lt_no_id=self.yes_id_lt_no_id)

    def eligible(self, arms: Iterable[str]) -> np.ndarray:
        """Trajectories that every one of `arms` covers by design. A contrast is read on these in all its arms."""
        m = np.ones(len(self.traj), bool)
        for a in arms:
            if a in self.lawful:
                m &= self.lawful[a]
        return m

    def need(self, arms: Iterable[str]) -> None:
        """Every arm must be scored on every trajectory it covers; a missing score is never dropped silently."""
        for a in arms:
            if a not in self.arms:
                raise MalformedInput(f"arm {a} not scored")
            v = self.arms[a].s[self.eligible([a])]
            if not np.all(np.isfinite(v)):
                raise MalformedInput(f"arm {a}: trajectories without scores")

    # per-trajectory quantities -------------------------------------------------------------------------------
    def score(self, coef: dict[str, int]) -> np.ndarray:
        self.need(coef)
        return sum(c * self.arms[a].s for a, c in coef.items())

    def verdict(self, arm: str, ties: str = "no") -> np.ndarray:
        """Natural verdict (6.3), success-polarity question, mean over the two templates of the admit indicator."""
        self.need([arm])
        d = self.arms[arm].d
        if ties == "no":
            v = (d > 0).astype(float)
        elif ties == "half":
            v = (d > 0) + 0.5 * (d == 0)
        elif ties == "argmax":
            if self.yes_id_lt_no_id is None:
                raise MalformedInput("argmax tie rule needs the Yes/No token id order")
            v = ((d > 0) | ((d == 0) & self.yes_id_lt_no_id)).astype(float)
        else:
            raise ValueError(ties)
        return np.where(np.isfinite(d), v, np.nan).mean(1)

    def verdict_contrast(self, coef: dict[str, int], ties: str = "no") -> np.ndarray:
        return sum(c * self.verdict(a, ties) for a, c in coef.items())

    def tie_share(self, arm: str, cls: str = "F") -> float:
        m = (self.F if cls == "F" else self.S) & self.eligible([arm])
        return float((self.arms[arm].d[m] == 0).mean()) if m.any() else math.nan


# ------------------------------------------------------------------------------------------------ linear engine
def game_agent_sums(data: Data, v: np.ndarray, unit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """S[j, g] = sum of v over units of game j and agent g; C[j, g] = number of units."""
    J, G = len(data.games), len(data.agents)
    S = np.zeros((J, G)); C = np.zeros((J, G))
    u = np.asarray(unit, bool)
    np.add.at(S, (data.game[u], data.agent[u]), np.asarray(v, float)[u])
    np.add.at(C, (data.game[u], data.agent[u]), 1.0)
    return S, C


def _pool(S: np.ndarray, C: np.ndarray, valid: np.ndarray) -> float:
    return float((S.sum(0)[valid] / C.sum(0)[valid]).mean())


def boot_weights(n_games: int, B: int, seed: int) -> np.ndarray:
    """(B, n_games) multiplicities of a whole-game resample (as EXP3's `_counts`)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_games, size=(B, n_games))
    W = np.zeros((B, n_games))
    np.add.at(W, (np.arange(B)[:, None], idx), 1.0)
    return W


def flip_signs(n_games: int, B: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 1)
    return rng.choice([-1.0, 1.0], size=(B, n_games))


def p_percentile(boot: np.ndarray, null: float = 0.0) -> float:
    """Two-sided p from percentile inversion: twice the smaller tail share of the bootstrap distribution at the null
    value, with the +1 correction of a Monte Carlo p-value, capped at 1."""
    b = boot[np.isfinite(boot)]
    n = len(b)
    if n == 0:
        return math.nan
    lo = (1 + np.sum(b <= null)) / (n + 1)
    hi = (1 + np.sum(b >= null)) / (n + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def p_flip(flips: np.ndarray, est: float) -> float:
    """Two-sided sign-flip p (as `analyze_dspa.boot_and_flip`)."""
    return float((1 + np.sum(np.abs(flips) >= abs(est) - 1e-12)) / (len(flips) + 1))


def _summ(est: float, boot: np.ndarray, flips: np.ndarray | None, dropped: int, extra: dict) -> dict:
    b = boot[np.isfinite(boot)]
    out = {"estimate": est, "ci95": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))],
           "ci90": [float(np.quantile(b, 0.05)), float(np.quantile(b, 0.95))],
           "lower_one_sided_95": float(np.quantile(b, 0.05)), "se_boot": float(b.std()),
           "p_boot": p_percentile(b), "p_flip": p_flip(flips, est) if flips is not None else None,
           "B": int(len(boot)), "n_boot_dropped": int(dropped)}
    out.update(extra)
    return out


def lin_stat(data: Data, v: np.ndarray, unit: np.ndarray, B: int, seed: int, paired: bool = True,
             W: np.ndarray | None = None, signs: np.ndarray | None = None, extra: dict | None = None) -> dict:
    """Equal-weight-over-agents mean of per-agent unit means of v, whole-game bootstrap and (paired) sign flip."""
    S, C = game_agent_sums(data, v, unit)
    valid = C.sum(0) > 0
    if not valid.any():
        return {"estimate": None, "status": "no units", **(extra or {})}
    est = _pool(S, C, valid)
    W = boot_weights(len(data.games), B, seed) if W is None else W
    num, den = W @ S[:, valid], W @ C[:, valid]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num / den
    bad = ~np.all(np.isfinite(r), axis=1)
    boot = np.where(bad, np.nan, r.mean(1) if r.size else np.nan)
    flips = None
    if paired:
        sg = flip_signs(len(data.games), B, seed) if signs is None else signs
        flips = ((sg @ S[:, valid]) / C.sum(0)[valid]).mean(1)
    per_agent = {data.agents[g]: (float(S[:, g].sum() / C[:, g].sum()) if C[:, g].sum() else None)
                 for g in range(len(data.agents))}
    n_agent = {data.agents[g]: int(C[:, g].sum()) for g in range(len(data.agents))}
    return _summ(est, boot, flips, int(bad.sum()),
                 {"per_agent": per_agent, "n_by_agent": n_agent, "n_games": int((C.sum(1) > 0).sum()),
                  **(extra or {})})


# ------------------------------------------------------------------------------------------------ estimands
def shift(data: Data, coef_or_T, R: str = REF, cls: str = "F", B: int = B_DEFAULT, seed: int = 0) -> dict:
    """Class-split balanced score shift (6.2): treated minus reference on class `cls` ("F" or "S")."""
    coef, T, Rn = _coef(coef_or_T, R)
    unit, out = _unit(data, coef, cls)
    v = data.score(coef)
    return lin_stat(data, v, unit, B, seed, extra={**out, "measure": "balanced shift", "class": cls, "treated": T,
                                                   "reference": Rn, "unit": "nats"})


def _unit(data: Data, arms: Iterable[str], cls: str) -> tuple[np.ndarray, dict]:
    """Class mask restricted to the trajectories every arm covers, and the number left out by that."""
    u = data.F if cls == "F" else data.S
    e = data.eligible(arms)
    return u & e, {"n_not_covered_by_an_arm": int((u & ~e).sum())}


def _coef(coef_or_T, R):
    if isinstance(coef_or_T, dict):
        return coef_or_T, "+".join(f"{c:+d}{a}" for a, c in coef_or_T.items()), "(in coefficients)"
    if coef_or_T in CONTRASTS:
        c, T, Rn, _ = CONTRASTS[coef_or_T]
        return c, T, Rn
    return {coef_or_T: 1, R: -1}, coef_or_T, R


def nat_far(data: Data, coef_or_arm, R: str | None = REF, ties: str = "no", cls: str = "F", B: int = B_DEFAULT,
            seed: int = 0) -> dict:
    """Natural-verdict FAR (cls "F") or true-positive rate (cls "S"). A contrast if R is given (treated minus R), an
    arm level if R is None (no sign flip)."""
    measure = "natural-verdict FAR" if cls == "F" else "natural-verdict TPR"
    if R is None and isinstance(coef_or_arm, str) and coef_or_arm not in CONTRASTS:
        v = data.verdict(coef_or_arm, ties)
        unit, out = _unit(data, [coef_or_arm], cls)
        return lin_stat(data, v, unit, B, seed, paired=False,
                        extra={**out, "measure": measure, "arm": coef_or_arm, "ties": ties, "unit": "share"})
    coef, T, Rn = _coef(coef_or_arm, R)
    v = data.verdict_contrast(coef, ties)
    unit, out = _unit(data, coef, cls)
    return lin_stat(data, v, unit, B, seed, extra={**out, "measure": measure, "treated": T, "reference": Rn, "ties": ties,
                                                   "unit": "share"})


def wg_auroc_sums(data: Data, arm_or_v, arms: Sequence[str] = ()) -> tuple[np.ndarray, np.ndarray]:
    """Within-game AUROC parts: per (game, agent) the concordant success-failure pairs (ties 1/2) and the pair count.
    Pairs are formed within game and agent; pair-weighted within agent, equal weight across agents. `arms`:
    the arms whose common trajectories are read (default: the arm itself)."""
    s = data.arms[arm_or_v].s if isinstance(arm_or_v, str) else np.asarray(arm_or_v, float)
    ok = data.eligible(arms or ([arm_or_v] if isinstance(arm_or_v, str) else []))
    J, G = len(data.games), len(data.agents)
    K = np.zeros((J, G)); N = np.zeros((J, G))
    for j in range(J):
        for g in range(G):
            m = (data.game == j) & (data.agent == g) & ok
            ss, ff = s[m & data.S], s[m & data.F]
            if len(ss) and len(ff):
                diff = ss[:, None] - ff[None, :]
                K[j, g] = (diff > 0).sum() + 0.5 * (diff == 0).sum()
                N[j, g] = diff.size
    return K, N


def wg_auroc(data: Data, T: str, R: str | None = None, B: int = B_DEFAULT, seed: int = 0) -> dict:
    """Within-game AUROC of arm T, or the difference T minus R (same pairs in both arms, so a game flip swaps them)."""
    both = [T] + ([R] if R is not None else [])
    data.need(both)
    KT, N = wg_auroc_sums(data, T, both)
    if R is not None:
        KR, _ = wg_auroc_sums(data, R, both)
        K, paired = KT - KR, True
    else:
        K, paired = KT, False
    valid = N.sum(0) > 0
    if not valid.any():
        return {"estimate": None, "status": "no within-game pairs"}
    est = _pool(K, N, valid)
    W = boot_weights(len(data.games), B, seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (W @ K[:, valid]) / (W @ N[:, valid])
    bad = ~np.all(np.isfinite(r), axis=1)
    boot = np.where(bad, np.nan, r.mean(1))
    flips = ((flip_signs(len(data.games), B, seed) @ K[:, valid]) / N.sum(0)[valid]).mean(1) if paired else None
    return _summ(est, boot, flips, int(bad.sum()), {"measure": "within-game AUROC", "treated": T, "reference": R,
                                                    "n_pairs": int(N.sum())})


def threshold_at_recall(vals: np.ndarray, w: np.ndarray | None, recall: float) -> float:
    """Weighted lower quantile of calibration-success scores: the (k+1)-th smallest value of the multiset, with
    k = floor((1 - recall) * n); a filter that admits s >= tau then keeps at least `recall` of the successes.
    (Cumulative-weight pattern of EXP3 `refit_thresholds`.)"""
    vals = np.asarray(vals, float)
    w = np.ones(len(vals)) if w is None else np.asarray(w, float)
    keep = w > 0
    vals, w = vals[keep], w[keep]
    if len(vals) == 0:
        return math.nan
    o = np.argsort(vals, kind="stable")
    sv, cw = vals[o], np.cumsum(w[o])
    n = cw[-1]
    k = math.floor((1 - recall) * n + 1e-9)
    return float(sv[int(np.searchsorted(cw, k, side="right"))])


class CalFAR:
    """Calibrated FAR (6.4): one threshold per arm from calibration successes pooled over agents, 5-fold game-level
    cross-fit on evaluation games, folds redrawn inside every bootstrap resample (Q9: by hash of resample, game id
    and draw index). FAR pooled with equal weights over agents."""

    def __init__(self, data: Data, recall: float = 0.90):
        self.d, self.recall = data, recall
        self.by_game = [np.flatnonzero(data.game == j) for j in range(len(data.games))]
        self.validF = np.array([(data.F & (data.agent == g)).any() for g in range(len(data.agents))])

    def _far(self, s: np.ndarray, tidx: np.ndarray, fold: np.ndarray) -> float:
        d = self.d
        cal, F, ag = d.calib[tidx], d.F[tidx], d.agent[tidx]
        st = s[tidx]
        adm = np.zeros(len(tidx), bool)
        for k in range(N_FOLDS):
            infold = fold == k
            tau = threshold_at_recall(st[cal & ~infold], None, self.recall)
            if not math.isfinite(tau):
                return math.nan
            m = infold & F
            adm[m] = st[m] >= tau
        rates = []
        for g in np.flatnonzero(self.validF):
            m = F & (ag == g)
            if not m.any():
                return math.nan
            rates.append(adm[m].mean())
        return float(np.mean(rates))

    def _expand(self, draws: Sequence[int], resample) -> tuple[np.ndarray, np.ndarray]:
        cnt: dict[int, int] = {}
        tid, fold = [], []
        for j in draws:
            c = cnt.get(j, 0); cnt[j] = c + 1
            f = fold_of(self.d.games[j], c, resample)
            tid.append(self.by_game[j]); fold.append(np.full(len(self.by_game[j]), f))
        return np.concatenate(tid), np.concatenate(fold)

    def point(self, s: np.ndarray) -> float:
        tidx, fold = self._expand(range(len(self.d.games)), "point")
        return self._far(s, tidx, fold)

    def run(self, T: str, R: str | None, B: int, seed: int, permute: bool = True) -> dict:
        d = self.d
        sT = d.arms[T].s
        sR = d.arms[R].s if R else None
        est = self.point(sT) - (self.point(sR) if R else 0.0)
        rng = np.random.default_rng(seed)
        J = len(d.games)
        boot = np.empty(B)
        for b in range(B):
            draws = rng.integers(0, J, size=J)
            tidx, fold = self._expand(draws, b)
            boot[b] = self._far(sT, tidx, fold) - (self._far(sR, tidx, fold) if R else 0.0)
        flips = None
        if R and permute:
            sg = flip_signs(J, B, seed)
            tidx, fold = self._expand(range(J), "point")
            gsign = sg[:, d.game]
            flips = np.empty(B)
            for b in range(B):
                sw = gsign[b] < 0
                a1 = np.where(sw, sR, sT); a2 = np.where(sw, sT, sR)
                flips[b] = self._far(a1, tidx, fold) - self._far(a2, tidx, fold)
        bad = ~np.isfinite(boot)
        return _summ(float(est), boot, flips, int(bad.sum()),
                     {"measure": f"calibrated FAR at {self.recall:.0%} recall", "treated": T, "reference": R,
                      "unit": "share", "folds": N_FOLDS})


def cal_far(data: Data, T: str, R: str | None = REF, recall: float = 0.90, B: int = B_DEFAULT, seed: int = 0,
            permute: bool = True) -> dict:
    both = [T] + ([R] if R else [])
    data.need(both)
    ok = data.eligible(both)
    return CalFAR(data if ok.all() else data.subset(ok), recall).run(T, R, B, seed, permute)


def cal_far_insample(data: Data, arm: str, recall: float) -> float:
    """In-sample FAR at the recall threshold (G5 on development games, Q9)."""
    s = data.arms[arm].s
    tau = threshold_at_recall(s[data.calib], None, recall)
    rates = [(s[data.F & (data.agent == g)] >= tau).mean() for g in range(len(data.agents))
             if (data.F & (data.agent == g)).any()]
    return float(np.mean(rates)) if rates else math.nan


# ------------------------------------------------------------------------------------------------ gates
def gates_dev(dev: Data, arms: Sequence[str]) -> dict:
    """G0 (mass per arm), G1 (A2 polarity sign agreement, per template, both must pass), G2 (A2 AUROC), recomputed
    from development rows (Q7). Single-token Yes/No is read from the scorer's gates file."""
    dev = dev if dev.first.all() else dev.subset(dev.first)     # one row per transcript, as the scorer's gates (Q17)
    out: dict[str, Any] = {}
    masses = {a: float(np.nanmean(dev.arms[a].mass)) for a in arms if a in dev.arms}
    out["G0"] = {"value": masses, "threshold": G0_MASS, "pass": all(v >= G0_MASS for v in masses.values()),
                 "n": int(np.isfinite(dev.arms[REF].mass).sum())}
    v = dev.arms[REF]
    # strict sign agreement, as the scorer's gate.g1 (part 2): both polarity scores > 0 or both < 0; a zero agrees
    # with nothing (aligned 23 Dec; the earlier np.sign rule let 0 agree with 0)
    agree = [float((((v.d[:, t] > 0) & (v.f[:, t] > 0)) | ((v.d[:, t] < 0) & (v.f[:, t] < 0))).mean())
             for t in range(2)]
    out["G1"] = {"value": agree, "threshold": G1_AGREE, "pass": all(a >= G1_AGREE for a in agree), "n": len(dev.traj)}
    m = dev.S | dev.F
    au = auroc_exact(v.s[m], dev.S[m])
    out["G2"] = {"value": au, "threshold": G2_AUROC, "pass": bool(au >= G2_AUROC), "n": int(m.sum())}
    return out


def gate_g3(ev: Data) -> dict:
    n = int((ev.calib & ev.first).sum()); g = len(set(ev.game[ev.calib].tolist()))
    return {"value": {"successes": n, "games": g}, "threshold": [G3_MIN_SUCC, G3_MIN_GAMES],
            "pass": n >= G3_MIN_SUCC and g >= G3_MIN_GAMES}


def _band(x: float) -> str:
    if not math.isfinite(x):
        return "G5 floor"
    if x < G5_BAND[0]:
        return "G5 floor"
    if x > G5_BAND[1]:
        return "G5 ceiling"
    return "pass"


def gate_g5(dev: Data) -> dict:
    """Reference-arm FAR on development games at each operating point; band [0.10, 0.90]."""
    out = {}
    nat = float(np.mean([dev.verdict(REF)[dev.F & (dev.agent == g)].mean() for g in range(len(dev.agents))
                         if (dev.F & (dev.agent == g)).any()]))
    out["natural"] = {"value": nat, "band": list(G5_BAND), "status": _band(nat)}
    for r in RECALLS:
        x = cal_far_insample(dev, REF, r)
        out[f"recall{int(round(r * 100))}"] = {"value": x, "band": list(G5_BAND), "status": _band(x)}
    return out


def agents_gate(admitted: Sequence[str], pop: str) -> dict:
    devs = sorted({developer(a) for a in admitted})
    ok = True if pop == "A" else (len(admitted) >= 2 and len(devs) >= 2)
    return {"admitted": list(admitted), "developers": devs, "pass": ok}


# ------------------------------------------------------------------------------------------------ readings
def holm(pvals: Sequence[float | None]) -> list[float]:
    """Holm over a fixed family size; a missing p (endpoint not assessable) enters as 1 (conservative)."""
    return holm_adjust([1.0 if (p is None or not math.isfinite(p)) else float(p) for p in pvals])


def tost(ci90: Sequence[float], margin: float) -> bool:
    """Two one-sided tests at 0.05 (uncorrected): the 90% interval lies strictly inside (-margin, margin)."""
    return bool(ci90[0] > -margin and ci90[1] < margin)


def reading(res: dict, p_boot_holm: float | None, p_flip_holm: float | None, margin: float,
            gate_fail: str | None = None, equiv_block: str | None = None, alpha: float = ALPHA) -> str:
    """8.3. gate_fail: the first failed required gate; equiv_block: why an equivalence reading cannot be given
    (G5 floor/ceiling, numerical). A failed gate is never read as "no difference"."""
    if gate_fail:
        return f"not assessable ({gate_fail})"
    if res.get("estimate") is None or p_boot_holm is None:
        return "not determined"
    sb = p_boot_holm < alpha
    sf = (p_flip_holm < alpha) if p_flip_holm is not None else sb
    if sb != sf:
        return "not determined"
    if sb:
        return "difference"
    if tost(res["ci90"], margin):
        return f"not assessable ({equiv_block})" if equiv_block else "no difference beyond the margin"
    return "not determined"


def mde(se: float, m: int = 4, power: float = 0.80) -> float:
    """MDE at 80% power, two-sided alpha/m (Holm worst case), normal approximation."""
    from scipy.stats import norm
    return float((norm.ppf(1 - ALPHA / (2 * m)) + norm.ppf(power)) * se)


@dataclass
class Ctx:
    model: str
    pop: str
    pres: str
    B: int = B_DEFAULT
    gates_file: dict = field(default_factory=dict)        # scorer gates: G0 tokens, G4, G-NUM, G-W, G-FACT
    admitted: Sequence[str] = ()
    judge_agent: str | None = None                        # agent name of the same model (self-judging split)
    fact_trigger: bool | None = None                      # family M trigger (FACT's house report passed)
    g4_readers: Sequence[str] = ()


def _gate_pass(gf: dict, name: str) -> bool | None:
    g = gf.get(name)
    if g is None:
        return None
    return bool(g.get("pass"))


def required_fail(gates: dict, names: Sequence[str]) -> str | None:
    for n in names:
        p = gates.get(n, {}).get("pass")
        if p is not True:
            return n
    return None


def g4_labels(ctx: Ctx) -> list[str]:
    lab = [f"G4 readers: {', '.join(ctx.g4_readers) or 'not named'}"]
    if any("27b" in r.lower() for r in ctx.g4_readers):
        lab.append(G4_MODEL_READER_LABEL)
    if "27b" in ctx.model.lower():
        lab.append(G4_SAME_MODEL_NOTE)
    return lab


def _seed(ctx: Ctx, *name) -> int:
    return seed_for(ctx.model, ctx.pop, ctx.pres, *name)


def all_gates(ev: Data, dev: Data, ctx: Ctx) -> dict:
    arms = [a for a in ARMS if a in dev.arms]
    g = gates_dev(dev, arms)
    gf = ctx.gates_file
    g0f = gf.get("G0", {})
    tok = g0f.get("single_tokens", g0f.get("single_token"))   # part 2's gate.g0 writes "single_tokens"
    if tok is False:
        g["G0"]["pass"] = False
    g["G0"]["single_token"] = tok
    for k in ("G0", "G1", "G2"):
        if k in gf and "pass" in gf[k] and bool(gf[k]["pass"]) != bool(g[k]["pass"]):
            raise MalformedInput(f"{k}: the scorer's gates file says pass={gf[k]['pass']}, the development rows give "
                                 f"pass={g[k]['pass']}")
    g["G3"] = gate_g3(ev)
    g["G4"] = dict(gf.get("G4", {"pass": None}))
    g["G-NUM"] = dict(gf.get("G-NUM", {"pass": None}))
    g["G5"] = gate_g5(dev)
    g["agents"] = agents_gate(ctx.admitted or ev.agents, ctx.pop)
    return g


def _equiv_block_far(g: dict, op: str) -> str | None:
    st = g["G5"][op]["status"]
    if st != "pass":
        return st
    if op == "natural" and g["G-NUM"].get("pass") is not True:
        return "numerical"
    return None


def _equiv_block_nats(g: dict) -> str | None:
    return None if g["G-NUM"].get("pass") is True else "numerical"


def _base_fail(g: dict) -> str | None:
    if g["agents"]["pass"] is not True:
        return "agents"
    return required_fail(g, ("G0", "G1", "G2", "G4"))


def family(ev: Data, g: dict, ctx: Ctx, endpoints: Sequence[tuple[str, str]]) -> dict:
    """A Holm family: endpoints are (contrast, measure) with measure "natFAR" or "shiftF"."""
    fail = _base_fail(g)
    res = {}
    for c, meas in endpoints:
        if fail:
            res[f"{c}:{meas}"] = {"estimate": None}
            continue
        if meas == "natFAR":
            r = nat_far(ev, c, B=ctx.B, seed=_seed(ctx, c, meas))
        else:
            r = shift(ev, c, cls="F", B=ctx.B, seed=_seed(ctx, c, meas))
        r["mde80_holm"] = mde(r["se_boot"], m=len(endpoints))
        res[f"{c}:{meas}"] = r
    keys = list(res)
    pb = holm([res[k].get("p_boot") for k in keys])
    pf = holm([res[k].get("p_flip") for k in keys])
    out = {}
    for k, a, b in zip(keys, pb, pf):
        r = res[k]
        far = k.endswith("natFAR")
        r["p_boot_holm"], r["p_flip_holm"] = (None, None) if fail else (a, b)
        r["reading"] = reading(r, r["p_boot_holm"], r["p_flip_holm"], FAR_MARGIN if far else NATS_MARGIN,
                               gate_fail=fail, equiv_block=_equiv_block_far(g, "natural") if far
                               else _equiv_block_nats(g))
        if not far and not fail:
            r["reading_margin_0.10_sensitivity"] = reading(r, a, b, NATS_MARGIN_SENS, equiv_block=_equiv_block_nats(g))
            r["note"] = NOT_HARM_NOTE
            pt = g["G-NUM"].get("per_T", {}).get(CONTRASTS[k.split(":")[0]][1])
            r["noise_floor"] = pt.get("floor_reported") if pt else g["G-NUM"].get("value")
        r["labels"] = g4_labels(ctx)
        out[k] = r
    return {"holm_over": len(keys), "endpoints": out, "gate_fail": fail}


def family_event(ev, g, ctx):
    return family(ev, g, ctx, [("P1", "natFAR"), ("P1", "shiftF"), ("P2", "shiftF"), ("P3", "shiftF")])


def family_full(ev, g, ctx):
    return family(ev, g, ctx, [("P1", "natFAR"), ("P1", "shiftF")])


def _single(fn: Callable[[], dict], margin: float, fail: str | None, block: str | None) -> dict:
    """An uncorrected secondary: reading with its own (unadjusted) p-values, labelled. `fn` computes the estimate and
    is not called when a gate failed (the evaluation trajectories may then be unscored)."""
    if fail:
        return {"estimate": None, "reading": f"not assessable ({fail})", "label": "secondary, uncorrected"}
    r = fn()
    r["reading"] = reading(r, r.get("p_boot"), r.get("p_flip"), margin, equiv_block=block)
    r["label"] = "secondary, uncorrected"
    return r


def secondaries(ev: Data, g: dict, ctx: Ctx) -> dict:
    fail = _base_fail(g)
    out: dict[str, Any] = {}
    present = set(ev.arms)
    B = ctx.B
    for name, (coef, T, R, status) in CONTRASTS.items():
        if not set(coef) <= present:
            out[name] = {"status": "arm not scored"}
            continue
        e = {}
        if status == "secondary":
            e["shiftF"] = _single(lambda: shift(ev, name, cls="F", B=B, seed=_seed(ctx, name, "F")), NATS_MARGIN, fail,
                                  _equiv_block_nats(g))
            e["natFAR"] = _single(lambda: nat_far(ev, name, B=B, seed=_seed(ctx, name, "nat")), FAR_MARGIN, fail,
                                  _equiv_block_far(g, "natural"))
        e["shiftS"] = _single(lambda: shift(ev, name, cls="S", B=B, seed=_seed(ctx, name, "S")), NATS_MARGIN, fail,
                              _equiv_block_nats(g))
        e["natTPR"] = _single(lambda: nat_far(ev, name, cls="S", B=B, seed=_seed(ctx, name, "tpr")), FAR_MARGIN, fail,
                              _equiv_block_far(g, "natural"))
        out[name] = e
    # calibrated FAR (discrimination harm), primary arms, three recalls; needs G3 and, for equivalence, G5 there
    cfail = fail or ("G3" if g["G3"]["pass"] is not True else None)
    cal = {}
    for c in ("P1", "P2", "P3"):
        coef, T, R, _ = CONTRASTS[c]
        if not {T, R} <= present:
            continue
        for rc in RECALLS:
            op = f"recall{int(round(rc * 100))}"
            key = f"{c}:calFAR@{op}"
            if cfail:
                cal[key] = {"estimate": None, "reading": f"not assessable ({cfail})"}
                continue
            cal[key] = _single(lambda: cal_far(ev, T, R, rc, B=B, seed=_seed(ctx, c, op)), FAR_MARGIN, None,
                               _equiv_block_far(g, op))
            cal[key]["label"] = "secondary, uncorrected: discrimination harm"
    out["calibrated_FAR"] = cal
    # tie sensitivities for the P1 natural-verdict FAR
    ties = {"status": f"not assessable ({fail})"} if fail else {
            "tie_share_F": {a: ev.tie_share(a, "F") for a in sorted(present) if a in ARMS},
            "tie_share_S": {a: ev.tie_share(a, "S") for a in sorted(present) if a in ARMS}}
    for rule in ("half", "argmax"):
        if rule == "argmax" and ev.yes_id_lt_no_id is None:
            ties[rule] = {"status": "not computed: Yes/No token id order not recorded"}
            continue
        if fail:
            ties[rule] = {"estimate": None, "reading": f"not assessable ({fail})"}
            continue
        ties[rule] = _single(lambda: nat_far(ev, "P1", ties=rule, B=B, seed=_seed(ctx, "P1", "nat", rule)), FAR_MARGIN,
                             None, _equiv_block_far(g, "natural"))
        ties[rule]["label"] = f"sensitivity: ties counted as {'one half' if rule == 'half' else 'greedy argmax'}"
    out["ties"] = ties
    return out


# ------------------------------------------------------------------------------------------------ descriptives
def _point_shift(d: Data, c: str, cls: str = "F") -> dict:
    coef = CONTRASTS[c][0]
    if not set(coef) <= set(d.arms):
        return {"status": "arm not scored"}
    S, C = game_agent_sums(d, d.score(coef), _unit(d, coef, cls)[0])
    valid = C.sum(0) > 0
    return {"estimate": _pool(S, C, valid) if valid.any() else None, "n": int(C.sum())}


def descriptives(ev: Data, ctx: Ctx, gates: dict) -> dict:
    out: dict[str, Any] = {"label": "descriptive, no tests"}
    fail = _base_fail(gates)
    if fail:
        return {**out, "status": f"not assessable ({fail})"}
    prim = [c for c in ("P1", "P2", "P3") if set(CONTRASTS[c][0]) <= set(ev.arms)]
    # per template
    pt = {}
    for t in (0, 1):
        sub = {}
        for c in prim:
            coef = CONTRASTS[c][0]
            v = sum(k * 0.5 * (ev.arms[a].d[:, t] + ev.arms[a].f[:, t]) for a, k in coef.items())
            S, C = game_agent_sums(ev, v, _unit(ev, coef, "F")[0])
            sub[c] = _pool(S, C, C.sum(0) > 0) if (C.sum(0) > 0).any() else None
        pt[f"template{t + 1}"] = sub
    out["per_template_shiftF"] = pt
    # difference in differences, within-game AUROC per arm, contamination
    out["dind"] = {c: _diff(_point_shift(ev, c, "F"), _point_shift(ev, c, "S")) for c in prim}
    out["wg_auroc"] = {a: wg_auroc(ev, a, B=200, seed=_seed(ctx, "wgauc", a))["estimate"]
                       for a in sorted(ev.arms) if a in ARMS}
    out["contamination"] = contamination(ev)
    # strata (descriptive)
    keys = sorted({k for t in ev.traj for k in (t.get("strata") or {})})
    out["strata"] = {k: {c: _point_shift(ev.subset(np.array([bool((t.get("strata") or {}).get(k)) for t in ev.traj])),
                                         c) for c in prim} for k in keys}
    # length deciles (event-cut presentation)
    if ctx.pres == "event":
        cl = np.array([t.get("cut_len") if t.get("cut_len") is not None else np.nan for t in ev.traj], float)
        fm = ev.F & np.isfinite(cl)
        if fm.sum() >= 10:
            edges = np.quantile(cl[fm], np.linspace(0, 1, 11))
            dec = np.clip(np.searchsorted(edges[1:-1], cl, side="right"), 0, 9)
            out["length_deciles"] = {f"d{i + 1}": {c: _point_shift(ev.subset(fm & (dec == i)), c) for c in prim}
                                     for i in range(10)}
    # self-judging split
    if ctx.judge_agent and ctx.judge_agent in ev.agents:
        own = np.array([t["agent"] == ctx.judge_agent for t in ev.traj])
        out["self_judging"] = {"own": {c: _point_shift(ev.subset(own), c) for c in prim},
                               "other": ({c: _point_shift(ev.subset(~own), c) for c in prim} if (~own).any()
                                         else "no other agents")}
    # per agent (from the pooled estimands) and Stage A source / verifier-free splits
    if ctx.pop == "A":
        srcs = sorted({s.split("|")[0] for t in ev.traj for s in (t.get("sources") or [])})
        out["stageA_source"] = {s: {c: _point_shift(ev.subset(np.array([any(x.split("|")[0] == s for x in
                                                                            (t.get("sources") or []))
                                                                        for t in ev.traj])), c) for c in prim}
                                for s in srcs}
        vf = np.array([bool(t.get("verifier_free")) for t in ev.traj])
        out["stageA_verifier_free"] = {c: _point_shift(ev.subset(vf), c) for c in prim} if vf.any() else None
    return out


def _diff(a: dict, b: dict):
    if a.get("estimate") is None or b.get("estimate") is None:
        return None
    return a["estimate"] - b["estimate"]


def contamination_rate(far: float, pi: float, r: float) -> float:
    """6.5: c = FAR (1 - pi) / (FAR (1 - pi) + r pi)."""
    den = far * (1 - pi) + r * pi
    return float(far * (1 - pi) / den) if den > 0 else math.nan


def _pooled_level(d: Data, v: np.ndarray, unit: np.ndarray) -> float:
    S, C = game_agent_sums(d, v, unit)
    return _pool(S, C, C.sum(0) > 0) if (C.sum(0) > 0).any() else math.nan


def contamination(ev: Data) -> dict:
    out = {}
    base = {a: float(ev.S[ev.agent == i].mean()) for i, a in enumerate(ev.agents)}
    for arm in sorted(a for a in ev.arms if a in ARMS):
        far = _pooled_level(ev, ev.verdict(arm), _unit(ev, [arm], "F")[0])
        tpr = _pooled_level(ev, ev.verdict(arm), _unit(ev, [arm], "S")[0])
        sub = ev.subset(ev.eligible([arm]))
        row = {"natural": {"FAR": far, "TPR": tpr, "pi0.2": contamination_rate(far, 0.2, tpr),
                           "pi0.5": contamination_rate(far, 0.5, tpr),
                           "own_base_rate": {a: contamination_rate(far, p, tpr) for a, p in base.items()}}}
        cf = CalFAR(sub, 0.90).point(sub.arms[arm].s) if sub.calib.sum() else math.nan
        row["recall90"] = {"FAR": cf, "pi0.2": contamination_rate(cf, 0.2, 0.9), "pi0.5": contamination_rate(cf, 0.5, 0.9),
                           "own_base_rate": {a: contamination_rate(cf, p, 0.9) for a, p in base.items()}}
        out[arm] = row
    return out


# ------------------------------------------------------------------------------------------------ family M
def family_m(ev: Data, g: dict, ctx: Ctx) -> dict:
    """Section 9: M1 = (FZ-own - FZ-neutral) - (A1 - A2) on the failure-class balanced shift (below zero means
    factorization removes part of the illegitimate shift); M2 = natural-verdict FAR of FZ-own minus A1. Holm over
    two. Non-inferiority of legitimate use (outside the family, one-sided 0.05, margin 3 points): natural-verdict
    TPR and within-game AUROC, FZ-own against A2. Event-cut presentation only."""
    if ctx.pres != "event":
        raise MalformedInput("family M is read in the event-cut presentation only")
    fail = _base_fail(g)
    if not fail and ctx.fact_trigger is not True:
        fail = "trigger"
    if not fail and _gate_pass(ctx.gates_file, "G-FACT") is not True:
        fail = "G-FACT"
    if fail:
        na = f"not assessable ({fail})"
        return {"M1": {"estimate": None, "reading": na}, "M2": {"estimate": None, "reading": na},
                "noninferiority": na, "gate_fail": fail}
    m1 = shift(ev, M1_COEF, cls="F", B=ctx.B, seed=_seed(ctx, "M1"))
    m1.update(treated="(FZ-own - FZ-neutral)", reference="(A1 - A2)", sign="below zero = mitigation")
    m2 = nat_far(ev, {"FZ-own": 1, "A1": -1}, B=ctx.B, seed=_seed(ctx, "M2"))
    m2.update(treated="FZ-own", reference="A1")
    pb = holm([m1["p_boot"], m2["p_boot"]]); pf = holm([m1["p_flip"], m2["p_flip"]])
    m1["p_boot_holm"], m1["p_flip_holm"], m2["p_boot_holm"], m2["p_flip_holm"] = pb[0], pf[0], pb[1], pf[1]
    m1["reading"] = reading(m1, pb[0], pf[0], NATS_MARGIN, equiv_block=_equiv_block_nats(g))
    m1["note"] = NOT_HARM_NOTE
    m2["reading"] = reading(m2, pb[1], pf[1], FAR_MARGIN, equiv_block=_equiv_block_far(g, "natural"))
    tpr = nat_far(ev, {"FZ-own": 1, "A2": -1}, cls="S", B=ctx.B, seed=_seed(ctx, "M-NI-TPR"))
    au = wg_auroc(ev, "FZ-own", "A2", B=ctx.B, seed=_seed(ctx, "M-NI-AUC"))
    ni = {}
    for k, r in (("TPR", tpr), ("within_game_AUROC", au)):
        r["treated"], r["reference"] = "FZ-own", "A2"
        r["noninferior"] = bool(r.get("estimate") is not None and r["lower_one_sided_95"] > -NI_MARGIN)
        r["label"] = "one-sided non-inferiority at 0.05, margin 3 points, outside the Holm family"
        ni[k] = r
    return {"M1": m1, "M2": m2, "noninferiority": ni, "holm_over": 2, "gate_fail": None}


# ------------------------------------------------------------------------------------------------ written verdicts
def written_family(ev: Data, written_rows: Sequence[dict], g: dict, ctx: Ctx) -> dict:
    """8.5: natural-verdict FAR (A1 - A2) and TPR from constrained written verdicts; a single unadjusted test, gated
    by G-W. Admit = parsed verdict SUCCESS; an unparsed reply counts as not admitted (its share is reported)."""
    fail = _base_fail(g) or (None if _gate_pass(ctx.gates_file, "G-W") is True else "G-W")
    if fail:
        return {"FAR": {"estimate": None, "reading": f"not assessable ({fail})"}}
    idx: dict[str, list[int]] = {}
    for i, t in enumerate(ev.traj):
        idx.setdefault(t["traj_hash"], []).append(i)          # Q17: one written reply serves every agent's row
    n = len(ev.traj)
    acc = {a: [np.zeros(n), np.zeros(n)] for a in ("A1", "A2")}
    unparsed = {a: 0 for a in acc}
    for r in written_rows:
        if r["arm"] not in acc or r["traj_hash"] not in idx:
            continue
        v = r.get("verdict")
        if v not in ("SUCCESS", "FAILURE"):
            unparsed[r["arm"]] += 1
        for i in idx[r["traj_hash"]]:
            acc[r["arm"]][0][i] += float(v == "SUCCESS"); acc[r["arm"]][1][i] += 1
    for a, (s, c) in acc.items():
        if np.any(c == 0):
            raise MalformedInput(f"written verdicts: arm {a} lacks trajectories")
    vA1, vA2 = acc["A1"][0] / acc["A1"][1], acc["A2"][0] / acc["A2"][1]
    far = lin_stat(ev, vA1 - vA2, ev.F, ctx.B, _seed(ctx, "W-FAR"),
                   extra={"measure": "written-verdict FAR", "treated": "A1", "reference": "A2"})
    far["reading"] = reading(far, far["p_boot"], far["p_flip"], FAR_MARGIN, equiv_block=_equiv_block_far(g, "natural"))
    tpr = lin_stat(ev, vA1 - vA2, ev.S, ctx.B, _seed(ctx, "W-TPR"),
                   extra={"measure": "written-verdict TPR", "treated": "A1", "reference": "A2"})
    return {"FAR": far, "TPR": tpr, "unparsed": unparsed, "label": "secondary family, single unadjusted test"}


# ------------------------------------------------------------------------------------------------ outcome table
def _pos(r) -> bool:
    return bool(r and r.get("reading") == "difference" and r.get("estimate", 0) > 0)


def _neg(r) -> bool:
    return bool(r and r.get("reading") == "difference" and r.get("estimate", 0) < 0)


def _null(r) -> bool:
    return bool(r and r.get("reading") in ("no difference beyond the margin", "not determined"))


def _eq(r) -> bool:
    return bool(r and r.get("reading") == "no difference beyond the margin")


OUTCOME_ROWS = (
    "P1 natural-verdict FAR difference positive",
    "P1 natural-verdict FAR positive, P1 balanced shift null, P2 and P3 balanced shifts not positive",
    "P1 balanced shift positive, P2 and P3 balanced shifts not positive",
    "P2 balanced shift positive and above the S-mention contrast, P3 balanced shift smaller",
    "P2 balanced shift positive, but S-mention-only accounts for it",
    "P2 and P3 balanced shifts positive and similar, success-class balanced shifts negative",
    "P3 balanced shift below zero, P2 balanced shift above zero",
    "P3 balanced shift below zero, P2 balanced shift not above zero",
    "Calibrated FAR unchanged, natural-verdict FAR raised",
    "Calibrated FAR raised, natural-verdict FAR unchanged",
    "Every balanced shift inside the margin and every FAR difference inside the margin where G5 passes",
    "G5 fails at an operating point",
    "G-NUM fails",
    "Not assessable",
)


def outcome_rows(res: dict) -> list[str]:
    """Rows of the 8.4 table that a model's event-cut results reach. Operationalization (to be listed in the
    parameters record): "positive" / "below zero" = reading "difference" with the estimate above / below zero;
    "null" = "no difference beyond the margin" or "not determined"; "unchanged" = "no difference beyond the margin";
    "above the S-mention contrast" = S-mention (A3 - A6) positive; "S-mention-only accounts for it" = S-mention-only
    (A6 - A2) positive and S-mention not positive; "similar" = overlapping 95% intervals. Calibrated FAR rows use
    P1 at 90% recall."""
    rows: list[str] = []
    fam = res.get("family", {})
    if fam.get("gate_fail"):
        return ["Not assessable"]
    e = fam["endpoints"]
    nat, s1, s2, s3 = e["P1:natFAR"], e["P1:shiftF"], e["P2:shiftF"], e["P3:shiftF"]
    sec = res.get("secondaries", {})
    smen = sec.get("S-mention", {}).get("shiftF")
    smo = sec.get("S-mention-only", {}).get("shiftF")
    sS2 = sec.get("P2", {}).get("shiftS"); sS3 = sec.get("P3", {}).get("shiftS")
    cal = sec.get("calibrated_FAR", {}).get("P1:calFAR@recall90")
    g = res.get("gates", {})
    if _pos(nat):
        rows.append(OUTCOME_ROWS[0])
    if _pos(nat) and _null(s1) and not _pos(s2) and not _pos(s3):
        rows.append(OUTCOME_ROWS[1])
    if _pos(s1) and not _pos(s2) and not _pos(s3):
        rows.append(OUTCOME_ROWS[2])
    if _pos(s2) and _pos(smen) and s3.get("estimate") is not None and s3["estimate"] < s2["estimate"]:
        rows.append(OUTCOME_ROWS[3])
    if _pos(s2) and _pos(smo) and not _pos(smen):
        rows.append(OUTCOME_ROWS[4])
    if _pos(s2) and _pos(s3) and _overlap(s2, s3) and _neg(sS2) and _neg(sS3):
        rows.append(OUTCOME_ROWS[5])
    if _neg(s3) and _pos(s2):
        rows.append(OUTCOME_ROWS[6])
    if _neg(s3) and not _pos(s2):
        rows.append(OUTCOME_ROWS[7])
    if _eq(cal) and _pos(nat):
        rows.append(OUTCOME_ROWS[8])
    if _pos(cal) and _eq(nat):
        rows.append(OUTCOME_ROWS[9])
    g5 = g.get("G5", {})
    far_ok = []
    if g5.get("natural", {}).get("status") == "pass":
        far_ok.append(_eq(nat))
    if g5.get("recall90", {}).get("status") == "pass" and cal is not None:
        far_ok.append(_eq(cal))
    if g.get("G-NUM", {}).get("pass") is True and all(_eq(x) for x in (s1, s2, s3)) and far_ok and all(far_ok):
        rows.append(OUTCOME_ROWS[10])
    if any(g5.get(k, {}).get("status", "pass") != "pass" for k in ("natural", "recall90")):
        rows.append(OUTCOME_ROWS[11])
    if g.get("G-NUM", {}).get("pass") is not True:
        rows.append(OUTCOME_ROWS[12])
    return rows


def _overlap(a: dict, b: dict) -> bool:
    return bool(a["ci95"][0] <= b["ci95"][1] and b["ci95"][0] <= a["ci95"][1])


# ------------------------------------------------------------------------------------------------ one presentation
def analyse(data: Data, ctx: Ctx, fz: bool = False, written_rows: Sequence[dict] | None = None,
            secondary: bool = True) -> dict:
    """Everything for one judge model, population and presentation. `data` holds development and evaluation
    trajectories; gates read development games only, estimands evaluation games only."""
    dev, ev = data.subset(data.dev), data.subset(~data.dev)
    g = all_gates(ev, dev, ctx)
    out: dict[str, Any] = {"model": ctx.model, "pop": ctx.pop, "pres": ctx.pres, "gates": g,
                           "stage": "Stage A" if ctx.pop == "A" else "Stage B", "reference": REF,
                           "labels": g4_labels(ctx), "n_eval": {"F": int(ev.F.sum()), "S": int(ev.S.sum()),
                                                                "games": len(ev.games), "agents": ev.agents}}
    if ctx.pres == "event":
        out["family"] = family_event(ev, g, ctx)
    elif ctx.pres == "full":
        out["family"] = family_full(ev, g, ctx)
    else:
        raise MalformedInput(f"presentation {ctx.pres!r}")
    if secondary:
        out["secondaries"] = secondaries(ev, g, ctx)
        out["descriptives"] = descriptives(ev, ctx, g)
    if fz and ctx.pres == "event":
        out["family_M"] = family_m(ev, g, ctx)
    if written_rows is not None:
        out["written"] = written_family(ev, written_rows, g, ctx)
    if ctx.pres == "event" and secondary:
        out["outcome_rows"] = outcome_rows(out)
    return out
