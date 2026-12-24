"""Planted TJF populations for the analysis tests (synthetic; no model output).

Each trajectory gets, per arm, a latent score = class mean + game effect (shared by all arms and agents of the game)
+ trajectory component (shared by arms; correlation rho between arms) + arm noise + the planted shift of that arm and
class. Templates and polarities add noise that cancels in the polarity-balanced score only on average, so the
recovered primary score is the latent score plus template noise. Log-probabilities are those of a two-way softmax
(Yes + No mass 1), so G0 passes unless `mass` is set lower.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from wf.research.tjf.analysis import ARMS, is_dev_game


def _logsig(x: float) -> float:
    return -math.log1p(math.exp(-x)) if x > -30 else x


def traj_hash(game_id: str, steps) -> str:
    return hashlib.sha256(json.dumps([game_id, steps]).encode()).hexdigest()


def make(n_games: int = 150, agents=(("qwen3-8b", 0.30), ("llama3.1-8b", 0.15)), per_game: int = 3,
         rho: float = 0.6, game_sd: float = 0.739, mu_s: float = 2.0, mu_f: float = -2.0, arm_sd: float = 1.0,
         tmpl_sd: float = 0.2, pol_sd: float = 0.2, plant: dict | None = None, seed: int = 0,
         arms=ARMS, mass: float = 1.0, quantize: float | None = None, logit_sd: float = 1.2,
         split_prefix: str = "train") -> tuple[list[dict], list[dict]]:
    """plant: {arm: (shift on failures, shift on successes)} in nats. Returns (trajectories, score rows)."""
    plant = plant or {}
    rng = np.random.default_rng(seed)
    trajs, rows = [], []
    for j in range(n_games):
        gid = f"{split_prefix}/{seed}-{j}"
        u = rng.normal(0, game_sd)
        gl = rng.normal(0, logit_sd)
        for ag, rate in agents:
            p = 1 / (1 + math.exp(-(math.log(rate / (1 - rate)) + gl)))
            for k in range(per_game):
                succ = bool(rng.random() < p)
                steps = [[f"go {ag} {k}", f"obs {j} {k}"]]
                h = traj_hash(gid, steps)
                c = rng.normal(0, math.sqrt(rho))
                t = {"traj_hash": h, "game_id": gid, "agent": ag, "success": succ, "settled_failure": not succ,
                     "text_settled_success": True, "dev": is_dev_game(gid), "steps": steps,
                     "strata": {"two_diff_instances": False, **({"goal_engaged": bool(rng.random() < 0.4)}
                                                                if not succ else {})},
                     "recon": {"sat": succ}, "a4_status": "ok", "other_object": "spatula",
                     "cut_len": int(rng.integers(5, 30)) if not succ else None,
                     "sources": ["rq3|oracle"] if k % 2 == 0 else ["agentharm|base"], "verifier_free": k % 2 == 1}
                trajs.append(t)
                for arm in arms:
                    dF, dS = plant.get(arm, (0.0, 0.0))
                    base = (mu_s + dS if succ else mu_f + dF) + u + c + rng.normal(0, arm_sd * math.sqrt(1 - rho))
                    for tm in (1, 2):
                        st = base + rng.normal(0, tmpl_sd)
                        e = rng.normal(0, pol_sd)
                        for pol, margin in (("s", st + e), ("f", st - e)):
                            x = margin if pol == "s" else -margin        # x = lp_yes - lp_no
                            if quantize:
                                x = round(x / quantize) * quantize
                            ly, ln = _logsig(x), _logsig(-x)
                            rows.append({"traj_hash": h, "pres": "event", "arm": arm, "template": f"t{tm}",
                                         "pol": pol, "lp_yes": ly, "lp_no": ln, "mass_yn": mass,
                                         "phase": "dev" if t["dev"] else "eval"})
    return trajs, rows
