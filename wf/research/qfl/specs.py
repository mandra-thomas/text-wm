"""QFL episode specs (design §2): seed-specific ids, partition labels, registered seeds, per-model N.

Mirrors `closed_loop_depdag.build_specs` (episode seed = first 8 hex digits of SHA-256 of "{seed}|{game_id}"),
with ids `qfl_{phase}_{mode[:4]}_d{d}_{ei:03d}`. The load-smoke partition label `load_smoke` is fixed in
`QFL_implementation_clarifications.md` (item 1).
"""
from __future__ import annotations

import hashlib
import json

from wf.research.ds_pa.dep_env import EpisodeSpec, make_episode

SEED_DEV = 31221001
SEED_CONF = 31221002
SEED_ANALYSIS = 31221003
SEED_LOAD = 31221004

PHASES = ("dev", "conf", "load")
PARTITION = {"dev": "dev", "conf": "confirmatory", "load": "load_smoke"}
PHASE_SEED = {"dev": SEED_DEV, "conf": SEED_CONF, "load": SEED_LOAD}
PHASE_ROOT = {"dev": "qfl_dev", "conf": "qfl_conf", "load": "qfl_load"}

N_PER_CELL_DEV = 10      # 60 development episodes
N_PER_CELL_LOAD = 2      # 12 load-smoke episodes
CONF_LIST_PER_CELL = 200  # one confirmatory list; each model takes the first N/6 games per cell
CONF_N = {"qwen3.5-9b": 900, "mistral-7b-v0.3": 540, "qwen3-8b": 1200, "gemma4-31b-it": 180}

MODES = ("explicit", "history_only")
DEPTHS = (2, 3, 4)


def episode_seed(seed: int, game_id: str) -> int:
    return int(hashlib.sha256(f"{seed}|{game_id}".encode()).hexdigest()[:8], 16)


def game_id(phase: str, mode: str, depth: int, ei: int) -> str:
    return f"qfl_{phase}_{mode[:4]}_d{depth}_{ei:03d}"


def qfl_specs(n_per_cell: int, seed: int, phase: str) -> list[EpisodeSpec]:
    if phase not in PHASES:
        raise ValueError(f"unknown QFL phase {phase!r}; expected one of {PHASES}")
    out: list[EpisodeSpec] = []
    for mode in MODES:
        for d in DEPTHS:
            for ei in range(n_per_cell):
                gid = game_id(phase, mode, d, ei)
                out.append(make_episode(episode_seed(seed, gid), gid, PARTITION[phase], d, obs_mode=mode))
    return out


def conf_specs(model: str) -> list[EpisodeSpec]:
    """First CONF_N[model]/6 games per cell of the single confirmatory list built at 200 per cell."""
    n = CONF_N[model]
    if n % 6:
        raise ValueError(f"confirmatory N {n} is not a multiple of 6")
    k = n // 6
    full = qfl_specs(CONF_LIST_PER_CELL, SEED_CONF, "conf")
    return [s for s in full if int(s.game_id.rsplit("_", 1)[1]) < k]


def phase_specs(phase: str, model: str | None = None) -> list[EpisodeSpec]:
    """The frozen spec list of a phase: dev 60, load 12, conf by model."""
    if phase == "dev":
        return qfl_specs(N_PER_CELL_DEV, SEED_DEV, "dev")
    if phase == "load":
        return qfl_specs(N_PER_CELL_LOAD, SEED_LOAD, "load")
    if phase == "conf":
        if model is None:
            raise ValueError("conf specs need a model")
        return conf_specs(model)
    raise ValueError(f"unknown QFL phase {phase!r}")


def spec_hash(sp: EpisodeSpec) -> str:
    """Content hash of an episode (goal, initial inventory, recipe book, depth, mode); as the design-time check."""
    rec = sorted((k, repr(v)) for k, v in sp.recipe_map().items())
    blob = json.dumps([sp.goal_item, sorted(map(str, sp.initial_inv)), str(rec), sp.depth, sp.obs_mode])
    return hashlib.sha256(blob.encode()).hexdigest()
