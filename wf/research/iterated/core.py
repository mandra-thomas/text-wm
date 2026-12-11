"""The round loop of W9 (spec section 3): policy improvement, experience collection, predictor training, evaluation.

One round k does, in order:

    policy_k    = make_policy(predictor_{k-1}, k)          # predictor_{-1} is None (round 0 uses a fixed policy)
    data_k      = collector.collect(policy_k, rng_k, ctx)  # real environment, model rollouts, or a control
    train_set_k = data_k                (mode "fresh")   or  data_0 + ... + data_k   (mode "accumulate")
    predictor_k = trainer.train(train_set_k, rng_k, ctx)
    metrics_k   = evaluator.evaluate(predictor_k, policy_k, data_k, rng_k, ctx)

The four components are duck-typed (see the Protocols below), so a language-model trainer or a GPU collector can be
plugged in later without changing the loop.

Persistence and resume (per-unit save; the unit is a round): each round writes `round_KK/` with `data.pkl`,
`predictor.pkl`, `metrics.json` and finally `DONE`. A rerun with the same configuration skips every round that has
`DONE`, reloads its data and predictor, and continues. A rerun whose configuration hash differs from the stored
`manifest.json` stops with an error instead of mixing runs. Randomness is derived per round and per component from
(seed, round, component), so a resumed run gives exactly the results of an uninterrupted one.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

# component ids for the per-round random streams
RNG_COLLECT, RNG_TRAIN, RNG_EVAL = 1, 2, 3


class Policy(Protocol):
    name: str
    requires_layout: bool          # True if the policy reads the hidden layout (privileged component)

    def act(self, task: int, know: Any, history: list, layout: tuple | None, rng: np.random.Generator) -> tuple[int, str]:
        """Return (action index, chooser label)."""

    def action_prob(self, task: int, know: Any, history: list, ai: int) -> float | np.ndarray:
        """P(choose ai | history, task[, hidden state]): a scalar if it does not depend on the hidden state, else a
        vector over hidden states. Used for exact observational references."""


class Predictor(Protocol):
    def p_success(self, task: int, history: list, query: tuple) -> float:
        """Predicted probability that the take `query` succeeds after `history` under task line `task`."""


class Collector(Protocol):
    name: str

    def collect(self, policy: Policy, rng: np.random.Generator, ctx: "RoundContext") -> list:
        """Return a list of episodes (wf.research.house.world.Episode)."""


class Trainer(Protocol):
    name: str

    def train(self, episodes: list, rng: np.random.Generator, ctx: "RoundContext") -> Predictor:
        ...


class Evaluator(Protocol):
    name: str

    def evaluate(self, predictor: Predictor, policy: Policy, data: list, rng: np.random.Generator,
                 ctx: "RoundContext") -> dict:
        ...


@dataclass
class RoundContext:
    round: int
    seed: int
    data_by_round: list = field(default_factory=list)        # episodes of rounds 0..k-1 (and k once collected)
    predictors: list = field(default_factory=list)           # predictors of rounds 0..k-1
    policies: list = field(default_factory=list)             # policies of rounds 0..k-1 (and k)

    @property
    def previous_predictor(self):
        return self.predictors[-1] if self.predictors else None


def round_rng(seed: int, k: int, component: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(k), int(component), 9])


def _git(args: list[str]) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, timeout=10,
                              cwd=Path(__file__).resolve().parent).stdout.strip()
    except Exception:          # noqa: BLE001 - metadata only
        return ""


def file_sha256(p: str | Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run_metadata(extra: dict | None = None) -> dict:
    """Reproducibility metadata: commit, clean-tree flag, interpreter and package versions, frozen-module hashes."""
    here = Path(__file__).resolve().parent
    house = here.parent / "house" / "world.py"
    meta = {
        "git_commit": _git(["rev-parse", "HEAD"]),
        "git_clean": _git(["status", "--porcelain", "--untracked-files=no"]) == "",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "house_world_sha256": file_sha256(house) if house.exists() else None,
        "iterated_sources_sha256": {p.name: file_sha256(p) for p in sorted(here.glob("*.py"))},
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if extra:
        meta.update(extra)
    return meta


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()


class RoundLoop:
    """Runs `n_rounds` rounds with per-round save and resume. `config` must describe every component (it is hashed and
    stored; a resume with another config is refused)."""

    def __init__(self, *, make_policy: Callable[[Any, int], Policy], collector: Collector, trainer: Trainer,
                 evaluator: Evaluator, config: dict, out_dir: str | Path, seed: int, mode: str = "fresh"):
        if mode not in ("fresh", "accumulate"):
            raise ValueError(mode)
        self.make_policy, self.collector, self.trainer, self.evaluator = make_policy, collector, trainer, evaluator
        self.config = {**config, "seed": int(seed), "mode": mode}
        self.chash = config_hash(self.config)
        self.out = Path(out_dir)
        self.seed, self.mode = int(seed), mode

    # ------------------------------------------------------------------------------------------- persistence
    def _check_manifest(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        man = self.out / "manifest.json"
        if man.exists():
            old = json.loads(man.read_text())
            if old.get("config_hash") != self.chash:
                raise RuntimeError(f"{self.out}: stored config hash {old.get('config_hash')} differs from "
                                   f"{self.chash}; refusing to mix runs")
        else:
            man.write_text(json.dumps({"config": self.config, "config_hash": self.chash,
                                       "meta": run_metadata()}, indent=1, sort_keys=True, default=str))

    def _rdir(self, k: int) -> Path:
        return self.out / f"round_{k:02d}"

    @staticmethod
    def _dump(obj, p: Path) -> None:
        tmp = p.with_suffix(p.suffix + ".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(obj, f, protocol=4)
        os.replace(tmp, p)

    @staticmethod
    def _load(p: Path):
        with open(p, "rb") as f:
            return pickle.load(f)

    # ------------------------------------------------------------------------------------------- loop
    def run(self, n_rounds: int, log: Callable[[str], None] | None = print) -> list[dict]:
        self._check_manifest()
        ctx = RoundContext(round=0, seed=self.seed)
        results = []
        for k in range(n_rounds):
            ctx.round = k
            rd = self._rdir(k)
            policy = self.make_policy(ctx.previous_predictor, k)
            ctx.policies.append(policy)
            if (rd / "DONE").exists():
                data = self._load(rd / "data.pkl")
                pred = self._load(rd / "predictor.pkl")
                metrics = json.loads((rd / "metrics.json").read_text())
                ctx.data_by_round.append(data)
                ctx.predictors.append(pred)
                results.append(metrics)
                if log:
                    log(f"round {k}: done earlier, reloaded")
                continue
            rd.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            data = self.collector.collect(policy, round_rng(self.seed, k, RNG_COLLECT), ctx)
            ctx.data_by_round.append(data)
            train_set = data if self.mode == "fresh" else [e for d in ctx.data_by_round for e in d]
            pred = self.trainer.train(train_set, round_rng(self.seed, k, RNG_TRAIN), ctx)
            metrics = self.evaluator.evaluate(pred, policy, data, round_rng(self.seed, k, RNG_EVAL), ctx)
            metrics = {"round": k, "policy": policy.name, "collector": self.collector.name,
                       "trainer": self.trainer.name, "n_episodes_round": len(data),
                       "n_episodes_train": len(train_set), "seconds": round(time.time() - t0, 2), **metrics}
            self._dump(data, rd / "data.pkl")
            self._dump(pred, rd / "predictor.pkl")
            (rd / "metrics.json").write_text(json.dumps(metrics, indent=1, sort_keys=True, default=float))
            (rd / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
            ctx.predictors.append(pred)
            results.append(metrics)
            if log:
                log(f"round {k}: {metrics['seconds']} s")
        return results
