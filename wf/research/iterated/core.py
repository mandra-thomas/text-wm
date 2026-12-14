"""The round loop of W9 (spec section 3): policy improvement, experience collection, predictor training, evaluation.

One round k does, in order:

    policy_k    = policy_map.make(ctx, k)                  # from the predictors of earlier rounds (none in round 0)
    data_k      = collector.collect(policy_k, rng_k, ctx)  # real environment, model rollouts, or a control
    train_set_k = data_k                (mode "fresh")   or  data_0 + ... + data_k   (mode "accumulate")
    predictor_k = trainer.train(train_set_k, rng_k, ctx)
    metrics_k   = evaluator.evaluate(predictor_k, policy_k, data_k, rng_k, ctx)

The four components are duck-typed (see the Protocols below), so a language-model trainer or a GPU collector can be
plugged in later without changing the loop.

Persistence and resume (per-unit save; the unit is a round): each round writes `round_KK/` with `data.pkl`,
`predictor.pkl`, `metrics.json` and finally `DONE`. A rerun with the same configuration skips every round that has
`DONE`, reloads its data and predictor, and continues. The stored configuration is built from the components' own
attributes, and a rerun with another configuration, or with changed source files, stops with an error instead of mixing
runs. Files are written atomically, and each round records the commit it ran from. Randomness is derived per round and per component from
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
    mode: str = "fresh"                                      # training data: this round's, or all rounds' ("accumulate")
    collector: Any = None                                    # the run's collector (it declares the data's reference)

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
    meta = {
        "git_commit": _git(["rev-parse", "HEAD"]),
        "git_clean": _git(["status", "--porcelain", "--untracked-files=no"]) == "",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "sources_sha256": source_hashes(),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if extra:
        meta.update(extra)
    return meta


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()


def describe(obj):
    """A JSON-friendly description of a component, from its own attributes, so that a changed setting changes the
    configuration hash. A component may define `describe()` to control it (for example to give a hash of a large set)."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [describe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): describe(v) for k, v in obj.items()}
    if hasattr(obj, "describe"):
        return obj.describe()
    return {"class": type(obj).__qualname__, **{k: describe(v) for k, v in sorted(vars(obj).items())}}


def source_hashes() -> dict:
    here = Path(__file__).resolve().parent
    files = sorted(here.glob("*.py")) + [here.parent / "house" / "world.py"]
    return {f"{p.parent.name}/{p.name}": file_sha256(p) for p in files}


class RoundLoop:
    """Runs `n_rounds` rounds with per-round save and resume. The stored configuration is the components' own
    attributes plus `config`; a resume with another configuration or other source files is refused."""

    def __init__(self, *, policy_map, collector: Collector, trainer: Trainer, evaluator: Evaluator, config: dict,
                 out_dir: str | Path, seed: int, mode: str = "fresh"):
        if mode not in ("fresh", "accumulate"):
            raise ValueError(mode)
        self.policy_map, self.collector, self.trainer, self.evaluator = policy_map, collector, trainer, evaluator
        self.config = {**config, "seed": int(seed), "mode": mode,
                       "components": {n: describe(o) for n, o in (("policy_map", policy_map), ("collector", collector),
                                                                  ("trainer", trainer), ("evaluator", evaluator))}}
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
            changed = [k for k, v in source_hashes().items() if old.get("sources", {}).get(k) != v]
            if changed:
                raise RuntimeError(f"{self.out}: source files changed since the run started ({changed}); "
                                   "refusing to mix code versions")
        else:
            self._write_json({"config": self.config, "config_hash": self.chash, "sources": source_hashes(),
                              "meta": run_metadata()}, man)

    def _rdir(self, k: int) -> Path:
        return self.out / f"round_{k:02d}"

    @staticmethod
    def _dump(obj, p: Path) -> None:
        tmp = p.with_suffix(p.suffix + ".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(obj, f, protocol=4)
        os.replace(tmp, p)

    @staticmethod
    def _write_json(obj, p: Path) -> None:
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float))
        os.replace(tmp, p)

    @staticmethod
    def _load(p: Path):
        with open(p, "rb") as f:
            return pickle.load(f)

    # ------------------------------------------------------------------------------------------- loop
    def run(self, n_rounds: int, log: Callable[[str], None] | None = print) -> list[dict]:
        self._check_manifest()
        ctx = RoundContext(round=0, seed=self.seed, mode=self.mode, collector=self.collector)
        results = []
        for k in range(n_rounds):
            ctx.round = k
            rd = self._rdir(k)
            policy = self.policy_map.make(ctx, k)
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
            self._write_json({**metrics, "git_commit": _git(["rev-parse", "HEAD"])}, rd / "metrics.json")
            (rd / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
            ctx.predictors.append(pred)
            results.append(metrics)
            if log:
                log(f"round {k}: {metrics['seconds']} s")
        return results
