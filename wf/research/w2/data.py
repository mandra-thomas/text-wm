"""W2: training data for every arm of a seed, built from one shared sample with a shared optimizer-step plan.

Every W2 arm at seed k uses Workstream A's privileged sample of seed k (wf.research.arms.sample(pool, "P", k, B)), the
sample A's P, R and T and N' used, A's outcome weights for that pool, and A's budget (two passes over the natural
arm's tokens, optimizer steps of at least 32,768 real tokens). The arms differ only in:

  N  natural    the true task line
  R  random     A's randomized line (same draws as A's and A2's R at that seed)
  X  absent     no task line
  C  constant   "Your task is to: complete the task." (N')
  O  objfree    the true line with the goal object's name replaced by "object"
  Y  symbolic   the true line with object and target replaced by fixed nonsense codes
  F  format     the true task line; every observation replaced by the observation of another step with the same verb,
                drawn by one seeded permutation over the whole sample (the format-only control: the same observation
                texts, the same task lines, no dynamics)

The optimizer-step plan (which trajectories form each optimizer step, and how many steps) is computed once from the
natural arm's encoding and used by every arm of the seed, so every arm sees the same trajectories in the same steps
in the same order. Loss tokens (observations) are identical in every arm except F, whose observation multiset is
identical but rearranged; F's weights travel with the observations.
"""
from __future__ import annotations

import hashlib
import random

from wf.research import arms as A
from wf.research.train_wm import cell, opt_steps_for, step_groups
from wf.research.w2 import lines as L
from wf.research.wmformat import segments

ARM_COND = {"N": "natural", "R": "random", "X": "absent", "C": "constant", "O": "objfree", "Y": "symbolic",
            "F": "natural"}
ARMS = tuple(ARM_COND)


def _rng(tag: str) -> random.Random:
    return random.Random(int(hashlib.sha256(tag.encode()).hexdigest()[:16], 16))


def format_permutation(trajs: list[dict], seed: int) -> dict[tuple[int, int], tuple[int, int]]:
    """F: for every (trajectory index, step index), the (trajectory, step) whose observation it receives. One seeded
    permutation of all steps of each verb (action_type) across the whole sample."""
    by_verb: dict[str, list[tuple[int, int]]] = {}
    for i, e in enumerate(trajs):
        for k, s in enumerate(e["steps"]):
            by_verb.setdefault(s["action_type"], []).append((i, k))
    src: dict[tuple[int, int], tuple[int, int]] = {}
    for verb in sorted(by_verb):
        slots = by_verb[verb]
        perm = list(slots)
        _rng(f"W2-F|seed{seed}|{verb}").shuffle(perm)
        src.update(zip(slots, perm))
    return src


def arm_rows(trajs: list[dict], arm: str, seed: int, p_pool: list[dict], weights: dict | None):
    """[(segments, observation weights)] per trajectory, for `arm` (weights: A's cell weights for the P pool)."""
    cond = ARM_COND[arm]
    rand = A.random_task_lines(trajs, p_pool, seed) if arm == "R" else {}
    perm = format_permutation(trajs, seed) if arm == "F" else None
    out = []
    for i, e in enumerate(trajs):
        if perm is None:
            steps = [(s["action"], s["obs"]) for s in e["steps"]]
            wsrc = e["steps"]
        else:
            moved = [trajs[perm[(i, k)][0]]["steps"][perm[(i, k)][1]] for k in range(len(e["steps"]))]
            steps = [(s["action"], m["obs"]) for s, m in zip(e["steps"], moved)]
            wsrc = moved  # the weight travels with the observation (its own cell and outcome)
        ow = None
        if weights is not None:
            ow = [weights.get(cell(s), {}).get("fail" if s["fail"] else "succ", 1.0) for s in wsrc]
        if cond == "absent":
            segs = segments(L.strip_task_line(e["first_obs"]), steps)
        else:
            line = L.training_line(cond, e["task_line"], rand.get(e["id"]))
            segs = segments(e["first_obs"], steps, task_line=line)
        out.append((segs, ow))
    return out


def encode_arm(enc, trajs, arm, seed, p_pool, weights):
    return [enc.encode(s, w) for s, w in arm_rows(trajs, arm, seed, p_pool, weights)]


def step_plan(enc, trajs, seed, p_pool, weights, budget) -> tuple[int, list[list[int]]]:
    """(optimizer steps, trajectory-index groups), from the natural arm's encoding (shared by every arm)."""
    data = encode_arm(enc, trajs, "N", seed, p_pool, weights)
    n = opt_steps_for(data, budget)
    return n, step_groups(data, seed, n, budget["TOKENS_PER_STEP"])


def sample_summary(trajs, data) -> dict:
    return {"n_traj": len(trajs), "env_steps": sum(e["n_steps"] for e in trajs),
            "tokens": sum(len(d[0]) for d in data),
            "obs_tokens": sum(sum(1 for x in d[1] if x != -100) for d in data),
            "weighted_obs_tokens": round(sum(sum(d[2]) for d in data), 3),
            "ids_sha256": hashlib.sha256(",".join(e["id"] for e in trajs).encode()).hexdigest(),
            "stream_sha256": hashlib.sha256(",".join(",".join(map(str, d[0])) for d in data).encode()).hexdigest()}
