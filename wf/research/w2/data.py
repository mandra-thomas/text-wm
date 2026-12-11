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
  F  format     the natural arm's inputs exactly, with a loss that carries no outcome: at the first token of each
                reply it teaches only how often replies open each way, over a batch (wf.research.w2.run.obs_loss);
                listed contents carry no loss; every weight is 1 (encode_format_only)

The optimizer-step plan (which trajectories form each optimizer step, and how many steps) is computed once from the
natural arm's encoding and used by every arm of the seed, so every arm sees the same trajectories in the same steps
in the same order; apart from F, with identical observation tokens and weights.
"""
from __future__ import annotations

import hashlib

from wf.research import arms as A
from wf.research.train_wm import cell, opt_steps_for, step_groups
from wf.research.w2 import lines as L
from wf.research.wmformat import segments

ARM_COND = {"N": "natural", "R": "random", "X": "absent", "C": "constant", "O": "objfree", "Y": "symbolic",
            "F": "natural"}
ARMS = tuple(ARM_COND)


def arm_rows(trajs: list[dict], arm: str, seed: int, p_pool: list[dict], weights: dict | None):
    """[(segments, observation weights)] per trajectory, for `arm` (weights: A's cell weights for the P pool)."""
    cond = ARM_COND[arm]
    rand = A.random_task_lines(trajs, p_pool, seed) if arm == "R" else {}
    out = []
    for e in trajs:
        steps = [(s["action"], s["obs"]) for s in e["steps"]]
        ow = None
        if weights is not None:
            ow = [weights.get(cell(s), {}).get("fail" if s["fail"] else "succ", 1.0) for s in e["steps"]]
        if cond == "absent":
            segs = segments(L.strip_task_line(e["first_obs"]), steps)
        else:
            line = L.training_line(cond, e["task_line"], rand.get(e["id"]))
            segs = segments(e["first_obs"], steps, task_line=line)
        out.append((segs, ow))
    return out


CONTENT_MARK = "you see"  # ALFWorld lists a place's contents after these words, in every observation that lists any


def wording_len(enc, text: str) -> int:
    """How many leading tokens of an observation are wording: all of them, or those up to CONTENT_MARK when the
    observation lists contents (which depend on the hidden layout and, for this player, on the goal)."""
    x = enc.ids(text)
    m = text.find(CONTENT_MARK)
    if m < 0:
        return len(x)
    end = m + len(CONTENT_MARK)
    lo, hi = 1, len(x)
    while lo < hi:  # the longest prefix that decodes to at most `end` characters
        mid = (lo + hi + 1) // 2
        if len(enc.tok.decode(x[:mid])) <= end:
            lo = mid
        else:
            hi = mid - 1
    return lo


def encode_format_only(enc, rows):
    """The format-only control: the natural arm's input ids exactly; loss on observation wording only (contents
    masked), every weight 1 (A's weights depend on the outcome). The first token of each observation is scored
    over the batch by run.obs_loss."""
    cache: dict[str, int] = {}
    out = []
    for segs, _w in rows:
        ids, lab, w = [enc.bos], [-100], [0.0]
        for kind, text in segs:
            x = enc.ids(text)
            k = 0
            if kind == "obs":
                if text not in cache:
                    cache[text] = wording_len(enc, text)
                k = cache[text]
            ids += x
            lab += x[:k] + [-100] * (len(x) - k)
            w += [1.0] * k + [0.0] * (len(x) - k)
        out.append((ids, lab, w))
    return out


def encode_arm(enc, trajs, arm, seed, p_pool, weights):
    if arm == "F":
        return encode_format_only(enc, arm_rows(trajs, "N", seed, p_pool, None))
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


def reply_openings(data) -> dict[int, float]:
    """{token id: share} of the tokens that open the sample's observations (about 99.9% are "You" or "Nothing"): the
    target frequencies of the format-only control. One set of numbers for the whole sample, so it says how often a
    reply opens each way and nothing about when."""
    n: dict[int, int] = {}
    for _ids, lab, _w in data:
        for i in range(1, len(lab)):
            if lab[i] != -100 and lab[i - 1] == -100:
                n[lab[i]] = n.get(lab[i], 0) + 1
    tot = sum(n.values())
    return {k: n[k] / tot for k in sorted(n)}
