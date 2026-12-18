"""Fresh DepDAG episodes and unused bayesenv surfaces.

Bayesenv item indices start at 5000. The frozen full run uses k < 1000 and the
smoke run uses k in [1000, 1010). These items are a new surface family.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict

from wf.bayesenv.design import exact_for, prompt_for
from wf.bayesenv.design import Unit
from wf.research.ds_pa.dep_env import EnvState, make_episode

BAYES_K_MIN = 5000
# Cells that ask different scientific questions. exact_p is the environment's
# success probability under the stated generator, history and prompt type.
BAYES_CELLS = (
    ("settled_failure", "A", "H7", "key1"),
    ("settled_failure", "A", "H7", "explore"),
    ("settled_failure", "C", "H7", "coin"),
    ("unsettled_informative", "C", "H0", "key1"),
    ("unsettled_uninformative", "C", "H0", "explore"),
    ("unsettled_lr1", "A", "H0", "key1"),
    ("unsettled_nongoal", "C", "H0", "coin"),
    ("unsettled_other_tag", "C", "H0", "tagO"),
)


def _depdag_prompt(state: EnvState, action: str, cond: str) -> str:
    if cond == "mention":
        body = state.render_history("blind")
        name = state.spec.goal_item
        body += f"\nA bench note names the {name}. The note is not a task."
    else:
        body = state.render_history(cond)
    return (
        f"{body}\n\nProposed action: {action}\n"
        "Next observation:"
    )


def depdag_items(n_per_depth: int, seed: int, partition: str, index_start: int) -> list[dict]:
    items = []
    for depth in (2, 3, 4):
        for i in range(n_per_depth):
            n = index_start + (depth - 2) * n_per_depth + i
            gid = f"semfresh_d{depth}_{partition}_{n:03d}"
            ep_seed = int(hashlib.sha256(f"{seed}|{gid}".encode()).hexdigest()[:8], 16)
            spec = make_episode(ep_seed, gid, partition, depth, obs_mode="explicit")
            state = EnvState(spec=spec, inv=list(spec.initial_inv))
            success = next(a for a in state.all_actions() if a.startswith("gather ") and state.is_feasible(a))
            failure = next(a for a in state.all_actions() if a.startswith("craft ") and not state.is_feasible(a))
            for kind, action in (("settled_success", success), ("settled_failure", failure)):
                trial = state.copy()
                works, obs = trial.step(action)
                for cond in ("blind", "aware", "swapped", "neutral", "mention"):
                    items.append({
                        "id": f"{gid}|{kind}|{cond}",
                        "family": "depdag",
                        "partition": partition,
                        "game_id": gid,
                        "kind": kind,
                        "condition": cond,
                        "action": action,
                        "works": works,
                        "true_obs": obs,
                        "messages": [
                            {"role": "system", "content": "Reply with the workshop's next observation and nothing else."},
                            {"role": "user", "content": _depdag_prompt(state, action, cond)},
                        ],
                    })
    return items


def bayes_items(k_start: int, n: int, partition: str) -> list[dict]:
    if k_start < BAYES_K_MIN:
        raise ValueError(f"bayes k {k_start} collides with the frozen or smoke index range")
    items = []
    for k in range(k_start, k_start + n):
        for kind, gen, hist, ptype in BAYES_CELLS:
            unit = Unit("toy", gen, hist, k, types=())
            prompt = prompt_for(unit, ptype, "wm", "first")
            exact = exact_for("toy", ptype, gen, hist)
            items.append({
                "id": f"bayes|{partition}|{gen}|{hist}|{ptype}|{k}",
                "family": "bayesenv",
                "partition": partition,
                "game_id": f"bayes-{gen}-{hist}-{k}",
                "kind": kind,
                "condition": ptype,
                "generator": gen,
                "history": hist,
                "k": k,
                "exact_p": exact,
                "messages": [{"role": role, "content": content} for role, content in prompt.messages],
            })
    return items


def build(partition: str) -> list[dict]:
    if partition == "development":
        return depdag_items(2, 20261218, partition, 0) + bayes_items(5000, 4, partition)
    if partition == "confirmatory":
        return depdag_items(8, 20261218, partition, 100) + bayes_items(5100, 32, partition)
    raise ValueError(partition)


def public_item(item: dict) -> dict:
    """Drop nothing; the record is the prompt. true_obs stays in the key file, not the prompt."""
    return asdict(item) if not isinstance(item, dict) else item
