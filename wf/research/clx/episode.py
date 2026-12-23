"""CLX pilot episodes: deterministic recipe lines per (goal, episode seed), labels by environment replay.

Lines follow TextCraftEnv.reset's construction (create_recipe_set: the goal's full recipe tree plus up to 10
distractor recipes sampled from the recipes that use its ingredients, then shuffled) with the goal fixed and every
set iterated in sorted order with a private random.Random(seed), so a process's string-hash seed cannot change the
lines (upstream iterates Python sets and the global random module).
"""
from __future__ import annotations

import hashlib
import random

from wf.textcraft import world as W
from wf.textcraft.prompts import first_observation

FAIL_PREFIX = "Could not"


def episode_seed(goal_iid: str, k: int) -> int:
    return int.from_bytes(hashlib.sha256(f"CLXpilot|episode|{goal_iid}|{k}".encode()).digest()[:4], "little")


def episode_lines(goal_iid: str, seed: int) -> list[str]:
    t = W.tree()
    rng = random.Random(seed)
    item_uses = W._quiet(t.collect_item_uses)
    recipes = sorted(W._quiet(t.traverse_recipe_tree, goal_iid, set()), key=lambda r: r.recipe_str)
    recipe_strs = sorted({r.recipe_str for r in recipes})
    distractors = []
    for r in recipes:
        for it in r.input_items:
            name = it.item_tag.name
            if name in item_uses:
                uses = sorted(item_uses[name], key=lambda x: x.recipe_str)
                distractors.extend(rng.sample(uses, min(len(uses), 10)))
    dset = sorted({d.recipe_str for d in distractors} - set(recipe_strs))
    lines = recipe_strs + rng.sample(dset, min(len(dset), 10))
    rng.shuffle(lines)
    return lines


def lines_sha(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


class Episode:
    """One game: the environment's own reset(commands, goal) on fixed lines; history as the agent sees it."""

    def __init__(self, goal_iid: str, lines: list[str]):
        self.goal = goal_iid
        self.lines = list(lines)
        self.env, self.obs0 = W.new_env(self.lines, goal_iid)
        self.history: list[tuple[str, str]] = []
        self.done = False

    def observation_text(self) -> str:
        return self.obs0 + "".join(f"\n> {a}\n{o}" for a, o in self.history)

    def inventory(self) -> dict:
        return dict(self.env.inventory)

    def label(self, action: str) -> dict:
        """Replay `action` on a clone: reply, feasibility, inventory after, whether it ends the episode."""
        c = W.clone(self.env)
        obs, _r, term, _tr, _i = W._quiet(c.step, action)
        return {"reply": obs, "feasible": not obs.startswith(FAIL_PREFIX), "terminal": bool(term),
                "inv_after": dict(c.inventory)}

    def step(self, action: str) -> str:
        obs, _r, term, _tr, _i = W._quiet(self.env.step, action)
        self.history.append((action, obs))
        self.done = bool(term)
        return obs


def first_obs(goal_iid: str, lines: list[str]) -> str:
    return first_observation(lines, f"Goal: craft {W.name_of(goal_iid)}.")
