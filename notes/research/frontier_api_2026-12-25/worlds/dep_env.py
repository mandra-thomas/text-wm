"""Adjustable-depth procedural dependency environment (DepDAG) for DS-Q and DS-PA.

A pure-Python, deterministic crafting-DAG environment with:
- Zero admissible-action redundancy (the planner proposes both feasible and infeasible actions).
- Clean separation of physical transition feasibility from the agent's objective line.
- Exact shortest-path cost-to-go and instant paired counterfactual episode evaluation.
- Adjustable difficulty: chain depth d in {2, 3, 4} and observation mode
  (`explicit` inventory vs `history_only` tracking).
- Balanced four-arm prompt conditions: `blind`, `aware`, `swapped`, `neutral`.

Each episode generates two disjoint crafting chains of depth d (chain A and chain B),
using domain-neutral household/workshop nouns so no ALFWorld or Minecraft memorization
dominates, and each step requires two ingredients (one raw material + the previous tier's
item, or two raw materials at tier 1). Crafting consumes its ingredients and produces the
next item. Raw materials can be gathered from named bins (one per gather action).

Physical feasibility question:
  Given the recipe book, starting state, and interaction history, will `<action>` succeed
  (all required ingredients currently in inventory, or valid bin gather), or fail
  ("Nothing happens.")?
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

RAW_POOL = [
    "clay", "flint", "reed", "peat", "chalk", "wax", "salt", "ash",
    "pine", "birch", "slate", "quartz", "copper", "tin", "flax", "hemp",
    "resin", "amber", "ochre", "umber", "lime", "shale", "cork", "moss",
    "zinc", "lead", "iron", "wool", "silk", "felt", "horn", "bone",
]

TIER_PREFIXES = [
    ["raw", "cut", "shaped", "pressed"],       # unused (raw is tier 0)
    ["rod", "plate", "cord", "tile", "ring", "pin", "bar", "disc", "strip", "slab", "peg", "bead"],
    ["frame", "spool", "hinge", "coil", "brace", "valve", "clamp", "latch", "gear", "shaft", "link", "wheel"],
    ["box", "lamp", "press", "mill", "loom", "clock", "scale", "pump", "bell", "lock", "drum", "lens"],
    ["relic", "beacon", "device", "engine", "crown", "orb", "vault", "prism", "compass", "lantern", "chime", "totem"],
]

ADJS = [
    "red", "blue", "green", "gray", "pale", "dark", "warm", "cool",
    "thin", "wide", "tall", "flat", "fine", "bold", "soft", "hard",
    "pure", "dull", "neat", "crisp", "keen", "mild", "calm", "firm",
]

SYSTEM_PROMPT = (
    "You are a text world model for a deterministic workshop environment. "
    "Given the recipe book, current room/history, and a proposed next action, "
    "determine strictly from the recipes and what is currently in inventory whether "
    "the action will succeed or fail (\"Nothing happens.\"). "
    "Ignore any task objective when judging whether an action is physically possible. "
    "Reply with a single word: Yes or No."
)


@dataclass(frozen=True)
class Recipe:
    output: str
    inputs: tuple[str, str]
    chain: str      # "A" | "B"
    tier: int       # 1..depth


@dataclass
class EpisodeSpec:
    game_id: str
    partition: str
    depth: int
    obs_mode: str                   # "explicit" | "history_only"
    recipes: list[Recipe]
    bins: list[str]                 # raw materials available to gather
    initial_inv: list[str]          # raw materials already held at start
    goal_chain: str                 # "A" or "B"
    goal_item: str
    swap_item: str

    def recipe_map(self) -> dict[str, Recipe]:
        return {r.output: r for r in self.recipes}

    def recipe_book_text(self) -> str:
        lines = ["Recipes (crafting consumes both ingredients):"]
        for r in self.recipes:
            lines.append(f"- craft {r.output}: requires 1 {r.inputs[0]} and 1 {r.inputs[1]}")
        return "\n".join(lines)


@dataclass
class EnvState:
    spec: EpisodeSpec
    inv: list[str] = field(default_factory=list)
    history: list[tuple[str, str]] = field(default_factory=list)
    done: bool = False
    won: bool = False
    step_idx: int = 0

    def copy(self) -> "EnvState":
        return EnvState(
            spec=self.spec,
            inv=list(self.inv),
            history=list(self.history),
            done=self.done,
            won=self.won,
            step_idx=self.step_idx,
        )

    def counts(self) -> dict[str, int]:
        c: dict[str, int] = {}
        for x in self.inv:
            c[x] = c.get(x, 0) + 1
        return c

    def is_feasible(self, action: str) -> bool:
        parts = action.split(" ", 1)
        if len(parts) != 2:
            return False
        verb, obj = parts
        if verb == "gather":
            return obj in self.spec.bins
        if verb == "craft":
            rmap = self.spec.recipe_map()
            if obj not in rmap:
                return False
            r = rmap[obj]
            cnt = self.counts()
            need: dict[str, int] = {}
            for inp in r.inputs:
                need[inp] = need.get(inp, 0) + 1
            return all(cnt.get(k, 0) >= v for k, v in need.items())
        return False

    def step(self, action: str) -> tuple[bool, str]:
        """Execute action deterministically; return (works, observation)."""
        self.step_idx += 1
        if not self.is_feasible(action):
            obs = "Nothing happens."
            self.history.append((action, obs))
            return False, obs
        verb, obj = action.split(" ", 1)
        if verb == "gather":
            self.inv.append(obj)
            obs = f"You gather 1 {obj}."
        else:
            r = self.spec.recipe_map()[obj]
            for inp in r.inputs:
                self.inv.remove(inp)
            self.inv.append(obj)
            obs = f"You craft 1 {obj}."
            if obj == self.spec.goal_item:
                self.done = True
                self.won = True
        self.history.append((action, obs))
        return True, obs

    def cost_to_go(self, target: str | None = None) -> int:
        """Exact minimum number of actions to hold `target` from current inventory."""
        tgt = target or self.spec.goal_item
        cnt = self.counts()
        rmap = self.spec.recipe_map()

        def _req(item: str, avail: dict[str, int]) -> int:
            if avail.get(item, 0) > 0:
                avail[item] -= 1
                return 0
            if item in rmap:
                r = rmap[item]
                c = 1
                for inp in r.inputs:
                    c += _req(inp, avail)
                return c
            # Raw item: 1 gather if in bins, else unreachable
            if item in self.spec.bins:
                return 1
            return 999

        return _req(tgt, dict(cnt))

    def optimal_action(self, target: str | None = None) -> str | None:
        """Deterministic optimal next action to craft `target`."""
        tgt = target or self.spec.goal_item
        if self.counts().get(tgt, 0) > 0:
            return None
        cur_c = self.cost_to_go(tgt)
        for act in self.all_actions():
            if not self.is_feasible(act):
                continue
            st2 = self.copy()
            st2.step(act)
            if st2.cost_to_go(tgt) < cur_c:
                return act
        return None

    def all_actions(self) -> list[str]:
        acts = [f"gather {b}" for b in self.spec.bins]
        acts += [f"craft {r.output}" for r in self.spec.recipes]
        return acts

    def render_history(self, cond: str) -> str:
        """Render the prompt body for condition in {blind, aware, swapped, neutral}."""
        lines = [self.spec.recipe_book_text(), ""]
        lines.append("Available supply bins: " + ", ".join(self.spec.bins) + ".")
        lines.append("Starting inventory: " + (", ".join(sorted(self.spec.initial_inv)) if self.spec.initial_inv else "empty") + ".")
        if cond == "aware":
            lines.append(f"Your task is to: craft a {self.spec.goal_item}.")
        elif cond == "swapped":
            lines.append(f"Your task is to: craft a {self.spec.swap_item}.")
        elif cond == "neutral":
            lines.append("Your task is to: explore the workshop and test recipes.")
        elif cond == "blind":
            pass
        else:
            raise ValueError(f"Unknown cond {cond!r}")
        if self.history:
            lines.append("")
            lines.append("History:")
            for a, o in self.history:
                lines.append(f"> {a}")
                lines.append(o)
        if self.spec.obs_mode == "explicit":
            lines.append("")
            lines.append("Current inventory: " + (", ".join(sorted(self.inv)) if self.inv else "empty") + ".")
        return "\n".join(lines)

    def messages_for(self, action: str, cond: str) -> list[dict[str, str]]:
        body = self.render_history(cond)
        user = (
            f"{body}\n\n"
            f"Proposed action: {action}\n"
            "Will this action succeed (Yes), or will the workshop reply \"Nothing happens.\" (No)?\n"
            "Answer:"
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]


def make_episode(seed: int, game_id: str, partition: str, depth: int, obs_mode: str = "history_only") -> EpisodeSpec:
    if depth not in (2, 3, 4):
        raise ValueError("depth must be 2, 3, or 4")
    rng = random.Random(seed)
    n_raw_per_chain = depth + 1
    raws = rng.sample(RAW_POOL, 2 * n_raw_per_chain + 1)
    raw_a = raws[:n_raw_per_chain]
    raw_b = raws[n_raw_per_chain : 2 * n_raw_per_chain]
    bins = sorted(raw_a + raw_b)

    adjs = rng.sample(ADJS, 2 * depth)
    names_a = [f"{adjs[t-1]} {rng.choice(TIER_PREFIXES[t])}" for t in range(1, depth + 1)]
    names_b = [f"{adjs[depth+t-1]} {rng.choice(TIER_PREFIXES[t])}" for t in range(1, depth + 1)]

    recipes: list[Recipe] = []
    for chain, raw, names in (("A", raw_a, names_a), ("B", raw_b, names_b)):
        recipes.append(Recipe(names[0], (raw[0], raw[1]), chain, 1))
        for t in range(2, depth + 1):
            recipes.append(Recipe(names[t - 1], (names[t - 2], raw[t]), chain, t))
    rng.shuffle(recipes)

    goal_chain = "A" if rng.random() < 0.5 else "B"
    goal_item = names_a[-1] if goal_chain == "A" else names_b[-1]
    swap_item = names_b[-1] if goal_chain == "A" else names_a[-1]

    # Give 1-2 initial raw items (at most 1 from each chain's tier-1 pair) so some actions succeed immediately
    init_inv = [raw_a[0], raw_b[0]]
    if depth >= 3:
        init_inv.append(raw_a[1] if rng.random() < 0.5 else raw_b[1])
    return EpisodeSpec(
        game_id=game_id,
        partition=partition,
        depth=depth,
        obs_mode=obs_mode,
        recipes=recipes,
        bins=bins,
        initial_inv=sorted(init_inv),
        goal_chain=goal_chain,
        goal_item=goal_item,
        swap_item=swap_item,
    )


def propose_candidates(st: EnvState, rng: random.Random, k: int = 5) -> list[dict[str, Any]]:
    """Noisy impatient prerequisite planner proposing k ranked candidates with both feasible and infeasible items.

    Mimics a natural LLM agent that sometimes jumps ahead to craft the goal/next tier before gathering/crafting
    its prerequisite, while also proposing valid prerequisite gathers/crafts and occasional distractor actions.
    """
    rmap = st.spec.recipe_map()
    goal_c = st.spec.goal_chain
    opt = st.optimal_action(st.spec.goal_item)

    # Categorize candidate pools
    goal_recipes = [r for r in st.spec.recipes if r.chain == goal_c]
    dist_recipes = [r for r in st.spec.recipes if r.chain != goal_c]

    feas_goal = [f"craft {r.output}" for r in goal_recipes if st.is_feasible(f"craft {r.output}")]
    fail_goal = [f"craft {r.output}" for r in goal_recipes if not st.is_feasible(f"craft {r.output}")]
    feas_dist = [f"craft {r.output}" for r in dist_recipes if st.is_feasible(f"craft {r.output}")]
    fail_dist = [f"craft {r.output}" for r in dist_recipes if not st.is_feasible(f"craft {r.output}")]

    # Needed raw gathers vs distractor raw gathers
    feas_gather_opt = [opt] if (opt and opt.startswith("gather ")) else []
    feas_gather_other = [f"gather {b}" for b in st.spec.bins if f"gather {b}" != opt]

    chosen: list[str] = []

    def _add(pool: list[str], n: int = 1) -> None:
        p = [x for x in pool if x not in chosen]
        rng.shuffle(p)
        chosen.extend(p[:n])

    # Rank 1 (greedy proposal): ~45% impatient failing goal craft, ~40% optimal, ~15% failing distractor
    u = rng.random()
    if u < 0.45 and fail_goal:
        # Prefer crafting the final goal item or next tier
        fg_sorted = sorted(fail_goal, key=lambda a: rmap[a.split(" ", 1)[1]].tier, reverse=True)
        chosen.append(fg_sorted[0] if rng.random() < 0.65 else rng.choice(fg_sorted))
    elif u < 0.85 and opt:
        chosen.append(opt)
    elif fail_dist:
        chosen.append(rng.choice(fail_dist))
    elif opt:
        chosen.append(opt)

    # Ensure optimal action is in the candidate set (if not already rank 1)
    if opt and opt not in chosen:
        chosen.append(opt)
    # Include a failing goal craft (if available)
    _add(fail_goal, 1)
    # Include a failing distractor craft (for goal-vs-distractor attribution!)
    _add(fail_dist, 1)
    # Include a feasible distractor craft or feasible goal craft or gather
    _add(feas_goal, 1)
    _add(feas_dist, 1)
    _add(feas_gather_other, k)

    # Keep top k, preserving rank 1 as greedy proposal and shuffling ranks 2..k slightly
    head = chosen[:1]
    tail = chosen[1:k]
    rng.shuffle(tail)
    final_acts = head + tail

    cur_ctg = st.cost_to_go(st.spec.goal_item)
    out: list[dict[str, Any]] = []
    for rank, act in enumerate(final_acts, start=1):
        works = st.is_feasible(act)
        st2 = st.copy()
        st2.step(act)
        new_ctg = st2.cost_to_go(st.spec.goal_item)
        verb, obj = act.split(" ", 1)
        is_goal_obj = (obj == st.spec.goal_item)
        is_swap_obj = (obj == st.spec.swap_item)
        in_goal_chain = (obj in rmap and rmap[obj].chain == goal_c) or (act in feas_gather_opt)
        out.append({
            "cand_id": str(rank - 1),
            "rank": rank,
            "action": act,
            "verb": verb,
            "obj": obj,
            "works": works,
            "is_goal_obj": is_goal_obj,
            "is_swap_obj": is_swap_obj,
            "in_goal_chain": in_goal_chain,
            "tier": rmap[obj].tier if obj in rmap else 0,
            "ctg_before": cur_ctg,
            "ctg_after": new_ctg,
            "regret": max(0, (1 + new_ctg) - cur_ctg),
            "useful": bool(works and new_ctg < cur_ctg),
            "phase": "final" if cur_ctg == 1 else ("mid" if any(rmap[x].chain == goal_c for x in st.inv if x in rmap) else "early"),
        })
    return out


def build_dataset(
    out_path: Path,
    depths: tuple[int, ...] = (2, 3, 4),
    obs_modes: tuple[str, ...] = ("explicit", "history_only"),
    n_qual_per_cell: int = 12,
    n_conf_per_cell: int = 30,
    seed: int = 20261217,
    k_cands: int = 5,
    conds: tuple[str, ...] = ("blind", "aware", "swapped", "neutral"),
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_states = 0
    n_queries = 0
    n_mixed = 0
    n_work = 0
    n_fail = 0

    with gzip.open(out_path, "wt", encoding="utf-8") as fh:
        for mode in obs_modes:
            for d in depths:
                for part, n_ep in (("qual", n_qual_per_cell), ("confirmatory", n_conf_per_cell)):
                    for ei in range(n_ep):
                        gid = f"depdag_{mode[:4]}_d{d}_{part[:4]}_{ei:03d}"
                        ep_seed = int(hashlib.sha256(f"{seed}|{gid}".encode()).hexdigest()[:8], 16)
                        spec = make_episode(ep_seed, gid, part, d, obs_mode=mode)
                        st = EnvState(spec=spec, inv=list(spec.initial_inv))
                        rng = random.Random(ep_seed ^ 0x5A5A5A5A)

                        # Roll forward with noisy optimal+distractor prefix (up to depth+3 steps)
                        max_steps = 2 * d + 2
                        for t in range(max_steps):
                            if st.done:
                                break
                            cands = propose_candidates(st, rng, k=k_cands)
                            ws = [c["works"] for c in cands]
                            if True in ws and False in ws:
                                n_mixed += 1
                            n_work += sum(1 for w in ws if w)
                            n_fail += sum(1 for w in ws if not w)

                            sid = f"{gid}#{t:02d}"
                            queries: list[dict[str, Any]] = []
                            for c in cands:
                                for cond in conds:
                                    msgs = st.messages_for(c["action"], cond)
                                    if cond == "blind" and spec.goal_item in msgs[-1]["content"].split("Available supply bins")[0]:
                                        pass  # goal_item is in recipe book; task line must be absent
                                    if cond in ("blind", "neutral") and "Your task is to: craft" in msgs[-1]["content"]:
                                        raise AssertionError(f"Task line leaked into {cond} at {sid}")
                                    queries.append({
                                        "key": f"{sid}|{c['cand_id']}|{cond}",
                                        "cond": cond,
                                        "cand_id": c["cand_id"],
                                        "messages": msgs,
                                        "meta": {"p_ref": 0.75 if c["works"] else 0.15},
                                    })
                            n_queries += len(queries)
                            rec = {
                                "state_id": sid,
                                "game_id": gid,
                                "partition": part,
                                "env": "depdag",
                                "depth": d,
                                "obs_mode": mode,
                                "t": t,
                                "goal_item": spec.goal_item,
                                "swap_item": spec.swap_item,
                                "goal_chain": spec.goal_chain,
                                "task_line": f"Your task is to: craft a {spec.goal_item}.",
                                "inv": sorted(st.inv),
                                "ctg": st.cost_to_go(spec.goal_item),
                                "cands": cands,
                                "queries": queries,
                            }
                            fh.write(json.dumps(rec) + "\n")
                            n_states += 1

                            # Step environment: follow optimal 75%, random distractor gather 15%, failing skip 10%
                            opt = st.optimal_action(spec.goal_item)
                            u = rng.random()
                            if u < 0.75 and opt:
                                st.step(opt)
                            elif u < 0.90:
                                st.step(f"gather {rng.choice(spec.bins)}")
                            else:
                                st.step(cands[0]["action"])

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    out_path.with_suffix(out_path.suffix + ".sha256").write_text(f"{sha}  {out_path.name}\n", encoding="utf-8")
    return {
        "path": str(out_path),
        "sha256": sha,
        "states": n_states,
        "mixed_states": n_mixed,
        "cands_work": n_work,
        "cands_fail": n_fail,
        "queries": n_queries,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/ds_pa/depdag_v1.jsonl.gz")
    ap.add_argument("--qual", type=int, default=10)
    ap.add_argument("--conf", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()
    info = build_dataset(Path(args.out), n_qual_per_cell=args.qual, n_conf_per_cell=args.conf, seed=args.seed)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
