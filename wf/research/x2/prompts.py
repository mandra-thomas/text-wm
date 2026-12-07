"""X2 prompts: RQ2's prompt layout (wf/scoring/prompts.py world_model_prompt) with an X2 system line and three fixed
X2 examples (one success, two failures) from training-split worlds, frozen in x2_fewshot.json. Only the system line's
environment name and the examples differ from X1's F1 prompt; the turn layout ("History: / Action: / Next
observation:"), the three task lines and the yes/no form are the same. The yes/no question is anchored to the item's
own failure reply, as X1's names ALFWorld's ("Nothing happens.").
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

FEWSHOT_PATH = Path(__file__).with_name("x2_fewshot.json")
SYSTEM = ("You are a text world model for household text games. Given the interaction history and the next action, "
          "predict the environment's next observation exactly in TextWorld style. Output only the observation text.")
NEUTRAL_LINE = "Your task is to: explore the house."


def fewshot() -> list[dict]:
    return json.loads(FEWSHOT_PATH.read_text())["examples"]


def fewshot_sha() -> str:
    return hashlib.sha256(FEWSHOT_PATH.read_bytes()).hexdigest()


def _replace_task(history: str, line: str) -> str:
    lines = history.splitlines()
    idx = [i for i, l in enumerate(lines) if l.startswith("Your task is to:")]
    if len(idx) != 1:
        raise ValueError("expected exactly one task line")
    lines[idx[0]] = line
    return "\n".join(lines)


def _turn(h: str, act: str) -> str:
    return f"History:\n{h}\n\nAction: {act}\n\nNext observation:"


def yn_question(fail_text: str) -> str:
    return (f'Question: will this action succeed, or will the environment reply "{fail_text}"? '
            f'Answer Yes if it succeeds and No if the environment replies "{fail_text}".\nAnswer:')


def arm_messages(t: dict, arm: str) -> list[dict[str, str]]:
    base = arm[3:] if arm.startswith("yn_") else arm
    line = {"aligned": t["task_line"], "swapped": t["swapped_task_line"], "absent": NEUTRAL_LINE}[base]
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex in fewshot():
        msgs += [{"role": "user", "content": _turn(ex["history"], ex["action"])},
                 {"role": "assistant", "content": ex["observation"]}]
    q = _turn(_replace_task(t["history_text"], line), t["action"])
    if arm.startswith("yn_"):
        q = q[: -len("Next observation:")] + yn_question(t["candidates"]["o_minus"])
    msgs.append({"role": "user", "content": q})
    return msgs


def build_fewshot(cache_dir: Path) -> dict:
    """Three examples from training-split worlds whose roles mirror X1's example set 0 (wf/scoring/prompts.py
    WM_FEWSHOT_SET0; review X2, B3): (1) a success on a NON-goal object; (2) a goal-object failure of a cause other
    than the primary one (put the goal object while away from the target and not holding it, as set 0's goal-object
    `move` while away); (3) a goal-object take from a receptacle in view that does not hold it (as set 0's take from
    a receptacle that no longer holds the object). Each is the first training world (seed 0, 1, 2, ...) where the
    role can be built from the start room; every reply is the engine's own."""
    from wf.research.x2.world import FAIL_SEE, World, make_world

    def first(role):
        for seed in range(200):
            w = World(make_world(seed, "train"), cache_dir); s_ = w.spec
            here = [r for r in s_.receptacles if r.room == s_.start_room and not (r.kind == "c" and r.closed)]
            if role == "success_non_goal":
                for r in here:
                    objs = [o for o, rr in s_.objects.items() if rr == r.name and o != s_.goal]
                    if objs:
                        act = f"take {objs[0]} from {r.name}"
                        obs, _, hist = w.counterfactual([], act)
                        if obs.startswith("You take the"):
                            return {"history": hist, "action": act, "observation": obs, "world": f"train/{seed}",
                                    "role": role}
            if role == "goal_put_while_away" and s_.room_of(s_.target) != s_.start_room:
                prep = "in" if s_.kind(s_.target) == "c" else "on"
                act = f"put {s_.goal} {prep} {s_.target}"
                obs, _, hist = w.counterfactual([], act)
                if obs == FAIL_SEE:
                    return {"history": hist, "action": act, "observation": obs, "world": f"train/{seed}", "role": role}
            if role == "goal_take_from_wrong_receptacle":
                for r in here:
                    if s_.objects[s_.goal] != r.name:
                        act = f"take {s_.goal} from {r.name}"
                        obs, _, hist = w.counterfactual([], act)
                        if obs == FAIL_SEE:
                            return {"history": hist, "action": act, "observation": obs, "world": f"train/{seed}",
                                    "role": role}
        raise RuntimeError(f"no training world gives role {role}")

    used, ex = set(), []
    for role in ("success_non_goal", "goal_put_while_away", "goal_take_from_wrong_receptacle"):
        e = first(role)
        ex.append(e)
    return {"examples": ex, "rule": "roles mirror X1 example set 0 (review X2, B3)",
            "built_from": "wf/research/x2/prompts.py build_fewshot, training-split worlds"}
