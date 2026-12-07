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
    """Three examples from training-split worlds 0-2: a working take, a take while away, a put while not holding."""
    from wf.research.x2.items import _path
    from wf.research.x2.world import World, make_world

    ex = []
    w = World(make_world(0, "train"), cache_dir); s = w.spec
    home = s.objects[s.goal]
    acts = _path(s, s.start_room, s.room_of(home))
    if s.kind(home) == "c" and next(r for r in s.receptacles if r.name == home).closed:
        acts.append(f"open {home}")
    obs, _, hist = w.counterfactual(acts, f"take {s.goal} from {home}")
    ex.append({"history": hist, "action": f"take {s.goal} from {home}", "observation": obs, "world": "train/0"})
    w = World(make_world(1, "train"), cache_dir); s = w.spec
    far = next(r for r in s.receptacles if r.room != s.start_room)
    o = next((x for x, r in s.objects.items() if r == far.name), s.goal)
    obs, _, hist = w.counterfactual([], f"take {o} from {far.name}")
    ex.append({"history": hist, "action": f"take {o} from {far.name}", "observation": obs, "world": "train/1"})
    w = World(make_world(2, "train"), cache_dir); s = w.spec
    here = next(r for r in s.receptacles if r.room == s.start_room)
    prep = "in" if here.kind == "c" else "on"
    obs, _, hist = w.counterfactual([], f"put {s.goal} {prep} {here.name}")
    ex.append({"history": hist, "action": f"put {s.goal} {prep} {here.name}", "observation": obs, "world": "train/2"})
    return {"examples": ex, "built_from": "make_world(0..2, 'train'), wf/research/x2/prompts.py build_fewshot"}
