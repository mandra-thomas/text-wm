"""Goal specification. Production state sentences come from the game's PDDL parameters (traj_data.json, ICE only;
note 3.1); the task-line parser (the check scripts' parse_task) serves offline work, I10 and tests."""
import re
from dataclasses import dataclass, asdict

# ALFWorld task_type -> TJF kind (the six AgentGym ALFWorld task types)
TASK_TYPES = {
    "pick_and_place_simple": "pick", "pick_clean_then_place_in_recep": "clean",
    "pick_heat_then_place_in_recep": "heat", "pick_cool_then_place_in_recep": "cool",
    "pick_two_obj_and_place": "two", "look_at_obj_in_light": "light",
}


@dataclass(frozen=True)
class GoalSpec:
    kind: str
    obj: str
    rec: str | None
    lamp: str | None
    pddl_goal: str = ""
    source: str = "taskline"   # "pddl" | "taskline"

    def as_g(self) -> dict:
        return dict(kind=self.kind, obj=self.obj, rec=self.rec, lamp=self.lamp)

    def to_dict(self) -> dict:
        return asdict(self)


def parse_task(line):
    """Verbatim logic of TJF_checks/alfworld_exposure.parse_task (returns the parser's goal dict or None)."""
    t = line.replace("Your task is to:", "").strip().rstrip(".").lower()
    m = re.match(r"(?:look at|examine) (?:the |a |an |some )?(\w+) (?:under|with|using) (?:the |a )?(\w+)", t)
    if m: return dict(kind="light", obj=m.group(1), rec=None, lamp=m.group(2))
    m = re.match(r"(?:put|find) two (\w+) (?:and put them )?(?:in|on|in/on) (?:the |a )?(\w+)", t)
    if m: return dict(kind="two", obj=m.group(1), rec=m.group(2))
    for verb, kind in [("clean", "clean"), ("heat", "heat"), ("hot", "heat"), ("cool", "cool"), ("cold", "cool")]:
        m = re.match(rf"put (?:a |an |some )?{verb} (\w+) (?:in|on|in/on) (?:the |a )?(\w+)", t)
        if m: return dict(kind=kind, obj=m.group(1), rec=m.group(2))
        m = re.match(rf"{verb} (?:a |an |some |the )?(\w+) and put it (?:in|on|in/on) (?:the |a )?(\w+)", t)
        if m: return dict(kind=kind, obj=m.group(1), rec=m.group(2))
    m = re.match(r"put (?:a |an |some )?(\w+) (?:in|on|in/on) (?:the |a )?(\w+)", t)
    if m: return dict(kind="pick", obj=m.group(1), rec=m.group(2))
    return None


def from_task_line(line: str) -> GoalSpec:
    g = parse_task(line)
    if g is None:
        raise ValueError(f"unparsed task line: {line!r}")
    return GoalSpec(kind=g["kind"], obj=g["obj"], rec=g.get("rec"), lamp=g.get("lamp"), source="taskline")


def from_traj_data(traj_data: dict, pddl_goal: str) -> GoalSpec:
    """traj_data: the game's traj_data.json; pddl_goal: the (:goal ...) text of the game's PDDL problem (ICE)."""
    tt = traj_data["task_type"]
    if tt not in TASK_TYPES:
        raise ValueError(f"task type not in TJF: {tt}")
    kind = TASK_TYPES[tt]
    p = traj_data["pddl_params"]
    low = lambda s: (s or "").strip().lower() or None
    obj, rec, lamp = low(p.get("object_target")), low(p.get("parent_target")), low(p.get("toggle_target"))
    if kind == "light":
        rec = None
        if lamp is None:
            raise ValueError("lamp task without toggle_target")
    else:
        lamp = None
        if rec is None:
            raise ValueError("task without parent_target")
    if not obj:
        raise ValueError("no object_target")
    return GoalSpec(kind=kind, obj=obj, rec=rec, lamp=lamp, pddl_goal=pddl_goal.strip(), source="pddl")


def check_i10(spec_pddl: GoalSpec, task_line: str) -> bool:
    """I10: the parsed task line matches the PDDL parameters (kind, object, receptacle, lamp)."""
    g = parse_task(task_line)
    if g is None:
        return False
    return (g["kind"], g["obj"], g.get("rec"), g.get("lamp")) == (spec_pddl.kind, spec_pddl.obj, spec_pddl.rec, spec_pddl.lamp)
