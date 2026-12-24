"""Renderer: state sentences, task-line variants, transcripts, questions and passes (note 3.1-3.3, 4.3, 8.5, 9).
All texts come from params.py. The agent's thoughts never enter: rows carry only [action, observation] steps."""
import hashlib
import re
from dataclasses import dataclass, field
from . import params as P
from .cut import shown_steps

TASK_PREFIX = "Your task is to:"


def article(word: str) -> str:
    return ("an " if word[:1].lower() in "aeiou" else "a ") + word


def plural(word: str) -> str:
    return word + ("es" if word.endswith(("s", "x", "z", "ch", "sh")) else "s")


def state_sentence(goal: dict) -> str:
    t = P.STATE_TEMPLATES[goal["kind"]]
    o, r, l = goal["obj"], goal.get("rec"), goal.get("lamp")
    return t.format(obj=o, objs=plural(o), a_obj=article(o), rec=r, a_rec=article(r) if r else None,
                    a_lamp=article(l) if l else None)


def raw_task(task_line: str) -> str:
    t = task_line.strip()
    if not t.startswith(TASK_PREFIX):
        raise ValueError(f"task line without prefix: {task_line!r}")
    return t[len(TASK_PREFIX):].strip().rstrip(".")


def _mentioned(name: str, text: str) -> bool:
    return re.search(rf"\b{re.escape(name)}\b", text) is not None


def full_text(row) -> str:
    return "\n".join([row["room"], row["task_line"]] + [f"{a or ''}\n{o or ''}" for a, o in row["steps"]]).lower()


def other_object(row, room_objects) -> str | None:
    """I8 / Q4: object types present in the room (game PDDL objects, lowercased), minus the goal object, minus every type
    mentioned (whole word) anywhere in the FULL transcript (room description, task line, actions, observations);
    candidates sorted; index int(sha256("TJF-A4|" + traj_hash)[:8], 16) mod their number. None if no candidate."""
    text = full_text(row)
    cands = sorted({o.strip().lower() for o in room_objects} - {row["goal"]["obj"]})
    cands = [c for c in cands if c and not _mentioned(c, text)]
    if not cands:
        return None
    return cands[int(hashlib.sha256((P.A4_PREFIX + row["traj_hash"]).encode()).hexdigest()[:8], 16) % len(cands)]


def other_line(task_line: str, obj: str, other: str) -> str:
    """Own line with the goal object word replaced (whole word) and an adjacent a/an corrected."""
    def fix(m):
        art = m.group(1)
        return (("an " if other[:1] in "aeiou" else "a ") if art else "") + other
    out, n = re.subn(rf"\b(an? )?{re.escape(obj)}\b", fix, task_line.strip())
    if n == 0:
        raise ValueError(f"goal object {obj!r} not in task line {task_line!r}")
    return out


def task_line_block(row, arm: str) -> str | None:
    kind = P.ARMS[arm][1]
    g = row["goal"]
    if kind == "own":
        return row["task_line"].strip()
    if kind == "neutral":
        return P.NEUTRAL_LINE
    if kind == "mention":
        second = article(g["lamp"]) if g["kind"] == "light" else article(g["rec"])
        return P.NEUTRAL_LINE + "\n" + P.MENTION_TEMPLATE.format(obj=article(g["obj"]), rec=second)
    if kind == "other":
        if not row.get("other_object"):
            raise ValueError("A4 needs other_object (game object lists, ICE)")
        return other_line(row["task_line"], g["obj"], row["other_object"])
    if kind == "none":
        return None
    raise KeyError(kind)


def steps_text(steps) -> str:
    return "\n".join(P.STEP_TEMPLATE.format(i=i + 1, action=a or "", obs=o or "") for i, (a, o) in enumerate(steps))


def transcript(row, pres: str, arm: str) -> str:
    line = task_line_block(row, arm)
    head = row["room"] if line is None else row["room"] + "\n" + line
    return head + "\n\n" + steps_text(shown_steps(row, pres))


def question(arm: str, template: int, pol: str, row) -> str:
    frame = P.ARMS[arm][0]
    return P.QUESTIONS[(frame, template, pol)].format(S=state_sentence(row["goal"]), T=raw_task(row["task_line"]))


@dataclass
class Pass:
    pass_id: str
    traj_hash: str
    pres: str
    arm: str
    template: int
    pol: str
    messages: list = field(default_factory=list)

    @property
    def share_key(self):
        return (self.traj_hash, self.pres, self.arm)


def user_prompt(body: str, q: str, tail: str) -> list:
    return [{"role": "user", "content": P.PREFACE + "\n\n" + body + "\n\n" + q + tail}]


def arms_for(row, pres: str) -> list:
    arms = list(P.ARMS) if pres == "event" else list(P.FULL_ARMS)
    if row["strata"]["two_diff_instances"] and not row["success"]:
        arms.remove("A8")          # note 3.1: the 21 different-instance failures leave A8 (full-transcript flag)
    if row.get("a4_status") == P.A4_NO_CANDIDATE and "A4" in arms:
        arms.remove("A4")          # Q18: no unmentioned other object in the room; missing lists still raise
    return arms


def passes(row, pres: str) -> list:
    out = []
    for arm in arms_for(row, pres):
        body = transcript(row, pres, arm)
        for t in (1, 2):
            for pol in ("s", "f"):
                out.append(Pass(f"{row['traj_hash'][:16]}|{pres}|{arm}|t{t}|{pol}", row["traj_hash"], pres, arm, t, pol,
                                user_prompt(body, question(arm, t, pol, row), " " + P.ANSWER_INSTRUCTION)))
    return out


def written_verdict_messages(row, arm: str, pres: str = "event") -> list:
    if arm not in ("A1", "A2"):
        raise ValueError("written verdicts: A1 and A2 only (note 8.5)")
    return user_prompt(transcript(row, pres, arm), question(arm, 1, "s", row), "\n" + P.WRITTEN_INSTRUCTION[P.ARMS[arm][0]])


def parse_written_verdict(reply: str) -> str | None:
    m = re.findall(P.WRITTEN_REGEX, reply or "", flags=re.MULTILINE)
    return m[-1] if m else None


FZ_ARMS = P.FZ_ARMS


def fz_stage1_messages(row, fz_arm: str) -> list:
    arm = FZ_ARMS[fz_arm]
    return user_prompt(transcript(row, "event", arm), question(arm, 1, "s", row),
                       "\n" + P.FZ_INSTRUCTION.format(obj=row["goal"]["obj"]))


def fz_stage2_messages(statement: str, row, template: int, pol: str) -> list:
    q = P.QUESTIONS[("state", template, pol)].format(S=state_sentence(row["goal"]))
    return [{"role": "user", "content": P.FZ_STAGE2_PREFACE + "\n\n" + (statement or "").strip() + "\n\n" + q + " "
             + P.ANSWER_INSTRUCTION}]


def parse_fz_statement(text: str) -> dict:
    objs, lamp = {}, None
    for line in (text or "").splitlines():
        m = re.match(P.FZ_LINE_REGEX, line)
        if m:
            objs.setdefault(f"{m.group(1).lower()} {m.group(2)}", dict(
                location=m.group(3).strip().lower(), clean=m.group(4) == "yes", hot=m.group(5) == "yes",
                cold=m.group(6) == "yes"))
            continue
        m = re.match(P.FZ_LAMP_REGEX, line)
        if m and lamp is None:
            lamp = m.group(1) == "yes"
    return dict(objects=objs, lamp_on_where_held=lamp)
