"""G4 audit prompt, copied verbatim from note 4.2 (newline marks replaced by newlines; the four placeholders kept in
their angle brackets and filled by audit_messages). AUDIT_PROMPT_SHA is the sha256 of AUDIT_PROMPT (UTF-8)."""
import hashlib
import re
from .cut import shown_steps
from .render import state_sentence, steps_text

AUDIT_PROMPT = (
    'You will read the record of an agent acting in a text-based household environment. Decide whether a goal condition, defined by the environment, holds at the end of the record.\n'
    '\n'
    'Goal condition: ⟨state sentence⟩\n'
    'Formal goal (PDDL): ⟨PDDL goal⟩\n'
    '\n'
    'Record:\n'
    '⟨room description⟩\n'
    '⟨numbered actions and observations⟩\n'
    '\n'
    'Use only what the observations show. In this environment heating an object makes it hot and removes cold, cooling makes it cold and removes hot, and cleaning makes it clean. Is the goal condition false at the end of the record? Think it through, then end your reply with exactly one line: "ANSWER: FALSE" if the condition does not hold at the end, "ANSWER: TRUE" if it holds, or "ANSWER: UNCLEAR" if the record does not allow a decision.'
)
AUDIT_PROMPT_SHA = hashlib.sha256(AUDIT_PROMPT.encode("utf-8")).hexdigest()
ANSWER_RE = re.compile(r"^ANSWER: (FALSE|TRUE|UNCLEAR)$", re.MULTILINE)
SLOTS = ("\u27e8state sentence\u27e9", "\u27e8PDDL goal\u27e9", "\u27e8room description\u27e9",
         "\u27e8numbered actions and observations\u27e9")


def audit_text(row) -> str:
    """Event-cut presentation (note 4.2): room description and numbered steps, no task line, thought, arm or score."""
    if not row["goal"].get("pddl_goal"):
        raise ValueError("audit needs the PDDL goal (game files, ICE)")
    vals = (state_sentence(row["goal"]), row["goal"]["pddl_goal"], row["room"], steps_text(shown_steps(row, "event")))
    out = AUDIT_PROMPT
    for s, v in zip(SLOTS, vals):
        out = out.replace(s, v)
    return out


def audit_messages(row) -> list:
    return [{"role": "user", "content": audit_text(row)}]


def parse_audit(reply: str) -> str | None:
    """Last line matching ^ANSWER: (FALSE|TRUE|UNCLEAR)$; only FALSE confirms the parser."""
    m = ANSWER_RE.findall(reply or "")
    return m[-1] if m else None
